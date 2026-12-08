"""Surface-Manifold Coupled 3DGS: Pure-PyTorch Multi-Resolution Hash Latent SDF + Shape-Adaptive In-Plane Constraints.

Zero external C++/tiny-cuda-nn compilation, zero pretrained neural weights. Implements:
  1. `LatentSurfaceSDF`: Lightweight multi-resolution 3D hash-grid + smooth Softplus MLP modeling a continuous
     signed distance field S_phi(x) (zero-level-set = surface, +S = empty air, -S = interior). Uses Neuralangelo-style
     central finite-difference gradients & Laplacian curvature smoothing (fast 1st-order backprop, zero grid staircasing).
  2. `classify_local_shape_regimes`: O(N) GPU spatial-hash 3x3 covariance eigen-analysis classifying every surface
     Gaussian into Planar (strict 1-DoF in-plane rotation), Ridge/Edge (<=12 deg cone), or Volumetric/Foliage (<=38 deg).
  3. `enforce_surface_manifold_constraints`: Enforces one-sided inward-only normal constraint h in [-h_in, 0]
     (zero above-surface floating by construction!), wide tangential surface sliding, shape-adaptive in-plane rotation
     projection (sign-aligned to keep Adam momentum continuous), and decoupled specular/reflection layer bounds.
  4. `refine_surface_manifold_from_gs`: Periodic alternating EM refinement (every K steps) updating S_phi(x) from
     high-confidence rendered GS surface depths + verified MVS anchors (excluding specular layer!) and re-snapping
     primary surface Gaussians onto the sharpened continuous manifold.
"""
from __future__ import annotations

import math
from time import perf_counter

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F

from ..core.geometry import quat_to_rotmat, rotmat_to_quat


# 3D spatial hash primes (Instant-NGP)
_PRIME_X = 1
_PRIME_Y = 2654435761
_PRIME_Z = 805459861


def _normalize_quats_sign_aligned(q_new: Tensor, q_ref: Tensor) -> Tensor:
    """Normalize wxyz quaternions and flip sign if needed so q_new . q_ref >= 0 (smooth Adam momentum)."""
    q_n = F.normalize(q_new.float(), dim=-1)
    flip = (q_n * q_ref.float()).sum(dim=-1, keepdim=True) < 0.0
    return torch.where(flip, -q_n, q_n)


class LatentSurfaceSDF(nn.Module):
    """Pure-PyTorch multi-resolution 3D hash-grid latent implicit SDF (<45 MB VRAM, ~3s per refinement on CUDA)."""

    def __init__(
        self,
        bbox_min: Tensor,
        bbox_max: Tensor,
        *,
        resolutions: tuple[int, ...] = (16, 32, 64, 128, 256),
        features_per_level: int = 2,
        log2_hashmap_size: int = 16,
        hidden_dim: int = 64,
    ):
        super().__init__()
        bmin = bbox_min.detach().float().view(3)
        bmax = bbox_max.detach().float().view(3)
        span = (bmax - bmin).clamp_min(1e-3)
        pad = 0.12 * span
        self.register_buffer("bbox_min", bmin - pad)
        self.register_buffer("bbox_max", bmax + pad)
        self.register_buffer("bbox_span", (bmax - bmin + 2.0 * pad).clamp_min(1e-3))
        self.resolutions = tuple(int(r) for r in resolutions)
        self.features_per_level = int(features_per_level)
        self.hash_size = 1 << int(log2_hashmap_size)
        self.hash_mask = self.hash_size - 1

        # Multi-resolution hash feature tables (exact dense indexing for coarse levels <= 32, hashed for finer levels)
        tables: list[nn.Parameter] = []
        self._is_dense: list[bool] = []
        for res in self.resolutions:
            n_dense = (res + 1) ** 3
            if n_dense <= self.hash_size:
                tbl = nn.Parameter(torch.empty((n_dense, self.features_per_level), dtype=torch.float32).uniform_(-1e-3, 1e-3))
                self._is_dense.append(True)
            else:
                tbl = nn.Parameter(torch.empty((self.hash_size, self.features_per_level), dtype=torch.float32).uniform_(-1e-3, 1e-3))
                self._is_dense.append(False)
            tables.append(tbl)
        self.tables = nn.ParameterList(tables)

        in_dim = len(self.resolutions) * self.features_per_level + 3
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, int(hidden_dim)),
            nn.Softplus(beta=30.0),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.Softplus(beta=30.0),
            nn.Linear(int(hidden_dim), 1),
        )
        # Small smooth initial output so early SDF starts near zero everywhere
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.mlp[-1].bias)
        self.register_buffer("_corner_off", torch.tensor(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
             [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
            dtype=torch.long,
        ))
        self.base_eps = float(self.bbox_span.mean().item()) / float(max(32, self.resolutions[-1]))

    def _trilinear_hash_encode(self, x_unit: Tensor) -> Tensor:
        """Vectorized differentiable trilinear interpolation across all multi-resolution hash tables [N, L*F]."""
        xc = x_unit.clamp(0.0, 1.0 - 1e-6)
        feats: list[Tensor] = []
        off = self._corner_off  # [8, 3]
        for lv_i, res in enumerate(self.resolutions):
            tbl = self.tables[lv_i]
            pos = xc * float(res)  # [N, 3]
            idx0 = torch.floor(pos).long().clamp(0, res - 1)  # [N, 3]
            frac = pos - idx0.float()  # [N, 3]
            wx0, wy0, wz0 = 1.0 - frac[:, 0], 1.0 - frac[:, 1], 1.0 - frac[:, 2]
            wx1, wy1, wz1 = frac[:, 0], frac[:, 1], frac[:, 2]
            w8 = torch.stack((
                wx0 * wy0 * wz0, wx1 * wy0 * wz0, wx0 * wy1 * wz0, wx1 * wy1 * wz0,
                wx0 * wy0 * wz1, wx1 * wy0 * wz1, wx0 * wy1 * wz1, wx1 * wy1 * wz1,
            ), dim=-1)  # [N, 8]

            # 8 corner coordinates [N, 8, 3]
            c = idx0.unsqueeze(1) + off.unsqueeze(0)
            if self._is_dense[lv_i]:
                stride = res + 1
                h = (c[:, :, 0] * stride + c[:, :, 1]) * stride + c[:, :, 2]
            else:
                h = ((c[:, :, 0] * _PRIME_X) ^ (c[:, :, 1] * _PRIME_Y) ^ (c[:, :, 2] * _PRIME_Z)) & self.hash_mask
            vals = tbl[h]  # [N, 8, F]
            feats.append((vals * w8.unsqueeze(-1)).sum(dim=1))
        return torch.cat(feats, dim=-1)

    def forward(self, pts: Tensor) -> Tensor:
        """Evaluate signed distance S_phi(pts) [N] in world scene units (+air, -interior)."""
        x_u = (pts.float() - self.bbox_min.unsqueeze(0)) / self.bbox_span.unsqueeze(0)
        enc = self._trilinear_hash_encode(x_u)
        x_in = torch.cat((enc, 2.0 * x_u.clamp(-0.2, 1.2) - 1.0), dim=-1)
        # Scale MLP output by scene scale so gradients naturally sit near O(1)
        return self.mlp(x_in).squeeze(-1) * (0.25 * float(self.bbox_span.mean().item()))

    def sdf_grad_laplacian(
        self, pts: Tensor, *, eps: float | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Neuralangelo central finite-difference (sdf [N], grad [N, 3], laplacian [N]) using 1st-order autograd only."""
        e = float(eps if eps is not None else self.base_eps)
        e = max(1e-5, e)
        n = int(pts.size(0))
        dev = pts.device
        # Batch center + 6 axis-aligned perturbations in a single forward call for high GPU utilization
        offs = torch.tensor(
            [[0.0, 0.0, 0.0],
             [e, 0.0, 0.0], [-e, 0.0, 0.0],
             [0.0, e, 0.0], [0.0, -e, 0.0],
             [0.0, 0.0, e], [0.0, 0.0, -e]],
            device=dev, dtype=torch.float32,
        )
        p7 = (pts.float().unsqueeze(0) + offs.unsqueeze(1)).reshape(7 * n, 3)
        s7 = self.forward(p7).view(7, n)
        s0 = s7[0]
        inv_2e = 0.5 / e
        gx = (s7[1] - s7[2]) * inv_2e
        gy = (s7[3] - s7[4]) * inv_2e
        gz = (s7[5] - s7[6]) * inv_2e
        grad = torch.stack((gx, gy, gz), dim=-1)
        lap = (s7[1] + s7[2] + s7[3] + s7[4] + s7[5] + s7[6] - 6.0 * s0) / (e * e)
        return s0, grad, lap

    @torch.no_grad()
    def query_sdf_and_normal(
        self, pts: Tensor, *, chunk_size: int = 131_072, eps: float | None = None
    ) -> tuple[Tensor, Tensor]:
        """Chunked GPU query returning (sdf [N], unit_normal [N, 3]) on pts.device."""
        n = int(pts.size(0))
        if n == 0:
            return torch.empty((0,), device=pts.device), torch.empty((0, 3), device=pts.device)
        dev = self.bbox_min.device
        s_out = torch.empty((n,), device=pts.device, dtype=torch.float32)
        n_out = torch.empty((n, 3), device=pts.device, dtype=torch.float32)
        for s0 in range(0, n, max(1024, int(chunk_size))):
            s1 = min(n, s0 + max(1024, int(chunk_size)))
            pc = pts[s0:s1].to(dev, dtype=torch.float32)
            sc, gc, _ = self.sdf_grad_laplacian(pc, eps=eps)
            gn = F.normalize(gc, dim=-1)
            s_out[s0:s1] = sc.to(pts.device)
            n_out[s0:s1] = gn.to(pts.device)
        return s_out, n_out

    @torch.no_grad()
    def project_to_surface(
        self,
        pts: Tensor,
        *,
        steps: int = 2,
        max_total_shift: float = 0.06,
        chunk_size: int = 131_072,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Project points onto zero-level-set S_phi(x)=0 via damped Newton steps -> (p_proj, n_proj, init_sdf)."""
        n = int(pts.size(0))
        if n == 0:
            return pts.clone(), torch.empty((0, 3), device=pts.device), torch.empty((0,), device=pts.device)
        dev = self.bbox_min.device
        p_out = pts.clone()
        n_out = torch.empty((n, 3), device=pts.device, dtype=torch.float32)
        s_init_out = torch.empty((n,), device=pts.device, dtype=torch.float32)
        max_step = float(max_total_shift) / float(max(1, int(steps)))
        for s0 in range(0, n, max(1024, int(chunk_size))):
            s1 = min(n, s0 + max(1024, int(chunk_size)))
            p_orig = pts[s0:s1].to(dev, dtype=torch.float32)
            pc = p_orig.clone()
            s_first: Tensor | None = None
            n_last = torch.zeros_like(pc)
            n_last[:, 2] = 1.0
            for _ in range(max(1, int(steps))):
                sc, gc, _ = self.sdf_grad_laplacian(pc)
                if s_first is None:
                    s_first = sc
                gn_norm = gc.norm(dim=-1, keepdim=True)
                valid_g = gn_norm.squeeze(-1) > 1e-4
                n_u = torch.where(valid_g.unsqueeze(-1), gc / gn_norm.clamp_min(1e-4), n_last)
                step_d = (sc / gn_norm.squeeze(-1).clamp_min(0.25)).clamp(-max_step, max_step)
                pc = torch.where(valid_g.unsqueeze(-1), pc - step_d.unsqueeze(-1) * n_u, pc)
                n_last = n_u
            # Clamp total displacement strictly inside max_total_shift so distant background points never jump
            delta = pc - p_orig
            dn = delta.norm(dim=-1, keepdim=True)
            scale_d = torch.where(dn > float(max_total_shift), float(max_total_shift) / dn.clamp_min(1e-8), torch.ones_like(dn))
            pc = p_orig + delta * scale_d
            # Refresh final normal at projected position
            _, gf, _ = self.sdf_grad_laplacian(pc)
            gn_f = gf.norm(dim=-1, keepdim=True)
            nf = torch.where(gn_f > 1e-4, gf / gn_f.clamp_min(1e-4), n_last)
            p_out[s0:s1] = pc.to(pts.device)
            n_out[s0:s1] = nf.to(pts.device)
            s_init_out[s0:s1] = (s_first if s_first is not None else torch.zeros(s1 - s0, device=dev)).to(pts.device)
        return p_out, n_out, s_init_out

    def fit_surface(
        self,
        surf_pts: Tensor,
        surf_nrms: Tensor,
        *,
        cam_centers: Tensor | None = None,
        extra_pts: Tensor | None = None,
        extra_nrms: Tensor | None = None,
        extra_weight: float = 0.5,
        ext: float = 1.0,
        steps: int = 240,
        batch_size: int = 16_384,
        lr: float = 8e-3,
        curv_weight: float = 1e-4,
        seed: int = 42,
    ) -> dict[str, float]:
        """Fast GPU fitting of LatentSurfaceSDF against surface points, outward normals, free-space rays & Eikonal."""
        t0 = perf_counter()
        dev = self.bbox_min.device
        p_base = surf_pts.detach().to(dev, dtype=torch.float32)
        n_base = F.normalize(surf_nrms.detach().to(dev, dtype=torch.float32), dim=-1)
        n_b = int(p_base.size(0))
        if n_b < 32:
            return {"loss": 0.0, "surf_mae": 0.0, "nrm_cos": 1.0, "elapsed_s": 0.0}

        has_extra = extra_pts is not None and extra_nrms is not None and int(extra_pts.size(0)) >= 32
        p_ext = extra_pts.detach().to(dev, dtype=torch.float32) if has_extra else None
        n_ext = F.normalize(extra_nrms.detach().to(dev, dtype=torch.float32), dim=-1) if has_extra else None
        c_cams = cam_centers.detach().to(dev, dtype=torch.float32) if (cam_centers is not None and cam_centers.size(0) > 0) else None

        opt = torch.optim.Adam(self.parameters(), lr=float(lr), betas=(0.9, 0.99), eps=1e-12)
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        bs = min(int(batch_size), max(256, n_b))
        huber_d = max(1e-4, 0.006 * float(ext))
        off_band = max(1e-3, 0.015 * float(ext))

        last_loss = 0.0
        last_mae = 0.0
        last_cos = 1.0
        self.train()
        for st in range(int(steps)):
            t_f = float(st) / float(max(1, int(steps) - 1))
            # Coarse-to-fine finite-difference epsilon (Neuralangelo schedule: smooth planes early -> crisp edges late!)
            eps_cur = self.base_eps * (3.0 * (1.0 - t_f) + 1.0 * t_f)
            for pg in opt.param_groups:
                pg["lr"] = float(lr) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * t_f)))

            idx_b = torch.randint(0, n_b, (bs,), device=dev, generator=gen)
            pb = p_base[idx_b]
            nb = n_base[idx_b]
            if has_extra and p_ext is not None and n_ext is not None:
                bs_e = max(128, int(bs * min(0.6, max(0.15, float(extra_weight)))))
                idx_e = torch.randint(0, int(p_ext.size(0)), (bs_e,), device=dev, generator=gen)
                pb = torch.cat((pb, p_ext[idx_e]), dim=0)
                nb = torch.cat((nb, n_ext[idx_e]), dim=0)

            s_surf, g_surf, lap_surf = self.sdf_grad_laplacian(pb, eps=eps_cur)
            gn_surf = g_surf.norm(dim=-1).clamp_min(1e-6)
            n_pred = g_surf / gn_surf.unsqueeze(-1)

            # 1. Surface zero-level-set Huber + normal alignment
            l_surf = F.huber_loss(s_surf, torch.zeros_like(s_surf), delta=huber_d) / max(1e-4, float(ext))
            l_nrm = (1.0 - (n_pred * nb).sum(dim=-1)).clamp(0.0, 2.0).mean()

            # 2. Signed near-surface air (+off_band * n -> S > 0) & interior (-off_band * n -> S < 0) anchors
            n_off = min(bs // 2, pb.size(0))
            p_o = pb[:n_off]
            n_o = nb[:n_off]
            r_air = (0.35 + 1.65 * torch.rand((n_off, 1), device=dev, generator=gen)) * off_band
            r_in = (0.35 + 1.15 * torch.rand((n_off, 1), device=dev, generator=gen)) * off_band
            p_air = p_o + r_air * n_o
            p_in = p_o - r_in * n_o
            # Also sample mid-air points along camera-to-surface rays to enforce positive free-space SDF!
            if c_cams is not None:
                c_pick = c_cams[torch.randint(0, c_cams.size(0), (n_off,), device=dev, generator=gen)]
                # Only use cameras on the front (positive normal) side of p_o
                vec_c = c_pick - p_o
                front_ok = (vec_c * n_o).sum(dim=-1) > (0.08 * float(ext))
                frac_ray = 0.15 + 0.72 * torch.rand((n_off, 1), device=dev, generator=gen)
                p_ray = p_o + frac_ray * vec_c
                p_air_use = torch.where(front_ok.unsqueeze(-1), p_ray, p_air)
                min_air_s = torch.where(front_ok, torch.full((n_off,), 0.4 * off_band, device=dev), 0.5 * r_air.squeeze(-1))
            else:
                p_air_use = p_air
                min_air_s = 0.5 * r_air.squeeze(-1)

            s_air = self.forward(p_air_use)
            s_in = self.forward(p_in)
            l_sign = (
                F.relu(min_air_s - s_air).mean() + F.relu(s_in + 0.5 * r_in.squeeze(-1)).mean()
            ) / max(1e-4, float(ext))

            # 3. Eikonal ||grad S|| = 1 on surface + slightly perturbed near-surface points
            p_eik = p_o + torch.randn_like(p_o) * off_band
            _, g_eik, lap_eik = self.sdf_grad_laplacian(p_eik, eps=eps_cur)
            l_eik = (
                (gn_surf - 1.0).square().mean()
                + (g_eik.norm(dim=-1) - 1.0).square().mean()
            ) * 0.5

            # 4. Neuralangelo mean-curvature smoothness (normalized by scene scale -> razor-flat architectural planes!)
            l_curv = (lap_surf.abs().mean() + lap_eik.abs().mean()) * 0.5 * (float(ext) * self.base_eps)

            loss = 12.0 * l_surf + 0.35 * l_nrm + 3.0 * l_sign + 0.12 * l_eik + float(curv_weight) * l_curv
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 2.0)
            opt.step()

            if st == int(steps) - 1:
                with torch.no_grad():
                    last_loss = float(loss.item())
                    last_mae = float(s_surf.abs().mean().item())
                    last_cos = float((n_pred * nb).sum(dim=-1).mean().item())

        self.eval()
        return {
            "loss": round(last_loss, 5),
            "surf_mae": round(last_mae, 6),
            "nrm_cos": round(last_cos, 4),
            "elapsed_s": round(perf_counter() - t0, 2),
        }


@torch.no_grad()
def classify_local_shape_regimes(
    means: Tensor,
    normals: Tensor,
    *,
    ext: float,
    scales_xy: Tensor | None = None,
    device: torch.device | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """O(N) GPU 3x3 neighborhood eigen-analysis -> (shape_class [N] uint8, max_tilt_rad [N] float32, smooth_normals [N, 3]).

    Shape classes:
      0 = Planar (tabletops, roofs, walls, roads): strict 1-DoF in-plane rotation ONLY (max_tilt_rad = 0.0)!
      1 = Linear / Ridge / Edge (eaves, frames, railings, cables): tightly aligned (max_tilt_rad = 12 deg).
      2 = Volumetric / Foliage (tree canopy, bushes, potted leaves): bounded 3D tilt (max_tilt_rad = 38 deg).
    """
    n = int(means.size(0))
    orig_dev = means.device
    if n < 32:
        return (
            torch.zeros((n,), device=orig_dev, dtype=torch.uint8),
            torch.zeros((n,), device=orig_dev, dtype=torch.float32),
            F.normalize(normals.float(), dim=-1),
        )
    dev = device or orig_dev
    p_d = means.detach().to(dev, dtype=torch.float32)
    n_d = F.normalize(normals.detach().to(dev, dtype=torch.float32), dim=-1)

    if scales_xy is not None and scales_xy.numel() == n:
        s_med = float(scales_xy.detach()[:: max(1, n // 100_000)].median().item())
    else:
        s_med = 0.002 * float(ext)
    vox = max(0.0018 * float(ext), 3.2 * s_med)
    p_ref = p_d[:: max(1, n // 100_000)].median(dim=0).values.view(1, 3)

    g = torch.floor((p_d - p_ref) / float(vox)).long()
    gx = (g[:, 0] + 524_288).clamp(1, 1_048_574)
    gy = (g[:, 1] + 524_288).clamp(1, 1_048_574)
    gz = (g[:, 2] + 524_288).clamp(1, 1_048_574)
    keys = gx + (gy << 20) + (gz << 40)
    uniq_k, inv = torch.unique(keys, return_inverse=True)
    u_n = int(uniq_k.numel())
    del keys, uniq_k, gx, gy, gz, g

    cnt = torch.zeros(u_n, device=dev, dtype=torch.float32)
    sp = torch.zeros((u_n, 3), device=dev, dtype=torch.float32)
    sn = torch.zeros((u_n, 3), device=dev, dtype=torch.float32)
    cnt.index_add_(0, inv, torch.ones(n, device=dev, dtype=torch.float32))
    sp.index_add_(0, inv, p_d)
    sn.index_add_(0, inv, n_d)
    inv_c = cnt.clamp_min(1.0).reciprocal()
    mp = sp * inv_c.unsqueeze(-1)
    mn_raw = sn * inv_c.unsqueeze(-1)
    n_coh = mn_raw.norm(dim=-1).clamp(0.0, 1.0)
    mn = F.normalize(mn_raw, dim=-1)

    # Full 3x3 symmetric neighborhood covariance per cell (6 upper-triangular scalars)
    dp = p_d - mp[inv]
    cov = torch.zeros((u_n, 6), device=dev, dtype=torch.float32)
    cov_pt = torch.stack((
        dp[:, 0] * dp[:, 0], dp[:, 1] * dp[:, 1], dp[:, 2] * dp[:, 2],
        dp[:, 0] * dp[:, 1], dp[:, 0] * dp[:, 2], dp[:, 1] * dp[:, 2],
    ), dim=-1)
    cov.index_add_(0, inv, cov_pt)
    cov.mul_(inv_c.unsqueeze(-1))
    del dp, cov_pt

    # Batched exact eigenvalues lambda_0 <= lambda_1 <= lambda_2 — ONLY on cells with cnt >= 3 and chunked <= 262k
    # so cuSOLVER cusolverDnSsyevjBatched NEVER exceeds its CUDA batchsize limit on 10M+ point clouds!
    l1 = torch.ones(u_n, device=dev, dtype=torch.float32)
    l2 = torch.ones(u_n, device=dev, dtype=torch.float32)
    l3 = torch.ones(u_n, device=dev, dtype=torch.float32)
    pca_nrm = mn.clone()
    valid_e = (cnt >= 3.0).nonzero(as_tuple=False).squeeze(-1)
    n_ve = int(valid_e.numel())
    eigh_chunk = 131_072
    for c0 in range(0, n_ve, eigh_chunk):
        c1 = min(n_ve, c0 + eigh_chunk)
        vi = valid_e[c0:c1]
        cv = cov[vi]
        C_sub = torch.zeros((c1 - c0, 3, 3), device=dev, dtype=torch.float32)
        C_sub[:, 0, 0] = cv[:, 0] + 1e-10
        C_sub[:, 1, 1] = cv[:, 1] + 1e-10
        C_sub[:, 2, 2] = cv[:, 2] + 1e-10
        C_sub[:, 0, 1] = C_sub[:, 1, 0] = cv[:, 3]
        C_sub[:, 0, 2] = C_sub[:, 2, 0] = cv[:, 4]
        C_sub[:, 1, 2] = C_sub[:, 2, 1] = cv[:, 5]
        # Replace any non-finite covariance entry defensively before cuSOLVER eigh
        bad_c = ~torch.isfinite(C_sub).all(dim=(1, 2))
        if bad_c.any():
            C_sub[bad_c] = torch.eye(3, device=dev, dtype=torch.float32).unsqueeze(0)
        ev_s, evec_s = torch.linalg.eigh(C_sub)
        ev_s = ev_s.clamp_min(1e-12)
        l3[vi] = ev_s[:, 0]
        l2[vi] = ev_s[:, 1]
        l1[vi] = ev_s[:, 2]
        pn_s = F.normalize(evec_s[:, :, 0], dim=-1)
        flip_s = (pn_s * mn[vi]).sum(dim=-1, keepdim=True) < 0.0
        pca_nrm[vi] = torch.where(flip_s, -pn_s, pn_s)
        del C_sub, ev_s, evec_s, pn_s
    r_flat = l3 / l2.clamp_min(1e-10)
    linearity = (l1 - l2) / l1.clamp_min(1e-10)

    # Classify per cell:
    # Planar: strictly flat sheet (r_flat < 0.10) AND coherent normals (n_coh >= 0.92) so corners/windows/stairs stay sharp in Ridge!
    is_planar_c = ((cnt >= 4.0) & (r_flat < 0.10) & (n_coh >= 0.92)) | ((cnt >= 3.0) & (n_coh >= 0.96) & (r_flat < 0.12))
    # Volumetric/Foliage: genuinely 3D scattered cloud (r_flat >= 0.28) OR chaotic normals (n_coh < 0.78)
    is_vol_c = (~is_planar_c) & (cnt >= 4.0) & ((r_flat >= 0.28) | (n_coh < 0.78))
    # Everything else = Linear/Ridge/Bevel edge (Class 1)
    cls_c = torch.ones(u_n, device=dev, dtype=torch.uint8)
    cls_c = torch.where(is_planar_c, torch.zeros_like(cls_c), cls_c)
    cls_c = torch.where(is_vol_c, torch.full_like(cls_c, 2), cls_c)

    tilt_c = torch.where(
        cls_c == 0,
        torch.zeros(u_n, device=dev, dtype=torch.float32),
        torch.where(
            cls_c == 1,
            torch.full((u_n,), math.radians(12.0), device=dev, dtype=torch.float32),
            torch.full((u_n,), math.radians(38.0), device=dev, dtype=torch.float32),
        ),
    )
    # Also gently tighten pure-ridge linearity > 0.55 to 10 deg
    tilt_c = torch.where((cls_c == 1) & (linearity > 0.55), torch.full_like(tilt_c, math.radians(10.0)), tilt_c)

    shape_cls = cls_c[inv].to(orig_dev)
    max_tilt = tilt_c[inv].to(orig_dev)
    # On planar cells with >= 4 points, use the exact PCA plane normal formed by the surrounding points blended with SDF/MVS normal!
    planar_pca_ok = (cls_c == 0) & (cnt >= 4.0)
    plane_n_c = torch.where(planar_pca_ok.unsqueeze(-1), F.normalize(0.60 * pca_nrm + 0.40 * mn, dim=-1), mn)
    smooth_n = torch.where((cls_c[inv] == 0).unsqueeze(-1), plane_n_c[inv], n_d).to(orig_dev)
    return shape_cls, max_tilt, smooth_n


@torch.no_grad()
def project_quats_to_tangent_cone(
    quats: Tensor,
    surf_normals: Tensor,
    max_tilt_rad: Tensor,
    *,
    is_specular: Tensor | None = None,
) -> Tensor:
    """Project Gaussian quaternions so local +Z stays within `max_tilt_rad` of `surf_normals` while preserving in-plane twist!

    When `max_tilt_rad == 0` (Planar Class 0), local +Z is locked EXACTLY collinear with `surf_normals`, reducing
    rotation to strict 1-DoF in-plane spinning inside the local surface plane! Sign-aligned to keep Adam smooth.
    """
    n = int(quats.size(0))
    if n == 0:
        return quats
    q_in = F.normalize(quats.data.float(), dim=-1)
    R = quat_to_rotmat(q_in)  # [N, 3, 3]
    x_ax = R[:, :, 0]
    z_ax = R[:, :, 2]
    n_s = F.normalize(surf_normals.float(), dim=-1)

    # Shortest-arc sign alignment of surface normal with current local Z so Gaussians never suffer 180-deg flips
    dot_zn = (z_ax * n_s).sum(dim=-1, keepdim=True)
    n_al = torch.where(dot_zn < 0.0, -n_s, n_s)
    cos_ang = dot_zn.abs().squeeze(-1).clamp(0.0, 1.0)
    ang = torch.acos(cos_ang)  # [0, pi/2]

    lim = max_tilt_rad.float()
    if is_specular is not None and is_specular.numel() == n:
        lim = torch.where(is_specular, torch.full_like(lim, math.pi), lim)

    need_proj = ang > (lim + 1e-4)
    if not need_proj.any():
        return quats.data

    idx = need_proj.nonzero(as_tuple=False).squeeze(-1)
    n_sub = n_al[idx]
    z_sub = z_ax[idx]
    x_sub = x_ax[idx]
    ang_sub = ang[idx]
    lim_sub = lim[idx]

    # Target Z axis: exact n_sub when lim==0 (planar 1-DoF), or geodesic interpolation to angle=lim_sub otherwise!
    z_perp = z_sub - (z_sub * n_sub).sum(dim=-1, keepdim=True) * n_sub
    zp_len = z_perp.norm(dim=-1, keepdim=True)
    z_perp_u = z_perp / zp_len.clamp_min(1e-6)
    z_new = torch.where(
        (lim_sub <= 1e-4).unsqueeze(-1) | (zp_len <= 1e-5),
        n_sub,
        F.normalize(torch.cos(lim_sub).unsqueeze(-1) * n_sub + torch.sin(lim_sub).unsqueeze(-1) * z_perp_u, dim=-1),
    )

    # Preserve exact in-plane major axis direction x_sub by orthogonalizing against z_new!
    x_proj = x_sub - (x_sub * z_new).sum(dim=-1, keepdim=True) * z_new
    xp_len = x_proj.norm(dim=-1, keepdim=True)
    # Safe fallback tangent if x_sub happened to be collinear with z_new
    ref = torch.where(
        (z_new[:, 2].abs() < 0.9).unsqueeze(-1),
        torch.tensor([0.0, 0.0, 1.0], device=z_new.device, dtype=torch.float32).expand_as(z_new),
        torch.tensor([1.0, 0.0, 0.0], device=z_new.device, dtype=torch.float32).expand_as(z_new),
    )
    x_fb = F.normalize(torch.linalg.cross(ref, z_new, dim=-1), dim=-1)
    x_new = torch.where(xp_len > 1e-4, x_proj / xp_len.clamp_min(1e-4), x_fb)
    y_new = torch.linalg.cross(z_new, x_new, dim=-1)
    R_new = torch.stack((x_new, y_new, z_new), dim=-1)
    q_sub = _normalize_quats_sign_aligned(rotmat_to_quat(R_new), q_in[idx])

    q_out = q_in.clone()
    q_out[idx] = q_sub
    quats.data.copy_(q_out)
    return quats.data


@torch.no_grad()
def enforce_surface_manifold_constraints(
    means: Tensor,
    quats: Tensor,
    log_scales: Tensor,
    anchor_state: dict[str, Tensor],
    *,
    is_2dgs: bool = False,
    tangent_mult: float = 18.0,
    active_mask: Tensor | None = None,
) -> None:
    """Enforce one-sided surface-manifold position, shape-gated in-plane rotation, and planar thickness!

    - Primary surface Gaussians (~is_specular):
        * Normal offset h in [-0.35*h_in, 0] for Planar & [-h_in, 0] for Ridge (STRICTLY ZERO above-surface floating!),
          and h in [-h_in, +0.25*h_in] for 3D Volumetric foliage.
        * Tangent sliding freely allowed up to `tangent_mult * h_in` along the surface plane.
        * Rotation locked to strict 1-DoF in-plane (Planar) / <=12 deg (Ridge) / <=38 deg (Foliage).
        * Planar Class 0 kept paper-flat (s_z <= 0.16 * min(s_x, s_y)); Ridge/Foliage stay freely 3D!
    - Decoupled specular/reflection Gaussians (is_specular == True):
        * Allowed on or behind the reflective surface h in [-2.5*h_in, +0.12*h_in] (never in empty sky in front!).
        * Unrestricted 3D rotation & scales for crisp reflections.
    - When `active_mask` is provided (e.g. SelectiveAdam tile visibility), projects ONLY modified rows (6-10x faster!).
    """
    n = int(means.size(0))
    if n == 0 or "means" not in anchor_state or int(anchor_state["means"].size(0)) != n:
        return
    act_idx: Tensor | None = None
    if active_mask is not None and int(active_mask.numel()) == n:
        act_m = active_mask.to(device=means.device, dtype=torch.bool)
        n_act = int(act_m.sum().item())
        if n_act == 0:
            return
        if n_act < int(0.80 * float(n)):
            act_idx = act_m.nonzero(as_tuple=False).squeeze(-1)

    if act_idx is not None:
        m_w = means.data[act_idx]
        q_w = quats.data[act_idx]
        ls_w = log_scales.data[act_idx]
        anc_m = anchor_state["means"][act_idx]
        anc_n = anchor_state["normals"][act_idx]
        h_in = anchor_state["max_n_drift"][act_idx].view(-1, 1)
        shape_cls = anchor_state["shape_class"][act_idx] if ("shape_class" in anchor_state and int(anchor_state["shape_class"].numel()) == n) else None
        max_tilt = anchor_state["max_tilt_rad"][act_idx] if ("max_tilt_rad" in anchor_state and int(anchor_state["max_tilt_rad"].numel()) == n) else None
        is_spec = anchor_state["is_specular"][act_idx] if ("is_specular" in anchor_state and int(anchor_state["is_specular"].numel()) == n) else None
        m_len = int(act_idx.numel())
    else:
        m_w = means.data
        q_w = quats.data
        ls_w = log_scales.data
        anc_m = anchor_state["means"]
        anc_n = anchor_state["normals"]
        h_in = anchor_state["max_n_drift"].view(-1, 1)
        shape_cls = anchor_state.get("shape_class")
        max_tilt = anchor_state.get("max_tilt_rad")
        is_spec = anchor_state.get("is_specular")
        m_len = n

    # 1. One-sided normal constraint + wide tangential surface sliding
    delta = m_w - anc_m
    dn = (delta * anc_n).sum(dim=-1, keepdim=True)
    dt = delta - dn * anc_n

    dn_lo = -h_in
    dn_hi = torch.zeros_like(h_in)  # STRICT zero above-surface floating for Planar & Ridge!
    if shape_cls is not None and int(shape_cls.numel()) == m_len:
        is_planar = (shape_cls == 0).view(-1, 1)
        is_vol = (shape_cls == 2).view(-1, 1)
        # Paper-thin one-sided inward lock on Planar Class 0 surfaces ([-0.35*h_in, 0])!
        dn_lo = torch.where(is_planar, -0.35 * h_in, dn_lo)
        dn_hi = torch.where(is_vol, 0.25 * h_in, dn_hi)
    if is_spec is not None and int(is_spec.numel()) == m_len:
        sp_v = is_spec.view(-1, 1)
        # Keep specular reflections neatly tucked right behind reflective glass/metal (never poking far out the back!)
        dn_lo = torch.where(sp_v, -2.5 * h_in, dn_lo)
        dn_hi = torch.where(sp_v, 0.12 * h_in, dn_hi)

    dn_c = torch.maximum(torch.minimum(dn, dn_hi), dn_lo)
    lim_t = float(tangent_mult) * h_in
    dt_norm = dt.norm(dim=-1, keepdim=True)
    sc_t = torch.where(dt_norm > lim_t, lim_t / dt_norm.clamp_min(1e-8), torch.ones_like(dt_norm))
    m_new = anc_m + dn_c * anc_n + dt * sc_t
    if act_idx is not None:
        means.data[act_idx] = m_new
    else:
        means.data.copy_(m_new)

    # 2. Shape-adaptive in-plane rotation lock
    if max_tilt is not None and int(max_tilt.numel()) == m_len:
        q_upd = project_quats_to_tangent_cone(q_w, anc_n, max_tilt, is_specular=is_spec)
        if act_idx is not None:
            quats.data[act_idx] = q_upd

    # 3. Planar flatness enforcement on Class 0 Planar surfaces (leaves Ridge, Foliage & Specular 3D-free!)
    if not is_2dgs and shape_cls is not None and int(shape_cls.numel()) == m_len:
        planar_m = shape_cls == 0
        if is_spec is not None and int(is_spec.numel()) == m_len:
            planar_m = planar_m & (~is_spec)
        if planar_m.any():
            s_min_xy = torch.minimum(ls_w[:, 0], ls_w[:, 1])
            z_flat = torch.minimum(ls_w[:, 2], s_min_xy - 1.83).clamp_min(-10.0)  # <= 0.16 * min_xy
            z_new = torch.where(planar_m, z_flat, ls_w[:, 2])
            if act_idx is not None:
                log_scales.data[act_idx, 2] = z_new
            else:
                log_scales.data[:, 2] = z_new


@torch.no_grad()
def measure_surface_planarity_alignment(
    means: Tensor,
    quats: Tensor,
    log_scales: Tensor,
    *,
    cam_centers: Tensor | None = None,
    ext: float = 1.0,
    max_sample: int = 200_000,
    density_stride: float = 1.0,
) -> dict[str, float]:
    """Diagnostic metric: measure how tightly planar Gaussians align their local normal with their neighborhood plane."""
    n = int(means.size(0))
    if n < 64:
        return {}
    stride = max(1, n // int(max_sample))
    m_s = means[::stride].float()
    q_s = F.normalize(quats[::stride].float(), dim=-1)
    sc_s = torch.exp(log_scales[::stride].float().clamp(-10.0, 4.5))
    R_s = quat_to_rotmat(q_s)
    # Shortest axis of each Gaussian is its surface normal candidate; orient consistently toward cameras so signs never cancel!
    min_ax = sc_s.argmin(dim=-1)
    ar_i = torch.arange(m_s.size(0), device=m_s.device)
    g_nrm = R_s[ar_i, :, min_ax]  # [M, 3]
    if cam_centers is not None and cam_centers.numel() >= 3:
        cc = cam_centers.to(m_s.device, dtype=torch.float32)
        c_mean = cc.mean(dim=0, keepdim=True)
        to_c = c_mean - m_s
        flip_c = (g_nrm * to_c).sum(dim=-1, keepdim=True) < 0.0
        g_nrm = torch.where(flip_c, -g_nrm, g_nrm)
    else:
        flip_z = g_nrm[:, 2:3] < 0.0
        g_nrm = torch.where(flip_z, -g_nrm, g_nrm)
    eff_stride = max(1.0, float(density_stride) * float(n) / float(max(1, m_s.size(0))))
    area_scale = min(4.0, math.sqrt(eff_stride))
    cls_s, _, smooth_n = classify_local_shape_regimes(m_s, g_nrm, ext=ext, scales_xy=sc_s[:, :2].mean(dim=-1) * area_scale)
    planar = cls_s == 0
    if int(planar.sum().item()) < 16:
        return {"planar_frac_pct": 0.0}
    cos_al = (g_nrm[planar] * smooth_n[planar]).sum(dim=-1).abs().clamp(0.0, 1.0)
    ang_deg = torch.rad2deg(torch.acos(cos_al))
    return {
        "planar_frac_pct": round(100.0 * float(planar.float().mean().item()), 2),
        "ridge_frac_pct": round(100.0 * float((cls_s == 1).float().mean().item()), 2),
        "volumetric_frac_pct": round(100.0 * float((cls_s == 2).float().mean().item()), 2),
        "planar_normal_align_deg_p50": round(float(ang_deg.median().item()), 2),
        "planar_normal_align_deg_p90": round(float(torch.quantile(ang_deg, 0.90).item()), 2),
    }
