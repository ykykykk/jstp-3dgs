"""JSTPLatentGaussianField: latent spectral shared write场 + V9 MoE + decoupled view states + baking."""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from .geometry import se3_exp
from .v9_primitives import ModalityAgnosticMoE


def sh_coeff_count(sh_degree: int) -> int:
    return (sh_degree + 1) ** 2


class JSTPLatentGaussianField(nn.Module):
    """Gaussian field governed by a finite shared latent write field (JSTP §6.6, §6.6.1 + Chord V9)."""

    def __init__(
        self,
        means: Tensor,
        quats: Tensor,
        log_scales: Tensor,
        opacity_logits: Tensor,
        sh_dc: Tensor,
        *,
        num_views: int,
        init_focal: float,
        sh_degree: int = 2,
        addr_dim: int = 24,
        spec_dim: int = 48,
        omega_rank: int = 8,
        num_experts: int = 4,
        top_k_experts: int = 2,
        use_exposure: bool = True,
        use_transient_mask: bool = True,
        use_sparse_delta: bool = True,
        seed: int = 42,
    ):
        super().__init__()
        n = means.size(0)
        dev = means.device
        self.num_views = num_views
        self.sh_degree = sh_degree
        self.k_sh = sh_coeff_count(sh_degree)
        self.addr_dim = addr_dim
        self.spec_dim = spec_dim
        self.omega_rank = min(omega_rank, addr_dim, spec_dim)
        self.use_exposure = use_exposure
        self.use_transient_mask = use_transient_mask
        self.use_sparse_delta = use_sparse_delta

        # Attribute delta layout: [scale(3), opacity(1), sh_dc(3), sh_rest(3*(k_sh-1))]
        self.attr_dim = 3 + 1 + 3 * self.k_sh
        sh_rest_init = torch.zeros((n, max(0, self.k_sh - 1), 3), device=dev, dtype=torch.float32)

        # Core spatial & base Gaussian parameters
        self.means = nn.Parameter(means.detach().float().clone())
        self.quats = nn.Parameter(quats.detach().float().clone())
        self.base_log_scales = nn.Parameter(log_scales.detach().float().clone())
        self.base_opacity_logits = nn.Parameter(opacity_logits.detach().float().reshape(-1, 1).clone())
        self.base_sh_dc = nn.Parameter(sh_dc.detach().float().reshape(n, 1, 3).clone())
        self.base_sh_rest = nn.Parameter(sh_rest_init)

        # Latent functional addresses z_i & optional individual sparse residuals delta_i
        gen = torch.Generator(device="cpu").manual_seed(seed)
        z_init = torch.randn((n, addr_dim), generator=gen, dtype=torch.float32)
        self.z_raw = nn.Parameter(z_init.to(dev))
        if use_sparse_delta:
            self.delta_attr = nn.Parameter(torch.zeros((n, self.attr_dim), device=dev, dtype=torch.float32))
        else:
            self.delta_attr = nn.Parameter(
                torch.zeros((0, self.attr_dim), device=dev, dtype=torch.float32),
                requires_grad=False,
            )

        # Shared spectral address mapping: Omega = Omega_0 + P @ Q^T (exact Chord V6/V7 design)
        omega0 = torch.randn((addr_dim, spec_dim), generator=gen, dtype=torch.float32) * math.sqrt(2.0 / addr_dim)
        self.register_buffer("omega0", omega0.to(dev))
        self.omega_P = nn.Parameter(torch.zeros((addr_dim, self.omega_rank), device=dev, dtype=torch.float32))
        q_rand = torch.randn((spec_dim, self.omega_rank), generator=gen, dtype=torch.float32)
        q_orth, _ = torch.linalg.qr(q_rand)
        self.omega_Q = nn.Parameter(q_orth.to(dev))

        # Soft-threshold bundles (tau initialized at -0.18 -> ~95% open initially)
        self.bundle_dim = spec_dim * 2
        self.bundle_tau = nn.Parameter(torch.full((self.bundle_dim,), -0.18, device=dev, dtype=torch.float32))

        # Modality-agnostic MoE + low-rank shared write matrix W_shared = U @ V^T (zero-init out)
        self.moe = ModalityAgnosticMoE(
            d_model=self.bundle_dim,
            hidden=self.bundle_dim * 2,
            num_experts=num_experts,
            top_k=top_k_experts,
        )
        write_rank = min(24, self.bundle_dim, self.attr_dim)
        self.write_U = nn.Parameter(
            (torch.randn((self.bundle_dim, write_rank), generator=gen, dtype=torch.float32) * 0.12).to(dev)
        )
        self.write_V = nn.Parameter(torch.zeros((write_rank, self.attr_dim), device=dev, dtype=torch.float32))

        # Per-view decoupled camera & appearance states (§2.4 & §6.6.1)
        self.cam_rotvec = nn.Parameter(torch.zeros((num_views, 3), device=dev, dtype=torch.float32))
        self.cam_trans = nn.Parameter(torch.zeros((num_views, 3), device=dev, dtype=torch.float32))
        self.log_focal = nn.Parameter(torch.tensor([math.log(max(10.0, init_focal))], device=dev, dtype=torch.float32))
        self.register_buffer("view_admitted", torch.zeros(num_views, dtype=torch.bool, device=dev))

        self.exp_gain = nn.Parameter(torch.ones((num_views, 3), device=dev, dtype=torch.float32))
        self.exp_bias = nn.Parameter(torch.zeros((num_views, 3), device=dev, dtype=torch.float32))
        # Initialize logits at +3.0 -> valid probability ~0.953 everywhere initially
        self.transient_logits = nn.Parameter(torch.full((num_views, 1, 16, 24), 3.0, device=dev, dtype=torch.float32))

    @property
    def num_gaussians(self) -> int:
        return self.means.size(0)

    def current_omega(self) -> Tensor:
        return self.omega0 + self.omega_P @ self.omega_Q.t()

    def spectral_keys(self, z_override: Tensor | None = None) -> Tensor:
        z = F.normalize(self.z_raw if z_override is None else z_override, dim=-1)
        proj = z @ self.current_omega()
        phi = torch.cat((torch.sin(proj), torch.cos(proj)), dim=-1) / math.sqrt(float(self.spec_dim))
        return phi

    def _shared_delta_chunk(self, z_chunk: Tensor, omega: Tensor, use_bf16: bool) -> tuple[Tensor, Tensor, Tensor]:
        z = F.normalize(z_chunk, dim=-1)
        proj = z @ omega
        phi = torch.cat((torch.sin(proj), torch.cos(proj)), dim=-1) / math.sqrt(float(self.spec_dim))
        # Soft threshold from 合弦-局部互益复用.md: a = m * sigmoid((|m| - tau) / 0.06)
        gated = phi * torch.sigmoid((phi.abs() - self.bundle_tau.unsqueeze(0)) / 0.06)
        gated_abs_mean = gated.abs().mean(dim=0, keepdim=True)
        if use_bf16:
            g_in = gated.to(torch.bfloat16)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                moe_delta, moe_aux = self.moe(g_in)
                mixed = g_in + 0.5 * moe_delta.to(torch.bfloat16)
                shared = (mixed @ self.write_U.to(torch.bfloat16)) @ self.write_V.to(torch.bfloat16)
            return shared.float(), moe_aux.float(), gated_abs_mean.float()
        moe_delta, moe_aux = self.moe(gated)
        mixed = gated + 0.5 * moe_delta
        shared = (mixed @ self.write_U) @ self.write_V
        return shared, moe_aux, gated_abs_mean

    def shared_delta(self, z_override: Tensor | None = None, *, chunk_size: int = 262144) -> tuple[Tensor, Tensor, Tensor]:
        """Compute shared attribute deltas [N, attr_dim], MoE aux loss, and gated bundle activations."""
        z_in = self.z_raw if z_override is None else z_override
        n = z_in.size(0)
        if n == 0:
            dev = z_in.device
            return (
                torch.zeros((0, self.attr_dim), device=dev, dtype=torch.float32),
                torch.zeros((), device=dev, dtype=torch.float32),
                torch.zeros((0, self.bundle_dim), device=dev, dtype=torch.float32),
            )
        if z_in.is_cuda and n >= 65536:
            omega = self.current_omega()
            use_bf16 = torch.cuda.is_bf16_supported()
            grad_on = torch.is_grad_enabled() and (
                z_in.requires_grad
                or omega.requires_grad
                or any(p.requires_grad for p in (self.bundle_tau, self.write_U, self.write_V, *self.moe.parameters()))
            )
            shared_parts: list[Tensor] = []
            aux_acc = z_in.new_zeros((), dtype=torch.float32)
            gmean_acc = z_in.new_zeros((1, self.bundle_dim), dtype=torch.float32)
            for s0 in range(0, n, chunk_size):
                z_c = z_in[s0 : min(n, s0 + chunk_size)]
                w_c = float(z_c.size(0)) / float(n)
                if grad_on:
                    sh_c, aux_c, gm_c = _grad_checkpoint(
                        self._shared_delta_chunk,
                        z_c,
                        omega,
                        use_bf16,
                        use_reentrant=False,
                    )
                else:
                    sh_c, aux_c, gm_c = self._shared_delta_chunk(z_c, omega, use_bf16)
                shared_parts.append(sh_c)
                aux_acc = aux_acc + w_c * aux_c
                gmean_acc = gmean_acc + w_c * gm_c
            return torch.cat(shared_parts, dim=0), aux_acc, gmean_acc

        phi = self.spectral_keys(z_override)
        # Soft threshold from 合弦-局部互益复用.md: a = m * sigmoid((|m| - tau) / 0.06)
        gated = phi * torch.sigmoid((phi.abs() - self.bundle_tau.unsqueeze(0)) / 0.06)
        moe_delta, moe_aux = self.moe(gated)
        mixed = gated + 0.5 * moe_delta
        shared = (mixed @ self.write_U) @ self.write_V
        return shared, moe_aux, gated

    def effective_attributes(
        self, *, include_shared: bool = True
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return (means, quats, log_scales, opacity_logits, sh_coeffs, moe_aux, gated_bundles)."""
        n = self.num_gaussians
        if include_shared:
            shared, moe_aux, gated = self.shared_delta()
        else:
            shared = self.means.new_zeros((n, self.attr_dim))
            moe_aux = self.means.new_zeros(())
            gated = self.means.new_zeros((n, self.bundle_dim))

        total_delta = shared + self.delta_attr if self.use_sparse_delta else shared
        d_scale = total_delta[:, :3].clamp(-2.5, 2.5)
        d_op = total_delta[:, 3:4].clamp(-1.5, 1.5)
        d_sh = total_delta[:, 4:].view(n, self.k_sh, 3)

        base_sh = torch.cat((self.base_sh_dc, self.base_sh_rest), dim=1) if self.k_sh > 1 else self.base_sh_dc
        log_scales = (self.base_log_scales + d_scale).clamp(-10.0, 4.5)
        opacity_logits = (self.base_opacity_logits + d_op).clamp(-8.0, 8.0)
        sh_coeffs = base_sh + d_sh
        return self.means, self.quats, log_scales, opacity_logits, sh_coeffs, moe_aux, gated

    def effective_attributes_subset(
        self, indices: Tensor, *, include_shared: bool = True
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Evaluate latent field attributes STRICTLY on Gaussian subset `indices` (scales to millions)."""
        m = indices.numel()
        if m == 0:
            dev = self.means.device
            return (
                torch.zeros((0, 3), device=dev),
                torch.zeros((0, 4), device=dev),
                torch.zeros((0, 3), device=dev),
                torch.zeros((0, 1), device=dev),
                torch.zeros((0, self.k_sh, 3), device=dev),
                torch.zeros((), device=dev),
                torch.zeros((0, self.bundle_dim), device=dev),
            )

        idx = indices.to(device=self.means.device, dtype=torch.long)
        if include_shared:
            shared, moe_aux, gated = self.shared_delta(z_override=self.z_raw[idx])
        else:
            shared = self.means.new_zeros((m, self.attr_dim))
            moe_aux = self.means.new_zeros(())
            gated = self.means.new_zeros((m, self.bundle_dim))

        total_delta = shared + self.delta_attr[idx] if self.use_sparse_delta else shared
        d_scale = total_delta[:, :3].clamp(-2.5, 2.5)
        d_op = total_delta[:, 3:4].clamp(-1.5, 1.5)
        d_sh = total_delta[:, 4:].view(m, self.k_sh, 3)

        base_dc = self.base_sh_dc[idx]
        base_sh = torch.cat((base_dc, self.base_sh_rest[idx]), dim=1) if self.k_sh > 1 else base_dc
        log_scales = (self.base_log_scales[idx] + d_scale).clamp(-10.0, 4.5)
        opacity_logits = (self.base_opacity_logits[idx] + d_op).clamp(-8.0, 8.0)
        sh_coeffs = base_sh + d_sh
        return self.means[idx], self.quats[idx], log_scales, opacity_logits, sh_coeffs, moe_aux, gated

    def effective_attributes_for_view(
        self,
        T_w2c: Tensor,
        K: Tensor,
        width: int,
        height: int,
        *,
        margin: float = 0.35,
        include_shared: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Frustum-culled latent write evaluation: evaluates MoE + W_shared ONLY on view-visible Gaussians."""
        with torch.no_grad():
            R = T_w2c[:3, :3].float()
            t = T_w2c[:3, 3].float()
            p_cam = self.means.float() @ R.t() + t
            z_all = p_cam[:, 2]
            z_safe = z_all.clamp_min(0.05)
            fx, fy, cx, cy = K[0, 0].float(), K[1, 1].float(), K[0, 2].float(), K[1, 2].float()
            u = fx * (p_cam[:, 0] / z_safe) + cx
            v = fy * (p_cam[:, 1] / z_safe) + cy
            near_keep = z_all < 0.8
            in_box = (
                (u >= -margin * float(width))
                & (u <= (1.0 + margin) * float(width))
                & (v >= -margin * float(height))
                & (v <= (1.0 + margin) * float(height))
            )
            active_idx = ((z_all > 0.05) & (near_keep | in_box)).nonzero(as_tuple=False).squeeze(-1)

        m_a, q_a, ls_a, op_a, sh_a, moe_aux, gated_a = self.effective_attributes_subset(
            active_idx, include_shared=include_shared
        )
        return active_idx, m_a, q_a, ls_a, op_a, sh_a, moe_aux, gated_a, z_all.detach()

    def effective_attributes_for_views(
        self,
        T_batch: Tensor,
        K_batch: Tensor,
        width: int,
        height: int,
        *,
        margin: float = 0.35,
        include_shared: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Union frustum-culled latent write evaluation across C views simultaneously."""
        T_b = T_batch.unsqueeze(0) if T_batch.ndim == 2 else T_batch
        c = T_b.size(0)
        K_b = K_batch.unsqueeze(0).expand(c, 3, 3) if K_batch.ndim == 2 else K_batch
        with torch.no_grad():
            R = T_b[:, :3, :3].float()
            t = T_b[:, :3, 3].float()
            p_cam = torch.einsum("cij,nj->cni", R, self.means.float()) + t.unsqueeze(1)  # [C, N, 3]
            z_all = p_cam[..., 2]
            z_safe = z_all.clamp_min(0.05)
            fx = K_b[:, 0, 0].float().unsqueeze(1)
            fy = K_b[:, 1, 1].float().unsqueeze(1)
            cx = K_b[:, 0, 2].float().unsqueeze(1)
            cy = K_b[:, 1, 2].float().unsqueeze(1)
            u = fx * (p_cam[..., 0] / z_safe) + cx
            v = fy * (p_cam[..., 1] / z_safe) + cy
            near_keep = z_all < 0.8
            in_box = (
                (u >= -margin * float(width))
                & (u <= (1.0 + margin) * float(width))
                & (v >= -margin * float(height))
                & (v <= (1.0 + margin) * float(height))
            )
            union_mask = ((z_all > 0.05) & (near_keep | in_box)).any(dim=0)
            active_idx = union_mask.nonzero(as_tuple=False).squeeze(-1)

        m_a, q_a, ls_a, op_a, sh_a, moe_aux, gated_a = self.effective_attributes_subset(
            active_idx, include_shared=include_shared
        )
        return active_idx, m_a, q_a, ls_a, op_a, sh_a, moe_aux, gated_a, z_all.detach()

    def effective_bundle_count(self, gated: Tensor) -> Tensor:
        """Compute effective bundle count N_eff = (sum q)^2 / sum(q^2) using col output weight norms."""
        col_norm = self.write_U.norm(dim=-1).clamp_min(1e-6)  # [bundle_dim]
        q = (gated.abs() * col_norm.unsqueeze(0)).mean(dim=0)  # [bundle_dim]
        s1 = q.sum().clamp_min(1e-8)
        s2 = q.square().sum().clamp_min(1e-12)
        return (s1 * s1) / s2

    def view_pose_w2c(self, view_idx: int) -> Tensor:
        xi = torch.cat((self.cam_rotvec[view_idx], self.cam_trans[view_idx]), dim=0)
        return se3_exp(xi)

    def view_poses_w2c_batch(self, view_indices: list[int] | Tensor) -> Tensor:
        idx = torch.as_tensor(view_indices, device=self.cam_rotvec.device, dtype=torch.long)
        xi = torch.cat((self.cam_rotvec[idx], self.cam_trans[idx]), dim=-1)
        return se3_exp(xi)

    @torch.no_grad()
    def set_view_pose_w2c(self, view_idx: int, T_w2c: Tensor, *, admitted: bool = True) -> None:
        from .geometry import se3_log

        xi = se3_log(T_w2c.to(self.cam_rotvec.device, dtype=torch.float32))
        self.cam_rotvec[view_idx].copy_(xi[:3])
        self.cam_trans[view_idx].copy_(xi[3:6])
        self.view_admitted[view_idx] = admitted

    def view_K(self, width: int, height: int) -> Tensor:
        f = torch.exp(self.log_focal[0].clamp(math.log(20.0), math.log(10000.0)))
        zero = f.new_zeros(())
        one = f.new_ones(())
        row0 = torch.stack((f, zero, torch.full_like(f, 0.5 * float(width))))
        row1 = torch.stack((zero, f, torch.full_like(f, 0.5 * float(height))))
        row2 = torch.stack((zero, zero, one))
        return torch.stack((row0, row1, row2), dim=0)

    def apply_view_exposure(self, rgb_hwc: Tensor, view_idx: int) -> Tensor:
        if not self.use_exposure:
            return rgb_hwc
        gain = self.exp_gain[view_idx].clamp(0.5, 1.8).view(1, 1, 3)
        bias = self.exp_bias[view_idx].clamp(-0.35, 0.35).view(1, 1, 3)
        return (rgb_hwc * gain + bias).clamp(0.0, 1.0)

    def apply_views_exposure(self, rgb_bhwc: Tensor, view_indices: list[int] | Tensor) -> Tensor:
        if not self.use_exposure:
            return rgb_bhwc
        idx = torch.as_tensor(view_indices, device=self.exp_gain.device, dtype=torch.long)
        gain = self.exp_gain[idx].clamp(0.5, 1.8).view(-1, 1, 1, 3)
        bias = self.exp_bias[idx].clamp(-0.35, 0.35).view(-1, 1, 1, 3)
        return (rgb_bhwc * gain + bias).clamp(0.0, 1.0)

    def view_valid_map(self, view_idx: int, height: int, width: int) -> Tensor:
        if not self.use_transient_mask:
            return torch.ones((height, width), device=self.means.device, dtype=torch.float32)
        prob_low = torch.sigmoid(self.transient_logits[view_idx : view_idx + 1])
        up = F.interpolate(prob_low, size=(height, width), mode="bilinear", align_corners=False)
        return up[0, 0]

    def views_valid_map(self, view_indices: list[int] | Tensor, height: int, width: int) -> Tensor | None:
        if not self.use_transient_mask:
            return None
        idx = torch.as_tensor(view_indices, device=self.transient_logits.device, dtype=torch.long)
        prob_low = torch.sigmoid(self.transient_logits[idx])
        up = F.interpolate(prob_low, size=(height, width), mode="bilinear", align_corners=False)
        return up[:, 0]

    @torch.no_grad()
    def bake_to_standard_gaussians(self, *, chunk_size: int = 65536) -> dict[str, Tensor]:
        """Fold latent shared write field into standard 3DGS parameters in bounded chunks (zero inference overhead)."""
        n = self.num_gaussians
        if n <= chunk_size:
            means, quats, log_scales, opacity_logits, sh_coeffs, _, _ = self.effective_attributes(include_shared=True)
            qn = quats / torch.sqrt((quats * quats).sum(dim=-1, keepdim=True) + 1e-12)
            return {
                "means": means.detach().clone(),
                "quats": qn.detach().clone(),
                "log_scales": log_scales.detach().clone(),
                "opacity_logits": opacity_logits.detach().clone(),
                "sh_dc": sh_coeffs[:, :1, :].detach().clone(),
                "sh_rest": sh_coeffs[:, 1:, :].detach().clone(),
            }

        dev = self.means.device
        out_parts: dict[str, list[Tensor]] = {
            "means": [],
            "quats": [],
            "log_scales": [],
            "opacity_logits": [],
            "sh_dc": [],
            "sh_rest": [],
        }
        for s0 in range(0, n, chunk_size):
            idx = torch.arange(s0, min(n, s0 + chunk_size), device=dev, dtype=torch.long)
            m, q, ls, op, sh, _, _ = self.effective_attributes_subset(idx, include_shared=True)
            qn = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-12)
            out_parts["means"].append(m.detach())
            out_parts["quats"].append(qn.detach())
            out_parts["log_scales"].append(ls.detach())
            out_parts["opacity_logits"].append(op.detach())
            out_parts["sh_dc"].append(sh[:, :1, :].detach())
            out_parts["sh_rest"].append(sh[:, 1:, :].detach())
        return {k: torch.cat(v, dim=0) for k, v in out_parts.items()}

    @torch.no_grad()
    def extract_interior_baked(
        self, bbox_min: Tensor, bbox_max: Tensor, *, chunk_size: int = 65536
    ) -> dict[str, Tensor]:
        """Bake ONLY Gaussians strictly inside [bbox_min, bbox_max) in chunks onto CPU RAM."""
        m_cpu = self.means.detach().cpu()
        bmin = bbox_min.detach().cpu().view(1, 3)
        bmax = bbox_max.detach().cpu().view(1, 3)
        inside = ((m_cpu >= bmin) & (m_cpu < bmax)).all(dim=-1)
        in_idx = inside.nonzero(as_tuple=False).squeeze(-1)
        if in_idx.numel() == 0:
            return {
                "means": torch.zeros((0, 3), dtype=torch.float32),
                "quats": torch.zeros((0, 4), dtype=torch.float32),
                "log_scales": torch.zeros((0, 3), dtype=torch.float32),
                "opacity_logits": torch.zeros((0, 1), dtype=torch.float32),
                "sh_dc": torch.zeros((0, 1, 3), dtype=torch.float32),
                "sh_rest": torch.zeros((0, max(0, self.k_sh - 1), 3), dtype=torch.float32),
            }

        dev = self.means.device
        out_parts: dict[str, list[Tensor]] = {
            "means": [],
            "quats": [],
            "log_scales": [],
            "opacity_logits": [],
            "sh_dc": [],
            "sh_rest": [],
        }
        for s0 in range(0, in_idx.numel(), chunk_size):
            idx = in_idx[s0 : s0 + chunk_size].to(dev)
            m, q, ls, op, sh, _, _ = self.effective_attributes_subset(idx, include_shared=True)
            qn = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-12)
            out_parts["means"].append(m.detach().cpu())
            out_parts["quats"].append(qn.detach().cpu())
            out_parts["log_scales"].append(ls.detach().cpu())
            out_parts["opacity_logits"].append(op.detach().cpu())
            out_parts["sh_dc"].append(sh[:, :1, :].detach().cpu())
            out_parts["sh_rest"].append(sh[:, 1:, :].detach().cpu())
        return {k: torch.cat(v, dim=0) for k, v in out_parts.items()}

    def per_gaussian_parameters(self) -> list[nn.Parameter]:
        """Exact ordered list of per-Gaussian tensors resized during add/ADC."""
        params = [
            self.means,
            self.quats,
            self.base_log_scales,
            self.base_opacity_logits,
            self.base_sh_dc,
            self.base_sh_rest,
            self.z_raw,
        ]
        if self.use_sparse_delta:
            params.append(self.delta_attr)
        return params

    def gaussian_parameters(self) -> list[nn.Parameter]:
        return [
            *self.per_gaussian_parameters(),
            self.omega_P,
            self.omega_Q,
            self.bundle_tau,
            *list(self.moe.parameters()),
            self.write_U,
            self.write_V,
        ]

    def camera_parameters(self) -> list[nn.Parameter]:
        params = [self.cam_rotvec, self.cam_trans, self.log_focal]
        if self.use_exposure:
            params.extend([self.exp_gain, self.exp_bias])
        if self.use_transient_mask:
            params.append(self.transient_logits)
        return params

    @torch.no_grad()
    def _replace_gaussian_tensors(
        self,
        means: Tensor,
        quats: Tensor,
        log_scales: Tensor,
        opacity_logits: Tensor,
        sh_dc: Tensor,
        sh_rest: Tensor,
        z_raw: Tensor,
        delta_attr: Tensor,
    ) -> None:
        self.means = nn.Parameter(means.detach().float())
        self.quats = nn.Parameter(quats.detach().float())
        self.base_log_scales = nn.Parameter(log_scales.detach().float())
        self.base_opacity_logits = nn.Parameter(opacity_logits.detach().float().reshape(-1, 1))
        self.base_sh_dc = nn.Parameter(sh_dc.detach().float())
        self.base_sh_rest = nn.Parameter(sh_rest.detach().float())
        self.z_raw = nn.Parameter(z_raw.detach().float())
        if self.use_sparse_delta:
            self.delta_attr = nn.Parameter(delta_attr.detach().float())
        else:
            self.delta_attr = nn.Parameter(
                torch.zeros((0, self.attr_dim), device=means.device, dtype=torch.float32),
                requires_grad=False,
            )

    @torch.no_grad()
    def add_gaussians(
        self,
        new_means: Tensor,
        new_quats: Tensor,
        new_log_scales: Tensor,
        new_opacity_logits: Tensor,
        new_sh_dc: Tensor,
        *,
        max_gaussians: int,
    ) -> int:
        from .spatial import assign_neighbor_indices_hash

        room = max(0, max_gaussians - self.num_gaussians)
        if room == 0 or new_means.size(0) == 0:
            return 0
        if new_means.size(0) > room:
            new_means = new_means[:room]
            new_quats = new_quats[:room]
            new_log_scales = new_log_scales[:room]
            new_opacity_logits = new_opacity_logits[:room]
            new_sh_dc = new_sh_dc[:room]

        k_add = new_means.size(0)
        dev = self.means.device
        # Assign latent addresses near existing spatial neighbors via O(N) spatial hashing!
        if self.num_gaussians >= 1:
            nn_i = assign_neighbor_indices_hash(new_means.to(dev), self.means.data)
            z_add = self.z_raw[nn_i] + 0.05 * torch.randn((k_add, self.addr_dim), device=dev)
        else:
            z_add = torch.randn((k_add, self.addr_dim), device=dev)

        sh_rest_add = torch.zeros((k_add, max(0, self.k_sh - 1), 3), device=dev, dtype=torch.float32)
        delta_add = (
            torch.zeros((k_add, self.attr_dim), device=dev, dtype=torch.float32)
            if self.use_sparse_delta
            else self.delta_attr
        )

        self._replace_gaussian_tensors(
            torch.cat((self.means, new_means.to(dev)), dim=0),
            torch.cat((self.quats, new_quats.to(dev)), dim=0),
            torch.cat((self.base_log_scales, new_log_scales.to(dev)), dim=0),
            torch.cat((self.base_opacity_logits, new_opacity_logits.reshape(-1, 1).to(dev)), dim=0),
            torch.cat((self.base_sh_dc, new_sh_dc.reshape(-1, 1, 3).to(dev)), dim=0),
            torch.cat((self.base_sh_rest, sh_rest_add), dim=0),
            torch.cat((self.z_raw, z_add), dim=0),
            torch.cat((self.delta_attr, delta_add), dim=0) if self.use_sparse_delta else self.delta_attr,
        )
        return k_add

    @torch.no_grad()
    def damp_effective_opacity(self, max_logit: float = -1.6, min_logit: float = -3.0) -> None:
        """Reset shared/sparse opacity offsets and clamp base logits strictly above gsplat's 1/255 cull cliff."""
        self.write_V.data[:, 3].zero_()
        if self.use_sparse_delta and self.delta_attr.numel() > 0:
            self.delta_attr.data[:, 3].zero_()
        self.base_opacity_logits.data.clamp_(min=min_logit, max=max_logit)

    @torch.no_grad()
    def apply_adc_step(
        self,
        *,
        split_mask: Tensor,
        clone_mask: Tensor,
        keep_mask: Tensor,
        max_gaussians: int,
        priority_score: Tensor | None = None,
    ) -> dict[str, object]:
        """Prune dead Gaussians, clone under-reconstructed ones, and split large high-conflict ones."""
        from .geometry import quat_to_rotmat

        n_orig = self.num_gaussians
        # Always keep at least 64 Gaussians
        if int(keep_mask.sum().item()) < min(64, n_orig):
            keep_mask = torch.ones(n_orig, dtype=torch.bool, device=self.means.device)

        n_keep = int(keep_mask.sum().item())
        room_net = max(0, max_gaussians - n_keep)
        all_split = (split_mask & keep_mask).nonzero(as_tuple=False).squeeze(-1)
        all_clone = (clone_mask & keep_mask & (~split_mask)).nonzero(as_tuple=False).squeeze(-1)

        if priority_score is not None:
            if len(all_split) > 1:
                order_s = torch.argsort(priority_score[all_split], descending=True)
                all_split = all_split[order_s]
            if len(all_clone) > 1:
                order_c = torch.argsort(priority_score[all_clone], descending=True)
                all_clone = all_clone[order_c]

        n_split = min(len(all_split), room_net)
        n_clone = min(len(all_clone), room_net - n_split)
        split_idx = all_split[:n_split]
        clone_idx = all_clone[:n_clone]

        surv_mask = keep_mask.clone()
        if n_split > 0:
            surv_mask[split_idx] = False
        surv_idx = surv_mask.nonzero(as_tuple=False).squeeze(-1)

        parts_m = [self.means[surv_idx]]
        parts_q = [self.quats[surv_idx]]
        parts_s = [self.base_log_scales[surv_idx]]
        parts_o = [self.base_opacity_logits[surv_idx]]
        parts_dc = [self.base_sh_dc[surv_idx]]
        parts_rest = [self.base_sh_rest[surv_idx]]
        parts_z = [self.z_raw[surv_idx]]
        parts_d = [self.delta_attr[surv_idx]] if self.use_sparse_delta else []

        if n_clone > 0:
            parts_m.append(self.means[clone_idx])
            parts_q.append(self.quats[clone_idx])
            parts_s.append(self.base_log_scales[clone_idx])
            parts_o.append(self.base_opacity_logits[clone_idx])
            parts_dc.append(self.base_sh_dc[clone_idx])
            parts_rest.append(self.base_sh_rest[clone_idx])
            parts_z.append(self.z_raw[clone_idx])
            if self.use_sparse_delta:
                parts_d.append(self.delta_attr[clone_idx])

        if n_split > 0:
            Rm = quat_to_rotmat(self.quats[split_idx])
            sc = torch.exp(self.base_log_scales[split_idx])
            # Offset along principal axis of Gaussian ellipsoid
            major_axis = sc.argmax(dim=-1)
            local_off = torch.zeros_like(sc)
            local_off[torch.arange(n_split, device=sc.device), major_axis] = 0.5 * sc[
                torch.arange(n_split, device=sc.device), major_axis
            ]
            world_off = torch.bmm(Rm, local_off.unsqueeze(-1)).squeeze(-1)
            new_ls = (self.base_log_scales[split_idx] - math.log(1.6)).clamp_min(-9.0)
            for sign in (-1.0, 1.0):
                parts_m.append(self.means[split_idx] + sign * world_off)
                parts_q.append(self.quats[split_idx])
                parts_s.append(new_ls)
                parts_o.append(self.base_opacity_logits[split_idx])
                parts_dc.append(self.base_sh_dc[split_idx])
                parts_rest.append(self.base_sh_rest[split_idx])
                parts_z.append(self.z_raw[split_idx] + 0.03 * torch.randn_like(self.z_raw[split_idx]))
                if self.use_sparse_delta:
                    parts_d.append(self.delta_attr[split_idx])

        self._replace_gaussian_tensors(
            torch.cat(parts_m, dim=0),
            torch.cat(parts_q, dim=0),
            torch.cat(parts_s, dim=0),
            torch.cat(parts_o, dim=0),
            torch.cat(parts_dc, dim=0),
            torch.cat(parts_rest, dim=0),
            torch.cat(parts_z, dim=0),
            torch.cat(parts_d, dim=0) if self.use_sparse_delta else self.delta_attr,
        )
        return {
            "pruned": int((~keep_mask).sum().item()),
            "cloned": int(n_clone),
            "split": int(n_split),
            "total": self.num_gaussians,
            "surv_idx": surv_idx,
            "n_added": int(n_clone + 2 * n_split),
        }
