"""AnchorLatentGaussianField: true JSTP §6.6 anchor-latent compression (A anchors -> A*K child Gaussians)."""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..core.geometry import se3_exp, se3_log
from .explicit import ExplicitGaussianField, sh_coeff_count


class AnchorLatentGaussianField(nn.Module):
    """True JSTP §6.6 compressed representation: N_anchor anchors decode k_children Gaussians each via shared spectral write head."""

    field_type: str = "anchor_latent"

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
        sh_degree: int = 3,
        k_children: int = 8,
        latent_dim: int = 24,
        spec_dim: int = 32,
        omega_rank: int = 8,
        use_exposure: bool = False,
        k1: float = 0.0,
        k2: float = 0.0,
        seed: int = 42,
    ):
        super().__init__()
        dev = means.device
        self.num_views = int(num_views)
        self.sh_degree = int(sh_degree)
        self.k_sh = sh_coeff_count(self.sh_degree)
        self.k_children = max(2, int(k_children))
        self.latent_dim = int(latent_dim)
        self.spec_dim = int(spec_dim)
        self.omega_rank = min(int(omega_rank), self.latent_dim, self.spec_dim)
        self.use_exposure = bool(use_exposure)

        # Subsample input points into spatial anchors (or keep all when small)
        n_in = int(means.size(0))
        stride = max(1, self.k_children // 2) if n_in >= 4 * self.k_children else 1
        a_idx = torch.arange(0, n_in, stride, device=dev, dtype=torch.long)
        n_anc = int(a_idx.numel())

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        self.anchor_means = nn.Parameter(means.detach().float()[a_idx].clone())
        self.anchor_log_scales = nn.Parameter(log_scales.detach().float()[a_idx].clone())
        self.anchor_opacity_logits = nn.Parameter(opacity_logits.detach().float().reshape(-1, 1)[a_idx].clone())
        self.anchor_sh_dc = nn.Parameter(sh_dc.detach().float().reshape(n_in, 1, 3)[a_idx].clone())
        self.anchor_z = nn.Parameter((torch.randn((n_anc, self.latent_dim), generator=gen) * 0.25).to(dev))

        # Compact relative child offsets in local anchor scale units [A, K, 3]
        off_init = (torch.randn((n_anc, self.k_children, 3), generator=gen) * 0.35).to(dev)
        self.child_offsets = nn.Parameter(off_init)

        # Shared spectral address field Omega = Omega_0 + P @ Q^T + soft bundle threshold + 2-layer write head
        omega0 = torch.randn((self.latent_dim, self.spec_dim), generator=gen) * math.sqrt(2.0 / self.latent_dim)
        self.register_buffer("omega0", omega0.to(dev))
        self.omega_P = nn.Parameter(torch.zeros((self.latent_dim, self.omega_rank), device=dev, dtype=torch.float32))
        q_orth, _ = torch.linalg.qr(torch.randn((self.spec_dim, self.omega_rank), generator=gen))
        self.omega_Q = nn.Parameter(q_orth.to(dev))
        self.bundle_dim = self.spec_dim * 2
        self.bundle_tau = nn.Parameter(torch.full((self.bundle_dim,), -0.18, device=dev, dtype=torch.float32))

        # Per-child decoded attributes: d_quat(4) + d_log_scale(3) + d_op(1) + d_sh_dc(3) + sh_rest(3*(k_sh-1))
        self.child_attr_dim = 4 + 3 + 1 + 3 * self.k_sh
        hidden = max(64, self.bundle_dim)
        self.head_fc1 = nn.Linear(self.bundle_dim, hidden)
        self.head_fc2 = nn.Linear(hidden, self.k_children * self.child_attr_dim)
        nn.init.zeros_(self.head_fc2.weight)
        nn.init.zeros_(self.head_fc2.bias)

        # Camera states
        self.cam_rotvec = nn.Parameter(torch.zeros((self.num_views, 3), device=dev, dtype=torch.float32))
        self.cam_trans = nn.Parameter(torch.zeros((self.num_views, 3), device=dev, dtype=torch.float32))
        self.log_focal = nn.Parameter(torch.tensor([math.log(max(10.0, float(init_focal)))], device=dev, dtype=torch.float32))
        self.register_buffer("distortion", torch.tensor([float(k1), float(k2)], device=dev, dtype=torch.float32))
        self.register_buffer("view_admitted", torch.zeros(self.num_views, dtype=torch.bool, device=dev))
        self.exp_gain = nn.Parameter(torch.ones((self.num_views, 3), device=dev, dtype=torch.float32))
        self.exp_bias = nn.Parameter(torch.zeros((self.num_views, 3), device=dev, dtype=torch.float32))

    @property
    def num_anchors(self) -> int:
        return int(self.anchor_means.size(0))

    @property
    def num_gaussians(self) -> int:
        return self.num_anchors * self.k_children

    @property
    def means(self) -> nn.Parameter:
        return self.anchor_means

    def _decode_anchors(
        self, anc_idx: Tensor | None = None, *, sh_degree_override: int | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if anc_idx is None:
            am = self.anchor_means
            als = self.anchor_log_scales
            aop = self.anchor_opacity_logits
            adc = self.anchor_sh_dc
            az = self.anchor_z
            coff = self.child_offsets
        else:
            am = self.anchor_means[anc_idx]
            als = self.anchor_log_scales[anc_idx]
            aop = self.anchor_opacity_logits[anc_idx]
            adc = self.anchor_sh_dc[anc_idx]
            az = self.anchor_z[anc_idx]
            coff = self.child_offsets[anc_idx]

        a = int(am.size(0))
        k = self.k_children
        if a == 0:
            dev = am.device
            return (
                torch.zeros((0, 3), device=dev),
                torch.zeros((0, 4), device=dev),
                torch.zeros((0, 3), device=dev),
                torch.zeros((0, 1), device=dev),
                torch.zeros((0, self.k_sh, 3), device=dev),
            )

        omega = self.omega0 + self.omega_P @ self.omega_Q.t()
        proj = F.normalize(az, dim=-1) @ omega
        phi = torch.cat((torch.sin(proj), torch.cos(proj)), dim=-1) / math.sqrt(float(self.spec_dim))
        gated = phi * torch.sigmoid((phi.abs() - self.bundle_tau.unsqueeze(0)) / 0.06)
        raw = self.head_fc2(F.silu(self.head_fc1(gated))).view(a, k, self.child_attr_dim)

        d_quat = raw[..., :4]
        d_ls = raw[..., 4:7].clamp(-2.5, 2.5)
        d_op = raw[..., 7:8].clamp(-3.0, 3.0)
        d_sh = raw[..., 8:].view(a, k, self.k_sh, 3)

        # Anchor-local child positions scaled by anchor spatial extent
        anc_sc = torch.exp(als.clamp(-10.0, 4.5)).unsqueeze(1)  # [A, 1, 3]
        c_means = (am.unsqueeze(1) + coff.clamp(-3.0, 3.0) * anc_sc).reshape(a * k, 3)

        q_base = am.new_tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 4)
        c_quats = (q_base + d_quat).reshape(a * k, 4)
        c_ls = (als.unsqueeze(1) - math.log(float(k) ** (1.0 / 3.0)) + d_ls).clamp(-10.0, 4.5).reshape(a * k, 3)
        c_op = (aop.unsqueeze(1) + d_op).clamp(-8.0, 8.0).reshape(a * k, 1)

        deg = self.sh_degree if sh_degree_override is None else min(self.sh_degree, max(0, int(sh_degree_override)))
        k_need = min(self.k_sh, sh_coeff_count(deg))
        sh_dc_c = adc.unsqueeze(1) + d_sh[:, :, :1, :]
        if k_need <= 1:
            c_sh = sh_dc_c.reshape(a * k, 1, 3)
        else:
            c_sh = torch.cat((sh_dc_c, d_sh[:, :, 1:k_need, :]), dim=2).reshape(a * k, k_need, 3)
        return c_means, c_quats, c_ls, c_op, c_sh

    def render_attributes(self, *, sh_degree_override: int | None = None):
        return self._decode_anchors(None, sh_degree_override=sh_degree_override)

    def render_attributes_for_views(
        self,
        T_batch: Tensor,
        K_batch: Tensor,
        width: int,
        height: int,
        *,
        margin: float = 0.35,
        sh_degree_override: int | None = None,
    ) -> tuple[Tensor | None, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Frustum-cull at anchor granularity before decoding child Gaussians."""
        T_b = T_batch.unsqueeze(0) if T_batch.ndim == 2 else T_batch
        c = T_b.size(0)
        K_b = K_batch.unsqueeze(0).expand(c, 3, 3) if K_batch.ndim == 2 else K_batch
        with torch.no_grad():
            p_cam = torch.einsum("cij,aj->cai", T_b[:, :3, :3].float(), self.anchor_means.float()) + T_b[:, :3, 3].float().unsqueeze(1)
            z = p_cam[..., 2]
            z_safe = z.clamp_min(0.05)
            u = K_b[:, 0, 0].float().unsqueeze(1) * (p_cam[..., 0] / z_safe) + K_b[:, 0, 2].float().unsqueeze(1)
            v = K_b[:, 1, 1].float().unsqueeze(1) * (p_cam[..., 1] / z_safe) + K_b[:, 1, 2].float().unsqueeze(1)
            in_view = (z > 0.05) & ((z < 0.8) | ((u >= -margin * width) & (u <= (1.0 + margin) * width) & (v >= -margin * height) & (v <= (1.0 + margin) * height)))
            anc_idx = in_view.any(dim=0).nonzero(as_tuple=False).squeeze(-1)
        m, q, ls, op, sh = self._decode_anchors(anc_idx, sh_degree_override=sh_degree_override)
        return anc_idx, m, q, ls, op, sh

    def view_pose_w2c(self, view_idx: int) -> Tensor:
        return se3_exp(torch.cat((self.cam_rotvec[view_idx], self.cam_trans[view_idx]), dim=0))

    def view_poses_w2c_batch(self, view_indices: list[int] | Tensor) -> Tensor:
        idx = torch.as_tensor(view_indices, device=self.cam_rotvec.device, dtype=torch.long)
        return se3_exp(torch.cat((self.cam_rotvec[idx], self.cam_trans[idx]), dim=-1))

    @torch.no_grad()
    def set_view_pose_w2c(self, view_idx: int, T_w2c: Tensor, *, admitted: bool = True) -> None:
        xi = se3_log(T_w2c.to(self.cam_rotvec.device, dtype=torch.float32))
        self.cam_rotvec[view_idx].copy_(xi[:3])
        self.cam_trans[view_idx].copy_(xi[3:6])
        self.view_admitted[view_idx] = admitted

    def view_K(self, width: int, height: int) -> Tensor:
        f = torch.exp(self.log_focal[0].clamp(math.log(20.0), math.log(10000.0)))
        zero, one = f.new_zeros(()), f.new_ones(())
        return torch.stack(
            (
                torch.stack((f, zero, torch.full_like(f, 0.5 * float(width)))),
                torch.stack((zero, f, torch.full_like(f, 0.5 * float(height)))),
                torch.stack((zero, zero, one)),
            ),
            dim=0,
        )

    def apply_view_exposure(self, rgb_hwc: Tensor, view_idx: int) -> Tensor:
        if not self.use_exposure:
            return rgb_hwc
        return (rgb_hwc * self.exp_gain[view_idx].clamp(0.5, 1.8).view(1, 1, 3) + self.exp_bias[view_idx].clamp(-0.35, 0.35).view(1, 1, 3)).clamp(0.0, 1.0)

    def apply_views_exposure(self, rgb_bhwc: Tensor, view_indices: list[int] | Tensor) -> Tensor:
        if not self.use_exposure:
            return rgb_bhwc
        idx = torch.as_tensor(view_indices, device=self.exp_gain.device, dtype=torch.long)
        return (rgb_bhwc * self.exp_gain[idx].clamp(0.5, 1.8).view(-1, 1, 1, 3) + self.exp_bias[idx].clamp(-0.35, 0.35).view(-1, 1, 1, 3)).clamp(0.0, 1.0)

    def per_anchor_parameters(self) -> list[nn.Parameter]:
        return [self.anchor_means, self.anchor_log_scales, self.anchor_opacity_logits, self.anchor_sh_dc, self.anchor_z, self.child_offsets]

    def per_gaussian_parameters(self) -> list[nn.Parameter]:
        return self.per_anchor_parameters()

    def gaussian_parameters(self) -> list[nn.Parameter]:
        return [
            *self.per_anchor_parameters(),
            self.omega_P,
            self.omega_Q,
            self.bundle_tau,
            *list(self.head_fc1.parameters()),
            *list(self.head_fc2.parameters()),
        ]

    @torch.no_grad()
    def replace_anchor_tensors(
        self,
        anchor_means: Tensor,
        anchor_log_scales: Tensor,
        anchor_opacity_logits: Tensor,
        anchor_sh_dc: Tensor,
        anchor_z: Tensor,
        child_offsets: Tensor,
    ) -> None:
        self.anchor_means = nn.Parameter(anchor_means.detach().float())
        self.anchor_log_scales = nn.Parameter(anchor_log_scales.detach().float())
        self.anchor_opacity_logits = nn.Parameter(anchor_opacity_logits.detach().float().reshape(-1, 1))
        self.anchor_sh_dc = nn.Parameter(anchor_sh_dc.detach().float().reshape(-1, 1, 3))
        self.anchor_z = nn.Parameter(anchor_z.detach().float())
        self.child_offsets = nn.Parameter(child_offsets.detach().float())

    @torch.no_grad()
    def bake_to_standard_gaussians(self, *, chunk_size: int = 8192) -> dict[str, Tensor]:
        """Decode all anchors in bounded chunks into standard 3DGS parameters (zero inference overhead)."""
        n_a = self.num_anchors
        dev = self.anchor_means.device
        out: dict[str, list[Tensor]] = {k: [] for k in ("means", "quats", "log_scales", "opacity_logits", "sh_dc", "sh_rest")}
        for s0 in range(0, n_a, max(1, int(chunk_size))):
            idx = torch.arange(s0, min(n_a, s0 + max(1, int(chunk_size))), device=dev, dtype=torch.long)
            m, q, ls, op, sh = self._decode_anchors(idx)
            qn = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-12)
            out["means"].append(m.detach())
            out["quats"].append(qn.detach())
            out["log_scales"].append(ls.detach())
            out["opacity_logits"].append(op.detach())
            out["sh_dc"].append(sh[:, :1, :].detach())
            out["sh_rest"].append(sh[:, 1:, :].detach())
        return {k: torch.cat(v, dim=0) for k, v in out.items()}

    @torch.no_grad()
    def bake_to_explicit(self) -> ExplicitGaussianField:
        """Convert anchor-latent field directly into an ExplicitGaussianField with identical rendering."""
        baked = self.bake_to_standard_gaussians()
        ef = ExplicitGaussianField(
            means=baked["means"],
            quats=baked["quats"],
            log_scales=baked["log_scales"],
            opacity_logits=baked["opacity_logits"],
            sh_dc=baked["sh_dc"],
            sh_rest=baked["sh_rest"],
            num_views=self.num_views,
            init_focal=float(torch.exp(self.log_focal[0]).item()),
            sh_degree=self.sh_degree,
            use_exposure=self.use_exposure,
            k1=float(self.distortion[0].item()),
            k2=float(self.distortion[1].item()),
        ).to(self.anchor_means.device)
        ef.cam_rotvec.data.copy_(self.cam_rotvec.data)
        ef.cam_trans.data.copy_(self.cam_trans.data)
        ef.log_focal.data.copy_(self.log_focal.data)
        ef.view_admitted.copy_(self.view_admitted)
        ef.exp_gain.data.copy_(self.exp_gain.data)
        ef.exp_bias.data.copy_(self.exp_bias.data)
        return ef

    @torch.no_grad()
    def extract_interior_baked(self, bbox_min: Tensor, bbox_max: Tensor, *, chunk_size: int = 8192) -> dict[str, Tensor]:
        baked = self.bake_to_standard_gaussians(chunk_size=chunk_size)
        m_cpu = baked["means"].cpu()
        bmin, bmax = bbox_min.detach().cpu().view(1, 3), bbox_max.detach().cpu().view(1, 3)
        in_idx = ((m_cpu >= bmin) & (m_cpu < bmax)).all(dim=-1).nonzero(as_tuple=False).squeeze(-1)
        return {k: v.cpu()[in_idx] for k, v in baked.items()}

    def checkpoint_payload_cpu(self) -> dict[str, Tensor]:
        return {
            "anchor_means": self.anchor_means.detach().cpu(),
            "anchor_log_scales": self.anchor_log_scales.detach().cpu(),
            "anchor_opacity_logits": self.anchor_opacity_logits.detach().cpu(),
            "anchor_sh_dc": self.anchor_sh_dc.detach().cpu(),
            "anchor_z": self.anchor_z.detach().cpu(),
            "child_offsets": self.child_offsets.detach().cpu(),
            "omega0": self.omega0.detach().cpu(),
            "omega_P": self.omega_P.detach().cpu(),
            "omega_Q": self.omega_Q.detach().cpu(),
            "bundle_tau": self.bundle_tau.detach().cpu(),
            "head_fc1_weight": self.head_fc1.weight.detach().cpu(),
            "head_fc1_bias": self.head_fc1.bias.detach().cpu(),
            "head_fc2_weight": self.head_fc2.weight.detach().cpu(),
            "head_fc2_bias": self.head_fc2.bias.detach().cpu(),
            "cam_rotvec": self.cam_rotvec.detach().cpu(),
            "cam_trans": self.cam_trans.detach().cpu(),
            "log_focal": self.log_focal.detach().cpu(),
            "distortion": self.distortion.detach().cpu(),
            "view_admitted": self.view_admitted.detach().cpu(),
            "exp_gain": self.exp_gain.detach().cpu(),
            "exp_bias": self.exp_bias.detach().cpu(),
        }

    @torch.no_grad()
    def load_checkpoint_payload(self, payload: dict[str, Tensor], device: torch.device) -> None:
        self.replace_anchor_tensors(
            payload["anchor_means"].to(device),
            payload["anchor_log_scales"].to(device),
            payload["anchor_opacity_logits"].to(device),
            payload["anchor_sh_dc"].to(device),
            payload["anchor_z"].to(device),
            payload["child_offsets"].to(device),
        )
        self.omega0.copy_(payload["omega0"].to(device))
        self.omega_P.data.copy_(payload["omega_P"].to(device))
        self.omega_Q.data.copy_(payload["omega_Q"].to(device))
        self.bundle_tau.data.copy_(payload["bundle_tau"].to(device))
        self.head_fc1.weight.data.copy_(payload["head_fc1_weight"].to(device))
        self.head_fc1.bias.data.copy_(payload["head_fc1_bias"].to(device))
        self.head_fc2.weight.data.copy_(payload["head_fc2_weight"].to(device))
        self.head_fc2.bias.data.copy_(payload["head_fc2_bias"].to(device))
        self.cam_rotvec.data.copy_(payload["cam_rotvec"].to(device))
        self.cam_trans.data.copy_(payload["cam_trans"].to(device))
        self.log_focal.data.copy_(payload["log_focal"].to(device))
        if "distortion" in payload:
            self.distortion.copy_(payload["distortion"].to(device))
        self.view_admitted.copy_(payload["view_admitted"].to(device))
        self.exp_gain.data.copy_(payload["exp_gain"].to(device))
        self.exp_bias.data.copy_(payload["exp_bias"].to(device))
