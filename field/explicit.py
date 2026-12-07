"""ExplicitGaussianField: default zero-VRAM-tax, zero-MLP explicit 3D Gaussian Splatting field."""
import math

import torch
from torch import Tensor, nn

from ..core.geometry import se3_exp, se3_log


def sh_coeff_count(sh_degree: int) -> int:
    return (int(sh_degree) + 1) ** 2


class ExplicitGaussianField(nn.Module):
    """Direct explicit 3DGS representation with camera poses, intrinsics, distortion metadata, and optional exposure."""

    field_type: str = "explicit"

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
        use_exposure: bool = False,
        k1: float = 0.0,
        k2: float = 0.0,
        sh_rest: Tensor | None = None,
    ):
        super().__init__()
        n = int(means.size(0))
        dev = means.device
        self.num_views = int(num_views)
        self.sh_degree = int(sh_degree)
        self.k_sh = sh_coeff_count(self.sh_degree)
        self.use_exposure = bool(use_exposure)

        self.means = nn.Parameter(means.detach().float().clone())
        self.quats = nn.Parameter(quats.detach().float().clone())
        self.log_scales = nn.Parameter(log_scales.detach().float().clone())
        self.opacity_logits = nn.Parameter(opacity_logits.detach().float().reshape(-1, 1).clone())
        self.sh_dc = nn.Parameter(sh_dc.detach().float().reshape(n, 1, 3).clone())
        if sh_rest is not None:
            self.sh_rest = nn.Parameter(sh_rest.detach().float().clone())
        else:
            self.sh_rest = nn.Parameter(
                torch.zeros((n, max(0, self.k_sh - 1), 3), device=dev, dtype=torch.float32)
            )

        # Camera states (geometry-locked by default during Stage 3 unless --refine-poses is requested)
        self.cam_rotvec = nn.Parameter(torch.zeros((self.num_views, 3), device=dev, dtype=torch.float32))
        self.cam_trans = nn.Parameter(torch.zeros((self.num_views, 3), device=dev, dtype=torch.float32))
        self.log_focal = nn.Parameter(torch.tensor([math.log(max(10.0, float(init_focal)))], device=dev, dtype=torch.float32))
        self.register_buffer("distortion", torch.tensor([float(k1), float(k2)], device=dev, dtype=torch.float32))
        self.register_buffer("view_admitted", torch.zeros(self.num_views, dtype=torch.bool, device=dev))

        self.exp_gain = nn.Parameter(torch.ones((self.num_views, 3), device=dev, dtype=torch.float32))
        self.exp_bias = nn.Parameter(torch.zeros((self.num_views, 3), device=dev, dtype=torch.float32))

    # Compatibility aliases for code/tests reading base_* attributes
    @property
    def base_log_scales(self) -> nn.Parameter:
        return self.log_scales

    @property
    def base_opacity_logits(self) -> nn.Parameter:
        return self.opacity_logits

    @property
    def base_sh_dc(self) -> nn.Parameter:
        return self.sh_dc

    @property
    def base_sh_rest(self) -> nn.Parameter:
        return self.sh_rest

    @property
    def num_gaussians(self) -> int:
        return int(self.means.size(0))

    @property
    def k1(self) -> float:
        return float(self.distortion[0].item())

    @property
    def k2(self) -> float:
        return float(self.distortion[1].item())

    def render_attributes(
        self,
        *,
        sh_degree_override: int | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return (means, quats, log_scales, opacity_logits, sh_coeffs) with zero MLP/gather tax."""
        deg = self.sh_degree if sh_degree_override is None else min(self.sh_degree, max(0, int(sh_degree_override)))
        if deg <= 0 or self.k_sh <= 1 or self.sh_rest.size(1) == 0:
            sh = self.sh_dc
        else:
            k_need = min(self.k_sh - 1, sh_coeff_count(deg) - 1, self.sh_rest.size(1))
            sh = torch.cat((self.sh_dc, self.sh_rest[:, :k_need, :]), dim=1)
        return (
            self.means,
            self.quats,
            self.log_scales.clamp(-10.0, 4.5),
            self.opacity_logits.clamp(-8.0, 8.0),
            sh,
        )

    def render_attributes_for_views(
        self,
        T_batch: Tensor,
        K_batch: Tensor,
        width: int,
        height: int,
        *,
        sh_degree_override: int | None = None,
        frustum_cull_min_n: int = 1_500_000,
        margin: float = 0.30,
    ) -> tuple[Tensor | None, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return render attributes; for >=1.5M Gaussians on crops/tiles, GPU frustum-cull before SH cat to save GBs of VRAM."""
        n = int(self.means.size(0))
        deg = self.sh_degree if sh_degree_override is None else min(self.sh_degree, max(0, int(sh_degree_override)))
        if n >= int(frustum_cull_min_n) and width > 0 and height > 0:
            with torch.no_grad():
                T_b = T_batch.unsqueeze(0) if T_batch.ndim == 2 else T_batch
                c = int(T_b.size(0))
                K_b = K_batch.unsqueeze(0).expand(c, 3, 3) if K_batch.ndim == 2 else K_batch
                m_det = self.means.detach().float()
                if c == 1:
                    pc = m_det @ T_b[0, :3, :3].float().t() + T_b[0, :3, 3].float().unsqueeze(0)
                    z = pc[:, 2]
                    z_safe = z.clamp_min(0.05)
                    u = K_b[0, 0, 0].float() * (pc[:, 0] / z_safe) + K_b[0, 0, 2].float()
                    v = K_b[0, 1, 1].float() * (pc[:, 1] / z_safe) + K_b[0, 1, 2].float()
                    keep = (z > 0.02) & (
                        (z < 1.2)
                        | ((u >= -margin * width) & (u <= (1.0 + margin) * width) & (v >= -margin * height) & (v <= (1.0 + margin) * height))
                    )
                else:
                    keep = torch.zeros(n, device=m_det.device, dtype=torch.bool)
                    for ci in range(c):
                        pc = m_det @ T_b[ci, :3, :3].float().t() + T_b[ci, :3, 3].float().unsqueeze(0)
                        z = pc[:, 2]
                        z_safe = z.clamp_min(0.05)
                        u = K_b[ci, 0, 0].float() * (pc[:, 0] / z_safe) + K_b[ci, 0, 2].float()
                        v = K_b[ci, 1, 1].float() * (pc[:, 1] / z_safe) + K_b[ci, 1, 2].float()
                        keep |= (z > 0.02) & (
                            (z < 1.2)
                            | ((u >= -margin * width) & (u <= (1.0 + margin) * width) & (v >= -margin * height) & (v <= (1.0 + margin) * height))
                        )
                n_keep = int(keep.sum().item())
            if 0 < n_keep < int(0.70 * n):
                active_idx = keep.nonzero(as_tuple=False).squeeze(-1)
                sh_dc_a = self.sh_dc[active_idx]
                if deg <= 0 or self.k_sh <= 1 or self.sh_rest.size(1) == 0:
                    sh_a = sh_dc_a
                else:
                    k_need = min(self.k_sh - 1, sh_coeff_count(deg) - 1, self.sh_rest.size(1))
                    sh_a = torch.cat((sh_dc_a, self.sh_rest[active_idx, :k_need, :]), dim=1)
                return (
                    active_idx,
                    self.means[active_idx],
                    self.quats[active_idx],
                    self.log_scales[active_idx].clamp(-10.0, 4.5),
                    self.opacity_logits[active_idx].clamp(-8.0, 8.0),
                    sh_a,
                )
        means, quats, ls, op, sh = self.render_attributes(sh_degree_override=sh_degree_override)
        return None, means, quats, ls, op, sh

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
        zero = f.new_zeros(())
        one = f.new_ones(())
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

    def per_gaussian_parameters(self) -> list[nn.Parameter]:
        return [self.means, self.quats, self.log_scales, self.opacity_logits, self.sh_dc, self.sh_rest]

    def gaussian_parameters(self) -> list[nn.Parameter]:
        return self.per_gaussian_parameters()

    def camera_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = [self.cam_rotvec, self.cam_trans, self.log_focal]
        if self.use_exposure:
            params.extend([self.exp_gain, self.exp_bias])
        return params

    @torch.no_grad()
    def replace_gaussian_tensors(
        self,
        means: Tensor,
        quats: Tensor,
        log_scales: Tensor,
        opacity_logits: Tensor,
        sh_dc: Tensor,
        sh_rest: Tensor,
    ) -> None:
        self.means = nn.Parameter(means.detach().float())
        self.quats = nn.Parameter(quats.detach().float())
        self.log_scales = nn.Parameter(log_scales.detach().float())
        self.opacity_logits = nn.Parameter(opacity_logits.detach().float().reshape(-1, 1))
        self.sh_dc = nn.Parameter(sh_dc.detach().float().reshape(-1, 1, 3))
        self.sh_rest = nn.Parameter(sh_rest.detach().float())

    @torch.no_grad()
    def bake_to_standard_gaussians(self, *, chunk_size: int = 65536) -> dict[str, Tensor]:
        """Return normalized standard 3DGS tensor dict (zero-overhead clone)."""
        qn = self.quats.detach()
        qn = qn / torch.sqrt((qn * qn).sum(dim=-1, keepdim=True) + 1e-12)
        return {
            "means": self.means.detach().clone(),
            "quats": qn.clone(),
            "log_scales": self.log_scales.detach().clamp(-10.0, 4.5).clone(),
            "opacity_logits": self.opacity_logits.detach().clamp(-8.0, 8.0).clone(),
            "sh_dc": self.sh_dc.detach().clone(),
            "sh_rest": self.sh_rest.detach().clone(),
        }

    @torch.no_grad()
    def extract_subset_baked_cpu(self, idx_cpu: Tensor) -> dict[str, Tensor]:
        if idx_cpu.numel() == 0:
            return {
                "means": torch.zeros((0, 3), dtype=torch.float32),
                "quats": torch.zeros((0, 4), dtype=torch.float32),
                "log_scales": torch.zeros((0, 3), dtype=torch.float32),
                "opacity_logits": torch.zeros((0, 1), dtype=torch.float32),
                "sh_dc": torch.zeros((0, 1, 3), dtype=torch.float32),
                "sh_rest": torch.zeros((0, max(0, self.k_sh - 1), 3), dtype=torch.float32),
            }
        idx = idx_cpu.to(self.means.device, dtype=torch.long)
        q = self.quats.detach()[idx]
        q = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-12)
        return {
            "means": self.means.detach()[idx].cpu(),
            "quats": q.cpu(),
            "log_scales": self.log_scales.detach()[idx].clamp(-10.0, 4.5).cpu(),
            "opacity_logits": self.opacity_logits.detach()[idx].clamp(-8.0, 8.0).cpu(),
            "sh_dc": self.sh_dc.detach()[idx].cpu(),
            "sh_rest": self.sh_rest.detach()[idx].cpu(),
        }

    @torch.no_grad()
    def extract_interior_baked(
        self, bbox_min: Tensor, bbox_max: Tensor, *, chunk_size: int = 65536
    ) -> dict[str, Tensor]:
        """Extract Gaussians strictly inside [bbox_min, bbox_max) onto CPU RAM."""
        m_cpu = self.means.detach().cpu()
        bmin, bmax = bbox_min.detach().cpu().view(1, 3), bbox_max.detach().cpu().view(1, 3)
        in_idx = ((m_cpu >= bmin) & (m_cpu < bmax)).all(dim=-1).nonzero(as_tuple=False).squeeze(-1)
        return self.extract_subset_baked_cpu(in_idx)

    @torch.no_grad()
    def checkpoint_payload_cpu(self) -> dict:
        return {
            "field_type": self.field_type,
            "num_views": self.num_views,
            "sh_degree": self.sh_degree,
            "means": self.means.detach().cpu(),
            "quats": self.quats.detach().cpu(),
            "log_scales": self.log_scales.detach().cpu(),
            "opacity_logits": self.opacity_logits.detach().cpu(),
            "sh_dc": self.sh_dc.detach().cpu(),
            "sh_rest": self.sh_rest.detach().cpu(),
            "cam_rotvec": self.cam_rotvec.detach().cpu(),
            "cam_trans": self.cam_trans.detach().cpu(),
            "log_focal": self.log_focal.detach().cpu(),
            "distortion": self.distortion.detach().cpu(),
            "view_admitted": self.view_admitted.detach().cpu(),
            "exp_gain": self.exp_gain.detach().cpu(),
            "exp_bias": self.exp_bias.detach().cpu(),
        }

    @torch.no_grad()
    def load_checkpoint_payload(self, ck: dict, dev: torch.device) -> None:
        self.replace_gaussian_tensors(
            ck["means"].to(dev),
            ck["quats"].to(dev),
            ck["log_scales"].to(dev),
            ck["opacity_logits"].to(dev),
            ck["sh_dc"].to(dev),
            ck["sh_rest"].to(dev),
        )
        self.cam_rotvec.data.copy_(ck["cam_rotvec"].to(dev))
        self.cam_trans.data.copy_(ck["cam_trans"].to(dev))
        self.log_focal.data.copy_(ck["log_focal"].to(dev))
        if "distortion" in ck:
            self.distortion.copy_(ck["distortion"].to(dev))
        if "view_admitted" in ck:
            self.view_admitted.copy_(ck["view_admitted"].to(dev))
        if "exp_gain" in ck:
            self.exp_gain.data.copy_(ck["exp_gain"].to(dev))
        if "exp_bias" in ck:
            self.exp_bias.data.copy_(ck["exp_bias"].to(dev))
