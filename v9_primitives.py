"""Faithful JSTP & Chord V9 primitives adapted for pose-free latent-coverage 3DGS."""
import math
from typing import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .geometry import se3_log


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.size(-1),), self.weight.to(x.dtype), self.eps)
        inv = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * inv).to(x.dtype) * self.weight


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.w_down.weight, std=(d_model * 2.0) ** -0.5)

    def forward(self, x: Tensor) -> Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class ModalityAgnosticMoE(nn.Module):
    """Exact V9 Shared + Sparse Routed MoE purely on latent vectors (zero task/modality labels)."""

    def __init__(self, d_model: int, hidden: int, num_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = min(top_k, max(1, num_experts))
        if num_experts <= 1:
            self.ffn = SwiGLUFFN(d_model, hidden)
        else:
            expert_h = max(16, ((hidden // max(1, self.top_k)) + 7) // 8 * 8)
            self.shared = SwiGLUFFN(d_model, hidden // 2 if hidden >= 32 else hidden)
            self.router = nn.Linear(d_model, num_experts, bias=False)
            self.routed_gate = nn.Parameter(torch.empty(num_experts, d_model, expert_h))
            self.routed_up = nn.Parameter(torch.empty(num_experts, d_model, expert_h))
            self.routed_down = nn.Parameter(torch.empty(num_experts, expert_h, d_model))
            with torch.no_grad():
                std_in = d_model ** -0.5
                std_out = (expert_h * 2.0) ** -0.5
                nn.init.normal_(self.routed_gate, std=std_in)
                nn.init.normal_(self.routed_up, std=std_in)
                nn.init.normal_(self.routed_down, std=std_out)

    def forward(self, x: Tensor, valid: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """x: [N, D] or [B, S, D], valid: optional bool mask matching x.shape[:-1]."""
        squeeze_b = x.ndim == 2
        if squeeze_b:
            x = x.unsqueeze(0)
        has_mask = valid is not None
        if has_mask and squeeze_b and valid.ndim == 1:
            valid = valid.unsqueeze(0)

        zero_aux = x.new_zeros((), dtype=torch.float32)
        if self.num_experts <= 1:
            out = self.ffn(x)
            if has_mask:
                out = out.masked_fill(~valid.unsqueeze(-1), 0.0)
            return (out.squeeze(0) if squeeze_b else out), zero_aux

        bsz, slen, d_model = x.shape
        x_clean = x.masked_fill(~valid.unsqueeze(-1), 0.0) if has_mask else x
        x_flat = x_clean.reshape(-1, d_model)
        n_tok = x_flat.size(0)

        logits = self.router(x_flat)
        probs = F.softmax(logits.float(), dim=-1)
        top_w, top_idx = probs.topk(self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        dt = x_flat.dtype
        routed = x_flat.new_zeros(x_flat.shape)
        flat_exp = top_idx.reshape(-1)
        order = torch.argsort(flat_exp)
        tok_ids = torch.arange(n_tok, device=x.device).unsqueeze(1).expand(-1, self.top_k).reshape(-1)[order]
        w_ord = top_w.reshape(-1)[order].to(dt).unsqueeze(-1)
        counts = torch.bincount(flat_exp, minlength=self.num_experts).tolist()

        x_ord = x_flat.index_select(0, tok_ids)
        gate_w = self.routed_gate.to(dt)
        up_w = self.routed_up.to(dt)
        down_w = self.routed_down.to(dt)
        off = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            xs = x_ord[off : off + cnt]
            hs = F.silu(xs @ gate_w[e]) * (xs @ up_w[e])
            ys = (hs @ down_w[e]) * w_ord[off : off + cnt]
            routed = routed.index_add(0, tok_ids[off : off + cnt], ys)
            off += cnt

        if has_mask:
            v_f = valid.reshape(-1, 1).float()
            v_count = v_f.sum().clamp_min(1.0)
            mean_p = (probs * v_f).sum(dim=0) / v_count
            one_hot = F.one_hot(top_idx[:, 0], self.num_experts).float() * v_f
            frac = one_hot.sum(dim=0) / v_count
        else:
            mean_p = probs.mean(dim=0)
            frac = torch.bincount(top_idx[:, 0], minlength=self.num_experts).float() / float(max(1, n_tok))
        aux = float(self.num_experts) * (frac * mean_p).sum()

        shared_out = self.shared(x_clean)
        out = shared_out + routed.view(bsz, slen, d_model)
        if has_mask:
            out = out.masked_fill(~valid.unsqueeze(-1), 0.0)
        return (out.squeeze(0) if squeeze_b else out), aux


def _expected_abs_normal(delta: Tensor, scale: Tensor) -> Tensor:
    s = scale.clamp_min(1e-5)
    z = delta / s
    phi = torch.exp(-0.5 * z.square()) * (1.0 / math.sqrt(2.0 * math.pi))
    big_phi = torch.special.ndtr(z)
    return 2.0 * s * phi + delta * (2.0 * big_phi - 1.0)


def gaussian_mixture_crps(y_norm: Tensor, mix_probs: Tensor, mu_norm: Tensor, sigma_norm: Tensor) -> Tensor:
    """Exact closed-form strictly proper CRPS for diagonal GMM per axis (Chord V9)."""
    y_f = y_norm.float()
    w = mix_probs.float()
    mu = mu_norm.float()
    sg = sigma_norm.float().clamp_min(1e-5)
    diff_y = y_f.unsqueeze(-2) - mu
    term1 = (w.unsqueeze(-1) * _expected_abs_normal(diff_y, sg)).sum(dim=-2)

    diff_mu = mu.unsqueeze(-2) - mu.unsqueeze(-3)
    s_pair = (sg.unsqueeze(-2).square() + sg.unsqueeze(-3).square()).clamp_min(1e-10).sqrt()
    w_pair = w.unsqueeze(-1) * w.unsqueeze(-2)
    term2 = 0.5 * (w_pair.unsqueeze(-1) * _expected_abs_normal(diff_mu, s_pair)).sum(dim=(-2, -3))
    return (term1 - term2).clamp_min(0.0)


def gmm_confidence(mix_logits: Tensor, mu_norm: Tensor, sigma_norm: Tensor) -> Tensor:
    """Dimensionless peak mass * total predictive sharpness in [0, 1] (Chord V9)."""
    channels = mu_norm.size(-1)
    w = F.softmax(mix_logits.float(), dim=-1)
    top_k = w.argmax(dim=-1, keepdim=True)
    mu_best = mu_norm.gather(-2, top_k.unsqueeze(-1).expand(*w.shape[:-1], 1, channels))
    sig_best = sigma_norm.gather(-2, top_k.unsqueeze(-1).expand(*w.shape[:-1], 1, channels)).clamp_min(0.25)
    dist_sq = ((mu_norm - mu_best) / sig_best).square().mean(dim=-1)
    w_peak = (w * torch.exp(-0.5 * dist_sq)).sum(dim=-1).clamp(0.0, 1.0)

    mu_bar = (w.unsqueeze(-1) * mu_norm).sum(dim=-2, keepdim=True)
    total_var = (w.unsqueeze(-1) * (sigma_norm.square() + (mu_norm - mu_bar).square())).sum(dim=-2)
    norm_std = total_var.sqrt().mean(dim=-1)
    sharp = 1.0 / (1.0 + norm_std)
    return (w_peak * sharp).clamp(0.0, 1.0)


class GMMRealHead(nn.Module):
    """Multi-modal physical scale-equivariant GMM head with NLL + CRPS objective (Chord V9)."""

    def __init__(
        self,
        channels: int,
        d_model: int,
        components: int = 4,
        scale_min: float = 0.03,
        scale_max: float = 2.5,
        init_scale_frac: float = 0.48,
    ):
        super().__init__()
        self.channels = channels
        self.components = components
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.mix_head = nn.Linear(d_model, components)
        self.mean_head = nn.Linear(d_model, components * channels)
        self.scale_head = nn.Linear(d_model, components * channels)
        with torch.no_grad():
            nn.init.normal_(self.mean_head.weight, std=0.02)
            spread = torch.linspace(-0.25, 0.25, components) if components > 1 else torch.zeros(1)
            self.mean_head.bias.copy_(spread[:, None].expand(components, channels).reshape(-1))
            nn.init.normal_(self.scale_head.weight, std=0.02)
            p = max(1e-3, min(1.0 - 1e-3, (init_scale_frac - scale_min) / (scale_max - scale_min)))
            self.scale_head.bias.fill_(math.log(p / (1.0 - p)))

    def decode(self, h: Tensor, base: Tensor, unit: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        hf = h.float()
        mix_logits = self.mix_head(hf)
        mu_norm = self.mean_head(hf).unflatten(-1, (self.components, self.channels))
        raw_s = self.scale_head(hf).unflatten(-1, (self.components, self.channels))
        sigma_norm = self.scale_min + (self.scale_max - self.scale_min) * torch.sigmoid(raw_s)
        bf = base.float().unsqueeze(-2)
        uf = unit.float().unsqueeze(-2).clamp_min(1e-12)
        means = bf + uf * mu_norm
        scales = uf * sigma_norm
        return mix_logits, means, scales, mu_norm, sigma_norm

    def nll_and_crps(
        self,
        y: Tensor,
        base: Tensor,
        unit: Tensor,
        mix_logits: Tensor,
        means: Tensor,
        scales: Tensor,
        mu_norm: Tensor,
        sigma_norm: Tensor,
        *,
        crps_weight: float = 1.0,
    ) -> tuple[Tensor, Tensor]:
        log_mix = F.log_softmax(mix_logits.float(), dim=-1)
        s = scales.float().clamp_min(1e-12)
        diff = (y.float().unsqueeze(-2) - means.float()) / s
        comp_lp = (-0.5 * diff.square() - s.log() - 0.5 * math.log(2.0 * math.pi)).sum(dim=-1)
        site_nll = -torch.logsumexp(log_mix + comp_lp, dim=-1)
        if crps_weight > 0.0:
            uf = unit.float().clamp_min(1e-12)
            y_norm = (y.float() - base.float()) / uf
            crps_ax = gaussian_mixture_crps(y_norm, F.softmax(mix_logits.float(), dim=-1), mu_norm, sigma_norm)
            site_crps = crps_ax.mean(dim=-1)
        else:
            site_crps = torch.zeros_like(site_nll)
        return site_nll, site_crps


class FlowMatchingHead(nn.Module):
    """Conditional Rectified Flow Matching head for continuous pose/state refinement (Chord V9)."""

    def __init__(self, channels: int, d_model: int, hidden_mult: float = 1.5, tau_dim: int = 32):
        super().__init__()
        self.channels = channels
        self.tau_dim = tau_dim
        hid = max(32, int(round(d_model * hidden_mult / 8.0)) * 8)
        self.state_in = nn.Linear(channels + d_model, hid)
        self.tau_film = nn.Sequential(nn.Linear(tau_dim, hid), nn.SiLU(), nn.Linear(hid, 2 * hid))
        self.norm1 = nn.LayerNorm(hid)
        self.mid = nn.Sequential(nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, hid))
        self.v_out = nn.Linear(hid, channels)
        with torch.no_grad():
            nn.init.zeros_(self.tau_film[-1].weight)
            nn.init.zeros_(self.tau_film[-1].bias)
            nn.init.normal_(self.v_out.weight, std=0.02)
            nn.init.zeros_(self.v_out.bias)

    def _tau_emb(self, tau: Tensor) -> Tensor:
        half = self.tau_dim // 2
        freqs = torch.exp(
            -math.log(1000.0) * torch.arange(half, device=tau.device, dtype=torch.float32) / max(1, half - 1)
        )
        ang = tau.float().unsqueeze(-1) * freqs * (2.0 * math.pi)
        emb = torch.cat((ang.sin(), ang.cos()), dim=-1)
        return F.pad(emb, (0, 1)) if self.tau_dim % 2 == 1 else emb

    def velocity(self, z_tau: Tensor, tau: Tensor, h: Tensor) -> Tensor:
        feat = self.state_in(torch.cat((z_tau.float(), h.float()), dim=-1))
        scale, shift = self.tau_film(self._tau_emb(tau)).chunk(2, dim=-1)
        x = F.silu(self.norm1(feat) * (1.0 + scale) + shift)
        return self.v_out(x + self.mid(x))

    def training_loss(self, h: Tensor, target_x: Tensor, base: Tensor, unit: Tensor) -> Tensor:
        uf = unit.float().clamp_min(1e-12)
        x1 = (target_x.float() - base.float()) / uf
        z0 = torch.randn_like(x1)
        tau = torch.rand(x1.shape[:-1], device=x1.device, dtype=torch.float32)
        z_tau = (1.0 - tau.unsqueeze(-1)) * z0 + tau.unsqueeze(-1) * x1
        v_pred = self.velocity(z_tau, tau, h)
        return F.mse_loss(v_pred, x1 - z0, reduction="none").mean(dim=-1)

    def sample(self, h: Tensor, base: Tensor, unit: Tensor, *, steps: int = 4) -> Tensor:
        z = torch.zeros((*h.shape[:-1], self.channels), device=h.device, dtype=torch.float32)
        dt = 1.0 / max(1, steps)
        for s in range(max(1, steps)):
            tau0 = torch.full(h.shape[:-1], s * dt, device=h.device, dtype=torch.float32)
            v0 = self.velocity(z, tau0, h)
            tau1 = torch.full(h.shape[:-1], (s + 1) * dt, device=h.device, dtype=torch.float32)
            v1 = self.velocity(z + dt * v0, tau1, h)
            z = z + 0.5 * dt * (v0 + v1)
        return base.float() + unit.float().clamp_min(1e-12) * z


class ScopeHead(nn.Module):
    """Explicit existence/matchability/admission head; strictly detaches backbone hidden tensor (Chord V9)."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, 1)
        with torch.no_grad():
            nn.init.zeros_(self.proj.weight)
            nn.init.constant_(self.proj.bias, 1.0)

    def forward(self, h: Tensor) -> Tensor:
        # Must detach h so missing/invalid observations never distort backbone representation!
        return self.proj(h.detach().float()).squeeze(-1)


@torch.no_grad()
def project_non_interfering(
    grad_new: Iterable[Tensor | None],
    grad_anchor: Iterable[Tensor | None],
    *,
    eps: float = 1e-8,
) -> list[Tensor | None]:
    """Exact V9 A-GEM projection: removes negative inner-product component conflicting with witness views."""
    new_list = list(grad_new)
    anc_list = list(grad_anchor)
    if len(new_list) != len(anc_list):
        raise ValueError("Gradient lists must have equal length")

    dot = None
    anc_norm_sq = None
    for gn, ga in zip(new_list, anc_list, strict=True):
        if gn is None or ga is None:
            continue
        d = (gn.float() * ga.float()).sum()
        a2 = ga.float().square().sum()
        dot = d if dot is None else dot + d
        anc_norm_sq = a2 if anc_norm_sq is None else anc_norm_sq + a2

    if dot is None or anc_norm_sq is None or float(dot) >= 0.0:
        return new_list

    scale = dot / (anc_norm_sq + eps)
    projected: list[Tensor | None] = []
    for gn, ga in zip(new_list, anc_list, strict=True):
        if gn is None or ga is None:
            projected.append(gn)
        else:
            projected.append((gn.float() - scale * ga.float()).to(gn.dtype))
    return projected


@torch.no_grad()
def measured_view_transition_weights(
    poses_w2c: Tensor,
    images_small: Tensor,
    valid_mask: Tensor,
    *,
    max_weight: float = 4.0,
    floor: float = 1.0,
    chunk_size: int = 512,
) -> Tensor:
    """JSTP §6.7: strictly scale-equivariant weighting from ACTUAL view baselines & image diffs (zero pred leakage)."""
    if max_weight < floor or floor <= 0.0:
        raise ValueError("Require 0 < floor <= max_weight")
    v = poses_w2c.size(0)
    dev = poses_w2c.device
    weights = torch.full((v,), floor, device=dev, dtype=torch.float32)
    idx_valid = valid_mask.nonzero(as_tuple=False).squeeze(-1)
    m = len(idx_valid)
    if m < 2:
        return weights

    R = poses_w2c[idx_valid, :3, :3].float()
    t = poses_w2c[idx_valid, :3, 3].float()
    centers = -torch.einsum("nji,nj->ni", R, t)  # [M, 3]
    centers = centers - centers.mean(dim=0, keepdim=True)
    if m <= chunk_size:
        pair_dist = torch.cdist(centers, centers, compute_mode="donot_use_mm_for_euclid_dist")
        diag_inf = torch.eye(m, device=dev) * 1e9
        pair_dist_masked = pair_dist + diag_inf
        nn_dist = pair_dist_masked.min(dim=-1).values
        nn_idx = pair_dist_masked.argmin(dim=-1)
    else:
        nn_dist = torch.empty(m, device=dev, dtype=torch.float32)
        nn_idx = torch.empty(m, device=dev, dtype=torch.long)
        for c0 in range(0, m, chunk_size):
            c1 = min(m, c0 + chunk_size)
            d_blk = torch.cdist(centers[c0:c1], centers, compute_mode="donot_use_mm_for_euclid_dist")
            rows = torch.arange(c1 - c0, device=dev, dtype=torch.long)
            cols = torch.arange(c0, c1, device=dev, dtype=torch.long)
            d_blk[rows, cols] = 1e9
            min_vals, min_cols = d_blk.min(dim=-1)
            nn_dist[c0:c1] = min_vals
            nn_idx[c0:c1] = min_cols

    med_step = nn_dist.median().clamp_min(1e-6)
    rel_pos = nn_dist / med_step
    pos_chg = rel_pos / (1.0 + rel_pos)  # strictly invariant to scene coordinate scaling!

    # Rotation difference to nearest camera center
    R_nn = R[nn_idx]
    tr = torch.einsum("mij,mij->m", R, R_nn)
    ang = torch.acos(((tr - 1.0) * 0.5).clamp(-1.0, 1.0)) / math.pi  # [0, 1]

    # Actual image difference to same nearest view
    imgs = images_small[idx_valid].float().reshape(m, -1)
    img_diff = (imgs - imgs[nn_idx]).abs().mean(dim=-1).clamp(0.0, 1.0)
    img_rel = img_diff / (0.12 + img_diff)

    ratio = (0.45 * pos_chg + 0.30 * ang + 0.25 * img_rel).clamp(0.0, 1.0)
    # Re-normalize minimum to floor=1.0 so identical views give 1.0 and high-parallax transitions get up to max_weight
    w_valid = floor + (max_weight - floor) * ratio
    # If all views are practically identical (ratio < 0.05), keep 1.0
    w_valid = torch.where(ratio < 0.05, torch.full_like(w_valid, floor), w_valid)
    weights[idx_valid] = w_valid
    return weights


class SceneScaleCalibration(nn.Module):
    """Scale-equivariant scene ruler inspired by V9 CalibrationState."""

    def __init__(self):
        super().__init__()
        self.register_buffer("scene_center", torch.zeros(3, dtype=torch.float32))
        self.register_buffer("baseline_unit", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("extent_unit", torch.tensor(2.0, dtype=torch.float32))
        self.register_buffer("calibrated", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def fit_from_seed(self, cam_centers: Tensor, pts3d: Tensor) -> tuple[Tensor, float]:
        """Compute normalization center and canonical distance scale so seed cameras sit at radius ~3.0."""
        n_cam = cam_centers.size(0)
        if n_cam >= 2:
            if n_cam > 512:
                step = max(1, n_cam // 512)
                cc_sub = cam_centers[::step][:512].float()
            else:
                cc_sub = cam_centers.float()
            dists = torch.cdist(cc_sub, cc_sub)
            nz = dists[dists > 1e-6]
            base_u = float(nz.median().item()) if len(nz) > 0 else 1.0
        else:
            base_u = 1.0
        center = pts3d.median(dim=0).values if len(pts3d) > 0 else cam_centers.mean(dim=0)
        if len(pts3d) > 0 and cam_centers.size(0) >= 1:
            cam_dist = float((cam_centers.float() - center.unsqueeze(0)).norm(dim=-1).median().item())
            world_unit = (cam_dist / 3.0) if cam_dist > 1e-4 else base_u
        else:
            world_unit = base_u
        ext = (
            float((pts3d - center).norm(dim=-1).median().clamp_min(0.25 * world_unit).item())
            if len(pts3d) > 0
            else 2.0 * world_unit
        )
        self.scene_center.copy_(center.detach().float())
        self.baseline_unit.fill_(max(world_unit, 1e-5))
        self.extent_unit.fill_(max(ext, 0.25 * world_unit, 1e-4))
        self.calibrated.fill_(True)
        return self.scene_center, float(self.baseline_unit.item())


class BeatTape:
    """Append-only raw view observation tape supporting §8.7 active lookback and errata isolation."""

    def __init__(self):
        self._records: list[dict] = []

    def __len__(self) -> int:
        return len(self._records)

    def append(self, view_idx: int, name: str, rgb_quarter: Tensor, pose_w2c: Tensor, descriptor: Tensor) -> int:
        self._records.append(
            {
                "view_idx": int(view_idx),
                "name": str(name),
                "rgb": rgb_quarter.detach().clone(),
                "pose_w2c": pose_w2c.detach().clone(),
                "descriptor": descriptor.detach().clone(),
            }
        )
        return len(self._records) - 1

    def edit(self, index: int, *, pose_w2c: Tensor | None = None, rgb_quarter: Tensor | None = None) -> None:
        if not 0 <= index < len(self._records):
            raise IndexError(f"BeatTape index out of range: {index}")
        if pose_w2c is not None:
            self._records[index]["pose_w2c"] = pose_w2c.detach().clone()
        if rgb_quarter is not None:
            self._records[index]["rgb"] = rgb_quarter.detach().clone()

    def read_lag(self, lag: int) -> dict | None:
        if lag < 1 or lag > len(self._records):
            return None
        rec = self._records[-lag]
        return {
            "view_idx": rec["view_idx"],
            "name": rec["name"],
            "rgb": rec["rgb"].clone(),
            "pose_w2c": rec["pose_w2c"].clone(),
            "descriptor": rec["descriptor"].clone(),
        }

    def read_index(self, index: int) -> dict | None:
        if not 0 <= index < len(self._records):
            return None
        rec = self._records[index]
        return {
            "view_idx": rec["view_idx"],
            "name": rec["name"],
            "rgb": rec["rgb"].clone(),
            "pose_w2c": rec["pose_w2c"].clone(),
            "descriptor": rec["descriptor"].clone(),
        }

    @torch.no_grad()
    def query_loop_candidates(
        self, descriptor: Tensor, current_pose_w2c: Tensor, *, min_lag: int = 3, top_k: int = 2
    ) -> list[int]:
        """Find admitted past records with high appearance similarity & large admission lag (§8.7 lookback)."""
        n = len(self._records)
        if n <= min_lag:
            return []
        desc_q = F.normalize(descriptor.float().reshape(-1), dim=0)
        scored: list[tuple[float, int]] = []
        for idx in range(n - min_lag):
            rec = self._records[idx]
            sim = float((desc_q * F.normalize(rec["descriptor"].float().reshape(-1), dim=0)).sum().item())
            scored.append((sim, rec["view_idx"]))
        scored.sort(reverse=True)
        return [vid for sim, vid in scored[:top_k] if sim > 0.45]


class JSTPPoseFieldV9(nn.Module):
    """Native JSTP-V9 view-transition pose predictor (ready for multi-scene 3-pass self-supervised bootstrap)."""

    def __init__(self, feat_dim: int = 48, d_model: int = 96, num_experts: int = 4, components: int = 4):
        super().__init__()
        self.d_model = d_model
        self.in_proj = nn.Linear(feat_dim * 2, d_model)
        self.norm1 = RMSNorm(d_model)
        self.mem_gate = nn.Linear(d_model, d_model)
        self.mem_k = nn.Linear(d_model, d_model, bias=False)
        self.mem_v = nn.Linear(d_model, d_model, bias=False)
        self.mem_q = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.moe = ModalityAgnosticMoE(d_model, hidden=d_model * 2, num_experts=num_experts, top_k=min(2, num_experts))
        self.norm_out = RMSNorm(d_model)
        self.gmm_pose = GMMRealHead(channels=6, d_model=d_model, components=components)
        self.flow_pose = FlowMatchingHead(channels=6, d_model=d_model)
        self.scope_head = ScopeHead(d_model)

    def encode_pair(self, desc_ref: Tensor, desc_query: Tensor) -> Tensor:
        return self.in_proj(torch.cat((desc_ref.float(), desc_query.float()), dim=-1))

    def forward(
        self,
        desc_ref: Tensor,
        desc_query: Tensor,
        *,
        base: Tensor | None = None,
        unit: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Predict multi-modal 6-DoF relative pose distribution, flow refinement, and admission scope."""
        x = self.encode_pair(desc_ref, desc_query)  # [B, D]
        xn = self.norm1(x)
        # Single-step gated Delta-Rule associative memory readout across query context
        k = F.normalize(self.mem_k(xn), dim=-1)
        v = self.mem_v(xn)
        q = F.normalize(self.mem_q(xn), dim=-1)
        beta = torch.sigmoid(self.mem_gate(xn))
        # Outer-product associative readout in batch: (k^T v) queried by q
        assoc = (q * k).sum(dim=-1, keepdim=True) * (beta * v)
        h1 = x + assoc
        ff_out, aux = self.moe(self.norm2(h1))
        h = self.norm_out(h1 + ff_out)

        b = torch.zeros((*h.shape[:-1], 6), device=h.device, dtype=torch.float32) if base is None else base
        u = torch.ones((*h.shape[:-1], 6), device=h.device, dtype=torch.float32) if unit is None else unit
        mix_logits, means, scales, mu_norm, sigma_norm = self.gmm_pose.decode(h, b, u)
        conf = gmm_confidence(mix_logits, mu_norm, sigma_norm)
        scope_logit = self.scope_head(h)
        return {
            "hidden": h,
            "mix_logits": mix_logits,
            "means": means,
            "scales": scales,
            "mu_norm": mu_norm,
            "sigma_norm": sigma_norm,
            "confidence": conf,
            "scope_logit": scope_logit,
            "moe_aux": aux,
            "base": b,
            "unit": u,
        }

    def training_loss(self, pred: dict[str, Tensor], target_se3: Tensor | None = None, scope_target: Tensor | None = None) -> Tensor:
        loss = pred["moe_aux"] * 0.01
        if target_se3 is not None:
            nll, crps = self.gmm_pose.nll_and_crps(
                target_se3,
                pred["base"],
                pred["unit"],
                pred["mix_logits"],
                pred["means"],
                pred["scales"],
                pred["mu_norm"],
                pred["sigma_norm"],
            )
            fl = self.flow_pose.training_loss(pred["hidden"], target_se3, pred["base"], pred["unit"])
            loss = loss + (nll.mean() / 6.0) + crps.mean() + 0.5 * fl.mean()
        if scope_target is not None:
            loss = loss + 0.5 * F.binary_cross_entropy_with_logits(pred["scope_logit"], scope_target.float())
        return loss
