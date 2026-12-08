"""Unified gradient conflict-attribution + 3DGS-MCMC binomial relocation, surfel-safe needle splitting & Adam preservation."""
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ..core.geometry import quat_to_rotmat
from ..core.jstp_priors import classify_conflict_signals


def _quat_rotate_vec(q: Tensor, v: Tensor) -> Tensor:
    qn = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-12)
    qw, qv = qn[..., :1], qn[..., 1:]
    uv = torch.linalg.cross(qv, v, dim=-1)
    return v + 2.0 * (qw * uv + torch.linalg.cross(qv, uv, dim=-1))


@torch.no_grad()
def preserve_adam_after_adc(
    opt: torch.optim.Optimizer,
    old_params: list[torch.nn.Parameter],
    new_params: list[torch.nn.Parameter],
    surv_idx: Tensor,
    n_added: int,
    *,
    contiguous_prefix: bool = False,
) -> None:
    """Migrate Adam moments cleanly after growth/pruning: slice surviving rows, zero-init children."""
    replace_map = {old_p: new_p for old_p, new_p in zip(old_params, new_params, strict=True)}
    for group in opt.param_groups:
        group["params"] = [replace_map.get(p, p) for p in group["params"]]

    for old_p, new_p in zip(old_params, new_params, strict=True):
        old_st = opt.state.pop(old_p, None)
        if not old_st:
            continue
        new_st = {}
        for k in list(old_st.keys()):
            v = old_st.pop(k)
            if torch.is_tensor(v) and v.ndim >= 1 and v.size(0) == old_p.size(0):
                n_surv = int(surv_idx.numel())
                out = torch.empty((n_surv + n_added, *v.shape[1:]), device=v.device, dtype=v.dtype)
                if contiguous_prefix and n_surv == v.size(0):
                    out[:n_surv].copy_(v)
                else:
                    out[:n_surv].copy_(v.index_select(0, surv_idx.to(v.device)))
                if n_added > 0:
                    out[n_surv:].zero_()
                new_st[k] = out
            elif torch.is_tensor(v):
                new_st[k] = v.clone()
            else:
                new_st[k] = v
            del v
        opt.state[new_p] = new_st


@torch.no_grad()
def reset_adam_rows(opt: torch.optim.Optimizer, params: list[torch.nn.Parameter], row_idx: Tensor) -> None:
    if row_idx.numel() == 0:
        return
    idx_flat = row_idx.reshape(-1).long()
    for p in params:
        st = opt.state.get(p)
        if not st:
            continue
        n_rows = p.size(0)
        for v in st.values():
            if torch.is_tensor(v) and v.ndim >= 1 and v.size(0) == n_rows:
                v.index_fill_(0, idx_flat.to(v.device), 0)


@torch.no_grad()
def compute_binomial_relocation_state(opacities: Tensor, scales: Tensor, ratios: Tensor) -> tuple[Tensor, Tensor]:
    """3DGS-MCMC binomial relocation law (float64): preserve expected opacity and covariance across N>=1 copies."""
    if opacities.numel() == 0:
        return opacities, scales
    o_old = opacities.reshape(-1).double().clamp(1e-4, 0.9999)
    r = ratios.reshape(-1).long().clamp(1, 16)
    o_new = (1.0 - torch.pow(1.0 - o_old, 1.0 / r.double())).clamp(0.004, 0.995)

    max_r = int(r.max().item())
    denom = torch.zeros_like(o_old)
    coeff = torch.ones_like(o_old)
    pow_o = torch.ones_like(o_old)
    r_f = r.double()
    for k in range(1, max_r + 1):
        coeff = coeff * (r_f - float(k - 1)) / float(k)
        pow_o = pow_o * o_new
        term = coeff * pow_o * ((1.0 if (k % 2 == 1) else -1.0) / math.sqrt(float(k)))
        denom = denom + torch.where(r >= k, term, 0.0)

    scale_mult = (o_old / denom.clamp_min(1e-4)).clamp(0.1, 1.5)
    scale_mult_e = scale_mult.unsqueeze(-1) if scales.ndim > 1 else scale_mult
    return o_new.reshape_as(opacities).to(opacities.dtype), (scales.double() * scale_mult_e).to(scales.dtype)


@torch.no_grad()
def inject_mcmc_position_noise(
    field,
    lr_means: float,
    noise_scale: float,
    *,
    is_2dgs: bool = False,
    tangent_only: bool = False,
) -> None:
    """SGLD exploratory jitter modulated by sigmoid(-50*(opacity - 0.05)): only uncertain primitives explore."""
    if lr_means <= 0.0 or noise_scale <= 0.0:
        return
    if field.num_gaussians == 0:
        return
    sc = torch.exp(field.log_scales.data.clamp(-10.0, 4.5))
    if is_2dgs or tangent_only:
        # Keep exploratory jitter strictly tangent-dominant so surfels/MVS disks stay tightly seated on the surface
        sc = torch.stack((sc[:, 0], sc[:, 1], 0.05 * torch.minimum(sc[:, 0], sc[:, 1])), dim=-1)
    op = torch.sigmoid(field.opacity_logits.data.reshape(-1))
    gate = torch.sigmoid(-50.0 * (op - 0.05)).unsqueeze(-1)
    delta = float(lr_means) * float(noise_scale) * gate * _quat_rotate_vec(field.quats.data, sc * torch.randn_like(field.means.data))
    field.means.data.add_(delta)


@torch.no_grad()
def prune_gaussians_by_mask(
    field,
    opt: torch.optim.Optimizer,
    keep_mask: Tensor,
    *,
    anchor_state: dict[str, Tensor] | None = None,
    acc_tensors: list[Tensor] | None = None,
) -> int:
    """Deterministically prune Gaussians where keep_mask is False, cleanly migrating Adam moments & anchor buffers."""
    n_orig = int(field.num_gaussians)
    if n_orig == 0 or keep_mask.numel() != n_orig:
        return 0
    km = keep_mask.to(device=field.means.device, dtype=torch.bool)
    n_keep = int(km.sum().item())
    if n_keep >= n_orig or n_keep < min(64, max(8, n_orig // 4)):
        return 0
    surv_idx = km.nonzero(as_tuple=False).squeeze(-1)
    old_per_g = field.per_gaussian_parameters()
    field.replace_gaussian_tensors(
        field.means.data[surv_idx],
        field.quats.data[surv_idx],
        field.log_scales.data[surv_idx],
        field.opacity_logits.data[surv_idx],
        field.sh_dc.data[surv_idx],
        field.sh_rest.data[surv_idx],
    )
    preserve_adam_after_adc(opt, old_per_g, field.per_gaussian_parameters(), surv_idx, 0, contiguous_prefix=False)
    if anchor_state is not None:
        for k in list(anchor_state.keys()):
            t = anchor_state[k]
            if torch.is_tensor(t) and t.size(0) == n_orig:
                anchor_state[k] = t[surv_idx.to(t.device)].contiguous()
    if acc_tensors is not None:
        for i in range(len(acc_tensors)):
            t = acc_tensors[i]
            if torch.is_tensor(t) and t.size(0) == n_orig:
                acc_tensors[i] = t[surv_idx.to(t.device)].contiguous()
    return n_orig - n_keep


def _split_explicit_along_major(
    field,
    opt: torch.optim.Optimizer,
    old_per_g: list[torch.nn.Parameter],
    sp_idx: Tensor,
    sc_cur: Tensor,
    *,
    offset_frac: float,
    scale_mult: float,
    uniform_shrink: bool,
    is_2dgs: bool = False,
    large_mask: Tensor | None = None,
    anchor_normals: Tensor | None = None,
    add_lists: tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor], list[Tensor], list[Tensor]],
    add_src_indices: list[Tensor] | None = None,
) -> int:
    n_sp = int(sp_idx.numel())
    if n_sp == 0:
        return 0
    dev = field.means.device
    Rm = quat_to_rotmat(field.quats.data[sp_idx])
    sc_sp = sc_cur[sp_idx]
    tang_only = bool(is_2dgs or anchor_normals is not None)
    major_ax = sc_sp[:, :2].argmax(dim=-1) if tang_only else sc_sp.argmax(dim=-1)
    ar_sp = torch.arange(n_sp, device=dev)
    local_off = torch.zeros_like(sc_sp)
    local_off[ar_sp, major_ax] = float(offset_frac) * sc_sp[ar_sp, major_ax]
    world_off = torch.bmm(Rm, local_off.unsqueeze(-1)).squeeze(-1)
    if anchor_normals is not None:
        # Project split offset strictly onto the MVS tangent plane so children never detach into mid-air!
        n_a = anchor_normals[sp_idx]
        world_off = world_off - (world_off * n_a).sum(dim=-1, keepdim=True) * n_a

    orig_m = field.means.data[sp_idx].clone()
    field.means.data[sp_idx] = orig_m - world_off
    log_m = math.log(float(scale_mult))
    if uniform_shrink:
        if is_2dgs:
            # Adaptive 2DGS surface split: preserve area (~1.10x) on fine surfels so smooth roofs never open holes,
            # while tightening oversized blurry discs (large_mask) slightly (~0.93x) so high-freq details sharpen rapidly!
            minor_ax = 1 - major_ax
            base_maj = math.log(max(0.50, min(0.75, float(scale_mult))))
            base_min = math.log(max(0.84, min(0.94, math.sqrt(max(0.5, 0.54 / max(0.50, float(scale_mult)))))))
            if large_mask is not None and large_mask.numel() == n_sp and large_mask.any():
                lm_f = large_mask.to(device=dev)
                log_maj_t = torch.where(lm_f, torch.full((n_sp,), math.log(0.58), device=dev), torch.full((n_sp,), base_maj, device=dev))
                log_min_t = torch.where(lm_f, torch.full((n_sp,), math.log(0.80), device=dev), torch.full((n_sp,), base_min, device=dev))
            else:
                log_maj_t = torch.full((n_sp,), base_maj, device=dev)
                log_min_t = torch.full((n_sp,), base_min, device=dev)
            field.log_scales.data[sp_idx, major_ax] = (field.log_scales.data[sp_idx, major_ax] + log_maj_t).clamp_min(-9.0)
            field.log_scales.data[sp_idx, minor_ax] = (field.log_scales.data[sp_idx, minor_ax] + log_min_t).clamp_min(-9.0)
            field.log_scales.data[sp_idx, 2] = torch.minimum(field.log_scales.data[sp_idx, 0], field.log_scales.data[sp_idx, 1]) - 4.0
        elif anchor_normals is not None:
            # MVS-anchored anisotropic split: shrink major axis (0.60x) while preserving perpendicular axis (0.90x)
            # so splits spawn crisp edge-aligned ellipses instead of rounding back into uniform circles!
            minor_ax = 1 - major_ax
            field.log_scales.data[sp_idx, major_ax] = (field.log_scales.data[sp_idx, major_ax] + math.log(max(0.55, min(0.65, float(scale_mult))))).clamp_min(-9.0)
            field.log_scales.data[sp_idx, minor_ax] = (field.log_scales.data[sp_idx, minor_ax] + math.log(0.90)).clamp_min(-9.0)
            # Keep large planar discs thin while letting fine 3D structures (cables/railings/eaves) stay naturally 3D
            s_min_xy_sp = torch.minimum(field.log_scales.data[sp_idx, 0], field.log_scales.data[sp_idx, 1])
            field.log_scales.data[sp_idx, 2] = torch.minimum(field.log_scales.data[sp_idx, 2], s_min_xy_sp - 0.5).clamp_min(-10.0)
        else:
            field.log_scales.data[sp_idx] = (field.log_scales.data[sp_idx] + log_m).clamp_min(-9.0)
    else:
        field.log_scales.data[sp_idx, major_ax] = (field.log_scales.data[sp_idx, major_ax] + log_m).clamp_min(-9.0)
        if is_2dgs:
            field.log_scales.data[sp_idx, 2] = torch.minimum(field.log_scales.data[sp_idx, 0], field.log_scales.data[sp_idx, 1]) - 4.0
    reset_adam_rows(opt, old_per_g, sp_idx)

    add_m, add_q, add_s, add_o, add_dc, add_rest = add_lists
    add_m.append(orig_m + world_off)
    add_q.append(field.quats.data[sp_idx])
    add_s.append(field.log_scales.data[sp_idx])
    add_o.append(field.opacity_logits.data[sp_idx])
    add_dc.append(field.sh_dc.data[sp_idx])
    add_rest.append(field.sh_rest.data[sp_idx])
    if add_src_indices is not None:
        add_src_indices.append(sp_idx)
    return n_sp


@torch.no_grad()
def apply_unified_growth_step(
    field,
    opt: torch.optim.Optimizer,
    *,
    pos_vec_acc: Tensor,
    pos_abs_acc: Tensor,
    sh_vec_acc: Tensor,
    sh_abs_acc: Tensor,
    vis_counts: Tensor,
    max_scale_allowed: Tensor,
    max_gaussians: int,
    dead_opacity: float,
    growth_ratio: float,
    needle_split_ratio: float,
    ext: float,
    step: int,
    adc_interval: int,
    adc_until_step: int,
    pos_grad_thresh: float = 0.0002,
    app_conflict_thresh: float = 0.35,
    interior_bounds: tuple[Tensor, Tensor] | None = None,
    halo_bounds: tuple[Tensor, Tensor] | None = None,
    is_2dgs: bool = False,
    adaptive_growth: bool = True,
    max_radii_px: Tensor | None = None,
    split_rad_px: float = 5.0,
    anchor_state: dict[str, Tensor] | None = None,
    max_specular_frac: float = 0.0,
) -> dict[str, int]:
    """Unified gradient conflict-attribution + error-driven adaptive 2DGS/3DGS growth, surfel-safe needle split & Adam preservation."""
    signals = classify_conflict_signals(
        pos_vec_acc, pos_abs_acc, sh_vec_acc, sh_abs_acc, vis_counts,
        pos_grad_thresh=pos_grad_thresh, conflict_thresh=app_conflict_thresh,
    )
    avg_pos_abs = signals["avg_pos_abs"]
    pos_conflict = signals["pos_conflict"]
    app_only = signals["app_only_mask"]
    geom_active = signals["geom_conflict_mask"]
    geom_score = avg_pos_abs * (1.0 + 0.5 * pos_conflict) * torch.where(app_only, 0.25, 1.0)
    app_boosts = int(app_only.sum().item())

    n_orig = field.num_gaussians
    dev = field.means.device
    log_s = field.log_scales.data.clamp(-10.0, 4.5)
    op = torch.sigmoid(field.opacity_logits.data.reshape(-1).clamp(-8.0, 8.0))
    scales = torch.exp(log_s)
    scales_max = scales[:, :2].max(dim=-1).values if is_2dgs else scales.max(dim=-1).values

    sp_w: Tensor | None = None
    hal_min = hal_max = None
    if interior_bounds is not None and n_orig > 0:
        int_min = interior_bounds[0].to(device=dev, dtype=torch.float32).view(1, 3)
        int_max = interior_bounds[1].to(device=dev, dtype=torch.float32).view(1, 3)
        sp_w = torch.where(((field.means.data >= int_min) & (field.means.data < int_max)).all(dim=-1), 2.5, 0.55)
    if halo_bounds is not None and n_orig > 0:
        hal_min = halo_bounds[0].to(device=dev, dtype=torch.float32).view(1, 3)
        hal_max = halo_bounds[1].to(device=dev, dtype=torch.float32).view(1, 3)
        in_hal = ((field.means.data >= hal_min) & (field.means.data <= hal_max)).all(dim=-1)
        sp_w = torch.where(in_hal, sp_w if sp_w is not None else torch.ones_like(op), 0.05)

    vis_ok = vis_counts > 0
    use_rad_info = max_radii_px is not None and max_radii_px.numel() == n_orig
    # Zero-waste recycling: recycle transparent haze, oversized pancakes, microscopic sub-pixel dust,
    # and late-stage redundant low-contribution clutter straight onto highest-gradient detail regions!
    dead_mask = (op < float(dead_opacity)) | (scales_max >= max_scale_allowed)
    if use_rad_info and n_orig >= 1024:
        micro_dust = vis_ok & (max_radii_px < 0.70) & (scales_max < 7.0e-5 * float(ext)) & (op < 0.35)
        dead_mask = dead_mask | micro_dust
        if int(step) >= int(0.40 * float(max(1, adc_until_step))):
            low_contrib = (
                vis_ok
                & (op < max(0.14, 2.2 * float(dead_opacity)))
                & (max_radii_px < 1.6)
                & (avg_pos_abs < 0.18 * float(pos_grad_thresh))
            )
            # Gently recycle redundant low-gradient micro-specks onto sharp edges (capped at 2.5% per ADC step)
            n_lc = int(low_contrib.sum().item())
            if n_lc > 0:
                max_lc = max(64, int(0.025 * float(n_orig)))
                if n_lc > max_lc:
                    lc_idx = low_contrib.nonzero(as_tuple=False).squeeze(-1)
                    pick_lc = lc_idx[torch.topk(op[lc_idx], k=max_lc, largest=False).indices]
                    dead_mask[pick_lc] = True
                else:
                    dead_mask = dead_mask | low_contrib
    if int((~dead_mask).sum().item()) < min(64, max(8, n_orig // 2)):
        dead_mask = torch.zeros(n_orig, dtype=torch.bool, device=dev)

    dead_idx = dead_mask.nonzero(as_tuple=False).squeeze(-1)
    live_idx = (~dead_mask).nonzero(as_tuple=False).squeeze(-1)
    vis_live_idx = ((~dead_mask) & vis_ok).nonzero(as_tuple=False).squeeze(-1)
    n_reloc = int(dead_idx.numel())

    op_work = op.clone()
    old_per_g = field.per_gaussian_parameters()

    # 1. Binomial relocation of dead/oversized Gaussians strictly onto VISIBLY OBSERVED live parents
    if n_reloc > 0 and live_idx.numel() > 0:
        base_live = vis_live_idx if vis_live_idx.numel() >= min(16, int(live_idx.numel())) else live_idx
        hi_live = base_live[op[base_live] >= 0.45]
        pool_live = hi_live if hi_live.numel() >= min(base_live.numel(), max(64, n_reloc)) else base_live
        g_live_mean = geom_score[pool_live].mean().clamp_min(1e-6)
        w_live = (0.40 * op[pool_live].pow(2) + 0.60 * (geom_score[pool_live] / g_live_mean).clamp(max=8.0)).clamp_min(1e-4)
        if sp_w is not None:
            w_live = (w_live * sp_w[pool_live]).clamp_min(1e-6)
        sampled_local = torch.multinomial(w_live, n_reloc, replacement=(n_reloc > pool_live.numel()))
        extra_cnt = torch.bincount(sampled_local, minlength=pool_live.numel())
        touched_local = (extra_cnt > 0).nonzero(as_tuple=False).squeeze(-1)
        parent_idx = pool_live[touched_local]
        ratios = 1 + extra_cnt[touched_local]

        o_old_p = op[parent_idx]
        s_old_p = torch.exp(field.log_scales.data[parent_idx].clamp(-10.0, 4.5))
        o_bin_p, s_new_p = compute_binomial_relocation_state(o_old_p, s_old_p, ratios)
        o_floor_p = torch.minimum(o_old_p, torch.full_like(o_old_p, 0.50 if is_2dgs else 0.42))
        o_new_p = torch.maximum(o_bin_p, o_floor_p)
        floored_p = (o_new_p > o_bin_p + 1e-4).unsqueeze(-1)
        s_new_p = torch.where(floored_p, torch.minimum(s_new_p, 0.80 * s_old_p), s_new_p)
        if is_2dgs:
            s_new_p[:, 2] = torch.minimum(s_new_p[:, 0], s_new_p[:, 1]) * 0.0183

        field.opacity_logits.data[parent_idx] = torch.logit(o_new_p.clamp(0.004, 0.995)).unsqueeze(-1)
        field.log_scales.data[parent_idx] = torch.log(s_new_p.clamp_min(1e-7)).clamp(-10.0, 4.5)
        op_work[parent_idx] = o_new_p

        child_src = pool_live[sampled_local]
        field.means.data[dead_idx] = field.means.data[child_src]
        field.quats.data[dead_idx] = field.quats.data[child_src]
        field.log_scales.data[dead_idx] = field.log_scales.data[child_src]
        field.opacity_logits.data[dead_idx] = field.opacity_logits.data[child_src]
        field.sh_dc.data[dead_idx] = field.sh_dc.data[child_src]
        field.sh_rest.data[dead_idx] = field.sh_rest.data[child_src]
        if anchor_state is not None:
            for k_a, t_a in anchor_state.items():
                if torch.is_tensor(t_a) and t_a.size(0) == n_orig:
                    t_a[dead_idx.to(t_a.device)] = t_a[child_src.to(t_a.device)]
        op_work[dead_idx] = op_work[child_src]
        reset_adam_rows(opt, old_per_g, dead_idx)

    # 2a. Surfel-safe anisotropic needle splitting
    sc_cur = torch.exp(field.log_scales.data.clamp(-10.0, 4.5))
    if is_2dgs:
        s_max_cur = torch.maximum(sc_cur[:, 0], sc_cur[:, 1])
        s_mid_cur = torch.minimum(sc_cur[:, 0], sc_cur[:, 1]).clamp_min(1e-8)
        aspect_needle = s_max_cur / s_mid_cur
        aspect_flat = aspect_needle
    else:
        sc_sorted = sc_cur.sort(dim=-1).values
        s_min_cur, s_mid_cur, s_max_cur = sc_sorted[:, 0].clamp_min(1e-8), sc_sorted[:, 1].clamp_min(1e-8), sc_sorted[:, 2]
        aspect_needle = s_max_cur / s_mid_cur
        aspect_flat = s_max_cur / s_min_cur
    billboard_ratio = max(32.0, 4.0 * float(needle_split_ratio))

    add_m, add_q, add_s, add_o, add_dc, add_rest = [], [], [], [], [], []
    add_lists = (add_m, add_q, add_s, add_o, add_dc, add_rest)
    add_src_indices: list[Tensor] = []
    anc_normals = (
        anchor_state["normals"]
        if (anchor_state is not None and "normals" in anchor_state and anchor_state["normals"].size(0) == n_orig)
        else None
    )

    n_split = 0
    already_split = torch.zeros(n_orig, dtype=torch.bool, device=dev)
    room_total = max(0, int(max_gaussians) - n_orig)
    if needle_split_ratio > 0.0:
        is_bad_shape = (aspect_needle > float(needle_split_ratio)) | ((not is_2dgs) and (aspect_flat > billboard_ratio))
        needle_idx = (is_bad_shape & (s_max_cur > 1e-4 * float(ext)) & (op_work >= float(dead_opacity)) & vis_ok).nonzero(as_tuple=False).squeeze(-1)
        if needle_idx.numel() > 0:
            if needle_idx.numel() > 1:
                score_n = aspect_needle[needle_idx] if is_2dgs else torch.maximum(aspect_needle[needle_idx], aspect_flat[needle_idx] / 4.0)
                needle_idx = needle_idx[torch.argsort(score_n, descending=True)]
            if room_total > 0:
                sp_idx = needle_idx[: min(int(needle_idx.numel()), room_total, max(64, n_orig // 12))]
                n_split += _split_explicit_along_major(
                    field, opt, old_per_g, sp_idx, sc_cur, offset_frac=0.45, scale_mult=0.55, uniform_shrink=False,
                    is_2dgs=is_2dgs, anchor_normals=anc_normals, add_lists=add_lists, add_src_indices=add_src_indices,
                )
                already_split[sp_idx] = True
            rem_needles = needle_idx[n_split:]
            if rem_needles.numel() > 0:
                extreme = rem_needles[(aspect_needle[rem_needles] > max(22.0, float(needle_split_ratio) * 1.10)) | ((not is_2dgs) and (aspect_flat[rem_needles] > billboard_ratio * 1.1))]
                if extreme.numel() > 0:
                    ex_ax = sc_cur[extreme, :2].argmax(dim=-1) if is_2dgs else sc_cur[extreme].argmax(dim=-1)
                    field.log_scales.data[extreme, ex_ax] = (field.log_scales.data[extreme, ex_ax] + math.log(0.70)).clamp_min(-9.0)

    # 2b. High-gradient screen-space & world-scale splitting (paced across full ADC window to prevent premature saturation!)
    room_blob = max(0, int(max_gaussians) - n_orig - n_split)
    rem_adc_events = max(1, (int(adc_until_step) - int(step)) // max(1, int(adc_interval)) + 1)
    # Pace per-ADC additions over remaining ADC events when budget is large (>100k) so every region gets fair density!
    if adaptive_growth and int(max_gaussians) >= 100_000 and rem_adc_events >= 3:
        paced_total_cap = max(
            128,
            int(math.ceil(float(max(0, int(max_gaussians) - n_orig)) / max(1.0, 0.55 * float(rem_adc_events)))),
        )
    else:
        paced_total_cap = max(96, int(math.ceil(float(n_orig) * max(0.24, float(growth_ratio)))))
    # Preserve large flat-surface Gaussians: only split when genuinely large (>3.5% ext or >=split_rad_px) AND high-gradient!
    split_size_thresh = (0.035 if adaptive_growth else 0.06) * float(ext)
    min_split_scale = 5.0e-5 * float(ext)
    use_rad_split = max_radii_px is not None and max_radii_px.numel() == n_orig
    if room_blob > 0 and n_orig > 0:
        if use_rad_split:
            large_for_split = (s_max_cur > split_size_thresh) | ((max_radii_px >= float(split_rad_px)) & (s_max_cur > min_split_scale))
        else:
            large_for_split = s_max_cur > split_size_thresh
        is_spec_existing = (
            anchor_state["is_specular"].to(dev)
            if (anchor_state is not None and "is_specular" in anchor_state and int(anchor_state["is_specular"].numel()) == n_orig)
            else torch.zeros(n_orig, device=dev, dtype=torch.bool)
        )
        blob_idx = (
            (~already_split) & (~app_only) & (~is_spec_existing) & vis_ok & large_for_split & geom_active & (op_work >= float(dead_opacity))
        ).nonzero(as_tuple=False).squeeze(-1)
        if blob_idx.numel() > 0:
            if blob_idx.numel() > 1:
                rad_w = max_radii_px[blob_idx].clamp_min(1.0) if use_rad_split else s_max_cur[blob_idx]
                blob_idx = blob_idx[torch.argsort(geom_score[blob_idx] * rad_w, descending=True)]
            raw_bl_cap = max(64, int(math.ceil(float(n_orig) * (0.16 if adaptive_growth else 0.08))))
            bl_cap = min(raw_bl_cap, max(64, int(0.75 * float(paced_total_cap)))) if adaptive_growth else raw_bl_cap
            bl_room = max(1, (room_blob * 2) // 3) if adaptive_growth else (room_blob // 2)
            bl_idx = blob_idx[: min(int(blob_idx.numel()), bl_room, bl_cap)]
            if bl_idx.numel() > 0:
                lm_bl = (max_radii_px[bl_idx] >= 2.0 * float(split_rad_px)) if use_rad_split else None
                n_split += _split_explicit_along_major(
                    field, opt, old_per_g, bl_idx, sc_cur, offset_frac=0.40, scale_mult=0.625, uniform_shrink=True,
                    is_2dgs=is_2dgs, large_mask=lm_bl, anchor_normals=anc_normals, add_lists=add_lists, add_src_indices=add_src_indices,
                )
                already_split[bl_idx] = True

    # 3. Error/gradient-driven adaptive cloning (reserve a small specular reflection quota when enabled)
    spec_reserve = 0
    if (
        float(max_specular_frac) > 0.0
        and anchor_state is not None
        and "is_specular" in anchor_state
        and int(anchor_state["is_specular"].numel()) == n_orig
    ):
        max_spec_tot_res = max(16, int(float(max_specular_frac) * float(max_gaussians)))
        spec_reserve = max(0, max_spec_tot_res - int(anchor_state["is_specular"].sum().item()))
    room_grow = max(0, int(max_gaussians) - spec_reserve - n_orig - n_split)
    n_grow = 0
    if room_grow > 0 and n_orig > 0:
        is_spec_grow = (
            anchor_state["is_specular"].to(dev)
            if (anchor_state is not None and "is_specular" in anchor_state and int(anchor_state["is_specular"].numel()) == n_orig)
            else torch.zeros(n_orig, device=dev, dtype=torch.bool)
        )
        if adaptive_growth:
            hi_grad_mask = (~already_split) & (~app_only) & (~is_spec_grow) & vis_ok & (op_work >= float(dead_opacity)) & geom_active
            elig_idx = hi_grad_mask.nonzero(as_tuple=False).squeeze(-1)
            raw_step_cap = max(96, int(math.ceil(float(n_orig) * max(0.24, float(growth_ratio)))))
            total_step_cap = min(raw_step_cap, paced_total_cap)
            step_cap = max(0, total_step_cap - n_split)
            if elig_idx.numel() == 0 and n_split == 0 and n_orig < int(0.25 * float(max_gaussians)):
                vis_live_g = ((~already_split) & vis_ok & (op_work >= float(dead_opacity))).nonzero(as_tuple=False).squeeze(-1)
                if vis_live_g.numel() > 0:
                    elig_idx = vis_live_g
                    step_cap = max(1, int(math.ceil(float(n_orig) * min(0.08, float(growth_ratio)))))
            n_grow = min(room_grow, int(elig_idx.numel()), step_cap)
        else:
            vis_grow_pool = (vis_ok & (op_work >= float(dead_opacity))).nonzero(as_tuple=False).squeeze(-1)
            if vis_grow_pool.numel() > 0:
                rem_events = max(1, (int(adc_until_step) - int(step)) // max(1, int(adc_interval)) + 1)
                rem_eff = max(1, int(math.ceil(0.8 * float(rem_events))))
                cur_total = max(1, n_orig + n_split)
                r_needed = (float(max_gaussians) / float(cur_total)) ** (1.0 / float(rem_eff)) - 1.0
                target_grow = max(1, int(math.ceil(float(cur_total) * max(float(growth_ratio), r_needed))))
                hi_vis = vis_grow_pool[op_work[vis_grow_pool] >= 0.30]
                elig_idx = hi_vis if hi_vis.numel() >= min(vis_grow_pool.numel(), max(64, target_grow)) else vis_grow_pool
                n_grow = min(room_grow, int(elig_idx.numel()), target_grow)
            else:
                elig_idx = vis_grow_pool

        if n_grow > 0:
            g_mean = geom_score[elig_idx].mean().clamp_min(1e-6)
            # Concentrate 92% of cloning probability onto genuine high-gradient fine details instead of flat smooth roofs
            w_elig = (0.08 * op_work[elig_idx].pow(2) + 0.92 * (geom_score[elig_idx] / g_mean).clamp(max=16.0)).clamp_min(1e-4)
            if sp_w is not None:
                w_elig = (w_elig * sp_w[elig_idx]).clamp_min(1e-6)
            grow_idx = elig_idx[torch.multinomial(w_elig, n_grow, replacement=False)]

            if adaptive_growth:
                o_old_g = op_work[grow_idx]
                o_new_g = torch.where(o_old_g > 0.55, (0.92 * o_old_g).clamp(0.55 if is_2dgs else 0.50, 0.995), o_old_g.clamp(0.004, 0.995))
                field.opacity_logits.data[grow_idx] = torch.logit(o_new_g).unsqueeze(-1)
                # Standard Kerbl 3DGS clone preserves scale so optimizer freely grows planar patches or elongates along edges!
                if is_2dgs:
                    field.log_scales.data[grow_idx, 2] = torch.minimum(field.log_scales.data[grow_idx, 0], field.log_scales.data[grow_idx, 1]) - 4.0
            else:
                extra_g = torch.bincount(grow_idx, minlength=n_orig)
                touched_g = (extra_g > 0).nonzero(as_tuple=False).squeeze(-1)
                ratios_g = 1 + extra_g[touched_g]
                o_old_g = op_work[touched_g]
                s_old_g = torch.exp(field.log_scales.data[touched_g].clamp(-10.0, 4.5))
                o_bin_g, s_new_g = compute_binomial_relocation_state(o_old_g, s_old_g, ratios_g)
                o_floor_g = torch.minimum(o_old_g, torch.full_like(o_old_g, 0.38))
                o_new_g = torch.maximum(o_bin_g, o_floor_g)
                floored_g = (o_new_g > o_bin_g + 1e-4).unsqueeze(-1)
                s_new_g = torch.where(floored_g, torch.minimum(s_new_g, 0.80 * s_old_g), s_new_g)
                field.opacity_logits.data[touched_g] = torch.logit(o_new_g.clamp(0.004, 0.995)).unsqueeze(-1)
                field.log_scales.data[touched_g] = torch.log(s_new_g.clamp_min(1e-7)).clamp(-10.0, 4.5)

            sc_grow = torch.exp(field.log_scales.data[grow_idx].clamp(-10.0, 4.5))
            if is_2dgs or anc_normals is not None:
                sc_grow = torch.stack((sc_grow[:, 0], sc_grow[:, 1], 0.04 * torch.minimum(sc_grow[:, 0], sc_grow[:, 1])), dim=-1)
            jitter = _quat_rotate_vec(field.quats.data[grow_idx], 0.18 * sc_grow * torch.randn_like(sc_grow))
            if anc_normals is not None:
                n_g = anc_normals[grow_idx]
                jitter = jitter - (jitter * n_g).sum(dim=-1, keepdim=True) * n_g
            add_m.append(field.means.data[grow_idx] + jitter)
            add_q.append(field.quats.data[grow_idx])
            add_s.append(field.log_scales.data[grow_idx])
            add_o.append(field.opacity_logits.data[grow_idx])
            add_dc.append(field.sh_dc.data[grow_idx])
            add_rest.append(field.sh_rest.data[grow_idx])
            add_src_indices.append(grow_idx)

    # 4. Strictly-gated Specular / Reflection Layer Spawning (only on high app_conflict over solid opaque surfaces!)
    n_spec_added = 0
    room_spec = max(0, int(max_gaussians) - n_orig - n_split - n_grow)
    if (
        room_spec > 0
        and float(max_specular_frac) > 0.0
        and anchor_state is not None
        and "is_specular" in anchor_state
        and int(anchor_state["is_specular"].numel()) == n_orig
        and int(step) >= int(0.18 * float(max(1, adc_until_step)))
    ):
        is_spec_cur = anchor_state["is_specular"].to(dev)
        max_spec_tot = max(16, int(float(max_specular_frac) * float(max_gaussians)))
        spec_room_glob = max(0, max_spec_tot - int(is_spec_cur.sum().item()))
        if spec_room_glob > 0:
            # High multi-view SH conflict over solid opaque surfaces = genuine metal/glass/water reflection!
            sh_conf = signals["sh_conflict"]
            avg_sh = signals["avg_sh_abs"]
            sh_med_vis = avg_sh[vis_ok].median() if vis_ok.any() else avg_sh.new_zeros(())
            min_vis_sp = 4.0 if n_orig >= 1024 else 1.0
            conf_thr_sp = max(0.42, float(app_conflict_thresh)) if n_orig >= 1024 else min(0.25, float(app_conflict_thresh))
            mag_mult_sp = 2.4 if n_orig >= 1024 else 1.0
            spec_cand = (
                (vis_counts >= min_vis_sp)
                & (op_work >= 0.55)
                & (~is_spec_cur)
                & (~dead_mask)
                & (sh_conf >= conf_thr_sp)
                & (avg_sh >= (sh_med_vis * mag_mult_sp).clamp_min(1e-7))
            )
            spec_idx_all = spec_cand.nonzero(as_tuple=False).squeeze(-1)
            if spec_idx_all.numel() > 0:
                per_step_spec_cap = max(16, int(0.005 * float(n_orig)))
                k_sp = min(room_spec, spec_room_glob, per_step_spec_cap, int(spec_idx_all.numel()))
                if k_sp > 0:
                    if spec_idx_all.numel() > k_sp:
                        # Prioritize strongest view-dependent SH conflict * magnitude
                        sp_scores = sh_conf[spec_idx_all] * avg_sh[spec_idx_all]
                        spec_idx = spec_idx_all[torch.topk(sp_scores, k=k_sp).indices]
                    else:
                        spec_idx = spec_idx_all
                    sc_sp = torch.exp(field.log_scales.data[spec_idx].clamp(-10.0, 4.5)).max(dim=-1).values
                    n_sp_a = anchor_state["normals"][spec_idx].to(dev)
                    # Seat specular reflection child slightly behind/on the reflective surface (never in empty sky!)
                    add_m.append(field.means.data[spec_idx] - (0.20 * sc_sp).unsqueeze(-1) * n_sp_a)
                    add_q.append(field.quats.data[spec_idx])
                    add_s.append(field.log_scales.data[spec_idx])
                    add_o.append(torch.full((k_sp, 1), math.log(0.24 / 0.76), device=dev, dtype=field.opacity_logits.dtype))
                    add_dc.append(field.sh_dc.data[spec_idx])
                    add_rest.append(torch.zeros_like(field.sh_rest.data[spec_idx]))
                    add_src_indices.append(spec_idx)
                    n_spec_added = int(k_sp)

    n_added = n_split + n_grow + n_spec_added
    if n_added > 0:
        if hal_min is not None and hal_max is not None and add_m:
            add_m = [torch.max(torch.min(m_new, hal_max), hal_min) for m_new in add_m]
        field.replace_gaussian_tensors(
            torch.cat((field.means.data, *add_m), dim=0),
            torch.cat((field.quats.data, *add_q), dim=0),
            torch.cat((field.log_scales.data, *add_s), dim=0),
            torch.cat((field.opacity_logits.data, *add_o), dim=0),
            torch.cat((field.sh_dc.data, *add_dc), dim=0),
            torch.cat((field.sh_rest.data, *add_rest), dim=0),
        )
        preserve_adam_after_adc(
            opt, old_per_g, field.per_gaussian_parameters(), torch.arange(n_orig, device=dev, dtype=torch.long), n_added, contiguous_prefix=True
        )
        if anchor_state is not None and add_src_indices:
            src_cat = torch.cat(add_src_indices, dim=0)
            for k_a in list(anchor_state.keys()):
                t_a = anchor_state[k_a]
                if torch.is_tensor(t_a) and t_a.size(0) == n_orig:
                    anchor_state[k_a] = torch.cat((t_a, t_a[src_cat.to(t_a.device)]), dim=0).contiguous()
            if n_spec_added > 0:
                if "is_specular" in anchor_state:
                    anchor_state["is_specular"][-n_spec_added:] = True
                if "max_tilt_rad" in anchor_state:
                    anchor_state["max_tilt_rad"][-n_spec_added:] = math.pi

    return {
        "relocated": n_reloc,
        "split": n_split,
        "cloned": n_grow,
        "specular_added": n_spec_added,
        "pruned": 0,
        "app_conflict_boosts": app_boosts,
        "total": field.num_gaussians,
    }
