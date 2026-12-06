"""Unified JSTP conflict-attribution + 3DGS-MCMC binomial relocation, surfel-safe needle splitting & Adam preservation."""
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
def inject_mcmc_position_noise(field, lr_means: float, noise_scale: float, *, is_2dgs: bool = False) -> None:
    """SGLD exploratory jitter modulated by sigmoid(-50*(opacity - 0.05)): only uncertain primitives explore."""
    if lr_means <= 0.0 or noise_scale <= 0.0:
        return
    if getattr(field, "field_type", "explicit") == "anchor_latent":
        if field.num_anchors == 0:
            return
        sc = torch.exp(field.anchor_log_scales.data.clamp(-10.0, 4.5))
        op = torch.sigmoid(field.anchor_opacity_logits.data.reshape(-1))
        gate = torch.sigmoid(-50.0 * (op - 0.05)).unsqueeze(-1)
        field.anchor_means.data.add_(float(lr_means) * float(noise_scale) * gate * sc * torch.randn_like(field.anchor_means.data))
        return
    if field.num_gaussians == 0:
        return
    sc = torch.exp(field.log_scales.data.clamp(-10.0, 4.5))
    if is_2dgs:
        # Keep 2DGS exploratory jitter tangent-dominant so surfels stay tightly seated on the surface
        sc = torch.stack((sc[:, 0], sc[:, 1], 0.10 * torch.minimum(sc[:, 0], sc[:, 1])), dim=-1)
    op = torch.sigmoid(field.opacity_logits.data.reshape(-1))
    gate = torch.sigmoid(-50.0 * (op - 0.05)).unsqueeze(-1)
    delta = float(lr_means) * float(noise_scale) * gate * _quat_rotate_vec(field.quats.data, sc * torch.randn_like(field.means.data))
    field.means.data.add_(delta)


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
    add_lists: tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor], list[Tensor], list[Tensor]],
) -> int:
    n_sp = int(sp_idx.numel())
    if n_sp == 0:
        return 0
    dev = field.means.device
    Rm = quat_to_rotmat(field.quats.data[sp_idx])
    sc_sp = sc_cur[sp_idx]
    major_ax = sc_sp[:, :2].argmax(dim=-1) if is_2dgs else sc_sp.argmax(dim=-1)
    ar_sp = torch.arange(n_sp, device=dev)
    local_off = torch.zeros_like(sc_sp)
    local_off[ar_sp, major_ax] = float(offset_frac) * sc_sp[ar_sp, major_ax]
    world_off = torch.bmm(Rm, local_off.unsqueeze(-1)).squeeze(-1)

    orig_m = field.means.data[sp_idx].clone()
    field.means.data[sp_idx] = orig_m - world_off
    log_m = math.log(float(scale_mult))
    if uniform_shrink:
        if is_2dgs:
            field.log_scales.data[sp_idx, :2] = (field.log_scales.data[sp_idx, :2] + log_m).clamp_min(-9.0)
            field.log_scales.data[sp_idx, 2] = torch.minimum(field.log_scales.data[sp_idx, 0], field.log_scales.data[sp_idx, 1]) - 4.0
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
    return n_sp


@torch.no_grad()
def _apply_anchor_growth_step(
    field,
    opt: torch.optim.Optimizer,
    *,
    geom_score: Tensor,
    vis_counts: Tensor,
    max_gaussians: int,
    dead_opacity: float,
    growth_ratio: float,
    step: int,
    adc_interval: int,
    adc_until_step: int,
) -> dict[str, int]:
    """Relocate dead anchors and grow new anchors strictly from visibly observed anchors toward max_gaussians // k_children."""
    n_orig = field.num_anchors
    dev = field.anchor_means.device
    max_anc = max(16, int(max_gaussians) // max(1, field.k_children))
    op = torch.sigmoid(field.anchor_opacity_logits.data.reshape(-1))
    old_p = field.per_anchor_parameters()
    vis_ok = vis_counts > 0

    dead_mask = op < float(dead_opacity)
    if int((~dead_mask).sum().item()) < min(32, max(8, n_orig // 2)):
        dead_mask = torch.zeros(n_orig, dtype=torch.bool, device=dev)
    dead_idx = dead_mask.nonzero(as_tuple=False).squeeze(-1)
    vis_live = ((~dead_mask) & vis_ok).nonzero(as_tuple=False).squeeze(-1)
    live_idx = vis_live if vis_live.numel() >= min(16, max(1, int((~dead_mask).sum().item()))) else (~dead_mask).nonzero(as_tuple=False).squeeze(-1)
    n_reloc = int(dead_idx.numel())

    if n_reloc > 0 and live_idx.numel() > 0:
        w_l = (op[live_idx].pow(2) + 0.5 * geom_score[live_idx] / geom_score[live_idx].mean().clamp_min(1e-6)).clamp_min(1e-4)
        src = live_idx[torch.multinomial(w_l, n_reloc, replacement=(n_reloc > live_idx.numel()))]
        sc_src = torch.exp(field.anchor_log_scales.data[src].clamp(-10.0, 4.5))
        field.anchor_means.data[dead_idx] = field.anchor_means.data[src] + 0.25 * sc_src * torch.randn_like(sc_src)
        field.anchor_log_scales.data[dead_idx] = (field.anchor_log_scales.data[src] + math.log(0.8)).clamp(-10.0, 4.5)
        field.anchor_opacity_logits.data[dead_idx] = field.anchor_opacity_logits.data[src]
        field.anchor_sh_dc.data[dead_idx] = field.anchor_sh_dc.data[src]
        field.anchor_z.data[dead_idx] = field.anchor_z.data[src] + 0.05 * torch.randn_like(field.anchor_z.data[src])
        field.child_offsets.data[dead_idx] = field.child_offsets.data[src]
        reset_adam_rows(opt, old_p, dead_idx)

    room = max(0, max_anc - n_orig)
    n_grow = 0
    elig_a = (vis_ok & (op >= float(dead_opacity))).nonzero(as_tuple=False).squeeze(-1)
    if room > 0 and elig_a.numel() > 0:
        rem_events = max(1, (int(adc_until_step) - int(step)) // max(1, int(adc_interval)) + 1)
        r_needed = (float(max_anc) / float(n_orig)) ** (1.0 / float(max(1, int(math.ceil(0.8 * rem_events))))) - 1.0
        n_grow = min(room, int(elig_a.numel()), max(1, int(math.ceil(float(n_orig) * max(float(growth_ratio), r_needed)))))
        w_g = (0.35 * op[elig_a].pow(2) + 0.65 * (geom_score[elig_a] / geom_score[elig_a].mean().clamp_min(1e-6)).clamp(max=8.0)).clamp_min(1e-4)
        grow_idx = elig_a[torch.multinomial(w_g, n_grow, replacement=False)]
        sc_g = torch.exp(field.anchor_log_scales.data[grow_idx].clamp(-10.0, 4.5))
        field.replace_anchor_tensors(
            torch.cat((field.anchor_means.data, field.anchor_means.data[grow_idx] + 0.25 * sc_g * torch.randn_like(sc_g)), dim=0),
            torch.cat((field.anchor_log_scales.data, (field.anchor_log_scales.data[grow_idx] + math.log(0.8)).clamp(-10.0, 4.5)), dim=0),
            torch.cat((field.anchor_opacity_logits.data, field.anchor_opacity_logits.data[grow_idx]), dim=0),
            torch.cat((field.anchor_sh_dc.data, field.anchor_sh_dc.data[grow_idx]), dim=0),
            torch.cat((field.anchor_z.data, field.anchor_z.data[grow_idx] + 0.05 * torch.randn_like(field.anchor_z.data[grow_idx])), dim=0),
            torch.cat((field.child_offsets.data, field.child_offsets.data[grow_idx]), dim=0),
        )
        preserve_adam_after_adc(
            opt, old_p, field.per_anchor_parameters(), torch.arange(n_orig, device=dev, dtype=torch.long), n_grow, contiguous_prefix=True
        )
    return {"relocated": n_reloc, "split": 0, "cloned": n_grow, "pruned": 0, "total": field.num_gaussians}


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
) -> dict[str, int]:
    """Unified JSTP conflict-attribution + error-driven adaptive 2DGS/3DGS growth, surfel-safe needle split & Adam preservation."""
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

    if getattr(field, "field_type", "explicit") == "anchor_latent":
        res = _apply_anchor_growth_step(
            field, opt, geom_score=geom_score, vis_counts=vis_counts, max_gaussians=max_gaussians,
            dead_opacity=dead_opacity, growth_ratio=growth_ratio,
            step=step, adc_interval=adc_interval, adc_until_step=adc_until_step,
        )
        res["app_conflict_boosts"] = app_boosts
        return res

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
    dead_mask = (op < float(dead_opacity)) | (scales_max >= max_scale_allowed)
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
                    field, opt, old_per_g, sp_idx, sc_cur, offset_frac=0.45, scale_mult=0.55, uniform_shrink=False, is_2dgs=is_2dgs, add_lists=add_lists
                )
                already_split[sp_idx] = True
            rem_needles = needle_idx[n_split:]
            if rem_needles.numel() > 0:
                extreme = rem_needles[(aspect_needle[rem_needles] > max(9.0, float(needle_split_ratio) * 1.05)) | ((not is_2dgs) and (aspect_flat[rem_needles] > billboard_ratio * 1.1))]
                if extreme.numel() > 0:
                    ex_ax = sc_cur[extreme, :2].argmax(dim=-1) if is_2dgs else sc_cur[extreme].argmax(dim=-1)
                    field.log_scales.data[extreme, ex_ax] = (field.log_scales.data[extreme, ex_ax] + math.log(0.70)).clamp_min(-9.0)

    # 2b. High-gradient screen-space & world-scale splitting (scale-invariant across tabletop & 150m aerial scenes!)
    room_blob = max(0, int(max_gaussians) - n_orig - n_split)
    split_size_thresh = (0.008 if adaptive_growth else 0.05) * float(ext)
    min_split_scale = 1.5e-4 * float(ext)
    use_rad_split = max_radii_px is not None and max_radii_px.numel() == n_orig
    if room_blob > 0 and n_orig > 0:
        if use_rad_split:
            large_for_split = (s_max_cur > split_size_thresh) | ((max_radii_px >= float(split_rad_px)) & (s_max_cur > min_split_scale))
        else:
            large_for_split = s_max_cur > split_size_thresh
        blob_idx = (
            (~already_split) & (~app_only) & vis_ok & large_for_split & geom_active & (op_work >= float(dead_opacity))
        ).nonzero(as_tuple=False).squeeze(-1)
        if blob_idx.numel() > 0:
            if blob_idx.numel() > 1:
                rad_w = max_radii_px[blob_idx].clamp_min(1.0) if use_rad_split else s_max_cur[blob_idx]
                blob_idx = blob_idx[torch.argsort(geom_score[blob_idx] * rad_w, descending=True)]
            bl_cap = max(64, int(math.ceil(float(n_orig) * (0.16 if adaptive_growth else 0.08))))
            bl_room = max(1, (room_blob * 2) // 3) if adaptive_growth else (room_blob // 2)
            bl_idx = blob_idx[: min(int(blob_idx.numel()), bl_room, bl_cap)]
            if bl_idx.numel() > 0:
                n_split += _split_explicit_along_major(
                    field, opt, old_per_g, bl_idx, sc_cur, offset_frac=0.40, scale_mult=0.625, uniform_shrink=True, is_2dgs=is_2dgs, add_lists=add_lists
                )
                already_split[bl_idx] = True

    # 3. Error/gradient-driven adaptive cloning (fine-detail growth without blind quota flooding)
    room_grow = max(0, int(max_gaussians) - n_orig - n_split)
    n_grow = 0
    if room_grow > 0 and n_orig > 0:
        if adaptive_growth:
            hi_grad_mask = (~already_split) & (~app_only) & vis_ok & (op_work >= float(dead_opacity)) & geom_active
            elig_idx = hi_grad_mask.nonzero(as_tuple=False).squeeze(-1)
            total_step_cap = max(96, int(math.ceil(float(n_orig) * max(0.24, float(growth_ratio)))))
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
            w_elig = (0.25 * op_work[elig_idx].pow(2) + 0.75 * (geom_score[elig_idx] / g_mean).clamp(max=8.0)).clamp_min(1e-4)
            if sp_w is not None:
                w_elig = (w_elig * sp_w[elig_idx]).clamp_min(1e-6)
            grow_idx = elig_idx[torch.multinomial(w_elig, n_grow, replacement=False)]

            if adaptive_growth:
                o_old_g = op_work[grow_idx]
                o_new_g = torch.where(o_old_g > 0.55, (0.88 * o_old_g).clamp(0.50, 0.995), o_old_g.clamp(0.004, 0.995))
                field.opacity_logits.data[grow_idx] = torch.logit(o_new_g).unsqueeze(-1)
                if is_2dgs:
                    field.log_scales.data[grow_idx, :2] = (field.log_scales.data[grow_idx, :2] + math.log(0.82)).clamp(-10.0, 4.5)
                    field.log_scales.data[grow_idx, 2] = torch.minimum(field.log_scales.data[grow_idx, 0], field.log_scales.data[grow_idx, 1]) - 4.0
                else:
                    field.log_scales.data[grow_idx] = (field.log_scales.data[grow_idx] + math.log(0.82)).clamp(-10.0, 4.5)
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
            if is_2dgs:
                sc_grow = torch.stack((sc_grow[:, 0], sc_grow[:, 1], 0.05 * torch.minimum(sc_grow[:, 0], sc_grow[:, 1])), dim=-1)
            jitter = _quat_rotate_vec(field.quats.data[grow_idx], 0.18 * sc_grow * torch.randn_like(sc_grow))
            add_m.append(field.means.data[grow_idx] + jitter)
            add_q.append(field.quats.data[grow_idx])
            add_s.append(field.log_scales.data[grow_idx])
            add_o.append(field.opacity_logits.data[grow_idx])
            add_dc.append(field.sh_dc.data[grow_idx])
            add_rest.append(field.sh_rest.data[grow_idx])

    n_added = n_split + n_grow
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

    return {
        "relocated": n_reloc,
        "split": n_split,
        "cloned": n_grow,
        "pruned": 0,
        "app_conflict_boosts": app_boosts,
        "total": field.num_gaussians,
    }
