"""3DGS-MCMC binomial relocation, quota growth, needle splitting, SGLD noise, and Adam moment preservation."""
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ..geometry import quat_to_rotmat
from ..latent_field import JSTPLatentGaussianField


def _quat_rotate_vec(q: Tensor, v: Tensor) -> Tensor:
    """Rotate 3D vectors v [..., 3] by quaternions q [..., 4] ([w,x,y,z]) without allocating 3x3 matrices."""
    qn = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-12)
    qw = qn[..., :1]
    qv = qn[..., 1:]
    uv = torch.linalg.cross(qv, v, dim=-1)
    uuv = torch.linalg.cross(qv, uv, dim=-1)
    return v + 2.0 * (qw * uv + uuv)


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
    """Migrate Adam moments cleanly after ADC: slice surviving rows, zero-init children, preserve all other params."""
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
def reset_adam_rows(
    opt: torch.optim.Optimizer,
    params: list[torch.nn.Parameter],
    row_idx: Tensor,
) -> None:
    """Zero Adam exp_avg / exp_avg_sq moments in-place on relocated or split parameter rows."""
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
def compute_binomial_relocation_state(
    opacities: Tensor,
    scales: Tensor,
    ratios: Tensor,
) -> tuple[Tensor, Tensor]:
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
        sign = 1.0 if (k % 2 == 1) else -1.0
        term = coeff * pow_o * (sign / math.sqrt(float(k)))
        denom = denom + torch.where(r >= k, term, 0.0)

    scale_mult = (o_old / denom.clamp_min(1e-4)).clamp(0.1, 1.5)
    if scales.ndim > 1:
        scale_mult_e = scale_mult.unsqueeze(-1)
    else:
        scale_mult_e = scale_mult
    new_scales = (scales.double() * scale_mult_e).to(scales.dtype)
    return o_new.reshape_as(opacities).to(opacities.dtype), new_scales


@torch.no_grad()
def inject_mcmc_position_noise(
    field: JSTPLatentGaussianField,
    lr_means: float,
    noise_scale: float,
) -> None:
    """SGLD exploratory jitter modulated by sigmoid(-k*(opacity - 0.05)): only uncertain Gaussians explore."""
    if field.num_gaussians == 0 or lr_means <= 0.0 or noise_scale <= 0.0:
        return
    sc = torch.exp(field.base_log_scales.data.clamp(-10.0, 4.5))
    op = torch.sigmoid(field.base_opacity_logits.data.reshape(-1))
    gate = torch.sigmoid(-50.0 * (op - 0.05)).unsqueeze(-1)
    eps = torch.randn_like(field.means.data)
    delta = float(lr_means) * float(noise_scale) * gate * _quat_rotate_vec(field.quats.data, sc * eps)
    field.means.data.add_(delta)


def _apply_major_axis_split(
    field: JSTPLatentGaussianField,
    opt: torch.optim.Optimizer,
    old_per_g: list[Tensor],
    sp_idx: Tensor,
    sc_cur: Tensor,
    ls_eff_work: Tensor,
    *,
    offset_frac: float,
    scale_mult: float,
    uniform_shrink: bool,
    add_lists: tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor], list[Tensor], list[Tensor], list[Tensor], list[Tensor]],
) -> int:
    """Split selected Gaussians along their local major axes and queue sibling parameters."""
    n_sp = int(sp_idx.numel())
    if n_sp == 0:
        return 0
    dev = field.means.device
    Rm = quat_to_rotmat(field.quats.data[sp_idx])
    sc_sp = sc_cur[sp_idx]
    major_ax = sc_sp.argmax(dim=-1)
    ar_sp = torch.arange(n_sp, device=dev)
    local_off = torch.zeros_like(sc_sp)
    local_off[ar_sp, major_ax] = float(offset_frac) * sc_sp[ar_sp, major_ax]
    world_off = torch.bmm(Rm, local_off.unsqueeze(-1)).squeeze(-1)

    orig_means_sp = field.means.data[sp_idx].clone()
    field.means.data[sp_idx] = orig_means_sp - world_off
    log_m = math.log(float(scale_mult))
    if uniform_shrink:
        field.base_log_scales.data[sp_idx] = (field.base_log_scales.data[sp_idx] + log_m).clamp_min(-9.0)
        ls_eff_work[sp_idx] = (ls_eff_work[sp_idx] + log_m).clamp_min(-9.0)
    else:
        field.base_log_scales.data[sp_idx, major_ax] = (field.base_log_scales.data[sp_idx, major_ax] + log_m).clamp_min(-9.0)
        ls_eff_work[sp_idx, major_ax] = (ls_eff_work[sp_idx, major_ax] + log_m).clamp_min(-9.0)
    reset_adam_rows(opt, old_per_g, sp_idx)

    add_m, add_q, add_s, add_o, add_dc, add_rest, add_z, add_d = add_lists
    add_m.append(orig_means_sp + world_off)
    add_q.append(field.quats.data[sp_idx])
    add_s.append(field.base_log_scales.data[sp_idx])
    add_o.append(field.base_opacity_logits.data[sp_idx])
    add_dc.append(field.base_sh_dc.data[sp_idx])
    add_rest.append(field.base_sh_rest.data[sp_idx])
    add_z.append(F.normalize(field.z_raw.data[sp_idx] + 0.02 * torch.randn_like(field.z_raw.data[sp_idx]), dim=-1))
    if field.use_sparse_delta:
        add_d.append(field.delta_attr.data[sp_idx])
    return n_sp


@torch.no_grad()
def apply_mcmc_step(
    field: JSTPLatentGaussianField,
    opt: torch.optim.Optimizer,
    *,
    avg_pos_abs: Tensor,
    log_s: Tensor,
    op_log: Tensor,
    max_scale_allowed: Tensor,
    max_gaussians: int,
    mcmc_dead_opacity: float,
    mcmc_growth_ratio: float,
    needle_split_ratio: float,
    ext: float,
    step: int,
    adc_interval: int,
    adc_until_step: int,
    pos_grad_thresh: float = 0.0002,
    interior_bounds: tuple[Tensor, Tensor] | None = None,
    halo_bounds: tuple[Tensor, Tensor] | None = None,
) -> dict[str, int]:
    """Perform 3DGS-MCMC dead relocation + major-axis needle splitting + schedule-aware quota growth."""
    n_orig = field.num_gaussians
    dev = field.means.device
    scales = torch.exp(log_s.clamp(-10.0, 5.0))
    scales_max = scales.max(dim=-1).values
    op = torch.sigmoid(op_log.reshape(-1))

    sp_w: Tensor | None = None
    hal_min: Tensor | None = None
    hal_max: Tensor | None = None
    if interior_bounds is not None and n_orig > 0:
        int_min = interior_bounds[0].to(device=dev, dtype=torch.float32).view(1, 3)
        int_max = interior_bounds[1].to(device=dev, dtype=torch.float32).view(1, 3)
        in_int = ((field.means.data >= int_min) & (field.means.data < int_max)).all(dim=-1)
        sp_w = torch.where(in_int, 2.5, 0.55)
    if halo_bounds is not None and n_orig > 0:
        hal_min = halo_bounds[0].to(device=dev, dtype=torch.float32).view(1, 3)
        hal_max = halo_bounds[1].to(device=dev, dtype=torch.float32).view(1, 3)
        in_hal = ((field.means.data >= hal_min) & (field.means.data <= hal_max)).all(dim=-1)
        sp_w = torch.where(in_hal, sp_w if sp_w is not None else torch.ones_like(op), 0.05)

    dead_mask = (op < float(mcmc_dead_opacity)) | (scales_max >= max_scale_allowed)
    if int((~dead_mask).sum().item()) < min(64, n_orig):
        dead_mask = torch.zeros(n_orig, dtype=torch.bool, device=dev)

    dead_idx = dead_mask.nonzero(as_tuple=False).squeeze(-1)
    live_idx = (~dead_mask).nonzero(as_tuple=False).squeeze(-1)
    n_reloc = int(dead_idx.numel())

    op_work = op.clone()
    ls_eff_work = log_s.clone()
    old_per_g = field.per_gaussian_parameters()

    # 1. Binomial relocation of dead/oversized Gaussians onto high-opacity live parents
    if n_reloc > 0 and live_idx.numel() > 0:
        hi_live = live_idx[op[live_idx] >= 0.35]
        pool_live = hi_live if hi_live.numel() >= min(live_idx.numel(), max(64, n_reloc)) else live_idx
        w_live = op[pool_live].pow(2).clamp_min(1e-4)
        if sp_w is not None:
            w_live = (w_live * sp_w[pool_live]).clamp_min(1e-6)
        sampled_local = torch.multinomial(w_live, n_reloc, replacement=(n_reloc > pool_live.numel()))
        extra_cnt = torch.bincount(sampled_local, minlength=pool_live.numel())
        touched_local = (extra_cnt > 0).nonzero(as_tuple=False).squeeze(-1)
        parent_idx = pool_live[touched_local]
        ratios = 1 + extra_cnt[touched_local]

        o_old_p = op[parent_idx]
        s_old_base = torch.exp(field.base_log_scales.data[parent_idx].clamp(-10.0, 4.5))
        o_new_p, s_new_base = compute_binomial_relocation_state(o_old_p, s_old_base, ratios)
        o_floor_r = torch.minimum(o_old_p, torch.full_like(o_old_p, 0.38))
        o_new_p = torch.maximum(o_new_p, o_floor_r)
        d_log_op = (
            torch.logit(o_new_p.clamp(0.004, 0.995)) - torch.logit(o_old_p.clamp(1e-4, 0.9999))
        ).unsqueeze(-1)
        d_log_s = torch.log(s_new_base.clamp_min(1e-7)) - torch.log(s_old_base.clamp_min(1e-7))

        field.base_opacity_logits.data[parent_idx] = (field.base_opacity_logits.data[parent_idx] + d_log_op).clamp(-8.0, 8.0)
        field.base_log_scales.data[parent_idx] = (field.base_log_scales.data[parent_idx] + d_log_s).clamp(-10.0, 4.5)
        op_work[parent_idx] = o_new_p
        ls_eff_work[parent_idx] = ls_eff_work[parent_idx] + d_log_s

        child_src = pool_live[sampled_local]
        field.means.data[dead_idx] = field.means.data[child_src]
        field.quats.data[dead_idx] = field.quats.data[child_src]
        field.base_log_scales.data[dead_idx] = field.base_log_scales.data[child_src]
        field.base_opacity_logits.data[dead_idx] = field.base_opacity_logits.data[child_src]
        field.base_sh_dc.data[dead_idx] = field.base_sh_dc.data[child_src]
        field.base_sh_rest.data[dead_idx] = field.base_sh_rest.data[child_src]
        field.z_raw.data[dead_idx] = F.normalize(
            field.z_raw.data[child_src] + 0.02 * torch.randn_like(field.z_raw.data[child_src]), dim=-1
        )
        if field.use_sparse_delta:
            field.delta_attr.data[dead_idx] = field.delta_attr.data[child_src]
        op_work[dead_idx] = op_work[child_src]
        ls_eff_work[dead_idx] = ls_eff_work[child_src]

        reset_adam_rows(opt, old_per_g, dead_idx)

    # 2a. Major-axis needle splitting (and budget-saturated needle trim for extreme outliers)
    sc_cur = torch.exp(ls_eff_work.clamp(-10.0, 5.0))
    s_max_cur = sc_cur.max(dim=-1).values
    s_min_cur = sc_cur.min(dim=-1).values.clamp_min(1e-8)
    aspect_cur = s_max_cur / s_min_cur

    add_m: list[Tensor] = []
    add_q: list[Tensor] = []
    add_s: list[Tensor] = []
    add_o: list[Tensor] = []
    add_dc: list[Tensor] = []
    add_rest: list[Tensor] = []
    add_z: list[Tensor] = []
    add_d: list[Tensor] = []
    add_lists = (add_m, add_q, add_s, add_o, add_dc, add_rest, add_z, add_d)

    n_split = 0
    already_split = torch.zeros(n_orig, dtype=torch.bool, device=dev)
    room_total = max(0, int(max_gaussians) - n_orig)
    if needle_split_ratio > 0.0:
        needle_mask = (aspect_cur > float(needle_split_ratio)) & (s_max_cur > 1e-4 * float(ext)) & (op_work >= float(mcmc_dead_opacity))
        needle_idx = needle_mask.nonzero(as_tuple=False).squeeze(-1)
        if needle_idx.numel() > 0:
            if needle_idx.numel() > 1:
                order_n = torch.argsort(aspect_cur[needle_idx], descending=True)
                needle_idx = needle_idx[order_n]
            if room_total > 0:
                n_needle = min(int(needle_idx.numel()), room_total, max(64, n_orig // 12))
                sp_idx = needle_idx[:n_needle]
                n_split += _apply_major_axis_split(
                    field,
                    opt,
                    old_per_g,
                    sp_idx,
                    sc_cur,
                    ls_eff_work,
                    offset_frac=0.45,
                    scale_mult=0.55,
                    uniform_shrink=False,
                    add_lists=add_lists,
                )
                already_split[sp_idx] = True

            rem_needles = needle_idx[n_split:]
            if rem_needles.numel() > 0:
                extreme = rem_needles[aspect_cur[rem_needles] > max(9.0, float(needle_split_ratio) * 1.05)]
                if extreme.numel() > 0:
                    ex_ax = sc_cur[extreme].argmax(dim=-1)
                    field.base_log_scales.data[extreme, ex_ax] = (
                        field.base_log_scales.data[extreme, ex_ax] + math.log(0.70)
                    ).clamp_min(-9.0)

    # 2b. Large high-gradient blurry blob splitting (uniform 0.625x shrink preserves aspect ratio & opacity)
    room_blob = max(0, int(max_gaussians) - n_orig - n_split)
    if room_blob // 2 > 0 and n_orig > 0:
        blob_mask = (
            (~already_split)
            & (s_max_cur > 0.05 * float(ext))
            & (avg_pos_abs > float(pos_grad_thresh))
            & (op_work >= float(mcmc_dead_opacity))
        )
        blob_idx = blob_mask.nonzero(as_tuple=False).squeeze(-1)
        if blob_idx.numel() > 0:
            if blob_idx.numel() > 1:
                blob_score = avg_pos_abs[blob_idx] * s_max_cur[blob_idx]
                blob_idx = blob_idx[torch.argsort(blob_score, descending=True)]
            n_blob = min(int(blob_idx.numel()), room_blob // 2, max(16, n_orig // 16))
            bl_idx = blob_idx[:n_blob]
            n_split += _apply_major_axis_split(
                field,
                opt,
                old_per_g,
                bl_idx,
                sc_cur,
                ls_eff_work,
                offset_frac=0.40,
                scale_mult=0.625,
                uniform_shrink=True,
                add_lists=add_lists,
            )
            already_split[bl_idx] = True

    # 3. Schedule-aware MCMC quota growth toward max_gaussians (prioritize high-gradient blurry regions)
    room_grow = max(0, int(max_gaussians) - n_orig - n_split)
    n_grow = 0
    if room_grow > 0 and n_orig > 0:
        rem_events = max(1, (int(adc_until_step) - int(step)) // max(1, int(adc_interval)) + 1)
        rem_eff = max(1, int(math.ceil(0.8 * float(rem_events))))
        cur_total = max(1, n_orig + n_split)
        r_needed = (float(max_gaussians) / float(cur_total)) ** (1.0 / float(rem_eff)) - 1.0
        r_step = max(float(mcmc_growth_ratio), r_needed)
        n_grow = min(room_grow, max(1, int(math.ceil(float(cur_total) * r_step))))

        pos_mean = avg_pos_abs.mean().clamp_min(1e-6)
        elig_idx = (op_work >= 0.35).nonzero(as_tuple=False).squeeze(-1)
        if elig_idx.numel() < min(n_orig, max(64, n_grow)):
            if n_orig <= 64:
                elig_idx = torch.arange(n_orig, device=dev, dtype=torch.long)
            else:
                elig_idx = torch.topk(op_work, k=min(n_orig, max(64, n_grow * 2))).indices
        w_elig = (
            0.35 * op_work[elig_idx].pow(2)
            + 0.65 * (avg_pos_abs[elig_idx] / pos_mean).clamp(max=8.0)
        ).clamp_min(1e-4)
        if sp_w is not None:
            w_elig = (w_elig * sp_w[elig_idx]).clamp_min(1e-6)
        sampled_e = torch.multinomial(w_elig, n_grow, replacement=(n_grow > elig_idx.numel()))
        grow_idx = elig_idx[sampled_e]
        extra_g = torch.bincount(grow_idx, minlength=n_orig)
        touched_g = (extra_g > 0).nonzero(as_tuple=False).squeeze(-1)
        ratios_g = 1 + extra_g[touched_g]

        o_old_g = op_work[touched_g]
        s_old_g_base = torch.exp(field.base_log_scales.data[touched_g].clamp(-10.0, 4.5))
        o_new_g, s_new_g_base = compute_binomial_relocation_state(o_old_g, s_old_g_base, ratios_g)
        o_floor = torch.minimum(o_old_g, torch.full_like(o_old_g, 0.38))
        o_new_g = torch.maximum(o_new_g, o_floor)
        d_log_op_g = (
            torch.logit(o_new_g.clamp(0.004, 0.995)) - torch.logit(o_old_g.clamp(1e-4, 0.9999))
        ).unsqueeze(-1)
        d_log_s_g = torch.log(s_new_g_base.clamp_min(1e-7)) - torch.log(s_old_g_base.clamp_min(1e-7))

        field.base_opacity_logits.data[touched_g] = (field.base_opacity_logits.data[touched_g] + d_log_op_g).clamp(-8.0, 8.0)
        field.base_log_scales.data[touched_g] = (field.base_log_scales.data[touched_g] + d_log_s_g).clamp(-10.0, 4.5)

        sc_grow = torch.exp(field.base_log_scales.data[grow_idx].clamp(-10.0, 4.5))
        jitter = _quat_rotate_vec(field.quats.data[grow_idx], 0.15 * sc_grow * torch.randn_like(sc_grow))
        add_m.append(field.means.data[grow_idx] + jitter)
        add_q.append(field.quats.data[grow_idx])
        add_s.append(field.base_log_scales.data[grow_idx])
        add_o.append(field.base_opacity_logits.data[grow_idx])
        add_dc.append(field.base_sh_dc.data[grow_idx])
        add_rest.append(field.base_sh_rest.data[grow_idx])
        add_z.append(
            F.normalize(field.z_raw.data[grow_idx] + 0.02 * torch.randn_like(field.z_raw.data[grow_idx]), dim=-1)
        )
        if field.use_sparse_delta:
            add_d.append(field.delta_attr.data[grow_idx])

    n_added = n_split + n_grow
    if n_added > 0:
        if hal_min is not None and hal_max is not None and add_m:
            add_m = [torch.max(torch.min(m_new, hal_max), hal_min) for m_new in add_m]
        surv_idx = torch.arange(n_orig, device=dev, dtype=torch.long)
        field._replace_gaussian_tensors(
            torch.cat((field.means.data, *add_m), dim=0),
            torch.cat((field.quats.data, *add_q), dim=0),
            torch.cat((field.base_log_scales.data, *add_s), dim=0),
            torch.cat((field.base_opacity_logits.data, *add_o), dim=0),
            torch.cat((field.base_sh_dc.data, *add_dc), dim=0),
            torch.cat((field.base_sh_rest.data, *add_rest), dim=0),
            torch.cat((field.z_raw.data, *add_z), dim=0),
            torch.cat((field.delta_attr.data, *add_d), dim=0) if field.use_sparse_delta else field.delta_attr.data,
        )
        preserve_adam_after_adc(
            opt,
            old_per_g,
            field.per_gaussian_parameters(),
            surv_idx,
            n_added,
            contiguous_prefix=True,
        )

    return {
        "relocated": n_reloc,
        "split": n_split,
        "cloned": n_grow,
        "pruned": 0,
        "total": field.num_gaussians,
    }
