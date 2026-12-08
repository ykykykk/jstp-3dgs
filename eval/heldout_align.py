"""Shared early-stopping held-out test-time pose (+ optional exposure) alignment helper."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import torch
from torch import Tensor

from ..core.geometry import se3_exp
from ..train.renderer import photometric_loss_batch, psnr_from_rgb, render_gaussians_batch, render_gaussians_tiled


@dataclass
class HeldoutAlignChunkResult:
    raw_psnrs: list[float]
    raw_alphas: list[float]
    aligned_psnrs: list[float]
    best_poses: list[Tensor]
    d_rot_deg: list[float]
    d_trans: list[float]
    half_steps_run: int
    full_steps_run: int


def align_heldout_chunk(
    means_f: Tensor,
    quats_f: Tensor,
    ls_f: Tensor,
    op_f: Tensor,
    sh_f: Tensor,
    T_init_b: Tensor,
    K_f: Tensor,
    h_imgs: Tensor,
    f_imgs: Tensor,
    *,
    sh_degree: int,
    backend: str = "auto",
    surface_mode: str = "3dgs",
    packed: bool = True,
    antialiased: bool = True,
    tile_size: int = 16,
    depth_chunk: int = 64,
    apply_fixed_exposure: Callable[[Tensor], Tensor] | None = None,
    optimize_exposure: bool = False,
    half_steps: int = 24,
    full_steps: int = 24,
    early_stop_min_steps: int = 6,
    early_stop_patience: int = 4,
    early_stop_rel_tol: float = 1e-3,
    full_res_gain_gate_db: float = 0.05,
    full_res_xi_gate: float = 3e-3,
) -> HeldoutAlignChunkResult:
    """Coarse-to-fine test-time SE(3) pose alignment for a chunk of held-out views with plateau early stopping.

    Avoids wasting 30+30 full-resolution backward passes when poses are already geometry-locked
    while retaining full alignment sensitivity whenever genuine pose/exposure drift exists.
    """
    dev = means_f.device
    c_eval = int(T_init_b.size(0))
    height, width = int(f_imgs.shape[1]), int(f_imgs.shape[2])
    is_ultrares = (width * height) > 4_000_000

    use_opt_exp = bool(optimize_exposure) and (apply_fixed_exposure is None)
    d_xi = torch.zeros((c_eval, 6), device=dev, dtype=torch.float32, requires_grad=True)
    gain_h = torch.ones((c_eval, 1, 1, 3), device=dev, dtype=torch.float32, requires_grad=use_opt_exp)
    bias_h = torch.zeros((c_eval, 1, 1, 3), device=dev, dtype=torch.float32, requires_grad=use_opt_exp)
    params_h = [d_xi, gain_h, bias_h] if use_opt_exp else [d_xi]

    def _apply_exp(rgb_bhwc: Tensor) -> Tensor:
        if apply_fixed_exposure is not None:
            return apply_fixed_exposure(rgb_bhwc)
        if not use_opt_exp:
            return rgb_bhwc
        return (rgb_bhwc * gain_h.clamp(0.72, 1.38) + bias_h.clamp(-0.18, 0.18)).clamp(0.0, 1.0)

    def _eval_full_exact(T_batch: Tensor) -> tuple[list[float], list[float]]:
        psnrs_out, alphas_out = [], []
        if is_ultrares:
            for ci in range(c_eval):
                gt_c = f_imgs[ci].detach().cpu()
                bg_c = gt_c.mean(dim=(0, 1)).to(dev)
                pred_c, alp_c = render_gaussians_tiled(
                    means_f, quats_f, ls_f, op_f, sh_f, T_batch[ci], K_f, width, height,
                    sh_degree=sh_degree, bg_color=bg_c, tile_size=tile_size, depth_chunk=depth_chunk,
                    need_depth=False, backend=backend, surface_mode=surface_mode, packed=packed,
                    antialiased=antialiased, out_device="cpu",
                )
                if apply_fixed_exposure is not None:
                    pred_c = apply_fixed_exposure(pred_c.unsqueeze(0).to(dev))[0].cpu()
                elif use_opt_exp:
                    g_c = gain_h[ci].detach().cpu().clamp(0.72, 1.38)
                    b_c = bias_h[ci].detach().cpu().clamp(-0.18, 0.18)
                    pred_c = (pred_c * g_c + b_c).clamp(0.0, 1.0)
                psnrs_out.append(psnr_from_rgb(pred_c, gt_c))
                alphas_out.append(float(alp_c.mean().item()))
                del pred_c, alp_c
            return psnrs_out, alphas_out
        bg_f = f_imgs.mean(dim=(1, 2)).to(dev)
        out_f = render_gaussians_batch(
            means_f, quats_f, ls_f, op_f, sh_f, T_batch, K_f, width, height,
            sh_degree=sh_degree, bg_color=bg_f, tile_size=tile_size, depth_chunk=depth_chunk,
            need_depth=False, backend=backend, surface_mode=surface_mode, packed=packed, antialiased=antialiased,
        )
        pred_f = _apply_exp(out_f.rgb)
        for ci in range(c_eval):
            psnrs_out.append(psnr_from_rgb(pred_f[ci], f_imgs[ci].to(dev)))
            alphas_out.append(float(out_f.alpha[ci].mean().item()))
        return psnrs_out, alphas_out

    if is_ultrares:
        # Exact 1:1 centered native-pixel optimization window (zero downscaling, <2 GB VRAM on 45MP photos!)
        cw = min(width, 2048)
        ch = min(height, 1365)
        x0 = (width - cw) // 2
        y0 = (height - ch) // 2
        K_opt = K_f.clone()
        K_opt[0, 2] = K_f[0, 2] - float(x0)
        K_opt[1, 2] = K_f[1, 2] - float(y0)
        opt_imgs = f_imgs[:, y0 : y0 + ch, x0 : x0 + cw, :].to(dev).contiguous()
        bg_opt = opt_imgs.mean(dim=(1, 2))
        hw, hh, Kh, bg_half, bg_full = cw, ch, K_opt, bg_opt, bg_opt
        h_imgs_use = opt_imgs
        f_imgs_use = opt_imgs
    else:
        hh, hw = int(h_imgs.shape[1]), int(h_imgs.shape[2])
        Kh = (
            torch.diag(
                torch.tensor([float(hw) / max(1.0, float(width)), float(hh) / max(1.0, float(height)), 1.0], device=dev)
            )
            @ K_f
        )
        bg_half = h_imgs.mean(dim=(1, 2))
        bg_full = f_imgs.mean(dim=(1, 2))
        h_imgs_use = h_imgs
        f_imgs_use = f_imgs

    with torch.no_grad():
        raw_psnrs, raw_alphas = _eval_full_exact(T_init_b)

    best_psnr = list(raw_psnrs)
    best_T = [T_init_b[ci].detach().clone() for ci in range(c_eval)]

    def _run_stage(
        n_steps: int,
        lr0: float,
        lr1: float,
        *,
        use_half: bool,
        min_steps: int,
    ) -> int:
        if n_steps <= 0:
            return 0
        opt = torch.optim.Adam(params_h, lr=lr0)
        best_loss = float("inf")
        stale = 0
        steps_done = 0
        K_use = Kh if (use_half or is_ultrares) else K_f
        w_use, h_use = (hw, hh) if (use_half or is_ultrares) else (width, height)
        bg_use = bg_half if (use_half or is_ultrares) else bg_full
        tgt_use = h_imgs_use if (use_half or is_ultrares) else f_imgs_use
        blur_f = 1.2 if (use_half and not is_ultrares) else 1.0

        for st_h in range(n_steps):
            lr_cur = lr0 + (lr1 - lr0) * (float(st_h) / float(max(1, n_steps - 1)))
            for g_h in opt.param_groups:
                g_h["lr"] = lr_cur
            opt.zero_grad(set_to_none=True)
            T_h = torch.bmm(se3_exp(d_xi), T_init_b)
            oh = render_gaussians_batch(
                means_f, quats_f, ls_f, op_f, sh_f, T_h, K_use, w_use, h_use,
                sh_degree=sh_degree, bg_color=bg_use, tile_size=tile_size, depth_chunk=depth_chunk,
                scale_blur_factor=blur_f, need_depth=False, backend=backend,
                surface_mode=surface_mode, packed=packed, antialiased=antialiased,
            )
            ph = _apply_exp(oh.rgb)
            exp_reg_h = (
                0.01 * ((gain_h - 1.0).square().mean() + bias_h.square().mean())
                if use_opt_exp
                else ph.new_zeros(())
            )
            loss = photometric_loss_batch(ph, tgt_use, reduction="mean") * float(c_eval) + exp_reg_h
            loss_val = float(loss.detach().item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_([d_xi], 1.0)
            opt.step()
            steps_done = st_h + 1

            if math.isfinite(loss_val) and loss_val < best_loss * (1.0 - float(early_stop_rel_tol)):
                best_loss = loss_val
                stale = 0
            else:
                stale += 1
            if steps_done >= min_steps and stale >= int(early_stop_patience):
                break
        del opt
        return steps_done

    # Stage 1: Coarse (or centered 1:1 native-pixel window on >4MP photos) alignment
    half_done = _run_stage(int(half_steps), 0.003, 0.0006, use_half=True, min_steps=int(early_stop_min_steps))
    with torch.no_grad():
        T_c = torch.bmm(se3_exp(d_xi), T_init_b).detach()
        psnrs_c, _ = _eval_full_exact(T_c)
        for ci, pc in enumerate(psnrs_c):
            if pc > best_psnr[ci]:
                best_psnr[ci] = pc
                best_T[ci] = T_c[ci].detach().clone()
        stage1_max_gain = max((best_psnr[ci] - raw_psnrs[ci]) for ci in range(c_eval)) if c_eval > 0 else 0.0
        xi_max = float(d_xi.detach().abs().max().item()) if d_xi.numel() > 0 else 0.0
        exp_moved = (
            use_opt_exp
            and (
                float((gain_h.detach() - 1.0).abs().max().item()) >= 0.02
                or float(bias_h.detach().abs().max().item()) >= 0.01
            )
        )

    # Stage 2: Full-resolution fine alignment ONLY when Stage 1 detected meaningful drift or gain
    need_full_stage = (
        int(full_steps) > 0
        and (
            stage1_max_gain >= float(full_res_gain_gate_db)
            or xi_max >= float(full_res_xi_gate)
            or exp_moved
        )
    )
    full_done = 0
    if need_full_stage:
        full_done = _run_stage(int(full_steps), 0.001, 0.0001, use_half=False, min_steps=max(4, int(early_stop_min_steps) - 1))
        with torch.no_grad():
            T_fin = torch.bmm(se3_exp(d_xi), T_init_b).detach()
            psnrs_f, _ = _eval_full_exact(T_fin)
            for ci, pf in enumerate(psnrs_f):
                if pf > best_psnr[ci]:
                    best_psnr[ci] = pf
                    best_T[ci] = T_fin[ci].detach().clone()

    d_rot_list: list[float] = []
    d_trans_list: list[float] = []
    with torch.no_grad():
        for ci in range(c_eval):
            T_b = best_T[ci]
            dR = T_b[:3, :3] @ T_init_b[ci, :3, :3].t()
            d_ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(torch.trace(dR).item()) - 1.0) * 0.5))))
            c0 = -(T_init_b[ci, :3, :3].t() @ T_init_b[ci, :3, 3])
            c1 = -(T_b[:3, :3].t() @ T_b[:3, 3])
            d_rot_list.append(d_ang)
            d_trans_list.append(float((c1 - c0).norm().item()))

    return HeldoutAlignChunkResult(
        raw_psnrs=raw_psnrs,
        raw_alphas=raw_alphas,
        aligned_psnrs=best_psnr,
        best_poses=best_T,
        d_rot_deg=d_rot_list,
        d_trans=d_trans_list,
        half_steps_run=half_done,
        full_steps_run=full_done,
    )
