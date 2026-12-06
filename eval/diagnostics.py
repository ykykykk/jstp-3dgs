"""Built-in post-run diagnostics for JSTP-3DGS (pose/focal drift, Gaussian stats, held-out attribution, GPU efficiency)."""
import gc
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import Tensor

from ..core.data import load_image_set
from ..core.geometry import se3_exp
from ..field.ply_io import _read_ply_header, load_ply_frustum_subset, load_standard_ply
from ..train.renderer import photometric_loss_batch, psnr_from_rgb, render_gaussians_batch


def _resolve_dev(device: str) -> torch.device:
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for diagnose but torch.cuda.is_available() is False")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sample_eval_vids(vids: list[int], max_n: int = 16) -> list[int]:
    if len(vids) <= max_n:
        return list(vids)
    return [vids[(i * len(vids)) // max_n] for i in range(max_n)]


def _parse_nvidia_smi_csv(csv_path: Path) -> dict | None:
    if not csv_path.is_file():
        return None
    g_u, m_u, mem_mb, pwr = [], [], [], []
    for ln in csv_path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 5 or parts[0].lower() == "ts":
            continue
        try:
            g_u.append(float(parts[1]))
            m_u.append(float(parts[2]))
            mem_mb.append(float(parts[3]))
            pwr.append(float(parts[4]))
        except ValueError:
            continue
    if not g_u:
        return None
    g_sorted = sorted(g_u)
    mid = len(g_sorted) // 2
    p50 = g_sorted[mid] if len(g_sorted) % 2 == 1 else 0.5 * (g_sorted[mid - 1] + g_sorted[mid])
    return {
        "samples": len(g_u),
        "gpu_util_p50_pct": round(p50, 1),
        "gpu_util_mean_pct": round(sum(g_u) / len(g_u), 1),
        "gpu_util_max_pct": round(max(g_u), 1),
        "mem_util_mean_pct": round(sum(m_u) / len(m_u), 1),
        "mem_used_max_mib": round(max(mem_mb), 1),
        "power_mean_w": round(sum(pwr) / len(pwr), 1),
        "power_max_w": round(max(pwr), 1),
    }


def _c2w_transforms_to_w2c(mat: list[list[float]], dev: torch.device) -> Tensor:
    # transforms.json stores raw 4x4 camera-to-world inv(T_w2c)
    c2w = torch.tensor(mat, device=dev, dtype=torch.float32)
    return torch.linalg.inv(c2w)


def run_diagnostics(
    run_dir: str | Path,
    images_dir: str | Path | None = None,
    *,
    device: str = "auto",
    holdout_every: int | None = None,
    max_heldout_eval: int = 16,
    backend: str = "auto",
) -> dict:
    """Compute a unified diagnostics summary and write <run_dir>/diagnostics.json."""
    t0 = perf_counter()
    run_p = Path(run_dir)
    run_p.mkdir(parents=True, exist_ok=True)
    dev = _resolve_dev(device)

    rep: dict = {}
    rep_path = run_p / "report.json"
    if rep_path.is_file():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))

    tf: dict = {}
    tf_path = run_p / "transforms.json"
    if tf_path.is_file():
        tf = json.loads(tf_path.read_text(encoding="utf-8"))

    res = rep.get("resolution")
    if isinstance(res, list) and len(res) == 2:
        width, height = int(res[0]), int(res[1])
    else:
        width = int(tf.get("w", 0) or 0)
        height = int(tf.get("h", 0) or 0)

    if holdout_every is not None:
        eff_holdout = int(holdout_every)
    else:
        eff_holdout = int((rep.get("config") or {}).get("holdout_every", 0) or 0)

    # 1. Pose & focal health
    focal_init = rep.get("focal_px_initial")
    focal_final = rep.get("focal_px_final")
    if focal_final is None and tf.get("fl_x") is not None:
        focal_final = float(tf["fl_x"])
    if focal_init is None:
        focal_init = focal_final
    focal_moved = (
        abs(float(focal_final) - float(focal_init)) > 0.5
        if (focal_init is not None and focal_final is not None)
        else False
    )
    pose_and_focal: dict = {
        "focal_px_initial": round(float(focal_init), 2) if focal_init is not None else None,
        "focal_px_final": round(float(focal_final), 2) if focal_final is not None else None,
        "focal_source": rep.get("focal_source", "unknown"),
        "focal_moved": focal_moved,
        "focal_over_width": (
            round(float(focal_final) / float(width), 4)
            if (focal_final is not None and width > 0)
            else None
        ),
    }

    st2_path = run_p / "stage2_alignment" / "state.pt"
    if st2_path.is_file() and tf.get("frames"):
        st2 = torch.load(st2_path, map_location=dev, weights_only=False)
        field2 = st2.get("field")
        if field2 is not None:
            admitted_set_order = (rep.get("alignment") or {}).get("admitted_views") or [
                int(fr.get("view_index", idx)) for idx, fr in enumerate(tf["frames"]) if fr.get("admitted", True)
            ]
            h_off_s2 = (
                int((rep.get("config") or {}).get("holdout_offset", 0)) % eff_holdout
                if eff_holdout > 0
                else 0
            )
            ho_vids = (
                {
                    v
                    for v in admitted_set_order
                    if eff_holdout > 0 and len(admitted_set_order) >= 4 and (v % eff_holdout == h_off_s2)
                }
                if eff_holdout > 0
                else set()
            )
            rots_tr, trans_tr, rots_ho, trans_ho = [], [], [], []
            for idx, fr in enumerate(tf["frames"]):
                if not fr.get("admitted", True):
                    continue
                vid = int(fr.get("view_index", idx))
                if vid >= field2.num_views:
                    continue
                T_s2 = field2.view_pose_w2c(vid).detach().to(dev)
                T_s3 = _c2w_transforms_to_w2c(fr["transform_matrix"], dev)
                dR = T_s3[:3, :3] @ T_s2[:3, :3].t()
                ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(torch.trace(dR).item()) - 1.0) * 0.5))))
                c_s2 = -(T_s2[:3, :3].t() @ T_s2[:3, 3])
                c_s3 = -(T_s3[:3, :3].t() @ T_s3[:3, 3])
                dt = float((c_s3 - c_s2).norm().item())
                if vid in ho_vids:
                    rots_ho.append(ang)
                    trans_ho.append(dt)
                else:
                    rots_tr.append(ang)
                    trans_tr.append(dt)
            if rots_tr:
                s_rt = sorted(rots_tr)
                s_tt = sorted(trans_tr)
                pose_and_focal["train_rot_deg_median"] = round(s_rt[len(s_rt) // 2], 4)
                pose_and_focal["train_rot_deg_max"] = round(max(rots_tr), 4)
                pose_and_focal["train_trans_median"] = round(s_tt[len(s_tt) // 2], 5)
                pose_and_focal["train_trans_max"] = round(max(trans_tr), 5)
            if rots_ho:
                pose_and_focal["heldout_rot_deg_max"] = round(max(rots_ho), 4)
                pose_and_focal["heldout_trans_max"] = round(max(trans_ho), 5)
        del st2, field2
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 2. Gaussian distribution health
    ply_path = run_p / "scene.ply"
    ply_data: dict[str, Tensor] | None = None
    stream_large_ply = False
    n_hdr = 0
    gauss_health: dict = {
        "mean_alpha": (rep.get("consolidation") or {}).get("mean_alpha"),
    }
    if ply_path.is_file():
        n_hdr, props_hdr, off_hdr = _read_ply_header(ply_path)
        stream_large_ply = n_hdr > 3_000_000
        if stream_large_ply:
            dtype_h = np.dtype([(p, "<f4") for p in props_hdr])
            all_fin = True
            op_sum = 0.0
            dead_cnt = 0
            cull_cnt = 0
            needle_cnt = 0
            smax_parts: list[np.ndarray] = []
            op_subs: list[np.ndarray] = []
            ar_subs: list[np.ndarray] = []
            stride_q = max(1, n_hdr // 250_000)
            read_cnt = 0
            with open(ply_path, "rb") as fh:
                fh.seek(off_hdr)
                while read_cnt < n_hdr:
                    take = min(200_000, n_hdr - read_cnt)
                    arr = np.fromfile(fh, dtype=dtype_h, count=take)
                    if len(arr) == 0:
                        break
                    read_cnt += len(arr)
                    raw_v = arr.view("<f4").reshape(len(arr), len(props_hdr))
                    if not np.isfinite(raw_v).all():
                        all_fin = False
                    op_c = (1.0 / (1.0 + np.exp(-np.clip(arr["opacity"].astype(np.float64), -30.0, 30.0)))).astype(np.float32)
                    sc_c = np.exp(np.clip(np.stack((arr["scale_0"], arr["scale_1"], arr["scale_2"]), axis=1).astype(np.float32), -15.0, 10.0))
                    sc_s = np.sort(sc_c, axis=1)
                    smax_c = sc_s[:, 2]
                    smid_c = np.maximum(sc_s[:, 1], 1e-8)
                    ar_c = smax_c / smid_c
                    op_sum += float(op_c.astype(np.float64).sum())
                    dead_cnt += int((op_c < 0.02).sum())
                    cull_cnt += int((op_c < (1.0 / 255.0)).sum())
                    needle_cnt += int((ar_c > 12.0).sum())
                    smax_parts.append(smax_c)
                    op_subs.append(op_c[::stride_q])
                    ar_subs.append(ar_c[::stride_q])
            n_g = read_cnt
            gauss_health["num_gaussians"] = n_g
            gauss_health["all_finite"] = all_fin
            if n_g > 0:
                op_s_np = np.concatenate(op_subs, axis=0)
                smax_all = np.concatenate(smax_parts, axis=0)
                smax_s_np = smax_all[::stride_q]
                ar_s_np = np.concatenate(ar_subs, axis=0)
                op_q = np.quantile(op_s_np, [0.10, 0.50, 0.90])
                sc_q = np.quantile(smax_s_np, [0.10, 0.50, 0.90, 0.99])
                ar_p90 = float(np.quantile(ar_s_np, 0.90))
                sc_med = float(sc_q[1])
                gauss_health.update(
                    {
                        "opacity_mean": round(op_sum / float(n_g), 4),
                        "opacity_p10": round(float(op_q[0]), 4),
                        "opacity_p50": round(float(op_q[1]), 4),
                        "opacity_p90": round(float(op_q[2]), 4),
                        "dead_frac_lt_0_02": round(dead_cnt / float(n_g), 4),
                        "culled_frac_lt_1_255": round(cull_cnt / float(n_g), 4),
                        "scale_max_p10": round(float(sc_q[0]), 5),
                        "scale_max_p50": round(sc_med, 5),
                        "scale_max_p90": round(float(sc_q[2]), 5),
                        "scale_max_p99": round(float(sc_q[3]), 5),
                        "aspect_ratio_p90": round(ar_p90, 2),
                        "needle_frac_gt_12": round(needle_cnt / float(n_g), 4),
                        "giant_frac_gt_20x_med": round(float((smax_all > max(1e-6, 20.0 * sc_med)).mean()), 4),
                    }
                )
                del op_subs, smax_parts, ar_subs, op_s_np, smax_all, smax_s_np, ar_s_np
                gc.collect()
        else:
            ply_data = load_standard_ply(ply_path, device=dev)
            n_g = int(ply_data["means"].size(0))
            all_fin = bool(
                torch.isfinite(ply_data["means"]).all().item()
                and torch.isfinite(ply_data["quats"]).all().item()
                and torch.isfinite(ply_data["log_scales"]).all().item()
                and torch.isfinite(ply_data["opacity_logits"]).all().item()
                and torch.isfinite(ply_data["sh_dc"]).all().item()
                and (ply_data["sh_rest"].numel() == 0 or torch.isfinite(ply_data["sh_rest"]).all().item())
            )
            gauss_health["num_gaussians"] = n_g
            gauss_health["all_finite"] = all_fin
            if n_g > 0:
                op = torch.sigmoid(ply_data["opacity_logits"].reshape(-1).float())
                sc = torch.exp(ply_data["log_scales"].float().clamp(-15.0, 10.0))
                sc_s = sc.sort(dim=-1).values
                s_max = sc_s[:, 2]
                s_mid = sc_s[:, 1].clamp_min(1e-8)
                ar = s_max / s_mid
                if n_g > 250_000:
                    stride_q = max(1, n_g // 250_000)
                    op_s = op[::stride_q]
                    smax_s = s_max[::stride_q]
                    ar_s = ar[::stride_q]
                else:
                    op_s, smax_s, ar_s = op, s_max, ar
                q_probs = torch.tensor([0.10, 0.50, 0.90, 0.99], device=dev, dtype=torch.float32)
                op_q = torch.quantile(op_s, q_probs[:3])
                sc_q = torch.quantile(smax_s, q_probs)
                ar_p90 = float(torch.quantile(ar_s, q_probs[2:3]).item())
                sc_med = float(sc_q[1].item())
                gauss_health.update(
                    {
                        "opacity_mean": round(float(op.mean().item()), 4),
                        "opacity_p10": round(float(op_q[0].item()), 4),
                        "opacity_p50": round(float(op_q[1].item()), 4),
                        "opacity_p90": round(float(op_q[2].item()), 4),
                        "dead_frac_lt_0_02": round(float((op < 0.02).float().mean().item()), 4),
                        "culled_frac_lt_1_255": round(float((op < (1.0 / 255.0)).float().mean().item()), 4),
                        "scale_max_p10": round(float(sc_q[0].item()), 5),
                        "scale_max_p50": round(sc_med, 5),
                        "scale_max_p90": round(float(sc_q[2].item()), 5),
                        "scale_max_p99": round(float(sc_q[3].item()), 5),
                        "aspect_ratio_p90": round(ar_p90, 2),
                        "needle_frac_gt_12": round(float((ar > 12.0).float().mean().item()), 4),
                        "giant_frac_gt_20x_med": round(
                            float((s_max > max(1e-6, 20.0 * sc_med)).float().mean().item()), 4
                        ),
                    }
                )

    # 3. Held-out attribution (batched raw vs gentle pose-aligned PSNR)
    heldout_attr: dict = {"evaluated": False}
    img_root = Path(images_dir) if images_dir else None
    if (
        img_root is not None
        and img_root.is_dir()
        and ((ply_data is not None and int(ply_data["means"].size(0)) > 0) or (stream_large_ply and n_hdr > 0))
        and tf.get("frames")
        and width > 0
        and height > 0
        and eff_holdout > 0
    ):
        frames = tf["frames"]
        admitted_vids = (rep.get("alignment") or {}).get("admitted_views") or [
            int(fr.get("view_index", idx)) for idx, fr in enumerate(frames) if fr.get("admitted", True)
        ]
        cfg_rep = rep.get("config") or {}
        h_off = (
            int(cfg_rep.get("holdout_offset", 0)) % eff_holdout
            if eff_holdout > 0
            else 0
        )
        heldout_vids = [
            v
            for v in admitted_vids
            if eff_holdout > 0 and len(admitted_vids) >= 4 and (v % eff_holdout == h_off)
        ]
        if heldout_vids:
            eval_held = _sample_eval_vids(heldout_vids, max_n=max(1, max_heldout_eval))
            images = load_image_set(
                img_root,
                width=width,
                height=height,
                max_images=int(cfg_rep.get("max_images", 0) or 0),
                image_indices=(tuple(int(x) for x in cfg_rep["image_indices"]) if cfg_rep.get("image_indices") else None),
                shuffle_input=bool(cfg_rep.get("shuffle_input", False)),
                seed=int(cfg_rep.get("seed", 42)),
                device=dev,
                streaming=True,
                cache_ram_mb=2048,
            )
            frame_by_vid = {int(fr.get("view_index", idx)): fr for idx, fr in enumerate(frames)}
            T_init_b = torch.stack(
                [_c2w_transforms_to_w2c(frame_by_vid[vid]["transform_matrix"], dev) for vid in eval_held],
                dim=0,
            )
            fl_x = float(tf.get("fl_x") or (focal_final or 1.2 * width))
            fl_y = float(tf.get("fl_y") or fl_x)
            cx = float(tf.get("cx") or 0.5 * width)
            cy = float(tf.get("cy") or 0.5 * height)
            K_f = torch.tensor([[fl_x, 0.0, cx], [0.0, fl_y, cy], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

            if not stream_large_ply and ply_data is not None:
                means_f = ply_data.pop("means").detach()
                quats_f = ply_data.pop("quats").detach()
                ls_f = ply_data.pop("log_scales").detach()
                op_f = ply_data.pop("opacity_logits").detach()
                sh_dc_t = ply_data.pop("sh_dc").detach()
                sh_rest_t = ply_data.pop("sh_rest").detach()
                sh_f = torch.cat((sh_dc_t, sh_rest_t), dim=1).detach() if sh_rest_t.numel() > 0 else sh_dc_t
                del ply_data, sh_dc_t, sh_rest_t
                ply_data = None
                sh_deg = int(round(math.sqrt(max(1, sh_f.size(1)))) - 1)
                chunk_h = 2 if int(means_f.size(0)) > 400_000 else len(eval_held)
            else:
                chunk_h = 1
            surf_mode = str((rep.get("config") or {}).get("surface_mode", "3dgs"))
            packed_d = bool((rep.get("config") or {}).get("packed_gsplat", True))
            aa_d = bool((rep.get("config") or {}).get("antialiased", True))
            per_view: list[dict] = []

            for h0 in range(0, len(eval_held), chunk_h):
                sub_held = eval_held[h0 : h0 + chunk_h]
                c_eval = len(sub_held)
                T_sub = T_init_b[h0 : h0 + chunk_h]
                if stream_large_ply:
                    sub_ply = load_ply_frustum_subset(
                        ply_path, T_sub[0], K_f, width, height, device=dev, margin=0.35, max_gaussians=2_500_000
                    )
                    if int(sub_ply["means"].size(0)) == 0:
                        del sub_ply
                        continue
                    means_f = sub_ply.pop("means").detach()
                    quats_f = sub_ply.pop("quats").detach()
                    ls_f = sub_ply.pop("log_scales").detach()
                    op_f = sub_ply.pop("opacity_logits").detach()
                    sh_dc_s = sub_ply.pop("sh_dc").detach()
                    sh_rest_s = sub_ply.pop("sh_rest").detach()
                    sh_f = torch.cat((sh_dc_s, sh_rest_s), dim=1).detach() if sh_rest_s.numel() > 0 else sh_dc_s
                    del sub_ply, sh_dc_s, sh_rest_s
                    sh_deg = int(round(math.sqrt(max(1, sh_f.size(1)))) - 1)
                h_imgs = images.sample_rgb_batch(sub_held, "half", dev)
                f_imgs = images.sample_rgb_batch(sub_held, "full", dev)
                hh, hw = h_imgs.shape[1], h_imgs.shape[2]
                Kh = torch.diag(torch.tensor([float(hw) / width, float(hh) / height, 1.0], device=dev)) @ K_f
                bg_half = h_imgs.mean(dim=(1, 2))
                bg_full = f_imgs.mean(dim=(1, 2))

                with torch.no_grad():
                    out_raw = render_gaussians_batch(
                        means_f, quats_f, ls_f, op_f, sh_f, T_sub, K_f, width, height,
                        sh_degree=sh_deg, bg_color=bg_full, need_depth=False, backend=backend,
                        surface_mode=surf_mode, packed=packed_d, antialiased=aa_d,
                    )
                    raw_psnrs = [psnr_from_rgb(out_raw.rgb[ci], f_imgs[ci]) for ci in range(c_eval)]
                    raw_alphas = [float(out_raw.alpha[ci].mean().item()) for ci in range(c_eval)]

                use_exp_diag = bool((rep.get("config") or {}).get("use_exposure", True))
                d_xi = torch.zeros((c_eval, 6), device=dev, dtype=torch.float32, requires_grad=True)
                gain_h = torch.ones((c_eval, 1, 1, 3), device=dev, dtype=torch.float32, requires_grad=use_exp_diag)
                bias_h = torch.zeros((c_eval, 1, 1, 3), device=dev, dtype=torch.float32, requires_grad=use_exp_diag)
                params_h = [d_xi, gain_h, bias_h] if use_exp_diag else [d_xi]

                def _apply_exp(rgb_bhwc: Tensor) -> Tensor:
                    if not use_exp_diag:
                        return rgb_bhwc
                    return (rgb_bhwc * gain_h.clamp(0.5, 1.8) + bias_h.clamp(-0.35, 0.35)).clamp(0.0, 1.0)

                best_psnr = list(raw_psnrs)
                best_T = [T_sub[ci].detach().clone() for ci in range(c_eval)]

                opt1 = torch.optim.Adam(params_h, lr=0.003)
                for st_h in range(30):
                    lr_h1 = 0.003 + (0.0006 - 0.003) * (float(st_h) / 29.0)
                    for g_h in opt1.param_groups:
                        g_h["lr"] = lr_h1
                    opt1.zero_grad(set_to_none=True)
                    T_h = torch.bmm(se3_exp(d_xi), T_sub)
                    oh = render_gaussians_batch(
                        means_f, quats_f, ls_f, op_f, sh_f, T_h, Kh, hw, hh,
                        sh_degree=sh_deg, bg_color=bg_half, scale_blur_factor=1.2, need_depth=False, backend=backend,
                        surface_mode=surf_mode, packed=packed_d, antialiased=aa_d,
                    )
                    ph = _apply_exp(oh.rgb)
                    exp_reg_h = (
                        0.05 * ((gain_h - 1.0).square().mean() + bias_h.square().mean())
                        if use_exp_diag
                        else ph.new_zeros(())
                    )
                    loss = photometric_loss_batch(ph, h_imgs, reduction="mean") * float(c_eval) + exp_reg_h
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([d_xi], 1.0)
                    opt1.step()

                with torch.no_grad():
                    T_c = torch.bmm(se3_exp(d_xi), T_sub).detach()
                    out_c = render_gaussians_batch(
                        means_f, quats_f, ls_f, op_f, sh_f, T_c, K_f, width, height,
                        sh_degree=sh_deg, bg_color=bg_full, need_depth=False, backend=backend,
                        surface_mode=surf_mode, packed=packed_d, antialiased=aa_d,
                    )
                    pred_c = _apply_exp(out_c.rgb)
                    for ci in range(c_eval):
                        pc = psnr_from_rgb(pred_c[ci], f_imgs[ci])
                        if pc > best_psnr[ci]:
                            best_psnr[ci] = pc
                            best_T[ci] = T_c[ci].detach().clone()

                opt2 = torch.optim.Adam(params_h, lr=0.001)
                for st_h in range(30):
                    lr_h2 = 0.001 + (0.0001 - 0.001) * (float(st_h) / 29.0)
                    for g_h in opt2.param_groups:
                        g_h["lr"] = lr_h2
                    opt2.zero_grad(set_to_none=True)
                    T_h = torch.bmm(se3_exp(d_xi), T_sub)
                    oh = render_gaussians_batch(
                        means_f, quats_f, ls_f, op_f, sh_f, T_h, K_f, width, height,
                        sh_degree=sh_deg, bg_color=bg_full, scale_blur_factor=1.0, need_depth=False, backend=backend,
                        surface_mode=surf_mode, packed=packed_d, antialiased=aa_d,
                    )
                    ph = _apply_exp(oh.rgb)
                    exp_reg_h = (
                        0.05 * ((gain_h - 1.0).square().mean() + bias_h.square().mean())
                        if use_exp_diag
                        else ph.new_zeros(())
                    )
                    loss = photometric_loss_batch(ph, f_imgs, reduction="mean") * float(c_eval) + exp_reg_h
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([d_xi], 1.0)
                    opt2.step()

                with torch.no_grad():
                    T_fin = torch.bmm(se3_exp(d_xi), T_sub).detach()
                    out_al = render_gaussians_batch(
                        means_f, quats_f, ls_f, op_f, sh_f, T_fin, K_f, width, height,
                        sh_degree=sh_deg, bg_color=bg_full, need_depth=False, backend=backend,
                        surface_mode=surf_mode, packed=packed_d, antialiased=aa_d,
                    )
                    pred_al = _apply_exp(out_al.rgb)
                    for ci, vid in enumerate(sub_held):
                        p_raw = raw_psnrs[ci]
                        pf = psnr_from_rgb(pred_al[ci], f_imgs[ci])
                        if pf > best_psnr[ci]:
                            best_psnr[ci] = pf
                            best_T[ci] = T_fin[ci].detach().clone()
                        p_al = best_psnr[ci]
                        T_best = best_T[ci]
                        dR = T_best[:3, :3] @ T_sub[ci, :3, :3].t()
                        d_ang = math.degrees(
                            math.acos(max(-1.0, min(1.0, (float(torch.trace(dR).item()) - 1.0) * 0.5)))
                        )
                        c0 = -(T_sub[ci, :3, :3].t() @ T_sub[ci, :3, 3])
                        c1 = -(T_best[:3, :3].t() @ T_best[:3, 3])
                        d_tr = float((c1 - c0).norm().item())
                        per_view.append(
                            {
                                "view_idx": vid,
                                "name": images.get_meta(vid).name,
                                "raw_psnr": round(p_raw, 2),
                                "aligned_psnr": round(p_al, 2),
                                "psnr_gain": round(p_al - p_raw, 2),
                                "alpha_mean": round(raw_alphas[ci], 4),
                                "d_rot_deg": round(d_ang, 3),
                                "d_trans": round(d_tr, 4),
                            }
                        )
                del opt1, opt2, d_xi, gain_h, bias_h, h_imgs, f_imgs
                if stream_large_ply:
                    del means_f, quats_f, ls_f, op_f, sh_f
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()

            if hasattr(images, "clear_ram_cache"):
                images.clear_ram_cache()
            del images
            gc.collect()
            if per_view:
                mean_raw = round(sum(r["raw_psnr"] for r in per_view) / len(per_view), 2)
                mean_al = round(sum(r["aligned_psnr"] for r in per_view) / len(per_view), 2)
                mean_gain = round(mean_al - mean_raw, 2)
                worst_top4 = sorted(per_view, key=lambda r: r["raw_psnr"])[:4]
                op_mean = gauss_health.get("opacity_mean")
                if op_mean is not None and op_mean < 0.08:
                    hint = "opacity_collapse"
                elif mean_gain >= 1.0:
                    hint = "pose_drift"
                elif mean_raw < 17.5:
                    hint = "focal_or_underfit"
                else:
                    hint = "healthy"
                heldout_attr = {
                    "evaluated": True,
                    "num_heldout_eval": len(per_view),
                    "mean_raw_psnr": mean_raw,
                    "mean_aligned_psnr": mean_al,
                    "mean_psnr_gain": mean_gain,
                    "diagnosis_hint": hint,
                    "worst_top4_views": worst_top4,
                    "per_view": per_view,
                }

    # 4. Hardware efficiency
    cons = rep.get("consolidation") or {}
    hw_eff: dict = {
        "elapsed_seconds": rep.get("elapsed_seconds"),
        "peak_vram_mb": cons.get("peak_vram_mb"),
        "backend_used": cons.get("backend_used") or rep.get("backend_used"),
        "batch_views": cons.get("batch_views"),
        "report_gpu_util": rep.get("gpu_utilization"),
        "nvidia_smi": _parse_nvidia_smi_csv(run_p / "gpu_util_samples.csv"),
    }

    out = {
        "run_dir": str(run_p),
        "device": str(dev),
        "diagnostics_seconds": round(perf_counter() - t0, 2),
        "pose_and_focal_health": pose_and_focal,
        "gaussian_distribution_health": gauss_health,
        "heldout_attribution": heldout_attr,
        "hardware_efficiency": hw_eff,
    }
    (run_p / "diagnostics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
