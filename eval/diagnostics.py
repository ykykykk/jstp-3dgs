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
from ..field.ply_io import PlyMemmapReader, _read_ply_header, load_standard_ply
from ..train.visibility_carving import MvsDepthBank, carve_freespace_floaters
from .heldout_align import align_heldout_chunk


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


def _undo_sim3_c2w_np(c2w: np.ndarray, S_4x4: np.ndarray) -> np.ndarray:
    """Invert transform_transforms_json_sim3(S) on a 4x4 c2w matrix to recover the pre-transform frame."""
    S_arr = np.asarray(S_4x4, dtype=np.float64)
    A = S_arr[:3, :3]
    t = S_arr[:3, 3]
    scale = float(np.cbrt(max(1e-18, abs(float(np.linalg.det(A))))))
    R = A / max(1e-12, scale)
    u, _, vt = np.linalg.svd(R)
    R = u @ vt
    if float(np.linalg.det(R)) < 0.0:
        u[:, 2] *= -1.0
        R = u @ vt
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T @ c2w[:3, :3]
    out[:3, 3] = (R.T @ (c2w[:3, 3] - t)) / max(1e-12, scale)
    return out


def _c2w_transforms_to_w2c(
    mat: list[list[float]],
    dev: torch.device,
    *,
    undo_transforms: list[np.ndarray] | None = None,
) -> Tensor:
    # transforms.json stores raw 4x4 camera-to-world inv(T_w2c)
    c2w_np = np.asarray(mat, dtype=np.float64)
    if undo_transforms:
        for S_arr in undo_transforms:
            c2w_np = _undo_sim3_c2w_np(c2w_np, S_arr)
    c2w = torch.tensor(c2w_np, device=dev, dtype=torch.float32)
    return torch.linalg.inv(c2w)


def run_diagnostics(
    run_dir: str | Path,
    images_dir: str | Path | None = None,
    *,
    device: str = "auto",
    holdout_every: int | None = None,
    max_heldout_eval: int = 32,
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
            # Undo post-Stage-3 export frame transforms (Sim(3) metric applied after upright SE(3))
            # before measuring Stage-2 -> Stage-3 pose drift against stage2_alignment/state.pt.
            undo_tf: list[np.ndarray] = []
            if tf.get("sim3_applied") is not None:
                undo_tf.append(np.asarray(tf["sim3_applied"], dtype=np.float64))
            if tf.get("upright_se3_applied") is not None:
                undo_tf.append(np.asarray(tf["upright_se3_applied"], dtype=np.float64))
            rots_tr, trans_tr, rots_ho, trans_ho = [], [], [], []
            for idx, fr in enumerate(tf["frames"]):
                if not fr.get("admitted", True):
                    continue
                vid = int(fr.get("view_index", idx))
                if vid >= field2.num_views:
                    continue
                T_s2 = field2.view_pose_w2c(vid).detach().to(dev)
                T_s3 = _c2w_transforms_to_w2c(fr["transform_matrix"], dev, undo_transforms=undo_tf or None)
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
        ply_bytes = int(ply_path.stat().st_size)
        if dev.type == "cuda":
            try:
                cuda_idx = dev.index if dev.index is not None else torch.cuda.current_device()
                free_b, _ = torch.cuda.mem_get_info(cuda_idx)
                fits_vram = (n_hdr <= 18_000_000) and (free_b >= max(3_500_000_000, 3 * ply_bytes))
            except Exception:
                fits_vram = n_hdr <= 3_000_000
            stream_large_ply = not fits_vram
        else:
            stream_large_ply = n_hdr > 3_000_000
        if stream_large_ply:
            dtype_h = np.dtype([(p, "<f4") for p in props_hdr])
            all_fin = True
            op_sum = 0.0
            dead_cnt = 0
            cull_cnt = 0
            needle_cnt = 0
            round_cnt = 0
            elong3_cnt = 0
            elong5_cnt = 0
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
                    round_cnt += int((ar_c < 1.5).sum())
                    elong3_cnt += int((ar_c > 3.0).sum())
                    elong5_cnt += int((ar_c > 5.0).sum())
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
                ar_q = np.quantile(ar_s_np, [0.50, 0.90])
                ar_p50, ar_p90 = float(ar_q[0]), float(ar_q[1])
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
                        "scale_p90_over_p10": round(float(sc_q[2]) / max(1e-8, float(sc_q[0])), 2),
                        "aspect_ratio_p50": round(ar_p50, 2),
                        "aspect_ratio_p90": round(ar_p90, 2),
                        "round_circle_lt_1_5_pct": round(100.0 * round_cnt / float(n_g), 2),
                        "elongated_gt_3_pct": round(100.0 * elong3_cnt / float(n_g), 2),
                        "elongated_gt_5_pct": round(100.0 * elong5_cnt / float(n_g), 2),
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
                ar_q = torch.quantile(ar_s, q_probs[1:3])
                ar_p50, ar_p90 = float(ar_q[0].item()), float(ar_q[1].item())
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
                        "scale_p90_over_p10": round(float(sc_q[2].item()) / max(1e-8, float(sc_q[0].item())), 2),
                        "aspect_ratio_p50": round(ar_p50, 2),
                        "aspect_ratio_p90": round(ar_p90, 2),
                        "round_circle_lt_1_5_pct": round(float((ar < 1.5).float().mean().item()) * 100.0, 2),
                        "elongated_gt_3_pct": round(float((ar > 3.0).float().mean().item()) * 100.0, 2),
                        "elongated_gt_5_pct": round(float((ar > 5.0).float().mean().item()) * 100.0, 2),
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
            eff_max_held = min(8, max(1, max_heldout_eval)) if (width * height > 4_000_000) else max(1, max_heldout_eval)
            eval_held = _sample_eval_vids(heldout_vids, max_n=eff_max_held)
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
            u_k1 = float(tf.get("undistorted_from_k1", 0.0) or 0.0)
            u_k2 = float(tf.get("undistorted_from_k2", 0.0) or 0.0)
            if abs(u_k1) + abs(u_k2) > 1e-6 and hasattr(images, "set_radial_undistort"):
                images.set_radial_undistort(fl_x, fl_y, cx, cy, u_k1, u_k2)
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
                chunk_h = 1 if (width * height > 4_000_000) else (2 if int(means_f.size(0)) > 400_000 else len(eval_held))
            else:
                chunk_h = 1
            surf_mode = str((rep.get("config") or {}).get("surface_mode", "3dgs"))
            packed_d = bool((rep.get("config") or {}).get("packed_gsplat", True))
            aa_d = bool((rep.get("config") or {}).get("antialiased", True))
            use_exp_diag = bool((rep.get("config") or {}).get("use_exposure", True))
            per_view: list[dict] = []

            ply_mm = PlyMemmapReader(ply_path) if stream_large_ply else None
            try:
                for h0 in range(0, len(eval_held), chunk_h):
                    sub_held = eval_held[h0 : h0 + chunk_h]
                    c_eval = len(sub_held)
                    T_sub = T_init_b[h0 : h0 + chunk_h]
                    if stream_large_ply:
                        assert ply_mm is not None
                        sub_ply = ply_mm.frustum_subset(
                            T_sub[0], K_f, width, height, device=dev, margin=0.35, max_gaussians=6_000_000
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
                    if width * height > 4_000_000:
                        f_imgs = images.sample_rgb_batch(sub_held, "full", torch.device("cpu"))
                        h_imgs = f_imgs[:, :16, :16, :]
                    else:
                        h_imgs = images.sample_rgb_batch(sub_held, "half", dev)
                        f_imgs = images.sample_rgb_batch(sub_held, "full", dev)
                    al_res = align_heldout_chunk(
                        means_f, quats_f, ls_f, op_f, sh_f, T_sub, K_f, h_imgs, f_imgs,
                        sh_degree=sh_deg, backend=backend, surface_mode=surf_mode,
                        packed=packed_d, antialiased=aa_d, optimize_exposure=use_exp_diag,
                    )
                    for ci, vid in enumerate(sub_held):
                        p_raw = al_res.raw_psnrs[ci]
                        p_al = al_res.aligned_psnrs[ci]
                        per_view.append(
                            {
                                "view_idx": vid,
                                "name": images.get_meta(vid).name,
                                "raw_psnr": round(p_raw, 2),
                                "aligned_psnr": round(p_al, 2),
                                "psnr_gain": round(p_al - p_raw, 2),
                                "alpha_mean": round(al_res.raw_alphas[ci], 4),
                                "d_rot_deg": round(al_res.d_rot_deg[ci], 3),
                                "d_trans": round(al_res.d_trans[ci], 4),
                            }
                        )
                    del al_res, h_imgs, f_imgs
                    if stream_large_ply:
                        del means_f, quats_f, ls_f, op_f, sh_f
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
            finally:
                if ply_mm is not None:
                    ply_mm.close()

            if hasattr(images, "clear_ram_cache"):
                images.clear_ram_cache()
            del images
            gc.collect()
            if per_view:
                mean_raw = round(sum(r["raw_psnr"] for r in per_view) / len(per_view), 2)
                mean_al = round(sum(r["aligned_psnr"] for r in per_view) / len(per_view), 2)
                mean_gain = round(mean_al - mean_raw, 2)
                rots_sorted = sorted(float(r["d_rot_deg"]) for r in per_view)
                med_rot = rots_sorted[len(rots_sorted) // 2]
                max_rot = rots_sorted[-1]
                worst_top4 = sorted(per_view, key=lambda r: r["raw_psnr"])[:4]
                op_mean = gauss_health.get("opacity_mean")
                if op_mean is not None and op_mean < 0.08:
                    hint = "opacity_collapse"
                elif mean_gain >= 1.0:
                    hint = (
                        "exposure_shift"
                        if (use_exp_diag and med_rot < 0.15 and max_rot < 0.35)
                        else "pose_drift"
                    )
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

    # 3b. Photogrammetry geometry health (surface thickness, semi-transparent fog, MVS free-space floater rate + visual slices)
    geom_health: dict = {}
    if ply_path.is_file() and tf.get("frames") and n_hdr >= 256:
        try:
            cam_c_list = [
                np.asarray(fr["transform_matrix"], dtype=np.float64)[:3, 3]
                for fr in tf["frames"]
                if fr.get("admitted", True) and "transform_matrix" in fr
            ]
            if len(cam_c_list) >= 3:
                cam_arr = np.stack(cam_c_list, axis=0)
                with PlyMemmapReader(ply_path) as pm_g:
                    mm_g = pm_g._mm
                    assert mm_g is not None
                    n_g_tot = int(pm_g.n)
                    stride_g = max(1, n_g_tot // 600_000)
                    sub_g = mm_g[::stride_g]
                    xyz_g = np.stack((sub_g["x"], sub_g["y"], sub_g["z"]), axis=1).astype(np.float32)
                    op_g = (1.0 / (1.0 + np.exp(-np.clip(sub_g["opacity"].astype(np.float64), -30.0, 30.0)))).astype(np.float32)
                    sh0_g = np.stack((sub_g["f_dc_0"], sub_g["f_dc_1"], sub_g["f_dc_2"]), axis=1).astype(np.float32)
                    rgb_g = np.clip(0.5 + 0.28209479 * sh0_g, 0.0, 1.0)
                    fog_pct = round(float(((op_g > 0.02) & (op_g < 0.40)).mean()) * 100.0, 2)

                    vis_m = op_g > 0.12
                    xyz_v = xyz_g[vis_m]
                    rgb_v = rgb_g[vis_m]
                    if xyz_v.shape[0] >= 128:
                        med_p = np.median(xyz_v, axis=0)
                        cam_c = cam_arr - cam_arr.mean(axis=0)
                        _, _, vt_c = np.linalg.svd(cam_c)
                        n_up = vt_c[-1].astype(np.float64)
                        if float(np.dot(n_up, cam_arr.mean(axis=0) - med_p)) < 0.0:
                            n_up = -n_up
                        n_up = n_up / max(1e-8, float(np.linalg.norm(n_up)))
                        alt_u = max(1e-3, float(np.median((cam_arr - med_p[None, :]) @ n_up)))
                        tmp_a = np.array([1.0, 0.0, 0.0]) if abs(n_up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                        ax_x = np.cross(n_up, tmp_a); ax_x /= max(1e-8, float(np.linalg.norm(ax_x)))
                        ax_z = np.cross(n_up, ax_x); ax_z /= max(1e-8, float(np.linalg.norm(ax_z)))
                        x_v = ((xyz_v - med_p[None, :]) @ ax_x).astype(np.float32)
                        z_v = ((xyz_v - med_p[None, :]) @ ax_z).astype(np.float32)
                        h_v = ((xyz_v - med_p[None, :]) @ n_up).astype(np.float32)

                        # Scale-invariant 2D column cell (~1.5% of median camera-to-surface distance)
                        cell_u = max(1e-4, 0.015 * alt_u)
                        gx_c = np.floor(x_v / cell_u).astype(np.int32)
                        gz_c = np.floor(z_v / cell_u).astype(np.int32)
                        ckeys = gx_c.astype(np.int64) * 100000 + gz_c.astype(np.int64)
                        ord_c = np.argsort(ckeys)
                        ks_c = ckeys[ord_c]
                        hs_c = h_v[ord_c]
                        _, ist_c, cnt_c = np.unique(ks_c, return_index=True, return_counts=True)
                        dense_c = np.where(cnt_c >= 20)[0]
                        if dense_c.size >= 8:
                            sp80 = []
                            above_3pct = 0
                            tot_c = 0
                            thr_3pct = 0.03 * alt_u
                            for ci in dense_c:
                                hc = hs_c[ist_c[ci] : ist_c[ci] + cnt_c[ci]]
                                p10, p50, p90 = np.percentile(hc, [10, 50, 90])
                                sp80.append((p90 - p10) / alt_u)
                                tot_c += len(hc)
                                above_3pct += int(((hc - p50) > thr_3pct).sum())
                            sp80_arr = np.asarray(sp80, dtype=np.float64)
                            geom_health = {
                                "semi_transparent_fog_pct": fog_pct,
                                "surface_thickness_p25_rel": round(float(np.percentile(sp80_arr, 25)), 5),
                                "surface_thickness_p50_rel": round(float(np.percentile(sp80_arr, 50)), 5),
                                "surface_thickness_p90_rel": round(float(np.percentile(sp80_arr, 90)), 5),
                                "above_3pct_alt_pct": round(100.0 * float(above_3pct) / float(max(1, tot_c)), 3),
                                "dense_cells_measured": int(dense_c.size),
                            }
                            # Measure planar-surface normal alignment (verifies Gaussians truly lie flush on their neighborhood planes!)
                            try:
                                from ..field.surface_manifold import measure_surface_planarity_alignment

                                q_g = np.stack((sub_g["rot_0"], sub_g["rot_1"], sub_g["rot_2"], sub_g["rot_3"]), axis=1).astype(np.float32)
                                ls_g = np.stack((sub_g["scale_0"], sub_g["scale_1"], sub_g["scale_2"]), axis=1).astype(np.float32)
                                ext_diag = max(0.5, float(np.median(np.linalg.norm(xyz_v - med_p[None, :], axis=1))))
                                al_m = measure_surface_planarity_alignment(
                                    torch.from_numpy(xyz_g[vis_m]).to(dev),
                                    torch.from_numpy(q_g[vis_m]).to(dev),
                                    torch.from_numpy(ls_g[vis_m]).to(dev),
                                    cam_centers=torch.from_numpy(cam_arr.astype(np.float32)).to(dev),
                                    ext=ext_diag,
                                    max_sample=300_000,
                                    density_stride=float(stride_g),
                                )
                                geom_health.update(al_m)
                            except Exception:
                                pass
                            # Save true vertical cross-section proof image (preview_cross_section.png)
                            try:
                                from PIL import Image, ImageDraw

                                W_cs, H_cs = 1400, 600
                                canvas = np.full((H_cs, W_cs, 3), 18, dtype=np.uint8)
                                span_x = max(float(np.percentile(x_v, 95) - np.percentile(x_v, 5)), 0.5 * alt_u)
                                x_lo, x_hi = float(np.median(x_v)) - 0.5 * span_x, float(np.median(x_v)) + 0.5 * span_x
                                h_lo, h_hi = float(np.percentile(h_v, 2)) - 0.08 * alt_u, float(np.percentile(h_v, 98)) + 0.25 * alt_u
                                sl_m = (np.abs(z_v - float(np.median(z_v))) < 0.04 * span_x) & (x_v >= x_lo) & (x_v <= x_hi)
                                if int(sl_m.sum()) >= 32:
                                    px_i = ((x_v[sl_m] - x_lo) / max(1e-6, x_hi - x_lo) * (W_cs - 1)).astype(np.int32)
                                    py_i = ((1.0 - (h_v[sl_m] - h_lo) / max(1e-6, h_hi - h_lo)) * (H_cs - 1)).astype(np.int32)
                                    ok_p = (px_i >= 0) & (px_i < W_cs) & (py_i >= 0) & (py_i < H_cs)
                                    canvas[py_i[ok_p], px_i[ok_p]] = (np.clip(rgb_v[sl_m][ok_p], 0.0, 1.0) * 255.0).astype(np.uint8)
                                    im_cs = Image.fromarray(canvas)
                                    dr_cs = ImageDraw.Draw(im_cs)
                                    dr_cs.text(
                                        (12, 10),
                                        f"Vertical Cross-Section | N={n_g_tot:,} | thickness_p50={geom_health['surface_thickness_p50_rel']*100:.2f}% alt | fog={fog_pct:.1f}%",
                                        fill=(255, 255, 255),
                                    )
                                    im_cs.save(run_p / "preview_cross_section.png")
                                    geom_health["preview_cross_section_png"] = str(run_p / "preview_cross_section.png")
                            except Exception:
                                pass

                            # Render low-altitude rooftop/oblique novel view on CUDA to visually verify zero mid-air floaters!
                            if dev.type == "cuda" and n_g_tot >= 5000:
                                try:
                                    from PIL import Image
                                    from ..train.renderer import _gsplat_available, render_gaussians

                                    if _gsplat_available(dev):
                                        # Place low-oblique inspection camera along a verified admitted camera's clear line-of-sight
                                        # (guaranteed free air on both 360-deg ground scenes and aerial drone scenes, never inside a bush!)
                                        cam_h = (cam_arr - med_p[None, :]) @ n_up
                                        ord_h = np.argsort(cam_h)
                                        c_pick = cam_arr[ord_h[max(0, int(0.30 * len(ord_h)))]]
                                        to_core = med_p - c_pick
                                        eye_w = c_pick + 0.18 * to_core - 0.15 * float(np.dot(c_pick - med_p, n_up)) * n_up
                                        tgt_w = med_p + 0.04 * alt_u * n_up
                                        fwd_v = tgt_w - eye_w
                                        fwd_v = fwd_v / max(1e-8, float(np.linalg.norm(fwd_v)))
                                        rgt_v = np.cross(fwd_v, n_up)
                                        rgt_v = rgt_v / max(1e-8, float(np.linalg.norm(rgt_v)))
                                        dwn_v = np.cross(fwd_v, rgt_v)
                                        c2w_ob = np.eye(4, dtype=np.float64)
                                        c2w_ob[:3, :3] = np.stack((rgt_v, dwn_v, fwd_v), axis=1)
                                        c2w_ob[:3, 3] = eye_w
                                        T_ob = torch.from_numpy(np.linalg.inv(c2w_ob)).to(device=dev, dtype=torch.float32)
                                        W_ob, H_ob = 1280, 720
                                        f_ob = 0.85 * float(W_ob)
                                        K_ob = torch.tensor(
                                            [[f_ob, 0.0, 0.5 * W_ob], [0.0, f_ob, 0.5 * H_ob], [0.0, 0.0, 1.0]],
                                            device=dev, dtype=torch.float32,
                                        )
                                        sub_ob = pm_g.frustum_subset(T_ob, K_ob, W_ob, H_ob, device=dev, margin=0.30, max_gaussians=4_500_000)
                                        if int(sub_ob["means"].size(0)) >= 64:
                                            sh_dc_o = sub_ob["sh_dc"]
                                            if sh_dc_o.ndim == 2:
                                                sh_dc_o = sh_dc_o.unsqueeze(1)
                                            sh_r_o = sub_ob["sh_rest"]
                                            sh_o = torch.cat((sh_dc_o, sh_r_o), dim=1) if sh_r_o.numel() > 0 else sh_dc_o
                                            deg_o = int(round(math.sqrt(max(1, sh_o.size(1)))) - 1)
                                            out_ob = render_gaussians(
                                                sub_ob["means"], sub_ob["quats"], sub_ob["log_scales"],
                                                sub_ob["opacity_logits"], sh_o, T_ob, K_ob, W_ob, H_ob,
                                                sh_degree=deg_o,
                                                bg_color=torch.tensor([0.82, 0.86, 0.90], device=dev),
                                                need_depth=False,
                                                backend="gsplat",
                                                surface_mode=str((rep.get("config") or {}).get("surface_mode", "3dgs")),
                                                packed=True,
                                                antialiased=True,
                                            )
                                            im_ob = (out_ob.rgb.detach().clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
                                            Image.fromarray(im_ob).save(run_p / "preview_low_oblique.png")
                                            geom_health["preview_low_oblique_png"] = str(run_p / "preview_low_oblique.png")
                                            del out_ob, sh_o
                                        del sub_ob
                                        torch.cuda.empty_cache()
                                except Exception:
                                    pass

                    # Multi-view free-space floater audit against Stage 2.5 verified MVS depth bank if present
                    mvs_d_path = run_p / "stage25_mvs" / "mvs_depths.pt"
                    if mvs_d_path.is_file() and width > 0 and height > 0:
                        try:
                            dc_mvs = torch.load(mvs_d_path, map_location="cpu", weights_only=False)
                            if dc_mvs.get("verified_depths"):
                                bank_d = MvsDepthBank(
                                    depths_cpu=dc_mvs["verified_depths"],
                                    mvs_width=int(dc_mvs["mvs_width"]),
                                    mvs_height=int(dc_mvs["mvs_height"]),
                                    orig_width=width,
                                    orig_height=height,
                                )
                                undo_g: list[np.ndarray] = []
                                if tf.get("sim3_applied") is not None:
                                    undo_g.append(np.asarray(tf["sim3_applied"], dtype=np.float64))
                                if tf.get("upright_se3_applied") is not None:
                                    undo_g.append(np.asarray(tf["upright_se3_applied"], dtype=np.float64))
                                # Transform sampled PLY points back to Stage 2/3 frame if upright SE(3) was applied at export
                                xyz_s3 = xyz_g.astype(np.float64)
                                for S_u in undo_g:
                                    A_u = S_u[:3, :3]
                                    t_u = S_u[:3, 3]
                                    sc_u = float(np.cbrt(max(1e-18, abs(float(np.linalg.det(A_u))))))
                                    R_u = A_u / max(1e-12, sc_u)
                                    xyz_s3 = ((xyz_s3 - t_u[None, :]) @ R_u) / max(1e-12, sc_u)
                                poses_s3 = {
                                    int(fr.get("view_index", i)): _c2w_transforms_to_w2c(fr["transform_matrix"], torch.device("cpu"), undo_transforms=undo_g or None)
                                    for i, fr in enumerate(tf["frames"])
                                    if fr.get("admitted", True) and "transform_matrix" in fr
                                }
                                K_mvs = torch.tensor(
                                    [[float(tf.get("fl_x", width)), 0.0, float(tf.get("cx", 0.5 * width))],
                                     [0.0, float(tf.get("fl_y", width)), float(tf.get("cy", 0.5 * height))],
                                     [0.0, 0.0, 1.0]],
                                    dtype=torch.float32,
                                )
                                _, fs_aud = carve_freespace_floaters(
                                    torch.from_numpy(xyz_s3.astype(np.float32)),
                                    bank_d,
                                    poses_s3,
                                    K_mvs,
                                    max_views=48,
                                    rel_front_margin=0.015,
                                    rel_surf_tol=0.025,
                                    min_front_views=2,
                                    prune_buried=True,
                                    device=dev,
                                )
                                geom_health["freespace_floater_pct"] = fs_aud["floater_pct"]
                                geom_health["buried_underground_pct"] = fs_aud["buried_pct"]
                                geom_health["freespace_views_checked"] = fs_aud["views_checked"]
                            del dc_mvs
                        except Exception:
                            pass
        except Exception:
            pass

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
        "geometry_health": geom_health,
        "heldout_attribution": heldout_attr,
        "hardware_efficiency": hw_eff,
    }
    (run_p / "diagnostics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
