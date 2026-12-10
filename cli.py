"""Command-line interface for jstp_3dgs (verify, reconstruct, diagnose, view, render-orbit, compress-ply)."""
import argparse
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from .config import PRESETS, get_preset_config
from .core.aruco_calib import calibrate_scene_from_aruco, generate_aruco_sheet
from .core.data import StreamingImageStore, load_image_set
from .core.hardware import compute_auto_profile, configure_torch_backends, format_profile_summary, profile_to_dict
from .eval import eval_poses, run_diagnostics
from .mesh import extract_isaac_meshes
from .field.ply_io import (
    clean_and_orient_ply_for_export,
    export_compressed_ply,
    inspect_ply_header_stats,
    load_ply_frustum_subset,
    load_standard_ply,
    save_comparison_grid,
    save_transforms_json,
)
from .sfm import WorldGraphAligner, _trim_linux_heap
from .train import (
    SpatialBlockEngine,
    _gsplat_available,
    check_gsplat_parity,
    export_trained_ply_lods,
    get_backend_diagnostics,
    psnr_from_rgb,
    render_gaussians,
    render_gaussians_tiled,
)
from .viewer import launch_cloud_viewer, render_orbit_video


def _resolve_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _move_tensors_to(obj, device: torch.device):
    """Recursively move Tensor attributes on dataclasses/containers for resume safety."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _move_tensors_to(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_tensors_to(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_tensors_to(v, device) for v in obj)
    if hasattr(obj, "__dataclass_fields__"):
        for fname in obj.__dataclass_fields__:
            setattr(obj, fname, _move_tensors_to(getattr(obj, fname), device))
        return obj
    return obj


def _select_preview_views(admitted_views: list[int], max_views: int = 16) -> list[int]:
    if len(admitted_views) <= max_views:
        return list(admitted_views)
    step = len(admitted_views) / float(max_views)
    picked = []
    seen = set()
    for i in range(max_views):
        v = admitted_views[min(len(admitted_views) - 1, int(i * step))]
        if v not in seen:
            seen.add(v)
            picked.append(v)
    return picked


def _ply_sh_coeffs(ply_data: dict) -> torch.Tensor:
    sh_dc = ply_data["sh_dc"]
    if sh_dc.dim() == 2:
        sh_dc = sh_dc.unsqueeze(1)
    sh_rest = ply_data["sh_rest"]
    if sh_rest.numel() > 0:
        if sh_rest.dim() == 2:
            sh_rest = sh_rest.view(ply_data["means"].size(0), -1, 3)
        return torch.cat([sh_dc, sh_rest], dim=1)
    return sh_dc


def cmd_reconstruct(args: argparse.Namespace) -> None:
    t0 = perf_counter()
    dev = _resolve_device(args.device)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    img_indices = None
    if args.indices:
        img_indices = tuple(int(x.strip()) for x in args.indices.split(",") if x.strip())

    base_cfg = get_preset_config(args.preset)
    adc_until_ov = (
        max(1, int(round(float(args.consolidation_steps) * 0.55)))
        if args.consolidation_steps is not None
        else None
    )
    cfg = base_cfg.with_overrides(
        max_images=args.max_images,
        image_width=args.width,
        image_height=args.height,
        image_indices=img_indices,
        consolidation_steps=args.consolidation_steps,
        adc_until_step=adc_until_ov,
        max_gaussians=args.max_gaussians,
        holdout_every=args.holdout_every,
        shuffle_input=args.shuffle,
        streaming_data=args.streaming,
        backend=args.backend,
        surface_mode=getattr(args, "surface_mode", None),
        sfm_mode=getattr(args, "sfm_mode", None),
        patchmatch_mvs=getattr(args, "patchmatch_mvs", None),
        mvs_max_side=getattr(args, "mvs_max_side", None),
        mvs_max_keyframes=getattr(args, "mvs_max_keyframes", None),
        surface_anchor_lock=getattr(args, "surface_anchor_lock", None),
        surface_manifold_lock=getattr(args, "surface_manifold_lock", None),
        latent_sdf_refine=getattr(args, "latent_sdf_refine", None),
        sdf_refine_interval=getattr(args, "sdf_refine_interval", None),
        init_ply_path=getattr(args, "init_ply", None),
        direct_surfel_init=getattr(args, "direct_surfel_init", None),
        tsdf_backend=getattr(args, "tsdf_backend", None),
        local_world_size=args.local_world_size,
        num_spatial_blocks=args.num_blocks,
        block_max_gaussians=args.block_max_gaussians,
        use_exposure=getattr(args, "use_exposure", None),
        transient_robust_loss=getattr(args, "transient_robust_loss", None),
        refine_poses=True if getattr(args, "refine_poses", False) else None,
        optimize_distortion=getattr(args, "optimize_distortion", None),
        export_lods=getattr(args, "export_lods", None),
        lod_levels=getattr(args, "lod_levels", None),
        lod_steps=getattr(args, "lod_steps", None),
        export_compressed_ply=getattr(args, "export_compressed_ply", None),
        resume=True if args.resume else None,
    )

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    images = load_image_set(
        args.images,
        width=cfg.image_width,
        height=cfg.image_height,
        max_images=cfg.max_images,
        image_indices=cfg.image_indices,
        shuffle_input=cfg.shuffle_input,
        seed=cfg.seed,
        device=dev,
        streaming=cfg.streaming_data,
        cache_ram_mb=cfg.cache_ram_mb,
    )

    profile = compute_auto_profile(
        dev,
        cfg=cfg,
        num_views=len(images),
        width=images.width,
        height=images.height,
        has_gsplat=_gsplat_available(dev),
    )
    configure_torch_backends(profile)
    print(format_profile_summary(profile), flush=True)
    gpu_cache_info = {"cached_on_gpu": False, "reason": "not_streaming", "bytes_mb": 0.0}
    if isinstance(images, StreamingImageStore):
        if profile.gpu_image_cache_mb > 0:
            gpu_cache_info = images.warm_gpu_cache(profile.gpu_image_cache_mb, io_workers=profile.io_workers)
            print(f"[Data] warm_gpu_cache: {gpu_cache_info}", flush=True)
        if not gpu_cache_info.get("cached_on_gpu"):
            ram_cache_info = images.warm_ram_cache(io_workers=profile.io_workers)
            print(f"[Data] warm_ram_cache: {ram_cache_info}", flush=True)

    stage2_dir = out_dir / "stage2_alignment"
    stage2_ckpt = stage2_dir / "state.pt"
    track_anchors = None
    if cfg.resume and stage2_ckpt.is_file():
        ckpt = torch.load(stage2_ckpt, map_location=dev, weights_only=False)
        field = ckpt["field"].to(dev)
        cal = _move_tensors_to(ckpt["cal"], dev)
        align_rep = ckpt["align_rep"]
        track_anchors = ckpt.get("track_anchors", None)
    else:
        aligner = WorldGraphAligner(cfg)
        field, cal, align_rep = aligner.align_and_initialize(images, checkpoint_dir=out_dir)
        track_anchors = aligner.last_track_anchors
        if cfg.resume:
            stage2_dir.mkdir(parents=True, exist_ok=True)
            stage2_tmp = stage2_ckpt.with_name(stage2_ckpt.name + ".tmp")
            torch.save(
                {"field": field, "cal": cal, "align_rep": align_rep, "track_anchors": track_anchors},
                stage2_tmp,
            )
            os.replace(stage2_tmp, stage2_ckpt)
            (stage2_dir / "alignment_report.json").write_text(
                json.dumps(asdict(align_rep), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    k1_val = float(field.distortion[0].item()) if hasattr(field, "distortion") else float(getattr(align_rep, "calibrated_k1", 0.0))
    k2_val = float(field.distortion[1].item()) if hasattr(field, "distortion") else float(getattr(align_rep, "calibrated_k2", 0.0))
    undistorted_from: tuple[float, float] | None = None
    if (abs(k1_val) + abs(k2_val) > 1e-5) and hasattr(images, "set_radial_undistort"):
        K_s2 = field.view_K(images.width, images.height)
        fx_s2, fy_s2 = float(K_s2[0, 0].item()), float(K_s2[1, 1].item())
        cx_s2, cy_s2 = float(K_s2[0, 2].item()), float(K_s2[1, 2].item())
        if images.set_radial_undistort(fx_s2, fy_s2, cx_s2, cy_s2, k1_val, k2_val):
            undistorted_from = (k1_val, k2_val)
            k1_val, k2_val = 0.0, 0.0
            if hasattr(field, "distortion"):
                with torch.no_grad():
                    field.distortion.zero_()
            print(
                f"[Stage 2->3 Undistort] applied radial undistortion "
                f"(k1={undistorted_from[0]:.5f}, k2={undistorted_from[1]:.5f}) for exact pinhole {cfg.surface_mode.upper()} & mesh extraction",
                flush=True,
            )

    if getattr(args, "stop_after_stage2", False):
        K_full = field.view_K(images.width, images.height)
        poses_list = [field.view_pose_w2c(i) for i in range(len(images))]
        admitted_flags = [bool(field.view_admitted[i].item()) for i in range(len(images))]
        image_names = [images.get_meta(i).name for i in range(len(images))]
        tf_path = save_transforms_json(
            out_dir / "transforms.json",
            poses_list,
            K_full,
            image_names,
            admitted_flags,
            images.width,
            images.height,
            k1=k1_val,
            k2=k2_val,
        )
        elapsed = round(perf_counter() - t0, 2)
        meta0 = images.get_meta(0)
        report_s2 = {
            "status": "ok_stage2_only",
            "device": str(dev),
            "preset": args.preset,
            "elapsed_seconds": elapsed,
            "stage1_seconds": align_rep.stage1_seconds,
            "stage2_seconds": align_rep.stage2_seconds,
            "num_input_images": len(images),
            "resolution": [images.width, images.height],
            "focal_px_initial": round(meta0.fx_init, 2),
            "focal_sweep_px": align_rep.focal_sweep_px,
            "focal_px_final": round(float(K_full[0, 0].item()), 2),
            "focal_source": meta0.focal_source,
            "alignment": asdict(align_rep),
            "outputs": {"transforms_json": str(tf_path)},
        }
        (out_dir / "report.json").write_text(json.dumps(report_s2, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": "ok_stage2_only",
                    "elapsed_s": elapsed,
                    "stage1_s": align_rep.stage1_seconds,
                    "stage2_s": align_rep.stage2_seconds,
                    "admitted": len(align_rep.admitted_views),
                    "rejected": len(align_rep.rejected_views),
                    "num_tracks": align_rep.num_tracks,
                    "focal_px_final": report_s2["focal_px_final"],
                    "ba_median_reproj_px": align_rep.ba_median_reproj_px,
                    "transforms_json": str(tf_path),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return

    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    will_diagnose = not bool(getattr(args, "no_diagnose", False))
    engine = SpatialBlockEngine(cfg)
    cons_rep, ply_path = engine.consolidate_blocks(
        field,
        images,
        cal,
        admitted_views=align_rep.admitted_views,
        out_dir=out_dir,
        anchor_view=align_rep.seed_pair[0],
        stage2_reproj_px=align_rep.ba_median_reproj_px,
        track_anchors=track_anchors,
        stop_after_blocks=int(getattr(args, "stop_after_blocks", 0) or 0),
        eval_heldout_align=(not will_diagnose),
    )

    if str(ply_path) in ("", ".") or not ply_path.is_file():
        elapsed = round(perf_counter() - t0, 2)
        mf_path = out_dir / "stage3_blocks" / "manifest.json"
        blocks_done = 0
        if mf_path.is_file():
            try:
                blocks_done = len(json.loads(mf_path.read_text(encoding="utf-8")).get("blocks", []))
            except Exception:
                blocks_done = 0
        print(
            json.dumps(
                {
                    "status": "ok_partial_blocks",
                    "elapsed_s": elapsed,
                    "blocks_completed": blocks_done,
                    "final_gaussians_so_far": cons_rep.final_gaussians,
                    "manifest_json": str(mf_path),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return

    K_full = field.view_K(images.width, images.height)
    poses_list = [field.view_pose_w2c(i) for i in range(len(images))]
    admitted_flags = [bool(field.view_admitted[i].item()) for i in range(len(images))]
    image_names = [images.get_meta(i).name for i in range(len(images))]
    tf_path = save_transforms_json(
        out_dir / "transforms.json",
        poses_list,
        K_full,
        image_names,
        admitted_flags,
        images.width,
        images.height,
        k1=k1_val,
        k2=k2_val,
        undistorted_from=undistorted_from,
    )

    # Render up to 6 visual verification previews (target | rendered | 3x error)
    # without blowing memory on massive multi-block PLYs or ultra-high-res 45MP native images.
    gt_previews = []
    pred_previews = []
    gt_crops_1to1 = []
    pred_crops_1to1 = []
    per_view_psnr = []
    is_ultrares_prev = (images.width * images.height) > 4_000_000
    if cons_rep.num_blocks_merged > 1 or is_ultrares_prev:
        preview_vids = _select_preview_views(align_rep.admitted_views, max_views=6)
        grid_vids = set(preview_vids)
    else:
        preview_vids = _select_preview_views(align_rep.admitted_views, max_views=16)
        grid_vids = set(_select_preview_views(preview_vids, max_views=6))
    def _render_preview_view(
        vid: int,
        means: torch.Tensor,
        quats: torch.Tensor,
        log_scales: torch.Tensor,
        op_logits: torch.Tensor,
        sh_coeffs: torch.Tensor,
    ) -> None:
        if is_ultrares_prev:
            gt_cpu = images.get_rgb(vid, "full", torch.device("cpu"))
            bg_c = gt_cpu.mean(dim=(0, 1)).to(dev)
            pred_cpu, _ = render_gaussians_tiled(
                means,
                quats,
                log_scales,
                op_logits,
                sh_coeffs,
                poses_list[vid],
                K_full,
                images.width,
                images.height,
                sh_degree=field.sh_degree,
                bg_color=bg_c,
                tile_size=cfg.tile_size,
                depth_chunk=cfg.depth_chunk,
                need_depth=False,
                backend=cfg.backend,
                surface_mode=cfg.surface_mode,
                packed=cfg.packed_gsplat,
                antialiased=cfg.antialiased,
                out_device="cpu",
            )
            if field.use_exposure:
                gain_c = field.exp_gain[vid].detach().cpu().clamp(0.5, 1.8).view(1, 1, 3)
                bias_c = field.exp_bias[vid].detach().cpu().clamp(-0.35, 0.35).view(1, 1, 3)
                pred_cpu = (pred_cpu * gain_c + bias_c).clamp(0.0, 1.0)
            pv = round(psnr_from_rgb(pred_cpu, gt_cpu), 2)
            per_view_psnr.append({"view_idx": vid, "name": images.get_meta(vid).name, "psnr": pv})
            if vid in grid_vids and len(gt_previews) < 6:
                # Keep full-view preview thumbnails compact in RAM while ALSO saving exact 1:1 native pixel crops!
                tw = 1024
                th = max(16, int(round(images.height * (float(tw) / float(images.width)))))
                gt_th = torch.nn.functional.interpolate(gt_cpu.permute(2, 0, 1).unsqueeze(0), size=(th, tw), mode="area")[0].permute(1, 2, 0)
                pr_th = torch.nn.functional.interpolate(pred_cpu.permute(2, 0, 1).unsqueeze(0), size=(th, tw), mode="area")[0].permute(1, 2, 0)
                gt_previews.append(gt_th)
                pred_previews.append(pr_th)
                cw_z, ch_z = min(images.width, 960), min(images.height, 640)
                x0_z, y0_z = (images.width - cw_z) // 2, (images.height - ch_z) // 2
                gt_crops_1to1.append(gt_cpu[y0_z : y0_z + ch_z, x0_z : x0_z + cw_z].clone())
                pred_crops_1to1.append(pred_cpu[y0_z : y0_z + ch_z, x0_z : x0_z + cw_z].clone())
            del gt_cpu, pred_cpu
            return
        rgb_gt = images.get_rgb(vid, device=dev)
        out = render_gaussians(
            means,
            quats,
            log_scales,
            op_logits,
            sh_coeffs,
            poses_list[vid],
            K_full,
            images.width,
            images.height,
            sh_degree=field.sh_degree,
            bg_color=rgb_gt.mean(dim=(0, 1)),
            tile_size=cfg.tile_size,
            depth_chunk=cfg.depth_chunk,
            need_depth=False,
            backend=cfg.backend,
            surface_mode=cfg.surface_mode,
            packed=cfg.packed_gsplat,
            antialiased=cfg.antialiased,
        )
        pred = field.apply_view_exposure(out.rgb, vid)
        pv = round(psnr_from_rgb(pred, rgb_gt), 2)
        per_view_psnr.append({"view_idx": vid, "name": images.get_meta(vid).name, "psnr": pv})
        if vid in grid_vids and len(gt_previews) < 6:
            gt_previews.append(rgb_gt)
            pred_previews.append(pred)

    with torch.no_grad():
        if cons_rep.num_blocks_merged <= 1:
            means, quats, log_scales, op_logits, sh_coeffs = field.render_attributes()
            if means.size(0) > 0:
                for vid in preview_vids:
                    _render_preview_view(vid, means, quats, log_scales, op_logits, sh_coeffs)
        elif ply_path.is_file():
            load_full_preview = cons_rep.final_gaussians <= 300_000
            if not load_full_preview and dev.type == "cuda" and cons_rep.final_gaussians <= 18_000_000:
                try:
                    cuda_idx = dev.index if dev.index is not None else torch.cuda.current_device()
                    free_b, _ = torch.cuda.mem_get_info(cuda_idx)
                    load_full_preview = free_b >= max(3_500_000_000, 3 * int(ply_path.stat().st_size))
                except Exception:
                    load_full_preview = False
            if load_full_preview:
                ply_data = load_standard_ply(ply_path, device=dev)
                means = ply_data["means"]
                if means.size(0) > 0:
                    sh_coeffs = _ply_sh_coeffs(ply_data)
                    for vid in preview_vids:
                        _render_preview_view(
                            vid,
                            means,
                            ply_data["quats"],
                            ply_data["log_scales"],
                            ply_data["opacity_logits"],
                            sh_coeffs,
                        )
                del ply_data
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            else:
                for vid in preview_vids:
                    ply_data = load_ply_frustum_subset(
                        ply_path,
                        poses_list[vid],
                        K_full,
                        images.width,
                        images.height,
                        device=dev,
                        margin=0.35,
                        max_gaussians=6_000_000,
                    )
                    means = ply_data["means"]
                    if means.size(0) == 0:
                        del ply_data
                        continue
                    sh_coeffs = _ply_sh_coeffs(ply_data)
                    _render_preview_view(
                        vid,
                        means,
                        ply_data["quats"],
                        ply_data["log_scales"],
                        ply_data["opacity_logits"],
                        sh_coeffs,
                    )
                    del ply_data

    preview_path = None
    if gt_previews:
        preview_path = save_comparison_grid(out_dir / "preview_comparison.png", gt_previews, pred_previews)
    preview_1to1_path = None
    if gt_crops_1to1:
        preview_1to1_path = save_comparison_grid(
            out_dir / "preview_native_1to1.png", gt_crops_1to1, pred_crops_1to1, max_col_width=0
        )
    # In multi-block mode, update reported train_psnr from the full merged-PLY evaluation rather than pre-merge per-block scaffold PSNR
    if cons_rep.num_blocks_merged > 1 and per_view_psnr:
        h_ev = int(cfg.holdout_every or 0)
        h_off = (int(cfg.holdout_offset) % h_ev) if h_ev > 0 else 0
        tr_pv = [
            float(r["psnr"])
            for r in per_view_psnr
            if h_ev <= 0 or (int(r["view_idx"]) % h_ev != h_off)
        ]
        if tr_pv:
            cons_rep.train_psnr = round(sum(tr_pv) / float(len(tr_pv)), 2)

    # Clean sky-dome/underground/giant floaters, clamp WebGL-safe 2DGS scale_2, and align PLY + transforms upright (-Y up)
    export_clean_info: dict = {}
    if ply_path.is_file() and tf_path.is_file():
        export_clean_info = clean_and_orient_ply_for_export(
            ply_path,
            tf_path,
            surface_mode=cfg.surface_mode,
        )
        if export_clean_info.get("num_after", 0) > 0:
            cons_rep.final_gaussians = int(export_clean_info["num_after"])
            print(
                f"[ExportClean] {export_clean_info['num_before']:,} -> {export_clean_info['num_after']:,} gaussians "
                f"(pruned={export_clean_info['pruned']:,} | aerial={export_clean_info.get('is_aerial', False)} | "
                f"upright_aligned={export_clean_info.get('upright_aligned', False)})",
                flush=True,
            )

    # Free Stage 3 field before optional multi-level LOD fine-tuning (native .ply only by default)
    field_sh_deg = int(field.sh_degree)
    del field
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    compressed_ply_path: Path | None = None
    if bool(cfg.export_compressed_ply) and ply_path.is_file():
        try:
            comp_dst = out_dir / "scene.compressed.ply"
            comp_meta = export_compressed_ply(ply_path, comp_dst, chunk_size=256, sh_degree=min(3, field_sh_deg))
            compressed_ply_path = comp_dst
            print(
                f"[CompressPLY] {comp_meta['src_mb']:.1f} MB -> {comp_meta['dst_mb']:.1f} MB "
                f"({comp_meta['compression_ratio']:.1f}x smaller: {comp_dst.name})",
                flush=True,
            )
        except Exception as exc:
            print(f"[CompressPLY Warning] companion compressed export skipped ({exc!r})", flush=True)

    lods_res: dict | None = None
    if bool(cfg.export_lods) and ply_path.is_file() and tf_path.is_file():
        try:
            lods_res = export_trained_ply_lods(
                ply_path,
                tf_path,
                out_dir / "lods",
                images_store=images,
                levels=cfg.lod_levels,
                steps=cfg.lod_steps,
                surface_mode=cfg.surface_mode,
                device=str(dev),
                backend=cfg.backend,
                holdout_every=cfg.holdout_every,
                holdout_offset=cfg.holdout_offset,
                use_manifold_lock=bool(cfg.surface_manifold_lock),
                transient_robust=False,
                use_exposure=bool(cfg.use_exposure),
                seed=cfg.seed,
            )
        except Exception as exc:
            print(f"[LOD Export Warning] multi-level native PLY export skipped ({exc!r})", flush=True)

    elapsed = round(perf_counter() - t0, 2)
    meta0 = images.get_meta(0)
    diag = get_backend_diagnostics()
    report = {
        "device": str(dev),
        "preset": args.preset,
        "backend_configured": cfg.backend,
        "backend_used": cons_rep.backend_used,
        "active_default_backend": diag["active_default_backend"],
        "image_store": type(images).__name__,
        "elapsed_seconds": elapsed,
        "num_input_images": len(images),
        "resolution": [images.width, images.height],
        "focal_px_initial": round(meta0.fx_init, 2),
        "focal_px_final": round(float(K_full[0, 0].item()), 2),
        "focal_source": meta0.focal_source,
        "config": asdict(cfg),
        "auto_compute_profile": profile_to_dict(profile),
        "gpu_cache": gpu_cache_info,
        "gpu_utilization": cons_rep.gpu_util_summary,
        "peak_vram_mb_by_stage": {
            "stage1_mb": round(float(getattr(align_rep, "stage1_peak_vram_mb", 0.0)), 1),
            "stage2_mb": round(float(getattr(align_rep, "stage2_peak_vram_mb", 0.0)), 1),
            "stage3_mb": round(float(cons_rep.peak_vram_mb), 1),
        },
        "alignment": asdict(align_rep),
        "consolidation": asdict(cons_rep),
        "export_clean": export_clean_info,
        "per_view_psnr": per_view_psnr,
        "outputs": {
            "ply": str(ply_path),
            "compressed_ply": str(compressed_ply_path) if compressed_ply_path else None,
            "lods": ({lv["name"]: lv["ply"] for lv in lods_res["levels"]} if lods_res else None),
            "lods_report_json": (lods_res.get("report_json") if lods_res else None),
            "lods_comparison_png": (lods_res.get("comparison_png") if lods_res else None),
            "dense_mvs_ply": str(out_dir / "dense_mvs.ply") if (out_dir / "dense_mvs.ply").is_file() else None,
            "transforms_json": str(tf_path),
            "preview_png": str(preview_path) if preview_path else None,
            "preview_native_1to1_png": str(preview_1to1_path) if preview_1to1_path else None,
        },
        "lods_summary": (lods_res.get("levels") if lods_res else None),
    }
    diag_json_path: str | None = None
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    n_imgs = len(images)
    img_w = images.width
    img_h = images.height
    store_name = type(images).__name__
    if hasattr(images, "clear_ram_cache"):
        images.clear_ram_cache()
    del images
    gc.collect()
    _trim_linux_heap()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    if will_diagnose:
        try:
            diag_res = run_diagnostics(
                out_dir,
                args.images,
                device=str(dev),
                holdout_every=cfg.holdout_every,
                backend=cfg.backend,
            )
            diag_json_path = str(out_dir / "diagnostics.json")
            report["outputs"]["diagnostics_json"] = diag_json_path
            gh = (diag_res or {}).get("geometry_health") or {}
            if gh.get("preview_cross_section_png"):
                report["outputs"]["preview_cross_section_png"] = gh["preview_cross_section_png"]
            if gh.get("preview_low_oblique_png"):
                report["outputs"]["preview_low_oblique_png"] = gh["preview_low_oblique_png"]
            if gh:
                report["geometry_health"] = gh
            ha = (diag_res or {}).get("heldout_attribution") or {}
            if ha.get("evaluated"):
                if ha.get("mean_aligned_psnr") is not None:
                    cons_rep.heldout_psnr_pose_aligned = ha["mean_aligned_psnr"]
                    report["consolidation"]["heldout_psnr_pose_aligned"] = ha["mean_aligned_psnr"]
                if cons_rep.heldout_psnr is None and ha.get("mean_raw_psnr") is not None:
                    cons_rep.heldout_psnr = ha["mean_raw_psnr"]
                    report["consolidation"]["heldout_psnr"] = ha["mean_raw_psnr"]
            (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:
            print(f"[Diagnose] warning: post-run diagnostics skipped ({exc!r})", flush=True)

    aruco_calib_path: Path | None = None
    orbit_ply_path = ply_path
    orbit_tf_path = tf_path
    want_aruco = bool(
        getattr(args, "auto_aruco", False)
        or getattr(args, "aruco_config", None)
        or getattr(args, "aruco_size_m", None)
    )
    if want_aruco and ply_path.is_file() and tf_path.is_file():
        try:
            aruco_res = calibrate_scene_from_aruco(
                args.images,
                tf_path,
                out_dir,
                ply_path=ply_path,
                config_path=getattr(args, "aruco_config", None),
                dict_name=getattr(args, "aruco_dict", None),
                uniform_size_m=getattr(args, "aruco_size_m", None),
                origin_id=getattr(args, "origin_id", None),
                up_axis=("y" if str(getattr(args, "mesh_up_axis", "z")) == "y" else "z"),
                apply_transform=True,
            )
            aruco_calib_path = Path(aruco_res["outputs"]["aruco_calibration_json"])
            metric_ply_cand = aruco_res["outputs"].get("scene_metric_ply")
            metric_tf_cand = aruco_res["outputs"].get("transforms_metric_json")
            if metric_ply_cand and metric_tf_cand and Path(metric_ply_cand).is_file() and Path(metric_tf_cand).is_file():
                orbit_ply_path = Path(metric_ply_cand)
                orbit_tf_path = Path(metric_tf_cand)
            report["outputs"]["aruco"] = aruco_res.get("outputs", {})
            report["aruco_summary"] = {
                "metric_scale": aruco_res["metric_scale"],
                "scale_cv_pct": aruco_res["scale_cv_pct"],
                "num_valid_markers": aruco_res["num_valid_markers"],
                "num_ground_markers": aruco_res["num_ground_markers"],
                "ground_fit_mode": aruco_res["ground_fit_mode"],
                "origin_marker_id": aruco_res["origin_marker_id"],
            }
            (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"[ArUco] calibrated metric_scale={aruco_res['metric_scale']:.5f} "
                f"(cv={aruco_res['scale_cv_pct']:.2f}% | markers={aruco_res['num_valid_markers']} | mode={aruco_res['ground_fit_mode']})",
                flush=True,
            )
        except Exception as exc:
            print(f"[ArUco] warning: post-run ArUco calibration skipped ({exc!r})", flush=True)

    if getattr(args, "extract_mesh", False) and ply_path.is_file() and tf_path.is_file():
        try:
            mesh_res = extract_isaac_meshes(
                ply_path,
                tf_path,
                out_dir / "mesh",
                surface_mode=cfg.surface_mode,
                device=str(dev),
                backend=cfg.backend,
                tsdf_backend=cfg.tsdf_backend,
                up_axis=str(getattr(args, "mesh_up_axis", "z")),
                metric_scale=float(getattr(args, "metric_scale", 1.0) or 1.0),
                camera_height_m=float(getattr(args, "camera_height_m", 0.0) or 0.0),
                scale_points=getattr(args, "scale_points", None),
                aruco_calib_json=aruco_calib_path,
                collision_approximation=str(getattr(args, "collision_approx", "none")),
            )
            report["outputs"]["mesh"] = mesh_res.get("outputs", {})
            report["mesh_summary"] = {
                "lidar_triangles": mesh_res["mesh_lidar"]["triangles"],
                "collision_triangles": mesh_res["mesh_collision"]["triangles"],
                "lidar_raycast_hit_rate": mesh_res["mesh_lidar"].get("lidar_raycast_hit_rate"),
                "lidar_median_rel_depth_err": mesh_res["mesh_lidar"].get("lidar_median_rel_depth_err"),
            }
            (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:
            print(f"[Mesh] warning: post-run mesh extraction skipped ({exc!r})", flush=True)

    orbit_flag = getattr(args, "render_orbit", None)
    do_orbit = (dev.type == "cuda") if orbit_flag is None else bool(orbit_flag)
    orbit_path: Path | None = None
    if do_orbit and orbit_ply_path.is_file() and orbit_tf_path.is_file():
        try:
            orbit_res = render_orbit_video(
                orbit_ply_path,
                orbit_tf_path,
                out_dir / "orbit.mp4",
                width=min(1200, img_w),
                height=min(800, img_h),
                fps=30,
                frames=240,
                path_mode="orbit",
                device=str(dev),
                backend=cfg.backend,
            )
            orbit_path = Path(orbit_res["out_mp4"])
            report["outputs"]["orbit_mp4"] = str(orbit_path)
            (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:
            print(f"[Orbit] warning: post-run orbit video skipped ({exc!r})", flush=True)

    md_lines = [
        "# JSTP-3DGS Reconstruction Report",
        "",
        f"- **Device / Preset / Store**: `{dev}` / `{args.preset}` / `{store_name}`",
        f"- **Backend (config / active / used)**: `{cfg.backend}` / `{diag['active_default_backend']}` / `{cons_rep.backend_used}`",
        f"- **Auto Profile / Batch Views / GPU Cache**: `{format_profile_summary(profile)}` | `B={cons_rep.batch_views}` | `gpu_cache={gpu_cache_info}`",
        f"- **GPU Utilization**: `{cons_rep.gpu_util_summary}`",
        f"- **Elapsed**: `{elapsed} s`",
        f"- **Peak CUDA VRAM**: `{cons_rep.peak_vram_mb} MB`",
        f"- **Images**: `{n_imgs}` (`{img_w}x{img_h}`, focal `{report['focal_px_initial']} -> {report['focal_px_final']} px`, source `{report['focal_source']}`)",
        f"- **Local Worlds / Aligned / Rejected (BA median reproj)**: `{align_rep.num_local_worlds}` / `{len(align_rep.admitted_views)}` / `{len(align_rep.rejected_views)}` (`{align_rep.ba_median_reproj_norm}` norm)",
        f"- **Reserve Beam Events / Loop Closures**: `{align_rep.reserve_events}` / `{align_rep.loop_closures}`",
        f"- **Spatial Blocks Merged / Final Gaussians / Effective Bundles (N_eff) / Mean Alpha**: `{cons_rep.num_blocks_merged}` / `{cons_rep.final_gaussians}` / `{cons_rep.effective_bundle_count}` / `{cons_rep.mean_alpha}`",
        f"- **Train PSNR / Held-out PSNR (raw / aligned)**: `{cons_rep.train_psnr} dB` / `{cons_rep.heldout_psnr}` / `{cons_rep.heldout_psnr_pose_aligned}`",
        f"- **ADC Events / Splits / Clones / Relocated / Pruned / App Boosts**: `{cons_rep.adc_events}` / `{cons_rep.geom_splits}` / `{cons_rep.geom_clones}` / `{cons_rep.mcmc_relocated}` / `{cons_rep.pruned}` / `{cons_rep.app_conflict_boosts}`",
        "",
        f"Outputs: `{ply_path.name}`, `{tf_path.name}`"
        + (f", `{preview_path.name}`" if preview_path else "")
        + (f", `lods/` ({len(lods_res['levels'])} native PLY LODs)" if lods_res else "")
        + (f", `{orbit_path.name}`" if orbit_path else ""),
    ]
    (out_dir / "report.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(json.dumps(
        {
            "status": "ok",
            "elapsed_s": elapsed,
            "peak_vram_mb": cons_rep.peak_vram_mb,
            "num_local_worlds": align_rep.num_local_worlds,
            "num_blocks_merged": cons_rep.num_blocks_merged,
            "admitted": len(align_rep.admitted_views),
            "rejected": len(align_rep.rejected_views),
            "gaussians": cons_rep.final_gaussians,
            "train_psnr": cons_rep.train_psnr,
            "heldout_psnr": cons_rep.heldout_psnr,
            "heldout_psnr_pose_aligned": cons_rep.heldout_psnr_pose_aligned,
            "ply": str(ply_path),
        },
        ensure_ascii=False,
    ))


def cmd_inspect_ply(args: argparse.Namespace) -> None:
    info = inspect_ply_header_stats(args.file)
    print(json.dumps(info, indent=2, ensure_ascii=False))


def cmd_doctor(args: argparse.Namespace) -> None:
    info = get_backend_diagnostics()
    if getattr(args, "check_gsplat", False):
        info["gsplat_parity"] = check_gsplat_parity()
    print(json.dumps(info, indent=2, ensure_ascii=False))


def cmd_verify(args: argparse.Namespace) -> None:
    from .tests.runner import run_all_invariants

    run_all_invariants(
        fast=bool(getattr(args, "fast", False)),
        device=str(getattr(args, "device", "cpu")),
        only=getattr(args, "only", None),
    )


def cmd_diagnose(args: argparse.Namespace) -> None:
    res = run_diagnostics(
        args.run_dir,
        args.images,
        device=str(getattr(args, "device", "auto")),
        holdout_every=getattr(args, "holdout_every", None),
        backend=str(getattr(args, "backend", "auto")),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_eval_poses(args: argparse.Namespace) -> None:
    res = eval_poses(
        args.pred,
        args.ref_colmap,
        out_json=getattr(args, "out_json", None),
        out_plot=getattr(args, "out_plot", None),
        segment_size=int(getattr(args, "segment_size", 48)),
    )
    concise = {k: v for k, v in res.items() if k != "per_view"}
    print(json.dumps(concise, indent=2, ensure_ascii=False))


def cmd_view(args: argparse.Namespace) -> None:
    launch_cloud_viewer(
        args.ply,
        transforms_path=getattr(args, "transforms", None),
        port=int(getattr(args, "port", 8080)),
        share=str(getattr(args, "share", "auto")),
        device=str(getattr(args, "device", "cuda")),
        max_splats=int(getattr(args, "max_splats", 0)),
        idle_timeout=int(getattr(args, "idle_timeout", 1800)),
    )


def cmd_render_orbit(args: argparse.Namespace) -> None:
    res = render_orbit_video(
        args.ply,
        getattr(args, "transforms", None),
        args.out,
        width=int(getattr(args, "width", 1200)),
        height=int(getattr(args, "height", 800)),
        fps=int(getattr(args, "fps", 30)),
        frames=int(getattr(args, "frames", 240)),
        path_mode=str(getattr(args, "path", "orbit")),
        device=str(getattr(args, "device", "auto")),
        backend=str(getattr(args, "backend", "auto")),
        sh_degree=int(getattr(args, "sh_degree", -1)),
        bg=str(getattr(args, "bg", "black")),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_compress_ply(args: argparse.Namespace) -> None:
    res = export_compressed_ply(
        args.in_ply,
        args.out_ply,
        chunk_size=int(getattr(args, "chunk_size", 256)),
        sh_degree=int(getattr(args, "sh_degree", 1)),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_export_lods(args: argparse.Namespace) -> None:
    res = export_trained_ply_lods(
        args.ply,
        args.transforms,
        args.out,
        images_dir=getattr(args, "images", None),
        levels=str(getattr(args, "levels", "auto")),
        steps=int(getattr(args, "steps", 0) or 0),
        sh_degree_override=getattr(args, "sh_degree", None),
        surface_mode=str(getattr(args, "surface_mode", "3dgs")),
        device=str(getattr(args, "device", "auto")),
        backend=str(getattr(args, "backend", "auto")),
        holdout_every=int(getattr(args, "holdout_every", 0) or 0),
        holdout_offset=int(getattr(args, "holdout_offset", 0) or 0),
        use_manifold_lock=not bool(getattr(args, "no_manifold_lock", False)),
        transient_robust=bool(getattr(args, "transient_robust", False)),
        use_exposure=bool(getattr(args, "use_exposure", False)),
        seed=int(getattr(args, "seed", 42)),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_extract_mesh(args: argparse.Namespace) -> None:
    res = extract_isaac_meshes(
        args.ply,
        args.transforms,
        args.out,
        surface_mode=str(getattr(args, "surface_mode", "2dgs")),
        device=str(getattr(args, "device", "auto")),
        backend=str(getattr(args, "backend", "auto")),
        tsdf_backend=str(getattr(args, "tsdf_backend", "gpu_surfacenets")),
        max_views=int(getattr(args, "max_views", 200)),
        render_max_edge=int(getattr(args, "render_max_edge", 800)),
        alpha_thresh=float(getattr(args, "alpha_thresh", 0.70)),
        depth_consistency_neighbors=int(getattr(args, "consistency_neighbors", 6)),
        depth_consistency_rel_tol=float(getattr(args, "consistency_tol", 0.045)),
        voxel_size=float(getattr(args, "voxel_size", 0.0)),
        sdf_trunc=float(getattr(args, "sdf_trunc", 0.0)),
        depth_trunc=float(getattr(args, "depth_trunc", 0.0)),
        lidar_target_faces=int(getattr(args, "lidar_faces", 600_000)),
        collision_target_faces=int(getattr(args, "collision_faces", 120_000)),
        up_axis=str(getattr(args, "up_axis", "z")),
        metric_scale=float(getattr(args, "metric_scale", 1.0)),
        camera_height_m=float(getattr(args, "camera_height_m", 0.0) or 0.0),
        scale_points=getattr(args, "scale_points", None),
        aruco_calib_json=getattr(args, "aruco_calib_json", None),
        auto_aruco_images=getattr(args, "auto_aruco_images", None),
        aruco_config=getattr(args, "aruco_config", None),
        aruco_dict=getattr(args, "aruco_dict", None),
        aruco_size_m=getattr(args, "aruco_size_m", None),
        aruco_origin_id=getattr(args, "origin_id", None),
        export_usd=not bool(getattr(args, "no_usd", False)),
        collision_approximation=str(getattr(args, "collision_approx", "none")),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_generate_aruco_sheet(args: argparse.Namespace) -> None:
    ids_list = [int(x.strip()) for x in str(args.ids).split(",") if x.strip()] if getattr(args, "ids", None) else None
    res = generate_aruco_sheet(
        args.out,
        ids=ids_list,
        dict_name=str(getattr(args, "aruco_dict", "DICT_4X4_250")),
        paper=str(getattr(args, "paper", "a4")),
        nested=bool(getattr(args, "nested", False)),
        uniform_size_m=getattr(args, "size_m", None),
        dpi=int(getattr(args, "dpi", 300)),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_calibrate_aruco(args: argparse.Namespace) -> None:
    res = calibrate_scene_from_aruco(
        args.images,
        args.transforms,
        args.out,
        ply_path=getattr(args, "ply", None),
        config_path=getattr(args, "aruco_config", None),
        dict_name=getattr(args, "aruco_dict", None),
        uniform_size_m=getattr(args, "aruco_size_m", None),
        origin_id=getattr(args, "origin_id", None),
        up_axis=str(getattr(args, "up_axis", "z")),
        min_side_px=float(getattr(args, "min_side_px", 18.0)),
        apply_transform=not bool(getattr(args, "no_apply", False)),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="jstp_3dgs", description="Zero-COLMAP pure-geometry 2DGS/3DGS + Isaac Sim Real-to-Sim pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    pv = sub.add_parser("verify", help="Run mathematical & architectural invariant suite (CPU or CUDA)")
    pv.add_argument("--fast", action="store_true", help="Run fast smoke subset")
    pv.add_argument("--device", default="cpu", choices=("auto", "cpu", "cuda"))
    pv.add_argument("--only", default=None, help="Comma-separated check name substrings (additive with --fast)")
    pv.set_defaults(func=cmd_verify)

    pdiag = sub.add_parser("diagnose", help="Analyze reconstructed PLY, pose/focal drift, held-out views & GPU efficiency")
    pdiag.add_argument("--run-dir", required=True, help="Output directory of a reconstruction run")
    pdiag.add_argument("--images", default=None, help="Input photo directory (enables held-out attribution)")
    pdiag.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    pdiag.add_argument("--backend", default="auto", choices=("auto", "torch_tile", "gsplat"))
    pdiag.add_argument("--holdout-every", type=int, default=None)
    pdiag.set_defaults(func=cmd_diagnose)

    pd = sub.add_parser("doctor", help="Inspect PyTorch/CUDA/rasterizer backend capabilities")
    pd.add_argument("--check-gsplat", action="store_true", help="Run tiny CUDA forward/backward parity check against gsplat")
    pd.set_defaults(func=cmd_doctor)

    pr = sub.add_parser("reconstruct", help="Reconstruct 3DGS directly from an image folder without COLMAP")
    pr.add_argument("--images", required=True, help="Directory of input photos")
    pr.add_argument("--out", required=True, help="Output directory")
    pr.add_argument(
        "--preset",
        default="standard",
        choices=tuple(PRESETS.keys()),
    )
    pr.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    pr.add_argument("--backend", default=None, choices=("auto", "torch_tile", "gsplat"))
    pr.add_argument("--surface-mode", default=None, choices=("2dgs", "3dgs"), help="Gaussian surface mode: 2dgs (fast surfels + exact depth/normals for meshes, default) or 3dgs (packed antialiased)")
    pr.add_argument("--sfm-mode", default=None, choices=("ccr", "incremental"), help="Stage 2 SfM solver: ccr (v3.0 Cheirality-Convex Global SfM, default) or incremental (legacy WorldGraph)")
    pr.add_argument(
        "--patchmatch-mvs",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable v4.0 Stage 2.5 GPU Tilted-Plane PatchMatch MVS dense cloud & free-space carving (default: ON)",
    )
    pr.add_argument("--mvs-max-side", type=int, default=None, help="Max image side for Stage 2.5 PatchMatch MVS pyramid (default: 1280-2048 by preset)")
    pr.add_argument("--mvs-max-keyframes", type=int, default=None, help="Max keyframes for Stage 2.5 PatchMatch MVS (default: 96-200 by preset)")
    pr.add_argument(
        "--surface-anchor-lock",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable Stage 3 MVS normal-axis surface anchor trust region (default: ON)",
    )
    pr.add_argument(
        "--surface-manifold-lock",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable one-sided inward-only normal constraint + shape-adaptive in-plane rotation lock (default: ON)",
    )
    pr.add_argument(
        "--latent-sdf-refine",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable periodic multi-resolution hash latent SDF surface refinement during Stage 3 (default: ON)",
    )
    pr.add_argument("--sdf-refine-interval", type=int, default=None, help="Steps between periodic latent SDF surface refinements (default: 1000-2000)")
    pr.add_argument("--init-ply", default=None, help="Optional external photogrammetry point-cloud PLY (Metashape/COLMAP/OpenMVS) to initialize Stage 3 directly")
    pr.add_argument(
        "--direct-surfel-init",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable v3.0 DirectSurfel-2DGS GPU multi-view ZNCC plane-sweep Step-0 seeding (default: ON)",
    )
    pr.add_argument("--tsdf-backend", default=None, choices=("gpu_surfacenets", "open3d"), help="Stage 4 TSDF backend: gpu_surfacenets (v3.0 GPU Sparse-Hash SurfaceNets, default) or open3d (CPU VoxelBlockGrid)")
    pr.add_argument("--extract-mesh", action="store_true", help="Automatically extract Isaac Sim LiDAR & PhysX collision meshes after Stage 3")
    pr.add_argument("--mesh-up-axis", default="z", choices=("z", "y", "none"), help="Up axis for exported meshes (default: z for Isaac Sim)")
    pr.add_argument("--metric-scale", type=float, default=1.0, help="Optional metric scale multiplier for exported meshes")
    pr.add_argument("--camera-height-m", type=float, default=0.0, help="Optional real-world median camera height above ground in meters for auto metric scaling")
    pr.add_argument("--scale-points", default=None, help="Optional two-point metric calibration 'x1,y1,z1:x2,y2,z2:dist_m'")
    pr.add_argument("--auto-aruco", action="store_true", help="Auto-detect multi-scale ArUco markers after Stage 3 to export metric scene_metric.ply & transforms_metric.json")
    pr.add_argument("--aruco-config", default=None, help="Optional markers.json specifying per-ID size_m, plane, and origin_id")
    pr.add_argument("--aruco-dict", default=None, help="ArUco dictionary (default: DICT_4X4_250)")
    pr.add_argument("--aruco-size-m", type=float, default=None, help="Uniform ArUco marker side length in meters (overrides default ID range table)")
    pr.add_argument("--origin-id", type=int, default=None, help="Optional ArUco marker ID to define world origin (0,0,0) and +X yaw")
    pr.add_argument("--collision-approx", default="none", choices=("none", "sdf", "convexDecomposition"), help="UsdPhysics MeshCollisionAPI approximation for Isaac Sim")
    pr.add_argument(
        "--use-exposure",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable zero-mean anchored per-view affine exposure adaptation for outdoor lighting shifts",
    )
    pr.add_argument(
        "--transient-robust-loss",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable unsupervised transient/occluder robust weighting (e.g. drone landing gear, moving objects)",
    )
    pr.add_argument("--refine-poses", action="store_true", help="Allow Stage 3 camera pose refinement (first 25%% steps with 2D-3D track anchors; default: geometry-locked)")
    pr.add_argument(
        "--optimize-distortion",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Jointly optimize Brown-Conrady radial distortion (k1, k2) during Stage 2 BA (default: ON)",
    )
    pr.add_argument("--max-images", type=int, default=None)
    pr.add_argument("--indices", default=None, help="Comma-separated 0-based image indices, e.g. 0,1,2,3")
    pr.add_argument("--width", type=int, default=None, help="Optional resize width (default: 0 = exact native full resolution)")
    pr.add_argument("--height", type=int, default=None, help="Optional resize height (default: 0 = exact native full resolution)")
    pr.add_argument("--consolidation-steps", type=int, default=None)
    pr.add_argument("--max-gaussians", type=int, default=None)
    pr.add_argument("--holdout-every", type=int, default=None)
    pr.add_argument("--shuffle", action="store_true", help="Shuffle image order to test unordered alignment")
    pr.add_argument(
        "--streaming",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force or disable StreamingImageStore LRU disk-to-RAM cache",
    )
    pr.add_argument("--local-world-size", type=int, default=None)
    pr.add_argument("--num-blocks", type=int, default=None)
    pr.add_argument("--block-max-gaussians", type=int, default=None)
    pr.add_argument("--resume", action="store_true", help="Resume from saved stage/block checkpoints in --out")
    pr.add_argument("--no-diagnose", action="store_true", help="Skip automatic post-run diagnostics.json generation")
    pr.add_argument("--stop-after-stage2", action="store_true", help="Stop after Stage 1+2 camera alignment and save transforms.json")
    pr.add_argument("--stop-after-blocks", type=int, default=0, help="Stop cleanly after training N new spatial blocks (for per-block external backup/resume)")
    pr.add_argument(
        "--export-lods",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Export trained multi-level precision native .ply files under <out>/lods/ (default: ON on production presets)",
    )
    pr.add_argument("--lod-levels", default=None, help="Multi-level native PLY target spec (e.g. 'auto', '800k,250k,80k,25k', '25%%,10%%,3%%,1%%', or 'low=80k:sh1,tiny=25k:sh0')")
    pr.add_argument("--lod-steps", type=int, default=None, help="Fine-tuning steps per LOD tier (default: 0 = auto)")
    pr.add_argument(
        "--export-compressed-ply",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Optionally also export legacy PlayCanvas .compressed.ply companion (default: OFF, native .ply only)",
    )
    pr.add_argument(
        "--render-orbit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Render inspection orbit.mp4 after reconstruction (default: auto-ON on CUDA, OFF on CPU)",
    )
    pr.set_defaults(func=cmd_reconstruct)

    pi = sub.add_parser("inspect-ply", help="Inspect and validate a standard 3DGS .ply file")
    pi.add_argument("file", help="Path to .ply file")
    pi.set_defaults(func=cmd_inspect_ply)

    pe = sub.add_parser("eval-poses", help="Strictly offline evaluation of transforms.json against reference COLMAP sparse/0")
    pe.add_argument("--pred", required=True, help="Path to predicted transforms.json")
    pe.add_argument("--ref-colmap", required=True, help="Path to reference COLMAP sparse/0 directory")
    pe.add_argument("--out-json", default=None, help="Output JSON path (default: <pred.parent>/pose_eval.json)")
    pe.add_argument("--out-plot", default=None, help="Output PNG path (default: <pred.parent>/pose_comparison.png)")
    pe.add_argument("--segment-size", type=int, default=48, help="View window size for segment breakdown")
    pe.set_defaults(func=cmd_eval_poses)

    pview = sub.add_parser("view", help="Launch live GPU interactive 3DGS viewer (viser + nerfview) in the cloud")
    pview.add_argument("--ply", required=True, help="Path to scene.ply or scene.compressed.ply")
    pview.add_argument("--transforms", default=None, help="Optional transforms.json for upright orientation and train views")
    pview.add_argument("--port", type=int, default=8080)
    pview.add_argument("--share", default="auto", choices=("auto", "cloudflared", "colab", "none"))
    pview.add_argument("--device", default="cuda", choices=("auto", "cuda", "cpu"))
    pview.add_argument("--max-splats", type=int, default=0, help="Optional max opacity-filtered splats to fit tighter VRAM")
    pview.add_argument("--idle-timeout", type=int, default=1800, help="Seconds of inactivity before auto-shutdown (0=disable)")
    pview.set_defaults(func=cmd_view)

    porb = sub.add_parser("render-orbit", help="Render smooth 360-degree inspection orbit.mp4 without downloading PLY")
    porb.add_argument("--ply", required=True, help="Path to scene.ply or scene.compressed.ply")
    porb.add_argument("--transforms", default=None, help="Optional transforms.json for camera ring / loop trajectory")
    porb.add_argument("--out", required=True, help="Output MP4 file path")
    porb.add_argument("--width", type=int, default=1200)
    porb.add_argument("--height", type=int, default=800)
    porb.add_argument("--fps", type=int, default=30)
    porb.add_argument("--frames", type=int, default=240)
    porb.add_argument("--path", default="orbit", choices=("orbit", "camera_loop"))
    porb.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    porb.add_argument("--backend", default="auto", choices=("auto", "torch_tile", "gsplat"))
    porb.add_argument("--sh-degree", type=int, default=-1, help="Override SH degree (-1 = scene max)")
    porb.add_argument("--bg", default="black", choices=("black", "white", "gray"))
    porb.set_defaults(func=cmd_render_orbit)

    pcmp = sub.add_parser("compress-ply", help="Compress standard 3DGS .ply into PlayCanvas SuperSplat .compressed.ply")
    pcmp.add_argument("--in", dest="in_ply", required=True, help="Input binary 3DGS .ply")
    pcmp.add_argument("--out", dest="out_ply", required=True, help="Output .compressed.ply")
    pcmp.add_argument("--chunk-size", type=int, default=256)
    pcmp.add_argument("--sh-degree", type=int, default=1, choices=(0, 1, 2, 3))
    pcmp.set_defaults(func=cmd_compress_ply)

    plod = sub.add_parser("export-lods", help="Export trained multi-level precision native standard 3DGS .ply files (progressive importance pruning + fine-tuning)")
    plod.add_argument("--ply", required=True, help="Input high-density standard binary 3DGS .ply")
    plod.add_argument("--transforms", required=True, help="Path to transforms.json")
    plod.add_argument("--out", required=True, help="Output directory for scene_lod*.ply, lods_report.json & lods_comparison.png")
    plod.add_argument("--images", default=None, help="Optional original photo directory for real-image multi-view fine-tuning (if omitted, uses teacher self-distillation)")
    plod.add_argument("--levels", default="auto", help="LOD targets: 'auto', '800k,250k,80k,25k', '25%%,10%%,3%%,1%%', or 'med=250k:sh2,tiny=25k:sh0'")
    plod.add_argument("--steps", type=int, default=0, help="Fine-tuning steps per tier (0 = auto-scaled by density & hardware)")
    plod.add_argument("--sh-degree", type=int, default=None, choices=(0, 1, 2, 3), help="Optional global SH degree override for all exported LOD PLYs")
    plod.add_argument("--surface-mode", default="3dgs", choices=("3dgs", "2dgs"))
    plod.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    plod.add_argument("--backend", default="auto", choices=("auto", "torch_tile", "gsplat"))
    plod.add_argument("--holdout-every", type=int, default=0, help="Exclude every Nth view from LOD training for honest held-out PSNR evaluation")
    plod.add_argument("--holdout-offset", type=int, default=0)
    plod.add_argument("--use-exposure", action="store_true", help="Enable masked per-view exposure adaptation during outdoor LOD fine-tuning")
    plod.add_argument("--no-manifold-lock", action="store_true", help="Disable Surface-Manifold one-sided anchor lock during LOD fine-tuning")
    plod.add_argument("--transient-robust", action="store_true", help="Enable transient occluder robust downweighting during LOD fine-tuning (default: OFF so post-prune holes fix at 100%% weight)")
    plod.add_argument("--seed", type=int, default=42)
    plod.set_defaults(func=cmd_export_lods)

    pmesh = sub.add_parser("extract-mesh", help="Extract Isaac Sim RTX LiDAR & PhysX Collision meshes from 2DGS/3DGS via TSDF Fusion")
    pmesh.add_argument("--ply", required=True, help="Path to reconstructed scene.ply")
    pmesh.add_argument("--transforms", required=True, help="Path to transforms.json")
    pmesh.add_argument("--out", required=True, help="Output directory for meshes, alignment transform & preview")
    pmesh.add_argument("--surface-mode", default="2dgs", choices=("2dgs", "3dgs"))
    pmesh.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    pmesh.add_argument("--backend", default="auto", choices=("auto", "torch_tile", "gsplat"))
    pmesh.add_argument("--tsdf-backend", default="gpu_surfacenets", choices=("gpu_surfacenets", "open3d"), help="TSDF backend: gpu_surfacenets (v3.0 GPU Sparse-Hash SurfaceNets, default) or open3d")
    pmesh.add_argument("--max-views", type=int, default=200)
    pmesh.add_argument("--render-max-edge", type=int, default=800)
    pmesh.add_argument("--alpha-thresh", type=float, default=0.70)
    pmesh.add_argument("--consistency-neighbors", type=int, default=6)
    pmesh.add_argument("--consistency-tol", type=float, default=0.045)
    pmesh.add_argument("--voxel-size", type=float, default=0.0, help="TSDF voxel length (0 = auto-calibrated)")
    pmesh.add_argument("--sdf-trunc", type=float, default=0.0, help="TSDF truncation band (0 = 4*voxel_size)")
    pmesh.add_argument("--depth-trunc", type=float, default=0.0, help="Max depth to fuse (0 = auto-calibrated)")
    pmesh.add_argument("--lidar-faces", type=int, default=600_000, help="Max triangles for Isaac RTX LiDAR mesh")
    pmesh.add_argument("--collision-faces", type=int, default=120_000, help="Max triangles for Isaac PhysX collision mesh")
    pmesh.add_argument("--up-axis", default="z", choices=("z", "y", "none"), help="Coordinate upright alignment (z = Isaac Sim +Z up)")
    pmesh.add_argument("--metric-scale", type=float, default=1.0, help="Optional metric scale multiplier")
    pmesh.add_argument("--camera-height-m", type=float, default=0.0, help="Auto-calibrate metric scale from median camera height above ground (meters)")
    pmesh.add_argument("--scale-points", default=None, help="Two-point metric calibration 'x1,y1,z1:x2,y2,z2:dist_m' in SfM units")
    pmesh.add_argument("--aruco-calib-json", default=None, help="Reuse exact Sim(3) from aruco_calibration.json (highest priority)")
    pmesh.add_argument("--auto-aruco-images", default=None, help="Run automatic ArUco calibration from raw image directory before aligning meshes")
    pmesh.add_argument("--aruco-config", default=None, help="Optional markers.json for --auto-aruco-images")
    pmesh.add_argument("--aruco-dict", default=None, help="Optional ArUco dict for --auto-aruco-images")
    pmesh.add_argument("--aruco-size-m", type=float, default=None, help="Optional uniform marker size (m) for --auto-aruco-images")
    pmesh.add_argument("--origin-id", type=int, default=None, help="Optional origin marker ID for --auto-aruco-images")
    pmesh.add_argument("--collision-approx", default="none", choices=("none", "sdf", "convexDecomposition"), help="UsdPhysics MeshCollisionAPI approximation")
    pmesh.add_argument("--no-usd", action="store_true", help="Skip exporting native Isaac Sim .usda scene files")
    pmesh.set_defaults(func=cmd_extract_mesh)

    pas = sub.add_parser("generate-aruco-sheet", help="Generate physically exact 300-DPI printable A4/A3 multi-scale ArUco PDF/PNG sheet with 100mm ruler")
    pas.add_argument("--out", required=True, help="Output .pdf or .png path (both formats + _markers.json sidecar are written)")
    pas.add_argument("--ids", default=None, help="Comma-separated marker IDs (e.g. 50,0,1)")
    pas.add_argument("--aruco-dict", default="DICT_4X4_250", help="ArUco dictionary (default: DICT_4X4_250)")
    pas.add_argument("--paper", default="a4", choices=("a4", "a3"))
    pas.add_argument("--nested", action="store_true", help="Generate nested multi-scale sheet (1 large main marker + 2-4 small close-range markers)")
    pas.add_argument("--size-m", type=float, default=None, help="Override uniform marker side length in meters")
    pas.add_argument("--dpi", type=int, default=300)
    pas.set_defaults(func=cmd_generate_aruco_sheet)

    pac = sub.add_parser("calibrate-aruco", help="Multi-scale multi-ArUco auto metric scale, gravity-up (+Z/+Y), origin & streaming Sim(3) PLY calibration")
    pac.add_argument("--images", required=True, help="Original photo directory")
    pac.add_argument("--transforms", required=True, help="Path to transforms.json")
    pac.add_argument("--ply", default=None, help="Optional scene.ply to stream-transform into scene_metric.ply (with exact Wigner-D SH rotation)")
    pac.add_argument("--out", required=True, help="Output directory for aruco_calibration.json, transforms_metric.json & scene_metric.ply")
    pac.add_argument("--aruco-config", default=None, help="Optional markers.json specifying per-ID size_m, plane, and origin_id")
    pac.add_argument("--aruco-dict", default=None, help="ArUco dictionary override (default: DICT_4X4_250)")
    pac.add_argument("--aruco-size-m", type=float, default=None, help="Uniform marker side length in meters")
    pac.add_argument("--origin-id", type=int, default=None, help="Marker ID to place at world origin (0,0,0) with +X along c0->c1")
    pac.add_argument("--up-axis", default="z", choices=("z", "y"), help="Target gravity-up axis (z=Isaac Sim, y=Unity/Blender)")
    pac.add_argument("--min-side-px", type=float, default=18.0, help="Minimum marker edge length in pixels to accept detection")
    pac.add_argument("--no-apply", action="store_true", help="Only solve calibration JSON without writing transformed PLY/transforms")
    pac.set_defaults(func=cmd_calibrate_aruco)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
