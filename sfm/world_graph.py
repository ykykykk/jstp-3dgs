"""Unified zero-COLMAP WorldGraphAligner orchestrator (delegates to local_world.py and global_stitch.py)."""
from __future__ import annotations

import gc
from pathlib import Path
from time import perf_counter
from typing import Callable

import torch

from ..config import JSTP3DGSConfig
from ..core.hardware import compute_auto_profile, configure_torch_backends
from ..core.jstp_priors import SceneScaleCalibration
from .ccr_global import align_global_ccr
from .features import (
    ViewFeatures,
    deserialize_view_features,
    extract_view_features,
    serialize_view_features,
)
from .global_stitch import (
    _GlobalStitchMixin,
    _atomic_torch_save,
    _deserialize_edges,
    _load_world_track_bank,
    _opt_cpu,
    _pack_track_bank,
    _serialize_edges,
)
from .local_world import (
    _K_from_focal,
    _LocalWorldMixin,
    _default_build_field,
    _focal_for_view,
    _solve_pnp_with_lm_refine,
)
from .tracks import (
    AlignmentReport,
    _PairEdge,
    _trim_linux_heap,
    partition_view_graph_into_worlds,
)


class WorldGraphAligner(_LocalWorldMixin, _GlobalStitchMixin):
    """Unified zero-COLMAP, zero-CNN SfM aligner (single world + hierarchical Sim(3) multi-world)."""

    def __init__(self, cfg: JSTP3DGSConfig):
        self.cfg = cfg
        self.last_track_anchors: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def align_and_initialize(
        self,
        images,
        *,
        checkpoint_dir: Path | str | None = None,
        field_builder: Callable | None = None,
    ) -> tuple[object, SceneScaleCalibration, AlignmentReport]:
        """Run zero-COLMAP Stage 1 (RootSIFT+BoW+F-RANSAC) + Stage 2 (World Graph PnP+Sim(3)+LM BA)."""
        dev = images.device
        v = len(images)
        ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
        compact = self.cfg.compact_encoded_views or (v > 32)
        store_dev = torch.device("cpu") if v > 32 else dev
        image_names = [images.get_meta(i).name if hasattr(images, "get_meta") else images.items[i].name for i in range(v)]

        profile = compute_auto_profile(dev, cfg=self.cfg, num_views=v, width=images.width, height=images.height)
        configure_torch_backends(profile)

        # Stage 1: zero-CNN feature extraction & F-verified visual graph (with resume)
        feats: list[ViewFeatures] | None = None
        edges: dict[tuple[int, int], _PairEdge] | None = None
        dt_s1 = 0.0
        s1_peak_mb = 0.0
        stage1_ckpt = (ckpt_root / "stage1_sensory" / "state.pt") if ckpt_root is not None else None
        if self.cfg.resume and stage1_ckpt is not None and stage1_ckpt.is_file():
            try:
                s1 = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
                if s1.get("num_views") == v and s1.get("resolution") == [images.width, images.height] and s1.get("image_names") == image_names:
                    raw_f, raw_e = s1.pop("features"), s1.pop("edges")
                    del s1
                    feats = deserialize_view_features(raw_f, dev=dev, compact=compact, consume=True)
                    del raw_f
                    edges = _deserialize_edges(raw_e, store_dev=store_dev, consume=True)
                    del raw_e
                    gc.collect()
                    _trim_linux_heap()
                    print(f"[Stage 1/3 Features] resumed from {stage1_ckpt.name} ({v} views | {len(edges)} pairs)", flush=True)
                else:
                    del s1
            except Exception as exc:
                print(f"[Stage 1/3 Resume Warning] failed to load {stage1_ckpt.name}: {exc!r} (re-extracting)", flush=True)
                feats = edges = None

        if feats is None or edges is None:
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            t_s1 = perf_counter()
            # Hard-requirement native full-res: max_side=0 preserves exact native pixels (zero downscaling!)
            feats = extract_view_features(images, max_keypoints=self.cfg.rootsift_max_kpts, max_side=0, device=dev)
            if v >= 256 and hasattr(images, "clear_ram_cache"):
                images.clear_ram_cache()
                gc.collect()
            edges = self._build_sparse_edges(images, feats, profile=profile)
            dt_s1 = perf_counter() - t_s1
            s1_peak_mb = (
                round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 1)
                if dev.type == "cuda"
                else 0.0
            )
            n_kpts_avg = sum(int(vf.kpts_xy.size(0)) for vf in feats) // max(1, v)
            vram_s1_str = f" | vram={s1_peak_mb:.0f} MB" if dev.type == "cuda" else ""
            print(f"[Stage 1/3 RootSIFT+BoW] {v} views | avg {n_kpts_avg} kpts | matched {len(edges)} F-pairs ({dt_s1:.1f}s{vram_s1_str})", flush=True)
            if self.cfg.resume and stage1_ckpt is not None:
                _atomic_torch_save(
                    {
                        "num_views": v,
                        "resolution": [images.width, images.height],
                        "image_names": image_names,
                        "features": serialize_view_features(feats),
                        "edges": _serialize_edges(edges),
                    },
                    stage1_ckpt,
                )

        if v >= 256 and hasattr(images, "clear_ram_cache"):
            images.clear_ram_cache()
            gc.collect()

        # Partition view graph into W >= 1 worlds (single world is W=1 special case)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
        t_s2 = perf_counter()

        # v3.0 default: CCR-SfM (Cheirality-Convex Joint Ray-Consensus Global SfM)
        if getattr(self.cfg, "sfm_mode", "ccr") == "ccr" and v >= 4 and len(edges) >= 3:
            try:
                res = align_global_ccr(
                    self,
                    images,
                    feats,
                    edges,
                    dev=dev,
                    store_dev=store_dev,
                    spatial_loop_expand=(v >= 48),
                )
                min_admit_ccr = max(3, int(0.45 * v))
                if len(res["admitted_views"]) >= min_admit_ccr and res["ba_reproj_px"] < max(4.0, 0.008 * float(max(images.width, images.height))):
                    field = self._build_seed_field(
                        images,
                        res["track_bank"],
                        res["poses_w2c"],
                        res["admitted_views"],
                        ext=res["ext"],
                        calibrated_focal=res["calibrated_focal_px"],
                        k1=res["calibrated_k1"],
                        k2=res["calibrated_k2"],
                        dev=dev,
                        field_builder=field_builder,
                    )
                    dt_s2 = perf_counter() - t_s2
                    s2_peak_mb = (
                        round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 1)
                        if dev.type == "cuda"
                        else 0.0
                    )
                    report = AlignmentReport(
                        admitted_views=res["admitted_views"],
                        rejected_views=res["rejected_views"],
                        reserve_events=res["reserve_events"],
                        loop_closures=res["loop_closures"],
                        num_tracks=len(res["track_bank"]),
                        seed_pair=res["seed_pair"],
                        sensory_stats={"avg_kpts": float(sum(vf.kpts_xy.size(0) for vf in feats)) / max(1.0, float(v)), "num_edges": float(len(edges))},
                        per_view_status=res["per_view_status"],
                        ba_median_reproj_norm=round(res["ba_reproj"], 5),
                        num_local_worlds=1,
                        ba_median_reproj_px=round(res["ba_reproj_px"], 3),
                        stage1_seconds=round(dt_s1, 2),
                        stage2_seconds=round(dt_s2, 2),
                        calibrated_focal_px=round(res["calibrated_focal_px"], 2),
                        focal_sweep_px=round(res["focal_sweep_px"], 2),
                        calibrated_k1=round(res["calibrated_k1"], 6),
                        calibrated_k2=round(res["calibrated_k2"], 6),
                        stage1_peak_vram_mb=s1_peak_mb,
                        stage2_peak_vram_mb=s2_peak_mb,
                    )
                    return field, res["cal"], report
                print(
                    f"[Stage 2/3 CCR Fallback] admitted {len(res['admitted_views'])}/{v} "
                    f"(reproj={res['ba_reproj_px']:.2f}px); falling back to incremental WorldGraph",
                    flush=True,
                )
            except Exception as exc:
                print(f"[Stage 2/3 CCR Fallback] {exc!r}; falling back to incremental WorldGraph", flush=True)

        world_subsets = partition_view_graph_into_worlds(v, edges, world_size=self.cfg.local_world_size, overlap=self.cfg.local_world_overlap)

        if len(world_subsets) == 1:
            res = self._align_local_world(images, feats, edges, world_subsets[0], is_final_world=True)
            # Auto multi-world recovery if a single-world pass stalled at a low-parallax / corridor turn
            if len(res["rejected_views"]) >= max(12, int(0.15 * v)) and v >= 40:
                auto_ws = max(32, min(64, v // 3))
                auto_ov = max(12, auto_ws // 4)
                auto_subsets = partition_view_graph_into_worlds(v, edges, world_size=auto_ws, overlap=auto_ov)
                if len(auto_subsets) >= 2:
                    print(
                        f"[Stage 2/3 AutoMultiWorld] single-world admitted {len(res['admitted_views'])}/{v} "
                        f"({len(res['rejected_views'])} rejected); retrying with {len(auto_subsets)} local worlds "
                        f"(world_size={auto_ws}, overlap={auto_ov})",
                        flush=True,
                    )
                    mw_field, mw_cal, mw_report = self._stitch_multi_world(
                        images,
                        feats,
                        edges,
                        auto_subsets,
                        ckpt_root=ckpt_root,
                        stage1_ckpt=stage1_ckpt,
                        compact=compact,
                        store_dev=store_dev,
                        dev=dev,
                        dt_s1=dt_s1,
                        t_s2=t_s2,
                        s1_peak_mb=s1_peak_mb,
                        field_builder=field_builder,
                    )
                    if len(mw_report.admitted_views) > len(res["admitted_views"]) and mw_report.ba_median_reproj_px < 2.5:
                        return mw_field, mw_cal, mw_report
            field = self._build_seed_field(
                images,
                res["track_bank"],
                res["poses_w2c"],
                res["admitted_views"],
                ext=res["ext"],
                calibrated_focal=res["calibrated_focal_px"],
                k1=res["calibrated_k1"],
                k2=res["calibrated_k2"],
                dev=dev,
                field_builder=field_builder,
            )
            dt_s2 = perf_counter() - t_s2
            s2_peak_mb = (
                round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 1)
                if dev.type == "cuda"
                else 0.0
            )
            report = AlignmentReport(
                admitted_views=res["admitted_views"],
                rejected_views=res["rejected_views"],
                reserve_events=res["reserve_events"],
                loop_closures=res["loop_closures"],
                num_tracks=len(res["track_bank"]),
                seed_pair=res["seed_pair"],
                sensory_stats={"avg_kpts": float(sum(vf.kpts_xy.size(0) for vf in feats)) / max(1.0, float(v)), "num_edges": float(len(edges))},
                per_view_status=res["per_view_status"],
                ba_median_reproj_norm=round(res["ba_reproj"], 5),
                num_local_worlds=1,
                ba_median_reproj_px=round(res["ba_reproj_px"], 3),
                stage1_seconds=round(dt_s1, 2),
                stage2_seconds=round(dt_s2, 2),
                calibrated_focal_px=round(res["calibrated_focal_px"], 2),
                focal_sweep_px=round(res["focal_sweep_px"], 2),
                calibrated_k1=round(res["calibrated_k1"], 6),
                calibrated_k2=round(res["calibrated_k2"], 6),
                stage1_peak_vram_mb=s1_peak_mb,
                stage2_peak_vram_mb=s2_peak_mb,
            )
            return field, res["cal"], report

        return self._stitch_multi_world(
            images,
            feats,
            edges,
            world_subsets,
            ckpt_root=ckpt_root,
            stage1_ckpt=stage1_ckpt,
            compact=compact,
            store_dev=store_dev,
            dev=dev,
            dt_s1=dt_s1,
            t_s2=t_s2,
            s1_peak_mb=s1_peak_mb,
            field_builder=field_builder,
        )
