"""Modular test runner for `python -m jstp_3dgs verify [--fast] [--device cpu|cuda] [--only ...]`."""
import torch

from . import (
    test_aruco_calib,
    test_cli_eval_viewer,
    test_core_geometry,
    test_field_ply,
    test_lod_export,
    test_mesh,
    test_photogrammetry_mvs,
    test_sfm,
    test_train_blocks,
)


def run_all_invariants(*, fast: bool = False, device: str = "cpu", only: str | None = None) -> None:
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for verify but torch.cuda.is_available() is False")
        dev = torch.device("cuda")
    elif device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device("cpu")

    suites = [
        *test_core_geometry.TESTS,
        *test_aruco_calib.TESTS,
        *test_sfm.TESTS,
        *test_field_ply.TESTS,
        *test_photogrammetry_mvs.TESTS,
        *test_train_blocks.TESTS,
        *test_lod_export.TESTS,
        *test_mesh.TESTS,
        *test_cli_eval_viewer.TESTS,
    ]
    filters = [s.strip().lower() for s in only.split(",") if s.strip()] if only else []

    selected = []
    for name, fn, is_fast in suites:
        if filters:
            if any(f in name.lower() for f in filters):
                selected.append((name, fn))
        elif (not fast) or is_fast:
            selected.append((name, fn))

    for name, fn in selected:
        fn(dev)
        print(f"PASS {name}", flush=True)

    tag = "FAST " if (fast and not filters) else ""
    print(f"ALL {len(selected)}/{len(selected)} {tag}INVARIANTS PASSED ON {dev.type.upper()}.", flush=True)
