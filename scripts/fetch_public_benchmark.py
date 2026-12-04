"""Download & extract public Mip-NeRF 360 benchmark datasets strictly image-only (zero COLMAP/pose leakage)."""
import argparse
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

_V2_URL = "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
_EXTRA_URL = "https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip"

SCENE_ARCHIVE_URLS: dict[str, str] = {
    "garden": _V2_URL,
    "bicycle": _V2_URL,
    "bonsai": _V2_URL,
    "counter": _V2_URL,
    "kitchen": _V2_URL,
    "room": _V2_URL,
    "stump": _V2_URL,
    "flowers": _EXTRA_URL,
    "treehill": _EXTRA_URL,
}


def dataset_tar_name(scene: str, img_subdir: str = "images") -> str:
    clean_scene = scene.strip().lower()
    if img_subdir == "images":
        return f"mipnerf360_{clean_scene}.tar"
    return f"mipnerf360_{clean_scene}_{img_subdir}.tar"


def _match_strict_image_member(member_name: str, scene: str, img_subdir: str) -> str | None:
    """Return bare image filename iff member sits strictly at [.../]scene/img_subdir/<img> with zero COLMAP/sparse/dotfiles."""
    norm = member_name.replace("\\", "/").lstrip("/")
    if not norm or norm.endswith("/"):
        return None
    parts = PurePosixPath(norm).parts
    if len(parts) < 3:
        return None
    lower_parts = [p.lower() for p in parts]
    if "__macosx" in lower_parts or "sparse" in lower_parts:
        return None
    fname = parts[-1]
    if fname.startswith(".") or Path(fname).suffix.lower() not in IMAGE_EXTS:
        return None
    if parts[-3] == scene and parts[-2] == img_subdir:
        return fname
    return None


def extract_strict_images_from_zip(
    zip_path: Path | str,
    scenes: list[str],
    *,
    img_subdir: str = "images",
    out_datasets_dir: Path | str,
) -> dict[str, tuple[Path, int]]:
    """Stream strictly filtered image files from a benchmark zip into per-scene uncompressed .tar files."""
    z_path = Path(zip_path)
    out_dir = Path(out_datasets_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    req_scenes = [s.strip().lower() for s in scenes if s.strip()]
    results: dict[str, tuple[Path, int]] = {}

    with zipfile.ZipFile(z_path, "r") as zf:
        infos = sorted(zf.infolist(), key=lambda info: info.filename)
        for sc in req_scenes:
            matched: list[tuple[zipfile.ZipInfo, str]] = []
            seen_names: set[str] = set()
            for info in infos:
                if info.is_dir():
                    continue
                fname = _match_strict_image_member(info.filename, sc, img_subdir)
                if fname is not None and fname not in seen_names:
                    seen_names.add(fname)
                    matched.append((info, fname))

            if not matched:
                continue

            tar_path = out_dir / dataset_tar_name(sc, img_subdir)
            tmp_tar = tar_path.with_name(tar_path.name + ".tmp")
            if tmp_tar.exists():
                tmp_tar.unlink()

            with tarfile.open(tmp_tar, "w") as tf:
                for info, fname in matched:
                    ti = tarfile.TarInfo(name=fname)
                    ti.size = info.file_size
                    ti.mtime = 0
                    ti.mode = 0o644
                    with zf.open(info, "r") as src_f:
                        tf.addfile(ti, src_f)

            os.replace(tmp_tar, tar_path)
            size_mb = tar_path.stat().st_size / (1024.0 * 1024.0)
            print(
                f"[fetch_benchmark] {sc}/{img_subdir}: {len(matched)} images -> {tar_path.name} "
                f"({size_mb:.1f} MB, 0 non-image/COLMAP files extracted)",
                flush=True,
            )
            results[sc] = (tar_path, len(matched))

    return results


def unpack_image_tar(tar_path: Path | str, dest_dir: Path | str) -> int:
    """Safely extract strictly image entries from tar_path into flat dest_dir."""
    dst = Path(dest_dir)
    dst.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            fname = Path(m.name).name
            if fname.startswith(".") or Path(fname).suffix.lower() not in IMAGE_EXTS:
                continue
            src = tf.extractfile(m)
            if src is None:
                continue
            with src, open(dst / fname, "wb") as fout:
                shutil.copyfileobj(src, fout)
            count += 1
    return count


def _download_with_progress(url: str, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_name(dst_path.name + ".tmp")
    last_pct = {"val": -10}

    def _hook(blocks: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        pct = int((blocks * block_size * 100) // total_size)
        if pct >= last_pct["val"] + 10:
            last_pct["val"] = pct
            mb_done = (blocks * block_size) / (1024.0 * 1024.0)
            mb_tot = total_size / (1024.0 * 1024.0)
            print(f"[fetch_benchmark] Downloading {dst_path.name}: {min(100, pct)}% ({mb_done:.0f}/{mb_tot:.0f} MB)", flush=True)

    try:
        urllib.request.urlretrieve(url, tmp, reporthook=_hook)
        os.replace(tmp, dst_path)
    finally:
        if tmp.exists():
            tmp.unlink()


def fetch_and_prepare_benchmarks(
    scenes: list[str],
    *,
    img_subdir: str = "images",
    out_datasets_dir: Path | str,
    zip_path: Path | str | None = None,
    extract_scene: str | None = None,
    extract_dir: Path | str | None = None,
    keep_zip: bool = False,
) -> dict[str, Path]:
    out_dir = Path(out_datasets_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_scenes = []
    for raw in scenes:
        s = raw.strip().lower()
        if s:
            if s not in SCENE_ARCHIVE_URLS and zip_path is None:
                raise ValueError(f"Unknown Mip-NeRF 360 scene {s!r}; supported: {sorted(SCENE_ARCHIVE_URLS)}")
            if s not in clean_scenes:
                clean_scenes.append(s)

    cached_tars: dict[str, Path] = {}
    missing_scenes: list[str] = []
    for sc in clean_scenes:
        tp = out_dir / dataset_tar_name(sc, img_subdir)
        if tp.is_file() and tp.stat().st_size > 0:
            print(f"[fetch_benchmark] Reusing cached image-only tar: {tp}", flush=True)
            cached_tars[sc] = tp
        else:
            missing_scenes.append(sc)

    if missing_scenes:
        if zip_path is not None:
            res = extract_strict_images_from_zip(
                zip_path,
                missing_scenes,
                img_subdir=img_subdir,
                out_datasets_dir=out_dir,
            )
            for sc, (tp, _) in res.items():
                cached_tars[sc] = tp
        else:
            by_url: dict[str, list[str]] = {}
            for sc in missing_scenes:
                by_url.setdefault(SCENE_ARCHIVE_URLS[sc], []).append(sc)
            with tempfile.TemporaryDirectory() as tmp_d:
                tmp_root = Path(tmp_d)
                for url, sc_list in by_url.items():
                    arc_name = Path(PurePosixPath(url).name).name
                    dl_zip = (out_dir / arc_name) if keep_zip else (tmp_root / arc_name)
                    if not dl_zip.is_file():
                        _download_with_progress(url, dl_zip)
                    res = extract_strict_images_from_zip(
                        dl_zip,
                        sc_list,
                        img_subdir=img_subdir,
                        out_datasets_dir=out_dir,
                    )
                    for sc, (tp, _) in res.items():
                        cached_tars[sc] = tp
                    if not keep_zip and dl_zip.exists():
                        dl_zip.unlink()

    missing_after = [sc for sc in clean_scenes if sc not in cached_tars]
    if missing_after:
        raise RuntimeError(f"Failed to locate image subdir '{img_subdir}' for scenes: {missing_after}")

    if extract_scene and extract_dir is not None:
        es = extract_scene.strip().lower()
        if es not in cached_tars:
            raise ValueError(f"extract-scene {es!r} not in prepared scenes: {list(cached_tars)}")
        n_ext = unpack_image_tar(cached_tars[es], extract_dir)
        print(f"[fetch_benchmark] Extracted {n_ext} images for '{es}' -> {extract_dir}", flush=True)

    return cached_tars


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Fetch Mip-NeRF 360 public benchmark images strictly without COLMAP/poses"
    )
    p.add_argument("--scenes", default="garden", help="Comma-separated scenes, e.g. garden,bicycle")
    p.add_argument(
        "--img-subdir",
        default="images",
        choices=("images", "images_2", "images_4", "images_8"),
        help="Image folder inside each scene ('images' preserves full resolution & EXIF)",
    )
    p.add_argument("--out-datasets-dir", required=True, help="Directory to cache image-only .tar archives")
    p.add_argument("--extract-scene", default=None, help="Optional scene name to extract right away")
    p.add_argument("--extract-dir", default=None, help="Destination directory for --extract-scene")
    p.add_argument("--zip-path", default=None, help="Optional pre-downloaded zip archive path")
    p.add_argument("--keep-zip", action="store_true", help="Keep downloaded raw zip archive (default deletes it)")
    args = p.parse_args(argv)

    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]
    fetch_and_prepare_benchmarks(
        scenes,
        img_subdir=args.img_subdir,
        out_datasets_dir=args.out_datasets_dir,
        zip_path=args.zip_path,
        extract_scene=args.extract_scene,
        extract_dir=args.extract_dir,
        keep_zip=bool(args.keep_zip),
    )


if __name__ == "__main__":
    main()
