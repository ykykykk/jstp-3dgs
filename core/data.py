"""Strict image-only ingestion with EXIF focal extraction, pyramids, and bounded-RAM LRU streaming."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import random
import sys
import threading

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import Tensor
from torch.nn import functional as F


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(frozen=True)
class ImageMeta:
    index: int
    name: str
    path: str
    fx_init: float
    fy_init: float
    cx: float
    cy: float
    focal_source: str
    exif_timestamp: str = ""

    def K(self, scale: float = 1.0, device: torch.device | None = None) -> Tensor:
        fx = self.fx_init * scale
        fy = self.fy_init * scale
        cx = self.cx * scale
        cy = self.cy * scale
        return torch.tensor(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=device,
        )


@dataclass(frozen=True)
class ImageItem:
    index: int
    name: str
    path: str
    rgb: Tensor          # [H, W, 3] float32 in [0, 1]
    rgb_half: Tensor     # [H//2, W//2, 3]
    rgb_quarter: Tensor  # [H//4, W//4, 3]
    fx_init: float
    fy_init: float
    cx: float
    cy: float
    focal_source: str
    exif_timestamp: str = ""

    def K(self, scale: float = 1.0, device: torch.device | None = None) -> Tensor:
        fx = self.fx_init * scale
        fy = self.fy_init * scale
        cx = self.cx * scale
        cy = self.cy * scale
        return torch.tensor(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=device,
        )


def build_radial_undistort_grid(
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    k1: float,
    k2: float,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Build [1, H, W, 2] grid_sample warp remapping a Brown-Conrady (k1, k2) distorted photo to pinhole K."""
    w_i, h_i = int(width), int(height)
    xs = torch.arange(w_i, device=device, dtype=torch.float32) + 0.5
    ys = torch.arange(h_i, device=device, dtype=torch.float32) + 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    xu = (xx - float(cx)) / max(1e-6, float(fx))
    yu = (yy - float(cy)) / max(1e-6, float(fy))
    r2 = xu * xu + yu * yu
    radial = 1.0 + float(k1) * r2 + float(k2) * (r2 * r2)
    ud = xu * radial * float(fx) + float(cx)
    vd = yu * radial * float(fy) + float(cy)
    gx = 2.0 * (ud / float(w_i)) - 1.0
    gy = 2.0 * (vd / float(h_i)) - 1.0
    return torch.stack((gx, gy), dim=-1).unsqueeze(0).contiguous()


def undistort_rgb_hwc(rgb: Tensor, grid: Tensor) -> Tensor:
    """Apply precomputed [1, H, W, 2] radial undistortion grid to [H, W, 3] float32 RGB in [0, 1]."""
    g = grid if grid.device == rgb.device else grid.to(rgb.device)
    bchw = rgb.permute(2, 0, 1).unsqueeze(0)
    out = F.grid_sample(bchw, g, mode="bilinear", padding_mode="border", align_corners=False)
    return out.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).contiguous()


def _downsample_hwc(rgb: Tensor, target_h: int, target_w: int) -> Tensor:
    t = rgb.permute(2, 0, 1).unsqueeze(0)
    out = F.interpolate(t, size=(max(8, target_h), max(8, target_w)), mode="area")
    return out.squeeze(0).permute(1, 2, 0).contiguous()


def compute_radial_valid_mask(
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    k1: float,
    k2: float,
    *,
    out_w: int = 0,
    out_h: int = 0,
    crop_box: tuple[int, int, int, int] | None = None,
    margin_px: float = 1.5,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Boolean [H_out, W_out] mask where radially undistorted pixels sample strictly inside raw image bounds."""
    if crop_box is not None:
        x0, y0, cw, ch = int(crop_box[0]), int(crop_box[1]), int(crop_box[2]), int(crop_box[3])
        xs = torch.arange(x0, x0 + cw, device=device, dtype=torch.float32) + 0.5
        ys = torch.arange(y0, y0 + ch, device=device, dtype=torch.float32) + 0.5
    else:
        tw = int(out_w) if int(out_w) > 0 else int(width)
        th = int(out_h) if int(out_h) > 0 else int(height)
        xs = (torch.arange(tw, device=device, dtype=torch.float32) + 0.5) * (float(width) / float(max(1, tw)))
        ys = (torch.arange(th, device=device, dtype=torch.float32) + 0.5) * (float(height) / float(max(1, th)))
    xu = (xs - float(cx)) / max(1e-6, float(fx))
    yu = (ys - float(cy)) / max(1e-6, float(fy))
    r2 = (xu * xu).unsqueeze(0) + (yu * yu).unsqueeze(1)
    radial = 1.0 + float(k1) * r2 + float(k2) * (r2 * r2)
    ud = xu.unsqueeze(0) * radial * float(fx) + float(cx)
    vd = yu.unsqueeze(1) * radial * float(fy) + float(cy)
    m = float(margin_px)
    return (ud >= m) & (ud <= float(width) - m) & (vd >= m) & (vd <= float(height) - m)


@dataclass
class ImageSet:
    items: list[ImageItem]
    width: int
    height: int
    device: torch.device
    _undistort_params: tuple[float, float, float, float, float, float] | None = None
    _valid_mask_cache: dict[tuple[int, int], Tensor | None] | None = None

    def __len__(self) -> int:
        return len(self.items)

    @property
    def half_w(self) -> int:
        return int(self.items[0].rgb_half.size(1)) if self.items else max(16, self.width // 2)

    @property
    def half_h(self) -> int:
        return int(self.items[0].rgb_half.size(0)) if self.items else max(16, self.height // 2)

    @property
    def q_w(self) -> int:
        return int(self.items[0].rgb_quarter.size(1)) if self.items else max(16, self.width // 4)

    @property
    def q_h(self) -> int:
        return int(self.items[0].rgb_quarter.size(0)) if self.items else max(16, self.height // 4)

    def get_meta(self, idx: int) -> ImageMeta:
        it = self.items[idx]
        return ImageMeta(
            index=it.index,
            name=it.name,
            path=it.path,
            fx_init=it.fx_init,
            fy_init=it.fy_init,
            cx=it.cx,
            cy=it.cy,
            focal_source=it.focal_source,
            exif_timestamp=it.exif_timestamp,
        )

    def get_rgb(self, idx: int, scale: str = "full", device: torch.device | None = None) -> Tensor:
        it = self.items[idx]
        if scale == "full":
            t = it.rgb
        elif scale == "half":
            t = it.rgb_half
        elif scale == "quarter":
            t = it.rgb_quarter
        else:
            raise ValueError(f"Unknown image scale {scale!r}")
        dev = self.device if device is None else device
        return t if t.device == dev else t.to(dev)

    def get_rgb_crop(
        self, idx: int, x0: int, y0: int, cw: int, ch: int, device: torch.device | None = None
    ) -> Tensor:
        """Return exact 1:1 native-pixel sub-window [ch, cw, 3] float32 in [0, 1] (zero downscaling)."""
        dev = self.device if device is None else device
        sub = self.items[idx].rgb[y0 : y0 + ch, x0 : x0 + cw]
        return sub.contiguous() if sub.device == dev else sub.to(dev).contiguous()

    def get_K(self, idx: int, scale: str = "full", device: torch.device | None = None) -> Tensor:
        dev = self.device if device is None else device
        if scale == "full":
            return self.items[idx].K(1.0, dev)
        img = self.get_rgb(idx, scale, dev)
        h_s, w_s, _ = img.shape
        K_full = self.items[idx].K(1.0, dev)
        sx = float(w_s) / float(self.width)
        sy = float(h_s) / float(self.height)
        return torch.diag(torch.tensor([sx, sy, 1.0], device=dev, dtype=torch.float32)) @ K_full

    def sample_rgb_batch(
        self, indices: list[int], scale: str = "full", device: torch.device | None = None
    ) -> Tensor:
        return torch.stack([self.get_rgb(i, scale, device) for i in indices], dim=0)

    def stacked_rgb(self) -> Tensor:
        return torch.stack([it.rgb for it in self.items], dim=0)

    def stacked_quarter(self) -> Tensor:
        return torch.stack([it.rgb_quarter for it in self.items], dim=0)

    @torch.no_grad()
    def get_valid_mask(
        self,
        out_w: int = 0,
        out_h: int = 0,
        *,
        crop_box: tuple[int, int, int, int] | None = None,
        device: torch.device | None = None,
    ) -> Tensor | None:
        """Return boolean [H, W] valid-pixel mask excluding extrapolated undistortion borders (None if 100% valid)."""
        if self._undistort_params is None:
            return None
        dev = self.device if device is None else device
        fx, fy, cx, cy, k1, k2 = self._undistort_params
        if crop_box is not None:
            m = compute_radial_valid_mask(
                self.width, self.height, fx, fy, cx, cy, k1, k2, crop_box=crop_box, device=dev
            )
            return None if bool(m.all().item()) else m
        tw = int(out_w) if int(out_w) > 0 else int(self.width)
        th = int(out_h) if int(out_h) > 0 else int(self.height)
        if self._valid_mask_cache is None:
            self._valid_mask_cache = {}
        key = (tw, th)
        if key not in self._valid_mask_cache:
            m_cpu = compute_radial_valid_mask(
                self.width, self.height, fx, fy, cx, cy, k1, k2, out_w=tw, out_h=th, device="cpu"
            )
            self._valid_mask_cache[key] = None if bool(m_cpu.all().item()) else m_cpu
        cached = self._valid_mask_cache[key]
        return None if cached is None else cached.to(dev)

    @torch.no_grad()
    def set_radial_undistort(self, fx: float, fy: float, cx: float, cy: float, k1: float, k2: float) -> bool:
        """Undistort all in-memory images & pyramids to pinhole K when |k1|+|k2| > 1e-6."""
        if abs(float(k1)) + abs(float(k2)) <= 1e-6 or not self.items:
            self._undistort_params = None
            self._valid_mask_cache = {}
            return False
        self._undistort_params = (float(fx), float(fy), float(cx), float(cy), float(k1), float(k2))
        self._valid_mask_cache = {}
        grid = build_radial_undistort_grid(self.width, self.height, fx, fy, cx, cy, k1, k2, device=self.device)
        hw, hh = max(16, self.width // 2), max(16, self.height // 2)
        qw, qh = max(16, self.width // 4), max(16, self.height // 4)
        new_items: list[ImageItem] = []
        for it in self.items:
            u_full = undistort_rgb_hwc(it.rgb.to(self.device), grid)
            u_half = _downsample_hwc(u_full, hh, hw)
            u_q = _downsample_hwc(u_half, qh, qw)
            new_items.append(
                ImageItem(
                    index=it.index,
                    name=it.name,
                    path=it.path,
                    rgb=u_full.to(it.rgb.device),
                    rgb_half=u_half.to(it.rgb_half.device),
                    rgb_quarter=u_q.to(it.rgb_quarter.device),
                    fx_init=it.fx_init,
                    fy_init=it.fy_init,
                    cx=it.cx,
                    cy=it.cy,
                    focal_source=it.focal_source,
                    exif_timestamp=it.exif_timestamp,
                )
            )
        self.items = new_items
        return True

    def to(self, device: torch.device) -> "ImageSet":
        moved = [
            ImageItem(
                index=it.index,
                name=it.name,
                path=it.path,
                rgb=it.rgb.to(device),
                rgb_half=it.rgb_half.to(device),
                rgb_quarter=it.rgb_quarter.to(device),
                fx_init=it.fx_init,
                fy_init=it.fy_init,
                cx=it.cx,
                cy=it.cy,
                focal_source=it.focal_source,
                exif_timestamp=it.exif_timestamp,
            )
            for it in self.items
        ]
        return ImageSet(items=moved, width=self.width, height=self.height, device=device)


class _LazyImageProxy:
    """Drop-in lazy item proxy exposing the exact same attributes/methods as ImageItem without pinning VRAM."""

    def __init__(self, store: "StreamingImageStore", meta: ImageMeta):
        self._store = store
        self.index = meta.index
        self.name = meta.name
        self.path = meta.path
        self.fx_init = meta.fx_init
        self.fy_init = meta.fy_init
        self.cx = meta.cx
        self.cy = meta.cy
        self.focal_source = meta.focal_source
        self.exif_timestamp = meta.exif_timestamp

    @property
    def rgb(self) -> Tensor:
        return self._store.get_rgb(self.index, "full", self._store.device)

    @property
    def rgb_half(self) -> Tensor:
        return self._store.get_rgb(self.index, "half", self._store.device)

    @property
    def rgb_quarter(self) -> Tensor:
        return self._store.get_rgb(self.index, "quarter", self._store.device)

    def K(self, scale: float = 1.0, device: torch.device | None = None) -> Tensor:
        dev = self._store.device if device is None else device
        return torch.tensor(
            [[self.fx_init * scale, 0.0, self.cx * scale], [0.0, self.fy_init * scale, self.cy * scale], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=dev,
        )


def _system_available_ram_mb() -> float | None:
    """Best-effort query of available host RAM (MB) to prevent zero-swap OOM kills."""
    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            avail_kb: int | None = None
            total_kb: int | None = None
            for ln in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("MemAvailable:"):
                    avail_kb = int(ln.split()[1])
                    break
                if ln.startswith("MemTotal:") and total_kb is None:
                    total_kb = int(ln.split()[1])
            chosen_kb = avail_kb if avail_kb is not None else total_kb
            if chosen_kb is not None and chosen_kb > 0:
                return float(chosen_kb) / 1024.0
        if sys.platform == "win32":
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                avail = ms.ullAvailPhys or ms.ullTotalPhys
                if avail > 0:
                    return float(avail) / (1024.0 * 1024.0)
    except Exception:
        return None
    return None


def _decode_resized_u8(path: str, width: int, height: int) -> Tensor:
    with Image.open(path) as raw_im:
        # Only use libjpeg DCT draft when caller explicitly requested >=2x downscale; NEVER on native full-res!
        if raw_im.format == "JPEG" and width > 0 and height > 0:
            draft_side = max(int(width), int(height)) * 2
            if min(raw_im.size) >= draft_side:
                try:
                    raw_im.draft("RGB", (draft_side, draft_side))
                except Exception:
                    pass
        im = ImageOps.exif_transpose(raw_im).convert("RGB")
        if width > 0 and height > 0 and im.size != (width, height):
            im = im.resize((width, height), Image.Resampling.LANCZOS)
        arr_u8 = np.array(im, dtype=np.uint8, copy=True)
    return torch.from_numpy(np.ascontiguousarray(arr_u8))


class StreamingImageStore:
    """Lazy, LRU-bounded image pyramid store scaling to 10,000+ high-res photos in O(1) GPU VRAM."""

    def __init__(
        self,
        metas: list[ImageMeta],
        *,
        width: int,
        height: int,
        device: torch.device = torch.device("cpu"),
        cache_ram_mb: int = 2048,
    ):
        self.metas = metas
        self.width = width
        self.height = height
        self.device = device
        self.half_w = max(16, width // 2)
        self.half_h = max(16, height // 2)
        self.q_w = max(16, width // 4)
        self.q_h = max(16, height // 4)
        eff_ram_mb = int(cache_ram_mb)
        avail_mb = _system_available_ram_mb()
        # For ultra-high-res native images (>=12MP, e.g. 45MP DJI), auto-size LRU cache up to 40% free RAM (max 24GB)
        if width * height >= 12_000_000 and eff_ram_mb <= 4096 and avail_mb is not None and avail_mb > 8192:
            eff_ram_mb = min(24576, max(eff_ram_mb, int(avail_mb * 0.40)))
        elif eff_ram_mb > 256 and avail_mb is not None and avail_mb > 0:
            safe_cap_mb = max(256, int(avail_mb * 0.35))
            if eff_ram_mb > safe_cap_mb:
                eff_ram_mb = safe_cap_mb
        self.max_cache_bytes = max(width * height * 3, eff_ram_mb * 1024 * 1024)
        self._lru_u8: OrderedDict[int, Tensor] = OrderedDict()
        self.cache_bytes = 0
        self.lru_hits = 0
        self.lru_misses = 0
        self._io_lock = threading.Lock()
        self._gpu_full_u8: Tensor | None = None
        self._gpu_half_f16: Tensor | None = None
        self._gpu_quarter_f16: Tensor | None = None
        self._undistort_grid_cpu: Tensor | None = None
        self._undistort_params: tuple[float, float, float, float, float, float] | None = None
        self._valid_mask_cache: dict[tuple[int, int], Tensor | None] = {}
        self._gpu_undist_lock = threading.Lock()
        self.items = [_LazyImageProxy(self, m) for m in metas]

    def __len__(self) -> int:
        return len(self.metas)

    def get_meta(self, idx: int) -> ImageMeta:
        return self.metas[idx]

    def _load_u8(self, idx: int) -> Tensor:
        with self._io_lock:
            cached = self._lru_u8.get(idx)
            if cached is not None:
                self._lru_u8.move_to_end(idx)
                self.lru_hits += 1
                return cached

        meta = self.metas[idx]
        t_u8 = _decode_resized_u8(meta.path, self.width, self.height)
        if self._undistort_params is not None or self._undistort_grid_cpu is not None:
            t_u8 = self._undistort_u8_fast(t_u8)
        entry_bytes = int(t_u8.numel() * t_u8.element_size())

        with self._io_lock:
            cached_again = self._lru_u8.get(idx)
            if cached_again is not None:
                self._lru_u8.move_to_end(idx)
                self.lru_hits += 1
                return cached_again
            self.lru_misses += 1
            while self._lru_u8 and (self.cache_bytes + entry_bytes > self.max_cache_bytes):
                _, ev = self._lru_u8.popitem(last=False)
                self.cache_bytes -= int(ev.numel() * ev.element_size())
            self._lru_u8[idx] = t_u8
            self.cache_bytes += entry_bytes
            return t_u8

    def prefetch_indices(self, indices: list[int], max_workers: int = 8) -> None:
        if self._gpu_full_u8 is not None or not indices:
            return
        with self._io_lock:
            missing = [i for i in dict.fromkeys(indices) if i not in self._lru_u8]
        if not missing:
            return
        if len(missing) == 1 or max_workers <= 1:
            for idx in missing:
                self._load_u8(idx)
            return
        with ThreadPoolExecutor(max_workers=min(max_workers, len(missing))) as ex:
            list(ex.map(self._load_u8, missing))

    @torch.no_grad()
    def warm_gpu_cache(self, max_vram_mb: int, *, io_workers: int = 8) -> dict:
        if self.device.type != "cuda" or max_vram_mb <= 0 or not self.metas:
            return {"cached_on_gpu": False, "reason": "cpu_or_disabled", "bytes_mb": 0.0}
        n = len(self.metas)
        full_bytes = n * self.height * self.width * 3
        half_bytes = n * self.half_h * self.half_w * 3 * 2
        q_bytes = n * self.q_h * self.q_w * 3 * 2
        total_bytes = full_bytes + half_bytes + q_bytes
        bytes_mb = round(float(total_bytes) / (1024.0 * 1024.0), 2)
        if total_bytes > int(max_vram_mb) * 1024 * 1024:
            return {"cached_on_gpu": False, "reason": "exceeds_budget", "bytes_mb": bytes_mb}

        try:
            paths = [m.path for m in self.metas]
            workers = max(1, min(int(io_workers), n))
            with ThreadPoolExecutor(max_workers=workers) as ex:
                frames = list(ex.map(lambda p: _decode_resized_u8(p, self.width, self.height), paths))
            cpu_full = torch.stack(frames, dim=0)  # [N, H, W, 3] uint8
            del frames

            gpu_full = cpu_full.to(self.device)
            del cpu_full
            gpu_half = torch.empty((n, self.half_h, self.half_w, 3), device=self.device, dtype=torch.float16)
            gpu_quarter = torch.empty((n, self.q_h, self.q_w, 3), device=self.device, dtype=torch.float16)
            for s0 in range(0, n, 32):
                s1 = min(n, s0 + 32)
                f_bchw = (gpu_full[s0:s1].permute(0, 3, 1, 2).float()) / 255.0
                h_bchw = F.interpolate(f_bchw, size=(self.half_h, self.half_w), mode="area")
                q_bchw = F.interpolate(h_bchw, size=(self.q_h, self.q_w), mode="area")
                gpu_half[s0:s1] = h_bchw.permute(0, 2, 3, 1).to(torch.float16)
                gpu_quarter[s0:s1] = q_bchw.permute(0, 2, 3, 1).to(torch.float16)

            self._gpu_full_u8 = gpu_full
            self._gpu_half_f16 = gpu_half
            self._gpu_quarter_f16 = gpu_quarter
            return {"cached_on_gpu": True, "num_images": n, "bytes_mb": bytes_mb}
        except RuntimeError:
            self._gpu_full_u8 = None
            self._gpu_half_f16 = None
            self._gpu_quarter_f16 = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            return {"cached_on_gpu": False, "reason": "cuda_oom", "bytes_mb": bytes_mb}

    def clear_ram_cache(self) -> int:
        with self._io_lock:
            freed = int(self.cache_bytes)
            self._lru_u8.clear()
            self.cache_bytes = 0
        if freed > 0 and sys.platform.startswith("linux"):
            try:
                import ctypes

                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass
        return freed

    def warm_ram_cache(self, *, io_workers: int = 8) -> dict:
        budget_mb = round(float(self.max_cache_bytes) / (1024.0 * 1024.0), 1)
        if self._gpu_full_u8 is not None:
            return {"cached_in_ram": False, "reason": "already_on_gpu", "bytes_mb": 0.0, "budget_mb": budget_mb}
        n = len(self.metas)
        if not self.metas:
            return {"cached_in_ram": False, "reason": "empty", "bytes_mb": 0.0, "budget_mb": budget_mb}
        full_bytes = n * self.height * self.width * 3
        bytes_mb = round(float(full_bytes) / (1024.0 * 1024.0), 2)
        if full_bytes > self.max_cache_bytes:
            return {"cached_in_ram": False, "reason": "exceeds_ram_budget", "bytes_mb": bytes_mb, "budget_mb": budget_mb}

        paths = [m.path for m in self.metas]
        workers = max(1, min(int(io_workers), n))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            frames = list(ex.map(lambda p: _decode_resized_u8(p, self.width, self.height), paths))
        with self._io_lock:
            self._lru_u8.clear()
            tot_b = 0
            for idx, fr in enumerate(frames):
                self._lru_u8[idx] = fr
                tot_b += int(fr.numel() * fr.element_size())
            self.cache_bytes = tot_b
        return {"cached_in_ram": True, "num_images": n, "bytes_mb": round(float(tot_b) / (1024.0 * 1024.0), 2), "budget_mb": budget_mb}

    def get_rgb(self, idx: int, scale: str = "full", device: torch.device | None = None) -> Tensor:
        dev = self.device if device is None else device
        if self._gpu_full_u8 is not None:
            self.lru_hits += 1
            if scale == "full":
                t = self._gpu_full_u8[idx].float() / 255.0
            elif scale == "half":
                t = self._gpu_half_f16[idx].float()
            elif scale == "quarter":
                t = self._gpu_quarter_f16[idx].float()
            else:
                raise ValueError(f"Unknown image scale {scale!r}")
            return t if t.device == dev else t.to(dev)

        t_u8 = self._load_u8(idx)
        rgb = t_u8.to(device=dev, dtype=torch.float32) / 255.0
        if scale == "full":
            return rgb
        if scale == "half":
            return _downsample_hwc(rgb, self.half_h, self.half_w)
        if scale == "quarter":
            return _downsample_hwc(rgb, self.q_h, self.q_w)
        raise ValueError(f"Unknown image scale {scale!r}")

    def get_rgb_crop(
        self, idx: int, x0: int, y0: int, cw: int, ch: int, device: torch.device | None = None
    ) -> Tensor:
        """Return exact 1:1 native-pixel sub-window [ch, cw, 3] float32 in [0, 1] (zero downscaling, minimal PCIe)."""
        dev = self.device if device is None else device
        if self._gpu_full_u8 is not None:
            self.lru_hits += 1
            sub = self._gpu_full_u8[idx, y0 : y0 + ch, x0 : x0 + cw].float() / 255.0
            return sub.contiguous() if sub.device == dev else sub.to(dev).contiguous()
        t_u8 = self._load_u8(idx)
        crop_u8 = t_u8[y0 : y0 + ch, x0 : x0 + cw].contiguous()
        return crop_u8.to(device=dev, dtype=torch.float32) / 255.0

    def get_K(self, idx: int, scale: str = "full", device: torch.device | None = None) -> Tensor:
        dev = self.device if device is None else device
        K_full = self.metas[idx].K(1.0, dev)
        if scale == "full":
            return K_full
        if scale == "half":
            w_s, h_s = self.half_w, self.half_h
        elif scale == "quarter":
            w_s, h_s = self.q_w, self.q_h
        else:
            raise ValueError(f"Unknown image scale {scale!r}")
        sx = float(w_s) / float(self.width)
        sy = float(h_s) / float(self.height)
        return torch.diag(torch.tensor([sx, sy, 1.0], device=dev, dtype=torch.float32)) @ K_full

    def sample_rgb_batch(
        self, indices: list[int], scale: str = "full", device: torch.device | None = None
    ) -> Tensor:
        dev = self.device if device is None else device
        if not indices:
            if scale == "full":
                h, w = self.height, self.width
            elif scale == "half":
                h, w = self.half_h, self.half_w
            elif scale == "quarter":
                h, w = self.q_h, self.q_w
            else:
                raise ValueError(f"Unknown image scale {scale!r}")
            return torch.zeros((0, h, w, 3), device=dev, dtype=torch.float32)

        if self._gpu_full_u8 is not None:
            self.lru_hits += len(indices)
            idx_t = torch.as_tensor(indices, device=self._gpu_full_u8.device, dtype=torch.long)
            if scale == "full":
                batch = self._gpu_full_u8[idx_t].float() / 255.0
            elif scale == "half":
                batch = self._gpu_half_f16[idx_t].float()
            elif scale == "quarter":
                batch = self._gpu_quarter_f16[idx_t].float()
            else:
                raise ValueError(f"Unknown image scale {scale!r}")
            return batch if batch.device == dev else batch.to(dev)

        if len(indices) > 1:
            self.prefetch_indices(indices, max_workers=8)
        return torch.stack([self.get_rgb(i, scale, dev) for i in indices], dim=0)

    def stacked_rgb(self) -> Tensor:
        return torch.stack([self.get_rgb(i, "full", self.device) for i in range(len(self))], dim=0)

    def stacked_quarter(self) -> Tensor:
        return torch.stack([self.get_rgb(i, "quarter", self.device) for i in range(len(self))], dim=0)

    def to(self, device: torch.device) -> "StreamingImageStore":
        if device != self.device and self._gpu_full_u8 is not None:
            if device.type == "cuda":
                self._gpu_full_u8 = self._gpu_full_u8.to(device)
                self._gpu_half_f16 = self._gpu_half_f16.to(device)
                self._gpu_quarter_f16 = self._gpu_quarter_f16.to(device)
            else:
                self._gpu_full_u8 = None
                self._gpu_half_f16 = None
                self._gpu_quarter_f16 = None
        self.device = device
        return self

    @torch.no_grad()
    def _undistort_u8_fast(self, t_u8: Tensor) -> Tensor:
        """Apply radial undistortion to a uint8 [H, W, 3] frame using strip-chunked GPU warp when on CUDA."""
        if self._undistort_params is not None and self.device.type == "cuda":
            fx, fy, cx, cy, k1, k2 = self._undistort_params
            h_i, w_i = int(t_u8.size(0)), int(t_u8.size(1))
            # Strip-chunked GPU grid_sample keeps peak VRAM < 250 MB even on 45MP (8192x5460) frames (~20ms/img)
            strip_h = max(256, min(h_i, int(12_000_000 // max(1, w_i))))
            out_cpu = torch.empty_like(t_u8)
            with self._gpu_undist_lock:
                src_g = t_u8.to(self.device, non_blocking=False).permute(2, 0, 1).unsqueeze(0).float().mul_(1.0 / 255.0)
                xs = torch.arange(w_i, device=self.device, dtype=torch.float32) + 0.5
                xu_row = (xs - float(cx)) / max(1e-6, float(fx))
                xu2_row = xu_row * xu_row
                for y0 in range(0, h_i, strip_h):
                    y1 = min(h_i, y0 + strip_h)
                    ys = torch.arange(y0, y1, device=self.device, dtype=torch.float32) + 0.5
                    yu = (ys - float(cy)) / max(1e-6, float(fy))
                    r2 = xu2_row.unsqueeze(0) + (yu * yu).unsqueeze(1)
                    radial = 1.0 + float(k1) * r2 + float(k2) * (r2 * r2)
                    ud = xu_row.unsqueeze(0) * radial * float(fx) + float(cx)
                    vd = yu.unsqueeze(1) * radial * float(fy) + float(cy)
                    gx = 2.0 * (ud / float(w_i)) - 1.0
                    gy = 2.0 * (vd / float(h_i)) - 1.0
                    grid = torch.stack((gx, gy), dim=-1).unsqueeze(0)
                    warped = F.grid_sample(src_g, grid, mode="bilinear", padding_mode="border", align_corners=False)
                    strip_u8 = (warped.squeeze(0).permute(1, 2, 0).clamp_(0.0, 1.0) * 255.0).round_().to(torch.uint8)
                    out_cpu[y0:y1].copy_(strip_u8.cpu())
                    del ys, yu, r2, radial, ud, vd, gx, gy, grid, warped, strip_u8
                del src_g, xs, xu_row, xu2_row
            return out_cpu
        if self._undistort_grid_cpu is not None:
            rgb_u = undistort_rgb_hwc(t_u8.float() / 255.0, self._undistort_grid_cpu)
            return (rgb_u * 255.0).round().to(torch.uint8)
        return t_u8

    @torch.no_grad()
    def get_valid_mask(
        self,
        out_w: int = 0,
        out_h: int = 0,
        *,
        crop_box: tuple[int, int, int, int] | None = None,
        device: torch.device | None = None,
    ) -> Tensor | None:
        """Return boolean [H, W] valid-pixel mask excluding extrapolated undistortion borders (None if 100% valid)."""
        if self._undistort_params is None:
            return None
        dev = self.device if device is None else device
        fx, fy, cx, cy, k1, k2 = self._undistort_params
        if crop_box is not None:
            m = compute_radial_valid_mask(
                self.width, self.height, fx, fy, cx, cy, k1, k2, crop_box=crop_box, device=dev
            )
            return None if bool(m.all().item()) else m
        tw = int(out_w) if int(out_w) > 0 else int(self.width)
        th = int(out_h) if int(out_h) > 0 else int(self.height)
        key = (tw, th)
        if key not in self._valid_mask_cache:
            m_cpu = compute_radial_valid_mask(
                self.width, self.height, fx, fy, cx, cy, k1, k2, out_w=tw, out_h=th, device="cpu"
            )
            self._valid_mask_cache[key] = None if bool(m_cpu.all().item()) else m_cpu
        cached = self._valid_mask_cache[key]
        return None if cached is None else cached.to(dev)

    @torch.no_grad()
    def set_radial_undistort(self, fx: float, fy: float, cx: float, cy: float, k1: float, k2: float) -> bool:
        """Enable radial undistortion for all streamed/cached frames (warps resident GPU cache in-place)."""
        self._valid_mask_cache = {}
        if abs(float(k1)) + abs(float(k2)) <= 1e-6 or not self.metas:
            self._undistort_grid_cpu = None
            self._undistort_params = None
            return False
        self._undistort_params = (float(fx), float(fy), float(cx), float(cy), float(k1), float(k2))
        need_cpu_grid = (self.device.type != "cuda") or (self._gpu_full_u8 is not None) or (self.width * self.height < 12_000_000)
        grid_cpu = build_radial_undistort_grid(self.width, self.height, fx, fy, cx, cy, k1, k2, device="cpu") if need_cpu_grid else None
        self._undistort_grid_cpu = grid_cpu
        self.clear_ram_cache()
        if self._gpu_full_u8 is not None and grid_cpu is not None:
            dev_g = self._gpu_full_u8.device
            grid_g = grid_cpu.to(dev_g)
            n = int(self._gpu_full_u8.size(0))
            for s0 in range(0, n, 16):
                s1 = min(n, s0 + 16)
                b_n = s1 - s0
                f_bchw = self._gpu_full_u8[s0:s1].permute(0, 3, 1, 2).float() / 255.0
                u_bchw = F.grid_sample(
                    f_bchw,
                    grid_g.expand(b_n, -1, -1, -1),
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=False,
                ).clamp(0.0, 1.0)
                self._gpu_full_u8[s0:s1] = (u_bchw.permute(0, 2, 3, 1) * 255.0).round().to(torch.uint8)
                h_bchw = F.interpolate(u_bchw, size=(self.half_h, self.half_w), mode="area")
                q_bchw = F.interpolate(h_bchw, size=(self.q_h, self.q_w), mode="area")
                self._gpu_half_f16[s0:s1] = h_bchw.permute(0, 2, 3, 1).to(torch.float16)
                self._gpu_quarter_f16[s0:s1] = q_bchw.permute(0, 2, 3, 1).to(torch.float16)
        return True


def _parse_exif_focal(im: Image.Image, target_w: int) -> tuple[float, str, str]:
    """Extract focal length in pixels for target_w from EXIF only (zero external 3D/SfM files)."""
    default_fx = 1.2 * float(target_w)
    timestamp = ""
    try:
        exif = im.getexif()
    except Exception:
        return default_fx, "default", timestamp
    if not exif:
        return default_fx, "default", timestamp

    ifd = {}
    try:
        ifd = exif.get_ifd(0x8769) or {}
    except Exception:
        ifd = {}

    dt = ifd.get(36867) or exif.get(306) or ""
    if dt:
        timestamp = str(dt)

    fl35 = ifd.get(41989) or exif.get(41989)
    if fl35 is not None:
        try:
            v35 = float(fl35)
            if 8.0 <= v35 <= 400.0:
                return (v35 / 36.0) * float(target_w), "exif_35mm", timestamp
        except Exception:
            pass

    fl = ifd.get(37386) or exif.get(37386)
    if fl is not None:
        try:
            v = float(fl)
            if 1.0 <= v <= 300.0:
                fp_x = ifd.get(41486) or exif.get(41486)
                fp_unit = ifd.get(41488) or exif.get(41488) or 2
                unit_mm = {2: 25.4, 3: 10.0, 4: 1.0, 5: 0.001}.get(int(fp_unit), 0.0)
                img_w_raw = float(max(im.size))
                if fp_x is not None and unit_mm > 0.0 and float(fp_x) > 0.0 and img_w_raw > 0.0:
                    sensor_w_mm = img_w_raw * unit_mm / float(fp_x)
                    if 3.0 <= sensor_w_mm <= 60.0:
                        return (v / sensor_w_mm) * float(target_w), "exif_focal_plane", timestamp
            if 10.0 <= v <= 300.0:
                return (v / 36.0) * float(target_w), "exif_fl", timestamp
        except Exception:
            pass

    return default_fx, "default", timestamp


def _select_indices(total: int, max_images: int, explicit: tuple[int, ...] | None) -> list[int]:
    if explicit is not None:
        return [i for i in explicit if 0 <= i < total]
    if max_images <= 0 or total <= max_images:
        return list(range(total))
    # Deterministic evenly-spaced coverage over sorted filenames
    idx = np.linspace(0, total - 1, num=max_images)
    return sorted({int(round(float(v))) for v in idx})


def load_image_set(
    images_dir: str | Path,
    *,
    width: int = 0,
    height: int = 0,
    max_images: int = 0,
    image_indices: tuple[int, ...] | None = None,
    shuffle_input: bool = False,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    streaming: bool | None = None,
    cache_ram_mb: int = 2048,
) -> ImageSet | StreamingImageStore:
    """Load ONLY direct image files inside images_dir (width/height <= 0 preserves exact native full resolution)."""
    root = Path(images_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Images directory not found: {root}")

    candidates = sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if len(candidates) < 2:
        raise ValueError(f"Need at least 2 images in {root}, found {len(candidates)}")

    sel_idx = _select_indices(len(candidates), max_images, image_indices)
    chosen = [candidates[i] for i in sel_idx]
    if shuffle_input:
        rng = random.Random(seed)
        rng.shuffle(chosen)

    # Hard-requirement native full-resolution detection whenever width <= 0 or height <= 0
    if width <= 0 or height <= 0:
        with Image.open(chosen[0]) as first_im:
            nat_w, nat_h = first_im.size
            orient = first_im.getexif().get(274, 1) if hasattr(first_im, "getexif") else 1
            if orient in (5, 6, 7, 8):
                nat_w, nat_h = nat_h, nat_w
        if width <= 0 and height <= 0:
            width, height = int(nat_w), int(nat_h)
        elif width <= 0:
            width = max(16, int(round(nat_w * (float(height) / max(1.0, float(nat_h))))))
        else:
            height = max(16, int(round(nat_h * (float(width) / max(1.0, float(nat_w))))))

    use_streaming = (len(chosen) > 32 or (width * height >= 8_000_000)) if streaming is None else bool(streaming)
    if use_streaming:
        metas: list[ImageMeta] = []
        for idx, p in enumerate(chosen):
            with Image.open(p) as raw_im:
                fx, fsrc, ts = _parse_exif_focal(raw_im, width)
            metas.append(
                ImageMeta(
                    index=idx,
                    name=p.name,
                    path=str(p),
                    fx_init=fx,
                    fy_init=fx,
                    cx=0.5 * float(width),
                    cy=0.5 * float(height),
                    focal_source=fsrc,
                    exif_timestamp=ts,
                )
            )
        return StreamingImageStore(
            metas=metas,
            width=width,
            height=height,
            device=device,
            cache_ram_mb=cache_ram_mb,
        )

    items: list[ImageItem] = []
    half_w, half_h = max(16, width // 2), max(16, height // 2)
    q_w, q_h = max(16, width // 4), max(16, height // 4)

    for idx, p in enumerate(chosen):
        with Image.open(p) as raw_im:
            fx, fsrc, ts = _parse_exif_focal(raw_im, width)
            if raw_im.format == "JPEG":
                draft_side = max(int(width), int(height)) * 2
                if min(raw_im.size) >= draft_side:
                    try:
                        raw_im.draft("RGB", (draft_side, draft_side))
                    except Exception:
                        pass
            im = ImageOps.exif_transpose(raw_im).convert("RGB")
            if im.size != (width, height):
                im = im.resize((width, height), Image.Resampling.LANCZOS)
            arr = np.asarray(im, dtype=np.float32) / 255.0

        rgb = torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=torch.float32)
        rgb_half = _downsample_hwc(rgb, half_h, half_w)
        rgb_quarter = _downsample_hwc(rgb, q_h, q_w)
        items.append(
            ImageItem(
                index=idx,
                name=p.name,
                path=str(p),
                rgb=rgb,
                rgb_half=rgb_half,
                rgb_quarter=rgb_quarter,
                fx_init=fx,
                fy_init=fx,
                cx=0.5 * float(width),
                cy=0.5 * float(height),
                focal_source=fsrc,
                exif_timestamp=ts,
            )
        )

    return ImageSet(items=items, width=width, height=height, device=device)
