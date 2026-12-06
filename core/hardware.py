"""Universal GPU/CPU hardware profiling, kernel/backend configuration, fused optimizer, and utilization telemetry."""
from dataclasses import asdict, dataclass
import inspect
import os
import shutil
import subprocess
import threading

import torch

from ..config import JSTP3DGSConfig


_NVIDIA_SMI_PATH: str | None = shutil.which("nvidia-smi")
_TF32_CONFIGURED: bool = False


@dataclass(frozen=True)
class AutoComputeProfile:
    """Resolved hardware-saturation profile across Stage 1, Stage 2, and Stage 3."""

    device_type: str
    gpu_name: str | None
    vram_gb: float
    sm_count: int
    cc_major: int
    cc_minor: int
    cpu_count: int
    use_tf32: bool
    use_amp: bool
    amp_dtype: torch.dtype
    use_fused_adam: bool
    io_workers: int
    gpu_image_cache_mb: int
    sensory_batch_size: int
    encode_batch_size: int
    pair_match_batch: int
    verify_cam_batch: int
    warmup_cam_batch: int
    consolidate_cam_batch: int


def profile_to_dict(profile: AutoComputeProfile) -> dict:
    """Convert AutoComputeProfile into a JSON-serializable dictionary."""
    d = asdict(profile)
    d["amp_dtype"] = str(profile.amp_dtype).replace("torch.", "")
    return d


def format_profile_summary(profile: AutoComputeProfile) -> str:
    """Human-readable single-line hardware profile summary."""
    amp_tag = str(profile.amp_dtype).replace("torch.", "") if profile.use_amp else "fp32"
    if profile.device_type != "cuda":
        return (
            f"[Hardware] CPU (cores={profile.cpu_count}) | "
            f"sensory_B={profile.sensory_batch_size} | cons_B={profile.consolidate_cam_batch}"
        )
    return (
        f"[Hardware] {profile.gpu_name or 'CUDA GPU'} | SM={profile.sm_count} | "
        f"VRAM={profile.vram_gb:.1f}GB | tf32={profile.use_tf32} | amp={amp_tag} | "
        f"fused_adam={profile.use_fused_adam} | gpu_img_cache={profile.gpu_image_cache_mb}MB | "
        f"B(sensory={profile.sensory_batch_size}, enc={profile.encode_batch_size}, "
        f"pair={profile.pair_match_batch}, verify={profile.verify_cam_batch}, "
        f"warmup={profile.warmup_cam_batch}, cons={profile.consolidate_cam_batch})"
    )


def compute_auto_profile(
    device: torch.device,
    *,
    cfg: JSTP3DGSConfig,
    num_views: int = 1,
    width: int = 288,
    height: int = 192,
    has_gsplat: bool = False,
    _override_hw: dict | None = None,
) -> AutoComputeProfile:
    """Compute throughput-saturating execution parameters for the current CPU/GPU hardware."""
    _ = num_views
    dev_type = str(_override_hw.get("device_type", "cuda")) if _override_hw is not None else device.type
    cpu_count = int(_override_hw.get("cpu_count", os.cpu_count() or 2)) if _override_hw is not None else int(os.cpu_count() or 2)
    cpu_count = max(1, cpu_count)

    if dev_type != "cuda" or not cfg.auto_gpu_saturate:
        return AutoComputeProfile(
            device_type=dev_type,
            gpu_name=str(_override_hw.get("gpu_name")) if (_override_hw and _override_hw.get("gpu_name")) else None,
            vram_gb=float(_override_hw.get("vram_gb", 0.0)) if _override_hw else 0.0,
            sm_count=int(_override_hw.get("sm_count", 0)) if _override_hw else 0,
            cc_major=int(_override_hw.get("cc_major", 0)) if _override_hw else 0,
            cc_minor=int(_override_hw.get("cc_minor", 0)) if _override_hw else 0,
            cpu_count=cpu_count,
            use_tf32=False,
            use_amp=False,
            amp_dtype=torch.float32,
            use_fused_adam=False,
            io_workers=min(8, max(2, cpu_count)),
            gpu_image_cache_mb=0,
            sensory_batch_size=max(1, int(getattr(cfg, "sensory_batch", 8))),
            encode_batch_size=8,
            pair_match_batch=32,
            verify_cam_batch=4,
            warmup_cam_batch=1,
            consolidate_cam_batch=max(1, int(cfg.consolidate_batch_views or 1)),
        )

    if _override_hw is not None:
        gpu_name = str(_override_hw.get("gpu_name", "Simulated CUDA GPU"))
        vram_gb = float(_override_hw.get("vram_gb", 16.0))
        sm_count = int(_override_hw.get("sm_count", 40))
        cc_major = int(_override_hw.get("cc_major", 8))
        cc_minor = int(_override_hw.get("cc_minor", 0))
    else:
        idx = 0 if device.index is None else int(device.index)
        props = torch.cuda.get_device_properties(idx)
        gpu_name = str(props.name)
        vram_gb = float(props.total_memory) / (1024.0 ** 3)
        sm_count = int(props.multi_processor_count)
        cc_major = int(props.major)
        cc_minor = int(props.minor)

    use_tf32 = cc_major >= 8
    use_amp = cc_major >= 7
    amp_dtype = torch.bfloat16 if cc_major >= 8 else (torch.float16 if use_amp else torch.float32)
    io_workers = min(16, max(2, cpu_count))
    gpu_cache_cap = 20480.0 if vram_gb >= 70.0 else (10240.0 if vram_gb >= 36.0 else 4096.0)
    gpu_cache_frac = 0.23 if vram_gb >= 36.0 else 0.18
    gpu_image_cache_mb = (
        int(cfg.gpu_image_cache_mb)
        if cfg.gpu_image_cache_mb > 0
        else int(min(gpu_cache_cap, max(256.0, vram_gb * 1024.0 * gpu_cache_frac)))
    )

    sens_cap = 32 if vram_gb >= 36.0 else (24 if vram_gb >= 22.0 else (16 if vram_gb >= 14.0 else 12))
    sensory_batch_size = max(int(getattr(cfg, "sensory_batch", 8)), min(sens_cap, max(8, (sm_count // 4) * 2)))

    enc_cap = 64 if vram_gb >= 36.0 else (32 if vram_gb >= 22.0 else (24 if vram_gb >= 14.0 else 16))
    encode_batch_size = min(enc_cap, max(8, sm_count // 2))

    pair_match_batch = min(512, max(64, sm_count * 4))

    px_mp = max(0.05, float(width * height) / 1e6)
    half_mp = max(0.02, px_mp * 0.25)
    if has_gsplat:
        verify_vram_cap = max(8, int((vram_gb * 0.25 * 1024.0) / max(16.0, 280.0 * half_mp)))
        verify_cam_batch = max(4, min(64, max(8, sm_count // 2), verify_vram_cap))
        warmup_cam_batch = (
            12 if vram_gb >= 60.0 else (8 if vram_gb >= 36.0 else (6 if vram_gb >= 22.0 else (4 if vram_gb >= 14.0 else 2)))
        )
    else:
        verify_cam_batch = 4
        warmup_cam_batch = 1

    if cfg.consolidate_batch_views > 0:
        consolidate_cam_batch = int(cfg.consolidate_batch_views)
    elif has_gsplat:
        max_g = int(getattr(cfg, "max_gaussians", 250_000))
        n_blk = int(getattr(cfg, "num_spatial_blocks", 1))
        blk_g = int(getattr(cfg, "block_max_gaussians", 500_000))
        eff_g = blk_g if (n_blk == 0 or n_blk > 1) else max_g
        g_gb = max(0.0, float(eff_g) / 1_000_000.0)
        sm_cap = max(2, min(16, sm_count // 10))
        est_img_cache_gb = (float(max(1, num_views)) * float(width * height) * 3.0 * 1.625) / (1024.0 ** 3)
        resident_cache_gb = est_img_cache_gb if (gpu_image_cache_mb > 0 and est_img_cache_gb * 1024.0 <= float(gpu_image_cache_mb)) else 0.0
        avail_vram_gb = max(4.0, vram_gb - resident_cache_gb)
        if getattr(cfg, "field_type", "explicit") == "explicit":
            # ExplicitGaussianField (~1.3 GB/M splats + gsplat tile buffers): B=3 on 15GB T4 at 2.25M, B=4 at 1.4M / 22GB L4
            headroom_gb = max(1.5, avail_vram_gb * 0.62 - 1.3 * g_gb)
            vram_cap = max(2, int(headroom_gb / max(0.35, px_mp * 1.05 + 0.35 * g_gb)))
        else:
            vram_cap = max(2, int((avail_vram_gb * 0.36) / max(0.25, px_mp * 0.9 + 0.45 * g_gb)))
        consolidate_cam_batch = max(2, min(sm_cap, vram_cap))
    else:
        consolidate_cam_batch = 1

    return AutoComputeProfile(
        device_type="cuda",
        gpu_name=gpu_name,
        vram_gb=round(vram_gb, 2),
        sm_count=sm_count,
        cc_major=cc_major,
        cc_minor=cc_minor,
        cpu_count=cpu_count,
        use_tf32=use_tf32,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        use_fused_adam=True,
        io_workers=io_workers,
        gpu_image_cache_mb=gpu_image_cache_mb,
        sensory_batch_size=sensory_batch_size,
        encode_batch_size=encode_batch_size,
        pair_match_batch=pair_match_batch,
        verify_cam_batch=verify_cam_batch,
        warmup_cam_batch=warmup_cam_batch,
        consolidate_cam_batch=consolidate_cam_batch,
    )


def configure_torch_backends(profile: AutoComputeProfile) -> None:
    """Enable TF32 and cuDNN autotuner on Ampere+ GPUs without altering CPU behavior."""
    global _TF32_CONFIGURED
    if profile.device_type != "cuda" or not profile.use_tf32:
        return
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if not _TF32_CONFIGURED:
            torch.set_float32_matmul_precision("high")
            _TF32_CONFIGURED = True
    except Exception:
        pass


def make_adam(
    param_groups,
    *,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    use_fused: bool = False,
    adamw: bool = False,
) -> torch.optim.Optimizer:
    """Construct Adam/AdamW using fused=True on CUDA tensors when supported, else standard."""
    cls = torch.optim.AdamW if adamw else torch.optim.Adam
    items = list(param_groups)
    kwargs: dict = {"lr": lr}
    if adamw or weight_decay != 0.0:
        kwargs["weight_decay"] = weight_decay

    if use_fused and items:
        try:
            sig = inspect.signature(cls.__init__)
            supports_fused = "fused" in sig.parameters
        except Exception:
            supports_fused = False

        if supports_fused:
            params_flat: list[torch.Tensor] = []
            for entry in items:
                if isinstance(entry, dict):
                    params_flat.extend(list(entry.get("params", ())))
                else:
                    params_flat.append(entry)
            all_cuda_float = bool(params_flat) and all(
                torch.is_tensor(p) and p.is_cuda and p.is_floating_point() for p in params_flat
            )
            if all_cuda_float:
                try:
                    return cls(items, fused=True, **kwargs)
                except Exception:
                    pass

    return cls(items, **kwargs)


def sample_gpu_utilization() -> dict[str, float]:
    """Non-blocking GPU compute/memory utilization telemetry (returns {} on CPU or unavailability)."""
    if not torch.cuda.is_available():
        return {}
    out: dict[str, float] = {}
    try:
        if hasattr(torch.cuda, "utilization"):
            out["gpu_util_pct"] = float(torch.cuda.utilization(0))
    except Exception:
        pass

    if _NVIDIA_SMI_PATH:
        try:
            res = subprocess.run(
                [
                    _NVIDIA_SMI_PATH,
                    "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                line = res.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    def _pf(s: str) -> float | None:
                        try:
                            return float(s)
                        except Exception:
                            return None

                    g_u = _pf(parts[0])
                    m_u = _pf(parts[1])
                    mu = _pf(parts[2])
                    mt = _pf(parts[3])
                    pw = _pf(parts[4]) if len(parts) >= 5 else None
                    if g_u is not None:
                        out["gpu_util_pct"] = g_u
                    if m_u is not None:
                        out["mem_util_pct"] = m_u
                    if mu is not None:
                        out["mem_used_mb"] = mu
                    if mt is not None:
                        out["mem_total_mb"] = mt
                    if pw is not None:
                        out["power_w"] = pw
        except Exception:
            pass
    return out


class GpuUtilMonitor:
    """Background GPU telemetry sampler collecting SM/VRAM/power stats without stalling the training loop."""

    def __init__(self, device: torch.device, *, interval_s: float = 0.5) -> None:
        self.device = device
        self.enabled = (device.type == "cuda")
        self.interval_s = max(0.1, float(interval_s))
        self.samples: list[dict[str, float]] = []
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "GpuUtilMonitor":
        if not self.enabled or self._thread is not None:
            return self
        self._stop_ev.clear()

        def _poll() -> None:
            while not self._stop_ev.is_set():
                s = sample_gpu_utilization()
                if s:
                    with self._lock:
                        self.samples.append(s)
                self._stop_ev.wait(self.interval_s)

        self._thread = threading.Thread(target=_poll, daemon=True, name="jstp-gpu-monitor")
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._thread is not None:
            self._stop_ev.set()
            self._thread.join(timeout=2.0)
            self._thread = None

    def latest(self) -> dict[str, float]:
        with self._lock:
            return dict(self.samples[-1]) if self.samples else {}

    def summary(self) -> dict[str, float]:
        with self._lock:
            snap = list(self.samples)
        if not snap and self.enabled:
            s = sample_gpu_utilization()
            if s:
                snap = [s]
        if not snap:
            return {}
        gpu_vals = [s["gpu_util_pct"] for s in snap if "gpu_util_pct" in s]
        mem_vals = [s["mem_util_pct"] for s in snap if "mem_util_pct" in s]
        pwr_vals = [s["power_w"] for s in snap if "power_w" in s]
        summary_out: dict[str, float] = {}
        if gpu_vals:
            summary_out["gpu_util_mean_pct"] = round(sum(gpu_vals) / len(gpu_vals), 1)
            summary_out["gpu_util_max_pct"] = round(max(gpu_vals), 1)
            summary_out["util_samples"] = len(gpu_vals)
        if mem_vals:
            summary_out["mem_util_mean_pct"] = round(sum(mem_vals) / len(mem_vals), 1)
        if pwr_vals:
            summary_out["power_mean_w"] = round(sum(pwr_vals) / len(pwr_vals), 1)
        return summary_out

    def __enter__(self) -> "GpuUtilMonitor":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
