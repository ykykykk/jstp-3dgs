"""Clean v1.0 configuration and 4 hardware-safe presets (smoke, standard, ultra, mega + legacy aliases)."""
from dataclasses import dataclass, replace
from typing import Literal


@dataclass(frozen=True)
class JSTP3DGSConfig:
    """Configuration for zero-COLMAP, zero-3D-GT JSTP-3DGS v1.0."""

    # Image ingestion & ordering
    max_images: int = 0
    image_width: int = 800
    image_height: int = 534
    image_indices: tuple[int, ...] | None = None
    shuffle_input: bool = False
    seed: int = 42
    streaming_data: bool | None = None
    cache_ram_mb: int = 2048
    compact_encoded_views: bool = False

    # Renderer & SH
    backend: Literal["auto", "torch_tile", "gsplat"] = "auto"
    tile_size: int = 16
    depth_chunk: int = 64
    sh_degree: int = 3

    # Zero-COLMAP SfM (RootSIFT + BoW + LO-F-RANSAC + WorldGraph Sim(3) + float64 LM Schur BA)
    top_k_neighbors: int = 16
    beam_width: int = 3
    max_matches_per_pair: int = 1024
    rootsift_max_kpts: int = 4096
    optimize_distortion: bool = False
    min_inliers: int = 18
    ransac_iters: int = 512
    pnp_iters: int = 384
    loop_closure_interval: int = 4
    local_world_size: int = 256
    local_world_overlap: int = 28
    frontier_max_eval: int = 10
    wave_admit_size: int = 6
    ba_window_size: int = 16
    ba_global_interval: int = 24

    # Scene field representation (zero-VRAM-tax Explicit default; optional §6.6 Anchor-Latent compression)
    field_type: Literal["explicit", "anchor_latent"] = "explicit"
    max_gaussians: int = 250_000
    use_exposure: bool = False
    anchor_children: int = 8
    anchor_latent_dim: int = 24
    anchor_spec_dim: int = 32
    anchor_omega_rank: int = 8

    # Stage 3 training, JSTP conflict attribution & unified MCMC growth
    consolidation_steps: int = 2500
    adc_interval: int = 100
    adc_until_step: int = 1800
    pos_grad_thresh: float = 0.00020
    app_conflict_thresh: float = 0.35
    transition_max_weight: float = 4.0
    floater_neg_weight: float = 0.04
    near_plane_guard: float = 0.15
    mcmc_dead_opacity: float = 0.05
    mcmc_noise_scale: float = 0.12
    mcmc_growth_ratio: float = 0.10
    needle_split_ratio: float = 8.0
    needle_reg_weight: float = 0.02
    needle_aspect_thresh: float = 6.0
    opacity_reg_weight: float = 0.0005
    scale_reg_weight: float = 0.0003
    progressive_sh: bool = True
    coarse_warmup_frac: float = 0.08
    ckpt_interval: int = 500

    # Camera lock policy: None = auto-lock when Stage 2 reproj < 1.5px (eliminates pose_drift)
    freeze_cameras: bool | None = None
    refine_poses: bool = False
    pose_reg_weight: float = 0.50
    track_anchor_weight: float = 0.05

    # Held-out verification split (0 = train on all admitted views)
    holdout_every: int = 0
    holdout_offset: int = 0

    # Multi-block Halo Sync engine
    num_spatial_blocks: int = 1
    block_max_gaussians: int = 1_400_000
    block_halo_ratio: float = 0.15
    block_coarse_steps: int = 0
    block_coarse_max_gaussians: int = 320_000
    block_context_splats: bool = True
    resume: bool = False

    # Hardware auto-saturation
    auto_gpu_saturate: bool = True
    consolidate_batch_views: int = 0
    gpu_image_cache_mb: int = 0

    def with_overrides(self, **kwargs) -> "JSTP3DGSConfig":
        valid = {k: v for k, v in kwargs.items() if v is not None and hasattr(self, k)}
        return replace(self, **valid)


_SMOKE = JSTP3DGSConfig(
    max_images=6,
    image_width=128,
    image_height=86,
    sh_degree=2,
    top_k_neighbors=4,
    beam_width=2,
    max_matches_per_pair=160,
    rootsift_max_kpts=512,
    min_inliers=10,
    ransac_iters=192,
    pnp_iters=192,
    local_world_size=48,
    local_world_overlap=6,
    wave_admit_size=1,
    max_gaussians=1200,
    depth_chunk=32,
    consolidation_steps=40,
    adc_interval=15,
    adc_until_step=30,
    ckpt_interval=0,
)

_STANDARD = JSTP3DGSConfig(
    max_images=0,
    image_width=800,
    image_height=534,
    sh_degree=3,
    top_k_neighbors=16,
    max_matches_per_pair=1024,
    rootsift_max_kpts=4096,
    min_inliers=18,
    local_world_size=256,
    max_gaussians=300_000,
    consolidation_steps=2500,
    adc_interval=100,
    adc_until_step=1800,
    ckpt_interval=500,
)

_ULTRA = JSTP3DGSConfig(
    max_images=0,
    image_width=1200,
    image_height=800,
    sh_degree=3,
    top_k_neighbors=16,
    max_matches_per_pair=1024,
    rootsift_max_kpts=4096,
    min_inliers=18,
    local_world_size=256,
    max_gaussians=2_250_000,
    consolidation_steps=7000,
    adc_interval=100,
    adc_until_step=4800,
    coarse_warmup_frac=0.06,
    ckpt_interval=1500,
    mcmc_dead_opacity=0.08,
    mcmc_noise_scale=0.14,
    mcmc_growth_ratio=0.10,
    needle_split_ratio=8.0,
    needle_reg_weight=0.05,
    needle_aspect_thresh=6.0,
    opacity_reg_weight=0.0015,
    scale_reg_weight=0.0005,
)

_MEGA = JSTP3DGSConfig(
    max_images=0,
    image_width=1200,
    image_height=800,
    sh_degree=3,
    streaming_data=True,
    cache_ram_mb=8192,
    compact_encoded_views=True,
    top_k_neighbors=24,
    max_matches_per_pair=1024,
    rootsift_max_kpts=4096,
    min_inliers=18,
    local_world_size=200,
    local_world_overlap=28,
    frontier_max_eval=12,
    wave_admit_size=6,
    ba_global_interval=24,
    max_gaussians=5_000_000,
    num_spatial_blocks=4,
    block_max_gaussians=1_400_000,
    block_halo_ratio=0.15,
    block_coarse_steps=1200,
    block_coarse_max_gaussians=320_000,
    block_context_splats=True,
    consolidation_steps=3400,
    adc_interval=100,
    adc_until_step=1900,
    coarse_warmup_frac=0.0,
    ckpt_interval=900,
    mcmc_dead_opacity=0.08,
    mcmc_noise_scale=0.14,
    mcmc_growth_ratio=0.12,
    needle_split_ratio=8.0,
    needle_reg_weight=0.05,
    needle_aspect_thresh=6.0,
    opacity_reg_weight=0.0015,
    scale_reg_weight=0.0005,
    resume=True,
)

_GIGA = replace(
    _MEGA,
    cache_ram_mb=16384,
    top_k_neighbors=16,
    rootsift_max_kpts=3500,
    min_inliers=22,
    ransac_iters=384,
    frontier_max_eval=14,
    wave_admit_size=8,
    ba_global_interval=40,
    max_gaussians=11_200_000,
    num_spatial_blocks=8,
    block_max_gaussians=1_400_000,
    block_coarse_steps=1600,
    block_coarse_max_gaussians=500_000,
    consolidation_steps=3000,
    adc_interval=100,
    adc_until_step=1600,
    ckpt_interval=600,
)

# 4 primary v1.0 presets + backward-compatible legacy CLI aliases
PRESETS: dict[str, JSTP3DGSConfig] = {
    "smoke": _SMOKE,
    "standard": _STANDARD,
    "ultra": _ULTRA,
    "mega": _MEGA,
    "giga": _GIGA,
    "cpu_smoke": _SMOKE,
    "low_gpu": replace(_SMOKE, max_images=10, image_width=288, image_height=192, max_gaussians=6000, consolidation_steps=300, adc_interval=45, adc_until_step=200),
    "full": _STANDARD,
    "large_scene": replace(_MEGA, max_gaussians=1_000_000, num_spatial_blocks=0, block_max_gaussians=500_000),
    "massive_scene": _MEGA,
}


def get_preset_config(name: str = "standard") -> JSTP3DGSConfig:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; expected one of {tuple(PRESETS)}")
    return PRESETS[name]
