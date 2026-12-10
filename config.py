"""Clean v4.0 Photogrammetry-First configuration (CCR-SfM + GPU Tilted-Plane PatchMatch MVS + Free-Space-Carved 3DGS/2DGS + GPU-Direct-TSDF)."""
from dataclasses import dataclass, replace
from typing import Literal


@dataclass(frozen=True)
class JSTP3DGSConfig:
    """Configuration for zero-COLMAP, zero-3D-GT JSTP-3DGS v3.0 (CCR-SfM + DirectSurfel-2DGS + GPU-Direct-TSDF/USD)."""

    # Image ingestion & ordering (0, 0 = hard-requirement native full resolution, zero downscaling)
    max_images: int = 0
    image_width: int = 0
    image_height: int = 0
    image_indices: tuple[int, ...] | None = None
    shuffle_input: bool = False
    seed: int = 42
    streaming_data: bool | None = None
    cache_ram_mb: int = 2048
    compact_encoded_views: bool = False

    # Renderer, surface representation & SH
    backend: Literal["auto", "torch_tile", "gsplat"] = "auto"
    surface_mode: Literal["2dgs", "3dgs"] = "2dgs"
    packed_gsplat: bool = True
    antialiased: bool = True
    tile_size: int = 16
    depth_chunk: int = 64
    sh_degree: int = 3

    # Zero-COLMAP SfM (RootSIFT + BoW + LO-F-RANSAC + CCR-SfM Global Solver + float64 LM Schur BA)
    sfm_mode: Literal["ccr", "incremental"] = "ccr"
    top_k_neighbors: int = 16
    beam_width: int = 3
    max_matches_per_pair: int = 1024
    rootsift_max_kpts: int = 4096
    optimize_distortion: bool = True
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

    # Scene field representation (zero-VRAM-tax ExplicitGaussianField)
    max_gaussians: int = 250_000
    use_exposure: bool = False
    transient_robust_loss: bool = True

    # Stage 2.5 Photogrammetry-Grade Tilted-Plane GPU PatchMatch MVS + Stage 3 Surface-Anchored Free-Space Carving
    patchmatch_mvs: bool = True
    mvs_max_side: int = 1600
    mvs_max_keyframes: int = 160
    mvs_num_src: int = 4
    mvs_depth_weight: float = 0.08
    freespace_loss_weight: float = 0.05
    freespace_carve_interval: int = 1000
    surface_anchor_lock: bool = True
    surface_manifold_lock: bool = True
    latent_sdf_refine: bool = True
    sdf_refine_interval: int = 1000
    specular_layer_max_frac: float = 0.04
    opacity_binary_weight: float = 0.0015
    init_ply_path: str = ""

    # Stage 3 training: DirectSurfel fallback (when patchmatch_mvs=False), gradient conflict attribution & adaptive growth
    direct_surfel_init: bool = True
    consolidation_steps: int = 2000
    adc_interval: int = 100
    adc_until_step: int = 1300
    pos_grad_thresh: float = 0.00020
    pos_grad_thresh_2dgs: float = 0.00006
    split_rad_px: float = 4.5
    app_conflict_thresh: float = 0.35
    transition_max_weight: float = 4.0
    floater_neg_weight: float = 0.04
    near_plane_guard: float = 0.15
    mcmc_dead_opacity: float = 0.05
    mcmc_noise_scale: float = 0.10
    mcmc_growth_ratio: float = 0.10
    adaptive_growth: bool = True
    max_splat_scale_frac: float = 0.12
    needle_split_ratio: float = 14.0
    needle_reg_weight: float = 0.005
    needle_aspect_thresh: float = 9.0
    opacity_reg_weight: float = 0.0010
    scale_reg_weight: float = 0.0005
    dist_loss_weight: float = 0.01
    normal_loss_weight: float = 0.05
    dist_start_frac: float = 0.20
    normal_start_frac: float = 0.25
    progressive_sh: bool = True
    coarse_warmup_frac: float = 0.0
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
    block_max_gaussians: int = 800_000
    block_halo_ratio: float = 0.15
    halo_max_splats_per_neighbor: int = 48_000
    block_coarse_steps: int = 0
    block_coarse_max_gaussians: int = 250_000
    block_context_splats: bool = True
    resume: bool = False

    # Stage 4 mesh backend
    tsdf_backend: Literal["gpu_surfacenets", "open3d"] = "gpu_surfacenets"

    # Native multi-level trained PLY export (standard 3DGS .ply only; .compressed.ply is opt-in)
    export_lods: bool = False
    lod_levels: str = "auto"
    lod_steps: int = 0
    export_compressed_ply: bool = False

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
    patchmatch_mvs=False,
    mvs_depth_weight=0.0,
    freespace_loss_weight=0.0,
    freespace_carve_interval=0,
    surface_anchor_lock=False,
    surface_manifold_lock=False,
    latent_sdf_refine=False,
    sdf_refine_interval=0,
    specular_layer_max_frac=0.0,
    opacity_binary_weight=0.0,
    direct_surfel_init=False,
    optimize_distortion=False,
    transient_robust_loss=False,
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
    image_width=0,
    image_height=0,
    sh_degree=3,
    patchmatch_mvs=True,
    mvs_max_side=1280,
    mvs_max_keyframes=96,
    top_k_neighbors=16,
    max_matches_per_pair=1024,
    rootsift_max_kpts=4096,
    min_inliers=18,
    local_world_size=256,
    max_gaussians=500_000,
    consolidation_steps=2000,
    adc_interval=100,
    adc_until_step=1300,
    ckpt_interval=500,
    export_lods=True,
)

_ULTRA = JSTP3DGSConfig(
    max_images=0,
    image_width=0,
    image_height=0,
    sh_degree=3,
    patchmatch_mvs=True,
    mvs_max_side=1600,
    mvs_max_keyframes=144,
    top_k_neighbors=16,
    max_matches_per_pair=1024,
    rootsift_max_kpts=4096,
    min_inliers=18,
    local_world_size=256,
    max_gaussians=3_500_000,
    consolidation_steps=3600,
    adc_interval=100,
    adc_until_step=2000,
    split_rad_px=5.0,
    coarse_warmup_frac=0.0,
    ckpt_interval=800,
    mcmc_dead_opacity=0.05,
    mcmc_noise_scale=0.02,
    mcmc_growth_ratio=0.08,
    needle_split_ratio=14.0,
    needle_reg_weight=0.005,
    needle_aspect_thresh=9.0,
    opacity_reg_weight=0.0005,
    scale_reg_weight=0.0005,
    dist_loss_weight=0.005,
    normal_loss_weight=0.025,
    export_lods=True,
)

_MEGA = JSTP3DGSConfig(
    max_images=0,
    image_width=0,
    image_height=0,
    sh_degree=3,
    patchmatch_mvs=True,
    mvs_max_side=1600,
    mvs_max_keyframes=160,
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
    max_gaussians=6_000_000,
    num_spatial_blocks=4,
    block_max_gaussians=1_500_000,
    block_halo_ratio=0.15,
    halo_max_splats_per_neighbor=64_000,
    block_coarse_steps=0,
    block_coarse_max_gaussians=400_000,
    block_context_splats=True,
    consolidation_steps=3400,
    adc_interval=100,
    adc_until_step=1800,
    coarse_warmup_frac=0.0,
    ckpt_interval=900,
    mcmc_dead_opacity=0.05,
    mcmc_noise_scale=0.02,
    mcmc_growth_ratio=0.08,
    needle_split_ratio=14.0,
    needle_reg_weight=0.005,
    needle_aspect_thresh=9.0,
    opacity_reg_weight=0.0005,
    scale_reg_weight=0.0005,
    dist_loss_weight=0.01,
    normal_loss_weight=0.05,
    resume=True,
    export_lods=True,
)

_GIGA = replace(
    _MEGA,
    cache_ram_mb=16384,
    mvs_max_side=2048,
    mvs_max_keyframes=200,
    top_k_neighbors=16,
    rootsift_max_kpts=3500,
    min_inliers=22,
    ransac_iters=384,
    frontier_max_eval=14,
    wave_admit_size=8,
    ba_global_interval=40,
    max_gaussians=16_000_000,
    num_spatial_blocks=8,
    block_max_gaussians=2_000_000,
    halo_max_splats_per_neighbor=64_000,
    block_coarse_steps=0,
    block_coarse_max_gaussians=450_000,
    consolidation_steps=4200,
    adc_interval=100,
    adc_until_step=2000,
    ckpt_interval=1050,
)

_HIGH_DENSITY = replace(
    _ULTRA,
    surface_mode="3dgs",
    patchmatch_mvs=True,
    mvs_max_side=2048,
    mvs_max_keyframes=200,
    mvs_num_src=4,
    mvs_depth_weight=0.04,
    freespace_loss_weight=0.06,
    freespace_carve_interval=1000,
    surface_anchor_lock=True,
    surface_manifold_lock=True,
    latent_sdf_refine=True,
    sdf_refine_interval=2000,
    specular_layer_max_frac=0.04,
    opacity_binary_weight=0.003,
    use_exposure=True,
    transient_robust_loss=True,
    streaming_data=True,
    cache_ram_mb=2048,
    max_gaussians=18_000_000,
    num_spatial_blocks=0,
    block_max_gaussians=4_500_000,
    block_halo_ratio=0.16,
    halo_max_splats_per_neighbor=260_000,
    block_coarse_steps=0,
    block_coarse_max_gaussians=550_000,
    block_context_splats=True,
    consolidation_steps=9000,
    adc_interval=120,
    adc_until_step=4800,
    split_rad_px=3.2,
    mcmc_noise_scale=0.015,
    dist_loss_weight=0.002,
    normal_loss_weight=0.008,
    ckpt_interval=2250,
    resume=True,
)

# 5 primary presets + backward-compatible legacy CLI aliases
PRESETS: dict[str, JSTP3DGSConfig] = {
    "smoke": _SMOKE,
    "standard": _STANDARD,
    "ultra": _ULTRA,
    "high_density": _HIGH_DENSITY,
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
