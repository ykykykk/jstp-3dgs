"""Configuration and hardware-safe presets for JSTP-3DGS."""
from dataclasses import dataclass, replace
from typing import Literal


@dataclass(frozen=True)
class JSTP3DGSConfig:
    """Complete configuration for zero-COLMAP, zero-3D-GT JSTP-3DGS."""

    # Image ingestion & ordering
    max_images: int = 10
    image_width: int = 288
    image_height: int = 192
    image_indices: tuple[int, ...] | None = None
    shuffle_input: bool = False
    seed: int = 42

    # Renderer & memory bounds
    backend: Literal["auto", "torch_tile", "gsplat"] = "auto"
    tile_size: int = 16
    depth_chunk: int = 48
    sh_degree: int = 2

    # Self-supervised JSTP sensory encoder (zero pretrained weights)
    feat_dim: int = 48
    sensory_steps: int = 90
    sensory_batch: int = 6
    sensory_lr: float = 1.5e-3
    warp_max_deg: float = 28.0
    jepa_ema: float = 0.99

    # Native JSTP alignment (Local World + Confidence-First + Reserve Beam + BeatTape Loop)
    top_k_neighbors: int = 6
    beam_width: int = 3
    max_matches_per_pair: int = 320
    rootsift_max_kpts: int = 2048
    optimize_distortion: bool = False
    min_inliers: int = 14
    ransac_iters: int = 192
    pnp_iters: int = 192
    verify_steps: int = 28
    verify_lr: float = 0.025
    admit_loss_thresh: float = 0.24
    beam_margin_thresh: float = 0.015
    loop_closure_interval: int = 4

    # Latent Gaussian field (§6.6, §6.6.1 + Chord V9)
    addr_dim: int = 24
    spec_dim: int = 48
    omega_rank: int = 8
    num_experts: int = 4
    top_k_experts: int = 2
    max_gaussians: int = 5000
    use_exposure: bool = True
    use_transient_mask: bool = True
    sparse_delta_reg: float = 1e-3
    moe_aux_weight: float = 0.01

    # Joint consolidation (§6.6, §6.6.1, §6.7, §10.7 + Chord V9)
    consolidation_steps: int = 180
    adc_interval: int = 35
    adc_until_step: int = 140
    reciprocal_interval: int = 30
    reciprocal_pairs: int = 16
    witness_interval: int = 15
    witness_views: int = 3
    rigid_flow_lock_thresh: float = 0.22
    pos_grad_thresh: float = 0.00025
    app_conflict_thresh: float = 0.35
    transition_max_weight: float = 4.0
    floater_neg_weight: float = 0.04
    near_plane_guard: float = 0.15
    mcmc_relocate: bool = False
    mcmc_dead_opacity: float = 0.012
    mcmc_noise_scale: float = 0.04
    mcmc_growth_ratio: float = 0.06
    needle_split_ratio: float = 0.0
    needle_reg_weight: float = 0.002
    needle_aspect_thresh: float = 12.0
    opacity_reg_weight: float = 0.0
    scale_reg_weight: float = 0.0
    pose_reg_weight: float = 0.015

    # Held-out verification split (optional, 0 = use all admitted views for reconstruction)
    holdout_every: int = 0
    holdout_offset: int = 0

    # Scalability & massive-scene architecture (streaming, hierarchical worlds, block sharding)
    streaming_data: bool | None = None
    cache_ram_mb: int = 2048
    compact_encoded_views: bool = False
    local_world_size: int = 48
    local_world_overlap: int = 6
    frontier_max_eval: int = 8
    wave_admit_size: int = 1
    ba_window_size: int = 16
    ba_global_interval: int = 20
    frustum_cull_latent: bool = True
    use_sparse_delta: bool = True
    num_spatial_blocks: int = 1
    block_max_gaussians: int = 500_000
    block_halo_ratio: float = 0.20
    block_coarse_steps: int = 0
    block_coarse_max_gaussians: int = 320_000
    block_context_splats: bool = True
    resume: bool = False

    # Consolidation curriculum & mid-step checkpointing
    progressive_sh: bool = True
    coarse_warmup_frac: float = 0.15
    opacity_reset_interval: int = 0
    ckpt_interval: int = 0

    # Universal hardware auto-saturation
    auto_gpu_saturate: bool = True
    consolidate_batch_views: int = 0
    gpu_image_cache_mb: int = 0

    def with_overrides(self, **kwargs) -> "JSTP3DGSConfig":
        valid = {k: v for k, v in kwargs.items() if v is not None}
        return replace(self, **valid)


PRESETS: dict[str, JSTP3DGSConfig] = {
    "cpu_smoke": JSTP3DGSConfig(
        max_images=6,
        image_width=128,
        image_height=86,
        feat_dim=32,
        sensory_steps=20,
        sensory_batch=4,
        top_k_neighbors=4,
        beam_width=2,
        max_matches_per_pair=160,
        rootsift_max_kpts=512,
        min_inliers=10,
        ransac_iters=192,
        pnp_iters=192,
        verify_steps=12,
        admit_loss_thresh=0.35,
        addr_dim=16,
        spec_dim=32,
        omega_rank=4,
        num_experts=2,
        top_k_experts=1,
        max_gaussians=1200,
        depth_chunk=32,
        consolidation_steps=40,
        adc_interval=15,
        adc_until_step=30,
        reciprocal_interval=15,
        reciprocal_pairs=8,
        witness_interval=10,
        witness_views=2,
    ),
    "low_gpu": JSTP3DGSConfig(
        max_images=10,
        image_width=288,
        image_height=192,
        feat_dim=48,
        sensory_steps=95,
        sensory_batch=6,
        top_k_neighbors=6,
        beam_width=3,
        max_matches_per_pair=340,
        rootsift_max_kpts=1536,
        min_inliers=14,
        ransac_iters=384,
        pnp_iters=224,
        verify_steps=30,
        admit_loss_thresh=0.26,
        addr_dim=24,
        spec_dim=48,
        omega_rank=8,
        num_experts=4,
        top_k_experts=2,
        max_gaussians=6000,
        depth_chunk=48,
        consolidation_steps=300,
        adc_interval=45,
        adc_until_step=200,
        pos_grad_thresh=0.00030,
        reciprocal_interval=40,
        reciprocal_pairs=16,
        witness_interval=20,
        witness_views=3,
    ),
    "full": JSTP3DGSConfig(
        max_images=0,
        image_width=800,
        image_height=534,
        feat_dim=64,
        sensory_steps=40,
        sensory_batch=8,
        top_k_neighbors=16,
        beam_width=3,
        max_matches_per_pair=1024,
        rootsift_max_kpts=4096,
        min_inliers=18,
        ransac_iters=512,
        pnp_iters=384,
        verify_steps=60,
        admit_loss_thresh=0.28,
        local_world_size=256,
        wave_admit_size=6,
        ba_global_interval=24,
        addr_dim=24,
        spec_dim=48,
        omega_rank=8,
        num_experts=4,
        top_k_experts=2,
        max_gaussians=250000,
        depth_chunk=64,
        consolidation_steps=2500,
        adc_interval=100,
        adc_until_step=1800,
        reciprocal_interval=50,
        reciprocal_pairs=32,
        witness_interval=25,
        witness_views=4,
        pos_grad_thresh=0.00020,
        opacity_reset_interval=0,
        ckpt_interval=500,
        mcmc_relocate=True,
        mcmc_dead_opacity=0.012,
        mcmc_noise_scale=0.04,
        mcmc_growth_ratio=0.06,
        needle_split_ratio=11.0,
        needle_reg_weight=0.005,
        needle_aspect_thresh=11.0,
        opacity_reg_weight=0.001,
        scale_reg_weight=0.0005,
        pose_reg_weight=0.05,
    ),
    "ultra": JSTP3DGSConfig(
        max_images=0,
        image_width=1200,
        image_height=800,
        sh_degree=3,
        feat_dim=64,
        sensory_steps=40,
        sensory_batch=8,
        top_k_neighbors=16,
        beam_width=3,
        max_matches_per_pair=1024,
        rootsift_max_kpts=4096,
        min_inliers=18,
        ransac_iters=512,
        pnp_iters=384,
        verify_steps=60,
        admit_loss_thresh=0.28,
        local_world_size=256,
        wave_admit_size=6,
        ba_global_interval=24,
        addr_dim=24,
        spec_dim=48,
        omega_rank=8,
        num_experts=4,
        top_k_experts=2,
        max_gaussians=2_250_000,
        use_exposure=False,
        use_transient_mask=False,
        use_sparse_delta=False,
        frustum_cull_latent=True,
        depth_chunk=64,
        consolidation_steps=6500,
        adc_interval=100,
        adc_until_step=4800,
        reciprocal_interval=200,
        reciprocal_pairs=32,
        witness_interval=100,
        witness_views=4,
        pos_grad_thresh=0.00020,
        coarse_warmup_frac=0.06,
        opacity_reset_interval=0,
        ckpt_interval=1500,
        mcmc_relocate=True,
        mcmc_dead_opacity=0.08,
        mcmc_noise_scale=0.15,
        mcmc_growth_ratio=0.11,
        needle_split_ratio=8.0,
        needle_reg_weight=0.05,
        needle_aspect_thresh=6.0,
        opacity_reg_weight=0.0015,
        scale_reg_weight=0.0005,
        pose_reg_weight=0.50,
    ),
    "mega": JSTP3DGSConfig(
        max_images=0,
        image_width=1200,
        image_height=800,
        sh_degree=3,
        streaming_data=True,
        cache_ram_mb=8192,
        compact_encoded_views=True,
        feat_dim=64,
        sensory_steps=40,
        sensory_batch=8,
        top_k_neighbors=24,
        beam_width=3,
        max_matches_per_pair=1024,
        rootsift_max_kpts=4096,
        min_inliers=18,
        ransac_iters=512,
        pnp_iters=384,
        verify_steps=60,
        admit_loss_thresh=0.28,
        local_world_size=200,
        local_world_overlap=28,
        frontier_max_eval=12,
        wave_admit_size=6,
        ba_window_size=16,
        ba_global_interval=24,
        addr_dim=24,
        spec_dim=48,
        omega_rank=8,
        num_experts=4,
        top_k_experts=2,
        max_gaussians=5_000_000,
        use_exposure=False,
        use_transient_mask=False,
        use_sparse_delta=False,
        frustum_cull_latent=True,
        num_spatial_blocks=4,
        block_max_gaussians=1_400_000,
        block_halo_ratio=0.15,
        block_coarse_steps=1200,
        block_coarse_max_gaussians=320_000,
        block_context_splats=True,
        depth_chunk=64,
        consolidation_steps=2800,
        adc_interval=100,
        adc_until_step=1800,
        reciprocal_interval=200,
        reciprocal_pairs=32,
        witness_interval=100,
        witness_views=4,
        pos_grad_thresh=0.00020,
        coarse_warmup_frac=0.0,
        opacity_reset_interval=0,
        ckpt_interval=900,
        mcmc_relocate=True,
        mcmc_dead_opacity=0.08,
        mcmc_noise_scale=0.15,
        mcmc_growth_ratio=0.18,
        needle_split_ratio=8.0,
        needle_reg_weight=0.05,
        needle_aspect_thresh=6.0,
        opacity_reg_weight=0.0005,
        scale_reg_weight=0.0005,
        pose_reg_weight=0.50,
        resume=True,
    ),
    "giga": JSTP3DGSConfig(
        max_images=0,
        image_width=1200,
        image_height=800,
        streaming_data=True,
        cache_ram_mb=16384,
        compact_encoded_views=True,
        feat_dim=64,
        sensory_steps=80,
        sensory_batch=12,
        top_k_neighbors=16,
        beam_width=3,
        max_matches_per_pair=1024,
        rootsift_max_kpts=3500,
        min_inliers=22,
        ransac_iters=384,
        pnp_iters=384,
        verify_steps=50,
        admit_loss_thresh=0.28,
        local_world_size=200,
        local_world_overlap=28,
        frontier_max_eval=14,
        wave_admit_size=8,
        ba_window_size=16,
        ba_global_interval=40,
        sh_degree=3,
        addr_dim=24,
        spec_dim=48,
        omega_rank=8,
        num_experts=4,
        top_k_experts=2,
        max_gaussians=11_200_000,
        use_exposure=False,
        use_transient_mask=False,
        use_sparse_delta=False,
        frustum_cull_latent=True,
        num_spatial_blocks=8,
        block_max_gaussians=1_400_000,
        block_halo_ratio=0.15,
        block_coarse_steps=1600,
        block_coarse_max_gaussians=500_000,
        block_context_splats=True,
        depth_chunk=64,
        consolidation_steps=2400,
        adc_interval=100,
        adc_until_step=1600,
        reciprocal_interval=200,
        reciprocal_pairs=32,
        witness_interval=100,
        witness_views=4,
        pos_grad_thresh=0.00020,
        coarse_warmup_frac=0.0,
        opacity_reset_interval=0,
        ckpt_interval=600,
        mcmc_relocate=True,
        mcmc_dead_opacity=0.08,
        mcmc_noise_scale=0.15,
        mcmc_growth_ratio=0.18,
        needle_split_ratio=8.0,
        needle_reg_weight=0.05,
        needle_aspect_thresh=6.0,
        opacity_reg_weight=0.0005,
        scale_reg_weight=0.0005,
        pose_reg_weight=0.50,
        resume=True,
    ),
    "large_scene": JSTP3DGSConfig(
        max_images=0,
        image_width=1024,
        image_height=684,
        streaming_data=True,
        cache_ram_mb=4096,
        compact_encoded_views=True,
        feat_dim=64,
        sensory_steps=300,
        sensory_batch=8,
        top_k_neighbors=12,
        beam_width=3,
        max_matches_per_pair=640,
        min_inliers=18,
        ransac_iters=320,
        pnp_iters=320,
        verify_steps=50,
        admit_loss_thresh=0.28,
        local_world_size=48,
        local_world_overlap=6,
        frontier_max_eval=10,
        wave_admit_size=4,
        ba_window_size=16,
        ba_global_interval=20,
        addr_dim=24,
        spec_dim=48,
        omega_rank=8,
        num_experts=4,
        top_k_experts=2,
        max_gaussians=1_000_000,
        use_sparse_delta=False,
        frustum_cull_latent=True,
        num_spatial_blocks=0,
        block_max_gaussians=500_000,
        block_halo_ratio=0.20,
        depth_chunk=64,
        consolidation_steps=3000,
        adc_interval=100,
        adc_until_step=2200,
        reciprocal_interval=80,
        reciprocal_pairs=32,
        witness_interval=30,
        witness_views=4,
        opacity_reset_interval=700,
        ckpt_interval=300,
    ),
    "massive_scene": JSTP3DGSConfig(
        max_images=0,
        image_width=1280,
        image_height=854,
        streaming_data=True,
        cache_ram_mb=8192,
        compact_encoded_views=True,
        feat_dim=64,
        sensory_steps=400,
        sensory_batch=8,
        top_k_neighbors=14,
        beam_width=3,
        max_matches_per_pair=768,
        min_inliers=20,
        ransac_iters=384,
        pnp_iters=384,
        verify_steps=60,
        admit_loss_thresh=0.28,
        local_world_size=48,
        local_world_overlap=6,
        frontier_max_eval=12,
        wave_admit_size=6,
        ba_window_size=16,
        ba_global_interval=24,
        addr_dim=24,
        spec_dim=48,
        omega_rank=8,
        num_experts=4,
        top_k_experts=2,
        max_gaussians=5_000_000,
        use_sparse_delta=False,
        frustum_cull_latent=True,
        num_spatial_blocks=0,
        block_max_gaussians=600_000,
        block_halo_ratio=0.20,
        depth_chunk=64,
        consolidation_steps=4000,
        adc_interval=100,
        adc_until_step=3000,
        reciprocal_interval=100,
        reciprocal_pairs=32,
        witness_interval=35,
        witness_views=4,
        opacity_reset_interval=800,
        ckpt_interval=400,
    ),
}


def get_preset_config(name: str = "low_gpu") -> JSTP3DGSConfig:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; expected one of {tuple(PRESETS)}")
    return PRESETS[name]
