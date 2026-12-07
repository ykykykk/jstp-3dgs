"""Training subsystem: dual-backend renderer, DirectSurfel-2DGS MVS seeding, adaptive growth & SceneTrainer."""
from .block_engine import SpatialBlockEngine
from .direct_surfel import build_direct_surfel_seed, residual_guided_surfel_reseed
from .growth import (
    apply_unified_growth_step,
    compute_binomial_relocation_state,
    inject_mcmc_position_noise,
    preserve_adam_after_adc,
    reset_adam_rows,
)
from .losses import (
    compute_batch_loss,
    compute_view_loss,
    concat_context_gaussians,
    track_reprojection_anchor_loss,
)
from .renderer import (
    C0,
    BatchRenderOutput,
    RenderOutput,
    _gsplat_available,
    check_gsplat_parity,
    eval_sh,
    get_backend_diagnostics,
    photometric_loss,
    photometric_loss_batch,
    psnr_from_rgb,
    render_gaussians,
    render_gaussians_batch,
    render_gaussians_tiled,
)
from .trainer import ConsolidationReport, SceneTrainer

__all__ = [
    "BatchRenderOutput",
    "C0",
    "ConsolidationReport",
    "RenderOutput",
    "SceneTrainer",
    "SpatialBlockEngine",
    "_gsplat_available",
    "apply_unified_growth_step",
    "build_direct_surfel_seed",
    "check_gsplat_parity",
    "compute_batch_loss",
    "compute_binomial_relocation_state",
    "compute_view_loss",
    "concat_context_gaussians",
    "eval_sh",
    "get_backend_diagnostics",
    "inject_mcmc_position_noise",
    "photometric_loss",
    "photometric_loss_batch",
    "preserve_adam_after_adc",
    "psnr_from_rgb",
    "render_gaussians",
    "render_gaussians_batch",
    "render_gaussians_tiled",
    "reset_adam_rows",
    "residual_guided_surfel_reseed",
    "track_reprojection_anchor_loss",
]
