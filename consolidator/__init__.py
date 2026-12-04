"""Modular Stage 3 JSTP-3DGS consolidation package (MCMC relocation, sync-free losses, block sharding)."""
from .adc_mcmc import (
    apply_mcmc_step,
    compute_binomial_relocation_state,
    inject_mcmc_position_noise,
    preserve_adam_after_adc,
    reset_adam_rows,
)
from .blocks import SpatialBlockConsolidator
from .joint import ConsolidationReport, JointConsolidator, _atomic_torch_save
from .losses import (
    _select_stratified_witnesses,
    compute_batch_loss,
    compute_view_loss,
    reciprocal_trial_write,
)

__all__ = [
    "ConsolidationReport",
    "JointConsolidator",
    "SpatialBlockConsolidator",
    "_atomic_torch_save",
    "_select_stratified_witnesses",
    "apply_mcmc_step",
    "compute_batch_loss",
    "compute_binomial_relocation_state",
    "compute_view_loss",
    "inject_mcmc_position_noise",
    "preserve_adam_after_adc",
    "reciprocal_trial_write",
    "reset_adam_rows",
]
