"""Zero-COLMAP, zero-pretrained-weights pure-geometry CCR-SfM + DirectSurfel + Multi-Block 3DGS/2DGS + GPU-Direct-TSDF Pipeline (v3.2)."""
from .config import PRESETS, JSTP3DGSConfig, get_preset_config
from .core.data import ImageItem, ImageSet, StreamingImageStore, load_image_set
from .field import ExplicitGaussianField
from .sfm import WorldGraphAligner
from .train import ConsolidationReport, SceneTrainer, SpatialBlockEngine

__all__ = [
    "ConsolidationReport",
    "ExplicitGaussianField",
    "ImageItem",
    "ImageSet",
    "JSTP3DGSConfig",
    "PRESETS",
    "SceneTrainer",
    "SpatialBlockEngine",
    "StreamingImageStore",
    "WorldGraphAligner",
    "get_preset_config",
    "load_image_set",
]
