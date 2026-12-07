"""Zero-COLMAP, zero-pretrained-weights pure-geometry 2DGS/3DGS + Isaac Sim Real-to-Sim Pipeline (v2.3)."""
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
