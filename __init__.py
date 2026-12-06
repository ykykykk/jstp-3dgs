"""JSTP-native zero-COLMAP, zero-3D-GT 3D Gaussian Splatting (v1.0)."""
from .config import PRESETS, JSTP3DGSConfig, get_preset_config
from .core.data import ImageItem, ImageSet, StreamingImageStore, load_image_set
from .field import AnchorLatentGaussianField, ExplicitGaussianField
from .sfm import WorldGraphAligner
from .train import ConsolidationReport, SceneTrainer, SpatialBlockEngine

__all__ = [
    "AnchorLatentGaussianField",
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
