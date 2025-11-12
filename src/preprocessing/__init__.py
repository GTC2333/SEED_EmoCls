"""
EEG signal preprocessing module.
"""

from .filters import BandpassFilter, NotchFilter, FilterBank
from .artifacts import ICADenoiser, SSPDenoiser
from .segmentation import EEGSegmenter
from .normalization import EEGNormalizer
from .preprocessing_pipeline import PreprocessingPipeline

__all__ = [
    "BandpassFilter", "NotchFilter", "FilterBank",
    "ICADenoiser", "SSPDenoiser",
    "EEGSegmenter", "EEGNormalizer", "PreprocessingPipeline"
]