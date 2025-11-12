"""
SEED EEG Emotion Classification Package

A comprehensive toolkit for EEG-based emotion recognition using the SEED dataset.
"""

__version__ = "0.1.0"
__author__ = "SEED EEG Emotion Classification Team"

from . import data
from . import models
from . import preprocessing
from . import features
from . import utils

__all__ = ["data", "models", "preprocessing", "features", "utils"]