"""
Complete preprocessing pipeline for EEG data.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Union, Any
import logging

from .filters import BandpassFilter, NotchFilter, FilterBank
from .artifacts import ICADenoiser, SSPDenoiser, detect_bad_channels, interpolate_bad_channels
from .segmentation import EEGSegmenter, EventBasedSegmenter
from .normalization import EEGNormalizer, apply_car, apply_laplacian, remove_baseline

logger = logging.getLogger(__name__)


class PreprocessingPipeline:
    """
    Complete preprocessing pipeline for EEG data.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize preprocessing pipeline.
        
        Args:
            config: Configuration dictionary with preprocessing parameters
        """
        self.config = config
        self.steps = []
        self.fitted_components = {}
        
        # Build pipeline from config
        self._build_pipeline()
        
        logger.info(f"Initialized preprocessing pipeline with {len(self.steps)} steps")
    
    def _build_pipeline(self):
        """Build preprocessing pipeline from configuration."""
        config = self.config
        
        # 1. Bad channel detection and interpolation
        if config.get('bad_channels', {}).get('enabled', False):
            self.steps.append(('bad_channels', self._process_bad_channels))
        
        # 2. Filtering
        if config.get('filter', {}).get('enabled', True):
            self.steps.append(('filter', self._apply_filters))
        
        # 3. Artifact removal
        if config.get('artifact_removal', {}).get('enabled', False):
            self.steps.append(('artifacts', self._remove_artifacts))
        
        # 4. Spatial filtering
        if config.get('spatial_filter', {}).get('enabled', False):
            self.steps.append(('spatial', self._apply_spatial_filter))
        
        # 5. Segmentation
        if config.get('segmentation', {}).get('enabled', True):
            self.steps.append(('segmentation', self._segment_data))
        
        # 6. Baseline correction
        if config.get('baseline', {}).get('enabled', False):
            self.steps.append(('baseline', self._remove_baseline))
        
        # 7. Normalization
        if config.get('normalization', {}).get('enabled', True):
            self.steps.append(('normalization', self._normalize_data))
    
    def _process_bad_channels(self, data: np.ndarray, **kwargs) -> np.ndarray:
        """Process bad channels."""
        bad_ch_config = self.config.get('bad_channels', {})
        
        # Detect bad channels
        bad_channels = detect_bad_channels(
            data,
            method=bad_ch_config.get('detection_method', 'variance'),
            threshold=bad_ch_config.get('threshold', 3.0),
            channel_names=kwargs.get('channel_names')
        )
        
        # Interpolate bad channels
        if bad_channels:
            data = interpolate_bad_channels(
                data,
                bad_channels,
                method=bad_ch_config.get('interpolation_method', 'spline')
            )
        
        return data
    
    def _apply_filters(self, data: np.ndarray, **kwargs) -> np.ndarray:
        """Apply filtering."""
        filter_config = self.config.get('filter', {})
        sampling_rate = kwargs.get('sampling_rate', 200.0)
        
        # Bandpass filter
        if 'low_freq' in filter_config and 'high_freq' in filter_config:
            if 'bandpass_filter' not in self.fitted_components:
                self.fitted_components['bandpass_filter'] = BandpassFilter(
                    low_freq=filter_config['low_freq'],
                    high_freq=filter_config['high_freq'],
                    sampling_rate=sampling_rate,
                    filter_type=filter_config.get('filter_type', 'butterworth'),
                    order=filter_config.get('order', 4)
                )
            
            data = self.fitted_components['bandpass_filter'].apply(data, axis=-1)
        
        # Notch filter
        if 'notch_freq' in filter_config:
            if 'notch_filter' not in self.fitted_components:
                self.fitted_components['notch_filter'] = NotchFilter(
                    notch_freq=filter_config['notch_freq'],
                    sampling_rate=sampling_rate,
                    quality_factor=filter_config.get('quality_factor', 30.0)
                )
            
            data = self.fitted_components['notch_filter'].apply(data, axis=-1)
        
        return data
    
    def _remove_artifacts(self, data: np.ndarray, **kwargs) -> np.ndarray:
        """Remove artifacts."""
        artifact_config = self.config.get('artifact_removal', {})
        method = artifact_config.get('method', 'ica')
        
        if method == 'ica':
            if 'ica_denoiser' not in self.fitted_components:
                self.fitted_components['ica_denoiser'] = ICADenoiser(
                    n_components=artifact_config.get('n_components', 20),
                    random_state=artifact_config.get('random_state', 42)
                )
            
            data = self.fitted_components['ica_denoiser'].apply(data)
        
        elif method == 'ssp':
            if 'ssp_denoiser' not in self.fitted_components:
                self.fitted_components['ssp_denoiser'] = SSPDenoiser(
                    n_projectors=artifact_config.get('n_projectors', 3)
                )
            
            data = self.fitted_components['ssp_denoiser'].apply(data)
        
        return data
    
    def _apply_spatial_filter(self, data: np.ndarray, **kwargs) -> np.ndarray:
        """Apply spatial filtering."""
        spatial_config = self.config.get('spatial_filter', {})
        method = spatial_config.get('method', 'car')
        
        if method == 'car':
            data = apply_car(data, axis=0)
        
        elif method == 'laplacian':
            channel_positions = kwargs.get('channel_positions')
            channel_names = kwargs.get('channel_names')
            
            if channel_positions and channel_names:
                data = apply_laplacian(data, channel_positions, channel_names, axis=0)
            else:
                logger.warning("Channel positions required for Laplacian filter, skipping")
        
        return data
    
    def _segment_data(self, data: np.ndarray, **kwargs) -> np.ndarray:
        """Segment data."""
        seg_config = self.config.get('segmentation', {})
        sampling_rate = kwargs.get('sampling_rate', 200.0)
        
        if 'segmenter' not in self.fitted_components:
            self.fitted_components['segmenter'] = EEGSegmenter(
                window_size=seg_config.get('window_size', 4.0),
                overlap=seg_config.get('overlap', 0.5),
                sampling_rate=sampling_rate
            )
        
        # Check if we have labels
        labels = kwargs.get('labels')
        if labels is not None:
            segments, segment_labels = self.fitted_components['segmenter'].segment_with_labels(
                data, labels, axis=-1
            )
            return segments, segment_labels
        else:
            segments = self.fitted_components['segmenter'].segment_signal(data, axis=-1)
            return segments
    
    def _remove_baseline(self, data: np.ndarray, **kwargs) -> np.ndarray:
        """Remove baseline."""
        baseline_config = self.config.get('baseline', {})
        
        baseline_period = baseline_config.get('period')
        if baseline_period is None:
            # Use first 10% of data as baseline
            baseline_length = int(0.1 * data.shape[-1])
            baseline_period = (0, baseline_length)
        
        data = remove_baseline(
            data,
            baseline_period,
            method=baseline_config.get('method', 'mean'),
            axis=-1
        )
        
        return data
    
    def _normalize_data(self, data: np.ndarray, **kwargs) -> np.ndarray:
        """Normalize data."""
        norm_config = self.config.get('normalization', {})
        
        if 'normalizer' not in self.fitted_components:
            self.fitted_components['normalizer'] = EEGNormalizer(
                method=norm_config.get('method', 'z_score'),
                axis=norm_config.get('axis', -1),
                per_channel=norm_config.get('per_channel', True)
            )
        
        # Handle segmented data
        if data.ndim > 2:  # Segmented data
            original_shape = data.shape
            # Reshape to (n_channels, n_samples)
            data_reshaped = data.reshape(original_shape[0], -1)
            
            # Normalize
            data_normalized = self.fitted_components['normalizer'].fit_transform(data_reshaped)
            
            # Reshape back
            data = data_normalized.reshape(original_shape)
        else:
            data = self.fitted_components['normalizer'].fit_transform(data)
        
        return data
    
    def fit(self, data: np.ndarray, **kwargs) -> 'PreprocessingPipeline':
        """
        Fit preprocessing pipeline to data.
        
        Args:
            data: Input EEG data
            **kwargs: Additional parameters (sampling_rate, channel_names, etc.)
            
        Returns:
            Self
        """
        logger.info("Fitting preprocessing pipeline")
        
        # Process data through pipeline to fit components
        processed_data = data.copy()
        
        for step_name, step_func in self.steps:
            if step_name == 'segmentation':
                # Special handling for segmentation
                result = step_func(processed_data, **kwargs)
                if isinstance(result, tuple):
                    processed_data, _ = result
                else:
                    processed_data = result
            else:
                processed_data = step_func(processed_data, **kwargs)
        
        logger.info("Preprocessing pipeline fitted successfully")
        
        return self
    
    def transform(self, data: np.ndarray, **kwargs) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Apply preprocessing pipeline to data.
        
        Args:
            data: Input EEG data
            **kwargs: Additional parameters
            
        Returns:
            Processed data (and labels if provided)
        """
        processed_data = data.copy()
        labels = kwargs.get('labels')
        
        for step_name, step_func in self.steps:
            if step_name == 'segmentation':
                # Special handling for segmentation
                result = step_func(processed_data, **kwargs)
                if isinstance(result, tuple):
                    processed_data, labels = result
                    kwargs['labels'] = labels  # Update labels for subsequent steps
                else:
                    processed_data = result
            else:
                processed_data = step_func(processed_data, **kwargs)
        
        if labels is not None:
            return processed_data, labels
        else:
            return processed_data
    
    def fit_transform(self, data: np.ndarray, **kwargs) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Fit pipeline and transform data in one step.
        
        Args:
            data: Input EEG data
            **kwargs: Additional parameters
            
        Returns:
            Processed data (and labels if provided)
        """
        self.fit(data, **kwargs)
        return self.transform(data, **kwargs)
    
    def get_pipeline_info(self) -> Dict[str, Any]:
        """
        Get information about the preprocessing pipeline.
        
        Returns:
            Dictionary with pipeline information
        """
        info = {
            'steps': [step_name for step_name, _ in self.steps],
            'fitted_components': list(self.fitted_components.keys()),
            'config': self.config
        }
        
        return info
    
    def save_pipeline(self, filepath: str):
        """
        Save preprocessing pipeline to file.
        
        Args:
            filepath: Path to save pipeline
        """
        import pickle
        
        pipeline_data = {
            'config': self.config,
            'fitted_components': self.fitted_components
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(pipeline_data, f)
        
        logger.info(f"Saved preprocessing pipeline to {filepath}")
    
    @classmethod
    def load_pipeline(cls, filepath: str) -> 'PreprocessingPipeline':
        """
        Load preprocessing pipeline from file.
        
        Args:
            filepath: Path to load pipeline from
            
        Returns:
            Loaded preprocessing pipeline
        """
        import pickle
        
        with open(filepath, 'rb') as f:
            pipeline_data = pickle.load(f)
        
        # Create new pipeline
        pipeline = cls(pipeline_data['config'])
        pipeline.fitted_components = pipeline_data['fitted_components']
        
        logger.info(f"Loaded preprocessing pipeline from {filepath}")
        
        return pipeline


def create_default_pipeline(
    sampling_rate: float = 200.0,
    low_freq: float = 1.0,
    high_freq: float = 75.0,
    notch_freq: float = 50.0,
    window_size: float = 4.0,
    overlap: float = 0.5,
    normalization_method: str = 'z_score'
) -> PreprocessingPipeline:
    """
    Create a default preprocessing pipeline for SEED dataset.
    
    Args:
        sampling_rate: Sampling rate in Hz
        low_freq: Low cutoff frequency for bandpass filter
        high_freq: High cutoff frequency for bandpass filter
        notch_freq: Notch filter frequency
        window_size: Segmentation window size in seconds
        overlap: Segmentation overlap ratio
        normalization_method: Normalization method
        
    Returns:
        Configured preprocessing pipeline
    """
    config = {
        'filter': {
            'enabled': True,
            'low_freq': low_freq,
            'high_freq': high_freq,
            'notch_freq': notch_freq,
            'filter_type': 'butterworth',
            'order': 4,
            'quality_factor': 30.0
        },
        'artifact_removal': {
            'enabled': False,  # Disabled by default for SEED dataset
            'method': 'ica',
            'n_components': 20
        },
        'spatial_filter': {
            'enabled': False,  # Disabled by default
            'method': 'car'
        },
        'segmentation': {
            'enabled': True,
            'window_size': window_size,
            'overlap': overlap
        },
        'baseline': {
            'enabled': False  # Disabled by default for SEED dataset
        },
        'normalization': {
            'enabled': True,
            'method': normalization_method,
            'axis': -1,
            'per_channel': True
        }
    }
    
    return PreprocessingPipeline(config)