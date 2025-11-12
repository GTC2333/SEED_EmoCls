"""
Comprehensive feature extractor for EEG signals.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Union, Any
import logging

from .differential_entropy import DifferentialEntropyExtractor
from .power_spectral_density import PSDExtractor
from .time_domain import TimeDomainExtractor

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    Comprehensive feature extractor combining multiple feature types.
    """
    
    def __init__(
        self,
        config: Dict[str, Any],
        sampling_rate: float = 200.0
    ):
        """
        Initialize comprehensive feature extractor.
        
        Args:
            config: Configuration dictionary
            sampling_rate: Sampling rate in Hz
        """
        self.config = config
        self.sampling_rate = sampling_rate
        self.extractors = {}
        
        # Initialize extractors based on config
        self._initialize_extractors()
        
        logger.info(f"Initialized feature extractor with: {list(self.extractors.keys())}")
    
    def _initialize_extractors(self):
        """Initialize feature extractors based on configuration."""
        config = self.config
        
        # Differential Entropy extractor
        if config.get('de', {}).get('enabled', True):
            de_config = config.get('de', {})
            frequency_bands = None
            
            if 'bands' in de_config:
                frequency_bands = {
                    band: tuple(freq_range) 
                    for band, freq_range in de_config['bands'].items()
                }
            
            self.extractors['de'] = DifferentialEntropyExtractor(
                frequency_bands=frequency_bands,
                sampling_rate=self.sampling_rate,
                window_length=de_config.get('window_length'),
                overlap=de_config.get('overlap', 0.5)
            )
        
        # PSD extractor
        if config.get('psd', {}).get('enabled', True):
            psd_config = config.get('psd', {})
            frequency_bands = None
            
            if 'bands' in psd_config:
                frequency_bands = {
                    band: tuple(freq_range) 
                    for band, freq_range in psd_config['bands'].items()
                }
            
            self.extractors['psd'] = PSDExtractor(
                frequency_bands=frequency_bands,
                sampling_rate=self.sampling_rate,
                method=psd_config.get('method', 'welch'),
                nperseg=psd_config.get('nperseg'),
                noverlap=psd_config.get('noverlap'),
                nfft=psd_config.get('nfft')
            )
        
        # Time domain extractor
        if config.get('time_domain', {}).get('enabled', True):
            self.extractors['time_domain'] = TimeDomainExtractor(
                sampling_rate=self.sampling_rate
            )
    
    def extract_features(
        self,
        data: np.ndarray,
        feature_types: Optional[List[str]] = None,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract features from EEG data.
        
        Args:
            data: Input EEG data
            feature_types: List of feature types to extract (None for all)
            axis: Time axis
            
        Returns:
            Dictionary of extracted features
        """
        if feature_types is None:
            feature_types = list(self.extractors.keys())
        
        all_features = {}
        
        for feature_type in feature_types:
            if feature_type not in self.extractors:
                logger.warning(f"Feature type '{feature_type}' not available")
                continue
            
            try:
                if feature_type == 'de':
                    features = self._extract_de_features(data, axis)
                elif feature_type == 'psd':
                    features = self._extract_psd_features(data, axis)
                elif feature_type == 'time_domain':
                    features = self._extract_time_domain_features(data, axis)
                else:
                    logger.warning(f"Unknown feature type: {feature_type}")
                    continue
                
                # Add prefix to feature names
                prefixed_features = {
                    f"{feature_type}_{name}": values 
                    for name, values in features.items()
                }
                all_features.update(prefixed_features)
                
            except Exception as e:
                logger.error(f"Error extracting {feature_type} features: {e}")
        
        return all_features
    
    def _extract_de_features(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """Extract DE features."""
        de_config = self.config.get('de', {})
        extractor = self.extractors['de']
        
        if de_config.get('comprehensive', False):
            # Extract comprehensive DE features
            channel_pairs = de_config.get('channel_pairs')
            ratio_pairs = de_config.get('ratio_pairs')
            
            features = extractor.extract_comprehensive_features(
                data, channel_pairs, ratio_pairs, axis
            )
        else:
            # Extract basic DE features
            features = extractor.extract_de_all_bands(data, axis)
        
        return features
    
    def _extract_psd_features(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """Extract PSD features."""
        psd_config = self.config.get('psd', {})
        extractor = self.extractors['psd']
        
        if psd_config.get('comprehensive', False):
            # Extract comprehensive PSD features
            ratio_pairs = psd_config.get('ratio_pairs')
            
            features = extractor.extract_comprehensive_features(
                data, ratio_pairs, axis
            )
        else:
            # Extract basic PSD features
            features = extractor.extract_band_power(data, axis)
        
        return features
    
    def _extract_time_domain_features(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """Extract time domain features."""
        td_config = self.config.get('time_domain', {})
        extractor = self.extractors['time_domain']
        
        # Get configuration options
        include_ar = td_config.get('include_ar', True)
        ar_order = td_config.get('ar_order', 4)
        include_fractal = td_config.get('include_fractal', True)
        include_entropy = td_config.get('include_entropy', True)
        
        features = extractor.extract_comprehensive_features(
            data, axis, include_ar, ar_order, include_fractal, include_entropy
        )
        
        return features
    
    def extract_feature_matrix(
        self,
        data: np.ndarray,
        feature_types: Optional[List[str]] = None,
        axis: int = -1
    ) -> np.ndarray:
        """
        Extract features as a concatenated matrix.
        
        Args:
            data: Input EEG data
            feature_types: List of feature types to extract
            axis: Time axis
            
        Returns:
            Feature matrix
        """
        features = self.extract_features(data, feature_types, axis)
        
        # Concatenate all features
        feature_vectors = []
        for feature_name in sorted(features.keys()):
            feature_values = features[feature_name]
            
            # Flatten if necessary
            if feature_values.ndim > 1:
                feature_values = feature_values.flatten()
            elif feature_values.ndim == 0:
                feature_values = np.array([feature_values])
            
            feature_vectors.append(feature_values)
        
        # Stack features
        if feature_vectors:
            feature_matrix = np.concatenate(feature_vectors)
        else:
            feature_matrix = np.array([])
        
        return feature_matrix
    
    def extract_features_batch(
        self,
        data_batch: np.ndarray,
        feature_types: Optional[List[str]] = None,
        axis: int = -1
    ) -> np.ndarray:
        """
        Extract features from a batch of data.
        
        Args:
            data_batch: Batch of EEG data with shape (batch_size, n_channels, n_samples)
            feature_types: List of feature types to extract
            axis: Time axis
            
        Returns:
            Feature matrix with shape (batch_size, n_features)
        """
        batch_size = data_batch.shape[0]
        feature_matrices = []
        
        for i in range(batch_size):
            features = self.extract_feature_matrix(
                data_batch[i], feature_types, axis
            )
            feature_matrices.append(features)
        
        # Stack into batch
        if feature_matrices:
            batch_features = np.stack(feature_matrices, axis=0)
        else:
            batch_features = np.empty((batch_size, 0))
        
        return batch_features
    
    def get_feature_names(
        self,
        n_channels: int,
        feature_types: Optional[List[str]] = None
    ) -> List[str]:
        """
        Get names of all extracted features.
        
        Args:
            n_channels: Number of EEG channels
            feature_types: List of feature types
            
        Returns:
            List of feature names
        """
        if feature_types is None:
            feature_types = list(self.extractors.keys())
        
        all_feature_names = []
        
        for feature_type in feature_types:
            if feature_type not in self.extractors:
                continue
            
            if feature_type == 'de':
                de_config = self.config.get('de', {})
                extractor = self.extractors['de']
                
                if de_config.get('comprehensive', False):
                    # Get comprehensive feature names
                    channel_pairs = de_config.get('channel_pairs', [])
                    ratio_pairs = de_config.get('ratio_pairs', [])
                    
                    names = extractor.get_feature_names(
                        n_channels,
                        include_asymmetry=len(channel_pairs) > 0,
                        n_asymmetry_pairs=len(channel_pairs),
                        include_ratios=len(ratio_pairs) > 0,
                        n_ratio_pairs=len(ratio_pairs)
                    )
                else:
                    # Basic DE feature names
                    names = []
                    for band_name in sorted(extractor.frequency_bands.keys()):
                        for ch in range(n_channels):
                            names.append(f"DE_{band_name}_ch{ch}")
            
            elif feature_type == 'psd':
                psd_config = self.config.get('psd', {})
                extractor = self.extractors['psd']
                
                if psd_config.get('comprehensive', False):
                    ratio_pairs = psd_config.get('ratio_pairs', [])
                    names = extractor.get_feature_names(
                        n_channels,
                        include_ratios=len(ratio_pairs) > 0,
                        n_ratio_pairs=len(ratio_pairs)
                    )
                else:
                    # Basic PSD feature names
                    names = []
                    for band_name in sorted(extractor.frequency_bands.keys()):
                        for ch in range(n_channels):
                            names.append(f"PSD_{band_name}_ch{ch}")
            
            elif feature_type == 'time_domain':
                td_config = self.config.get('time_domain', {})
                extractor = self.extractors['time_domain']
                
                names = extractor.get_feature_names(
                    n_channels,
                    include_ar=td_config.get('include_ar', True),
                    ar_order=td_config.get('ar_order', 4),
                    include_fractal=td_config.get('include_fractal', True),
                    include_entropy=td_config.get('include_entropy', True)
                )
            
            else:
                names = []
            
            # Add prefix
            prefixed_names = [f"{feature_type}_{name}" for name in names]
            all_feature_names.extend(prefixed_names)
        
        return all_feature_names
    
    def get_feature_info(self) -> Dict[str, Any]:
        """
        Get information about the feature extractor.
        
        Returns:
            Dictionary with feature extractor information
        """
        info = {
            'available_extractors': list(self.extractors.keys()),
            'sampling_rate': self.sampling_rate,
            'config': self.config
        }
        
        # Add extractor-specific info
        for name, extractor in self.extractors.items():
            if hasattr(extractor, 'frequency_bands'):
                info[f'{name}_frequency_bands'] = extractor.frequency_bands
        
        return info
    
    def save_extractor(self, filepath: str):
        """
        Save feature extractor configuration.
        
        Args:
            filepath: Path to save configuration
        """
        import pickle
        
        extractor_data = {
            'config': self.config,
            'sampling_rate': self.sampling_rate
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(extractor_data, f)
        
        logger.info(f"Saved feature extractor to {filepath}")
    
    @classmethod
    def load_extractor(cls, filepath: str) -> 'FeatureExtractor':
        """
        Load feature extractor from file.
        
        Args:
            filepath: Path to load from
            
        Returns:
            Loaded feature extractor
        """
        import pickle
        
        with open(filepath, 'rb') as f:
            extractor_data = pickle.load(f)
        
        extractor = cls(
            extractor_data['config'],
            extractor_data['sampling_rate']
        )
        
        logger.info(f"Loaded feature extractor from {filepath}")
        
        return extractor


def create_default_feature_extractor(
    sampling_rate: float = 200.0,
    include_de: bool = True,
    include_psd: bool = True,
    include_time_domain: bool = True
) -> FeatureExtractor:
    """
    Create a default feature extractor for SEED dataset.
    
    Args:
        sampling_rate: Sampling rate in Hz
        include_de: Whether to include DE features
        include_psd: Whether to include PSD features
        include_time_domain: Whether to include time domain features
        
    Returns:
        Configured feature extractor
    """
    config = {}
    
    # DE configuration
    if include_de:
        config['de'] = {
            'enabled': True,
            'bands': {
                'delta': [1, 4],
                'theta': [4, 8],
                'alpha': [8, 14],
                'beta': [14, 31],
                'gamma': [31, 50]
            },
            'comprehensive': False,
            'overlap': 0.5
        }
    
    # PSD configuration
    if include_psd:
        config['psd'] = {
            'enabled': True,
            'bands': {
                'delta': [1, 4],
                'theta': [4, 8],
                'alpha': [8, 14],
                'beta': [14, 31],
                'gamma': [31, 50]
            },
            'method': 'welch',
            'comprehensive': False
        }
    
    # Time domain configuration
    if include_time_domain:
        config['time_domain'] = {
            'enabled': True,
            'include_ar': True,
            'ar_order': 4,
            'include_fractal': True,
            'include_entropy': True
        }
    
    return FeatureExtractor(config, sampling_rate)


def create_seed_optimized_extractor(sampling_rate: float = 200.0) -> FeatureExtractor:
    """
    Create a SEED dataset optimized feature extractor.
    
    Args:
        sampling_rate: Sampling rate in Hz
        
    Returns:
        SEED-optimized feature extractor
    """
    config = {
        'de': {
            'enabled': True,
            'bands': {
                'delta': [1, 4],
                'theta': [4, 8],
                'alpha': [8, 14],
                'beta': [14, 31],
                'gamma': [31, 50]
            },
            'comprehensive': True,
            'channel_pairs': [
                (5, 13), (7, 11), (23, 31), (24, 29),  # Standard asymmetry pairs
                (41, 47), (42, 45), (58, 60)
            ],
            'ratio_pairs': [
                ('alpha', 'beta'), ('theta', 'alpha'), ('beta', 'gamma')
            ],
            'overlap': 0.5
        },
        'psd': {
            'enabled': True,
            'bands': {
                'delta': [1, 4],
                'theta': [4, 8],
                'alpha': [8, 14],
                'beta': [14, 31],
                'gamma': [31, 50]
            },
            'method': 'welch',
            'comprehensive': True,
            'ratio_pairs': [
                ('alpha', 'beta'), ('theta', 'alpha')
            ]
        },
        'time_domain': {
            'enabled': False  # DE and PSD are more important for SEED
        }
    }
    
    return FeatureExtractor(config, sampling_rate)