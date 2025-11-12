"""
Differential Entropy (DE) feature extraction for EEG signals.

Differential Entropy is widely used in EEG emotion recognition,
particularly in the SEED dataset papers.
"""

import numpy as np
from scipy import signal
from typing import Dict, List, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


class DifferentialEntropyExtractor:
    """
    Differential Entropy feature extractor for EEG signals.
    
    Differential entropy measures the complexity of a signal in different frequency bands.
    It's particularly effective for emotion recognition from EEG signals.
    """
    
    def __init__(
        self,
        frequency_bands: Optional[Dict[str, Tuple[float, float]]] = None,
        sampling_rate: float = 200.0,
        window_length: Optional[int] = None,
        overlap: float = 0.5
    ):
        """
        Initialize DE extractor.
        
        Args:
            frequency_bands: Dictionary mapping band names to (low_freq, high_freq)
            sampling_rate: Sampling rate in Hz
            window_length: Window length for spectral estimation (None for auto)
            overlap: Overlap ratio for windowing
        """
        self.sampling_rate = sampling_rate
        self.window_length = window_length
        self.overlap = overlap
        
        # Default frequency bands for EEG
        if frequency_bands is None:
            self.frequency_bands = {
                'delta': (1, 4),
                'theta': (4, 8),
                'alpha': (8, 14),
                'beta': (14, 31),
                'gamma': (31, 50)
            }
        else:
            self.frequency_bands = frequency_bands
        
        logger.info(f"Initialized DE extractor with bands: {list(self.frequency_bands.keys())}")
    
    def extract_de_single_band(
        self,
        data: np.ndarray,
        low_freq: float,
        high_freq: float,
        axis: int = -1
    ) -> np.ndarray:
        """
        Extract differential entropy for a single frequency band.
        
        Args:
            data: Input EEG data
            low_freq: Low frequency bound
            high_freq: High frequency bound
            axis: Time axis
            
        Returns:
            Differential entropy values
        """
        # Determine window parameters
        if self.window_length is None:
            nperseg = min(256, data.shape[axis] // 4)
        else:
            nperseg = self.window_length
        
        noverlap = int(nperseg * self.overlap)
        
        # Compute power spectral density
        freqs, psd = signal.welch(
            data,
            fs=self.sampling_rate,
            nperseg=nperseg,
            noverlap=noverlap,
            axis=axis
        )
        
        # Find frequency indices for the band
        freq_mask = (freqs >= low_freq) & (freqs <= high_freq)
        
        if not np.any(freq_mask):
            logger.warning(f"No frequencies found in band [{low_freq}, {high_freq}] Hz")
            return np.zeros(psd.shape[:-1] if axis == -1 else 
                          [s for i, s in enumerate(psd.shape) if i != axis])
        
        # Extract PSD for the frequency band
        band_psd = psd[..., freq_mask] if axis == -1 else \
                   np.take(psd, np.where(freq_mask)[0], axis=axis)
        
        # Compute differential entropy
        # DE = 0.5 * log(2 * pi * e * variance)
        # For PSD, we integrate over frequency to get power (variance)
        if axis == -1:
            band_power = np.trapz(band_psd, freqs[freq_mask], axis=-1)
        else:
            band_power = np.trapz(band_psd, freqs[freq_mask], axis=axis)
        
        # Avoid log of zero or negative values
        band_power = np.maximum(band_power, 1e-12)
        
        # Compute differential entropy
        de = 0.5 * np.log(2 * np.pi * np.e * band_power)
        
        return de
    
    def extract_de_all_bands(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract differential entropy for all frequency bands.
        
        Args:
            data: Input EEG data
            axis: Time axis
            
        Returns:
            Dictionary mapping band names to DE values
        """
        de_features = {}
        
        for band_name, (low_freq, high_freq) in self.frequency_bands.items():
            de_features[band_name] = self.extract_de_single_band(
                data, low_freq, high_freq, axis
            )
        
        return de_features
    
    def extract_de_matrix(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> np.ndarray:
        """
        Extract DE features as a matrix.
        
        Args:
            data: Input EEG data of shape (..., n_channels, n_samples)
            axis: Time axis
            
        Returns:
            DE feature matrix of shape (..., n_channels, n_bands)
        """
        de_features = self.extract_de_all_bands(data, axis)
        
        # Stack features into matrix
        feature_list = []
        for band_name in sorted(self.frequency_bands.keys()):
            feature_list.append(de_features[band_name])
        
        # Stack along new axis (last axis)
        de_matrix = np.stack(feature_list, axis=-1)
        
        return de_matrix
    
    def extract_de_vector(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> np.ndarray:
        """
        Extract DE features as a flattened vector.
        
        Args:
            data: Input EEG data
            axis: Time axis
            
        Returns:
            Flattened DE feature vector
        """
        de_matrix = self.extract_de_matrix(data, axis)
        
        # Flatten the last two dimensions (channels and bands)
        original_shape = de_matrix.shape
        if len(original_shape) >= 2:
            new_shape = original_shape[:-2] + (-1,)
            de_vector = de_matrix.reshape(new_shape)
        else:
            de_vector = de_matrix.flatten()
        
        return de_vector
    
    def extract_asymmetry_features(
        self,
        data: np.ndarray,
        channel_pairs: List[Tuple[int, int]],
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract asymmetry features between channel pairs.
        
        Args:
            data: Input EEG data of shape (..., n_channels, n_samples)
            channel_pairs: List of (left_channel, right_channel) index pairs
            axis: Time axis
            
        Returns:
            Dictionary of asymmetry features for each band
        """
        de_features = self.extract_de_all_bands(data, axis)
        asymmetry_features = {}
        
        for band_name, de_values in de_features.items():
            asymmetry_list = []
            
            for left_ch, right_ch in channel_pairs:
                # Compute asymmetry as difference: left - right
                if data.ndim == 2:  # (n_channels, n_samples)
                    asymmetry = de_values[left_ch] - de_values[right_ch]
                elif data.ndim == 3:  # (n_trials, n_channels, n_samples)
                    asymmetry = de_values[:, left_ch] - de_values[:, right_ch]
                else:
                    # General case
                    left_slice = tuple(slice(None) if i != -2 else left_ch 
                                     for i in range(data.ndim))
                    right_slice = tuple(slice(None) if i != -2 else right_ch 
                                      for i in range(data.ndim))
                    asymmetry = de_values[left_slice] - de_values[right_slice]
                
                asymmetry_list.append(asymmetry)
            
            asymmetry_features[band_name] = np.array(asymmetry_list)
        
        return asymmetry_features
    
    def extract_relative_de(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract relative differential entropy (normalized by total power).
        
        Args:
            data: Input EEG data
            axis: Time axis
            
        Returns:
            Dictionary of relative DE features
        """
        de_features = self.extract_de_all_bands(data, axis)
        
        # Compute total DE across all bands
        total_de = np.zeros_like(list(de_features.values())[0])
        for de_values in de_features.values():
            total_de += np.exp(de_values)  # Convert back to power, sum, then log
        
        total_de = np.log(total_de)
        
        # Compute relative DE
        relative_de = {}
        for band_name, de_values in de_features.items():
            relative_de[band_name] = de_values - total_de
        
        return relative_de
    
    def extract_de_ratios(
        self,
        data: np.ndarray,
        ratio_pairs: List[Tuple[str, str]],
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract DE ratios between frequency bands.
        
        Args:
            data: Input EEG data
            ratio_pairs: List of (numerator_band, denominator_band) pairs
            axis: Time axis
            
        Returns:
            Dictionary of DE ratio features
        """
        de_features = self.extract_de_all_bands(data, axis)
        ratio_features = {}
        
        for num_band, den_band in ratio_pairs:
            if num_band in de_features and den_band in de_features:
                # Compute ratio in log space (difference of logs)
                ratio_name = f"{num_band}_{den_band}_ratio"
                ratio_features[ratio_name] = (
                    de_features[num_band] - de_features[den_band]
                )
            else:
                logger.warning(f"Band not found for ratio: {num_band}/{den_band}")
        
        return ratio_features
    
    def extract_comprehensive_features(
        self,
        data: np.ndarray,
        channel_pairs: Optional[List[Tuple[int, int]]] = None,
        ratio_pairs: Optional[List[Tuple[str, str]]] = None,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract comprehensive DE-based features.
        
        Args:
            data: Input EEG data
            channel_pairs: Channel pairs for asymmetry features
            ratio_pairs: Band pairs for ratio features
            axis: Time axis
            
        Returns:
            Dictionary of all DE features
        """
        all_features = {}
        
        # Basic DE features
        de_features = self.extract_de_all_bands(data, axis)
        all_features.update(de_features)
        
        # Relative DE features
        relative_de = self.extract_relative_de(data, axis)
        for band_name, values in relative_de.items():
            all_features[f"{band_name}_relative"] = values
        
        # Asymmetry features
        if channel_pairs:
            asymmetry_features = self.extract_asymmetry_features(
                data, channel_pairs, axis
            )
            for band_name, values in asymmetry_features.items():
                all_features[f"{band_name}_asymmetry"] = values
        
        # Ratio features
        if ratio_pairs:
            ratio_features = self.extract_de_ratios(data, ratio_pairs, axis)
            all_features.update(ratio_features)
        
        return all_features
    
    def get_feature_names(
        self,
        n_channels: int,
        include_asymmetry: bool = False,
        n_asymmetry_pairs: int = 0,
        include_ratios: bool = False,
        n_ratio_pairs: int = 0
    ) -> List[str]:
        """
        Get feature names for the extracted features.
        
        Args:
            n_channels: Number of EEG channels
            include_asymmetry: Whether asymmetry features are included
            n_asymmetry_pairs: Number of asymmetry pairs
            include_ratios: Whether ratio features are included
            n_ratio_pairs: Number of ratio pairs
            
        Returns:
            List of feature names
        """
        feature_names = []
        
        # Basic DE features
        for band_name in sorted(self.frequency_bands.keys()):
            for ch in range(n_channels):
                feature_names.append(f"DE_{band_name}_ch{ch}")
        
        # Relative DE features
        for band_name in sorted(self.frequency_bands.keys()):
            for ch in range(n_channels):
                feature_names.append(f"DE_{band_name}_relative_ch{ch}")
        
        # Asymmetry features
        if include_asymmetry:
            for band_name in sorted(self.frequency_bands.keys()):
                for pair_idx in range(n_asymmetry_pairs):
                    feature_names.append(f"DE_{band_name}_asymmetry_pair{pair_idx}")
        
        # Ratio features
        if include_ratios:
            for pair_idx in range(n_ratio_pairs):
                feature_names.append(f"DE_ratio_{pair_idx}")
        
        return feature_names


def compute_de_from_psd(psd: np.ndarray, freqs: np.ndarray) -> float:
    """
    Compute differential entropy from power spectral density.
    
    Args:
        psd: Power spectral density values
        freqs: Frequency values
        
    Returns:
        Differential entropy value
    """
    # Integrate PSD to get total power
    total_power = np.trapz(psd, freqs)
    
    # Avoid log of zero
    total_power = max(total_power, 1e-12)
    
    # Compute differential entropy
    de = 0.5 * np.log(2 * np.pi * np.e * total_power)
    
    return de


def get_standard_asymmetry_pairs() -> List[Tuple[int, int]]:
    """
    Get standard asymmetry channel pairs for SEED dataset.
    
    Returns:
        List of (left_channel, right_channel) index pairs
    """
    # Standard asymmetry pairs based on SEED channel layout
    # These are approximate indices - adjust based on actual channel layout
    asymmetry_pairs = [
        (5, 13),   # F7-F8
        (7, 11),   # F3-F4
        (23, 31),  # T7-T8
        (24, 29),  # C3-C4
        (41, 47),  # P7-P8
        (42, 45),  # P3-P4
        (58, 60),  # O1-O2
    ]
    
    return asymmetry_pairs


def get_standard_ratio_pairs() -> List[Tuple[str, str]]:
    """
    Get standard frequency band ratio pairs.
    
    Returns:
        List of (numerator_band, denominator_band) pairs
    """
    ratio_pairs = [
        ('alpha', 'beta'),
        ('theta', 'alpha'),
        ('beta', 'gamma'),
        ('alpha', 'theta'),
        ('gamma', 'beta')
    ]
    
    return ratio_pairs