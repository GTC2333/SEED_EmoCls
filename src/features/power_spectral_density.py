"""
Power Spectral Density (PSD) feature extraction for EEG signals.
"""

import numpy as np
from scipy import signal
from typing import Dict, List, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


class PSDExtractor:
    """
    Power Spectral Density feature extractor for EEG signals.
    """
    
    def __init__(
        self,
        frequency_bands: Optional[Dict[str, Tuple[float, float]]] = None,
        sampling_rate: float = 200.0,
        method: str = 'welch',
        nperseg: Optional[int] = None,
        noverlap: Optional[int] = None,
        nfft: Optional[int] = None
    ):
        """
        Initialize PSD extractor.
        
        Args:
            frequency_bands: Dictionary mapping band names to (low_freq, high_freq)
            sampling_rate: Sampling rate in Hz
            method: PSD estimation method ('welch', 'periodogram', 'multitaper')
            nperseg: Length of each segment for Welch's method
            noverlap: Number of points to overlap between segments
            nfft: Length of the FFT used
        """
        self.sampling_rate = sampling_rate
        self.method = method
        self.nperseg = nperseg
        self.noverlap = noverlap
        self.nfft = nfft
        
        # Default frequency bands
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
        
        logger.info(f"Initialized PSD extractor with method: {method}")
    
    def compute_psd(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute power spectral density.
        
        Args:
            data: Input EEG data
            axis: Time axis
            
        Returns:
            Tuple of (frequencies, psd)
        """
        if self.method == 'welch':
            nperseg = self.nperseg or min(256, data.shape[axis] // 4)
            noverlap = self.noverlap or nperseg // 2
            
            freqs, psd = signal.welch(
                data,
                fs=self.sampling_rate,
                nperseg=nperseg,
                noverlap=noverlap,
                nfft=self.nfft,
                axis=axis
            )
        
        elif self.method == 'periodogram':
            freqs, psd = signal.periodogram(
                data,
                fs=self.sampling_rate,
                nfft=self.nfft,
                axis=axis
            )
        
        elif self.method == 'multitaper':
            # Use scipy's multitaper method
            from scipy.signal import spectrogram
            freqs, times, psd = spectrogram(
                data,
                fs=self.sampling_rate,
                nperseg=self.nperseg or 256,
                noverlap=self.noverlap,
                nfft=self.nfft,
                axis=axis
            )
            # Average over time
            psd = np.mean(psd, axis=-1)
        
        else:
            raise ValueError(f"Unknown PSD method: {self.method}")
        
        return freqs, psd
    
    def extract_band_power(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract power in each frequency band.
        
        Args:
            data: Input EEG data
            axis: Time axis
            
        Returns:
            Dictionary mapping band names to power values
        """
        freqs, psd = self.compute_psd(data, axis)
        band_powers = {}
        
        for band_name, (low_freq, high_freq) in self.frequency_bands.items():
            # Find frequency indices for the band
            freq_mask = (freqs >= low_freq) & (freqs <= high_freq)
            
            if not np.any(freq_mask):
                logger.warning(f"No frequencies found in band [{low_freq}, {high_freq}] Hz")
                band_powers[band_name] = np.zeros(psd.shape[:-1] if axis == -1 else 
                                                [s for i, s in enumerate(psd.shape) if i != axis])
                continue
            
            # Extract PSD for the frequency band
            band_psd = psd[..., freq_mask] if axis == -1 else \
                      np.take(psd, np.where(freq_mask)[0], axis=axis)
            
            # Integrate to get total power in band
            if axis == -1:
                band_power = np.trapz(band_psd, freqs[freq_mask], axis=-1)
            else:
                band_power = np.trapz(band_psd, freqs[freq_mask], axis=axis)
            
            band_powers[band_name] = band_power
        
        return band_powers
    
    def extract_relative_power(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract relative power (normalized by total power).
        
        Args:
            data: Input EEG data
            axis: Time axis
            
        Returns:
            Dictionary of relative power features
        """
        band_powers = self.extract_band_power(data, axis)
        
        # Compute total power
        total_power = np.zeros_like(list(band_powers.values())[0])
        for power in band_powers.values():
            total_power += power
        
        # Avoid division by zero
        total_power = np.maximum(total_power, 1e-12)
        
        # Compute relative power
        relative_powers = {}
        for band_name, power in band_powers.items():
            relative_powers[band_name] = power / total_power
        
        return relative_powers
    
    def extract_power_ratios(
        self,
        data: np.ndarray,
        ratio_pairs: List[Tuple[str, str]],
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract power ratios between frequency bands.
        
        Args:
            data: Input EEG data
            ratio_pairs: List of (numerator_band, denominator_band) pairs
            axis: Time axis
            
        Returns:
            Dictionary of power ratio features
        """
        band_powers = self.extract_band_power(data, axis)
        ratio_features = {}
        
        for num_band, den_band in ratio_pairs:
            if num_band in band_powers and den_band in band_powers:
                # Avoid division by zero
                denominator = np.maximum(band_powers[den_band], 1e-12)
                ratio_name = f"{num_band}_{den_band}_ratio"
                ratio_features[ratio_name] = band_powers[num_band] / denominator
            else:
                logger.warning(f"Band not found for ratio: {num_band}/{den_band}")
        
        return ratio_features
    
    def extract_spectral_features(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract spectral features like centroid, bandwidth, etc.
        
        Args:
            data: Input EEG data
            axis: Time axis
            
        Returns:
            Dictionary of spectral features
        """
        freqs, psd = self.compute_psd(data, axis)
        spectral_features = {}
        
        # Spectral centroid
        centroid = np.sum(freqs * psd, axis=-1) / np.sum(psd, axis=-1)
        spectral_features['spectral_centroid'] = centroid
        
        # Spectral bandwidth
        centroid_expanded = np.expand_dims(centroid, axis=-1)
        bandwidth = np.sqrt(
            np.sum(((freqs - centroid_expanded) ** 2) * psd, axis=-1) / 
            np.sum(psd, axis=-1)
        )
        spectral_features['spectral_bandwidth'] = bandwidth
        
        # Spectral rolloff (frequency below which 85% of energy is contained)
        cumulative_psd = np.cumsum(psd, axis=-1)
        total_energy = cumulative_psd[..., -1:]
        rolloff_threshold = 0.85 * total_energy
        
        # Find rolloff frequency for each channel
        rolloff_indices = np.argmax(cumulative_psd >= rolloff_threshold, axis=-1)
        spectral_features['spectral_rolloff'] = freqs[rolloff_indices]
        
        # Spectral flatness (measure of how noise-like vs. tone-like)
        # Geometric mean / Arithmetic mean
        geometric_mean = np.exp(np.mean(np.log(psd + 1e-12), axis=-1))
        arithmetic_mean = np.mean(psd, axis=-1)
        spectral_features['spectral_flatness'] = geometric_mean / (arithmetic_mean + 1e-12)
        
        return spectral_features
    
    def extract_peak_features(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract peak-related features from PSD.
        
        Args:
            data: Input EEG data
            axis: Time axis
            
        Returns:
            Dictionary of peak features
        """
        freqs, psd = self.compute_psd(data, axis)
        peak_features = {}
        
        # Find peaks in each channel's PSD
        if psd.ndim == 1:
            psd = psd[np.newaxis, :]
        
        n_channels = psd.shape[0]
        
        # Peak frequency (frequency with maximum power)
        peak_indices = np.argmax(psd, axis=-1)
        peak_features['peak_frequency'] = freqs[peak_indices]
        
        # Peak power
        peak_features['peak_power'] = np.max(psd, axis=-1)
        
        # Alpha peak (peak in alpha band)
        alpha_low, alpha_high = self.frequency_bands.get('alpha', (8, 14))
        alpha_mask = (freqs >= alpha_low) & (freqs <= alpha_high)
        
        if np.any(alpha_mask):
            alpha_psd = psd[:, alpha_mask]
            alpha_freqs = freqs[alpha_mask]
            alpha_peak_indices = np.argmax(alpha_psd, axis=-1)
            peak_features['alpha_peak_frequency'] = alpha_freqs[alpha_peak_indices]
            peak_features['alpha_peak_power'] = np.max(alpha_psd, axis=-1)
        
        return peak_features
    
    def extract_comprehensive_features(
        self,
        data: np.ndarray,
        ratio_pairs: Optional[List[Tuple[str, str]]] = None,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract comprehensive PSD-based features.
        
        Args:
            data: Input EEG data
            ratio_pairs: Band pairs for ratio features
            axis: Time axis
            
        Returns:
            Dictionary of all PSD features
        """
        all_features = {}
        
        # Band power features
        band_powers = self.extract_band_power(data, axis)
        all_features.update(band_powers)
        
        # Relative power features
        relative_powers = self.extract_relative_power(data, axis)
        for band_name, values in relative_powers.items():
            all_features[f"{band_name}_relative"] = values
        
        # Power ratio features
        if ratio_pairs:
            ratio_features = self.extract_power_ratios(data, ratio_pairs, axis)
            all_features.update(ratio_features)
        
        # Spectral features
        spectral_features = self.extract_spectral_features(data, axis)
        all_features.update(spectral_features)
        
        # Peak features
        peak_features = self.extract_peak_features(data, axis)
        all_features.update(peak_features)
        
        return all_features
    
    def extract_psd_matrix(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> np.ndarray:
        """
        Extract PSD features as a matrix.
        
        Args:
            data: Input EEG data of shape (..., n_channels, n_samples)
            axis: Time axis
            
        Returns:
            PSD feature matrix of shape (..., n_channels, n_bands)
        """
        band_powers = self.extract_band_power(data, axis)
        
        # Stack features into matrix
        feature_list = []
        for band_name in sorted(self.frequency_bands.keys()):
            feature_list.append(band_powers[band_name])
        
        # Stack along new axis (last axis)
        psd_matrix = np.stack(feature_list, axis=-1)
        
        return psd_matrix
    
    def get_feature_names(
        self,
        n_channels: int,
        include_ratios: bool = False,
        n_ratio_pairs: int = 0,
        include_spectral: bool = True,
        include_peaks: bool = True
    ) -> List[str]:
        """
        Get feature names for the extracted features.
        
        Args:
            n_channels: Number of EEG channels
            include_ratios: Whether ratio features are included
            n_ratio_pairs: Number of ratio pairs
            include_spectral: Whether spectral features are included
            include_peaks: Whether peak features are included
            
        Returns:
            List of feature names
        """
        feature_names = []
        
        # Band power features
        for band_name in sorted(self.frequency_bands.keys()):
            for ch in range(n_channels):
                feature_names.append(f"PSD_{band_name}_ch{ch}")
        
        # Relative power features
        for band_name in sorted(self.frequency_bands.keys()):
            for ch in range(n_channels):
                feature_names.append(f"PSD_{band_name}_relative_ch{ch}")
        
        # Ratio features
        if include_ratios:
            for pair_idx in range(n_ratio_pairs):
                for ch in range(n_channels):
                    feature_names.append(f"PSD_ratio_{pair_idx}_ch{ch}")
        
        # Spectral features
        if include_spectral:
            spectral_feature_names = [
                'spectral_centroid', 'spectral_bandwidth', 
                'spectral_rolloff', 'spectral_flatness'
            ]
            for feat_name in spectral_feature_names:
                for ch in range(n_channels):
                    feature_names.append(f"{feat_name}_ch{ch}")
        
        # Peak features
        if include_peaks:
            peak_feature_names = [
                'peak_frequency', 'peak_power',
                'alpha_peak_frequency', 'alpha_peak_power'
            ]
            for feat_name in peak_feature_names:
                for ch in range(n_channels):
                    feature_names.append(f"{feat_name}_ch{ch}")
        
        return feature_names


def compute_band_power_simple(
    data: np.ndarray,
    sampling_rate: float,
    low_freq: float,
    high_freq: float,
    axis: int = -1
) -> np.ndarray:
    """
    Simple band power computation using Welch's method.
    
    Args:
        data: Input EEG data
        sampling_rate: Sampling rate in Hz
        low_freq: Low frequency bound
        high_freq: High frequency bound
        axis: Time axis
        
    Returns:
        Band power values
    """
    # Compute PSD
    freqs, psd = signal.welch(data, fs=sampling_rate, axis=axis)
    
    # Find frequency indices for the band
    freq_mask = (freqs >= low_freq) & (freqs <= high_freq)
    
    if not np.any(freq_mask):
        return np.zeros(psd.shape[:-1] if axis == -1 else 
                      [s for i, s in enumerate(psd.shape) if i != axis])
    
    # Extract PSD for the frequency band and integrate
    band_psd = psd[..., freq_mask] if axis == -1 else \
              np.take(psd, np.where(freq_mask)[0], axis=axis)
    
    if axis == -1:
        band_power = np.trapz(band_psd, freqs[freq_mask], axis=-1)
    else:
        band_power = np.trapz(band_psd, freqs[freq_mask], axis=axis)
    
    return band_power