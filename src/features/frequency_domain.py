"""
Additional frequency domain feature extraction for EEG signals.
"""

import numpy as np
from scipy import signal
from typing import Dict, List, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


class FrequencyDomainExtractor:
    """
    Additional frequency domain feature extractor for EEG signals.
    """
    
    def __init__(self, sampling_rate: float = 200.0):
        """
        Initialize frequency domain extractor.
        
        Args:
            sampling_rate: Sampling rate in Hz
        """
        self.sampling_rate = sampling_rate
        
        logger.info("Initialized frequency domain feature extractor")
    
    def extract_spectral_edge_frequency(
        self,
        data: np.ndarray,
        percentage: float = 0.95,
        axis: int = -1
    ) -> np.ndarray:
        """
        Extract spectral edge frequency (frequency below which X% of power is contained).
        
        Args:
            data: Input EEG data
            percentage: Percentage of power (0.0 to 1.0)
            axis: Time axis
            
        Returns:
            Spectral edge frequencies
        """
        freqs, psd = signal.welch(data, fs=self.sampling_rate, axis=axis)
        
        # Compute cumulative power
        cumulative_power = np.cumsum(psd, axis=-1)
        total_power = cumulative_power[..., -1:]
        
        # Find edge frequency
        threshold = percentage * total_power
        edge_indices = np.argmax(cumulative_power >= threshold, axis=-1)
        edge_frequencies = freqs[edge_indices]
        
        return edge_frequencies
    
    def extract_spectral_entropy(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> np.ndarray:
        """
        Extract spectral entropy.
        
        Args:
            data: Input EEG data
            axis: Time axis
            
        Returns:
            Spectral entropy values
        """
        freqs, psd = signal.welch(data, fs=self.sampling_rate, axis=axis)
        
        # Normalize PSD to get probability distribution
        psd_norm = psd / np.sum(psd, axis=-1, keepdims=True)
        
        # Avoid log(0)
        psd_norm = np.maximum(psd_norm, 1e-12)
        
        # Compute spectral entropy
        spectral_entropy = -np.sum(psd_norm * np.log2(psd_norm), axis=-1)
        
        return spectral_entropy


class ConnectivityExtractor:
    """
    Connectivity feature extractor for EEG signals.
    """
    
    def __init__(self, sampling_rate: float = 200.0):
        """
        Initialize connectivity extractor.
        
        Args:
            sampling_rate: Sampling rate in Hz
        """
        self.sampling_rate = sampling_rate
        
        logger.info("Initialized connectivity feature extractor")
    
    def extract_coherence(
        self,
        data: np.ndarray,
        channel_pairs: List[Tuple[int, int]],
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract coherence between channel pairs.
        
        Args:
            data: Input EEG data of shape (..., n_channels, n_samples)
            channel_pairs: List of (channel1, channel2) index pairs
            axis: Time axis
            
        Returns:
            Dictionary of coherence features
        """
        coherence_features = {}
        
        for i, (ch1, ch2) in enumerate(channel_pairs):
            # Extract signals for the two channels
            if data.ndim == 2:  # (n_channels, n_samples)
                signal1 = data[ch1]
                signal2 = data[ch2]
            elif data.ndim == 3:  # (n_trials, n_channels, n_samples)
                signal1 = data[:, ch1, :]
                signal2 = data[:, ch2, :]
            else:
                # General case - need to handle properly
                continue
            
            # Compute coherence
            if signal1.ndim == 1:
                freqs, coherence = signal.coherence(
                    signal1, signal2, fs=self.sampling_rate
                )
                # Average coherence across frequencies
                avg_coherence = np.mean(coherence)
                coherence_features[f'coherence_pair_{i}'] = avg_coherence
            else:
                # Multiple trials
                coherence_values = []
                for trial in range(signal1.shape[0]):
                    freqs, coherence = signal.coherence(
                        signal1[trial], signal2[trial], fs=self.sampling_rate
                    )
                    avg_coherence = np.mean(coherence)
                    coherence_values.append(avg_coherence)
                
                coherence_features[f'coherence_pair_{i}'] = np.array(coherence_values)
        
        return coherence_features
    
    def extract_phase_locking_value(
        self,
        data: np.ndarray,
        channel_pairs: List[Tuple[int, int]],
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract Phase Locking Value (PLV) between channel pairs.
        
        Args:
            data: Input EEG data
            channel_pairs: List of channel pairs
            axis: Time axis
            
        Returns:
            Dictionary of PLV features
        """
        plv_features = {}
        
        # Apply Hilbert transform to get instantaneous phase
        analytic_signal = signal.hilbert(data, axis=axis)
        instantaneous_phase = np.angle(analytic_signal)
        
        for i, (ch1, ch2) in enumerate(channel_pairs):
            if data.ndim == 2:  # (n_channels, n_samples)
                phase1 = instantaneous_phase[ch1]
                phase2 = instantaneous_phase[ch2]
                
                # Compute phase difference
                phase_diff = phase1 - phase2
                
                # Compute PLV
                plv = np.abs(np.mean(np.exp(1j * phase_diff)))
                plv_features[f'plv_pair_{i}'] = plv
                
            elif data.ndim == 3:  # (n_trials, n_channels, n_samples)
                phase1 = instantaneous_phase[:, ch1, :]
                phase2 = instantaneous_phase[:, ch2, :]
                
                # Compute PLV for each trial
                plv_values = []
                for trial in range(data.shape[0]):
                    phase_diff = phase1[trial] - phase2[trial]
                    plv = np.abs(np.mean(np.exp(1j * phase_diff)))
                    plv_values.append(plv)
                
                plv_features[f'plv_pair_{i}'] = np.array(plv_values)
        
        return plv_features