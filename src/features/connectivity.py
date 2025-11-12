"""
Connectivity feature extraction for EEG signals.
"""

import numpy as np
from scipy import signal
from typing import Dict, List, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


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
    
    def extract_correlation(
        self,
        data: np.ndarray,
        channel_pairs: Optional[List[Tuple[int, int]]] = None
    ) -> Dict[str, np.ndarray]:
        """
        Extract Pearson correlation between channels.
        
        Args:
            data: Input EEG data of shape (n_channels, n_samples) or (n_trials, n_channels, n_samples)
            channel_pairs: List of channel pairs (if None, compute all pairs)
            
        Returns:
            Dictionary of correlation features
        """
        if data.ndim == 2:
            n_channels = data.shape[0]
            correlation_matrix = np.corrcoef(data)
        elif data.ndim == 3:
            n_trials, n_channels = data.shape[:2]
            correlation_matrices = []
            
            for trial in range(n_trials):
                corr_matrix = np.corrcoef(data[trial])
                correlation_matrices.append(corr_matrix)
            
            correlation_matrix = np.array(correlation_matrices)
        else:
            raise ValueError("Data must be 2D or 3D")
        
        correlation_features = {}
        
        if channel_pairs is None:
            # Extract upper triangular part (excluding diagonal)
            if data.ndim == 2:
                upper_tri_indices = np.triu_indices(n_channels, k=1)
                correlations = correlation_matrix[upper_tri_indices]
                correlation_features['all_correlations'] = correlations
            else:
                upper_tri_indices = np.triu_indices(n_channels, k=1)
                correlations = correlation_matrix[:, upper_tri_indices[0], upper_tri_indices[1]]
                correlation_features['all_correlations'] = correlations
        else:
            # Extract specific channel pairs
            for i, (ch1, ch2) in enumerate(channel_pairs):
                if data.ndim == 2:
                    corr_value = correlation_matrix[ch1, ch2]
                else:
                    corr_value = correlation_matrix[:, ch1, ch2]
                
                correlation_features[f'correlation_pair_{i}'] = corr_value
        
        return correlation_features
    
    def extract_coherence(
        self,
        data: np.ndarray,
        channel_pairs: List[Tuple[int, int]],
        frequency_bands: Optional[Dict[str, Tuple[float, float]]] = None
    ) -> Dict[str, np.ndarray]:
        """
        Extract coherence between channel pairs.
        
        Args:
            data: Input EEG data
            channel_pairs: List of channel pairs
            frequency_bands: Frequency bands for band-specific coherence
            
        Returns:
            Dictionary of coherence features
        """
        coherence_features = {}
        
        # Default frequency bands
        if frequency_bands is None:
            frequency_bands = {
                'delta': (1, 4),
                'theta': (4, 8),
                'alpha': (8, 14),
                'beta': (14, 31),
                'gamma': (31, 50)
            }
        
        for i, (ch1, ch2) in enumerate(channel_pairs):
            if data.ndim == 2:  # (n_channels, n_samples)
                signal1 = data[ch1]
                signal2 = data[ch2]
                
                # Compute coherence
                freqs, coherence = signal.coherence(
                    signal1, signal2, fs=self.sampling_rate
                )
                
                # Overall coherence
                coherence_features[f'coherence_pair_{i}'] = np.mean(coherence)
                
                # Band-specific coherence
                for band_name, (low_freq, high_freq) in frequency_bands.items():
                    freq_mask = (freqs >= low_freq) & (freqs <= high_freq)
                    if np.any(freq_mask):
                        band_coherence = np.mean(coherence[freq_mask])
                        coherence_features[f'coherence_{band_name}_pair_{i}'] = band_coherence
                
            elif data.ndim == 3:  # (n_trials, n_channels, n_samples)
                coherence_values = []
                band_coherence_values = {band: [] for band in frequency_bands.keys()}
                
                for trial in range(data.shape[0]):
                    signal1 = data[trial, ch1]
                    signal2 = data[trial, ch2]
                    
                    freqs, coherence = signal.coherence(
                        signal1, signal2, fs=self.sampling_rate
                    )
                    
                    # Overall coherence
                    coherence_values.append(np.mean(coherence))
                    
                    # Band-specific coherence
                    for band_name, (low_freq, high_freq) in frequency_bands.items():
                        freq_mask = (freqs >= low_freq) & (freqs <= high_freq)
                        if np.any(freq_mask):
                            band_coherence = np.mean(coherence[freq_mask])
                            band_coherence_values[band_name].append(band_coherence)
                
                coherence_features[f'coherence_pair_{i}'] = np.array(coherence_values)
                
                for band_name, values in band_coherence_values.items():
                    if values:
                        coherence_features[f'coherence_{band_name}_pair_{i}'] = np.array(values)
        
        return coherence_features
    
    def extract_phase_locking_value(
        self,
        data: np.ndarray,
        channel_pairs: List[Tuple[int, int]]
    ) -> Dict[str, np.ndarray]:
        """
        Extract Phase Locking Value (PLV) between channel pairs.
        
        Args:
            data: Input EEG data
            channel_pairs: List of channel pairs
            
        Returns:
            Dictionary of PLV features
        """
        plv_features = {}
        
        # Apply Hilbert transform to get instantaneous phase
        analytic_signal = signal.hilbert(data, axis=-1)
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
                plv_values = []
                
                for trial in range(data.shape[0]):
                    phase1 = instantaneous_phase[trial, ch1]
                    phase2 = instantaneous_phase[trial, ch2]
                    
                    phase_diff = phase1 - phase2
                    plv = np.abs(np.mean(np.exp(1j * phase_diff)))
                    plv_values.append(plv)
                
                plv_features[f'plv_pair_{i}'] = np.array(plv_values)
        
        return plv_features
    
    def extract_mutual_information(
        self,
        data: np.ndarray,
        channel_pairs: List[Tuple[int, int]],
        bins: int = 50
    ) -> Dict[str, np.ndarray]:
        """
        Extract mutual information between channel pairs.
        
        Args:
            data: Input EEG data
            channel_pairs: List of channel pairs
            bins: Number of bins for histogram
            
        Returns:
            Dictionary of mutual information features
        """
        mi_features = {}
        
        for i, (ch1, ch2) in enumerate(channel_pairs):
            if data.ndim == 2:  # (n_channels, n_samples)
                signal1 = data[ch1]
                signal2 = data[ch2]
                
                mi = self._compute_mutual_information(signal1, signal2, bins)
                mi_features[f'mi_pair_{i}'] = mi
                
            elif data.ndim == 3:  # (n_trials, n_channels, n_samples)
                mi_values = []
                
                for trial in range(data.shape[0]):
                    signal1 = data[trial, ch1]
                    signal2 = data[trial, ch2]
                    
                    mi = self._compute_mutual_information(signal1, signal2, bins)
                    mi_values.append(mi)
                
                mi_features[f'mi_pair_{i}'] = np.array(mi_values)
        
        return mi_features
    
    def _compute_mutual_information(
        self,
        x: np.ndarray,
        y: np.ndarray,
        bins: int = 50
    ) -> float:
        """
        Compute mutual information between two signals.
        
        Args:
            x: First signal
            y: Second signal
            bins: Number of bins for histogram
            
        Returns:
            Mutual information value
        """
        # Create 2D histogram
        hist_2d, x_edges, y_edges = np.histogram2d(x, y, bins=bins)
        
        # Normalize to get probabilities
        hist_2d = hist_2d / np.sum(hist_2d)
        
        # Marginal distributions
        px = np.sum(hist_2d, axis=1)
        py = np.sum(hist_2d, axis=0)
        
        # Compute mutual information
        mi = 0.0
        for i in range(len(px)):
            for j in range(len(py)):
                if hist_2d[i, j] > 0 and px[i] > 0 and py[j] > 0:
                    mi += hist_2d[i, j] * np.log2(hist_2d[i, j] / (px[i] * py[j]))
        
        return mi
    
    def extract_transfer_entropy(
        self,
        data: np.ndarray,
        channel_pairs: List[Tuple[int, int]],
        lag: int = 1,
        bins: int = 10
    ) -> Dict[str, np.ndarray]:
        """
        Extract transfer entropy between channel pairs.
        
        Args:
            data: Input EEG data
            channel_pairs: List of channel pairs
            lag: Time lag for transfer entropy
            bins: Number of bins for histogram
            
        Returns:
            Dictionary of transfer entropy features
        """
        te_features = {}
        
        for i, (ch1, ch2) in enumerate(channel_pairs):
            if data.ndim == 2:  # (n_channels, n_samples)
                signal1 = data[ch1]
                signal2 = data[ch2]
                
                # Transfer entropy from ch1 to ch2
                te_12 = self._compute_transfer_entropy(signal1, signal2, lag, bins)
                # Transfer entropy from ch2 to ch1
                te_21 = self._compute_transfer_entropy(signal2, signal1, lag, bins)
                
                te_features[f'te_12_pair_{i}'] = te_12
                te_features[f'te_21_pair_{i}'] = te_21
                te_features[f'te_diff_pair_{i}'] = te_12 - te_21  # Directionality
                
            elif data.ndim == 3:  # (n_trials, n_channels, n_samples)
                te_12_values = []
                te_21_values = []
                
                for trial in range(data.shape[0]):
                    signal1 = data[trial, ch1]
                    signal2 = data[trial, ch2]
                    
                    te_12 = self._compute_transfer_entropy(signal1, signal2, lag, bins)
                    te_21 = self._compute_transfer_entropy(signal2, signal1, lag, bins)
                    
                    te_12_values.append(te_12)
                    te_21_values.append(te_21)
                
                te_12_array = np.array(te_12_values)
                te_21_array = np.array(te_21_values)
                
                te_features[f'te_12_pair_{i}'] = te_12_array
                te_features[f'te_21_pair_{i}'] = te_21_array
                te_features[f'te_diff_pair_{i}'] = te_12_array - te_21_array
        
        return te_features
    
    def _compute_transfer_entropy(
        self,
        x: np.ndarray,
        y: np.ndarray,
        lag: int = 1,
        bins: int = 10
    ) -> float:
        """
        Compute transfer entropy from x to y.
        
        Args:
            x: Source signal
            y: Target signal
            lag: Time lag
            bins: Number of bins
            
        Returns:
            Transfer entropy value
        """
        if len(x) <= lag or len(y) <= lag:
            return 0.0
        
        # Create time-delayed versions
        y_present = y[lag:]
        y_past = y[:-lag]
        x_past = x[:-lag]
        
        # Discretize signals
        y_present_disc = np.digitize(y_present, np.linspace(np.min(y_present), np.max(y_present), bins))
        y_past_disc = np.digitize(y_past, np.linspace(np.min(y_past), np.max(y_past), bins))
        x_past_disc = np.digitize(x_past, np.linspace(np.min(x_past), np.max(x_past), bins))
        
        # Compute joint and marginal probabilities
        # This is a simplified implementation
        # Full implementation would require more sophisticated probability estimation
        
        try:
            # Joint probability P(Y_t, Y_{t-1}, X_{t-1})
            hist_3d, _ = np.histogramdd([y_present_disc, y_past_disc, x_past_disc], bins=bins)
            p_joint = hist_3d / np.sum(hist_3d)
            
            # Marginal probabilities
            p_y_present_y_past = np.sum(p_joint, axis=2)
            p_y_past_x_past = np.sum(p_joint, axis=0)
            p_y_past = np.sum(p_y_past_x_past, axis=1)
            
            # Compute transfer entropy
            te = 0.0
            for i in range(bins):
                for j in range(bins):
                    for k in range(bins):
                        if (p_joint[i, j, k] > 0 and p_y_present_y_past[i, j] > 0 and 
                            p_y_past_x_past[j, k] > 0 and p_y_past[j] > 0):
                            
                            te += p_joint[i, j, k] * np.log2(
                                (p_joint[i, j, k] * p_y_past[j]) / 
                                (p_y_present_y_past[i, j] * p_y_past_x_past[j, k])
                            )
            
            return te
            
        except:
            return 0.0
    
    def extract_comprehensive_connectivity(
        self,
        data: np.ndarray,
        channel_pairs: List[Tuple[int, int]],
        include_coherence: bool = True,
        include_plv: bool = True,
        include_mi: bool = False,
        include_te: bool = False
    ) -> Dict[str, np.ndarray]:
        """
        Extract comprehensive connectivity features.
        
        Args:
            data: Input EEG data
            channel_pairs: List of channel pairs
            include_coherence: Whether to include coherence
            include_plv: Whether to include PLV
            include_mi: Whether to include mutual information
            include_te: Whether to include transfer entropy
            
        Returns:
            Dictionary of all connectivity features
        """
        all_features = {}
        
        # Correlation (always included)
        corr_features = self.extract_correlation(data, channel_pairs)
        all_features.update(corr_features)
        
        # Coherence
        if include_coherence:
            coherence_features = self.extract_coherence(data, channel_pairs)
            all_features.update(coherence_features)
        
        # Phase Locking Value
        if include_plv:
            plv_features = self.extract_phase_locking_value(data, channel_pairs)
            all_features.update(plv_features)
        
        # Mutual Information
        if include_mi:
            mi_features = self.extract_mutual_information(data, channel_pairs)
            all_features.update(mi_features)
        
        # Transfer Entropy
        if include_te:
            te_features = self.extract_transfer_entropy(data, channel_pairs)
            all_features.update(te_features)
        
        return all_features


def get_standard_channel_pairs(n_channels: int = 62) -> List[Tuple[int, int]]:
    """
    Get standard channel pairs for connectivity analysis.
    
    Args:
        n_channels: Number of channels
        
    Returns:
        List of channel pairs
    """
    # For SEED dataset with 62 channels, use some standard pairs
    if n_channels == 62:
        # Interhemispheric pairs (approximate indices)
        pairs = [
            (5, 13),   # F7-F8
            (7, 11),   # F3-F4
            (23, 31),  # T7-T8
            (24, 29),  # C3-C4
            (41, 47),  # P7-P8
            (42, 45),  # P3-P4
            (58, 60),  # O1-O2
        ]
        
        # Add some frontal-posterior pairs
        pairs.extend([
            (1, 59),   # FPZ-OZ
            (9, 45),   # FZ-PZ
            (18, 36),  # FCZ-CPZ
        ])
        
        return pairs
    else:
        # Generate pairs for other channel counts
        pairs = []
        step = max(1, n_channels // 10)  # Select ~10 pairs
        
        for i in range(0, n_channels, step):
            for j in range(i + 1, min(i + step, n_channels)):
                pairs.append((i, j))
                if len(pairs) >= 10:  # Limit to 10 pairs
                    break
            if len(pairs) >= 10:
                break
        
        return pairs