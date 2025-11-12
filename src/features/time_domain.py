"""
Time domain feature extraction for EEG signals.
"""

import numpy as np
from scipy import stats
from typing import Dict, List, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


class TimeDomainExtractor:
    """
    Time domain feature extractor for EEG signals.
    """
    
    def __init__(self, sampling_rate: float = 200.0):
        """
        Initialize time domain extractor.
        
        Args:
            sampling_rate: Sampling rate in Hz
        """
        self.sampling_rate = sampling_rate
        
        logger.info("Initialized time domain feature extractor")
    
    def extract_statistical_features(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract basic statistical features.
        
        Args:
            data: Input EEG data
            axis: Time axis
            
        Returns:
            Dictionary of statistical features
        """
        features = {}
        
        # Mean
        features['mean'] = np.mean(data, axis=axis)
        
        # Standard deviation
        features['std'] = np.std(data, axis=axis)
        
        # Variance
        features['variance'] = np.var(data, axis=axis)
        
        # Root mean square (RMS)
        features['rms'] = np.sqrt(np.mean(data**2, axis=axis))
        
        # Peak-to-peak amplitude
        features['peak_to_peak'] = np.ptp(data, axis=axis)
        
        # Maximum and minimum values
        features['max'] = np.max(data, axis=axis)
        features['min'] = np.min(data, axis=axis)
        
        # Mean absolute value
        features['mean_abs'] = np.mean(np.abs(data), axis=axis)
        
        return features
    
    def extract_higher_order_moments(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract higher-order statistical moments.
        
        Args:
            data: Input EEG data
            axis: Time axis
            
        Returns:
            Dictionary of higher-order moment features
        """
        features = {}
        
        # Skewness (3rd moment)
        features['skewness'] = stats.skew(data, axis=axis)
        
        # Kurtosis (4th moment)
        features['kurtosis'] = stats.kurtosis(data, axis=axis)
        
        return features
    
    def extract_hjorth_parameters(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract Hjorth parameters (Activity, Mobility, Complexity).
        
        Args:
            data: Input EEG data
            axis: Time axis
            
        Returns:
            Dictionary of Hjorth parameters
        """
        features = {}
        
        # First derivative
        diff1 = np.diff(data, n=1, axis=axis)
        
        # Second derivative
        diff2 = np.diff(data, n=2, axis=axis)
        
        # Activity (variance of signal)
        activity = np.var(data, axis=axis)
        features['hjorth_activity'] = activity
        
        # Mobility (square root of variance of first derivative / variance of signal)
        mobility = np.sqrt(np.var(diff1, axis=axis) / (activity + 1e-12))
        features['hjorth_mobility'] = mobility
        
        # Complexity (mobility of first derivative / mobility of signal)
        diff1_mobility = np.sqrt(np.var(diff2, axis=axis) / (np.var(diff1, axis=axis) + 1e-12))
        complexity = diff1_mobility / (mobility + 1e-12)
        features['hjorth_complexity'] = complexity
        
        return features
    
    def extract_zero_crossing_features(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract zero crossing related features.
        
        Args:
            data: Input EEG data
            axis: Time axis
            
        Returns:
            Dictionary of zero crossing features
        """
        features = {}
        
        # Zero crossing rate
        if axis == -1:
            # For last axis
            zero_crossings = np.sum(np.diff(np.sign(data), axis=axis) != 0, axis=axis)
        else:
            # For other axes
            zero_crossings = np.sum(np.diff(np.sign(data), axis=axis) != 0, axis=axis)
        
        # Normalize by signal length
        signal_length = data.shape[axis]
        features['zero_crossing_rate'] = zero_crossings / signal_length
        
        return features
    
    def extract_energy_features(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract energy-related features.
        
        Args:
            data: Input EEG data
            axis: Time axis
            
        Returns:
            Dictionary of energy features
        """
        features = {}
        
        # Total energy
        features['total_energy'] = np.sum(data**2, axis=axis)
        
        # Average power
        features['average_power'] = np.mean(data**2, axis=axis)
        
        # Log energy
        features['log_energy'] = np.log(features['total_energy'] + 1e-12)
        
        # Teager energy operator
        if data.shape[axis] >= 3:
            # Teager energy: x[n]^2 - x[n-1]*x[n+1]
            if axis == -1:
                teager = data[..., 1:-1]**2 - data[..., :-2] * data[..., 2:]
            else:
                # More complex indexing for other axes
                indices_center = [slice(None)] * data.ndim
                indices_left = [slice(None)] * data.ndim
                indices_right = [slice(None)] * data.ndim
                
                indices_center[axis] = slice(1, -1)
                indices_left[axis] = slice(None, -2)
                indices_right[axis] = slice(2, None)
                
                teager = (data[tuple(indices_center)]**2 - 
                         data[tuple(indices_left)] * data[tuple(indices_right)])
            
            features['teager_energy'] = np.mean(teager, axis=axis)
        else:
            features['teager_energy'] = np.zeros(data.shape[:-1] if axis == -1 else 
                                               [s for i, s in enumerate(data.shape) if i != axis])
        
        return features
    
    def extract_entropy_features(
        self,
        data: np.ndarray,
        axis: int = -1,
        bins: int = 50
    ) -> Dict[str, np.ndarray]:
        """
        Extract entropy-based features.
        
        Args:
            data: Input EEG data
            axis: Time axis
            bins: Number of bins for histogram
            
        Returns:
            Dictionary of entropy features
        """
        features = {}
        
        # Shannon entropy
        if data.ndim == 1:
            data_reshaped = data.reshape(1, -1)
        elif axis == -1:
            data_reshaped = data.reshape(-1, data.shape[-1])
        else:
            # Move axis to last position
            data_moved = np.moveaxis(data, axis, -1)
            data_reshaped = data_moved.reshape(-1, data_moved.shape[-1])
        
        shannon_entropies = []
        for i in range(data_reshaped.shape[0]):
            signal = data_reshaped[i]
            
            # Create histogram
            hist, _ = np.histogram(signal, bins=bins, density=True)
            
            # Normalize to get probabilities
            hist = hist / np.sum(hist)
            
            # Remove zeros to avoid log(0)
            hist = hist[hist > 0]
            
            # Compute Shannon entropy
            shannon_entropy = -np.sum(hist * np.log2(hist))
            shannon_entropies.append(shannon_entropy)
        
        shannon_entropies = np.array(shannon_entropies)
        
        # Reshape back to original shape (without time axis)
        if data.ndim == 1:
            features['shannon_entropy'] = shannon_entropies[0]
        else:
            original_shape = list(data.shape)
            original_shape.pop(axis)
            features['shannon_entropy'] = shannon_entropies.reshape(original_shape)
        
        return features
    
    def extract_fractal_features(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract fractal dimension features.
        
        Args:
            data: Input EEG data
            axis: Time axis
            
        Returns:
            Dictionary of fractal features
        """
        features = {}
        
        # Higuchi fractal dimension
        if data.ndim == 1:
            data_reshaped = data.reshape(1, -1)
        elif axis == -1:
            data_reshaped = data.reshape(-1, data.shape[-1])
        else:
            data_moved = np.moveaxis(data, axis, -1)
            data_reshaped = data_moved.reshape(-1, data_moved.shape[-1])
        
        higuchi_dims = []
        for i in range(data_reshaped.shape[0]):
            signal = data_reshaped[i]
            hfd = self._compute_higuchi_fd(signal)
            higuchi_dims.append(hfd)
        
        higuchi_dims = np.array(higuchi_dims)
        
        # Reshape back
        if data.ndim == 1:
            features['higuchi_fd'] = higuchi_dims[0]
        else:
            original_shape = list(data.shape)
            original_shape.pop(axis)
            features['higuchi_fd'] = higuchi_dims.reshape(original_shape)
        
        return features
    
    def _compute_higuchi_fd(self, signal: np.ndarray, k_max: int = 10) -> float:
        """
        Compute Higuchi fractal dimension.
        
        Args:
            signal: 1D signal
            k_max: Maximum k value
            
        Returns:
            Higuchi fractal dimension
        """
        N = len(signal)
        L = []
        x = []
        
        for k in range(1, k_max + 1):
            Lk = []
            
            for m in range(k):
                Lmk = 0
                for i in range(1, int((N - m) / k)):
                    Lmk += abs(signal[m + i * k] - signal[m + (i - 1) * k])
                
                Lmk = Lmk * (N - 1) / (((N - m) / k) * k) / k
                Lk.append(Lmk)
            
            L.append(np.log(np.mean(Lk)))
            x.append(np.log(1.0 / k))
        
        # Linear regression to find slope
        if len(L) > 1:
            slope, _, _, _, _ = stats.linregress(x, L)
            return slope
        else:
            return 1.0
    
    def extract_autoregressive_features(
        self,
        data: np.ndarray,
        order: int = 4,
        axis: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Extract autoregressive (AR) model features.
        
        Args:
            data: Input EEG data
            order: AR model order
            axis: Time axis
            
        Returns:
            Dictionary of AR features
        """
        features = {}
        
        # Reshape data for processing
        if data.ndim == 1:
            data_reshaped = data.reshape(1, -1)
        elif axis == -1:
            data_reshaped = data.reshape(-1, data.shape[-1])
        else:
            data_moved = np.moveaxis(data, axis, -1)
            data_reshaped = data_moved.reshape(-1, data_moved.shape[-1])
        
        ar_coeffs_list = []
        ar_errors_list = []
        
        for i in range(data_reshaped.shape[0]):
            signal = data_reshaped[i]
            
            # Fit AR model using Yule-Walker equations
            try:
                ar_coeffs = self._fit_ar_model(signal, order)
                
                # Compute prediction error
                ar_error = self._compute_ar_error(signal, ar_coeffs)
                
                ar_coeffs_list.append(ar_coeffs)
                ar_errors_list.append(ar_error)
                
            except:
                # If AR fitting fails, use zeros
                ar_coeffs_list.append(np.zeros(order))
                ar_errors_list.append(0.0)
        
        ar_coeffs_array = np.array(ar_coeffs_list)
        ar_errors_array = np.array(ar_errors_list)
        
        # Reshape back
        if data.ndim == 1:
            for i in range(order):
                features[f'ar_coeff_{i+1}'] = ar_coeffs_array[0, i]
            features['ar_error'] = ar_errors_array[0]
        else:
            original_shape = list(data.shape)
            original_shape.pop(axis)
            
            for i in range(order):
                features[f'ar_coeff_{i+1}'] = ar_coeffs_array[:, i].reshape(original_shape)
            features['ar_error'] = ar_errors_array.reshape(original_shape)
        
        return features
    
    def _fit_ar_model(self, signal: np.ndarray, order: int) -> np.ndarray:
        """
        Fit AR model using Yule-Walker equations.
        
        Args:
            signal: 1D signal
            order: AR model order
            
        Returns:
            AR coefficients
        """
        # Compute autocorrelation
        autocorr = np.correlate(signal, signal, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        autocorr = autocorr[:order+1]
        autocorr = autocorr / autocorr[0]  # Normalize
        
        # Solve Yule-Walker equations
        if order == 1:
            ar_coeffs = np.array([autocorr[1]])
        else:
            # Create Toeplitz matrix
            R = np.array([[autocorr[abs(i-j)] for j in range(order)] for i in range(order)])
            r = autocorr[1:order+1]
            
            try:
                ar_coeffs = np.linalg.solve(R, r)
            except np.linalg.LinAlgError:
                ar_coeffs = np.zeros(order)
        
        return ar_coeffs
    
    def _compute_ar_error(self, signal: np.ndarray, ar_coeffs: np.ndarray) -> float:
        """
        Compute AR model prediction error.
        
        Args:
            signal: 1D signal
            ar_coeffs: AR coefficients
            
        Returns:
            Prediction error (variance)
        """
        order = len(ar_coeffs)
        
        if len(signal) <= order:
            return 0.0
        
        # Compute predictions
        predictions = np.zeros(len(signal))
        for i in range(order, len(signal)):
            prediction = np.sum(ar_coeffs * signal[i-order:i][::-1])
            predictions[i] = prediction
        
        # Compute error
        errors = signal[order:] - predictions[order:]
        ar_error = np.var(errors)
        
        return ar_error
    
    def extract_comprehensive_features(
        self,
        data: np.ndarray,
        axis: int = -1,
        include_ar: bool = True,
        ar_order: int = 4,
        include_fractal: bool = True,
        include_entropy: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        Extract comprehensive time domain features.
        
        Args:
            data: Input EEG data
            axis: Time axis
            include_ar: Whether to include AR features
            ar_order: AR model order
            include_fractal: Whether to include fractal features
            include_entropy: Whether to include entropy features
            
        Returns:
            Dictionary of all time domain features
        """
        all_features = {}
        
        # Statistical features
        stat_features = self.extract_statistical_features(data, axis)
        all_features.update(stat_features)
        
        # Higher-order moments
        moment_features = self.extract_higher_order_moments(data, axis)
        all_features.update(moment_features)
        
        # Hjorth parameters
        hjorth_features = self.extract_hjorth_parameters(data, axis)
        all_features.update(hjorth_features)
        
        # Zero crossing features
        zc_features = self.extract_zero_crossing_features(data, axis)
        all_features.update(zc_features)
        
        # Energy features
        energy_features = self.extract_energy_features(data, axis)
        all_features.update(energy_features)
        
        # Optional features
        if include_entropy:
            entropy_features = self.extract_entropy_features(data, axis)
            all_features.update(entropy_features)
        
        if include_fractal:
            fractal_features = self.extract_fractal_features(data, axis)
            all_features.update(fractal_features)
        
        if include_ar:
            ar_features = self.extract_autoregressive_features(data, ar_order, axis)
            all_features.update(ar_features)
        
        return all_features
    
    def get_feature_names(
        self,
        n_channels: int,
        include_ar: bool = True,
        ar_order: int = 4,
        include_fractal: bool = True,
        include_entropy: bool = True
    ) -> List[str]:
        """
        Get feature names for the extracted features.
        
        Args:
            n_channels: Number of EEG channels
            include_ar: Whether AR features are included
            ar_order: AR model order
            include_fractal: Whether fractal features are included
            include_entropy: Whether entropy features are included
            
        Returns:
            List of feature names
        """
        feature_names = []
        
        # Basic statistical features
        basic_features = [
            'mean', 'std', 'variance', 'rms', 'peak_to_peak',
            'max', 'min', 'mean_abs', 'skewness', 'kurtosis'
        ]
        
        for feat_name in basic_features:
            for ch in range(n_channels):
                feature_names.append(f"{feat_name}_ch{ch}")
        
        # Hjorth parameters
        hjorth_features = ['hjorth_activity', 'hjorth_mobility', 'hjorth_complexity']
        for feat_name in hjorth_features:
            for ch in range(n_channels):
                feature_names.append(f"{feat_name}_ch{ch}")
        
        # Zero crossing and energy features
        other_features = [
            'zero_crossing_rate', 'total_energy', 'average_power',
            'log_energy', 'teager_energy'
        ]
        
        for feat_name in other_features:
            for ch in range(n_channels):
                feature_names.append(f"{feat_name}_ch{ch}")
        
        # Optional features
        if include_entropy:
            for ch in range(n_channels):
                feature_names.append(f"shannon_entropy_ch{ch}")
        
        if include_fractal:
            for ch in range(n_channels):
                feature_names.append(f"higuchi_fd_ch{ch}")
        
        if include_ar:
            for i in range(ar_order):
                for ch in range(n_channels):
                    feature_names.append(f"ar_coeff_{i+1}_ch{ch}")
            
            for ch in range(n_channels):
                feature_names.append(f"ar_error_ch{ch}")
        
        return feature_names