"""
EEG signal normalization utilities.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from typing import Dict, List, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


class EEGNormalizer:
    """
    EEG signal normalization with various methods.
    """
    
    def __init__(
        self,
        method: str = 'z_score',
        axis: Optional[int] = None,
        per_channel: bool = True
    ):
        """
        Initialize EEG normalizer.
        
        Args:
            method: Normalization method ('z_score', 'min_max', 'robust', 'unit_norm', 'baseline')
            axis: Axis along which to normalize (None for global normalization)
            per_channel: Whether to normalize each channel separately
        """
        self.method = method
        self.axis = axis
        self.per_channel = per_channel
        
        # Store normalization parameters
        self.fitted = False
        self.params = {}
        
        logger.info(f"Initialized normalizer: method={method}, "
                   f"axis={axis}, per_channel={per_channel}")
    
    def fit(self, data: np.ndarray) -> 'EEGNormalizer':
        """
        Fit normalization parameters to data.
        
        Args:
            data: Input data array
            
        Returns:
            Self
        """
        if self.method == 'z_score':
            if self.per_channel and data.ndim >= 2:
                # Compute mean and std for each channel
                self.params['mean'] = np.mean(data, axis=self.axis, keepdims=True)
                self.params['std'] = np.std(data, axis=self.axis, keepdims=True)
                # Avoid division by zero
                self.params['std'][self.params['std'] == 0] = 1.0
            else:
                # Global normalization
                self.params['mean'] = np.mean(data)
                self.params['std'] = np.std(data)
                if self.params['std'] == 0:
                    self.params['std'] = 1.0
        
        elif self.method == 'min_max':
            if self.per_channel and data.ndim >= 2:
                self.params['min'] = np.min(data, axis=self.axis, keepdims=True)
                self.params['max'] = np.max(data, axis=self.axis, keepdims=True)
                # Avoid division by zero
                range_vals = self.params['max'] - self.params['min']
                range_vals[range_vals == 0] = 1.0
                self.params['range'] = range_vals
            else:
                self.params['min'] = np.min(data)
                self.params['max'] = np.max(data)
                range_val = self.params['max'] - self.params['min']
                self.params['range'] = range_val if range_val != 0 else 1.0
        
        elif self.method == 'robust':
            if self.per_channel and data.ndim >= 2:
                self.params['median'] = np.median(data, axis=self.axis, keepdims=True)
                # Compute MAD (Median Absolute Deviation)
                mad = np.median(np.abs(data - self.params['median']), axis=self.axis, keepdims=True)
                mad[mad == 0] = 1.0
                self.params['mad'] = mad
            else:
                self.params['median'] = np.median(data)
                mad = np.median(np.abs(data - self.params['median']))
                self.params['mad'] = mad if mad != 0 else 1.0
        
        elif self.method == 'unit_norm':
            if self.per_channel and data.ndim >= 2:
                self.params['norm'] = np.linalg.norm(data, axis=self.axis, keepdims=True)
                self.params['norm'][self.params['norm'] == 0] = 1.0
            else:
                norm_val = np.linalg.norm(data)
                self.params['norm'] = norm_val if norm_val != 0 else 1.0
        
        elif self.method == 'baseline':
            # For baseline normalization, we need baseline period
            # This will be handled in transform method
            pass
        
        else:
            raise ValueError(f"Unknown normalization method: {self.method}")
        
        self.fitted = True
        logger.debug(f"Fitted {self.method} normalization parameters")
        
        return self
    
    def transform(
        self,
        data: np.ndarray,
        baseline_period: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        Apply normalization to data.
        
        Args:
            data: Input data array
            baseline_period: Baseline period (start, end) for baseline normalization
            
        Returns:
            Normalized data
        """
        if not self.fitted and self.method != 'baseline':
            raise ValueError("Normalizer must be fitted first")
        
        if self.method == 'z_score':
            normalized = (data - self.params['mean']) / self.params['std']
        
        elif self.method == 'min_max':
            normalized = (data - self.params['min']) / self.params['range']
        
        elif self.method == 'robust':
            normalized = (data - self.params['median']) / self.params['mad']
        
        elif self.method == 'unit_norm':
            normalized = data / self.params['norm']
        
        elif self.method == 'baseline':
            if baseline_period is None:
                raise ValueError("Baseline period required for baseline normalization")
            
            start_idx, end_idx = baseline_period
            
            if self.per_channel and data.ndim >= 2:
                # Compute baseline statistics for each channel
                baseline_data = data[..., start_idx:end_idx]
                baseline_mean = np.mean(baseline_data, axis=-1, keepdims=True)
                baseline_std = np.std(baseline_data, axis=-1, keepdims=True)
                baseline_std[baseline_std == 0] = 1.0
                
                # Apply baseline correction
                normalized = (data - baseline_mean) / baseline_std
            else:
                # Global baseline correction
                baseline_data = data[start_idx:end_idx]
                baseline_mean = np.mean(baseline_data)
                baseline_std = np.std(baseline_data)
                if baseline_std == 0:
                    baseline_std = 1.0
                
                normalized = (data - baseline_mean) / baseline_std
        
        else:
            raise ValueError(f"Unknown normalization method: {self.method}")
        
        return normalized
    
    def fit_transform(
        self,
        data: np.ndarray,
        baseline_period: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        Fit normalizer and transform data in one step.
        
        Args:
            data: Input data array
            baseline_period: Baseline period for baseline normalization
            
        Returns:
            Normalized data
        """
        if self.method != 'baseline':
            self.fit(data)
        
        return self.transform(data, baseline_period)
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """
        Inverse transform normalized data back to original scale.
        
        Args:
            data: Normalized data array
            
        Returns:
            Data in original scale
        """
        if not self.fitted:
            raise ValueError("Normalizer must be fitted first")
        
        if self.method == 'z_score':
            original = data * self.params['std'] + self.params['mean']
        
        elif self.method == 'min_max':
            original = data * self.params['range'] + self.params['min']
        
        elif self.method == 'robust':
            original = data * self.params['mad'] + self.params['median']
        
        elif self.method == 'unit_norm':
            original = data * self.params['norm']
        
        elif self.method == 'baseline':
            logger.warning("Inverse transform not available for baseline normalization")
            return data
        
        else:
            raise ValueError(f"Unknown normalization method: {self.method}")
        
        return original


class AdaptiveNormalizer:
    """
    Adaptive normalization that adjusts to data characteristics.
    """
    
    def __init__(
        self,
        window_size: int = 1000,
        update_rate: float = 0.01,
        method: str = 'z_score'
    ):
        """
        Initialize adaptive normalizer.
        
        Args:
            window_size: Size of sliding window for adaptation
            update_rate: Learning rate for parameter updates
            method: Base normalization method
        """
        self.window_size = window_size
        self.update_rate = update_rate
        self.method = method
        
        # Initialize parameters
        self.running_mean = None
        self.running_var = None
        self.n_samples = 0
    
    def update_parameters(self, data: np.ndarray):
        """
        Update normalization parameters with new data.
        
        Args:
            data: New data batch
        """
        batch_mean = np.mean(data, axis=-1, keepdims=True)
        batch_var = np.var(data, axis=-1, keepdims=True)
        
        if self.running_mean is None:
            self.running_mean = batch_mean
            self.running_var = batch_var
        else:
            # Exponential moving average
            self.running_mean = (1 - self.update_rate) * self.running_mean + \
                              self.update_rate * batch_mean
            self.running_var = (1 - self.update_rate) * self.running_var + \
                             self.update_rate * batch_var
        
        self.n_samples += data.shape[-1]
    
    def normalize(self, data: np.ndarray) -> np.ndarray:
        """
        Apply adaptive normalization.
        
        Args:
            data: Input data
            
        Returns:
            Normalized data
        """
        # Update parameters with current data
        self.update_parameters(data)
        
        # Apply normalization
        if self.method == 'z_score':
            std = np.sqrt(self.running_var)
            std[std == 0] = 1.0
            normalized = (data - self.running_mean) / std
        else:
            raise ValueError(f"Adaptive normalization not implemented for {self.method}")
        
        return normalized


def apply_car(data: np.ndarray, axis: int = 0) -> np.ndarray:
    """
    Apply Common Average Reference (CAR) to EEG data.
    
    Args:
        data: EEG data array
        axis: Channel axis
        
    Returns:
        CAR-referenced data
    """
    # Compute average across channels
    avg_ref = np.mean(data, axis=axis, keepdims=True)
    
    # Subtract average reference
    car_data = data - avg_ref
    
    logger.debug("Applied Common Average Reference")
    
    return car_data


def apply_laplacian(
    data: np.ndarray,
    channel_positions: Dict[str, Tuple[float, float]],
    channel_names: List[str],
    axis: int = 0
) -> np.ndarray:
    """
    Apply Laplacian spatial filter to EEG data.
    
    Args:
        data: EEG data array
        channel_positions: Dictionary mapping channel names to 2D positions
        channel_names: List of channel names
        axis: Channel axis
        
    Returns:
        Laplacian-filtered data
    """
    n_channels = data.shape[axis]
    
    if len(channel_names) != n_channels:
        raise ValueError("Number of channel names must match data dimensions")
    
    # Create Laplacian filter matrix
    laplacian_matrix = np.eye(n_channels)
    
    for i, ch_name in enumerate(channel_names):
        if ch_name not in channel_positions:
            continue
        
        ch_pos = channel_positions[ch_name]
        
        # Find neighboring channels
        neighbors = []
        distances = []
        
        for j, neighbor_name in enumerate(channel_names):
            if i != j and neighbor_name in channel_positions:
                neighbor_pos = channel_positions[neighbor_name]
                distance = np.sqrt((ch_pos[0] - neighbor_pos[0])**2 + 
                                 (ch_pos[1] - neighbor_pos[1])**2)
                neighbors.append(j)
                distances.append(distance)
        
        if neighbors:
            # Use 4 nearest neighbors
            distances = np.array(distances)
            nearest_indices = np.argsort(distances)[:4]
            nearest_neighbors = [neighbors[idx] for idx in nearest_indices]
            
            # Set Laplacian weights
            weight = 1.0 / len(nearest_neighbors)
            for neighbor_idx in nearest_neighbors:
                laplacian_matrix[i, neighbor_idx] = -weight
    
    # Apply Laplacian filter
    if axis == 0:
        filtered_data = laplacian_matrix @ data
    else:
        # Move channel axis to first position
        data_moved = np.moveaxis(data, axis, 0)
        filtered_moved = laplacian_matrix @ data_moved
        filtered_data = np.moveaxis(filtered_moved, 0, axis)
    
    logger.debug("Applied Laplacian spatial filter")
    
    return filtered_data


def remove_baseline(
    data: np.ndarray,
    baseline_period: Tuple[int, int],
    method: str = 'mean',
    axis: int = -1
) -> np.ndarray:
    """
    Remove baseline from EEG data.
    
    Args:
        data: EEG data array
        baseline_period: Baseline period (start, end) indices
        method: Baseline removal method ('mean', 'median', 'linear')
        axis: Time axis
        
    Returns:
        Baseline-corrected data
    """
    start_idx, end_idx = baseline_period
    
    # Extract baseline data
    baseline_slice = [slice(None)] * data.ndim
    baseline_slice[axis] = slice(start_idx, end_idx)
    baseline_data = data[tuple(baseline_slice)]
    
    if method == 'mean':
        baseline_value = np.mean(baseline_data, axis=axis, keepdims=True)
    elif method == 'median':
        baseline_value = np.median(baseline_data, axis=axis, keepdims=True)
    elif method == 'linear':
        # Linear detrending of baseline
        baseline_mean = np.mean(baseline_data, axis=axis, keepdims=True)
        # For simplicity, use mean baseline (full linear detrending would be more complex)
        baseline_value = baseline_mean
    else:
        raise ValueError(f"Unknown baseline method: {method}")
    
    # Remove baseline
    corrected_data = data - baseline_value
    
    logger.debug(f"Removed baseline using {method} method")
    
    return corrected_data