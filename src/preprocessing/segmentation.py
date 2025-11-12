"""
EEG signal segmentation utilities.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


class EEGSegmenter:
    """
    EEG signal segmentation for windowing and epoching.
    """
    
    def __init__(
        self,
        window_size: float,
        overlap: float = 0.0,
        sampling_rate: float = 200.0
    ):
        """
        Initialize EEG segmenter.
        
        Args:
            window_size: Window size in seconds
            overlap: Overlap ratio (0.0 to 1.0)
            sampling_rate: Sampling rate in Hz
        """
        self.window_size = window_size
        self.overlap = overlap
        self.sampling_rate = sampling_rate
        
        # Calculate window parameters
        self.window_samples = int(window_size * sampling_rate)
        self.step_samples = int(self.window_samples * (1 - overlap))
        
        if self.overlap < 0 or self.overlap >= 1:
            raise ValueError("Overlap must be between 0 and 1")
        
        logger.info(f"Initialized segmenter: window={window_size}s, "
                   f"overlap={overlap}, samples={self.window_samples}")
    
    def segment_signal(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> np.ndarray:
        """
        Segment signal into overlapping windows.
        
        Args:
            data: Input signal array
            axis: Axis along which to segment (time axis)
            
        Returns:
            Segmented data array with shape (..., n_windows, window_samples)
        """
        # Move time axis to the end if necessary
        if axis != -1:
            data = np.moveaxis(data, axis, -1)
        
        n_samples = data.shape[-1]
        n_windows = (n_samples - self.window_samples) // self.step_samples + 1
        
        if n_windows <= 0:
            raise ValueError(f"Signal too short for segmentation. "
                           f"Need at least {self.window_samples} samples, got {n_samples}")
        
        # Create output array
        output_shape = data.shape[:-1] + (n_windows, self.window_samples)
        segments = np.zeros(output_shape, dtype=data.dtype)
        
        # Extract windows
        for i in range(n_windows):
            start_idx = i * self.step_samples
            end_idx = start_idx + self.window_samples
            segments[..., i, :] = data[..., start_idx:end_idx]
        
        logger.debug(f"Segmented signal into {n_windows} windows")
        
        return segments
    
    def segment_with_labels(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        axis: int = -1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Segment signal and propagate labels.
        
        Args:
            data: Input signal array
            labels: Label array (one label per sample or per trial)
            axis: Axis along which to segment (time axis)
            
        Returns:
            Tuple of (segmented_data, segmented_labels)
        """
        segments = self.segment_signal(data, axis)
        
        # Handle label propagation
        if labels.ndim == 0 or len(labels) == 1:
            # Single label for entire signal
            n_windows = segments.shape[-2]
            segment_labels = np.full(n_windows, labels.item() if labels.ndim == 0 else labels[0])
        
        elif len(labels) == data.shape[axis]:
            # One label per sample - take majority vote in each window
            n_windows = segments.shape[-2]
            segment_labels = np.zeros(n_windows, dtype=labels.dtype)
            
            for i in range(n_windows):
                start_idx = i * self.step_samples
                end_idx = start_idx + self.window_samples
                window_labels = labels[start_idx:end_idx]
                
                # Majority vote
                unique_labels, counts = np.unique(window_labels, return_counts=True)
                segment_labels[i] = unique_labels[np.argmax(counts)]
        
        else:
            # Assume one label per trial/segment
            segment_labels = labels
        
        return segments, segment_labels
    
    def segment_trials(
        self,
        data: np.ndarray,
        trial_starts: List[int],
        trial_lengths: Optional[List[int]] = None,
        axis: int = -1
    ) -> List[np.ndarray]:
        """
        Segment data into trials based on start indices.
        
        Args:
            data: Input signal array
            trial_starts: List of trial start indices
            trial_lengths: Optional list of trial lengths (if None, use window_samples)
            axis: Axis along which to segment (time axis)
            
        Returns:
            List of trial arrays
        """
        if axis != -1:
            data = np.moveaxis(data, axis, -1)
        
        if trial_lengths is None:
            trial_lengths = [self.window_samples] * len(trial_starts)
        
        if len(trial_starts) != len(trial_lengths):
            raise ValueError("trial_starts and trial_lengths must have same length")
        
        trials = []
        for start_idx, length in zip(trial_starts, trial_lengths):
            end_idx = start_idx + length
            
            if end_idx > data.shape[-1]:
                logger.warning(f"Trial extends beyond data length: {end_idx} > {data.shape[-1]}")
                end_idx = data.shape[-1]
                length = end_idx - start_idx
            
            trial_data = data[..., start_idx:end_idx]
            trials.append(trial_data)
        
        logger.info(f"Extracted {len(trials)} trials")
        
        return trials
    
    def sliding_window_segments(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> np.ndarray:
        """
        Create sliding window segments with specified overlap.
        
        Args:
            data: Input signal array
            axis: Axis along which to segment (time axis)
            
        Returns:
            Segmented data with sliding windows
        """
        return self.segment_signal(data, axis)
    
    def non_overlapping_segments(
        self,
        data: np.ndarray,
        axis: int = -1
    ) -> np.ndarray:
        """
        Create non-overlapping segments.
        
        Args:
            data: Input signal array
            axis: Axis along which to segment (time axis)
            
        Returns:
            Non-overlapping segments
        """
        # Temporarily set overlap to 0
        original_overlap = self.overlap
        original_step = self.step_samples
        
        self.overlap = 0.0
        self.step_samples = self.window_samples
        
        try:
            segments = self.segment_signal(data, axis)
        finally:
            # Restore original settings
            self.overlap = original_overlap
            self.step_samples = original_step
        
        return segments
    
    def get_segment_times(
        self,
        n_segments: int,
        start_time: float = 0.0
    ) -> np.ndarray:
        """
        Get time stamps for segments.
        
        Args:
            n_segments: Number of segments
            start_time: Start time in seconds
            
        Returns:
            Array of segment start times
        """
        step_time = self.step_samples / self.sampling_rate
        times = start_time + np.arange(n_segments) * step_time
        
        return times
    
    def reconstruct_signal(
        self,
        segments: np.ndarray,
        original_length: Optional[int] = None,
        method: str = 'overlap_add'
    ) -> np.ndarray:
        """
        Reconstruct signal from overlapping segments.
        
        Args:
            segments: Segmented data array with shape (..., n_windows, window_samples)
            original_length: Original signal length (if None, estimate from segments)
            method: Reconstruction method ('overlap_add', 'first_only')
            
        Returns:
            Reconstructed signal
        """
        n_windows, window_samples = segments.shape[-2:]
        
        if original_length is None:
            # Estimate original length
            original_length = (n_windows - 1) * self.step_samples + window_samples
        
        # Create output array
        output_shape = segments.shape[:-2] + (original_length,)
        reconstructed = np.zeros(output_shape, dtype=segments.dtype)
        
        if method == 'overlap_add':
            # Overlap-add reconstruction
            weight_sum = np.zeros(original_length)
            
            for i in range(n_windows):
                start_idx = i * self.step_samples
                end_idx = min(start_idx + window_samples, original_length)
                actual_length = end_idx - start_idx
                
                # Add segment with weighting
                reconstructed[..., start_idx:end_idx] += segments[..., i, :actual_length]
                weight_sum[start_idx:end_idx] += 1
            
            # Normalize by overlap count
            weight_sum[weight_sum == 0] = 1  # Avoid division by zero
            reconstructed = reconstructed / weight_sum
        
        elif method == 'first_only':
            # Use only the first occurrence of each sample
            used_samples = np.zeros(original_length, dtype=bool)
            
            for i in range(n_windows):
                start_idx = i * self.step_samples
                end_idx = min(start_idx + window_samples, original_length)
                
                # Find unused samples in this window
                window_mask = ~used_samples[start_idx:end_idx]
                actual_length = end_idx - start_idx
                
                # Copy unused samples
                reconstructed[..., start_idx:end_idx][..., window_mask] = \
                    segments[..., i, :actual_length][..., window_mask]
                
                # Mark samples as used
                used_samples[start_idx:end_idx] = True
        
        else:
            raise ValueError(f"Unknown reconstruction method: {method}")
        
        return reconstructed


class EventBasedSegmenter:
    """
    Event-based segmentation for EEG data.
    """
    
    def __init__(
        self,
        pre_event: float = 0.2,
        post_event: float = 0.8,
        sampling_rate: float = 200.0
    ):
        """
        Initialize event-based segmenter.
        
        Args:
            pre_event: Time before event in seconds
            post_event: Time after event in seconds
            sampling_rate: Sampling rate in Hz
        """
        self.pre_event = pre_event
        self.post_event = post_event
        self.sampling_rate = sampling_rate
        
        self.pre_samples = int(pre_event * sampling_rate)
        self.post_samples = int(post_event * sampling_rate)
        self.epoch_samples = self.pre_samples + self.post_samples
        
        logger.info(f"Initialized event-based segmenter: "
                   f"pre={pre_event}s, post={post_event}s, "
                   f"epoch_length={self.epoch_samples} samples")
    
    def extract_epochs(
        self,
        data: np.ndarray,
        events: List[int],
        event_labels: Optional[List] = None,
        axis: int = -1
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Extract epochs around events.
        
        Args:
            data: Input signal array
            events: List of event sample indices
            event_labels: Optional list of event labels
            axis: Axis along which to extract epochs (time axis)
            
        Returns:
            Tuple of (epochs, labels) where epochs has shape (..., n_events, epoch_samples)
        """
        if axis != -1:
            data = np.moveaxis(data, axis, -1)
        
        n_samples = data.shape[-1]
        valid_events = []
        valid_labels = []
        
        # Filter events that have enough data before and after
        for i, event_idx in enumerate(events):
            if (event_idx >= self.pre_samples and 
                event_idx + self.post_samples <= n_samples):
                valid_events.append(event_idx)
                if event_labels is not None:
                    valid_labels.append(event_labels[i])
        
        if not valid_events:
            raise ValueError("No valid events found with sufficient surrounding data")
        
        # Extract epochs
        n_events = len(valid_events)
        output_shape = data.shape[:-1] + (n_events, self.epoch_samples)
        epochs = np.zeros(output_shape, dtype=data.dtype)
        
        for i, event_idx in enumerate(valid_events):
            start_idx = event_idx - self.pre_samples
            end_idx = event_idx + self.post_samples
            epochs[..., i, :] = data[..., start_idx:end_idx]
        
        labels_array = np.array(valid_labels) if valid_labels else None
        
        logger.info(f"Extracted {n_events} epochs from {len(events)} events")
        
        return epochs, labels_array
    
    def get_epoch_times(self) -> np.ndarray:
        """
        Get time vector for epochs.
        
        Returns:
            Time vector relative to event onset
        """
        times = np.arange(-self.pre_samples, self.post_samples) / self.sampling_rate
        return times