"""
EEG signal filtering utilities.
"""

import numpy as np
from scipy import signal
from typing import Dict, List, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


class BandpassFilter:
    """
    Bandpass filter for EEG signals.
    """
    
    def __init__(
        self,
        low_freq: float,
        high_freq: float,
        sampling_rate: float,
        filter_type: str = 'butterworth',
        order: int = 4
    ):
        """
        Initialize bandpass filter.
        
        Args:
            low_freq: Low cutoff frequency in Hz
            high_freq: High cutoff frequency in Hz
            sampling_rate: Sampling rate in Hz
            filter_type: Type of filter ('butterworth', 'chebyshev1', 'chebyshev2', 'elliptic')
            order: Filter order
        """
        self.low_freq = low_freq
        self.high_freq = high_freq
        self.sampling_rate = sampling_rate
        self.filter_type = filter_type
        self.order = order
        
        # Validate parameters
        self._validate_parameters()
        
        # Design filter
        self.sos = self._design_filter()
    
    def _validate_parameters(self):
        """Validate filter parameters."""
        if self.low_freq >= self.high_freq:
            raise ValueError("Low frequency must be less than high frequency")
        
        if self.high_freq >= self.sampling_rate / 2:
            raise ValueError("High frequency must be less than Nyquist frequency")
        
        if self.low_freq <= 0:
            raise ValueError("Low frequency must be positive")
    
    def _design_filter(self):
        """Design the filter."""
        nyquist = self.sampling_rate / 2
        low_norm = self.low_freq / nyquist
        high_norm = self.high_freq / nyquist
        
        if self.filter_type == 'butterworth':
            sos = signal.butter(
                self.order, [low_norm, high_norm],
                btype='band', output='sos'
            )
        elif self.filter_type == 'chebyshev1':
            sos = signal.cheby1(
                self.order, 1, [low_norm, high_norm],
                btype='band', output='sos'
            )
        elif self.filter_type == 'chebyshev2':
            sos = signal.cheby2(
                self.order, 40, [low_norm, high_norm],
                btype='band', output='sos'
            )
        elif self.filter_type == 'elliptic':
            sos = signal.ellip(
                self.order, 1, 40, [low_norm, high_norm],
                btype='band', output='sos'
            )
        else:
            raise ValueError(f"Unknown filter type: {self.filter_type}")
        
        return sos
    
    def apply(self, data: np.ndarray, axis: int = -1) -> np.ndarray:
        """
        Apply bandpass filter to data.
        
        Args:
            data: Input data array
            axis: Axis along which to apply filter
            
        Returns:
            Filtered data
        """
        return signal.sosfiltfilt(self.sos, data, axis=axis)
    
    def get_frequency_response(self, n_points: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get frequency response of the filter.
        
        Args:
            n_points: Number of points for frequency response
            
        Returns:
            Tuple of (frequencies, magnitude response)
        """
        w, h = signal.sosfreqz(self.sos, worN=n_points, fs=self.sampling_rate)
        return w, np.abs(h)


class NotchFilter:
    """
    Notch filter for removing power line interference.
    """
    
    def __init__(
        self,
        notch_freq: float,
        sampling_rate: float,
        quality_factor: float = 30.0
    ):
        """
        Initialize notch filter.
        
        Args:
            notch_freq: Frequency to notch out (e.g., 50 or 60 Hz)
            sampling_rate: Sampling rate in Hz
            quality_factor: Quality factor of the notch filter
        """
        self.notch_freq = notch_freq
        self.sampling_rate = sampling_rate
        self.quality_factor = quality_factor
        
        # Design filter
        self.sos = self._design_filter()
    
    def _design_filter(self):
        """Design the notch filter."""
        nyquist = self.sampling_rate / 2
        freq_norm = self.notch_freq / nyquist
        
        # Calculate bandwidth
        bandwidth = freq_norm / self.quality_factor
        
        # Design notch filter
        sos = signal.iirnotch(freq_norm, self.quality_factor, fs=self.sampling_rate)
        
        return sos
    
    def apply(self, data: np.ndarray, axis: int = -1) -> np.ndarray:
        """
        Apply notch filter to data.
        
        Args:
            data: Input data array
            axis: Axis along which to apply filter
            
        Returns:
            Filtered data
        """
        return signal.sosfiltfilt(self.sos, data, axis=axis)


class FilterBank:
    """
    Filter bank for extracting multiple frequency bands.
    """
    
    def __init__(
        self,
        frequency_bands: Dict[str, Tuple[float, float]],
        sampling_rate: float,
        filter_type: str = 'butterworth',
        order: int = 4
    ):
        """
        Initialize filter bank.
        
        Args:
            frequency_bands: Dictionary mapping band names to (low_freq, high_freq)
            sampling_rate: Sampling rate in Hz
            filter_type: Type of filter
            order: Filter order
        """
        self.frequency_bands = frequency_bands
        self.sampling_rate = sampling_rate
        self.filter_type = filter_type
        self.order = order
        
        # Create filters for each band
        self.filters = {}
        for band_name, (low_freq, high_freq) in frequency_bands.items():
            self.filters[band_name] = BandpassFilter(
                low_freq, high_freq, sampling_rate, filter_type, order
            )
    
    def apply(self, data: np.ndarray, axis: int = -1) -> Dict[str, np.ndarray]:
        """
        Apply filter bank to data.
        
        Args:
            data: Input data array
            axis: Axis along which to apply filters
            
        Returns:
            Dictionary mapping band names to filtered data
        """
        filtered_data = {}
        
        for band_name, filter_obj in self.filters.items():
            filtered_data[band_name] = filter_obj.apply(data, axis=axis)
        
        return filtered_data
    
    def get_band_power(
        self,
        data: np.ndarray,
        axis: int = -1,
        method: str = 'welch'
    ) -> Dict[str, np.ndarray]:
        """
        Calculate power in each frequency band.
        
        Args:
            data: Input data array
            axis: Axis along which to calculate power
            method: Method for power calculation ('welch', 'periodogram', 'rms')
            
        Returns:
            Dictionary mapping band names to power values
        """
        band_powers = {}
        
        for band_name, filter_obj in self.filters.items():
            # Filter data
            filtered_data = filter_obj.apply(data, axis=axis)
            
            # Calculate power
            if method == 'welch':
                # Use Welch's method for power spectral density
                freqs, psd = signal.welch(
                    filtered_data,
                    fs=self.sampling_rate,
                    axis=axis
                )
                # Integrate PSD over frequency band
                band_power = np.trapz(psd, freqs, axis=axis)
            
            elif method == 'periodogram':
                # Use periodogram for power spectral density
                freqs, psd = signal.periodogram(
                    filtered_data,
                    fs=self.sampling_rate,
                    axis=axis
                )
                # Integrate PSD over frequency band
                band_power = np.trapz(psd, freqs, axis=axis)
            
            elif method == 'rms':
                # Use RMS power
                band_power = np.sqrt(np.mean(filtered_data**2, axis=axis))
            
            else:
                raise ValueError(f"Unknown power calculation method: {method}")
            
            band_powers[band_name] = band_power
        
        return band_powers


class HighpassFilter:
    """
    Highpass filter for removing DC and low-frequency drift.
    """
    
    def __init__(
        self,
        cutoff_freq: float,
        sampling_rate: float,
        filter_type: str = 'butterworth',
        order: int = 4
    ):
        """
        Initialize highpass filter.
        
        Args:
            cutoff_freq: Cutoff frequency in Hz
            sampling_rate: Sampling rate in Hz
            filter_type: Type of filter
            order: Filter order
        """
        self.cutoff_freq = cutoff_freq
        self.sampling_rate = sampling_rate
        self.filter_type = filter_type
        self.order = order
        
        # Design filter
        self.sos = self._design_filter()
    
    def _design_filter(self):
        """Design the highpass filter."""
        nyquist = self.sampling_rate / 2
        freq_norm = self.cutoff_freq / nyquist
        
        if self.filter_type == 'butterworth':
            sos = signal.butter(
                self.order, freq_norm,
                btype='high', output='sos'
            )
        elif self.filter_type == 'chebyshev1':
            sos = signal.cheby1(
                self.order, 1, freq_norm,
                btype='high', output='sos'
            )
        elif self.filter_type == 'chebyshev2':
            sos = signal.cheby2(
                self.order, 40, freq_norm,
                btype='high', output='sos'
            )
        elif self.filter_type == 'elliptic':
            sos = signal.ellip(
                self.order, 1, 40, freq_norm,
                btype='high', output='sos'
            )
        else:
            raise ValueError(f"Unknown filter type: {self.filter_type}")
        
        return sos
    
    def apply(self, data: np.ndarray, axis: int = -1) -> np.ndarray:
        """
        Apply highpass filter to data.
        
        Args:
            data: Input data array
            axis: Axis along which to apply filter
            
        Returns:
            Filtered data
        """
        return signal.sosfiltfilt(self.sos, data, axis=axis)


class LowpassFilter:
    """
    Lowpass filter for anti-aliasing and noise reduction.
    """
    
    def __init__(
        self,
        cutoff_freq: float,
        sampling_rate: float,
        filter_type: str = 'butterworth',
        order: int = 4
    ):
        """
        Initialize lowpass filter.
        
        Args:
            cutoff_freq: Cutoff frequency in Hz
            sampling_rate: Sampling rate in Hz
            filter_type: Type of filter
            order: Filter order
        """
        self.cutoff_freq = cutoff_freq
        self.sampling_rate = sampling_rate
        self.filter_type = filter_type
        self.order = order
        
        # Design filter
        self.sos = self._design_filter()
    
    def _design_filter(self):
        """Design the lowpass filter."""
        nyquist = self.sampling_rate / 2
        freq_norm = self.cutoff_freq / nyquist
        
        if self.filter_type == 'butterworth':
            sos = signal.butter(
                self.order, freq_norm,
                btype='low', output='sos'
            )
        elif self.filter_type == 'chebyshev1':
            sos = signal.cheby1(
                self.order, 1, freq_norm,
                btype='low', output='sos'
            )
        elif self.filter_type == 'chebyshev2':
            sos = signal.cheby2(
                self.order, 40, freq_norm,
                btype='low', output='sos'
            )
        elif self.filter_type == 'elliptic':
            sos = signal.ellip(
                self.order, 1, 40, freq_norm,
                btype='low', output='sos'
            )
        else:
            raise ValueError(f"Unknown filter type: {self.filter_type}")
        
        return sos
    
    def apply(self, data: np.ndarray, axis: int = -1) -> np.ndarray:
        """
        Apply lowpass filter to data.
        
        Args:
            data: Input data array
            axis: Axis along which to apply filter
            
        Returns:
            Filtered data
        """
        return signal.sosfiltfilt(self.sos, data, axis=axis)