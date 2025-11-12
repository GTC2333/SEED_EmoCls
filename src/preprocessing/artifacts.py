"""
Artifact removal utilities for EEG signals.
"""

import numpy as np
from sklearn.decomposition import FastICA
from scipy import signal, linalg
from typing import Dict, List, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


class ICADenoiser:
    """
    Independent Component Analysis (ICA) based artifact removal.
    """
    
    def __init__(
        self,
        n_components: Optional[int] = None,
        algorithm: str = 'parallel',
        fun: str = 'logcosh',
        max_iter: int = 200,
        random_state: int = 42
    ):
        """
        Initialize ICA denoiser.
        
        Args:
            n_components: Number of components to extract
            algorithm: ICA algorithm ('parallel', 'deflation')
            fun: Functional form of G function ('logcosh', 'exp', 'cube')
            max_iter: Maximum number of iterations
            random_state: Random seed
        """
        self.n_components = n_components
        self.algorithm = algorithm
        self.fun = fun
        self.max_iter = max_iter
        self.random_state = random_state
        
        self.ica = None
        self.artifact_components = []
    
    def fit(self, data: np.ndarray) -> 'ICADenoiser':
        """
        Fit ICA to the data.
        
        Args:
            data: EEG data array of shape (n_channels, n_samples)
            
        Returns:
            Self
        """
        # Initialize ICA
        self.ica = FastICA(
            n_components=self.n_components,
            algorithm=self.algorithm,
            fun=self.fun,
            max_iter=self.max_iter,
            random_state=self.random_state
        )
        
        # Fit ICA (transpose for sklearn format)
        self.ica.fit(data.T)
        
        logger.info(f"ICA fitted with {self.ica.n_components_} components")
        
        return self
    
    def get_components(self, data: np.ndarray) -> np.ndarray:
        """
        Get ICA components.
        
        Args:
            data: EEG data array of shape (n_channels, n_samples)
            
        Returns:
            ICA components of shape (n_components, n_samples)
        """
        if self.ica is None:
            raise ValueError("ICA must be fitted first")
        
        # Transform data to get components
        components = self.ica.transform(data.T).T
        
        return components
    
    def identify_artifact_components(
        self,
        data: np.ndarray,
        method: str = 'threshold',
        threshold: float = 3.0,
        artifact_channels: Optional[List[int]] = None
    ) -> List[int]:
        """
        Identify artifact components.
        
        Args:
            data: EEG data array of shape (n_channels, n_samples)
            method: Method for artifact identification ('threshold', 'correlation')
            threshold: Threshold for artifact detection
            artifact_channels: Known artifact channels for correlation method
            
        Returns:
            List of artifact component indices
        """
        if self.ica is None:
            raise ValueError("ICA must be fitted first")
        
        components = self.get_components(data)
        artifact_components = []
        
        if method == 'threshold':
            # Identify components with high variance or extreme values
            for i, component in enumerate(components):
                # Check for high variance (potential muscle artifacts)
                if np.std(component) > threshold * np.median([np.std(c) for c in components]):
                    artifact_components.append(i)
                
                # Check for extreme values (potential eye blinks/movements)
                if np.max(np.abs(component)) > threshold * np.median([np.max(np.abs(c)) for c in components]):
                    artifact_components.append(i)
        
        elif method == 'correlation' and artifact_channels is not None:
            # Correlate components with known artifact channels
            for i, component in enumerate(components):
                for ch_idx in artifact_channels:
                    correlation = np.corrcoef(component, data[ch_idx])[0, 1]
                    if abs(correlation) > threshold / 10:  # Adjust threshold for correlation
                        artifact_components.append(i)
                        break
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Remove duplicates
        artifact_components = list(set(artifact_components))
        self.artifact_components = artifact_components
        
        logger.info(f"Identified {len(artifact_components)} artifact components: {artifact_components}")
        
        return artifact_components
    
    def remove_artifacts(
        self,
        data: np.ndarray,
        artifact_components: Optional[List[int]] = None
    ) -> np.ndarray:
        """
        Remove artifact components from data.
        
        Args:
            data: EEG data array of shape (n_channels, n_samples)
            artifact_components: List of component indices to remove
            
        Returns:
            Cleaned data
        """
        if self.ica is None:
            raise ValueError("ICA must be fitted first")
        
        if artifact_components is None:
            artifact_components = self.artifact_components
        
        if not artifact_components:
            logger.warning("No artifact components specified, returning original data")
            return data
        
        # Get ICA components
        components = self.ica.transform(data.T)
        
        # Zero out artifact components
        components_clean = components.copy()
        components_clean[:, artifact_components] = 0
        
        # Reconstruct data
        data_clean = self.ica.inverse_transform(components_clean).T
        
        logger.info(f"Removed {len(artifact_components)} artifact components")
        
        return data_clean
    
    def apply(self, data: np.ndarray, auto_identify: bool = True) -> np.ndarray:
        """
        Apply ICA denoising to data.
        
        Args:
            data: EEG data array of shape (n_channels, n_samples)
            auto_identify: Whether to automatically identify artifact components
            
        Returns:
            Cleaned data
        """
        # Fit ICA if not already fitted
        if self.ica is None:
            self.fit(data)
        
        # Identify artifacts if requested
        if auto_identify:
            self.identify_artifact_components(data)
        
        # Remove artifacts
        return self.remove_artifacts(data)


class SSPDenoiser:
    """
    Signal Space Projection (SSP) based artifact removal.
    """
    
    def __init__(self, n_projectors: int = 3):
        """
        Initialize SSP denoiser.
        
        Args:
            n_projectors: Number of projectors to compute
        """
        self.n_projectors = n_projectors
        self.projectors = []
    
    def compute_projectors(
        self,
        artifact_data: np.ndarray,
        method: str = 'svd'
    ) -> List[np.ndarray]:
        """
        Compute SSP projectors from artifact data.
        
        Args:
            artifact_data: Artifact data array of shape (n_channels, n_samples)
            method: Method for computing projectors ('svd', 'eig')
            
        Returns:
            List of projector matrices
        """
        if method == 'svd':
            # Use SVD to find principal components of artifact
            U, s, Vt = linalg.svd(artifact_data, full_matrices=False)
            
            # Take first n_projectors components
            projectors = []
            for i in range(min(self.n_projectors, U.shape[1])):
                # Create projector matrix
                projector = np.outer(U[:, i], U[:, i])
                projectors.append(projector)
        
        elif method == 'eig':
            # Use eigendecomposition of covariance matrix
            cov_matrix = np.cov(artifact_data)
            eigenvals, eigenvecs = linalg.eigh(cov_matrix)
            
            # Sort by eigenvalue (descending)
            idx = np.argsort(eigenvals)[::-1]
            eigenvecs = eigenvecs[:, idx]
            
            # Take first n_projectors components
            projectors = []
            for i in range(min(self.n_projectors, eigenvecs.shape[1])):
                # Create projector matrix
                projector = np.outer(eigenvecs[:, i], eigenvecs[:, i])
                projectors.append(projector)
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        self.projectors = projectors
        
        logger.info(f"Computed {len(projectors)} SSP projectors")
        
        return projectors
    
    def apply_projectors(
        self,
        data: np.ndarray,
        projectors: Optional[List[np.ndarray]] = None
    ) -> np.ndarray:
        """
        Apply SSP projectors to remove artifacts.
        
        Args:
            data: EEG data array of shape (n_channels, n_samples)
            projectors: List of projector matrices to apply
            
        Returns:
            Cleaned data
        """
        if projectors is None:
            projectors = self.projectors
        
        if not projectors:
            logger.warning("No projectors available, returning original data")
            return data
        
        # Apply each projector
        data_clean = data.copy()
        for projector in projectors:
            # Project out the artifact
            data_clean = data_clean - projector @ data_clean
        
        logger.info(f"Applied {len(projectors)} SSP projectors")
        
        return data_clean
    
    def apply(
        self,
        data: np.ndarray,
        artifact_data: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Apply SSP denoising to data.
        
        Args:
            data: EEG data array of shape (n_channels, n_samples)
            artifact_data: Artifact reference data (if None, use data itself)
            
        Returns:
            Cleaned data
        """
        if artifact_data is None:
            artifact_data = data
        
        # Compute projectors if not already computed
        if not self.projectors:
            self.compute_projectors(artifact_data)
        
        # Apply projectors
        return self.apply_projectors(data)


class RobustDenoiser:
    """
    Robust denoising using multiple methods.
    """
    
    def __init__(
        self,
        methods: List[str] = ['ica', 'ssp'],
        ica_params: Optional[Dict] = None,
        ssp_params: Optional[Dict] = None
    ):
        """
        Initialize robust denoiser.
        
        Args:
            methods: List of denoising methods to apply
            ica_params: Parameters for ICA denoiser
            ssp_params: Parameters for SSP denoiser
        """
        self.methods = methods
        
        # Initialize denoisers
        self.denoisers = {}
        
        if 'ica' in methods:
            ica_params = ica_params or {}
            self.denoisers['ica'] = ICADenoiser(**ica_params)
        
        if 'ssp' in methods:
            ssp_params = ssp_params or {}
            self.denoisers['ssp'] = SSPDenoiser(**ssp_params)
    
    def apply(self, data: np.ndarray) -> np.ndarray:
        """
        Apply robust denoising to data.
        
        Args:
            data: EEG data array of shape (n_channels, n_samples)
            
        Returns:
            Cleaned data
        """
        data_clean = data.copy()
        
        for method in self.methods:
            if method in self.denoisers:
                data_clean = self.denoisers[method].apply(data_clean)
                logger.info(f"Applied {method} denoising")
        
        return data_clean


def detect_bad_channels(
    data: np.ndarray,
    method: str = 'variance',
    threshold: float = 3.0,
    channel_names: Optional[List[str]] = None
) -> List[int]:
    """
    Detect bad channels in EEG data.
    
    Args:
        data: EEG data array of shape (n_channels, n_samples)
        method: Detection method ('variance', 'correlation', 'kurtosis')
        threshold: Threshold for bad channel detection
        channel_names: Optional channel names for logging
        
    Returns:
        List of bad channel indices
    """
    n_channels = data.shape[0]
    bad_channels = []
    
    if method == 'variance':
        # Detect channels with abnormal variance
        variances = np.var(data, axis=1)
        median_var = np.median(variances)
        mad_var = np.median(np.abs(variances - median_var))
        
        for i, var in enumerate(variances):
            if abs(var - median_var) > threshold * mad_var:
                bad_channels.append(i)
    
    elif method == 'correlation':
        # Detect channels with low correlation to others
        correlations = []
        for i in range(n_channels):
            corr_with_others = []
            for j in range(n_channels):
                if i != j:
                    corr = np.corrcoef(data[i], data[j])[0, 1]
                    if not np.isnan(corr):
                        corr_with_others.append(abs(corr))
            
            if corr_with_others:
                correlations.append(np.mean(corr_with_others))
            else:
                correlations.append(0)
        
        correlations = np.array(correlations)
        median_corr = np.median(correlations)
        mad_corr = np.median(np.abs(correlations - median_corr))
        
        for i, corr in enumerate(correlations):
            if corr < median_corr - threshold * mad_corr:
                bad_channels.append(i)
    
    elif method == 'kurtosis':
        # Detect channels with abnormal kurtosis
        from scipy.stats import kurtosis
        kurt_values = kurtosis(data, axis=1)
        median_kurt = np.median(kurt_values)
        mad_kurt = np.median(np.abs(kurt_values - median_kurt))
        
        for i, kurt in enumerate(kurt_values):
            if abs(kurt - median_kurt) > threshold * mad_kurt:
                bad_channels.append(i)
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    if bad_channels:
        if channel_names:
            bad_names = [channel_names[i] for i in bad_channels]
            logger.info(f"Detected {len(bad_channels)} bad channels: {bad_names}")
        else:
            logger.info(f"Detected {len(bad_channels)} bad channels: {bad_channels}")
    
    return bad_channels


def interpolate_bad_channels(
    data: np.ndarray,
    bad_channels: List[int],
    method: str = 'spline'
) -> np.ndarray:
    """
    Interpolate bad channels.
    
    Args:
        data: EEG data array of shape (n_channels, n_samples)
        bad_channels: List of bad channel indices
        method: Interpolation method ('spline', 'linear', 'nearest')
        
    Returns:
        Data with interpolated channels
    """
    if not bad_channels:
        return data
    
    data_interp = data.copy()
    good_channels = [i for i in range(data.shape[0]) if i not in bad_channels]
    
    if method == 'spline':
        from scipy.interpolate import interp1d
        
        for bad_ch in bad_channels:
            # Find nearest good channels for interpolation
            distances = [abs(bad_ch - good_ch) for good_ch in good_channels]
            nearest_indices = np.argsort(distances)[:4]  # Use 4 nearest channels
            nearest_channels = [good_channels[i] for i in nearest_indices]
            
            # Interpolate using nearest channels
            weights = 1.0 / (np.array([abs(bad_ch - ch) for ch in nearest_channels]) + 1e-6)
            weights /= np.sum(weights)
            
            interpolated_signal = np.zeros(data.shape[1])
            for ch, weight in zip(nearest_channels, weights):
                interpolated_signal += weight * data[ch]
            
            data_interp[bad_ch] = interpolated_signal
    
    elif method == 'linear':
        # Simple linear interpolation using neighboring channels
        for bad_ch in bad_channels:
            if bad_ch == 0:
                data_interp[bad_ch] = data[1]
            elif bad_ch == data.shape[0] - 1:
                data_interp[bad_ch] = data[-2]
            else:
                data_interp[bad_ch] = (data[bad_ch - 1] + data[bad_ch + 1]) / 2
    
    elif method == 'nearest':
        # Replace with nearest good channel
        for bad_ch in bad_channels:
            distances = [abs(bad_ch - good_ch) for good_ch in good_channels]
            nearest_ch = good_channels[np.argmin(distances)]
            data_interp[bad_ch] = data[nearest_ch]
    
    else:
        raise ValueError(f"Unknown interpolation method: {method}")
    
    logger.info(f"Interpolated {len(bad_channels)} bad channels using {method} method")
    
    return data_interp