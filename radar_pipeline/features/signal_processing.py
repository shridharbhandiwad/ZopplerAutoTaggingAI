"""
Signal processing utilities for radar data feature extraction.

Includes STFT, spectrograms, Doppler processing, range-Doppler maps, and CFAR detection.
"""

import numpy as np
from scipy import signal
from scipy.fft import fft, fftshift
from typing import Tuple, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class SignalProcessor:
    """
    Signal processing operations for radar IQ data.
    
    Provides methods for:
    - STFT and spectrograms
    - Range-Doppler map generation
    - CFAR detection
    - Doppler processing
    - Phase unwrapping
    - Coherence metrics
    """
    
    def __init__(self, sample_rate: float = 1e6):
        """
        Initialize signal processor.
        
        Args:
            sample_rate: Sampling rate in Hz
        """
        self.sample_rate = sample_rate
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def compute_stft(self, iq_samples: np.ndarray, 
                     nperseg: int = 256,
                     noverlap: Optional[int] = None,
                     window: str = 'hann') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute Short-Time Fourier Transform.
        
        Args:
            iq_samples: Complex IQ samples
            nperseg: Length of each segment
            noverlap: Number of points to overlap between segments
            window: Window function to use
            
        Returns:
            Tuple of (frequencies, times, STFT matrix)
        """
        if noverlap is None:
            noverlap = nperseg // 2
        
        f, t, Zxx = signal.stft(
            iq_samples,
            fs=self.sample_rate,
            window=window,
            nperseg=nperseg,
            noverlap=noverlap,
            return_onesided=False
        )
        
        # Shift zero frequency to center
        f = fftshift(f)
        Zxx = fftshift(Zxx, axes=0)
        
        return f, t, Zxx
    
    def compute_spectrogram(self, iq_samples: np.ndarray,
                           nperseg: int = 256,
                           noverlap: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute power spectrogram.
        
        Args:
            iq_samples: Complex IQ samples
            nperseg: Length of each segment
            noverlap: Number of points to overlap
            
        Returns:
            Tuple of (frequencies, times, power spectrogram)
        """
        f, t, Sxx = signal.spectrogram(
            iq_samples,
            fs=self.sample_rate,
            nperseg=nperseg,
            noverlap=noverlap,
            return_onesided=False,
            mode='psd'
        )
        
        # Shift to center frequency
        f = fftshift(f)
        Sxx = fftshift(Sxx, axes=0)
        
        # Convert to dB
        Sxx_db = 10 * np.log10(Sxx + 1e-10)
        
        return f, t, Sxx_db
    
    def compute_range_doppler_map(self, iq_pulses: np.ndarray,
                                   range_bins: int,
                                   doppler_bins: int) -> np.ndarray:
        """
        Compute Range-Doppler map from pulse train.
        
        Args:
            iq_pulses: IQ data organized as [num_pulses, samples_per_pulse]
            range_bins: Number of range bins (FFT size for range)
            doppler_bins: Number of Doppler bins (FFT size for Doppler)
            
        Returns:
            Range-Doppler map as 2D array
        """
        num_pulses, samples_per_pulse = iq_pulses.shape
        
        # Range FFT (across fast time)
        range_fft = fft(iq_pulses, n=range_bins, axis=1)
        
        # Doppler FFT (across slow time / pulses)
        rd_map = fft(range_fft, n=doppler_bins, axis=0)
        
        # Shift and compute magnitude
        rd_map = fftshift(rd_map, axes=(0, 1))
        rd_map_mag = np.abs(rd_map)
        
        # Convert to dB
        rd_map_db = 20 * np.log10(rd_map_mag + 1e-10)
        
        return rd_map_db
    
    def cfar_detection(self, signal_data: np.ndarray,
                       guard_cells: int = 2,
                       training_cells: int = 10,
                       pfa: float = 1e-4) -> Tuple[np.ndarray, np.ndarray]:
        """
        CFAR (Constant False Alarm Rate) detection.
        
        Args:
            signal_data: Input signal (1D or 2D)
            guard_cells: Number of guard cells on each side
            training_cells: Number of training cells on each side
            pfa: Probability of false alarm
            
        Returns:
            Tuple of (detections mask, threshold)
        """
        # Compute threshold multiplier based on PFA
        num_training = 2 * training_cells
        alpha = num_training * (pfa ** (-1.0 / num_training) - 1)
        
        # For 1D signal
        if signal_data.ndim == 1:
            return self._cfar_1d(signal_data, guard_cells, training_cells, alpha)
        else:
            # For 2D (Range-Doppler map), apply along range dimension
            return self._cfar_2d(signal_data, guard_cells, training_cells, alpha)
    
    def _cfar_1d(self, signal_data: np.ndarray,
                 guard_cells: int,
                 training_cells: int,
                 alpha: float) -> Tuple[np.ndarray, np.ndarray]:
        """1D CFAR detection."""
        n = len(signal_data)
        detections = np.zeros(n, dtype=bool)
        threshold = np.zeros(n)
        
        window_size = 2 * (guard_cells + training_cells) + 1
        
        for i in range(window_size // 2, n - window_size // 2):
            # Left training cells
            left_start = i - guard_cells - training_cells
            left_end = i - guard_cells
            
            # Right training cells
            right_start = i + guard_cells + 1
            right_end = i + guard_cells + training_cells + 1
            
            # Compute noise level
            training_data = np.concatenate([
                signal_data[left_start:left_end],
                signal_data[right_start:right_end]
            ])
            noise_level = np.mean(training_data)
            
            # Threshold
            threshold[i] = alpha * noise_level
            
            # Detection
            if signal_data[i] > threshold[i]:
                detections[i] = True
        
        return detections, threshold
    
    def _cfar_2d(self, signal_data: np.ndarray,
                 guard_cells: int,
                 training_cells: int,
                 alpha: float) -> Tuple[np.ndarray, np.ndarray]:
        """2D CFAR detection (simplified CA-CFAR)."""
        rows, cols = signal_data.shape
        detections = np.zeros((rows, cols), dtype=bool)
        threshold = np.zeros((rows, cols))
        
        # Apply CFAR along each range bin
        for r in range(rows):
            det, thr = self._cfar_1d(signal_data[r, :], guard_cells, training_cells, alpha)
            detections[r, :] = det
            threshold[r, :] = thr
        
        return detections, threshold
    
    def extract_doppler_features(self, iq_samples: np.ndarray) -> Dict[str, float]:
        """
        Extract Doppler-related features.
        
        Args:
            iq_samples: Complex IQ samples
            
        Returns:
            Dictionary of Doppler features
        """
        # Compute FFT
        fft_result = fft(iq_samples)
        power_spectrum = np.abs(fft_result) ** 2
        
        # Frequencies
        freqs = np.fft.fftfreq(len(iq_samples), 1/self.sample_rate)
        
        # Find peak Doppler
        peak_idx = np.argmax(power_spectrum)
        peak_doppler = freqs[peak_idx]
        
        # Doppler spread (bandwidth)
        power_norm = power_spectrum / np.sum(power_spectrum)
        mean_freq = np.sum(freqs * power_norm)
        doppler_spread = np.sqrt(np.sum(((freqs - mean_freq) ** 2) * power_norm))
        
        return {
            'peak_doppler': float(peak_doppler),
            'mean_doppler': float(mean_freq),
            'doppler_spread': float(doppler_spread),
            'doppler_snr': float(10 * np.log10(power_spectrum[peak_idx] / np.mean(power_spectrum) + 1e-10))
        }
    
    def unwrap_phase(self, iq_samples: np.ndarray) -> np.ndarray:
        """
        Unwrap phase of complex IQ samples.
        
        Args:
            iq_samples: Complex IQ samples
            
        Returns:
            Unwrapped phase in radians
        """
        phase = np.angle(iq_samples)
        unwrapped = np.unwrap(phase)
        return unwrapped
    
    def compute_coherence(self, iq_samples: np.ndarray, window_size: int = 64) -> float:
        """
        Compute signal coherence metric.
        
        Args:
            iq_samples: Complex IQ samples
            window_size: Window size for coherence computation
            
        Returns:
            Coherence value (0 to 1)
        """
        # Compute autocorrelation
        autocorr = np.correlate(iq_samples, iq_samples, mode='full')
        autocorr = autocorr[len(autocorr) // 2:]
        
        # Normalize
        autocorr_norm = np.abs(autocorr) / np.abs(autocorr[0])
        
        # Mean coherence over window
        coherence = np.mean(autocorr_norm[:window_size])
        
        return float(coherence)
    
    def extract_amplitude_features(self, iq_samples: np.ndarray) -> Dict[str, float]:
        """
        Extract amplitude-based features.
        
        Args:
            iq_samples: Complex IQ samples
            
        Returns:
            Dictionary of amplitude features
        """
        amplitude = np.abs(iq_samples)
        power = amplitude ** 2
        
        return {
            'mean_amplitude': float(np.mean(amplitude)),
            'max_amplitude': float(np.max(amplitude)),
            'std_amplitude': float(np.std(amplitude)),
            'mean_power': float(np.mean(power)),
            'max_power': float(np.max(power)),
            'peak_to_average_ratio': float(np.max(power) / (np.mean(power) + 1e-10)),
            'amplitude_variance': float(np.var(amplitude))
        }
    
    def estimate_snr(self, iq_samples: np.ndarray, 
                     signal_bandwidth_ratio: float = 0.1) -> float:
        """
        Estimate SNR from IQ samples.
        
        Args:
            iq_samples: Complex IQ samples
            signal_bandwidth_ratio: Fraction of bandwidth containing signal
            
        Returns:
            Estimated SNR in dB
        """
        # Compute power spectrum
        fft_result = fft(iq_samples)
        power_spectrum = np.abs(fft_result) ** 2
        
        # Sort power spectrum
        sorted_power = np.sort(power_spectrum)
        
        # Estimate noise from lower percentile
        noise_percentile = int(len(sorted_power) * (1 - signal_bandwidth_ratio))
        noise_power = np.mean(sorted_power[:noise_percentile])
        
        # Estimate signal from upper percentile
        signal_power = np.mean(sorted_power[noise_percentile:])
        
        # SNR in dB
        snr_db = 10 * np.log10((signal_power - noise_power) / noise_power + 1e-10)
        
        return float(snr_db)
