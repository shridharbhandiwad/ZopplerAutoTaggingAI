"""
Target simulator for generating realistic radar returns.

Simulates various target types with appropriate signatures.
"""

import numpy as np
from typing import Dict, Any, Optional, Tuple
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class TargetType(Enum):
    """Enumeration of target types."""
    FIGHTER = "fighter"
    HELICOPTER = "helicopter"
    AIRLINER = "airliner"
    DRONE = "drone"
    BIRD = "bird"
    CLUTTER = "clutter"
    FALSE_ALARM = "false_alarm"


class TargetSimulator:
    """
    Simulate radar target returns with realistic characteristics.
    
    Features:
    - Point scatterers and extended targets
    - Doppler signatures (micro-Doppler for helicopters)
    - RCS variations
    - Motion models
    """
    
    def __init__(self, sample_rate: float = 1e6, carrier_freq: float = 10e9):
        """
        Initialize target simulator.
        
        Args:
            sample_rate: Sampling rate in Hz
            carrier_freq: Carrier frequency in Hz
        """
        self.sample_rate = sample_rate
        self.carrier_freq = carrier_freq
        self.c = 3e8  # Speed of light
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def simulate_target(self, target_type: TargetType,
                       num_samples: int,
                       snr_db: float = 10.0,
                       velocity: float = 100.0,
                       range_m: float = 10000.0) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Simulate target IQ data.
        
        Args:
            target_type: Type of target to simulate
            num_samples: Number of IQ samples
            snr_db: Signal-to-noise ratio in dB
            velocity: Radial velocity in m/s
            range_m: Range to target in meters
            
        Returns:
            Tuple of (IQ samples, target parameters)
        """
        # Generate base signal based on type
        if target_type == TargetType.FIGHTER:
            signal = self._simulate_fighter(num_samples, velocity, range_m)
        elif target_type == TargetType.HELICOPTER:
            signal = self._simulate_helicopter(num_samples, velocity, range_m)
        elif target_type == TargetType.AIRLINER:
            signal = self._simulate_airliner(num_samples, velocity, range_m)
        elif target_type == TargetType.DRONE:
            signal = self._simulate_drone(num_samples, velocity, range_m)
        elif target_type == TargetType.BIRD:
            signal = self._simulate_bird(num_samples, velocity, range_m)
        elif target_type == TargetType.CLUTTER:
            signal = self._simulate_clutter(num_samples)
        else:  # FALSE_ALARM
            signal = np.zeros(num_samples, dtype=complex)
        
        # Add noise to achieve desired SNR
        signal_with_noise = self._add_noise(signal, snr_db)
        
        # Compute actual parameters
        doppler_hz = self._velocity_to_doppler(velocity)
        
        params = {
            'target_type': target_type.value,
            'snr_db': snr_db,
            'velocity': velocity,
            'range_m': range_m,
            'doppler_hz': doppler_hz,
            'num_samples': num_samples
        }
        
        return signal_with_noise, params
    
    def _simulate_fighter(self, num_samples: int, velocity: float, range_m: float) -> np.ndarray:
        """Simulate fighter jet return."""
        # Fighter: strong return, high velocity, relatively stable
        doppler = self._velocity_to_doppler(velocity)
        rcs = 5.0  # ~5 m? RCS
        
        # Base signal with Doppler shift
        t = np.arange(num_samples) / self.sample_rate
        phase = 2 * np.pi * doppler * t
        
        # Add range delay
        range_delay = 2 * range_m / self.c
        phase += 2 * np.pi * self.carrier_freq * range_delay
        
        # Add slight amplitude modulation (structural vibrations)
        amplitude_mod = 1.0 + 0.05 * np.sin(2 * np.pi * 100 * t)  # 100 Hz modulation
        
        signal = np.sqrt(rcs) * amplitude_mod * np.exp(1j * phase)
        
        return signal
    
    def _simulate_helicopter(self, num_samples: int, velocity: float, range_m: float) -> np.ndarray:
        """Simulate helicopter return with micro-Doppler from rotor blades."""
        # Helicopter: moderate return with strong micro-Doppler signature
        doppler = self._velocity_to_doppler(velocity)
        rcs = 2.0  # ~2 m? RCS
        
        t = np.arange(num_samples) / self.sample_rate
        phase = 2 * np.pi * doppler * t
        
        # Add range delay
        range_delay = 2 * range_m / self.c
        phase += 2 * np.pi * self.carrier_freq * range_delay
        
        # Micro-Doppler from rotor blades (main and tail rotors)
        rotor_freq = 5.0  # ~5 Hz rotor rotation
        blade_velocity = 50.0  # Blade tip velocity
        blade_doppler = self._velocity_to_doppler(blade_velocity)
        
        # Modulate with rotor frequency
        micro_doppler = blade_doppler * np.sin(2 * np.pi * rotor_freq * t)
        phase += 2 * np.pi * micro_doppler * t
        
        signal = np.sqrt(rcs) * np.exp(1j * phase)
        
        return signal
    
    def _simulate_airliner(self, num_samples: int, velocity: float, range_m: float) -> np.ndarray:
        """Simulate airliner return."""
        # Airliner: very strong return, moderate velocity
        doppler = self._velocity_to_doppler(velocity)
        rcs = 20.0  # ~20 m? RCS (large aircraft)
        
        t = np.arange(num_samples) / self.sample_rate
        phase = 2 * np.pi * doppler * t
        
        # Add range delay
        range_delay = 2 * range_m / self.c
        phase += 2 * np.pi * self.carrier_freq * range_delay
        
        # Stable return with minimal modulation
        signal = np.sqrt(rcs) * np.exp(1j * phase)
        
        return signal
    
    def _simulate_drone(self, num_samples: int, velocity: float, range_m: float) -> np.ndarray:
        """Simulate small drone return."""
        # Drone: weak return, low to moderate velocity, propeller micro-Doppler
        doppler = self._velocity_to_doppler(velocity)
        rcs = 0.01  # Very small RCS
        
        t = np.arange(num_samples) / self.sample_rate
        phase = 2 * np.pi * doppler * t
        
        # Add range delay
        range_delay = 2 * range_m / self.c
        phase += 2 * np.pi * self.carrier_freq * range_delay
        
        # Propeller micro-Doppler (higher frequency than helicopter)
        prop_freq = 50.0  # ~50 Hz propeller
        prop_velocity = 10.0
        prop_doppler = self._velocity_to_doppler(prop_velocity)
        micro_doppler = prop_doppler * np.sin(2 * np.pi * prop_freq * t)
        phase += 2 * np.pi * micro_doppler * t
        
        signal = np.sqrt(rcs) * np.exp(1j * phase)
        
        return signal
    
    def _simulate_bird(self, num_samples: int, velocity: float, range_m: float) -> np.ndarray:
        """Simulate bird return."""
        # Bird: very weak return, erratic motion
        doppler = self._velocity_to_doppler(velocity)
        rcs = 0.001  # Very small RCS
        
        t = np.arange(num_samples) / self.sample_rate
        
        # Erratic velocity (wing flapping)
        velocity_variation = velocity + 5 * np.sin(2 * np.pi * 10 * t)  # 10 Hz flapping
        doppler_t = self._velocity_to_doppler(velocity_variation)
        
        phase = 2 * np.pi * np.cumsum(doppler_t) / self.sample_rate
        
        # Add range delay
        range_delay = 2 * range_m / self.c
        phase += 2 * np.pi * self.carrier_freq * range_delay
        
        signal = np.sqrt(rcs) * np.exp(1j * phase)
        
        return signal
    
    def _simulate_clutter(self, num_samples: int) -> np.ndarray:
        """Simulate ground/sea clutter."""
        # Clutter: Rayleigh or log-normal distributed, low Doppler spread
        # Use complex Gaussian (approximation)
        clutter_power = 1.0
        
        # Generate correlated clutter (colored noise)
        white_noise = (np.random.randn(num_samples) + 1j * np.random.randn(num_samples)) / np.sqrt(2)
        
        # Apply simple spectral shaping (low-pass to simulate clutter characteristics)
        from scipy.signal import butter, lfilter
        b, a = butter(4, 0.1)  # Low-pass filter
        clutter = lfilter(b, a, white_noise)
        
        # Scale to desired power
        clutter = clutter * np.sqrt(clutter_power / np.mean(np.abs(clutter)**2))
        
        return clutter
    
    def _velocity_to_doppler(self, velocity: float) -> float:
        """
        Convert radial velocity to Doppler frequency.
        
        Args:
            velocity: Radial velocity in m/s
            
        Returns:
            Doppler frequency in Hz
        """
        return 2 * velocity * self.carrier_freq / self.c
    
    def _add_noise(self, signal: np.ndarray, snr_db: float) -> np.ndarray:
        """
        Add complex white Gaussian noise to achieve target SNR.
        
        Args:
            signal: Clean signal
            snr_db: Desired SNR in dB
            
        Returns:
            Signal with noise
        """
        # Compute signal power
        signal_power = np.mean(np.abs(signal) ** 2)
        
        # Compute required noise power
        snr_linear = 10 ** (snr_db / 10)
        noise_power = signal_power / snr_linear
        
        # Generate complex white noise
        noise = (np.random.randn(len(signal)) + 1j * np.random.randn(len(signal))) / np.sqrt(2)
        noise = noise * np.sqrt(noise_power)
        
        return signal + noise
    
    def simulate_multi_target(self, targets: list,
                              num_samples: int) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Simulate multiple targets in the same observation.
        
        Args:
            targets: List of target parameter dicts
            num_samples: Number of IQ samples
            
        Returns:
            Tuple of (combined IQ, list of target parameters)
        """
        combined_signal = np.zeros(num_samples, dtype=complex)
        target_params = []
        
        for target_spec in targets:
            target_type = TargetType(target_spec['type'])
            signal, params = self.simulate_target(
                target_type=target_type,
                num_samples=num_samples,
                snr_db=target_spec.get('snr_db', 10),
                velocity=target_spec.get('velocity', 100),
                range_m=target_spec.get('range_m', 10000)
            )
            
            combined_signal += signal
            target_params.append(params)
        
        return combined_signal, target_params
