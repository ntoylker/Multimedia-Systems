"""
Sequence Segmentation Control (SSC) for AAC Level 1

This module implements transient detection and frame type decision
for the AAC encoder's dynamic window switching mechanism.
"""

import numpy as np
from scipy.signal import lfilter

# Frame type constants
ONLY_LONG_SEQUENCE = 0      # OLS
LONG_START_SEQUENCE = 1     # LSS
EIGHT_SHORT_SEQUENCE = 2    # ESH
LONG_STOP_SEQUENCE = 3      # LPS


class SSC_Controller:
    """
    Sequence Segmentation Controller for AAC encoding.
    
    Determines frame types based on transient detection using:
    - IIR High-Pass filtering
    - Energy-based attack detection
    - State machine for frame type transitions
    """
    
    # IIR High-Pass Filter coefficients: H(z) = 0.7548*(z - 1) / (z - 0.5095)
    # Converted to difference equation form:
    # y[n] = 0.7548*x[n] - 0.7548*x[n-1] + 0.5095*y[n-1]
    FILTER_B = np.array([0.7548, -0.7548])  # Numerator coefficients
    FILTER_A = np.array([1.0, -0.5095])      # Denominator coefficients
    
    # Attack detection thresholds
    ENERGY_THRESHOLD = 1e-3      # Minimum energy to consider
    RATIO_THRESHOLD = 10.0       # Energy ratio threshold for attack
    
    # Sub-band configuration for energy calculation
    # 8 overlapping sub-intervals within a 2048-sample frame
    NUM_SUBBANDS = 8
    SUBBAND_SIZE = 256
    
    def __init__(self):
        """Initialize the SSC Controller."""
        self.prev_frame_type = ONLY_LONG_SEQUENCE
        self.filter_state_left = np.zeros(1)
        self.filter_state_right = np.zeros(1)
    
    def _apply_highpass_filter(self, frame_data, channel):
        """
        Apply IIR high-pass filter to detect transients.
        
        Args:
            frame_data: Input frame samples (1D array, single channel)
            channel: 0 for left, 1 for right (to track filter state)
            
        Returns:
            Filtered frame data
        """
        if channel == 0:
            filtered, self.filter_state_left = lfilter(
                self.FILTER_B, self.FILTER_A, frame_data, zi=self.filter_state_left
            )
        else:
            filtered, self.filter_state_right = lfilter(
                self.FILTER_B, self.FILTER_A, frame_data, zi=self.filter_state_right
            )
        return filtered
    
    def _calculate_subband_energies(self, filtered_frame):
        """
        Calculate energy in 8 overlapping sub-intervals.
        
        The 2048 samples are divided into 8 sub-bands with overlap.
        Sub-band l covers samples from position l*128 to l*128 + 256.
        
        Args:
            filtered_frame: High-pass filtered frame (2048 samples)
            
        Returns:
            Array of 8 subband energies
        """
        energies = np.zeros(self.NUM_SUBBANDS)
        
        for l in range(self.NUM_SUBBANDS):
            start = l * (self.SUBBAND_SIZE // 2)  # 128-sample hop
            end = start + self.SUBBAND_SIZE
            
            # Ensure we don't exceed frame bounds
            if end > len(filtered_frame):
                end = len(filtered_frame)
                
            subband = filtered_frame[start:end]
            energies[l] = np.sum(subband ** 2)
            
        return energies
    
    def detect_attack(self, frame_data, channel=0):
        """
        Detect if a transient (attack) is present in the frame.
        
        An attack is detected when:
        1. Current subband energy > 10^-3 (energy threshold)
        2. Current energy / average of previous subbands > 10 (ratio threshold)
        
        Args:
            frame_data: Input frame (2048 samples for single channel)
            channel: 0 for left, 1 for right
            
        Returns:
            Boolean indicating if attack was detected
        """
        # Apply high-pass filter
        filtered = self._apply_highpass_filter(frame_data, channel)
        
        # Calculate subband energies
        energies = self._calculate_subband_energies(filtered)
        
        # Check for attack in each subband
        for l in range(1, self.NUM_SUBBANDS):  # Start from 1 to have previous values
            current_energy = energies[l]
            
            # Calculate average of previous subbands
            avg_previous = np.mean(energies[:l])
            
            # Avoid division by zero
            if avg_previous < 1e-10:
                avg_previous = 1e-10
            
            # Attack detection conditions
            if current_energy > self.ENERGY_THRESHOLD:
                ratio = current_energy / avg_previous
                if ratio > self.RATIO_THRESHOLD:
                    return True
        
        return False
    
    def detect_attack_stereo(self, frame_left, frame_right):
        """
        Detect attack in stereo frame (either channel).
        
        Args:
            frame_left: Left channel frame (2048 samples)
            frame_right: Right channel frame (2048 samples)
            
        Returns:
            Boolean indicating if attack was detected in either channel
        """
        attack_left = self.detect_attack(frame_left, channel=0)
        attack_right = self.detect_attack(frame_right, channel=1)
        return attack_left or attack_right
    
    def decide_frame_type(self, prev_type, curr_attack, next_attack):
        """
        Decide current frame type based on state machine.
        
        State machine transitions:
        - OLS (steady) + next has attack -> LSS (Long Start)
        - Current has attack -> ESH (Eight Short)
        - ESH + next has no attack -> LPS (Long Stop)
        - Otherwise -> OLS (Only Long)
        
        Args:
            prev_type: Previous frame type
            curr_attack: Boolean, attack detected in current frame
            next_attack: Boolean, attack detected in next frame (lookahead)
            
        Returns:
            Frame type constant (OLS, LSS, ESH, or LPS)
        """
        # If current frame has an attack, use short windows
        if curr_attack:
            return EIGHT_SHORT_SEQUENCE
        
        # If previous was ESH and no current attack, transition to LPS
        if prev_type == EIGHT_SHORT_SEQUENCE:
            if not next_attack:
                return LONG_STOP_SEQUENCE
            else:
                return EIGHT_SHORT_SEQUENCE
        
        # If previous was LPS, return to steady state
        if prev_type == LONG_STOP_SEQUENCE:
            if next_attack:
                return LONG_START_SEQUENCE
            else:
                return ONLY_LONG_SEQUENCE
        
        # If previous was LSS, we should be in ESH now (but no attack means ESH anyway for safety)
        if prev_type == LONG_START_SEQUENCE:
            return EIGHT_SHORT_SEQUENCE
        
        # Steady state (OLS): check if next frame has attack
        if next_attack:
            return LONG_START_SEQUENCE
        
        return ONLY_LONG_SEQUENCE
    
    def reset_filter_states(self):
        """Reset filter states (for new audio file)."""
        self.filter_state_left = np.zeros(1)
        self.filter_state_right = np.zeros(1)
        self.prev_frame_type = ONLY_LONG_SEQUENCE


def merge_frame_types(type_left, type_right):
    """
    Merge frame types from left and right channels.
    
    Both channels must use the same frame type for proper reconstruction.
    The more "complex" type takes precedence:
    ESH > LSS/LPS > OLS
    
    Merge table (from Table 1 in AAC spec):
    - If either is ESH, result is ESH (or appropriate transition)
    - LSS + LPS = ESH
    - Otherwise, keep the non-OLS type or OLS if both OLS
    
    Args:
        type_left: Frame type for left channel
        type_right: Frame type for right channel
        
    Returns:
        Merged frame type for both channels
    """
    # Priority matrix: higher value = higher priority
    priority = {
        ONLY_LONG_SEQUENCE: 0,
        LONG_STOP_SEQUENCE: 1,
        LONG_START_SEQUENCE: 1,
        EIGHT_SHORT_SEQUENCE: 2
    }
    
    # If both are the same, return that type
    if type_left == type_right:
        return type_left
    
    # If either is ESH, both become ESH
    if type_left == EIGHT_SHORT_SEQUENCE or type_right == EIGHT_SHORT_SEQUENCE:
        return EIGHT_SHORT_SEQUENCE
    
    # LSS + LPS = ESH (conflicting transitions)
    if (type_left == LONG_START_SEQUENCE and type_right == LONG_STOP_SEQUENCE) or \
       (type_left == LONG_STOP_SEQUENCE and type_right == LONG_START_SEQUENCE):
        return EIGHT_SHORT_SEQUENCE
    
    # Return the higher priority type
    if priority[type_left] > priority[type_right]:
        return type_left
    else:
        return type_right


def frame_type_to_string(frame_type):
    """Convert frame type constant to human-readable string."""
    names = {
        ONLY_LONG_SEQUENCE: "OLS (Only Long)",
        LONG_START_SEQUENCE: "LSS (Long Start)",
        EIGHT_SHORT_SEQUENCE: "ESH (Eight Short)",
        LONG_STOP_SEQUENCE: "LPS (Long Stop)"
    }
    return names.get(frame_type, "Unknown")
