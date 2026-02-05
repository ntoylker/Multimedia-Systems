"""
AAC Level 1 Coder/Decoder

Main encoding and decoding functions for AAC Level 1 (Time-Frequency Analysis).
Handles WAV file I/O, frame processing with SSC, and perfect reconstruction.
"""

import numpy as np
import soundfile as sf
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import os

from .sequence_control import (
    SSC_Controller,
    merge_frame_types,
    frame_type_to_string,
    ONLY_LONG_SEQUENCE,
    LONG_START_SEQUENCE,
    EIGHT_SHORT_SEQUENCE,
    LONG_STOP_SEQUENCE
)
from .filterbank import (
    filter_bank,
    i_filter_bank,
    overlap_add,
    LONG_BLOCK_SIZE,
    SHORT_BLOCK_SIZE,
    LONG_TRANSFORM_SIZE,
    SHORT_TRANSFORM_SIZE,
    WINDOW_KBD
)


@dataclass
class AACFrameData:
    """Container for a single AAC frame's data."""
    frame_type: int
    window_type: str
    mdct_left: np.ndarray
    mdct_right: np.ndarray


@dataclass
class AACSequence:
    """Container for encoded AAC sequence (Level 1)."""
    sample_rate: int
    num_channels: int
    original_length: int
    frames: List[AACFrameData] = field(default_factory=list)
    
    def add_frame(self, frame_type, window_type, mdct_left, mdct_right):
        """Add a frame to the sequence."""
        self.frames.append(AACFrameData(
            frame_type=frame_type,
            window_type=window_type,
            mdct_left=mdct_left.copy(),
            mdct_right=mdct_right.copy()
        ))
    
    def __len__(self):
        return len(self.frames)


def load_wav(filepath: str) -> Tuple[np.ndarray, int]:
    """
    Load WAV file and normalize to float [-1.0, 1.0].
    
    Args:
        filepath: Path to WAV file
        
    Returns:
        Tuple of (audio_data, sample_rate)
        audio_data shape: (num_samples, num_channels)
    """
    audio, sr = sf.read(filepath, dtype='float64')
    
    # Ensure stereo (2 channels)
    if audio.ndim == 1:
        # Mono -> duplicate to stereo
        audio = np.column_stack([audio, audio])
    elif audio.shape[1] > 2:
        # More than 2 channels -> take first 2
        audio = audio[:, :2]
    
    # Normalize to [-1.0, 1.0] (soundfile should already do this for float)
    max_val = np.max(np.abs(audio))
    if max_val > 1.0:
        audio = audio / max_val
    
    return audio, sr


def save_wav(filepath: str, audio: np.ndarray, sample_rate: int):
    """
    Save audio data to WAV file.
    
    Args:
        filepath: Output path
        audio: Audio data (num_samples, num_channels)
        sample_rate: Sample rate in Hz
    """
    # Clip to valid range
    audio = np.clip(audio, -1.0, 1.0)
    sf.write(filepath, audio, sample_rate, subtype='PCM_16')


def aac_coder_1(wav_in: str, window_type: str = WINDOW_KBD, verbose: bool = True) -> AACSequence:
    """
    AAC Level 1 Encoder.
    
    Loads a WAV file, performs SSC analysis and MDCT transformation.
    
    Args:
        wav_in: Input WAV file path
        window_type: Window type ('KBD' or 'SIN')
        verbose: Print progress information
        
    Returns:
        AACSequence containing encoded frame data
    """
    if verbose:
        print(f"Loading: {wav_in}")
    
    # Load and normalize audio
    audio, sample_rate = load_wav(wav_in)
    original_length = len(audio)
    
    if verbose:
        print(f"  Sample rate: {sample_rate} Hz")
        print(f"  Channels: {audio.shape[1]}")
        print(f"  Duration: {original_length / sample_rate:.2f} seconds")
    
    # Extract channels
    left_channel = audio[:, 0]
    right_channel = audio[:, 1]
    
    # Frame hop is 1024 samples (50% overlap with 2048 frame)
    hop_size = LONG_BLOCK_SIZE // 2  # 1024
    
    # Pad signal:
    # - Start: 1024 samples so first frame output aligns with original signal start
    # - End: enough for complete frames + lookahead
    padding_start = hop_size
    padding_end = LONG_BLOCK_SIZE + hop_size  # Extra for lookahead
    
    left_padded = np.pad(left_channel, (padding_start, padding_end), mode='constant')
    right_padded = np.pad(right_channel, (padding_start, padding_end), mode='constant')
    
    # Calculate number of frames
    # Each frame covers 2048 samples, hop is 1024
    # Total frames = ceil((padded_length - block_size) / hop_size) + 1
    total_samples = len(left_padded)
    num_frames = (total_samples - LONG_BLOCK_SIZE) // hop_size + 1
    
    if verbose:
        print(f"  Total frames: {num_frames}")
    
    # Initialize SSC controller
    ssc_left = SSC_Controller()
    ssc_right = SSC_Controller()
    
    # Create output sequence
    aac_seq = AACSequence(
        sample_rate=sample_rate,
        num_channels=2,
        original_length=original_length
    )
    
    # Frame type statistics
    frame_type_counts = {
        ONLY_LONG_SEQUENCE: 0,
        LONG_START_SEQUENCE: 0,
        EIGHT_SHORT_SEQUENCE: 0,
        LONG_STOP_SEQUENCE: 0
    }
    
    # Process frames with lookahead
    prev_frame_type = ONLY_LONG_SEQUENCE
    
    # Pre-compute attack detection for all frames
    attacks_left = []
    attacks_right = []
    
    # Reset filter states for attack detection pass
    ssc_left.reset_filter_states()
    ssc_right.reset_filter_states()
    
    for frame_idx in range(num_frames + 1):  # +1 for lookahead
        curr_start = frame_idx * hop_size
        curr_end = curr_start + LONG_BLOCK_SIZE
        
        if curr_end <= total_samples:
            frame_left = left_padded[curr_start:curr_end]
            frame_right = right_padded[curr_start:curr_end]
            
            attack_left = ssc_left.detect_attack(frame_left, channel=0)
            attack_right = ssc_right.detect_attack(frame_right, channel=1)
            
            attacks_left.append(attack_left)
            attacks_right.append(attack_right)
        else:
            attacks_left.append(False)
            attacks_right.append(False)
    
    # Now process frames with proper lookahead
    for frame_idx in range(num_frames):
        # Current frame position
        curr_start = frame_idx * hop_size
        curr_end = curr_start + LONG_BLOCK_SIZE
        
        # Extract current frame
        curr_frame_left = left_padded[curr_start:curr_end]
        curr_frame_right = right_padded[curr_start:curr_end]
        
        # Get attack info
        curr_attack = attacks_left[frame_idx] or attacks_right[frame_idx]
        next_attack = (attacks_left[frame_idx + 1] or attacks_right[frame_idx + 1]) if frame_idx + 1 < len(attacks_left) else False
        
        # Decide frame type using state machine
        frame_type_left = ssc_left.decide_frame_type(prev_frame_type, curr_attack, next_attack)
        frame_type_right = ssc_right.decide_frame_type(prev_frame_type, curr_attack, next_attack)
        
        # Merge frame types for stereo consistency
        frame_type = merge_frame_types(frame_type_left, frame_type_right)
        
        # Apply filterbank (forward transform)
        mdct_left = filter_bank(curr_frame_left, frame_type, window_type)
        mdct_right = filter_bank(curr_frame_right, frame_type, window_type)
        
        # Store in sequence
        aac_seq.add_frame(frame_type, window_type, mdct_left, mdct_right)
        
        # Update statistics
        frame_type_counts[frame_type] += 1
        
        # Update previous frame type for next iteration
        prev_frame_type = frame_type
    
    if verbose:
        print("\nFrame type distribution:")
        for ft, count in frame_type_counts.items():
            pct = 100.0 * count / num_frames if num_frames > 0 else 0
            print(f"  {frame_type_to_string(ft)}: {count} ({pct:.1f}%)")
    
    return aac_seq


def i_aac_coder_1(aac_seq: AACSequence, wav_out: str, verbose: bool = True) -> np.ndarray:
    """
    AAC Level 1 Decoder.
    
    Reconstructs audio from MDCT coefficients using IMDCT and overlap-add.
    
    Args:
        aac_seq: Encoded AAC sequence
        wav_out: Output WAV file path (or None to skip saving)
        verbose: Print progress information
        
    Returns:
        Reconstructed audio data
    """
    if verbose:
        print(f"\nDecoding {len(aac_seq)} frames...")
    
    hop_size = LONG_BLOCK_SIZE // 2  # 1024
    
    # Calculate output length (includes padding that was added during encoding)
    num_frames = len(aac_seq)
    # Output from N frames with overlap-add: (N-1)*hop + block_size
    # But we only need (N-1)*hop samples from OLA + final buffer
    output_length = num_frames * hop_size + hop_size
    
    # Initialize output buffers
    output_left = np.zeros(output_length)
    output_right = np.zeros(output_length)
    
    # Initialize overlap buffers (1024 samples each)
    overlap_buffer_left = np.zeros(hop_size)
    overlap_buffer_right = np.zeros(hop_size)
    
    # Process each frame
    for frame_idx, frame_data in enumerate(aac_seq.frames):
        # Inverse filterbank (IMDCT + windowing)
        time_left = i_filter_bank(
            frame_data.mdct_left, 
            frame_data.frame_type, 
            frame_data.window_type
        )
        time_right = i_filter_bank(
            frame_data.mdct_right, 
            frame_data.frame_type, 
            frame_data.window_type
        )
        
        # Overlap-add
        # reconstructed = first_half_current + overlap_buffer (second_half_previous)
        # new_overlap_buffer = second_half_current
        reconstructed_left, overlap_buffer_left = overlap_add(time_left, overlap_buffer_left)
        reconstructed_right, overlap_buffer_right = overlap_add(time_right, overlap_buffer_right)
        
        # Write to output
        out_start = frame_idx * hop_size
        out_end = out_start + hop_size
        
        output_left[out_start:out_end] = reconstructed_left
        output_right[out_start:out_end] = reconstructed_right
    
    # Write final overlap buffer
    final_start = num_frames * hop_size
    output_left[final_start:final_start + hop_size] = overlap_buffer_left
    output_right[final_start:final_start + hop_size] = overlap_buffer_right
    
    # Trim to original length
    # The padding was: hop_size (1024) at start
    # So we skip the first hop_size samples and take original_length samples
    trim_start = hop_size
    trim_end = trim_start + aac_seq.original_length
    
    output_left = output_left[trim_start:trim_end]
    output_right = output_right[trim_start:trim_end]
    
    # Combine channels
    audio_out = np.column_stack([output_left, output_right])
    
    # Save to file if path provided
    if wav_out is not None:
        if verbose:
            print(f"Saving: {wav_out}")
        save_wav(wav_out, audio_out, aac_seq.sample_rate)
    
    return audio_out


def calculate_snr(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """
    Calculate Signal-to-Noise Ratio in dB.
    
    SNR = 10 * log10(signal_power / noise_power)
    
    Args:
        original: Original signal
        reconstructed: Reconstructed signal (must match length)
        
    Returns:
        SNR in dB
    """
    # Ensure same length
    min_len = min(len(original), len(reconstructed))
    original = original[:min_len]
    reconstructed = reconstructed[:min_len]
    
    # Calculate error (noise)
    error = original - reconstructed
    
    # Signal power
    signal_power = np.mean(original ** 2)
    
    # Noise power
    noise_power = np.mean(error ** 2)
    
    # Avoid division by zero
    if noise_power < 1e-20:
        return float('inf')
    
    snr = 10 * np.log10(signal_power / noise_power)
    return snr


def demo_level_1(input_wav: Optional[str] = None, output_wav: Optional[str] = None):
    """
    Demonstrate Level 1 AAC encoding and decoding.
    
    Args:
        input_wav: Input WAV file path (default: LicorDeCalandraca.wav)
        output_wav: Output WAV file path (default: input_reconstructed.wav)
    """
    # Default paths
    if input_wav is None:
        input_wav = "LicorDeCalandraca.wav"
    
    if output_wav is None:
        base_name = os.path.splitext(input_wav)[0]
        output_wav = f"{base_name}_reconstructed.wav"
    
    print("=" * 60)
    print("AAC Level 1 Demo - Time-Frequency Analysis")
    print("=" * 60)
    
    # Check if input file exists
    if not os.path.exists(input_wav):
        print(f"\nError: Input file '{input_wav}' not found.")
        print("Please provide a valid WAV file path.")
        return
    
    # Encode
    print("\n[ENCODING]")
    aac_seq = aac_coder_1(input_wav, window_type=WINDOW_KBD, verbose=True)
    
    # Decode
    print("\n[DECODING]")
    reconstructed = i_aac_coder_1(aac_seq, output_wav, verbose=True)
    
    # Load original for comparison
    print("\n[VERIFICATION]")
    original, _ = load_wav(input_wav)
    
    # Calculate SNR
    min_len = min(len(original), len(reconstructed))
    snr_left = calculate_snr(original[:min_len, 0], reconstructed[:min_len, 0])
    snr_right = calculate_snr(original[:min_len, 1], reconstructed[:min_len, 1])
    snr_avg = (snr_left + snr_right) / 2
    
    print(f"\nReconstruction Quality:")
    print(f"  SNR (Left):  {snr_left:.2f} dB")
    print(f"  SNR (Right): {snr_right:.2f} dB")
    print(f"  SNR (Avg):   {snr_avg:.2f} dB")
    
    # Quality assessment
    if snr_avg > 200:
        print("\n  ✓ Perfect reconstruction (within floating-point precision)")
    elif snr_avg > 90:
        print("\n  ✓ Excellent reconstruction")
    elif snr_avg > 60:
        print("\n  ~ Good reconstruction")
    else:
        print("\n  ! Reconstruction has notable errors")
    
    print(f"\nOutput saved to: {output_wav}")
    print("=" * 60)
    
    return aac_seq, reconstructed


# For testing with synthetic signals
def test_with_synthetic():
    """Test the AAC coder with a synthetic sine wave."""
    print("\n" + "=" * 60)
    print("Testing with synthetic signal")
    print("=" * 60)
    
    # Generate test signal
    sample_rate = 48000
    duration = 2.0  # seconds
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    # Create stereo signal: 440 Hz sine + 880 Hz sine
    left = 0.5 * np.sin(2 * np.pi * 440 * t)
    right = 0.5 * np.sin(2 * np.pi * 880 * t)
    
    # Add transient for testing SSC
    np.random.seed(123)
    transient_pos = int(0.5 * sample_rate)
    left[transient_pos:transient_pos + 100] += 0.8 * np.random.randn(100)
    right[transient_pos:transient_pos + 100] += 0.8 * np.random.randn(100)
    
    audio = np.column_stack([left, right])
    
    # Save test file
    test_input = "test_synthetic.wav"
    test_output = "test_synthetic_reconstructed.wav"
    save_wav(test_input, audio, sample_rate)
    
    print(f"Created synthetic test signal: {test_input}")
    
    # Run demo
    demo_level_1(test_input, test_output)
    
    # Clean up
    # os.remove(test_input)
    # os.remove(test_output)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Use provided input file
        input_file = sys.argv[1]
        output_file = sys.argv[2] if len(sys.argv) > 2 else None
        demo_level_1(input_file, output_file)
    else:
        # Try default file or run synthetic test
        default_file = "LicorDeCalandraca.wav"
        if os.path.exists(default_file):
            demo_level_1(default_file)
        else:
            print(f"Default file '{default_file}' not found.")
            print("Running synthetic signal test instead...")
            test_with_synthetic()
