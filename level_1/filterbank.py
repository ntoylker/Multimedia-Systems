"""
Filterbank module for AAC Level 1

Implements MDCT/IMDCT transforms with dynamic window switching
for time-frequency analysis in AAC encoding/decoding.
"""

import numpy as np
from numpy import kaiser  # kaiser moved from scipy.signal to numpy

# Import frame type constants
from .sequence_control import (
    ONLY_LONG_SEQUENCE,
    LONG_START_SEQUENCE,
    EIGHT_SHORT_SEQUENCE,
    LONG_STOP_SEQUENCE
)

# Window type constants
WINDOW_KBD = 'KBD'
WINDOW_SIN = 'SIN'

# Frame sizes
LONG_BLOCK_SIZE = 2048
SHORT_BLOCK_SIZE = 256
LONG_TRANSFORM_SIZE = 1024  # MDCT output for long
SHORT_TRANSFORM_SIZE = 128   # MDCT output for short


def kbd_window(N, alpha):
    """
    Generate Kaiser-Bessel Derived (KBD) window.
    
    The KBD window is constructed from the Kaiser window to satisfy
    the Princen-Bradley condition for perfect reconstruction:
    w^2[n] + w^2[n + N/2] = 1
    
    Args:
        N: Window length
        alpha: KBD alpha parameter (will be converted to beta = pi * alpha)
        
    Returns:
        KBD window of length N
    """
    # Convert alpha to beta for numpy.kaiser
    beta = np.pi * alpha
    
    # Generate Kaiser window of length N/2 + 1
    half_len = N // 2
    # Kaiser window for KBD: w_k[n] for n = 0 to N/2
    kaiser_win = kaiser(half_len + 1, beta)
    
    # Cumulative sum for KBD derivation
    # d[n] = sum_{i=0}^{n} w_k[i]
    cumsum = np.cumsum(kaiser_win)
    
    # Total sum (for normalization)
    total_sum = cumsum[-1]
    
    # KBD window construction
    kbd = np.zeros(N)
    
    # First half (n = 0 to N/2 - 1): 
    # w[n] = sqrt(d[n] / d[N/2])
    kbd[:half_len] = np.sqrt(cumsum[:half_len] / total_sum)
    
    # Second half (n = N/2 to N-1):
    # Princen-Bradley condition: w^2[n] + w^2[n + N/2] = 1
    # Therefore: w[n + N/2] = sqrt(1 - w[n]^2)
    kbd[half_len:] = np.sqrt(1.0 - kbd[:half_len]**2)
    
    return kbd


def sin_window(N):
    """
    Generate sinusoidal window.
    
    w[n] = sin(pi * (n + 0.5) / N) for n = 0, ..., N-1
    
    Args:
        N: Window length
        
    Returns:
        Sinusoidal window of length N
    """
    n = np.arange(N)
    return np.sin(np.pi * (n + 0.5) / N)


def get_window(window_type, frame_type, alpha_long=4, alpha_short=6):
    """
    Generate the appropriate window for MDCT/IMDCT.
    
    Window shapes depend on frame type:
    - ONLY_LONG: Symmetric 2048-sample window
    - EIGHT_SHORT: Symmetric 256-sample window (applied 8 times)
    - LONG_START: [Long_Left(1024) + Ones(448) + Short_Right(128) + Zeros(448)]
    - LONG_STOP: [Zeros(448) + Short_Left(128) + Ones(448) + Long_Right(1024)]
    
    Args:
        window_type: 'KBD' or 'SIN'
        frame_type: Frame type constant
        alpha_long: Alpha parameter for long KBD window (default 4, β=4π)
        alpha_short: Alpha parameter for short KBD window (default 6, β=6π)
        
    Returns:
        Window array of appropriate length
    """
    if frame_type == ONLY_LONG_SEQUENCE:
        # Symmetric long window (2048 samples)
        if window_type == WINDOW_KBD:
            return kbd_window(LONG_BLOCK_SIZE, alpha_long)
        else:
            return sin_window(LONG_BLOCK_SIZE)
    
    elif frame_type == EIGHT_SHORT_SEQUENCE:
        # Symmetric short window (256 samples)
        if window_type == WINDOW_KBD:
            return kbd_window(SHORT_BLOCK_SIZE, alpha_short)
        else:
            return sin_window(SHORT_BLOCK_SIZE)
    
    elif frame_type == LONG_START_SEQUENCE:
        # Transition window: Long -> Short
        # [Long_Left(1024) + Ones(448) + Short_Right(128) + Zeros(448)]
        window = np.zeros(LONG_BLOCK_SIZE)
        
        # Left half: first half of long window
        if window_type == WINDOW_KBD:
            long_win = kbd_window(LONG_BLOCK_SIZE, alpha_long)
            short_win = kbd_window(SHORT_BLOCK_SIZE, alpha_short)
        else:
            long_win = sin_window(LONG_BLOCK_SIZE)
            short_win = sin_window(SHORT_BLOCK_SIZE)
        
        # Left side (0 to 1023): rising part of long window
        window[:1024] = long_win[:1024]
        
        # Flat top (1024 to 1471): ones
        window[1024:1024+448] = 1.0
        
        # Right transition (1472 to 1599): falling part of short window
        window[1024+448:1024+448+128] = short_win[128:]
        
        # Right zeros (1600 to 2047): zeros
        window[1024+448+128:] = 0.0
        
        return window
    
    elif frame_type == LONG_STOP_SEQUENCE:
        # Transition window: Short -> Long
        # [Zeros(448) + Short_Left(128) + Ones(448) + Long_Right(1024)]
        window = np.zeros(LONG_BLOCK_SIZE)
        
        if window_type == WINDOW_KBD:
            long_win = kbd_window(LONG_BLOCK_SIZE, alpha_long)
            short_win = kbd_window(SHORT_BLOCK_SIZE, alpha_short)
        else:
            long_win = sin_window(LONG_BLOCK_SIZE)
            short_win = sin_window(SHORT_BLOCK_SIZE)
        
        # Left zeros (0 to 447): zeros
        window[:448] = 0.0
        
        # Left transition (448 to 575): rising part of short window
        window[448:448+128] = short_win[:128]
        
        # Flat top (576 to 1023): ones
        window[448+128:1024] = 1.0
        
        # Right side (1024 to 2047): falling part of long window
        window[1024:] = long_win[1024:]
        
        return window
    
    else:
        raise ValueError(f"Unknown frame type: {frame_type}")


def mdct(x):
    """
    Modified Discrete Cosine Transform (MDCT).
    
    Transforms N time-domain samples into N/2 frequency coefficients.
    Uses the standard MDCT formula that ensures perfect reconstruction
    with proper windowing and overlap-add.
    
    X[k] = sqrt(2/M) * sum_{n=0}^{N-1} x[n] * cos(pi/M * (n + 0.5 + M/2) * (k + 0.5))
    
    where N = frame length, M = N/2 = transform size.
    
    Args:
        x: Input samples (N samples, should be windowed)
        
    Returns:
        MDCT coefficients (N/2 coefficients)
    """
    N = len(x)
    M = N // 2  # Number of output coefficients (transform size)
    
    # Create index arrays
    n = np.arange(N)
    k = np.arange(M)
    
    # Correct MDCT formula: cos(pi/M * (n + 0.5 + M/2) * (k + 0.5))
    # This uses M (half frame size) in the denominator, not N
    cos_matrix = np.cos(np.pi / M * np.outer(n + 0.5 + M / 2, k + 0.5))
    X = np.dot(x, cos_matrix) * np.sqrt(2.0 / M)
    
    return X


def imdct(X):
    """
    Inverse Modified Discrete Cosine Transform (IMDCT).
    
    Transforms N/2 frequency coefficients back to N time-domain samples.
    The output still contains time-domain aliasing which is cancelled
    through overlap-add with proper windowing.
    
    x[n] = sqrt(2/M) * sum_{k=0}^{M-1} X[k] * cos(pi/M * (n + 0.5 + M/2) * (k + 0.5))
    
    Args:
        X: MDCT coefficients (M = N/2 coefficients)
        
    Returns:
        Time-domain samples (N samples, needs windowing and OLA)
    """
    M = len(X)
    N = M * 2  # Output length (frame size)
    
    # Create index arrays
    n = np.arange(N)
    k = np.arange(M)
    
    # Correct IMDCT formula: cos(pi/M * (n + 0.5 + M/2) * (k + 0.5))
    cos_matrix = np.cos(np.pi / M * np.outer(n + 0.5 + M / 2, k + 0.5))
    x = np.dot(cos_matrix, X) * np.sqrt(2.0 / M)
    
    return x


def mdct_fast(x):
    """
    Fast MDCT implementation using FFT.
    
    More efficient for large block sizes.
    
    Args:
        x: Input samples (N samples, windowed)
        
    Returns:
        MDCT coefficients (N/2 coefficients)
    """
    N = len(x)
    M = N // 2
    
    # Rearrange input
    # x_rot[n] = x[(n + N/4) mod N] for n = 0..N-1
    x_rot = np.zeros(N)
    x_rot[:N - N//4] = x[N//4:]
    x_rot[N - N//4:] = x[:N//4]
    
    # Apply pre-twiddle
    n = np.arange(N)
    twiddle = np.exp(-1j * np.pi * n / N)
    x_tw = x_rot * twiddle
    
    # FFT
    X_fft = np.fft.fft(x_tw)
    
    # Extract and post-twiddle
    k = np.arange(M)
    post_twiddle = np.exp(-1j * np.pi * (k + 0.5) / N)
    X = np.real(X_fft[:M] * post_twiddle)
    
    return X


def imdct_fast(X):
    """
    Fast IMDCT implementation using FFT.
    
    Args:
        X: MDCT coefficients (N/2 coefficients)
        
    Returns:
        Time-domain samples (N samples)
    """
    M = len(X)
    N = M * 2
    
    # Pre-twiddle
    k = np.arange(M)
    pre_twiddle = np.exp(1j * np.pi * (k + 0.5) / N)
    X_tw = X * pre_twiddle
    
    # Create symmetric spectrum for IFFT
    X_full = np.zeros(N, dtype=complex)
    X_full[:M] = X_tw
    X_full[M:] = -np.conj(X_tw[::-1])
    
    # IFFT
    x_ifft = np.fft.ifft(X_full)
    
    # Post-twiddle
    n = np.arange(N)
    post_twiddle = np.exp(1j * np.pi * n / N)
    x_tw = np.real(x_ifft * post_twiddle) * N
    
    # Rearrange output (inverse of forward rotation)
    x = np.zeros(N)
    x[:N//4] = x_tw[N - N//4:]
    x[N//4:] = x_tw[:N - N//4]
    
    return x


def filter_bank(frame_T, frame_type, win_type='KBD'):
    """
    Forward filterbank: Time domain to frequency domain.
    
    Applies windowing and MDCT to convert time samples to spectral coefficients.
    
    Args:
        frame_T: Time-domain frame (2048 samples for single channel)
        frame_type: Frame type constant
        win_type: Window type ('KBD' or 'SIN')
        
    Returns:
        For ONLY_LONG/LONG_START/LONG_STOP: 1024 MDCT coefficients
        For EIGHT_SHORT: 8 x 128 MDCT coefficients (shape: (8, 128))
    """
    if frame_type == EIGHT_SHORT_SEQUENCE:
        # Process 8 short blocks
        # Short blocks are positioned within the 2048 frame
        # Starting position of first short block: 448 samples into the frame
        # Each block: 256 samples, with 128 overlap -> hop of 128
        
        short_window = get_window(win_type, EIGHT_SHORT_SEQUENCE)
        coeffs = np.zeros((8, SHORT_TRANSFORM_SIZE))
        
        start_offset = 448  # Start of first short block within 2048 frame
        
        for i in range(8):
            start = start_offset + i * 128
            end = start + SHORT_BLOCK_SIZE
            
            # Extract and window the short block
            block = frame_T[start:end] * short_window
            
            # Apply MDCT
            coeffs[i, :] = mdct(block)
        
        return coeffs
    
    else:
        # Long block (OLS, LSS, or LPS)
        window = get_window(win_type, frame_type)
        
        # Apply window and MDCT
        windowed = frame_T * window
        coeffs = mdct(windowed)
        
        return coeffs


def i_filter_bank(frame_F, frame_type, win_type='KBD'):
    """
    Inverse filterbank: Frequency domain to time domain.
    
    Applies IMDCT and synthesis windowing.
    
    Args:
        frame_F: Frequency-domain coefficients
                 For long: 1024 coefficients
                 For short: (8, 128) coefficients
        frame_type: Frame type constant
        win_type: Window type ('KBD' or 'SIN')
        
    Returns:
        Time-domain samples (2048 samples, ready for overlap-add)
    """
    if frame_type == EIGHT_SHORT_SEQUENCE:
        # Process 8 short blocks and combine
        short_window = get_window(win_type, EIGHT_SHORT_SEQUENCE)
        
        # Output buffer for the full frame
        output = np.zeros(LONG_BLOCK_SIZE)
        
        start_offset = 448  # Same as forward transform
        
        for i in range(8):
            # IMDCT for this short block
            block = imdct(frame_F[i, :])
            
            # Apply synthesis window
            block = block * short_window
            
            # Add to output at correct position (overlap-add within the short blocks)
            start = start_offset + i * 128
            end = start + SHORT_BLOCK_SIZE
            output[start:end] += block
        
        return output
    
    else:
        # Long block
        window = get_window(win_type, frame_type)
        
        # IMDCT
        time_samples = imdct(frame_F)
        
        # Apply synthesis window
        output = time_samples * window
        
        return output


def overlap_add(current_imdct, prev_buffer):
    """
    Perform overlap-add for MDCT reconstruction.
    
    Args:
        current_imdct: Current frame after IMDCT and windowing (2048 samples)
        prev_buffer: Previous frame's second half (1024 samples)
        
    Returns:
        reconstructed: Reconstructed output (1024 samples)
        next_buffer: Buffer for next frame's overlap-add (1024 samples)
    """
    half = LONG_BLOCK_SIZE // 2  # 1024
    
    # Overlap-add: current first half + previous second half
    reconstructed = current_imdct[:half] + prev_buffer
    
    # Save current second half for next iteration
    next_buffer = current_imdct[half:].copy()
    
    return reconstructed, next_buffer


def verify_perfect_reconstruction():
    """
    Verify perfect reconstruction property of MDCT/IMDCT with windowing.
    
    Returns:
        Boolean indicating if reconstruction is near-perfect
    """
    print("Testing perfect reconstruction...")
    
    # Generate test signal - 3 frames worth of data
    np.random.seed(42)
    num_samples = LONG_BLOCK_SIZE * 2  # Enough for 3 overlapping frames
    test_signal = np.random.randn(num_samples)
    
    # Process with overlap-add
    hop = LONG_BLOCK_SIZE // 2  # 1024
    window = get_window(WINDOW_KBD, ONLY_LONG_SEQUENCE)
    
    # Get frames with 50% overlap
    frame1 = test_signal[0:LONG_BLOCK_SIZE]
    frame2 = test_signal[hop:hop + LONG_BLOCK_SIZE]
    frame3 = test_signal[2*hop:2*hop + LONG_BLOCK_SIZE]
    
    # Forward: window + MDCT
    coeffs1 = mdct(frame1 * window)
    coeffs2 = mdct(frame2 * window)
    coeffs3 = mdct(frame3 * window)
    
    # Inverse: IMDCT + window
    recon1 = imdct(coeffs1) * window
    recon2 = imdct(coeffs2) * window
    recon3 = imdct(coeffs3) * window
    
    # Overlap-add reconstruction
    # Frame 1's second half + Frame 2's first half
    overlap_1_2 = recon1[hop:] + recon2[:hop]
    # Frame 2's second half + Frame 3's first half
    overlap_2_3 = recon2[hop:] + recon3[:hop]
    
    # Compare with original (middle section where we have proper overlap)
    original_section = test_signal[hop:2*hop]
    
    error = np.max(np.abs(overlap_1_2 - original_section))
    
    print(f"Max reconstruction error: {error:.2e}")
    
    # Test Princen-Bradley condition for window
    pb_error = np.max(np.abs(window[:hop]**2 + window[hop:]**2 - 1.0))
    print(f"Princen-Bradley condition error: {pb_error:.2e}")
    
    return error < 1e-10


if __name__ == "__main__":
    # Run verification test
    verify_perfect_reconstruction()
    
    # Test window generation
    print("\nWindow generation test:")
    for ft in [ONLY_LONG_SEQUENCE, EIGHT_SHORT_SEQUENCE, 
               LONG_START_SEQUENCE, LONG_STOP_SEQUENCE]:
        win = get_window(WINDOW_KBD, ft)
        print(f"  Frame type {ft}: window length = {len(win)}, "
              f"sum of squares = {np.sum(win**2):.2f}")
