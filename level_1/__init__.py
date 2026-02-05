"""
AAC Level 1 - Time-Frequency Analysis Module

This module implements the core components of AAC Level 1:
- Sequence Segmentation Control (SSC) for transient detection
- Filterbank (MDCT/IMDCT) with dynamic window switching
- WAV file encoding/decoding with perfect reconstruction

Usage:
    from level_1 import aac_coder_1, i_aac_coder_1, demo_level_1
    
    # Encode a WAV file
    aac_seq = aac_coder_1("input.wav")
    
    # Decode back to WAV
    reconstructed = i_aac_coder_1(aac_seq, "output.wav")
    
    # Or run the demo
    demo_level_1("input.wav")
"""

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
    get_window,
    mdct,
    imdct,
    mdct_fast,
    imdct_fast,
    filter_bank,
    i_filter_bank,
    overlap_add,
    kbd_window,
    sin_window,
    WINDOW_KBD,
    WINDOW_SIN,
    LONG_BLOCK_SIZE,
    SHORT_BLOCK_SIZE,
    LONG_TRANSFORM_SIZE,
    SHORT_TRANSFORM_SIZE
)

from .aac_coder import (
    aac_coder_1,
    i_aac_coder_1,
    demo_level_1,
    calculate_snr,
    load_wav,
    save_wav,
    AACSequence,
    AACFrameData,
    test_with_synthetic
)

__all__ = [
    # Sequence Control
    'SSC_Controller',
    'merge_frame_types',
    'frame_type_to_string',
    'ONLY_LONG_SEQUENCE',
    'LONG_START_SEQUENCE', 
    'EIGHT_SHORT_SEQUENCE',
    'LONG_STOP_SEQUENCE',
    
    # Filterbank
    'get_window',
    'mdct',
    'imdct',
    'mdct_fast',
    'imdct_fast',
    'filter_bank',
    'i_filter_bank',
    'overlap_add',
    'kbd_window',
    'sin_window',
    'WINDOW_KBD',
    'WINDOW_SIN',
    'LONG_BLOCK_SIZE',
    'SHORT_BLOCK_SIZE',
    'LONG_TRANSFORM_SIZE',
    'SHORT_TRANSFORM_SIZE',
    
    # AAC Coder
    'aac_coder_1',
    'i_aac_coder_1',
    'demo_level_1',
    'calculate_snr',
    'load_wav',
    'save_wav',
    'AACSequence',
    'AACFrameData',
    'test_with_synthetic'
]

__version__ = '1.0.0'
