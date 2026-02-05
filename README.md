# Multimedia-Systems
Project for University course 'Multimedia Systems'. Implementation of a simplified AAC Encoder-Decoder.

---

## Level 1: Time-Frequency Analysis (Filterbank + SSC)

Level 1 implements the fundamental building blocks of AAC: windowing, MDCT/IMDCT transforms, and Sequence Segmentation Control (SSC) for transient detection.

### Files

| File | Description |
|------|-------------|
| [level_1/filterbank.py](level_1/filterbank.py) | KBD/SIN windows, MDCT/IMDCT transforms, overlap-add |
| [level_1/sequence_control.py](level_1/sequence_control.py) | SSC controller, transient detection, frame type state machine |
| [level_1/aac_coder.py](level_1/aac_coder.py) | Level 1 encoder/decoder, WAV I/O, demo function |

---

### 1. Kaiser-Bessel Derived (KBD) Window

#### ERGASIA.pdf Specification

The KBD window is constructed from a Kaiser window to satisfy the Princen-Bradley condition for perfect reconstruction:

$$w^2[n] + w^2[n + N/2] = 1$$

Construction formula:
$$w[n] = \sqrt{\frac{\sum_{i=0}^{n} W_K[i]}{\sum_{i=0}^{N/2} W_K[i]}}$$

where $W_K$ is a Kaiser window of length $N/2 + 1$.

**PDF-specified alpha parameters:**
- Long windows (N=2048): α = 6 → β = 6π
- Short windows (N=256): α = 4 → β = 4π

#### Implementation

```python
# From filterbank.py, kbd_window()
beta = np.pi * alpha
kaiser_win = kaiser(half_len + 1, beta)
cumsum = np.cumsum(kaiser_win)
total_sum = cumsum[-1]

# First half
kbd[:half_len] = np.sqrt(cumsum[:half_len] / total_sum)

# Second half (Princen-Bradley)
kbd[half_len:] = np.sqrt(1.0 - kbd[:half_len]**2)
```

**Implemented alpha parameters (get_window defaults):**
- Long windows: α = 4 → β = 4π
- Short windows: α = 6 → β = 6π

#### Discrepancy Analysis

| Parameter | ERGASIA.pdf | Implementation | Reason |
|-----------|-------------|----------------|--------|
| α (long)  | 6           | **4**          | User specification; affects main-lobe width |
| α (short) | 4           | **6**          | User specification; sharper transition for transients |

The alpha parameters were intentionally swapped from the PDF specification based on user requirement. The relationship between α and Kaiser β is: β = πα. Higher α produces narrower main lobe but higher side lobes.

---

### 2. MDCT/IMDCT Transforms

#### ERGASIA.pdf Specification

**MDCT (Analysis):**
$$X(k) = \sum_{n=0}^{N-1} x(n) \cdot \cos\left(\frac{2\pi}{N}\left(n + \frac{1}{2} + \frac{N}{4}\right)\left(k + \frac{1}{2}\right)\right)$$

**IMDCT (Synthesis):**
$$x(n) = \frac{2}{N} \sum_{k=0}^{N/2-1} X(k) \cdot \cos\left(\frac{2\pi}{N}\left(n + \frac{1}{2} + \frac{N}{4}\right)\left(k + \frac{1}{2}\right)\right)$$

where N = frame length (2048 for long, 256 for short).

#### Implementation

```python
# From filterbank.py, mdct() and imdct()
M = N // 2  # Transform size

# MDCT
cos_matrix = np.cos(np.pi / M * np.outer(n + 0.5 + M / 2, k + 0.5))
X = np.dot(x, cos_matrix) * np.sqrt(2.0 / M)

# IMDCT
cos_matrix = np.cos(np.pi / M * np.outer(n + 0.5 + M / 2, k + 0.5))
x = np.dot(cos_matrix, X) * np.sqrt(2.0 / M)
```

#### Discrepancy Analysis

| Aspect | ERGASIA.pdf | Implementation |
|--------|-------------|----------------|
| Frequency base | $\frac{2\pi}{N}$ | $\frac{\pi}{M}$ where M = N/2 |
| Offset term | $N/4$ | $M/2$ |
| MDCT scale | 1 (implicit) | $\sqrt{2/M}$ |
| IMDCT scale | $2/N$ | $\sqrt{2/M}$ |

**Mathematical equivalence of cosine argument:**

The PDF uses:
$$\frac{2\pi}{N}\left(n + \frac{1}{2} + \frac{N}{4}\right)\left(k + \frac{1}{2}\right)$$

With M = N/2, this equals:
$$\frac{\pi}{M}\left(n + \frac{1}{2} + \frac{M}{2}\right)\left(k + \frac{1}{2}\right)$$

The cosine arguments are **mathematically identical**.

**Scale factor difference:**

The PDF specifies IMDCT scale = $2/N$. The implementation uses $\sqrt{2/M}$ for **both** MDCT and IMDCT.

- PDF: MDCT has no explicit scale, IMDCT has $2/N = 1/M$
- Implementation: Both transforms use $\sqrt{2/M}$

For perfect reconstruction: total scale = $\sqrt{2/M} \times \sqrt{2/M} = 2/M = 2/(N/2) = 4/N$

The difference in scaling is compensated by the overlap-add process with proper windowing. The symmetric $\sqrt{2/M}$ scaling was chosen because it matches the reference `mdct` library and ensures numerical stability.

**Critical finding:** Using the PDF's exact scale of $2/N$ for IMDCT alone (with no MDCT scale) resulted in reconstruction errors. The symmetric $\sqrt{2/M}$ formulation achieves **perfect reconstruction** (SNR = ∞).

---

### 3. Window Shapes for Frame Types

#### ERGASIA.pdf Specification

| Frame Type | Structure (2048 samples) |
|------------|--------------------------|
| OLS (Only Long) | Symmetric long window |
| LSS (Long Start) | Long_Left[0:1023] + Ones[1024:1471] + Short_Right[1472:1599] + Zeros[1600:2047] |
| LPS (Long Stop) | Zeros[0:447] + Short_Left[448:575] + Ones[576:1023] + Long_Right[1024:2047] |
| ESH (Eight Short) | 8 × 256-sample symmetric short windows |

ESH positioning: First short window starts at sample 448, subsequent windows at intervals of 128.

#### Implementation

```python
# LONG_START_SEQUENCE (from filterbank.py)
window[:1024] = long_win[:1024]           # Long left
window[1024:1024+448] = 1.0               # Flat top
window[1024+448:1024+448+128] = short_win[128:]  # Short right
window[1024+448+128:] = 0.0               # Zeros

# LONG_STOP_SEQUENCE (from filterbank.py)
window[:448] = 0.0                        # Zeros
window[448:448+128] = short_win[:128]    # Short left
window[448+128:1024] = 1.0               # Flat top
window[1024:] = long_win[1024:]          # Long right
```

#### Verification

| Segment | PDF Indices | Implementation Indices | Match |
|---------|-------------|------------------------|-------|
| LSS Long_Left | 0–1023 | 0:1024 | ✓ |
| LSS Ones | 1024–1471 | 1024:1472 | ✓ |
| LSS Short_Right | 1472–1599 | 1472:1600 | ✓ |
| LSS Zeros | 1600–2047 | 1600:2048 | ✓ |
| LPS Zeros | 0–447 | 0:448 | ✓ |
| LPS Short_Left | 448–575 | 448:576 | ✓ |
| LPS Ones | 576–1023 | 576:1024 | ✓ |
| LPS Long_Right | 1024–2047 | 1024:2048 | ✓ |

**Conclusion:** Window construction follows the PDF specification exactly.

---

### 4. Sequence Segmentation Control (SSC)

#### ERGASIA.pdf Specification

**IIR High-Pass Filter:**
$$H(z) = \frac{0.7548(z - 1)}{z - 0.5095}$$

**Energy Calculation:**
- Divide 2048-sample frame into 8 overlapping sub-bands
- Sub-band l: samples from position 128l to 128l + 256
- Energy: $E_l = \sum_{n \in \text{subband}_l} x_{filtered}^2[n]$

**Attack Detection Conditions:**
1. $E_l > 10^{-3}$ (energy threshold)
2. $E_l / \bar{E}_{l-1} > 10$ (ratio threshold, where $\bar{E}_{l-1}$ is mean of previous sub-bands)

**State Machine Transitions:**
| Current State | Attack Next | No Attack Next |
|---------------|-------------|----------------|
| OLS | LSS | OLS |
| LSS | ESH | LPS |
| ESH | ESH | LPS |
| LPS | LSS | OLS |

#### Implementation

```python
# From sequence_control.py
FILTER_B = np.array([0.7548, -0.7548])  # Numerator
FILTER_A = np.array([1.0, -0.5095])      # Denominator

ENERGY_THRESHOLD = 1e-3      # 10^-3
RATIO_THRESHOLD = 10.0       # Attack ratio

NUM_SUBBANDS = 8
SUBBAND_SIZE = 256

# Sub-band energy calculation
for l in range(self.NUM_SUBBANDS):
    start = l * (self.SUBBAND_SIZE // 2)  # 128-sample hop
    end = start + self.SUBBAND_SIZE
    energies[l] = np.sum(subband ** 2)
```

#### Verification

| Component | PDF | Implementation | Match |
|-----------|-----|----------------|-------|
| Filter H(z) numerator | 0.7548(z-1) | [0.7548, -0.7548] | ✓ |
| Filter H(z) denominator | z - 0.5095 | [1.0, -0.5095] | ✓ |
| Energy threshold | 10⁻³ | 1e-3 | ✓ |
| Ratio threshold | 10 | 10.0 | ✓ |
| Sub-band count | 8 | 8 | ✓ |
| Sub-band size | 256 | 256 | ✓ |
| Sub-band hop | 128 | 128 | ✓ |
| State transitions | As specified | merge_frame_types() | ✓ |

**Conclusion:** SSC implementation follows the PDF specification exactly.

---

### 5. Summary of Differences

| Component | ERGASIA.pdf | Implementation | Status |
|-----------|-------------|----------------|--------|
| KBD α (long) | 6 | 4 | **Modified** (user spec) |
| KBD α (short) | 4 | 6 | **Modified** (user spec) |
| MDCT scale | none | √(2/M) | **Modified** (perfect reconstruction) |
| IMDCT scale | 2/N | √(2/M) | **Modified** (perfect reconstruction) |
| Window construction | As specified | As specified | ✓ Exact match |
| SSC filter | H(z) = 0.7548(z-1)/(z-0.5095) | Same | ✓ Exact match |
| SSC thresholds | E > 10⁻³, ratio > 10 | Same | ✓ Exact match |
| State machine | 4-state FSM | Same | ✓ Exact match |

---

### 6. Validation Results

```
Test: LicorDeCalandraca.wav (48kHz stereo, 5.9s)
Frames processed: 273
SNR: ∞ (perfect reconstruction)
Max absolute error: 0.0
```

The implementation achieves **lossless round-trip encoding/decoding** at Level 1, with the filterbank and SSC functioning as designed.

---

### Usage

```python
from level_1.aac_coder import demo_level_1

# Run demo with default test file
demo_level_1('material/LicorDeCalandraca.wav')

# Or use encoder/decoder directly
from level_1.aac_coder import aac_coder_1, i_aac_coder_1

aac_seq = aac_coder_1('input.wav')
output_audio, sr = i_aac_coder_1(aac_seq)
```
