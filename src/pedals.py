import numpy as np
from scipy.signal import lfilter


def apply_gain(x: np.ndarray, gain_db: float) -> np.ndarray:
    """Apply gain in decibels."""
    gain_linear = 10 ** (gain_db / 20.0)
    return x * gain_linear


def soft_clip(x: np.ndarray, threshold: float = 0.6) -> np.ndarray:
    """Smooth non-linear clipping using tanh."""
    threshold = max(threshold, 1e-6)
    return np.tanh(x / threshold)


def one_pole_lowpass(x: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """
    Very simple one-pole low-pass filter:
    y[n] = (1-alpha)*x[n] + alpha*y[n-1]
    """
    cutoff_hz = max(10.0, min(cutoff_hz, 0.49 * sr))
    alpha = np.exp(-2.0 * np.pi * cutoff_hz / sr)

    b = [1.0 - alpha]
    a = [1.0, -alpha]

    if x.ndim == 1:
        y = lfilter(b, a, x)
    else:
        y = np.zeros_like(x)
        for ch in range(x.shape[1]):
            y[:, ch] = lfilter(b, a, x[:, ch])

    return y


def tone_control(
    x: np.ndarray,
    sr: int,
    tone: float,
    cutoff_hz: float = 2000.0,
) -> np.ndarray:
    """
    One-knob tone control:
    - tone = 0.0 -> dark (more lows)
    - tone = 0.5 -> balanced
    - tone = 1.0 -> bright (more highs)
    """
    tone = float(np.clip(tone, 0.0, 1.0))

    low = one_pole_lowpass(x, sr, cutoff_hz=cutoff_hz)
    high = x - low

    mix_low = 1.0 - tone
    mix_high = tone

    y = mix_low * low + mix_high * high
    return y


def simple_overdrive(
    x: np.ndarray,
    gain_db: float = 20.0,
    threshold: float = 0.6,
    tone: float = 0.5,
    sr: int | None = None,
) -> np.ndarray:
    """
    Simple amp/overdrive:
    gain -> soft clip -> optional tone control.
    """
    y = apply_gain(x, gain_db)
    y = soft_clip(y, threshold)

    if sr is not None:
        y = tone_control(y, sr=sr, tone=tone, cutoff_hz=2000.0)

    return y

def _comb_filter(x: np.ndarray, delay_samples: int, feedback: float, damp: float) -> np.ndarray:
    """
    Simple feedback comb filter with damping in the feedback path.
    This is a basic building block for reverb.
    """
    buf = np.zeros(delay_samples, dtype=np.float32)
    y = np.zeros_like(x, dtype=np.float32)
    filt = 0.0
    idx = 0

    for n in range(len(x)):
        buf_out = buf[idx]
        # Damping in feedback path (smooths high frequencies)
        filt = (1.0 - damp) * buf_out + damp * filt
        out = x[n] + feedback * filt

        buf[idx] = out
        y[n] = out

        idx += 1
        if idx >= delay_samples:
            idx = 0

    return y


def _allpass(x: np.ndarray, delay_samples: int, feedback: float) -> np.ndarray:
    """
    Simple allpass filter useful for 'smearing' comb outputs.
    """
    buf = np.zeros(delay_samples, dtype=np.float32)
    y = np.zeros_like(x, dtype=np.float32)
    idx = 0

    for n in range(len(x)):
        buf_out = buf[idx]
        inp = x[n] + (-feedback) * buf_out
        out = buf_out + feedback * inp
        buf[idx] = inp
        y[n] = out

        idx += 1
        if idx >= delay_samples:
            idx = 0

    return y

def _simple_reverb_mono(
    x: np.ndarray,
    sr: int,
    room_size: float,
    damp: float,
    wet: float,
    dry: float,
) -> np.ndarray:
    # Scale delay times with room size
    scale = 0.7 + room_size * 0.3

    # Comb filter delays (in seconds), then scaled
    comb_delays_sec = [0.0297, 0.0371, 0.0411, 0.0437]
    comb_delays = [int(d * scale * sr) for d in comb_delays_sec]

    # Feedback amount and damping
    feedback = 0.75 + room_size * 0.15
    damp_coef = 0.2 + damp * 0.7

    # Sum of comb filters in parallel
    y = np.zeros_like(x, dtype=np.float32)
    for d in comb_delays:
        y += _comb_filter(x, d, feedback=feedback, damp=damp_coef)

    # A couple of allpass filters in series to smooth things out
    allpass_delays_sec = [0.005, 0.0017]
    allpass_feedback = 0.5
    for d_sec in allpass_delays_sec:
        y = _allpass(y, int(d_sec * sr), feedback=allpass_feedback)

    # Normalize by number of combs and mix dry/wet
    y = y / float(len(comb_delays))
    return dry * x + wet * y


def simple_reverb(
    x: np.ndarray,
    sr: int,
    room_size: float = 0.5,
    damp: float = 0.5,
    wet: float = 0.3,
) -> np.ndarray:
    """
    Simple algorithmic reverb (Schroeder-style).

    room_size: 0..1 (small room -> hall)
    damp     : 0..1 (bright -> dark tail)
    wet      : 0..1 (amount of reverb)
    """
    room_size = float(np.clip(room_size, 0.0, 1.0))
    damp = float(np.clip(damp, 0.0, 1.0))
    wet = float(np.clip(wet, 0.0, 1.0))
    dry = 1.0 - wet

    if x.ndim == 1:
        return _simple_reverb_mono(x.astype(np.float32), sr, room_size, damp, wet, dry)
    else:
        y = np.zeros_like(x, dtype=np.float32)
        for ch in range(x.shape[1]):
            y[:, ch] = _simple_reverb_mono(
                x[:, ch].astype(np.float32),
                sr,
                room_size,
                damp,
                wet,
                dry,
            )
        return y