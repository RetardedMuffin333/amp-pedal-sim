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
