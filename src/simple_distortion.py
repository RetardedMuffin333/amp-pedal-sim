from pathlib import Path
import numpy as np
from scipy.io import wavfile
import matplotlib.pyplot as plt
import argparse



def load_wav(path: Path):
    """Load a WAV file and return (sample_rate, audio_float)."""
    sr, data = wavfile.read(path)

    # Convert audio to float32 in range [-1, 1]
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        data = (data.astype(np.float32) - 128) / 128.0
    else:
        data = data.astype(np.float32)

    return sr, data


def save_wav(path: Path, sr: int, data: np.ndarray):
    """Save float32 [-1,1] audio to int16 WAV."""
    data = np.clip(data, -1.0, 1.0)
    int_data = (data * 32767.0).astype(np.int16)
    wavfile.write(path, sr, int_data)


def apply_gain(x: np.ndarray, gain_db: float):
    """Apply gain in decibels."""
    gain_linear = 10 ** (gain_db / 20.0)
    return x * gain_linear


def soft_clip(x: np.ndarray, threshold: float = 0.6):
    """Smooth non-linear clipping using tanh."""
    threshold = max(threshold, 1e-6)
    return np.tanh(x / threshold)


def simple_overdrive(x: np.ndarray, gain_db: float = 20.0, threshold: float = 0.6):
    """Gain stage -> soft clipper."""
    y = apply_gain(x, gain_db)
    y = soft_clip(y, threshold)
    return y

def plot_waveforms(x, y, sr, max_seconds=0.05):
    """Plot clean and distorted waveforms (first channel, short segment)."""
    # If stereo, take first channel
    if x.ndim > 1:
        x = x[:, 0]
    if y.ndim > 1:
        y = y[:, 0]

    # Use a short segment so the plot is readable
    max_samples = int(sr * max_seconds)
    min_len = min(len(x), len(y), max_samples)

    x = x[:min_len]
    y = y[:min_len]

    t = np.linspace(0, min_len / sr, num=min_len)

    plt.figure(figsize=(12, 6))
    plt.plot(t, x, label="Clean input", alpha=0.7)
    plt.plot(t, y, label="Distorted output", alpha=0.7)
    plt.title("Waveform Comparison (first channel)")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_fft(x, y, sr):
    """Plot frequency spectra of clean and distorted signals (first channel)."""
    # If stereo, take first channel
    if x.ndim > 1:
        x = x[:, 0]
    if y.ndim > 1:
        y = y[:, 0]

    # Make sure both have the same length
    min_len = min(len(x), len(y))
    x = x[:min_len]
    y = y[:min_len]

    # FFT
    X = np.fft.rfft(x)
    Y = np.fft.rfft(y)
    freq = np.fft.rfftfreq(min_len, d=1 / sr)

    plt.figure(figsize=(12, 6))
    plt.semilogx(freq, 20 * np.log10(np.abs(X) + 1e-12), label="Clean input")
    plt.semilogx(freq, 20 * np.log10(np.abs(Y) + 1e-12), label="Distorted output")
    plt.title("Frequency Spectrum (first channel, log frequency)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.tight_layout()
    plt.show()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Simple amp/overdrive pedal simulation."
    )

    parser.add_argument(
        "--input",
        type=str,
        default="examples/Alesis-Fusion-Clean-Guitar.wav",
        help="Path to input WAV file.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="examples/guitar_overdrive.wav",
        help="Path to output WAV file.",
    )

    parser.add_argument(
        "--gain-db",
        type=float,
        default=20.0,
        help="Pre-gain in decibels (e.g., 0, 10, 20, 30).",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.6,
        help="Soft clipping threshold (lower = more distortion).",
    )

    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Disable plotting (just process audio).",
    )

    return parser.parse_args()




def main():
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]
    input_path = (project_root / args.input).resolve()
    output_path = (project_root / args.output).resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    print(f"Input file : {input_path}")
    print(f"Output file: {output_path}")
    print(f"Gain (dB)  : {args.gain_db}")
    print(f"Threshold  : {args.threshold}")

    sr, x = load_wav(input_path)

    print("Running overdrive...")
    if x.ndim == 1:
        y = simple_overdrive(x, gain_db=args.gain_db, threshold=args.threshold)
    else:
        y = np.zeros_like(x)
        for ch in range(x.shape[1]):
            y[:, ch] = simple_overdrive(
                x[:, ch], gain_db=args.gain_db, threshold=args.threshold
            )

    if not args.no_plots:
        print("Plotting waveforms...")
        plot_waveforms(x, y, sr)

        print("Plotting FFT spectra...")
        plot_fft(x, y, sr)

    print(f"Saving output to: {output_path}")
    save_wav(output_path, sr, y)

    print("Done!")


if __name__ == "__main__":
    main()
