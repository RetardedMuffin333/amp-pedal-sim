from pathlib import Path
import numpy as np

import matplotlib.pyplot as plt
import argparse
from .audio_utils import load_wav, save_wav
from .pedals import simple_overdrive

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
        default="examples/guitar_clean.wav",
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

    parser.add_argument(
        "--tone",
        type=float,
        default=0.5,
        help="Tone control (0.0 = dark, 0.5 = balanced, 1.0 = bright).",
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
    print(f"Tone       : {args.tone}")


    sr, x = load_wav(input_path)

    print("Running overdrive...")
    if x.ndim == 1:
        y = simple_overdrive(x, gain_db=args.gain_db, threshold=args.threshold, tone=args.tone, sr=sr)
    else:
        y = np.zeros_like(x)
        for ch in range(x.shape[1]):
            y[:, ch] = simple_overdrive(
                x[:, ch], gain_db=args.gain_db, threshold=args.threshold, tone=args.tone, sr=sr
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
