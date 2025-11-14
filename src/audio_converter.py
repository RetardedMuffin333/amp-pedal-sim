from pathlib import Path
import argparse

import numpy as np
from scipy.signal import resample_poly

from .audio_utils import load_wav, save_wav
from .pedals import simple_overdrive


def parse_args():
    parser = argparse.ArgumentParser(
        description="Simple audio converter (sample rate, mono/stereo, optional overdrive)."
    )

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input WAV file.",
    )

    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to output WAV file.",
    )

    parser.add_argument(
        "--target-sr",
        type=int,
        default=None,
        help="Target sample rate (e.g. 44100, 48000). If not set, keep original.",
    )

    parser.add_argument(
        "--mono",
        action="store_true",
        help="Convert to mono (average channels).",
    )

    parser.add_argument(
        "--apply-overdrive",
        action="store_true",
        help="Apply simple overdrive effect during conversion.",
    )

    parser.add_argument(
        "--gain-db",
        type=float,
        default=20.0,
        help="Overdrive gain in dB (only used if --apply-overdrive).",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.6,
        help="Overdrive threshold (only used if --apply-overdrive).",
    )

    return parser.parse_args()


def convert_sample_rate(x: np.ndarray, sr: int, target_sr: int) -> tuple[np.ndarray, int]:
    """Resample audio from sr -> target_sr using polyphase filtering."""
    if target_sr is None or target_sr == sr:
        return x, sr

    from math import gcd

    g = gcd(sr, target_sr)
    up = target_sr // g
    down = sr // g

    if x.ndim == 1:
        y = resample_poly(x, up, down)
    else:
        # Process each channel separately and then stack
        channels = []
        for ch in range(x.shape[1]):
            ch_resampled = resample_poly(x[:, ch], up, down)
            channels.append(ch_resampled)

        # Stack back into (num_samples, num_channels)
        y = np.stack(channels, axis=1)

    return y, target_sr


def to_mono(x: np.ndarray) -> np.ndarray:
    """Convert stereo/multi-channel to mono by averaging channels."""
    if x.ndim == 1:
        return x
    return np.mean(x, axis=1)


def main():
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]
    input_path = (project_root / args.input).resolve()
    output_path = (project_root / args.output).resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    print(f"Input file : {input_path}")
    print(f"Output file: {output_path}")

    # Load
    sr, x = load_wav(input_path)
    print(f"Original sample rate: {sr} Hz, shape: {x.shape}")

    # Optional overdrive
    if args.apply_overdrive:
        print(f"Applying overdrive (gain={args.gain_db} dB, threshold={args.threshold})...")
        if x.ndim == 1:
            x = simple_overdrive(x, gain_db=args.gain_db, threshold=args.threshold)
        else:
            y = np.zeros_like(x)
            for ch in range(x.shape[1]):
                y[:, ch] = simple_overdrive(
                    x[:, ch], gain_db=args.gain_db, threshold=args.threshold
                )
            x = y

    # Optional mono
    if args.mono:
        print("Converting to mono...")
        x = to_mono(x)

    # Optional resample
    if args.target_sr is not None and args.target_sr != sr:
        print(f"Resampling from {sr} Hz to {args.target_sr} Hz...")
        x, sr = convert_sample_rate(x, sr, args.target_sr)

    print(f"Final sample rate: {sr} Hz, shape: {x.shape}")
    print("Saving output...")
    save_wav(output_path, sr, x)
    print("Done!")


if __name__ == "__main__":
    main()
