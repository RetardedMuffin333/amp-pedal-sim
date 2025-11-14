from pathlib import Path
import numpy as np
from scipy.io import wavfile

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