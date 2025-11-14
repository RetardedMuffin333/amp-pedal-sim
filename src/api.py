from pathlib import Path

from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import tempfile
import numpy as np

from .audio_utils import load_wav, save_wav
from .pedals import simple_overdrive, simple_reverb


app = FastAPI(title="Amp Pedal API", version="1.0")

frontend_dir = Path(__file__).resolve().parents[1] / "frontend"

# Serve static files under /static
app.mount(
    "/static",
    StaticFiles(directory=str(frontend_dir)),
    name="static",
)


@app.get("/")
async def root():
    """Serve the main HTML page."""
    return FileResponse(frontend_dir / "index.html")


@app.post("/overdrive")
async def overdrive_endpoint(
    file: UploadFile = File(...),
    gain_db: float = Form(20.0),
    threshold: float = Form(0.6),
    tone: float = Form(0.5),
    reverb_wet: float = Form(0.0),
    reverb_room: float = Form(0.5),
    reverb_damp: float = Form(0.5),
):
    """
    Apply the overdrive pedal to an uploaded WAV file.
    Returns the processed WAV.
    """

    # Save uploaded file to a temporary place
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_in:
        input_path = Path(tmp_in.name)
        content = await file.read()
        tmp_in.write(content)

    # Load audio
    sr, x = load_wav(input_path)

    # Process audio (handle mono/stereo transparently)
    if x.ndim == 1:
        y = simple_overdrive(x, gain_db=gain_db, threshold=threshold, tone=tone, sr=sr)
    else:
        y = np.zeros_like(x)
        for ch in range(x.shape[1]):
            y[:, ch] = simple_overdrive(
                x[:, ch], gain_db=gain_db, threshold=threshold, tone=tone, sr=sr
            )

    # Apply reverb if requested
    if reverb_wet > 0.0:
        y = simple_reverb(
            y,
            sr=sr,
            wet=reverb_wet,
            room_size=reverb_room,
            damp=reverb_damp,
        )

    # Save output to another temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_out:
        output_path = Path(tmp_out.name)
        save_wav(output_path, sr, y)

    # Return the processed file
    return FileResponse(str(output_path), media_type="audio/wav")
