# Amp Pedal Sim 🎸

A small audio playground for experimenting with **guitar amp / pedal simulation** in Python.

The project started as a simple **overdrive pedal**, and grew into:

- a reusable **DSP library** (`pedals.py`)
- a **CLI pedal tool** with plotting (`simple_distortion.py`)
- an **audio converter** with optional effects (`audio_converter.py`)
- a **FastAPI backend** exposing the DSP as an HTTP API (`api.py`)
- a simple **web UI** (HTML + JS) to upload a WAV file and process it in the browser

All processing is done offline (no real-time IO yet) and everything runs locally on a laptop.

---

## Features

### DSP / Audio

- Overdrive / amp-style distortion:
  - pre-gain in dB
  - soft clipping using `tanh`
  - one-knob tone control (dark ↔ bright)
- Simple algorithmic **reverb** (Schroeder-style):
  - room size
  - damping
  - dry/wet mix
- Works with mono and stereo WAV files
- Uses NumPy / SciPy for DSP and WAV IO

### Tools

- **Pedal CLI**: process a file, visualize waveform and spectrum
- **Audio converter**:
  - resample to target sample rate
  - convert to mono
  - optional overdrive
- **FastAPI backend**:
  - `/overdrive` endpoint that accepts an uploaded WAV and parameters, returns processed WAV
- **Web frontend**:
  - upload WAV
  - tweak gain / threshold / tone / reverb
  - listen to the processed result directly in the browser

---

## Tech stack

- **Python 3.x**
  - `numpy`, `scipy`, `matplotlib`
  - `fastapi`, `uvicorn`, `python-multipart`
- **Frontend**
  - Plain HTML + CSS + JavaScript (no framework)
- **Git + GitHub** for version control and portfolio

---

## Project structure

```text
amp-pedal-sim/
  frontend/
    index.html          # Simple web UI (file upload + sliders)
  src/
    __init__.py
    audio_utils.py      # load_wav / save_wav helpers
    pedals.py           # DSP library: overdrive, tone control, reverb
    simple_distortion.py# CLI tool + plotting for the pedal
    audio_converter.py  # Audio converter CLI (resample, mono, optional overdrive)
    api.py              # FastAPI backend exposing /overdrive
  examples/
    guitar_clean.wav    # Example input (not in repo if file is large)
    ...                 # Output files get written here
  .venv/                # Virtual environment (not committed)
  requirements.txt      # Dependencies
  README.md
