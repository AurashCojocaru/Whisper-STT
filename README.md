# Voice Transcript

A small **local** speech-to-text desktop app for Windows (also runs on macOS and Linux) built on top of [OpenAI Whisper](https://github.com/openai/whisper). It records from a microphone you choose, transcribes it on your own machine — no cloud — and shows a **live interim preview** in italic gray while you speak; on **Stop** the segment is replaced with the finalized transcript. You can pick **CPU or GPU (CUDA)** compute, edit the resulting text, **Copy** it to the clipboard, or **Clear** the area.

## Features

- Local-only transcription with Whisper (default model: `base`).
- Microphone dropdown — pick the exact input device you want.
- Compute dropdown — Auto, CPU, or GPU (CUDA) when available.
- Language dropdown — `Auto` (detect) plus every language Whisper supports.
- Live interim transcript inline (gray italic), replaced by a clean final pass on Stop.
- Editable text area, with **Clear** and **Copy** (copies selection if any, else everything).
- Simple Tkinter UI, no extra GUI framework.

## Requirements

- **Python 3.11+**.
- A working **microphone**.
- Optional: an **NVIDIA GPU** with the matching CUDA-build of PyTorch for fast transcription.

## Install

```powershell
cd f:\VoiceTranscript
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

The first run will download the Whisper `base` model (~140 MB) and cache it under `%USERPROFILE%\.cache\whisper`.

### GPU (NVIDIA / CUDA) — optional but much faster

The default `pip install torch` from PyPI is **CPU-only on Windows**. For GPU:

1. Open <https://pytorch.org/get-started/locally/> and copy the install command for your CUDA version.
2. Install that **first** in the same virtualenv, then run `pip install -r requirements.txt` to get the other dependencies.
3. In the app, pick **GPU (CUDA)** in the Compute dropdown.

## Run

```powershell
python app.py
```

## Usage

1. Pick a **Microphone** from the top dropdown. Entries are listed as `<index>: <name> [<host API>]`. If a particular mic does not work well, try a different entry for the same device (e.g. MME vs. WASAPI).
2. Pick **Compute**: `Auto` (uses GPU if available, else CPU), `CPU`, or `GPU (CUDA)` when present.
3. Pick a **Language**: leave it on `Auto` to let Whisper detect from the first ~30 s of audio, or select the language you will speak for snappier and slightly more accurate live previews. Changing the language does not reload the model.
4. Click **Start Listening**. A live interim transcript appears in gray italic as you speak.
5. Click **Stop Listening**. The interim text is replaced with the finalized transcript and appended to the running text.
6. **Clear** wipes the text area. **Copy** copies the current selection if you have one, otherwise the entire text, to the clipboard.
7. The text area is **editable while idle** so you can correct results between sessions. It is locked while recording or finalizing to keep live updates from clobbering your edits.

## Troubleshooting

- **"Microphone error" on Start** — the chosen device probably does not expose 16 kHz mono via its current host API. Pick a different entry in the dropdown (often the same mic appears under MME, WASAPI, and DirectSound).
- **Live preview lags badly on CPU** — Whisper is computationally expensive. For a snappier live preview, change `DEFAULT_MODEL = "base"` near the top of `app.py` to `"tiny"`, or switch the Compute dropdown to **GPU (CUDA)**.
- **GPU dropdown is missing** — that means `torch.cuda.is_available()` returned `False` at launch. Install the CUDA build of PyTorch (see the GPU section above) and start the app again.
- **First Start hangs for a while** — Whisper is downloading and loading the model. The status label reflects this; subsequent starts are fast.
