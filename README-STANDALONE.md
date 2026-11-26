# Pocket TTS — standalone (not CHIM)

SkyrimNet wiring (XTTS → this server on port 8000): see `README-SKYRIMNET.md`.

This is a Windows CPU clone of the Dwemer Distro Pocket TTS service. It does **not** start, patch, or depend on CHIM / HerikaServer / DwemerDistro.

Frozen CHIM on this PC is left alone. The in-WSL service on port `8020` can keep running for the game. This copy listens on **`http://127.0.0.1:8000`**.

## Start

Double-click `Start-PocketTTS.bat`.

The browser opens a local studio. First launch downloads model/voice files into `%USERPROFILE%\.cache\huggingface` if they are not already there. Later launches can work offline.

Stop with `Stop-PocketTTS.bat`.

## What you get

- CPU only (no CUDA)
- Local web studio at `/`
- JSON API: `POST /tts_to_audio` with `{"text":"...","speaker_wav":"alba"}`
- Form API: `POST /tts`
- Health: `GET /health`
- Voice list: `GET /voices`
- Optional WAV clone upload: `POST /upload_sample`
- SkyrimNet live clone: `POST /create_and_store_latents` (saves `speakers\<speaker>.wav` and encodes it)
- Missing or replaced WAVs are re-read on the next TTS request; a deleted clone is not stuck on `alba` forever

Local clones live in `speakers\`. Those recordings stay on this machine and are not in the git repo.

Int8 quantization is on by default (about 1.27× faster on this CPU, same voices). `/health` reports `quantize` and `generating`. The server speaks one line at a time. A request whose text is `ping` returns silence. SkyrimNet `temperature` is used when it is between 0.1 and 1.5. `speed`, `top_p`, `top_k`, and `accent` are ignored.

## If speech sounds wrong

On this PC, commit `566c043` is the server that was already working in game, before int8. A clone from GitHub does not include that history. To keep this code and use float32 instead, stop the server and run:

```bat
venv\Scripts\python.exe standalone_app.py --host 127.0.0.1 --port 8000 --device cpu --threads 4 --no-quantize
```

The start bat uses the int8 default.

## Licenses

Pocket TTS code is MIT, copyright Kyutai. See `LICENSE`. Weights download from Hugging Face under CC-BY-4.0 (`kyutai/pocket-tts`). The voice-cloning weights ask you to confirm you will not clone someone without consent. Built-in voice names follow the licenses on https://huggingface.co/kyutai/tts-voices. Do not publish the files in `speakers\`.

## Curl example

```bat
curl -X POST http://127.0.0.1:8000/tts_to_audio ^
  -H "Content-Type: application/json" ^
  -d "{\"text\":\"Hello from the standalone server.\",\"speaker_wav\":\"alba\"}" ^
  --output speech.wav
```
