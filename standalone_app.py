"""Standalone Pocket TTS server. CPU-only, no CHIM/DwemerDistro required."""

from __future__ import annotations

import argparse
import os
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

THREAD_COUNT = max(1, int(os.environ.get("POCKETTTS_THREADS", "4")))
os.environ.setdefault("OMP_NUM_THREADS", str(THREAD_COUNT))
os.environ.setdefault("MKL_NUM_THREADS", str(THREAD_COUNT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(THREAD_COUNT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import scipy.io.wavfile  # noqa: E402
import torch  # noqa: E402
from fastapi import BackgroundTasks, FastAPI, File, Form, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from pocket_tts import TTSModel  # noqa: E402
from pocket_tts.utils.utils import _ORIGINS_OF_PREDEFINED_VOICES  # noqa: E402
from voice_management import (  # noqa: E402
    clamp_temperature,
    delete_voice_file,
    is_probe_text,
    make_voice_cache_entry,
    normalize_voice_id,
    speaker_wav_path,
    voice_cache_is_valid,
    voice_path,
    wav_mtime,
)  # noqa: E402

SPEAKER_DIR = ROOT / "speakers"
SPEAKER_DIR.mkdir(exist_ok=True)
STUDIO_PATH = ROOT / "studio.html"
TEMP_DIR = ROOT / "generated"
TEMP_DIR.mkdir(exist_ok=True)

BUILTIN_VOICES = tuple(_ORIGINS_OF_PREDEFINED_VOICES.keys())

app = FastAPI(title="Pocket TTS (standalone)", version="1.0.0")
model: TTSModel | None = None
voice_cache: dict = {}
DEVICE = "cpu"
LANGUAGE: str | None = None
QUANTIZE = True
HOST = "127.0.0.1"
PORT = 8000
speech_lock = threading.Lock()
_status_lock = threading.Lock()
_generating = False


def set_generating(value: bool) -> None:
    global _generating
    with _status_lock:
        _generating = value


def is_generating() -> bool:
    with _status_lock:
        return _generating


def apply_cpu_threads(n: int) -> None:
    torch.set_num_threads(n)
    torch.set_num_interop_threads(max(1, min(2, n)))


def list_local_speakers() -> list[str]:
    return sorted(p.stem for p in SPEAKER_DIR.glob("*.wav"))


def resolve_voice_source(speaker_name: str) -> str:
    clean = os.path.basename(str(speaker_name)).replace(".wav", "").strip() or "alba"
    local = speaker_wav_path(SPEAKER_DIR, clean)
    if local.is_file():
        return str(local)
    if clean in _ORIGINS_OF_PREDEFINED_VOICES:
        return clean
    print(f" [VOICE] No clone for '{clean}', using 'alba' default.")
    return "alba"


def get_voice_state(speaker_name: str):
    clean = os.path.basename(str(speaker_name)).replace(".wav", "").strip() or "alba"
    cached = voice_cache.get(clean)
    if voice_cache_is_valid(cached, SPEAKER_DIR, clean):
        print(f" [TIMING] Voice cache hit for '{clean}'")
        return cached["state"]
    if cached:
        print(f" [VOICE] Cache stale for '{clean}', reloading from disk")
        voice_cache.pop(clean, None)

    assert model is not None
    source = resolve_voice_source(clean)
    start = time.time()
    print(f" [VOICE] Loading: {source}")
    state = model.get_state_for_audio_prompt(source)
    print(f" [TIMING] Voice state generation took {time.time() - start:.3f}s")
    local = speaker_wav_path(SPEAKER_DIR, clean)
    if local.is_file() and os.path.normcase(os.path.abspath(source)) == os.path.normcase(
        os.path.abspath(local)
    ):
        voice_cache[clean] = make_voice_cache_entry(
            state, str(local), wav_mtime(local), fallback=False
        )
    else:
        voice_cache[clean] = make_voice_cache_entry(state, None, None, fallback=True)
    return state


def save_voice_bytes(speaker_name: str, payload: bytes) -> tuple[str, Path, bool]:
    speaker_name = normalize_voice_id(speaker_name)
    save_path = voice_path(SPEAKER_DIR, speaker_name)
    if not payload:
        raise ValueError("Uploaded WAV is empty")
    replaced = save_path.exists()
    temp_path = save_path.parent / f".upload-{uuid.uuid4().hex}.wav"
    try:
        temp_path.write_bytes(payload)
        if temp_path.stat().st_size == 0:
            raise ValueError("Uploaded WAV is empty")
        os.replace(temp_path, save_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    voice_cache.pop(speaker_name, None)
    return speaker_name, save_path, replaced


def parse_voice_upload(form) -> tuple[object, str, str]:
    uploaded_file = None
    speaker_name = None
    filename_stem = None
    language = "en"
    for key in form.keys():
        value = form[key]
        if hasattr(value, "filename"):
            uploaded_file = value
            filename_stem = os.path.basename(value.filename or "").replace(".wav", "")
        elif key in ["speaker_name", "speaker_id", "name", "voice_id"]:
            speaker_name = str(value).replace(".wav", "")
        elif key == "language" and value:
            language = str(value)
    return uploaded_file, speaker_name or filename_stem or "unknown", language


def cleanup(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


class TTSRequest(BaseModel):
    text: str
    speaker_wav: Optional[str] = "alba"
    language: Optional[str] = None
    voice: Optional[str] = None
    temperature: Optional[float] = None
    # SkyrimNet sends these on the XTTS body. Pocket TTS does not use them.
    speed: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    repetition_penalty: Optional[float] = None
    accent: Optional[str] = None
    override: Optional[bool] = None


def reload_model_if_needed(requested_lang: str | None) -> None:
    global model, LANGUAGE, voice_cache
    if not requested_lang or model is None:
        return
    aliases = {
        "en": "english",
        "english": "english",
        "it": "italian",
        "italian": "italian",
        "de": "german",
        "german": "german",
        "es": "spanish",
        "spanish": "spanish",
        "pt": "portuguese",
        "portuguese": "portuguese",
        "fr": "french_24l",
        "french": "french_24l",
    }
    target = aliases.get(requested_lang.lower(), requested_lang)
    current = LANGUAGE or "english"
    if target == current or aliases.get(current, current) == target:
        return
    print(f" [MODEL] Switching language: '{current}' -> '{target}'")
    model = TTSModel.load_model(device=DEVICE, language=target, quantize=QUANTIZE)
    LANGUAGE = target
    voice_cache.clear()


def write_silence_wav(path: Path, sample_rate: int) -> None:
    n = max(1, int(sample_rate * 0.1))
    scipy.io.wavfile.write(str(path), sample_rate, np.zeros(n, dtype=np.int16))


async def synthesize(
    text: str,
    speaker: str,
    background_tasks: BackgroundTasks,
    language: str | None = None,
    temperature: float | None = None,
):
    if not text or not text.strip():
        return JSONResponse(status_code=400, content={"error": "no text"})
    if is_probe_text(text):
        sample_rate = model.sample_rate if model is not None else 24000
        tmp_path = TEMP_DIR / f"gen_{uuid.uuid4().hex}.wav"
        write_silence_wav(tmp_path, sample_rate)
        print(" [TTS] Probe 'ping' — returning silence")
        background_tasks.add_task(cleanup, str(tmp_path))
        return FileResponse(str(tmp_path), media_type="audio/wav", filename="speech.wav")

    if speech_lock.locked():
        print(" [TTS] Waiting for the current line to finish")
    speech_lock.acquire()
    set_generating(True)
    pcm_i16 = None
    sample_rate = 24000
    request_start = time.time()
    try:
        reload_model_if_needed(language)
        if model is None:
            return JSONResponse(status_code=503, content={"error": "model not loaded"})
        model.temp = clamp_temperature(temperature)
        print(f"\n>>> [TTS] Generating: [{speaker}] {text[:80]}...")
        state = get_voice_state(speaker)
        audio_start = time.time()
        audio = model.generate_audio(state, text)
        print(f" [TIMING] Audio generation took {time.time() - audio_start:.3f}s")
        pcm = np.clip(audio.detach().cpu().numpy(), -1.0, 1.0)
        pcm_i16 = (pcm * 32767.0).astype(np.int16)
        sample_rate = model.sample_rate
    except Exception as exc:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(exc)})
    finally:
        set_generating(False)
        speech_lock.release()

    tmp_path = TEMP_DIR / f"gen_{uuid.uuid4().hex}.wav"
    scipy.io.wavfile.write(str(tmp_path), sample_rate, pcm_i16)
    print(f" [TIMING] TOTAL request time: {time.time() - request_start:.3f}s")
    background_tasks.add_task(cleanup, str(tmp_path))
    return FileResponse(str(tmp_path), media_type="audio/wav", filename="speech.wav")


@app.get("/", response_class=HTMLResponse)
async def studio():
    return STUDIO_PATH.read_text(encoding="utf-8")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "provider": "pockettts",
        "runtime": "python-standalone",
        "chim_required": False,
        "port": PORT,
        "device": DEVICE,
        "language": LANGUAGE or "english",
        "threads": torch.get_num_threads(),
        "voices": len(list_local_speakers()),
        "quantize": QUANTIZE,
        "generating": is_generating(),
    }


@app.get("/provider_info")
async def provider_info():
    return await health()


@app.get("/voices")
async def voices():
    local = list_local_speakers()
    items = [
        {"voice_id": name, "source": "builtin", "can_delete": False}
        for name in BUILTIN_VOICES
        if name not in local
    ]
    items.extend(
        {"voice_id": name, "source": "local_sample", "can_delete": True} for name in local
    )
    return {"speakers": items, "count": len(items), "builtin": list(BUILTIN_VOICES)}


@app.get("/speakers_list")
async def speakers_list():
    local = list_local_speakers()
    return local if local else list(BUILTIN_VOICES[:3])


@app.get("/speakers_list_extended")
async def speakers_list_extended():
    data = await voices()
    return {"speakers": data["speakers"], "count": data["count"]}


@app.post("/set_tts_settings")
async def set_tts_settings():
    return {"status": "success"}


@app.post("/upload_sample")
async def upload_sample(request: Request):
    form = await request.form()
    uploaded_file, speaker_name, _language = parse_voice_upload(form)
    if not uploaded_file:
        return JSONResponse(status_code=400, content={"error": "No file detected"})
    try:
        payload = await uploaded_file.read()
        speaker_name, _save_path, replaced = save_voice_bytes(speaker_name, payload)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    return {"status": "success", "speaker": speaker_name, "replaced": replaced}


@app.post("/create_and_store_latents")
@app.post("/create_and_store_latents/")
async def create_and_store_latents(request: Request):
    form = await request.form()
    uploaded_file, speaker_name, language = parse_voice_upload(form)
    if not uploaded_file:
        return JSONResponse(status_code=400, content={"error": "No file detected"})
    try:
        payload = await uploaded_file.read()
        speaker_name, save_path, replaced = save_voice_bytes(speaker_name, payload)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    if model is None:
        return JSONResponse(status_code=503, content={"error": "model not loaded"})
    reload_model_if_needed(language)
    get_voice_state(speaker_name)
    print(f" [SUCCESS] Stored latents for '{speaker_name}' from {save_path.name} (replaced={replaced})")
    return {
        "message": f"Latents created and stored for speaker '{speaker_name}' in language '{language}'",
        "speaker_name": speaker_name,
        "language": language,
        "status": "success",
        "replaced": replaced,
    }


@app.post("/tts")
async def tts_form(
    background_tasks: BackgroundTasks,
    text: str = Form(...),
    voice: str = Form("alba"),
    language: Optional[str] = Form(None),
    voice_wav: Optional[UploadFile] = File(None),
):
    speaker = voice or "alba"
    if voice_wav is not None and voice_wav.filename:
        try:
            speaker = normalize_voice_id(Path(voice_wav.filename).stem)
        except ValueError:
            speaker = f"upload_{uuid.uuid4().hex[:8]}"
        dest = SPEAKER_DIR / f"{speaker}.wav"
        dest.write_bytes(await voice_wav.read())
        voice_cache.pop(speaker, None)
    return await synthesize(text, speaker, background_tasks, language, None)


@app.post("/tts_to_audio")
@app.post("/tts_to_audio/")
async def tts_to_audio_json(body: TTSRequest, background_tasks: BackgroundTasks):
    speaker = body.voice or body.speaker_wav or "alba"
    return await synthesize(body.text, speaker, background_tasks, body.language, body.temperature)


@app.post("/tts_to_audio_form")
async def tts_to_audio_form(
    background_tasks: BackgroundTasks,
    text: str = Form(...),
    speaker_wav: str = Form("alba"),
    language: Optional[str] = Form(None),
):
    return await synthesize(text, speaker_wav, background_tasks, language)


@app.delete("/voices/{voice_id}")
async def delete_voice(voice_id: str):
    try:
        normalized = normalize_voice_id(voice_id)
        removed = delete_voice_file(SPEAKER_DIR, normalized)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    if removed is None:
        return JSONResponse(
            status_code=404, content={"error": f"Uploaded voice '{normalized}' was not found"}
        )
    voice_cache.pop(normalized, None)
    return {"status": "deleted", "voice_id": normalized, "removed": [removed.name]}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone Pocket TTS (CPU, no CHIM)")
    parser.add_argument("--host", default=os.environ.get("POCKETTTS_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("POCKETTTS_PORT", "8000")))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--language", default=os.environ.get("POCKETTTS_LANGUAGE"))
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Accepted for old start commands. Int8 is already the default.",
    )
    parser.add_argument(
        "--no-quantize",
        action="store_true",
        help="Keep float32, matching the server before the int8 default.",
    )
    parser.add_argument("--threads", type=int, default=THREAD_COUNT)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Refuse Hugging Face downloads (use only local cache)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    DEVICE = args.device
    HOST = args.host
    PORT = args.port
    LANGUAGE = args.language
    QUANTIZE = not args.no_quantize
    apply_cpu_threads(args.threads)

    print()
    print("=" * 60)
    print(" POCKET TTS  —  standalone (not CHIM)")
    print("=" * 60)
    print(f" Device  : {DEVICE} ({torch.get_num_threads()} torch threads)")
    print(f" Language: {LANGUAGE or 'english (default)'}")
    print(f" Quantize: {QUANTIZE}")
    print(f" Voices  : {len(list_local_speakers())} local samples + {len(BUILTIN_VOICES)} builtin")
    print(f" Studio  : http://{HOST}:{PORT}/")
    print()

    model = TTSModel.load_model(device=DEVICE, language=LANGUAGE, quantize=QUANTIZE)
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
