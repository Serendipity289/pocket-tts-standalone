import re
from pathlib import Path

VOICE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def normalize_voice_id(value: str) -> str:
    voice_id = str(value or "").strip()
    if voice_id.lower().endswith(".wav"):
        voice_id = voice_id[:-4]
    if "/" in voice_id or "\\" in voice_id or not VOICE_ID_PATTERN.fullmatch(voice_id):
        raise ValueError("Voice ID must use only letters, numbers, dot, dash, or underscore.")
    return voice_id


def voice_path(speaker_dir: str | Path, voice_id: str) -> Path:
    return Path(speaker_dir) / f"{normalize_voice_id(voice_id)}.wav"


def speaker_wav_path(speaker_dir: str | Path, speaker_name: str) -> Path:
    clean = Path(str(speaker_name)).name.replace(".wav", "").strip() or "alba"
    return Path(speaker_dir) / f"{clean}.wav"


def wav_mtime(path: Path) -> float | None:
    try:
        if path.is_file():
            return path.stat().st_mtime
    except OSError:
        return None
    return None


def make_voice_cache_entry(
    state, path: str | None, mtime: float | None, fallback: bool
) -> dict:
    return {"state": state, "path": path, "mtime": mtime, "fallback": fallback}


def voice_cache_is_valid(entry: dict | None, speaker_dir: str | Path, speaker_name: str) -> bool:
    """Return True if the cached clone still matches the file on disk.

    Fallback entries (alba/builtin stand-ins) stay valid only while the local
    WAV is still missing, so a restored file is picked up on the next request.
    """
    if not entry:
        return False
    local = speaker_wav_path(speaker_dir, speaker_name)
    current_mtime = wav_mtime(local)
    if entry.get("fallback"):
        return current_mtime is None
    stored = entry.get("path")
    if not stored:
        return False
    stored_path = Path(stored)
    if not stored_path.is_file():
        return False
    return wav_mtime(stored_path) == entry.get("mtime")


def is_probe_text(text: str) -> bool:
    """True for the XTTS health probe. That text must not be spoken."""
    return str(text or "").strip().lower() == "ping"


def clamp_temperature(value, default: float = 0.7) -> float:
    """Map a SkyrimNet temperature onto the range this model accepts."""
    if value is None or value == "":
        return default
    try:
        temp = float(value)
    except (TypeError, ValueError):
        return default
    if temp < 0.1:
        return 0.1
    if temp > 1.5:
        return 1.5
    return temp


def delete_voice_file(speaker_dir: str | Path, voice_id: str) -> Path | None:
    path = voice_path(speaker_dir, voice_id)
    if not path.is_file():
        return None
    path.unlink()
    return path
