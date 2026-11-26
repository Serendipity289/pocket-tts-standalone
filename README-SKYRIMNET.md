# SkyrimNet + standalone Pocket TTS

SkyrimNet uses this Pocket TTS server as its **XTTS** backend. TTS runs in a separate Python process on CPU (port 8000), so Skyrim is not doing the synthesis.

In-process PocketTTS is still installed. Switch the engine back to PocketTTS in the SkyrimNet UI if a line is silent.

CHIM / WSL on port 8020 is not used.

## Before you play

1. Double-click `Start-PocketTTS.bat`.
2. Wait until the studio page opens at http://127.0.0.1:8000/ (first launch can take a minute while models load).
3. Launch Skyrim as usual.

If the bat says "Already running on port 8000", you are fine.

## After you play

Double-click `Stop-PocketTTS.bat`.

## If NPCs are silent

- Start the bat **before** the game. If 8000 is down, XTTS has nowhere to send audio.
- In SkyrimNet: TTS engine = **XTTS**, URL = `http://127.0.0.1:8000`.
- Unknown voice types fall back to `alba` until a matching WAV exists in `speakers\`.
- SkyrimNet live cloning (`enable_live_cloning`) POSTs `/create_and_store_latents` with a WAV it already extracted from the NPC's FUZ. This server saves that file as `speakers\<speaker>.wav` and encodes it. You do not need to unpack BSAs for a new NPC.
- If a clone WAV is deleted or replaced, the next TTS line re-reads `speakers\`. Restoring the file brings the voice back without restarting the server. Restart Skyrim (or speak the NPC again) so live cloning can re-upload if the file is still missing.

## Rollback (in-process PocketTTS)

In the SkyrimNet UI, set TTS engine back to **PocketTTS**. No need to stop the 8000 server first.

## Files

| What | Where |
|---|---|
| Start / stop | `Start-PocketTTS.bat` / `Stop-PocketTTS.bat` |
| Voice clones | `speakers\*.wav` |
| SkyrimNet engine | `SkyrimNet.yaml` → `tts.engine: xtts` |
| SkyrimNet URL | `XTTS.yaml` → `http://127.0.0.1:8000` |
