"""The EPUB reader's voice-server API (API.md) with Pocket TTS (Kyutai).

The reader and the voice studio speak the same API as epub-reader-tts-server's Breeze server: a multipart
POST /v1/audio/speech that streams 16-bit PCM back, and GET /health. This serves it with Pocket TTS
(kyutai-labs/pocket-tts, through its Python package), in this process, on the CPU:

  GET  /health               {"status": "ok", "sample_rate": 24000, "languages": [...], "instructions": false,
                             "engine": "pocket", "cloning": true/false} once the default language's model is
                             loaded; 503 {"status": "loading"} until then
  POST /v1/audio/speech      text, ref_audio (a clip of the voice; ref_text is accepted and not needed), seed,
                             language (the book's, e.g. "en-GB"), speaker_id (a catalog voice, instead of a clip),
                             cfg_scale (accepted; Pocket has no such setting) -> s16le PCM
  GET  /v1/builtin-voices    Pocket's 27 catalog voices (for the studio)
  GET  /v1/builtin-voices/{id}/preview   a short sample in a catalog voice, in its own language (made once)
  POST /v1/voice-export      a voice (a clip or a catalog voice) as a voice state for one model, in the PTVB1
                             format of the reader's in-browser Pocket engine (pocket-tts-js)

Each language has its own model (POCKET_MODEL_<LANG>); a model is loaded the first time a language is asked for,
and at most POCKET_MAX_MODELS are kept (the least recently used goes). A clip is made into a voice state once per
model (keyed by the clip's SHA-256) and spoken with afterwards. Requests run one at a time, in order; one whose
caller has gone while it waited is skipped. `instruction` (Breeze's voice design) has no Pocket equivalent: with a
clip it is ignored, without one it is refused (400).

Voice cloning from a clip needs the gated weights (kyutai/pocket-tts: accept the terms on Hugging Face and set
HF_TOKEN). Without them the catalog voices still work, and so does a saved voice whose clip matches a voice in the
voices folder (VOICES_DIR, read-only) that has an exported state for the model in use (its "pocket" field in
voices.json, written by the studio) or that was made from a catalog voice ("pocket_speaker").

Environment:
  POCKET_MODEL_EN, _DE, _FR, _ES, _IT, _PT, _NL   the model for each language (defaults below; for example
                     POCKET_MODEL_EN=english_2026-10, or a *_24l variant)
  POCKET_MAX_MODELS  models kept loaded at once (default 2)
  POCKET_DEVICE      cpu (default) or cuda
  POCKET_THREADS     PyTorch's CPU threads (default: PyTorch's own choice)
  DEFAULT_LANGUAGE   when a request names none (default en); its model is loaded at startup
  VOICES_DIR         the voices folder, read for exported voice states (default /data/voices)
  HF_HOME            where the weights are kept (the compose file mounts ./models there)
  HF_TOKEN           a Hugging Face token that has accepted kyutai/pocket-tts's terms (for voice cloning)
  POCKET_LOAD        0: don't load a model at startup (the tests)
  POCKET_HOST, POCKET_PORT   default 0.0.0.0, 7860
"""

from __future__ import annotations

import asyncio
import collections
import hashlib
import io
import json
import logging
import math
import os
import re
import struct
import subprocess
import threading
import wave
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse

LANGUAGES = ["de", "en", "es", "fr", "it", "nl", "pt"]  # Pocket's seven, as language subtags
DEFAULT_MODELS = {"en": "english_2026-04", "de": "german", "fr": "french", "es": "spanish", "it": "italian",
                  "pt": "portuguese", "nl": "dutch"}  # (english_2026-04: the model of the browser's English bundle)
MODELS = {lang: os.environ.get(f"POCKET_MODEL_{lang.upper()}") or DEFAULT_MODELS[lang] for lang in LANGUAGES}
MAX_MODELS = max(1, int(os.environ.get("POCKET_MAX_MODELS", "2")))
DEVICE = os.environ.get("POCKET_DEVICE") or "cpu"
THREADS = int(os.environ.get("POCKET_THREADS") or 0)
DEFAULT_LANGUAGE = os.environ.get("DEFAULT_LANGUAGE", "en")
VOICES = Path(os.environ.get("VOICES_DIR", "/data/voices"))
CHUNK = 32768  # bytes of PCM per streamed piece
VOICE_CACHE = 64  # voice states kept in memory
MODEL_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")

# The catalog (kyutai/pocket-tts-without-voice-cloning, CC-BY-4.0): every voice works with every model, and
# needs no token. The language is the voice's own (the one its source clip speaks).
CATALOG = {
    "alba": "en", "anna": "en", "azelma": "en", "bill_boerst": "en", "caro_davy": "en", "charles": "en",
    "cosette": "en", "daan": "nl", "eponine": "en", "estelle": "fr", "eve": "en", "fantine": "en", "george": "en",
    "giovanni": "it", "jane": "en", "javert": "en", "jean": "en", "juergen": "de", "lola": "es", "marius": "en",
    "mary": "en", "michael": "en", "paul": "en", "peter_yearsley": "en", "rafael": "pt", "stuart_bell": "en",
    "vera": "en",
}
PREVIEW_TEXT = {
    "en": "Hello! This is how I sound when I read a book aloud.",
    "de": "Hallo! So klinge ich, wenn ich ein Buch vorlese.",
    "fr": "Bonjour ! Voici comment je sonne quand je lis un livre à voix haute.",
    "es": "¡Hola! Así sueno cuando leo un libro en voz alta.",
    "it": "Ciao! Ecco come suono quando leggo un libro ad alta voce.",
    "pt": "Olá! É assim que eu soo quando leio um livro em voz alta.",
    "nl": "Hallo! Zo klink ik als ik een boek voorlees.",
}
NO_CLONING = ("This voice server (Pocket TTS) can't clone a voice from a clip: voice cloning needs Pocket's gated "
              "weights. Accept the terms at https://huggingface.co/kyutai/pocket-tts and give the server a Hugging "
              "Face token (HF_TOKEN), then restart it. Without them it speaks the catalog voices, and saved voices "
              "that have an exported voice state for {model} (made in the studio).")

log = logging.getLogger("pocket")


# ---------- the PTVB1 format (pocket-tts-js's voices.bin) ----------
# "PTVB1", u32 voice count, then per voice: u16 name length, name (UTF-8), u16 tensor count, and per tensor:
# u16 key length, key ("<module>/cache" or "<module>/offset"), u8 dtype (0 float32, 1 int64), u8 rank,
# u32 per dimension, u32 byte length, the data (little-endian, C order). All integers little-endian.

PTVB_DTYPES = {np.dtype("<f4"): 0, np.dtype("<i8"): 1}
PTVB_CODES = {0: np.dtype("<f4"), 1: np.dtype("<i8")}


def to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):  # a torch tensor
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def pack_ptvb(voices: dict) -> bytes:
    """{name: voice state ({module: {"cache", "offset", "pad"}})} -> PTVB1 bytes. Only cache and offset are
    written: the browser's records have nothing else (pad is always zero for one voice)."""
    parts = [b"PTVB1", struct.pack("<I", len(voices))]
    for name, state in voices.items():
        flat = [(f"{mod}/{key}", to_numpy(v)) for mod, d in state.items() for key, v in d.items() if key in ("cache", "offset")]
        nb = name.encode()
        parts += [struct.pack("<H", len(nb)), nb, struct.pack("<H", len(flat))]
        for key, a in flat:
            a = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
            if a.dtype not in PTVB_DTYPES:
                raise ValueError(f"{key}: dtype {a.dtype} has no PTVB1 code")
            data = a.tobytes()
            kb = key.encode()
            parts += [struct.pack("<H", len(kb)), kb, bytes([PTVB_DTYPES[a.dtype], a.ndim]),
                      struct.pack("<" + "I" * a.ndim, *a.shape), struct.pack("<I", len(data)), data]
    return b"".join(parts)


def parse_ptvb(data: bytes) -> dict:
    """PTVB1 bytes -> {name: {module: {key: numpy array}}}."""
    if data[:5] != b"PTVB1":
        raise ValueError("not a PTVB1 file")
    at = 5

    def take(fmt):
        nonlocal at
        vals = struct.unpack_from(fmt, data, at)
        at += struct.calcsize(fmt)
        return vals

    def raw(n):
        nonlocal at
        if at + n > len(data):
            raise ValueError("the PTVB1 file is cut short")
        at += n
        return data[at - n:at]

    try:
        voices = {}
        for _ in range(take("<I")[0]):
            name = raw(take("<H")[0]).decode()
            state: dict = {}
            for _ in range(take("<H")[0]):
                key = raw(take("<H")[0]).decode()
                code, rank = take("<BB")
                shape = take("<" + "I" * rank) if rank else ()
                body = raw(take("<I")[0])
                if code not in PTVB_CODES:
                    raise ValueError(f"{key}: unknown dtype code {code}")
                module, _, tensor = key.rpartition("/")
                state.setdefault(module, {})[tensor] = np.frombuffer(body, dtype=PTVB_CODES[code]).reshape(shape).copy()
            voices[name] = state
        return voices
    except struct.error:
        raise ValueError("the PTVB1 file is cut short") from None


def state_from_arrays(arrays: dict, device):
    """A parsed PTVB1 record -> a voice state the Python model takes (torch tensors, with pad)."""
    import torch
    state = {}
    for module, d in arrays.items():
        state[module] = {k: torch.from_numpy(v).to(device) for k, v in d.items()}
        if "offset" in state[module] and "pad" not in state[module]:
            state[module]["pad"] = torch.zeros_like(state[module]["offset"])
    return state


# ---------- models ----------

def load_pocket(name: str):
    """One Pocket model (downloaded the first time, into HF_HOME). With a token that has accepted the terms it has
    voice cloning; without, Pocket falls back to the weights without it."""
    import torch
    from pocket_tts import TTSModel
    if THREADS:
        torch.set_num_threads(THREADS)
    model = TTSModel.load_model(language=name)
    if DEVICE != "cpu":
        model = model.to(DEVICE)
    return model


def device_of(model):
    return getattr(model, "device", "cpu")


@asynccontextmanager
async def lifespan(app: FastAPI):
    st = app.state
    st.models = collections.OrderedDict()  # model name -> model (least recently used first)
    st.voices = collections.OrderedDict()  # (clip SHA-256 or "speaker:<name>", model name) -> voice state
    st.previews = {}                       # catalog voice -> WAV bytes
    st.work = asyncio.Lock()               # one generation (or model load) at a time
    st.error = ""
    st.ready = False                       # the default language's model has loaded once
    st.cloning = False
    if getattr(st, "loader", None) is None:   # (tests put a stand-in there first)
        st.loader = load_pocket
    if os.environ.get("POCKET_LOAD", "1") != "0":
        name = MODELS.get(DEFAULT_LANGUAGE, MODELS["en"])

        def preload():
            try:
                model = st.loader(name)
                st.models[name] = model
                st.cloning = bool(getattr(model, "has_voice_cloning", False))
                st.ready = True
                log.info("Pocket TTS loaded: %s on %s, voice cloning %s", name, device_of(model),
                         "on" if st.cloning else "off (no access to kyutai/pocket-tts: set HF_TOKEN)")
            except Exception as exc:  # shown by /health and in the log
                st.error = f"{type(exc).__name__}: {exc}"
                log.exception("Pocket TTS couldn't be loaded")
        threading.Thread(target=preload, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan)


def pocket_language(given: str | None) -> str:
    """The language subtag of a book language such as "en-GB", "pt-BR" or "fr"."""
    if not given or not given.strip():
        return DEFAULT_LANGUAGE
    code = re.split(r"[-_]", given.strip().lower())[0]
    if code not in LANGUAGES:
        raise HTTPException(400, f"Language '{given}' isn't one Pocket TTS speaks (it speaks {', '.join(LANGUAGES)}).")
    return code


def ready(request: Request) -> None:
    st = request.app.state
    if not st.ready:
        raise HTTPException(503, f"Pocket TTS couldn't be loaded: {st.error}" if st.error else "Pocket TTS is still loading.")


async def get_model(request: Request, name: str):
    """The model called name, loaded if it isn't (the caller holds st.work)."""
    st = request.app.state
    if name in st.models:
        st.models.move_to_end(name)
        return st.models[name]
    while len(st.models) >= MAX_MODELS:
        old, _ = st.models.popitem(last=False)
        for key in [k for k in st.voices if k[1] == old]:
            del st.voices[key]
        log.info("Unloaded %s (POCKET_MAX_MODELS=%d)", old, MAX_MODELS)
    try:
        model = await asyncio.to_thread(st.loader, name)
    except Exception as exc:
        log.exception("Model %s couldn't be loaded", name)
        if isinstance(exc, FileNotFoundError):  # (no such config: a name that isn't a Pocket model)
            raise HTTPException(400, f"'{name}' isn't a Pocket model (for example english_2026-04, german).") from None
        raise HTTPException(503, f"The model '{name}' couldn't be loaded: {type(exc).__name__}: {exc}") from None
    st.models[name] = model
    log.info("Loaded %s", name)
    return model


@app.get("/health")
async def health(request: Request):
    st = request.app.state
    if not st.ready:
        return JSONResponse({"status": "error", "detail": st.error} if st.error else {"status": "loading"}, status_code=503)
    return {"status": "ok", "sample_rate": 24000, "languages": LANGUAGES, "instructions": False, "engine": "pocket",
            "cloning": st.cloning}


def decode_clip(clip: bytes, rate: int) -> np.ndarray:
    """Any recording ffmpeg reads -> mono float32 samples at rate."""
    try:
        out = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(rate), "-f", "f32le", "pipe:1"],
                             input=clip, capture_output=True, timeout=120, check=True).stdout
    except subprocess.CalledProcessError as exc:
        raise HTTPException(400, f"The reference clip couldn't be read: {exc.stderr.decode(errors='replace').strip()[:300]}") from None
    samples = np.frombuffer(out, dtype="<f4")
    if not samples.size:
        raise HTTPException(400, "The reference clip has no audio.")
    return samples


def inside(folder: Path, name) -> Path | None:
    """folder/name, only if it stays inside folder."""
    if not isinstance(name, str) or not name:
        return None
    try:
        path = (folder / name).resolve()
        return path if path.is_relative_to(folder.resolve()) and path.is_file() else None
    except (OSError, ValueError):
        return None


def saved_voice_state(sha: str, model_name: str, model):
    """Without cloning: the state of a voice in the voices folder whose clip is this one (by SHA-256), from its
    exported state for this model, or from the catalog voice it was made from. None if there is none."""
    try:
        voices = json.loads((VOICES / "voices.json").read_text("utf-8")).get("voices", [])
    except (OSError, ValueError, AttributeError):
        return None
    speaker = None
    for v in voices if isinstance(voices, list) else []:
        clip = inside(VOICES, v.get("ref_audio")) if isinstance(v, dict) else None
        if not clip or hashlib.sha256(clip.read_bytes()).hexdigest() != sha:
            continue
        exported = inside(VOICES, (v.get("pocket") or {}).get(model_name)) if isinstance(v.get("pocket"), dict) else None
        if exported:
            try:
                records = parse_ptvb(exported.read_bytes())
                if records:
                    log.info("Voice %s: from its exported state %s", v.get("id"), exported.name)
                    return state_from_arrays(records.get(v.get("id")) or next(iter(records.values())), device_of(model))
            except ValueError as exc:
                log.warning("Voice %s: %s couldn't be read: %s", v.get("id"), exported, exc)
        if v.get("pocket_speaker") in CATALOG:
            speaker = v["pocket_speaker"]
    if speaker:
        log.info("Clip %s…: from the catalog voice %s", sha[:12], speaker)
        return model.get_state_for_audio_prompt(speaker)
    return None


async def clip_voice(request: Request, model, model_name: str, clip: bytes):
    """The voice state of a clip for a model (made the first time it is seen; the caller holds st.work)."""
    st = request.app.state
    sha = hashlib.sha256(clip).hexdigest()
    key = (sha, model_name)
    if key in st.voices:
        st.voices.move_to_end(key)
        return st.voices[key]
    if getattr(model, "has_voice_cloning", False):
        samples = await asyncio.to_thread(decode_clip, clip, model.sample_rate)

        def make():
            import torch
            return model.get_state_for_audio_prompt(torch.from_numpy(samples.copy())[None].to(device_of(model)))
        try:
            state = await asyncio.to_thread(make)
        except ValueError as exc:
            raise HTTPException(400, f"Pocket TTS couldn't use the reference clip: {exc}") from None
    else:
        state = await asyncio.to_thread(saved_voice_state, sha, model_name, model)
        if state is None:
            raise HTTPException(400, NO_CLONING.format(model=model_name))
    st.voices[key] = state
    while len(st.voices) > VOICE_CACHE:
        st.voices.popitem(last=False)
    return state


async def catalog_voice(request: Request, model, model_name: str, name: str):
    st = request.app.state
    if name not in CATALOG:
        raise HTTPException(400, f"unknown catalog voice '{name}' (the catalog: {', '.join(sorted(CATALOG))})")
    key = (f"speaker:{name}", model_name)
    if key not in st.voices:
        try:
            st.voices[key] = await asyncio.to_thread(model.get_state_for_audio_prompt, name)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        while len(st.voices) > VOICE_CACHE:
            st.voices.popitem(last=False)
    st.voices.move_to_end(key)
    return st.voices[key]


def generate(model, state, text: str, seed: int) -> np.ndarray:
    import torch
    torch.manual_seed(seed % 2**31)  # (Pocket samples with torch's generator: seeded, a take is repeatable)
    return to_numpy(model.generate_audio(state, text)).astype(np.float32).reshape(-1)


def to_s16(audio: np.ndarray) -> bytes:
    a = np.nan_to_num(np.asarray(audio, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
    return np.rint(np.clip(a, -1.0, 1.0) * 32767).astype("<i2").tobytes()


async def read_clip(ref_audio: UploadFile | None) -> bytes | None:
    clip = await ref_audio.read() if ref_audio is not None and ref_audio.filename else None
    if clip is not None and not clip:
        raise HTTPException(400, "Reference audio is empty.")
    return clip


@app.post("/v1/audio/speech")
async def speech(request: Request, text: str = Form(...), instruction: str | None = Form(None),
                 cfg_scale: float = Form(1.0), ref_audio: UploadFile | None = File(None),
                 ref_text: str = Form(""), seed: int = Form(42), language: str | None = Form(None),
                 speaker_id: str | None = Form(None)):
    if not math.isfinite(cfg_scale) or cfg_scale <= 0:
        raise HTTPException(400, "cfg_scale must be greater than 0.")
    if not text.strip():
        raise HTTPException(400, "text is empty.")
    clip = await read_clip(ref_audio)
    if clip is None and not speaker_id:
        raise HTTPException(400, "This voice server (Pocket TTS) speaks in the voice of a clip or a catalog voice: "
                                 + ("it can't make a voice from an instruction." if instruction and instruction.strip()
                                    else "give the voice a reference clip (ref_audio) or a speaker_id."))
    lang = pocket_language(language)
    ready(request)
    st = request.app.state
    async with st.work:
        # (A caller that went away while this waited its turn, as the reader does when it jumps: not made.)
        if await request.is_disconnected():
            return Response(status_code=499)
        name = MODELS[lang]
        model = await get_model(request, name)
        state = await clip_voice(request, model, name, clip) if clip is not None else \
            await catalog_voice(request, model, name, speaker_id)
        try:
            audio = await asyncio.to_thread(generate, model, state, text, seed)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
    pcm = to_s16(audio)

    async def body():
        for i in range(0, len(pcm), CHUNK):
            yield pcm[i:i + CHUNK]

    return StreamingResponse(body(), media_type="audio/pcm", headers={
        "X-Sample-Rate": str(model.sample_rate), "X-Sample-Format": "s16le", "Cache-Control": "no-store"})


def describe(name: str) -> dict:
    return {"id": name, "name": " ".join(p.capitalize() for p in name.split("_")), "language": CATALOG[name], "preview": True}


@app.get("/v1/builtin-voices")
async def builtin_voices():
    """The catalog voices: [{"id", "name", "language", "preview"}], English first, then by language and name."""
    out = [describe(n) for n in CATALOG]
    return {"voices": sorted(out, key=lambda v: (v["language"] != "en", v["language"], v["name"]))}


def wav_bytes(audio: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(to_s16(audio))
    return buf.getvalue()


@app.get("/v1/builtin-voices/{voice_id}/preview")
async def builtin_preview(request: Request, voice_id: str):
    if voice_id not in CATALOG:
        raise HTTPException(404, "Not Found")
    ready(request)
    st = request.app.state
    if voice_id not in st.previews:
        lang = CATALOG[voice_id]
        async with st.work:
            if voice_id not in st.previews:
                model = await get_model(request, MODELS[lang])
                state = await catalog_voice(request, model, MODELS[lang], voice_id)
                audio = await asyncio.to_thread(generate, model, state, PREVIEW_TEXT[lang], 42)
                st.previews[voice_id] = wav_bytes(audio, model.sample_rate)
    return Response(st.previews[voice_id], media_type="audio/wav", headers={"Cache-Control": "no-cache"})


@app.post("/v1/voice-export")
async def voice_export(request: Request, ref_audio: UploadFile | None = File(None), ref_text: str = Form(""),
                       speaker_id: str | None = Form(None), model: str | None = Form(None),
                       language: str | None = Form(None), name: str = Form("voice")):
    """A voice as a one-voice PTVB1 file for one model (the browser bundle's), its record called name."""
    clip = await read_clip(ref_audio)
    if clip is None and not speaker_id:
        raise HTTPException(400, "Give the voice as a clip (ref_audio) or a catalog voice (speaker_id).")
    model_name = (model or "").strip() or MODELS[pocket_language(language)]
    if not MODEL_RE.match(model_name):
        raise HTTPException(400, f"'{model_name}' isn't a Pocket model name (for example english_2026-04, german).")
    name = name.strip()
    if not name or len(name.encode()) > 200:
        raise HTTPException(400, "name must be 1-200 bytes.")
    ready(request)
    st = request.app.state
    async with st.work:
        if await request.is_disconnected():
            return Response(status_code=499)
        m = await get_model(request, model_name)
        state = await clip_voice(request, m, model_name, clip) if clip is not None else \
            await catalog_voice(request, m, model_name, speaker_id)
        data = await asyncio.to_thread(pack_ptvb, {name: state})
    filename = re.sub(r"[^A-Za-z0-9_.-]", "_", name) + ".ptvb"
    return Response(data, media_type="application/octet-stream", headers={
        "X-Pocket-Model": model_name, "Cache-Control": "no-store", "Content-Disposition": f'attachment; filename="{filename}"'})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    uvicorn.run(app, host=os.environ.get("POCKET_HOST", "0.0.0.0"), port=int(os.environ.get("POCKET_PORT", "7860")))
