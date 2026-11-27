"""Tests of the reader's API (API.md) with a stand-in for Pocket TTS: no weights, no download.

    pytest pocket/test_app.py     (with fastapi, httpx, numpy, python-multipart, uvicorn and torch; ffmpeg for the clips)
"""

import hashlib
import io
import json
import os
import shutil
import struct
import wave

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

os.environ["POCKET_LOAD"] = "0"  # (no model at startup: the fixture loads the stand-in)
import app as server  # noqa: E402

RATE = 24000


def fake_state(tag: float, frames: int = 5) -> dict:
    """A voice state shaped as Pocket's: per attention layer, a cache, an offset and a pad."""
    return {f"transformer.layers.{i}.self_attn": {
        "cache": torch.full((2, 1, frames, 2, 4), tag + i, dtype=torch.float32),
        "offset": torch.tensor([frames], dtype=torch.long),
        "pad": torch.zeros(1, dtype=torch.long)} for i in range(2)}


class FakeModel:
    """Pocket's TTSModel as the server uses it: get_state_for_audio_prompt(), generate_audio(), sample_rate,
    has_voice_cloning, device."""

    sample_rate = RATE
    device = "cpu"

    def __init__(self, name, cloning, log):
        self.name, self.has_voice_cloning, self.log = name, cloning, log

    def get_state_for_audio_prompt(self, x):
        if isinstance(x, str):
            if x not in server.CATALOG:
                raise ValueError(f"not a catalog voice: {x}")
            self.log["catalog"].append((x, self.name))
            return self.named(fake_state(100.0), x)
        assert self.has_voice_cloning, "the server must not clone without the cloning weights"
        assert isinstance(x, torch.Tensor) and x.ndim == 2 and x.shape[0] == 1 and x.dtype == torch.float32
        self.log["cloned"].append(self.name)
        return self.named(fake_state(float(len(self.log["cloned"]))), f"clip{len(self.log['cloned'])}")

    def named(self, state, speaker):
        self.log["names"][id(state)] = (state, speaker)  # (the state kept too, so its id isn't reused)
        return state

    def generate_audio(self, state, text):
        if "FAILME" in text:
            raise ValueError("text too long")
        speaker = self.log["names"][id(state)][1] if id(state) in self.log["names"] else f"exported:{state['transformer.layers.0.self_attn']['cache'].flatten()[0].item():g}"
        self.log["generated"].append({"text": text, "model": self.name, "voice": speaker, "seed": torch.initial_seed()})
        n = int(RATE * 0.3 * len(text.split()))
        return 0.25 * torch.sin(torch.arange(n) * 0.05)


class Loader:
    def __init__(self, cloning=True):
        self.cloning, self.loaded = cloning, []
        self.log = {"cloned": [], "catalog": [], "generated": [], "names": {}}

    def __call__(self, name):
        if name == "no_such_model":
            raise FileNotFoundError(name)
        self.loaded.append(name)
        return FakeModel(name, self.cloning, self.log)


def start(c, loader):
    """What the startup thread does, synchronously."""
    st = server.app.state
    name = server.MODELS[server.DEFAULT_LANGUAGE]
    st.models[name] = loader(name)
    st.cloning, st.ready = loader.cloning, True


@pytest.fixture
def loader():
    return Loader()


@pytest.fixture
def client(loader, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "VOICES", tmp_path)
    server.app.state.loader = loader
    with TestClient(server.app) as c:
        start(c, loader)
        yield c
    server.app.state.loader = None


def clip_wav(seconds=2.0, rate=16000, freq=0.03):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(8000 * np.sin(i * freq))) for i in range(int(seconds * rate))))
    return buf.getvalue()


needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def test_health_lists_pockets_languages_no_instructions_and_cloning(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "sample_rate": RATE, "languages": ["de", "en", "es", "fr", "it", "nl", "pt"],
                        "instructions": False, "engine": "pocket", "cloning": True}


def test_health_says_loading_until_the_model_is_there():
    server.app.state.loader = Loader()
    try:
        with TestClient(server.app) as c:
            r = c.get("/health")
            assert r.status_code == 503 and r.json() == {"status": "loading"}
            r = c.post("/v1/audio/speech", data={"text": "Hi.", "speaker_id": "alba"})
            assert r.status_code == 503 and "still loading" in r.json()["detail"]
            server.app.state.error = "OSError: no weights"
            r = c.get("/health")
            assert r.status_code == 503 and r.json() == {"status": "error", "detail": "OSError: no weights"}
    finally:
        server.app.state.loader = None


def test_a_catalog_voice_speaks_as_16_bit_pcm(client, loader):
    r = client.post("/v1/audio/speech", data={"text": "It was a bright cold day.", "speaker_id": "alba",
                                              "language": "en-GB", "seed": "7"})
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/pcm" and r.headers["cache-control"] == "no-store"
    assert r.headers["x-sample-rate"] == str(RATE) and r.headers["x-sample-format"] == "s16le"
    samples = np.frombuffer(r.content, dtype="<i2")
    assert samples.size == int(RATE * 0.3 * 6) and np.abs(samples).max() > 7000
    assert loader.log["generated"][-1] == {"text": "It was a bright cold day.", "model": "english_2026-04",
                                           "voice": "alba", "seed": 7}
    client.post("/v1/audio/speech", data={"text": "Again.", "speaker_id": "alba"})
    assert loader.log["generated"][-1]["seed"] == 42 and loader.log["catalog"] == [("alba", "english_2026-04")]


def test_each_language_has_its_model_and_only_max_models_are_kept(client, loader, monkeypatch):
    monkeypatch.setattr(server, "MAX_MODELS", 2)
    for lang in ("de-AT", "fr", "en"):
        assert client.post("/v1/audio/speech", data={"text": "Hi.", "speaker_id": "juergen", "language": lang}).status_code == 200
    assert [g["model"] for g in loader.log["generated"]] == ["german", "french", "english_2026-04"]
    assert list(server.app.state.models) == ["french", "english_2026-04"]
    assert loader.loaded == ["english_2026-04", "german", "french", "english_2026-04"]
    assert all(k[1] != "german" for k in server.app.state.voices)  # (its voices went with it)


@needs_ffmpeg
def test_a_clip_is_made_into_a_voice_once_per_model_and_needs_no_transcript(client, loader):
    clip = clip_wav()
    for text in ("First paragraph.", "Second paragraph."):
        r = client.post("/v1/audio/speech", data={"text": text, "language": "fr-CA"},
                        files={"ref_audio": ("me.wav", clip, "audio/wav")})
        assert r.status_code == 200, r.text
    assert loader.log["cloned"] == ["french"]
    # A transcript is accepted and changes nothing; another language is another model, so another state.
    client.post("/v1/audio/speech", data={"text": "Third.", "ref_text": "Words.", "language": "fr"},
                files={"ref_audio": ("me.wav", clip, "audio/wav")})
    client.post("/v1/audio/speech", data={"text": "Fourth.", "language": "de"}, files={"ref_audio": ("me.wav", clip, "audio/wav")})
    assert loader.log["cloned"] == ["french", "german"]
    assert [g["voice"] for g in loader.log["generated"]] == ["clip1", "clip1", "clip1", "clip2"]


@needs_ffmpeg
def test_the_clip_cache_keeps_the_most_recent(client, loader, monkeypatch):
    monkeypatch.setattr(server, "VOICE_CACHE", 2)
    clips = [clip_wav(1.0, freq=f) for f in (0.01, 0.02, 0.03)]
    for c in clips + clips[2:]:
        client.post("/v1/audio/speech", data={"text": "Hi."}, files={"ref_audio": ("c.wav", c, "audio/wav")})
    assert len(loader.log["cloned"]) == 3 and len(server.app.state.voices) == 2
    client.post("/v1/audio/speech", data={"text": "Hi."}, files={"ref_audio": ("c.wav", clips[0], "audio/wav")})
    assert len(loader.log["cloned"]) == 4  # (the oldest had gone)


@needs_ffmpeg
def test_a_clip_that_isnt_audio_is_refused(client):
    r = client.post("/v1/audio/speech", data={"text": "Hello."}, files={"ref_audio": ("me.wav", b"not audio at all", "audio/wav")})
    assert r.status_code == 400 and "couldn't be read" in r.json()["detail"]
    r = client.post("/v1/audio/speech", data={"text": "Hello."}, files={"ref_audio": ("me.wav", b"", "audio/wav")})
    assert r.status_code == 400 and r.json()["detail"] == "Reference audio is empty."


def test_an_instruction_alone_is_refused_and_ignored_with_a_voice(client):
    r = client.post("/v1/audio/speech", data={"text": "Hello.", "instruction": "A warm voice."})
    assert r.status_code == 400 and "instruction" in r.json()["detail"]
    r = client.post("/v1/audio/speech", data={"text": "Hello."})
    assert r.status_code == 400 and "speaker_id" in r.json()["detail"]
    r = client.post("/v1/audio/speech", data={"text": "Hello.", "instruction": "A warm voice.", "speaker_id": "eve"})
    assert r.status_code == 200


@pytest.mark.parametrize("lang,model", [("en", "english_2026-04"), ("en-US", "english_2026-04"), ("pt-BR", "portuguese"),
                                        ("de_AT", "german"), ("NL", "dutch"), ("es-419", "spanish"), ("", "english_2026-04")])
def test_book_languages_are_read_by_their_primary_subtag(client, loader, lang, model):
    r = client.post("/v1/audio/speech", data={"text": "Hi.", "speaker_id": "lola", "language": lang})
    assert r.status_code == 200
    assert loader.log["generated"][-1]["model"] == model


def test_a_language_pocket_doesnt_speak_is_refused(client):
    r = client.post("/v1/audio/speech", data={"text": "你好。", "speaker_id": "alba", "language": "zh-Hans"})
    assert r.status_code == 400 and "isn't one Pocket TTS speaks" in r.json()["detail"]


@pytest.mark.parametrize("bad", ["0", "-1", "nan", "inf"])
def test_cfg_scale_must_be_positive(client, bad):
    r = client.post("/v1/audio/speech", data={"text": "Hi.", "speaker_id": "alba", "cfg_scale": bad})
    assert r.status_code == 400


def test_empty_text_unknown_voice_and_model_refusals(client):
    assert client.post("/v1/audio/speech", data={"text": "  ", "speaker_id": "alba"}).status_code == 400
    r = client.post("/v1/audio/speech", data={"text": "Hi.", "speaker_id": "nobody"})
    assert r.status_code == 400 and "unknown catalog voice 'nobody'" in r.json()["detail"]
    r = client.post("/v1/audio/speech", data={"text": "FAILME now.", "speaker_id": "alba"})
    assert r.status_code == 400 and r.json()["detail"] == "text too long"
    assert client.post("/v1/audio/speech", data={"speaker_id": "alba"}).status_code == 422


def test_the_catalog_is_described_english_first(client):
    voices = client.get("/v1/builtin-voices").json()["voices"]
    assert len(voices) == 27
    assert [v["id"] for v in voices[:3]] == ["alba", "anna", "azelma"]
    assert [v["language"] for v in voices[-6:]] == ["de", "es", "fr", "it", "nl", "pt"]
    assert {"id": "bill_boerst", "name": "Bill Boerst", "language": "en", "preview": True} in voices


def test_a_catalog_voices_preview_is_a_wav_in_its_language_made_once(client, loader):
    r = client.get("/v1/builtin-voices/giovanni/preview")
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content[:4] == b"RIFF"
    client.get("/v1/builtin-voices/giovanni/preview")
    assert len(loader.log["generated"]) == 1
    assert loader.log["generated"][0]["model"] == "italian" and loader.log["generated"][0]["text"].startswith("Ciao")
    assert client.get("/v1/builtin-voices/nobody/preview").status_code == 404
    assert client.get("/v1/builtin-voices/..%2Fx/preview").status_code == 404


# ---------- PTVB1 ----------

def test_ptvb_round_trip_gives_the_same_tensors():
    voices = {"anna": fake_state(1.5, frames=7), "Zoë": fake_state(-2.0, frames=3)}
    data = server.pack_ptvb(voices)
    assert data[:5] == b"PTVB1" and struct.unpack_from("<I", data, 5)[0] == 2
    back = server.parse_ptvb(data)
    assert list(back) == ["anna", "Zoë"]
    for name, state in voices.items():
        assert set(back[name]) == set(state)
        for module, d in state.items():
            assert set(back[name][module]) == {"cache", "offset"}  # (pad isn't written: the browser has none)
            for key in ("cache", "offset"):
                a = back[name][module][key]
                assert a.dtype == d[key].numpy().dtype and np.array_equal(a, d[key].numpy())
    restored = server.state_from_arrays(back["anna"], "cpu")
    assert torch.equal(restored["transformer.layers.1.self_attn"]["cache"], voices["anna"]["transformer.layers.1.self_attn"]["cache"])
    assert torch.equal(restored["transformer.layers.1.self_attn"]["pad"], torch.zeros(1, dtype=torch.long))


def test_ptvb_layout_is_the_browsers():
    data = server.pack_ptvb({"v": {"m": {"offset": torch.tensor([9], dtype=torch.long)}}})
    assert data == (b"PTVB1" + struct.pack("<I", 1) + struct.pack("<H", 1) + b"v" + struct.pack("<H", 1)
                    + struct.pack("<H", 8) + b"m/offset" + bytes([1, 1]) + struct.pack("<I", 1) + struct.pack("<I", 8)
                    + struct.pack("<q", 9))
    with pytest.raises(ValueError):
        server.parse_ptvb(data[:-3])
    with pytest.raises(ValueError):
        server.parse_ptvb(b"PTVB2" + data[5:])


def test_a_catalog_voice_exports_as_one_ptvb_record(client, loader):
    r = client.post("/v1/voice-export", data={"speaker_id": "anna", "model": "german", "name": "anna-de"})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/octet-stream" and r.headers["x-pocket-model"] == "german"
    records = server.parse_ptvb(r.content)
    assert list(records) == ["anna-de"] and len(records["anna-de"]) == 2
    assert loader.log["catalog"] == [("anna", "german")]
    # Without a model, the language's.
    r = client.post("/v1/voice-export", data={"speaker_id": "anna", "language": "es"})
    assert r.headers["x-pocket-model"] == "spanish" and list(server.parse_ptvb(r.content)) == ["voice"]


@needs_ffmpeg
def test_a_clip_exports_with_cloning(client, loader):
    r = client.post("/v1/voice-export", data={"model": "english_2026-04", "name": "me", "ref_text": "ignored"},
                    files={"ref_audio": ("me.wav", clip_wav(), "audio/wav")})
    assert r.status_code == 200 and list(server.parse_ptvb(r.content)) == ["me"]
    assert loader.log["cloned"] == ["english_2026-04"]


def test_export_refusals(client):
    assert client.post("/v1/voice-export", data={"model": "german"}).status_code == 400
    r = client.post("/v1/voice-export", data={"speaker_id": "anna", "model": "../x"})
    assert r.status_code == 400 and "isn't a Pocket model" in r.json()["detail"]
    r = client.post("/v1/voice-export", data={"speaker_id": "anna", "model": "no_such_model"})
    assert r.status_code == 400 and "isn't a Pocket model" in r.json()["detail"]
    assert client.post("/v1/voice-export", data={"speaker_id": "anna", "name": " "}).status_code == 400
    assert client.post("/v1/voice-export", data={"speaker_id": "nobody"}).status_code == 400


# ---------- without voice cloning ----------

@pytest.fixture
def no_cloning(tmp_path, monkeypatch):
    loader = Loader(cloning=False)
    monkeypatch.setattr(server, "VOICES", tmp_path)
    server.app.state.loader = loader
    with TestClient(server.app) as c:
        start(c, loader)
        yield c, loader, tmp_path
    server.app.state.loader = None


def write_voices(folder, voices):
    (folder / "voices.json").write_text(json.dumps({"voices": voices}), "utf-8")


@needs_ffmpeg
def test_without_cloning_a_clip_is_refused_with_how_to_get_it(no_cloning):
    c, loader, _ = no_cloning
    assert c.get("/health").json()["cloning"] is False
    r = c.post("/v1/audio/speech", data={"text": "Hello."}, files={"ref_audio": ("me.wav", clip_wav(), "audio/wav")})
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert "HF_TOKEN" in detail and "huggingface.co/kyutai/pocket-tts" in detail and "english_2026-04" in detail
    r = c.post("/v1/voice-export", data={"model": "german"}, files={"ref_audio": ("me.wav", clip_wav(), "audio/wav")})
    assert r.status_code == 400 and "HF_TOKEN" in r.json()["detail"]
    # Catalog voices still speak.
    assert c.post("/v1/audio/speech", data={"text": "Hello.", "speaker_id": "vera"}).status_code == 200


def test_without_cloning_a_saved_voice_speaks_from_its_exported_state(no_cloning):
    c, loader, folder = no_cloning
    clip = clip_wav()
    (folder / "me.wav").write_bytes(clip)
    (folder / "pocket" / "english_2026-04").mkdir(parents=True)
    (folder / "pocket" / "english_2026-04" / "me.ptvb").write_bytes(server.pack_ptvb({"me": fake_state(7.0)}))
    write_voices(folder, [{"id": "other", "ref_audio": "other.wav", "ref_text": "x"},
                          {"id": "me", "ref_audio": "me.wav", "ref_text": "Words.",
                           "pocket": {"english_2026-04": "pocket/english_2026-04/me.ptvb"}}])
    for text in ("One.", "Two."):
        r = c.post("/v1/audio/speech", data={"text": text, "ref_text": "Words."}, files={"ref_audio": ("me.wav", clip, "audio/wav")})
        assert r.status_code == 200, r.text
    assert [g["voice"] for g in loader.log["generated"]] == ["exported:7", "exported:7"]
    assert loader.log["cloned"] == []
    # It has no state for the German model: refused there.
    r = c.post("/v1/audio/speech", data={"text": "Hallo.", "language": "de"}, files={"ref_audio": ("me.wav", clip, "audio/wav")})
    assert r.status_code == 400 and "german" in r.json()["detail"]


def test_without_cloning_a_voice_made_from_a_catalog_voice_speaks_as_it(no_cloning):
    c, loader, folder = no_cloning
    clip = clip_wav()
    (folder / "narrator.wav").write_bytes(clip)
    write_voices(folder, [{"id": "narrator", "ref_audio": "narrator.wav", "ref_text": "Words.", "pocket_speaker": "anna"}])
    r = c.post("/v1/audio/speech", data={"text": "Hallo.", "language": "de"}, files={"ref_audio": ("n.wav", clip, "audio/wav")})
    assert r.status_code == 200
    assert loader.log["generated"][-1]["voice"] == "anna" and loader.log["generated"][-1]["model"] == "german"


def test_without_cloning_exported_files_outside_the_folder_are_not_read(no_cloning, tmp_path_factory):
    c, loader, folder = no_cloning
    clip = clip_wav()
    outside = tmp_path_factory.mktemp("elsewhere") / "x.ptvb"
    outside.write_bytes(server.pack_ptvb({"me": fake_state(3.0)}))
    (folder / "me.wav").write_bytes(clip)
    write_voices(folder, [{"id": "me", "ref_audio": "me.wav", "ref_text": "w", "pocket": {"english_2026-04": str(outside)}}])
    r = c.post("/v1/audio/speech", data={"text": "Hi."}, files={"ref_audio": ("me.wav", clip, "audio/wav")})
    assert r.status_code == 400
    assert hashlib.sha256(clip).hexdigest()  # (the clip matched; only the file's place stopped it)
