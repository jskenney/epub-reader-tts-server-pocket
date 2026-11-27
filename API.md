# API

Every HTTP endpoint the services in `docker-compose.yml` offer: what each request takes, what comes back, and the
errors. The reader-facing API is the same as [epub-reader-tts-server](https://github.com/jskenney/epub-reader-tts-server)'s
(Breeze TTS 2), so the reader, the proxy configuration and the voices folder work with either; the differences are
listed under [Differences from the other servers](#differences-from-the-other-servers).

| Service | Port | Site path (through the proxy) | Endpoints | Used by |
|---|---|---|---|---|
| `pocket` | 7860 | `/tts/` | [`GET /health`](#get-health), [`POST /v1/audio/speech`](#post-v1audiospeech), [`GET /v1/builtin-voices`](#get-v1builtin-voices), [`POST /v1/voice-export`](#post-v1voice-export) | the reader, the studio, `make-voice.sh` |
| `studio` | 7861 | `/tts-voices/` → `/voices/`, `/tts-studio/` → `/` | [`GET /voices/voices.json`](#get-voicesvoicesjson), [`GET /voices/<clip>`](#get-voicesclip), [`GET /voices/pocket/<model>/<id>.ptvb`](#get-voicespocketmodelidptvb), [`GET /health`](#get-health-1), the studio UI | the reader (voices), you (UI) |
| `asr` | 7862 (not published) | none | [`GET /health`](#get-health-2), [`POST /transcribe`](#post-transcribe) | the studio only |

Paths below are as the service sees them. Through the proxy, prefix the site path: the reader asks for
`https://<site>/tts/v1/audio/speech`, which the proxy sends to `http://tts-host:7860/v1/audio/speech`. The services
themselves have no authentication; the proxy's password (see `nginx.conf.example`, `Caddyfile.example`) is what keeps
others off your server. The `pocket` service is a FastAPI app, so it also serves generated docs at `/docs` and
`/openapi.json`.

Times are in seconds. Audio is 24 kHz, 16-bit mono (48,000 bytes per second).

---

## Voice server API (`pocket`, port 7860)

The `pocket` service (`pocket/app.py`) answers the reader's API with Pocket TTS (kyutai-labs/pocket-tts 4.0.1, its
Python package) on the CPU, in the same process. Each language has its own model (`POCKET_MODEL_<LANG>`, README
"Settings"); a model is loaded the first time its language is asked for, and at most `POCKET_MAX_MODELS` (2) are kept,
the least recently used going first. Requests are made one at a time, in the order they come; there is no 409 (a
Breeze server answers 409 while busy): a request waits its turn, and one whose caller has gone by then is skipped.

### `GET /health`

| Status | Body | When |
|---|---|---|
| 200 | `{"status": "ok", "sample_rate": 24000, "languages": ["de", "en", "es", "fr", "it", "nl", "pt"], "instructions": false, "engine": "pocket", "cloning": false}` | The default language's model has loaded. |
| 503 | `{"status": "loading"}` | The model is still loading (the first start also downloads it, about 230 MB). |
| 503 | `{"status": "error", "detail": "…"}` | The model couldn't be loaded (the log says why). |

| Field | Meaning |
|---|---|
| `status` | `"ok"`: the reader shows **Server voice** only on a 200 with this. |
| `sample_rate` | The rate of the PCM speech returns. |
| `languages` | The seven languages Pocket speaks, as language subtags. The reader offers Server voice for a book whose language is one of these, and sends the book's language with each request. |
| `instructions` | `false`: voices that have only an `instruction` (Breeze's voice design) can't be spoken here; the reader leaves them out. |
| `engine` | `"pocket"`, for information. |
| `cloning` | Whether the server can clone a voice from a clip: `true` with the gated weights (an `HF_TOKEN` that has accepted [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts)'s terms), as the default language's model loaded. Without, see [Without voice cloning](#without-voice-cloning). The studio reads it. |

### `POST /v1/audio/speech`

Speak one text.

**Request:** `multipart/form-data` (or `application/x-www-form-urlencoded` without a clip). Fields:

| Field | Type | Required | Default | Meaning |
|---|---|---|---|---|
| `text` | string | yes | | What to say. Pocket tidies punctuation and capitals itself and speaks long texts in pieces; numbers are read as the model reads them (there is no separate normalizer). |
| `ref_audio` | file | or `speaker_id` | none | A clip of the voice to speak in (any format ffmpeg reads; 3–10 s of clean speech from one speaker is best). Needs voice cloning, or a voice in the voices folder with a state for the model ([Without voice cloning](#without-voice-cloning)). |
| `ref_text` | string | no | `""` | The clip's transcript. Accepted (the reader sends it) and not used: Pocket clones from the audio alone. |
| `language` | string | no | `en` | The book's language, as a BCP 47 tag (`en`, `en-GB`, `pt-BR`, `de-AT`): its primary subtag picks the model. A language Pocket doesn't speak is a 400. |
| `speaker_id` | string | with no clip | none | One of the 27 [catalog voices](#get-v1builtin-voices), instead of a clip. (An extension: the studio and `make-voice.sh` use it to make voices from them.) Every voice works with every language's model. |
| `seed` | integer | no | `42` | The random seed (PyTorch's, set before each generation). The same text, voice, language and seed give the same audio on the same hardware. |
| `cfg_scale` | number | no | `1.0` | Accepted (the reader sends it) and not used: Pocket has no guidance setting. Must be finite and greater than 0. |
| `instruction` | string | no | none | Breeze's voice description. With a clip (or `speaker_id`) it is ignored; alone, it is refused (400): Pocket makes voices from clips. |

A clip is made into a voice state for a model the first time it is seen, and spoken with afterwards; the server keeps
the 64 most recent states, by the clip's SHA-256 and the model. The same clip in another language is another model,
so another state.

**Response: 200**, the audio:

| Header | Value |
|---|---|
| `Content-Type` | `audio/pcm` |
| `X-Sample-Rate` | `24000` |
| `X-Sample-Format` | `s16le` |
| `Cache-Control` | `no-store` |

The body is raw PCM, with no WAV header: mono, signed 16-bit little-endian samples at `X-Sample-Rate`. A passage is
made whole (it isn't streamed while generated), and the body is then sent in pieces. To save it as WAV:

```bash
ffmpeg -f s16le -ar 24000 -ac 1 -i speech.pcm speech.wav
```

**Errors:** JSON, FastAPI's form, as the Breeze server's:

| Status | Body | Cause |
|---|---|---|
| 400 | `{"detail": "cfg_scale must be greater than 0."}` | `cfg_scale` is 0, negative, infinite or NaN. |
| 400 | `{"detail": "text is empty."}` | Only spaces. |
| 400 | `{"detail": "Reference audio is empty."}` | `ref_audio` has no bytes. |
| 400 | `{"detail": "The reference clip couldn't be read: …"}` | ffmpeg couldn't decode the clip. |
| 400 | `{"detail": "This voice server (Pocket TTS) can't clone a voice from a clip: …"}` | A clip, without voice cloning, and no voice in the voices folder to speak it from ([Without voice cloning](#without-voice-cloning)). The detail says how to get the gated weights. |
| 400 | `{"detail": "This voice server (Pocket TTS) speaks in the voice of a clip or a catalog voice: …"}` | Neither a clip nor `speaker_id` (with or without an `instruction`). |
| 400 | `{"detail": "Language 'xx' isn't one Pocket TTS speaks (it speaks de, en, es, fr, it, nl, pt)."}` | An unknown `language`. |
| 400 | `{"detail": "unknown catalog voice 'x' (the catalog: …)"}` | An unknown `speaker_id`. |
| 422 | `{"detail": [{"type": "missing", "loc": ["body", "text"], …}]}` | A required field is missing, or a field isn't the right type. |
| 503 | `{"detail": "Pocket TTS is still loading."}` | The default model isn't loaded yet (or couldn't be: the detail says why), or the language's model couldn't be loaded now (a failed download, say). The reader then treats the server as gone until `/health` answers again. |

#### Example

```bash
curl -sS -X POST http://localhost:7860/v1/audio/speech \
  -F "text=It was a bright cold day in April." \
  -F "ref_audio=@tts-voices/narrator.wav" -F "language=en-GB" -F "seed=42" -o speech.pcm
curl -sS -X POST http://localhost:7860/v1/audio/speech \
  -F "text=Es war ein klarer, kalter Tag im April." -F "speaker_id=juergen" -F "language=de" -o speech.pcm
```

#### Without voice cloning

Without the gated weights (no `HF_TOKEN`, or one that hasn't accepted the terms), Pocket loads its weights without the
voice encoder and `/health` says `"cloning": false`. Catalog voices (`speaker_id`) work as before. For a clip, the
server looks in the voices folder (`VOICES_DIR`, mounted read-only from `./tts-voices`) for voices whose `ref_audio`
file has the same SHA-256 as the clip, and speaks it:

1. from that voice's state for the model in use, if its `pocket` field lists one (a [browser voice](#get-voicespocketmodelidptvb):
   `pocket["english_2026-04"]` for the default English model); or
2. as the catalog voice it was made from, if it has `pocket_speaker` (the studio sets it for voices saved from a
   catalog voice); or
3. not at all: 400, as above.

The files must be inside the voices folder. The state is kept like a cloned one (by SHA-256 and model).

### `GET /v1/builtin-voices`

The 27 catalog voices (an extension, for the studio's **Pick a built-in voice** and `make-voice.sh list`). They come
from [kyutai/pocket-tts-without-voice-cloning](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning)
(CC BY 4.0) and need no token; every language's model has them all.

```json
{"voices": [
  {"id": "alba", "name": "Alba", "language": "en", "preview": true},
  {"id": "bill_boerst", "name": "Bill Boerst", "language": "en", "preview": true},
  {"id": "juergen", "name": "Juergen", "language": "de", "preview": true}
]}
```

English first, then by language and name. `language` is the language of the voice's source clip (21 English;
`juergen` German, `lola` Spanish, `estelle` French, `giovanni` Italian, `daan` Dutch, `rafael` Portuguese); each voice
speaks every language. `id` goes in [`speaker_id`](#post-v1audiospeech). The source clips and their licences are listed
at [kyutai/tts-voices](https://huggingface.co/kyutai/tts-voices).

`GET /v1/builtin-voices/<id>/preview` returns a short sample in the voice, in its own language (WAV, made the first
time it is asked for; that language's model is loaded for it). 404 for an unknown id; 503 while the default model is
loading.

The reader doesn't use catalog voices directly: the studio saves a sample in one as an ordinary clip voice in
`voices.json` (with `pocket_speaker`).

### `POST /v1/voice-export`

A voice as a voice state for one model, in the PTVB1 format of the in-browser engine's `voices.bin` (an extension:
the studio and `make-voice.sh export` use it to make [browser voices](#get-voicespocketmodelidptvb)).

**Request:** `multipart/form-data`. Fields:

| Field | Type | Required | Default | Meaning |
|---|---|---|---|---|
| `ref_audio` | file | or `speaker_id` | none | A clip of the voice. Needs voice cloning, or a matching voice in the voices folder, exactly as for speech ([Without voice cloning](#without-voice-cloning)). |
| `speaker_id` | string | with no clip | none | A catalog voice: its own state for the model (no cloning needed). |
| `model` | string | no | the `language`'s model | The Pocket model to make the state for: a browser bundle's (`english_2026-04`, `german`, `italian`, `portuguese`, `spanish`, `french_24l`) or any other Pocket model (`english_2026-10`, `dutch`, `german_24l`, …). Loaded for the request if it isn't (the first time, downloaded). |
| `language` | string | no | `en` | Used only without `model`: its model (`POCKET_MODEL_<LANG>`). |
| `name` | string | no | `voice` | The record's name in the file (1–200 bytes). The studio uses the voice's id. |
| `ref_text` | string | no | | Accepted and not used. |

**Response: 200**, `application/octet-stream`: a PTVB1 file with one record, about 7 MB for a 10 s clip.

| Header | Value |
|---|---|
| `X-Pocket-Model` | The model the state is for. |
| `Content-Disposition` | `attachment; filename="<name>.ptvb"` |
| `Cache-Control` | `no-store` |

**Errors:** as for speech (an empty or unreadable clip, no cloning, an unknown catalog voice, 503 while loading),
and 400 for neither a clip nor `speaker_id`, a `model` that isn't a Pocket model name or config, or a bad `name`.

```bash
curl -sS -X POST http://localhost:7860/v1/voice-export \
  -F "speaker_id=anna" -F "model=english_2026-04" -F "name=anna" -o anna.ptvb
```

#### The PTVB1 format

pocket-tts-js's `voices.bin` (its `parseVoiceStatesBin`). All integers are little-endian; strings are UTF-8, not
terminated.

| Part | Bytes | What |
|---|---|---|
| magic | 5 | `PTVB1` |
| voice count | u32 | |
| *per voice:* name length, name | u16, n | The name `loadBuiltinVoice(name)` finds it by. |
| tensor count | u16 | 2 per attention layer (12 for the 6-layer models) |
| *per tensor:* key length, key | u16, n | `<module>/cache` or `<module>/offset`, for example `transformer.layers.0.self_attn/cache` |
| dtype, rank | u8, u8 | dtype 0 float32, 1 int64 |
| shape | u32 × rank | `cache`: `[2, 1, frames, heads, 64]`; `offset`: `[1]` (the number of frames) |
| byte length, data | u32, n | The values in C order. |

The states are Pocket's own (`TTSModel.get_state_for_audio_prompt`), less the `pad` entry the Python state also has
(always zero for one voice; the browser has none). Several files merge into one by adding their voice counts and
appending their records after the 9-byte header. A state belongs to the model it was made with: loading it into
another model gives wrong speech, or none. The studio does this for each model, into `pocket/<model>/voices.bin` in the voices
folder (served at `GET /voices/pocket/<model>/voices.bin`), naming each record `site:<voice id>`; the reader loads that
file.

---

## Voices (`studio`, port 7861)

The studio serves the voices folder (`./tts-voices` on the host, `VOICES_DIR` in the container) read-only at
`/voices/`; the site proxies `/tts-voices/` to it. The studio, `make-voice.sh` and you (by hand) write it. Responses
from `/voices/` carry `Cache-Control: no-cache`, so a new or changed voice shows up as soon as the reader asks again.

### `GET /voices/voices.json`

The voices the reader offers, in the order it lists them.

```json
{
  "voices": [
    {
      "id": "narrator",
      "name": "Warm narrator",
      "ref_audio": "narrator.wav",
      "ref_text": "The old house stood at the end of the lane, its windows catching the last of the evening light.",
      "seed": 42,
      "cfg_scale": 1.0,
      "description": "Pocket catalog voice Anna (en)",
      "pocket_speaker": "anna",
      "pocket": {
        "english_2026-04": "pocket/english_2026-04/narrator.ptvb",
        "german": "pocket/german/narrator.ptvb"
      }
    },
    {
      "id": "me",
      "name": "My voice",
      "ref_audio": "me.wav",
      "ref_text": "The exact words spoken in the clip.",
      "seed": 42,
      "cfg_scale": 1.0,
      "source": "chapter-03.m4b 12:04.5–12:16.0"
    }
  ]
}
```

| Field | Type | Required | Meaning |
|---|---|---|---|
| `voices` | array | yes | The voices, in the order the reader lists them (the studio's **Voices** tab reorders them). |
| `id` | string | yes | Unique; `a-z`, `0-9`, `-`, `_` (the studio and `make-voice.sh` insist). The reader remembers the chosen voice by it. |
| `name` | string | no | Shown in the reader's voice list; `id` if missing. |
| `ref_audio` | string | with `ref_text` | The reference clip's file name, relative to the voices folder. Sent as [`ref_audio`](#post-v1audiospeech) with every request. |
| `ref_text` | string | with `ref_audio` | The clip's exact transcript, sent as `ref_text`. Pocket doesn't use it, but the reader lists a clip voice only with one, and the other servers need it. |
| `instruction` | string | no | Breeze's voice description. Pocket can't make a voice from one: with a clip it is ignored, and a voice with only an instruction fails (400) and is hidden by readers that know this server can't use instructions ([`/health`](#get-health)). |
| `seed` | integer | no | Sent as `seed`; 42 if missing. |
| `cfg_scale` | number | no | Sent as `cfg_scale`; not used by Pocket. |
| `description` | string | no | What the voice was made from, such as the catalog voice (kept for you; not sent). |
| `source` | string | no | The recording and times a clip was cut from (kept for you; not sent). |
| `pocket_speaker` | string | no | The catalog voice a voice was saved from (the studio and `make-voice.sh builtin` set it). Its browser voices are made from the catalog voice, and a server without voice cloning speaks the voice as it (not sent). |
| `pocket` | object | no | The voice's [browser voices](#get-voicespocketmodelidptvb): model name → file, relative to the voices folder (not sent). Written by the studio and `make-voice.sh export`; read by this server when it can't clone, and, after a change to the reader, by the reader's in-browser Pocket voice. |

Other fields are kept and ignored. How the reader reads the list:

- A voice is offered if it has `ref_audio` with `ref_text` (or an `instruction`, on a server that can use one); others
  are left out.
- `ref_audio` must stay inside the voices folder: a name that resolves elsewhere (`../x.wav`, another site, an
  encoded slash) isn't fetched. The voice then falls back to its `instruction` if it has one, and is left out
  otherwise.
- The reader caches the speech it makes per voice, keyed by the server address, `ref_audio` and its version (below),
  `ref_text`, `instruction`, `cfg_scale`, `seed` and the book's language. Changing any of those makes new speech;
  changing `name`, the
  order, or other fields doesn't.

| Status | When |
|---|---|
| 200 | `application/json`, as above. |
| 404 | No voices yet (no `voices.json`). The reader says so and points to the studio. |

### `GET /voices/<clip>`

A reference clip named in `voices.json`, for example `GET /voices/narrator.wav`. The clips the studio and
`make-voice.sh` write are WAV, mono, 24 kHz, 16-bit (clips from the other servers' studios work as well). Served as static files: `HEAD` works, and responses carry `ETag`
and `Last-Modified`. The reader fetches each clip once per session and sends it with every request in that voice;
it asks with `HEAD` for the clip's version (its `ETag`, or date and size), so replacing a clip under the same name
makes its cached speech be made again. 404 if the file isn't there.

### `GET /voices/pocket/<model>/<id>.ptvb`

A browser voice: the voice `<id>`'s state for the Pocket model `<model>`, as a one-voice [PTVB1](#the-ptvb1-format)
file whose record is named `<id>` (about 7 MB), made by [`/v1/voice-export`](#post-v1voice-export). The studio writes
one per model in `POCKET_BROWSER_BUNDLES` (by default the reader's in-browser bundles: `english_2026-04`, `german`,
`italian`, `portuguese`, `spanish`, `french_24l`) when a voice is saved, or on **Make browser voices**, and deletes them
with the voice. Listed in the voice's `pocket` field; served as static files (`application/octet-stream`).

The reader doesn't fetch them yet (README, "Browser voices").

### `GET /health`

`{"status": "ok", "voices": 3}`: the studio is up, and `voices` is how many entries `voices.json` has (0 without
one). Used by the container's health check. 500 if `voices.json` exists but isn't valid JSON.

### The studio UI (`/`)

The Gradio app (served at `/tts-studio/` through the proxy). Gradio's own endpoints under it (`/gradio_api/…`, the
upload and queue routes) belong to the UI and change with Gradio's version: they aren't an API to build on. Use
[`/v1/audio/speech`](#post-v1audiospeech) and the voices folder instead.

---

## Speech-to-text (`asr`, port 7862)

English Whisper (`ASR_MODEL`, default `openai/whisper-large-v3-turbo`) with word timings. Only the studio calls it,
over the compose network at `http://asr:7862`; the port isn't published on the host. From the host:
`docker compose exec asr curl -s localhost:7862/health`.

The model is loaded on the first transcription (downloaded the first time, about 1.6 GB) and unloaded after
`ASR_IDLE_UNLOAD` seconds without one (600; 0 keeps it). One transcription runs at a time; others wait.

### `GET /health`

```json
{"status": "ok", "model": "openai/whisper-large-v3-turbo", "device": "cuda", "loaded": false}
```

| Field | Meaning |
|---|---|
| `status` | Always `"ok"` while the service runs. |
| `model` | The Whisper model it uses. |
| `device` | `"cuda"`, or `"cpu"` without a GPU (much slower). |
| `loaded` | Whether the model is in memory now. |

### `POST /transcribe`

Transcribe a recording; progress streams back as it goes.

**Request:** `multipart/form-data` with one field:

| Field | Type | Required | Meaning |
|---|---|---|---|
| `file` | file | yes | Any audio ffmpeg can read (MP3, M4A, M4B, WAV, FLAC, OGG, …), any length (up to 30 minutes of ffmpeg time to decode it). The file name's extension is used as a hint. Video is ignored. |

**Response: 200**, `application/x-ndjson`: one JSON object per line, streamed. Lines come in this order:

1. Zero or more **progress** lines while it works:

   ```json
   {"progress": 0.0, "status": "Reading the audio…"}
   {"progress": 0.0, "status": "Waiting for another transcription to finish…"}
   {"progress": 0.0, "status": "Loading openai/whisper-large-v3-turbo (the first time downloads it)…"}
   {"progress": 0.4213, "status": "Transcribed 12.6 of 30.0 minutes, about 2 min left"}
   ```

   `progress` goes from 0 to 1 (how far through the audio, by time); `status` is a sentence to show.

2. Then exactly one of:

   - a **result** line, the last line:

     ```json
     {"result": {
       "duration": 1800.04,
       "model": "openai/whisper-large-v3-turbo",
       "words": [
         {"start": 0.52, "end": 0.81, "text": "It"},
         {"start": 0.81, "end": 0.98, "text": "was"},
         {"start": 0.98, "end": 1.44, "text": "bright."}
       ],
       "segments": [
         {"start": 0.52, "end": 1.44, "first": 0, "last": 2, "text": "It was bright."}
       ]
     }}
     ```

   - or an **error** line, the last line: `{"error": "The recording is empty."}`, or
     `{"error": "<ExceptionType>: <message>"}` (ffmpeg couldn't read the file, the GPU ran out of memory, …).

Errors come as an `error` line in a 200 response, since the status has been sent before the work starts; check every
line for `error`. Only a request without `file` gets a non-200 answer (422, FastAPI's validation error).

| Result field | Type | Meaning |
|---|---|---|
| `duration` | number | The recording's length, in seconds. |
| `model` | string | The model that transcribed it. |
| `words` | array | Every word, in order. |
| `words[].start`, `words[].end` | number | When the word begins and ends, in seconds from the start (3 decimals). `end` ≥ `start`; a missing end is filled in (the next word's start, at most 0.6 s on). |
| `words[].text` | string | The word with its punctuation attached (`"bright."`), no surrounding spaces. |
| `segments` | array | The words grouped into sentences, in order. |
| `segments[].start`, `segments[].end` | number | The sentence's first word's start and last word's end. |
| `segments[].first`, `segments[].last` | integer | Indexes into `words` of the sentence's first and last word (inclusive). |
| `segments[].text` | string | The sentence's words joined by spaces. |

How it gets there, which explains the shape:

- The audio is decoded to 16 kHz mono and cut into pieces of 18–28 s at the quietest 50 ms near each cut, so a piece
  never splits a word; pieces that are nearly silent are skipped (Whisper invents words for silence), so stretches of
  silence or music have no words.
- Pieces are transcribed `ASR_BATCH` at a time, always as English. A piece Whisper wrote without punctuation is
  transcribed again with a punctuated prompt, and its punctuation and capitals are copied onto the words where the two
  agree.
- If the model can't give word timings, it falls back to sentence timings and spreads each sentence's words evenly
  over it.
- Sentences end at `.`, `!`, `?` or `…` (not after `Mr.`, `Dr.`, `St.` and the like), or failing that at a pause:
  over 1 s, over 0.5 s once a sentence is 8 s long, or the longest gap among its last words once it is 15 s long.

```bash
docker compose exec asr sh -c 'curl -sS -N -F "file=@/tmp/chapter.m4b" localhost:7862/transcribe'
```

---

## How the reader uses the API

The reader ([jskenney/epub-reader](https://github.com/jskenney/epub-reader)) takes the two addresses from its
`TTS_SERVER` setting (default `{"api": "/tts/", "voices": "/tts-voices/"}` on the site root). In order:

1. **Is there a server, and what does it speak?** `GET /tts/health`, with a 5 s time limit, when the read-aloud bar
   opens and before playing, at most every 15 s. Only a 200 JSON answer with `"status": "ok"` counts. With a
   `languages` list (this server), Server voice is offered for a book in one of those languages; without one (a
   Breeze server), for English and Chinese books.
2. **Which voices?** `GET /tts-voices/voices.json`, then each voice's clip from `/tts-voices/<ref_audio>` (once per
   session, plus a `HEAD` for its version). With `"instructions": false`, voices that have only an `instruction` are
   left out.
3. **Speech.** One `POST /tts/v1/audio/speech` per paragraph, as multipart: `text` (parentheses and brackets turned
   into dashes), the voice's `ref_audio` and `ref_text`, or its `instruction`, `cfg_scale` and `seed` (defaults 1
   and 42), and, to a server that listed its languages, `language` (the book's, as its metadata gives it, such as
   `en-GB`). A paragraph longer than 600 characters is split at sentence ends. Requests go one at a time, with the
   next two paragraphs asked for ahead.
4. **Reading the answer.** The stream is read as it arrives, at `X-Sample-Rate`. The reader gives up on a request that
   hasn't started answering after 60 s, or whose stream stops for 180 s before any audio or 60 s after some; an
   answer with less than 0.12 s of audio per word counts as cut off.
5. **Failures.** 502, 503, 504, an HTML answer, or no connection: the server counts as gone until `/health` answers
   again. Another error status: that paragraph fails with the `detail` shown, and a paragraph that keeps failing is
   asked for one sentence at a time.

The reader caches the speech per voice, keyed by the server address, the voice's clip and settings, and the
language it sent.

## Differences from the other servers

| | Breeze (epub-reader-tts-server) | ZONOS3 (epub-reader-tts-server-zonos3) | Reverb (epub-reader-tts-server-reverb) | Pocket (this repository) |
|---|---|---|---|---|
| Languages | English, Chinese | 43 | 7 (with Polish) | 7: English, German, French, Spanish, Italian, Portuguese, Dutch (one model each) |
| Voices | a clip with its transcript, or a description (`instruction`) | a clip (transcript not used), or a built-in voice | a clip **with its transcript**, or a preset voice | a clip (transcript not used; **cloning needs the gated weights**), or one of 27 catalog voices; no descriptions |
| `cfg_scale` | guidance | speaker guidance | not used | not used |
| Audio | 24 kHz | 44.1 kHz | 24 kHz | 24 kHz |
| Hardware | GPU | GPU | GPU | **CPU** (GPU optional) |
| Busy | 409, the caller retries | queued; several at once | queued, one at a time | queued, one at a time |
| Streaming | yes | yes | no: a passage is made whole, then sent | no: a passage is made whole, then sent |
| Text | read as written | numbers, dates and money normalized | numbers, dates, money and units normalized | read as written (Pocket tidies punctuation) |
| Extra routes | `/v1/model`, `/v1/audio/speech/batch` | `/v1/builtin-voices` | `/v1/builtin-voices` | `/v1/builtin-voices`, `/v1/voice-export` |
| Licence | weights non-commercial | code MIT, weights Apache-2.0 | weights CC BY-NC 4.0 (non-commercial) | code Apache-2.0 (Pocket's MIT), **weights CC BY 4.0** (attribution) |

## Proxy requirements

What the proxy must let through for the API to work (both examples do):

| Path | Needs |
|---|---|
| `/tts/` | No response buffering; request bodies of at least 20 MB (the reference clip comes with every request); a read timeout of a few minutes. |
| `/tts-voices/` | Nothing special: small static files. |
| `/tts-studio/` | WebSocket upgrade, no buffering (progress streams back), request bodies up to the largest recording you upload (1 GB in `nginx.conf.example`; Caddy has no limit), and HTTPS for microphone recording. |
