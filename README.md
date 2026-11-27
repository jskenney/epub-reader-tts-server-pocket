# EPUB reader TTS server: Pocket TTS

[Pocket TTS](https://github.com/kyutai-labs/pocket-tts) by Kyutai on your own machine, for the **Server voice** in
[jskenney/epub-reader](https://github.com/jskenney/epub-reader), with a voice studio for trying text and creating
voices. It answers the same API as [epub-reader-tts-server](https://github.com/jskenney/epub-reader-tts-server)
(Breeze TTS 2), [epub-reader-tts-server-zonos3](https://github.com/jskenney/epub-reader-tts-server-zonos3) and
epub-reader-tts-server-reverb, so the reader, the proxy configuration and the voices folder work with any of them; run
one at a time.

What Pocket brings: it runs on the **CPU** (no GPU needed: a 100M-parameter model, faster than real time on two
cores; about 6x real time on a MacBook Air M4, by its makers' figures), **7 languages** (English, German, French,
Spanish, Italian, Portuguese, Dutch; one model each), **27 catalog voices** that every language model can speak and
that need no account, and **voice cloning** from a clip of a few seconds, with no transcript, once you have accepted
the terms of its gated weights. And it is the engine of the reader's in-browser **Pocket** voice: this server makes
**browser voices** from your saved voices (see [Browser voices](#browser-voices)).

**Licence:** the code here is Apache-2.0, and Pocket TTS's code is MIT. **Pocket's weights are
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)**: commercial use is allowed, with attribution ("Pocket TTS
by Kyutai"). The catalog voices are states made from clips in [kyutai/tts-voices](https://huggingface.co/kyutai/tts-voices),
which lists each clip's source and licence (VCTK, Expresso, EARS, voice donations and others); check them for a
public site. Kyutai's terms prohibit cloning a voice without explicit and lawful consent, and presenting generated
speech as a real person's recording: you need the rights and consent for any voice you clone.

## What runs

`docker-compose.yml` starts three services:

| Service | Port | What |
|---|---|---|
| `pocket` | 7860 | Pocket TTS answering the reader's API (`/health`, `/v1/audio/speech`; [API.md](API.md)), and making browser voices (`/v1/voice-export`). CPU only (about 1.3 GB of memory with one language model loaded; each more adds about 450 MB). |
| `studio` | 7861 | The voice studio (a Gradio app) and the voices folder at `/voices/`. No GPU. |
| `asr` | (none) | Speech-to-text for the studio: English Whisper large-v3-turbo with word timings. The only service that uses the GPU (about 2 GB, only while transcribing); `docker-compose.cpu.yml` runs it on the CPU instead. Only the studio talks to it. |

These are ordinary folders next to `docker-compose.yml`, so they survive rebuilds and are easy to back up:

| Folder | What | Change with |
|---|---|---|
| `./models` | Pocket's weights and catalog voices (about 230 MB per language, downloaded when the language is first used) | `POCKET_MODELS_DIR` |
| `./tts-voices` | Voices: `voices.json`, one reference clip per voice, and browser voices in `pocket/<model>/` | `TTS_VOICES_DIR` |
| `./tts-sources` | Long recordings uploaded in the studio, with their transcripts, until you delete them | `TTS_SOURCES_DIR` |
| `./asr-models` | The speech-to-text model (about 1.6 GB, downloaded on the first transcription) | `ASR_MODELS_DIR` |

Your web server proxies three paths on the reader's site to it, exactly as for the other servers:

| Site path | Goes to | Used by |
|---|---|---|
| `/tts/` | `tts-host:7860/` | the reader's speech requests |
| `/tts-voices/` | `tts-host:7861/voices/` | the reader's voice list, clips (and, later, browser voices) |
| `/tts-studio/` | `tts-host:7861/` | you, in a browser |

The reader shows **Server voice** when `/tts/health` answers, for books in the languages it lists, and reads its
voices from `/tts-voices/voices.json`.

## Requirements

- Linux with Docker and Docker Compose. Pocket needs no GPU: two CPU cores and about 2 GB of memory are enough
  (more with more languages loaded at once, `POCKET_MAX_MODELS`).
- For the studio's speech-to-text on a GPU: an NVIDIA GPU, a recent driver and the NVIDIA Container Toolkit. Without
  one, use `docker-compose.cpu.yml` (below). (For a Mac, see [On a Mac](#on-a-mac-apple-silicon).)

## Set up

On the server, in a clone of this repository:

```bash
docker compose up -d --build        # builds the images; the first start downloads the English model (about 230 MB)
# or, without an NVIDIA GPU:
docker compose -f docker-compose.yml -f docker-compose.cpu.yml up -d --build
docker compose logs -f pocket       # wait for "Pocket TTS loaded"
curl http://localhost:7860/health
curl http://localhost:7861/health
```

Then add the three proxy paths on your web server: see `nginx.conf.example` or `Caddyfile.example`. Response
buffering must be off for `/tts/` and `/tts-studio/`. Put the site behind a password so nobody else can use your
server.

If you open the studio directly at `http://<host>:7861/` instead of through the proxy, set `STUDIO_ROOT_PATH=`
(empty) before `docker compose up -d`.

**Voice cloning (your own clips).** The weights with the voice encoder are gated on Hugging Face (approval is
immediate):

1. Sign in at [huggingface.co](https://huggingface.co), open [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts)
   and accept the terms.
2. Make a token (Settings, Access Tokens; "Read" is enough).
3. Put it in `.env` next to `docker-compose.yml` as `HF_TOKEN=hf_...`, and `docker compose up -d` again.

`/health` then says `"cloning": true`, and the log says "voice cloning on". The weights with cloning are downloaded
for each language on first use, in place of the ones without.

**Without a token**, Pocket uses the weights without voice cloning. It still speaks the 27 catalog voices, and voices
saved in the studio from them; and a saved voice with a browser voice for the model in use is spoken from it (the
server reads the voices folder, read-only). A voice from your own clip that has none is refused with a message that
says how to get the token. (The studio makes browser voices from a clip only with cloning.)

If downloads from the Hub stall, set `HF_HUB_DISABLE_XET=1` (it turns off Hugging Face's Xet transfer).

**Switching from another server:** stop it (`docker compose down` in its folder), copy or point `TTS_VOICES_DIR` at
its `tts-voices` folder, and start this one. Voices with a clip work as they are (Pocket doesn't use the transcript,
but the reader still needs one to list the voice), once cloning is on; or make their browser voices first (Voices
tab, **Make the missing ones for every voice**, which needs cloning too). Voices made only from a description
(`instruction`) can't be spoken by Pocket, and the reader leaves them out. The reader's saved audio is kept per server
address and voice, so audio made by the other server is reused if the address and voice are the same; clear it in the
reader's settings to hear Pocket instead.

**Going back to another server:** its studio keeps the fields it doesn't know (`pocket`, `pocket_speaker`) when it
renames, reorders or deletes voices, and replaces a voice whole (dropping them) when it saves one under the same id.
It doesn't delete a voice's browser voices: they stay in `tts-voices/pocket/` until this studio is used again
(delete them by hand if you like).

## On an NVIDIA GPU

Optional: Pocket is made for the CPU, and a paragraph takes a few seconds there. To run it on the GPU, build the
image with PyTorch's CUDA build and move the model there, in `.env`:

```bash
POCKET_TORCH_INDEX=https://download.pytorch.org/whl/cu128
POCKET_DEVICE=cuda
```

and give the `pocket` service the same `deploy:` GPU reservation as `asr` in `docker-compose.yml`. (Not tested here.)

## On a Mac (Apple Silicon)

The `mac/` folder runs the same services natively, without Docker, with the same ports and API. Pocket runs on the
CPU, which suits Apple Silicon well (its makers measured about 6x real time on a MacBook Air M4).

**Not yet run on a Mac.** The server was tested on Linux; the Mac scripts follow the other repositories'.

```bash
brew install uv ffmpeg
mac/setup.sh                 # creates the Python environment and downloads the English model (~230 MB)
mac/start.sh                 # Pocket on 7860, the studio on 7861 (speech-to-text on 127.0.0.1)
curl http://localhost:7860/health
```

`mac/start.sh` runs in the foreground (Ctrl-C stops it) and logs to `mac/logs/`. `mac/install-service.sh` starts it
at login and restarts it if it stops (`--uninstall` removes that). Settings go in `mac/settings.env`, one
`NAME=value` per line: those below (`HF_TOKEN` among them), plus `TTS_BIND` (default `0.0.0.0`; `127.0.0.1` if the
web server runs on the same Mac).

## The voice studio

Open `https://<your site>/tts-studio/`.

- **Try text:** paste any text, choose a saved or catalog voice, give the language (`en`, `en-GB`, `fr`, `de`, `nl`,
  …), and generate. With "Read it like the reader" on, it sends one request per paragraph as the reader does, and it
  reports seconds of audio, generation time and the real-time factor.
- **Pick a built-in voice:** choose one of the 27 catalog voices (21 English, 1 each German, French, Spanish, Italian,
  Portuguese and Dutch, by the language of their source clip; each speaks every language), hear a sample, generate a
  sample of your text in it, try other seeds, and **Save as voice**. The sample and its text become the voice's
  reference clip and transcript (so other servers can use it too), and its browser voices are made from the catalog
  voice itself, which needs no token.
- **Record or upload:** record with the microphone or upload a file, trim it, test it, type exactly what is said, and
  save it. Use 3-10 seconds of clean speech. Pocket doesn't need the transcript, but the reader lists a voice only
  with one. Recording needs HTTPS (or localhost); uploading works anywhere.
- **From a long recording:** upload an audiobook chapter or a podcast, transcribe it (English), click sentences to
  choose a clip (its transcript comes with it), test and save it.
- **Voices:** preview, rename, reorder (the order the reader lists them) and delete voices, **Hear it speak** any text
  in a voice, and **Make browser voices** for a voice (or the missing ones for every voice: those saved before, or
  copied from another server's folder). The table shows which models each voice has browser voices for.

Saving a voice (in any tab) also makes its browser voices; deleting a voice deletes them, and saving another voice
under the same id replaces them. The first browser voice for a language downloads that language's model (about
230 MB), so the first save takes a few minutes; later ones take a few seconds per language.

`make-voice.sh` does the same from the command line: `./make-voice.sh list`, `./make-voice.sh builtin <id> <name>
<catalog voice>`, `./make-voice.sh clip <id> <name> <recording> <transcript>`, and `./make-voice.sh export <id>` for
a voice's browser voices (set `TTS_URL`).

## Browser voices

The reader's in-browser **Pocket** voice (pocket-tts-js, ONNX models from
[vlapky/pocket-tts-onnx](https://huggingface.co/vlapky/pocket-tts-onnx)) runs Pocket in the reader's own browser,
with no server. Its model bundles (`english_2026-04`, `german`, `italian`, `portuguese`, `spanish`, and `french_24l`,
French's 24-layer model, which ships no voices of its own and is about four times larger) each come with 8 built-in voices, in a `voices.bin` file. A browser voice is one of
your voices in that file's format, so the browser can speak in it too.

| | |
|---|---|
| What | A voice's state (the model's memory after hearing the clip: its attention cache) for one model, as a one-voice PTVB1 file (the `voices.bin` format; [API.md](API.md#the-ptvb1-format)). |
| Where | `tts-voices/pocket/<model>/<voice id>.ptvb`, one per model in `POCKET_BROWSER_BUNDLES` (default all six), served at `/tts-voices/pocket/…`. |
| Listed | In the voice's entry in `voices.json`: `"pocket": {"english_2026-04": "pocket/english_2026-04/narrator.ptvb", …}`. Other readers and servers ignore the field. |
| Merged | All of a model's browser voices in one file, `tts-voices/pocket/<model>/voices.bin`, in the order of `voices.json`, each record named `site:<voice id>`. The studio makes it again whenever a voice is saved, deleted, reordered or exported (only for a model whose voices changed; `pocket/<model>/index.json` keeps what it was made from). This is the file the reader loads. |
| Size | About 7 MB per voice per model for a 10 s clip (it grows with the clip's length); about 28 MB for `french_24l` (24 layers); so about 60 MB per voice for all six. |
| Made from | A catalog voice: the catalog voice itself (no token needed). A clip: by cloning it, which needs the gated weights (`HF_TOKEN`). |

A state belongs to one model: a browser voice for `english_2026-04` works only with that model, in the browser and on
the server. That is why the server's English model is `english_2026-04` by default: then the server can speak a saved
voice from its browser voice when it can't clone (no token), and it sounds the same in both. To have this server use
another model for a language (`POCKET_MODEL_EN=english_2026-10`, say) and still speak such voices without a token, add
that model to `POCKET_BROWSER_BUNDLES` so the studio makes states for it too.

A browser voice made here was checked in pocket-tts-js 0.1.0 (the reader's version) with the `english_2026-04`
bundle, full precision and int8: Whisper transcribed what it said word for word.

**In the reader** (epub-reader with site voices for Pocket): when the in-browser Pocket voice loads a model, the
reader reads `/tts-voices/voices.json`; if a voice lists a browser voice for that model, it fetches
`/tts-voices/pocket/<model>/voices.bin`, adds its records to the bundle's own `voices.bin` and gives the engine the
result. The site's voices then appear in the Pocket voice list after the 8 built-in ones, by their names. A site with
French browser voices also gets Pocket for French books, whose bundle has no voices of its own. The merged file is
checked again each time the model loads (it is revalidated, not downloaded again, when it hasn't changed), and saved
speech made with a site voice is made again when the file changes.

## Settings

Everything has a working default. Set the `docker-compose.yml` values in a `.env` file next to it.

| Setting | Default | What |
|---|---|---|
| `HF_TOKEN` | (none) | A Hugging Face token whose account has accepted [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts)'s terms: voice cloning. |
| `POCKET_MODEL_EN`, `_DE`, `_FR`, `_ES`, `_IT`, `_PT`, `_NL` | `english_2026-04`, `german`, `french`, `spanish`, `italian`, `portuguese`, `dutch` | The model for each language. Others: `english_2026-10` (Pocket's newest English), and `german_24l` and the like (24 layers: better, slower). Browser voices made for one model don't work with another: the browser's French model is `french_24l`, so set `POCKET_MODEL_FR=french_24l` for the server to speak French site voices without a token. |
| `POCKET_MAX_MODELS` | `2` | Language models kept loaded at once (each about 450 MB of memory); the least recently used goes. |
| `POCKET_DEVICE` | `cpu` | `cuda` with the CUDA build ([On an NVIDIA GPU](#on-an-nvidia-gpu)). |
| `POCKET_THREADS` | PyTorch's choice | PyTorch's CPU threads. |
| `POCKET_BROWSER_BUNDLES` | `english_2026-04,german,italian,portuguese,spanish,french_24l` | The models the studio makes browser voices for; empty for none. |
| `DEFAULT_LANGUAGE` | `en` | When a request names no language; its model is loaded at startup. |
| `HF_HUB_DISABLE_XET` | (off) | `1` if downloads from the Hub stall. |
| `POCKET_MODELS_DIR` | `./models` | Where the weights are kept. |
| `POCKET_TORCH_INDEX` | PyTorch's CPU index | Where the image's PyTorch comes from. |
| `TTS_VOICES_DIR` | `./tts-voices` | The voices: `voices.json`, the reference clips and the browser voices. |
| `TTS_SOURCES_DIR` | `./tts-sources` | Long recordings uploaded in the studio, with their transcripts. |
| `ASR_MODELS_DIR` | `./asr-models` | The downloaded speech-to-text model. |
| `STUDIO_ROOT_PATH` | `/tts-studio` | The path your web server serves the studio at (`STUDIO_ROOT_PATH=` to open it on port 7861). |
| `ASR_MODEL`, `ASR_IDLE_UNLOAD`, `ASR_BATCH` | `openai/whisper-large-v3-turbo`, `600`, `8` | Speech-to-text, as in the other repositories. |

## How fast

On 4 CPU cores (no GPU), Pocket here speaks about twice as fast as it plays: 5.8 s of speech in 3.1 s, and a voice
from a browser voice or the catalog takes no time to prepare. Its makers measured about 6x real time on a MacBook Air
M4. The studio's **Try text** shows the real-time factor on yours. The first request in a language that isn't loaded
loads its model first (a few seconds; the first time, it is downloaded), and the first request in a cloned voice
makes it from its clip (a second or two; once per voice and language while the server runs).

The reader gives up on a request that hasn't started answering in 60 s, and asks again. A paragraph of 600
characters (the most the reader sends at once) is about 40 s of speech, so a machine that is slower than real time
comes close; and the first book in a language that isn't loaded waits for its model (and, the very first time, its
download: open the studio's **Try text** in that language once beforehand).

## Updating Pocket

Pocket is pinned by `pocket-tts` in `pocket/requirements.txt`; each release names the weights' revisions in its
configs. To update, change the version, `docker compose up -d --build`, and check `pocket/test_app.py` still passes
(`pytest pocket/test_app.py`, with `fastapi`, `httpx`, `numpy`, `python-multipart`, `uvicorn`, `torch` and ffmpeg).
Browser voices are states of a model's weights: if a release changes the weights of a model, make them again (Voices
tab), and check the reader's browser bundle is of the same weights.

## Files

| File | What |
|---|---|
| `API.md` | Every HTTP endpoint: the fields each request takes, the responses, headers and errors, the PTVB1 format, and the differences from the other servers |
| `docker-compose.yml` | The three services |
| `docker-compose.cpu.yml` | Speech-to-text on the CPU, for a machine without an NVIDIA GPU |
| `pocket/` | Pocket TTS with the reader's API (`app.py`), its tests (`test_app.py`, with a stand-in for the model), its image |
| `studio/` | The voice studio, and the voices folder for the reader |
| `asr/` | Speech-to-text for the studio |
| `make-voice.sh` | Add voices and make browser voices from the command line |
| `nginx.conf.example`, `Caddyfile.example` | The web server's proxy paths |
| `mac/` | The same services on an Apple Silicon Mac, without Docker |

Pocket TTS is by Kyutai ([kyutai-labs/pocket-tts](https://github.com/kyutai-labs/pocket-tts); weights
[kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts), CC BY 4.0); the in-browser engine is pocket-tts-js,
with ONNX exports by vlapky.
