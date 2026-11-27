#!/usr/bin/env bash
# Add a voice for the EPUB reader's "Server voice" (Pocket TTS), and make its browser voices.
#
# One of Pocket's 27 catalog voices (a sample generated once, then reused as the reference clip; list them with
# ./make-voice.sh list):
#   ./make-voice.sh builtin narrator "Narrator" anna [sample text] [language]
#
# Or use your own recording (clean speech, 3-10 s) with its exact transcript (the reader lists a voice only with
# one; Pocket doesn't use it). Cloning needs the gated weights on the server (HF_TOKEN; README, "Set up"):
#   ./make-voice.sh clip me "My voice" recording.wav "The exact words spoken in the recording."
#
# Make (or make again) a saved voice's browser voices: its state for each model of the reader's in-browser Pocket
# engine, written to pocket/<model>/<id>.ptvb and listed in its "pocket" field (builtin and clip do this too):
#   ./make-voice.sh export narrator
#
# Voices are saved in VOICES_DIR, the voices folder the studio serves to the reader (./tts-voices next to
# docker-compose.yml by default): <id>.wav plus an entry in voices.json. The studio does the same with a UI.
# Environment:
#   VOICES_DIR   the voices folder (default ./tts-voices: run from the folder with docker-compose.yml)
#   TTS_URL      the voice server's API, for example http://tts-host:7860 (needed for list, builtin and export; clip makes browser voices when it is set)
#   VOICE_SEED   default 42
#   POCKET_BROWSER_BUNDLES   the models to make browser voices for (default
#                english_2026-04,german,italian,portuguese,spanish,french_24l; empty: none)
set -euo pipefail
API=${TTS_URL:-}
SEED=${VOICE_SEED:-42}
DEST=${VOICES_DIR:-./tts-voices}
BUNDLES=${POCKET_BROWSER_BUNDLES-english_2026-04,german,italian,portuguese,spanish,french_24l}
SAMPLE_TEXT="The old house stood at the end of the lane, its windows catching the last of the evening light."   # (a clip of 3-10 s)

usage() { sed -n '2,25p' "$0" >&2; exit 2; }
need_api() { [ -n "$API" ] || { echo "Set TTS_URL to the voice server, for example: TTS_URL=http://tts-host:7860 $0 ..." >&2; exit 2; }; }
command -v python3 >/dev/null || { echo "python3 is required" >&2; exit 1; }
command -v curl >/dev/null || { echo "curl is required" >&2; exit 1; }

# Browser voices for a saved voice: one PTVB1 file per model, from the server's /v1/voice-export.
export_voice() {
  local id=$1 kind value bundle made="" code tmp
  need_api
  read -r kind value < <(python3 - "$DEST/voices.json" "$id" <<'PY'
import json, sys
voices = json.load(open(sys.argv[1])).get("voices", [])
v = next((v for v in voices if v.get("id") == sys.argv[2]), None)
if v is None:
    sys.exit(f"No voice {sys.argv[2]} in {sys.argv[1]}")
if v.get("pocket_speaker"):
    print("speaker", v["pocket_speaker"])
elif v.get("ref_audio"):
    print("clip", v["ref_audio"])
else:
    sys.exit(f"{sys.argv[2]} has neither a clip nor a catalog voice")
PY
  ) || exit 1
  tmp=$(mktemp)
  for bundle in ${BUNDLES//,/ }; do
    [[ "$bundle" =~ ^[a-z0-9][a-z0-9_.-]*$ ]] || { echo "Skipped '$bundle': not a model name" >&2; continue; }
    echo "Exporting $id for $bundle (the first use of a model downloads it) ..."
    if [ "$kind" = speaker ]; then
      code=$(curl -sS -o "$tmp" -w '%{http_code}' -X POST "$API/v1/voice-export" --form-string "speaker_id=$value" \
        --form-string "model=$bundle" --form-string "name=$id")
    else
      code=$(curl -sS -o "$tmp" -w '%{http_code}' -X POST "$API/v1/voice-export" -F "ref_audio=@$DEST/$value" \
        --form-string "model=$bundle" --form-string "name=$id")
    fi
    if [ "$code" != 200 ]; then
      echo "Not made for $bundle ($code): $(python3 -c 'import json, sys
try: print(json.load(open(sys.argv[1]))["detail"])
except Exception: print(open(sys.argv[1], errors="replace").read()[:300])' "$tmp")" >&2
      break
    fi
    mkdir -p "$DEST/pocket/$bundle"
    mv "$tmp" "$DEST/pocket/$bundle/$id.ptvb" && chmod 644 "$DEST/pocket/$bundle/$id.ptvb"
    made="$made $bundle"
  done
  rm -f "$tmp"
  [ -n "$made" ] || { echo "No browser voices made for $id." >&2; return 0; }
  python3 - "$DEST/voices.json" "$id" $made <<'PY'
import json, sys
path, vid, made = sys.argv[1], sys.argv[2], sys.argv[3:]
data = json.load(open(path))
for v in data["voices"]:
    if v.get("id") == vid:
        files = v.get("pocket") if isinstance(v.get("pocket"), dict) else {}
        files.update({b: f"pocket/{b}/{vid}.ptvb" for b in made})
        v["pocket"] = dict(sorted(files.items()))
json.dump(data, open(path, "w"), indent=2, ensure_ascii=False)
print(f"Browser voices for {vid}: {', '.join(made)}.")
PY
}

case "${1:-}" in
  list)
    need_api
    curl -fsS "$API/v1/builtin-voices" | python3 -c 'import json, sys
for v in json.load(sys.stdin)["voices"]:
    print(v["id"] + "  " + v["name"] + " (" + v["language"] + ")")'
    exit ;;
  export)
    [ $# -ge 2 ] || usage
    [ -f "$DEST/voices.json" ] || { echo "No $DEST/voices.json" >&2; exit 1; }
    export_voice "$2"
    exit ;;
esac
[ $# -ge 4 ] || usage
mode=$1 id=$2 name=$3
[[ "$id" =~ ^[a-z0-9_-]+$ ]] || { echo "The id may only use a-z, 0-9, - and _" >&2; exit 2; }
mkdir -p "$DEST"

case "$mode" in
  builtin)
    speaker=$4; text=${5:-$SAMPLE_TEXT}; lang=${6:-en}
    need_api
    tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
    echo "Generating a sample of $speaker for '$name' ..."
    curl -fsS -X POST "$API/v1/audio/speech" \
      --form-string "text=$text" --form-string "speaker_id=$speaker" --form-string "language=$lang" \
      -F "cfg_scale=1" -F "seed=$SEED" -D "$tmp/headers" -o "$tmp/audio.pcm"
    rate=$(grep -i '^x-sample-rate:' "$tmp/headers" | tr -dc '0-9'); rate=${rate:-24000}
    python3 - "$tmp/audio.pcm" "$DEST/$id.wav" "$rate" <<'PY'
import sys, wave
pcm, out, rate = sys.argv[1], sys.argv[2], int(sys.argv[3])
data = open(pcm, 'rb').read()
with wave.open(out, 'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(data)
print(f"Saved {out} ({len(data) / 2 / rate:.1f} s). Listen to it: if it isn't right, run again with another VOICE_SEED.")
PY
    ref_text=$text; extra="Pocket catalog voice $speaker" ;;
  clip)
    src=$4; ref_text=${5:?the transcript of the recording is required}
    speaker=""
    [ -f "$src" ] || { echo "No such file: $src" >&2; exit 1; }
    case "$src" in *.wav|*.WAV) cp "$src" "$DEST/$id.wav" ;; *) command -v ffmpeg >/dev/null || { echo "Use a .wav file, or install ffmpeg to convert $src" >&2; exit 1; }; ffmpeg -loglevel error -y -i "$src" -ac 1 -ar 24000 "$DEST/$id.wav" ;; esac
    extra="" ;;
  *) usage ;;
esac

python3 - "$DEST/voices.json" "$id" "$name" "$id.wav" "$ref_text" "$SEED" "$extra" "$speaker" <<'PY'
import json, os, sys
path, vid, name, wav, ref_text, seed, description, speaker = sys.argv[1:9]
data = json.load(open(path)) if os.path.exists(path) else {"voices": []}
voices = [v for v in data.get("voices", []) if v.get("id") != vid]
entry = {"id": vid, "name": name, "ref_audio": wav, "ref_text": ref_text, "seed": int(seed), "cfg_scale": 1.0}
if description: entry["description"] = description
if speaker: entry["pocket_speaker"] = speaker   # (its browser voices are the catalog voice itself)
voices.append(entry)
data["voices"] = voices
json.dump(data, open(path, "w"), indent=2, ensure_ascii=False)
print(f"Added '{name}' ({vid}) to {path}: {len(voices)} voice(s).")
PY
if [ -n "$BUNDLES" ] && [ -n "$API" ]; then
  export_voice "$id"
fi
