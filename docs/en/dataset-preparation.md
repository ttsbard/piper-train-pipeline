# Dataset Preparation and Voice Profiles

Main quick start: [README](../../README.md#english)

`03_prepare_dataset.py` prepares a training dataset in `datasets/<dataset_id>/` without modifying your source files:
- **Generate from a short voice sample (`generate`)** — synthesizes a clean training set with VoxCPM2 from 10–30 seconds of reference audio.
- **Import an existing dataset (`import`)** — copies and normalizes an external `metadata.csv` + `wavs/` collection.

## Preparing a voice profile for generation

A ready-to-edit template is provided in `voices/my_voice/` (or copy `configs/voices/example.yaml` to `voices/<voice_id>/voice.yaml` for additional voices):

```text
voices/my_voice/
├── voice.yaml
└── references/
    ├── ref_01.wav
    └── ref_01.txt
```

1. Put a clean, noise-free recording (`10–30 s`, single speaker, no background music or echo) into `voices/my_voice/references/ref_01.wav`.
2. Put the **exact** UTF-8 transcript of what is spoken in that clip into `voices/my_voice/references/ref_01.txt`.
3. Ensure `voice_id` in `voice.yaml` matches the voice name (e.g. `my_voice`).

### Converting MP3 or other formats to WAV

If your reference recording is an MP3/M4A/FLAC file, convert it to mono PCM16 24 kHz WAV first:

```powershell
python scripts/02_convert_reference.py --input voices/my_voice/references/sample.mp3 --output voices/my_voice/references/ref_01.wav
```

`02_convert_reference.py` runs on the Python standard library (no venv required) and looks for `ffmpeg` in `FFMPEG_PATH` (from `.env`) or system `PATH`. Existing output WAV files are not overwritten unless `--force` is passed. FFmpeg is not needed if your reference is already a WAV file.

### Multiple reference clips

You can list multiple reference clips **of the same person** in `voice.yaml`:
- `reference_strategy: "first"` — uses the first clip for every phrase.
- `reference_strategy: "round_robin"` — cycles across your clips phrase by phrase.

Do not mix different people inside one profile; create separate folders (`voices/alice/`, `voices/bob/`) for different speakers.

## Generating and resuming a dataset

```powershell
python scripts/03_prepare_dataset.py --voice my_voice
python scripts/04_validate_dataset.py --dataset my_voice-ru-v1
```

- When `--voice my_voice` is passed, `--source generate` and the output folder `datasets/my_voice-ru-v1/` are selected automatically (pass `--dataset <name>` to override).
- Each generated WAV is hashed in `manifest.json`. If you interrupt generation with `Ctrl+C` and re-run the same command, verified WAVs are kept and generation resumes from the remaining phrases.
- If you change the reference audio, transcript, generation parameters, or corpus path, choose a new `--dataset` ID (e.g. `my_voice-ru-v2`) or delete the old dataset folder.

## Text corpora

Shared Russian corpora live in `resources/corpora/ru/`:
- `resources/corpora/ru/train.txt` — **351 unique Russian sentences** (~20–25 minutes of generated audio; default in `voices/my_voice/voice.yaml`).
- `resources/corpora/ru/demo.txt` — **20 sentences** for a fast end-to-end test of generation and pipeline wiring.
- `resources/corpora/ru/eval.txt` — held-out evaluation sentences synthesized automatically during export.

You can point `corpus` in `voice.yaml` to your own plain-text file (one sentence per line, UTF-8) or CSV (`id,text`). For best voice quality, expanding the training corpus to 1,000+ diverse sentences is recommended.

## Importing an external WAV dataset

If you already have studio recordings or an external synthetic dataset (`metadata.csv` with `id|text` or `id,text` lines plus `wavs/<id>.wav`):

```powershell
python scripts/03_prepare_dataset.py --source import --input E:/my-recordings --voice my_voice --dataset my_voice-import-v1
python scripts/04_validate_dataset.py --dataset my_voice-import-v1
```

## Validation and splits

`04_validate_dataset.py` verifies every WAV file (readable header, mono PCM16, 22,050 Hz sample rate by default, non-zero duration, clipping warnings, and metadata alignment), writes `reports/validation.json`, and locks deterministic `splits/train.txt`, `val.txt`, and `test.txt` (~80% / 10% / 10%, `seed=42`, grouping identical texts together). Always listen to a few generated WAV files to confirm speech clarity before starting a long training run.
