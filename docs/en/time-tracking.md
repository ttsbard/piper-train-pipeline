# Voice Time Tracking

Main quick start: [README](../../README.md#english)

Pipeline stages automatically record active execution sessions per voice (reference conversion when `--voice` is given, dataset generation, validation, training, resuming, export, and test synthesis). Idle pauses between commands are not counted.

```powershell
python scripts/10_voice_report.py --voice my_voice
python scripts/10_voice_report.py --all
python scripts/10_voice_report.py --voice my_voice --format json
```

`10_voice_report.py` uses only the Python standard library and works without activating a virtual environment. Optional `--run <run_id>` and `--dataset <dataset_id>` filters scope the report to a specific artifact.

## Where session logs are stored

Configured by `TIMING_DIR=./logs/timing` in `.env`:

```text
logs/timing/
├── voices/<voice_id>/<session_id>.json
└── project/<session_id>.json
```

Each process writes its own atomic JSON session file with periodic heartbeats, preventing concurrent runs from overwriting each other. Session logs stay local (excluded from Git) and contain no transcripts or secrets.

## Reading the summary

- **Training time** reflects wall-clock duration of `05_train.py` and `06_resume.py` sessions (including preprocessing, model loading, validation, and checkpoint saves), excluding background TensorBoard uptime after training exits.
- **Generation metrics** count newly synthesized WAV files and audio seconds in each session to compute stage RTF (`generation_seconds / new_audio_seconds`). Skipping already completed WAVs on resume does not inflate synthesized audio duration.
- Interrupted or crashed runs preserve a confirmed lower-bound duration up to the last monotonic heartbeat and are listed separately from completed runs.
