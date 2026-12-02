# Exporting to ONNX / sherpa-onnx and Inference Tuning

Main quick start: [README](../../README.md#english)

## Exporting a trained checkpoint

```powershell
python scripts/07_export.py --run runs/my_voice/default/MY_RUN --checkpoint best --format onnx
python scripts/08_synthesize.py --export exports/my_voice/MY_EXPORT --text "Привет, проверяем обученный голос."
```

- `--checkpoint` accepts `best`, `last`, or a relative checkpoint path inside the run's `checkpoints/` folder. If validation has not saved `best` yet (e.g. after a short `smoke` run), pass `--checkpoint last`.
- Export uses the legacy Torch ONNX exporter (`dynamo=False`), validates the ONNX graph and ONNX Runtime execution, and synthesizes test sentences from `resources/corpora/ru/eval.txt` into `samples/`.
- Only after all checks succeed is the export published to its own directory under `exports/<voice>/<export_id>/`:
  - `model.onnx` and `model.onnx.json` (keep both files together when importing into [TTSBard](https://github.com/ttsbard/TTSBard) or Piper CLI)
  - `config.json` (copy of `model.onnx.json`)
  - `manifest.json` (provenance and SHA256 checksums)
  - `samples/` (control WAV files)

### Optional `sherpa-onnx` bundle

```powershell
python scripts/07_export.py --run runs/my_voice/default/MY_RUN --checkpoint best --format sherpa
```

Adds a `sherpa/` subdirectory containing `model.onnx` with embedded metadata, `tokens.txt`, and `espeak-ng-data/`.
> Note: bundles with `espeak-ng-data/` target the **sherpa-onnx 1.x** frontend. In sherpa-onnx 2.x, espeak phonemization was moved outside the runtime — see the [sherpa-onnx 2.x migration note](https://k2-fsa.github.io/sherpa/onnx/faqs/update-v1.x-to-v2.x-espeak-ng.html).

## Tuning speech speed and expressiveness (`*.onnx.json`)

After exporting, you can adjust the `"inference"` block inside `model.onnx.json` for your voice **without retraining**:

```json
"inference": {
  "noise_scale": 0.667,
  "length_scale": 1.15,
  "noise_w": 0.8
}
```

| Parameter | Effect | Practical tuning |
| --- | --- | --- |
| `length_scale` | **Speech pace** (phoneme duration multiplier). Higher = slower, lower = faster. | Default is `1.0`. If the voice speaks too fast, try **`1.10 – 1.25`**. If it drags words, try `0.85 – 0.95`. Tip: compare the duration of a test phrase against your original reference (`ref_sec / gen_sec` gives a good starting `length_scale`). |
| `noise_scale` | **Timbre & pitch expressiveness**. | Default is `0.667`. Higher (`0.75 – 0.85`) sounds livelier but may add slight breathiness/artifacts; lower (`0.40 – 0.55`) sounds cleaner and more even, though flatter. |
| `noise_w` | **Rhythm & phoneme-duration variability**. | Default is `0.8`. Lower (`0.50 – 0.65`) gives steadier pacing; higher (`0.90 – 1.00`) gives more dynamic (occasionally uneven) rhythm. |

### Player-side tips (TTSBard / Piper / sherpa-onnx)

- **Sentence pauses (`sentence_silence`):** Piper's default pause at periods is very short. If your player supports `sentence_silence` (in seconds), **`0.25 – 0.40`** sounds much more natural.
- **`sherpa-onnx` speed inversion:** `sherpa-onnx` uses `speed = 1 / length_scale` (for example, `speed ≈ 0.85` corresponds to `length_scale ≈ 1.18`).
