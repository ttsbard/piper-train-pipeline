# User Documentation

**[Main README](../../README.md#english) | [На русском](../ru/README.md)**

- [Environment setup](environment-setup.md) — Python 3.11/3.12 profiles, C++ build tools for `monotonic_align`, CUDA, model downloads, and offline mode.
- [Dataset preparation](dataset-preparation.md) — voice profile setup, MP3-to-WAV conversion, VoxCPM2 dataset generation, corpora, and importing external datasets.
- [Training and TensorBoard](training.md) — experiment presets, CLI overrides, deterministic splits, and TensorBoard monitoring.
- [Checkpoints and resume](resume.md) — continuing interrupted runs, extending epoch/step limits, and crash recovery.
- [Export and inference tuning](export-and-tuning.md) — exporting to `.onnx` and `sherpa-onnx`, test synthesis, and tuning speech pace (`length_scale`) and expressiveness.
- [Pipeline configuration](pipeline-configuration.md) — `.env` variables, external virtual environments, and custom storage paths.
- [Voice time tracking](time-tracking.md) — inspecting active generation, training, and export duration per voice.

Research notes in [`docs/research/`](../research/README.md) are maintained in Russian and are not required for ordinary usage.
