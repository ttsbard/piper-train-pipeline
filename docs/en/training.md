# Training and TensorBoard

Main quick start: [README](../../README.md#english) · Resuming runs: [Checkpoints and resume](resume.md)

## Starting a training run

```powershell
python scripts/05_train.py --voice my_voice --dataset my_voice-ru-v1 --experiment default
```

For a fast technical verification (only a few steps to confirm your GPU, environment, and dataset wiring work end to end):

```powershell
python scripts/05_train.py --voice my_voice --dataset my_voice-ru-v1 --experiment smoke
```

> `smoke` only verifies the pipeline — a model trained for a few steps will not sound good yet. Use `--experiment default` for real voice training.

Each call to `05_train.py` starts a fresh fine-tune from the base Piper `.ckpt` (initializing fresh optimizer states and step counters) and creates an isolated run directory:

```text
runs/<voice>/<experiment>/<run_id>/
```

Inside the run directory you will find `resolved_config.yaml`, `run.json`, the generated Piper `config.json` and phoneme map, logs, and `checkpoints/`. To resume an existing run instead of starting over from the base model, use `06_resume.py`. Each saved `.ckpt` file is ~0.8–1.0 GB, so a full `default` run typically uses **~6–13 GB** of disk space in `runs/` (while the generated dataset in `datasets/` is ~65 MB and the final `.onnx` export in `exports/` is ~65–150 MB).

## Experiment configuration and CLI overrides

Experiments are defined in `configs/experiments/<name>.yaml` (`default.yaml` and `smoke.yaml`). To customize hyperparameters permanently, copy `configs/experiments/default.yaml` to a new file (e.g. `configs/experiments/long.yaml`) and pass `--experiment long`.

Key parameters:
- `batch_size`, `num_workers`, `precision`
- `max_epochs`, `max_steps` (`-1` disables the step limit; note that VITS uses two optimizers, so PyTorch Lightning's `global_step` increments per optimizer step)
- `learning_rate`, `learning_rate_d`
- `checkpoint_every_steps`, `keep_periodic`, `keep_best`, `monitor`, `monitor_mode`

Common overrides can also be passed directly on the command line: `--batch-size`, `--max-steps`, `--max-epochs`, `--device`.

Training uses the deterministic `splits/{train,val,test}.txt` produced by `04_validate_dataset.py` rather than random per-run splitting, and caches preprocessed features keyed by dataset fingerprint. Validation loss helps select checkpoints, but **listening to synthesized audio** is always the final measure of voice quality.

## TensorBoard monitoring

`05_train.py` and `06_resume.py` launch TensorBoard automatically and print its local URL before training begins (starting from `TENSORBOARD_PORT=6006` and trying the next 29 ports if busy; active process details are saved in `tensorboard.json`).

- Logs: `logs/train.log` and `logs/tensorboard-process.log` inside the run directory.
- On a remote server, forward the printed port over SSH: `ssh -L 6006:127.0.0.1:6006 user@host`.
- TensorBoard stays running after training finishes so you can inspect curves. To stop the dashboard for a run:

```powershell
python scripts/06_resume.py --run runs/my_voice/default/MY_RUN --stop-dashboard
```
