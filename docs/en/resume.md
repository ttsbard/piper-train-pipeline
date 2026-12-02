# Checkpoints and Resuming Training

Main quick start: [README](../../README.md#english)

## Resuming from a checkpoint

Pass the exact run directory printed by `05_train.py`:

```powershell
python scripts/06_resume.py --run runs/my_voice/default/MY_RUN --checkpoint last
```

- `--checkpoint last` selects the latest intact checkpoint inside that specific run (`last.ckpt` or periodic checkpoints) verified by its sidecar SHA256 checksum. Foreign runs and base models are never mixed in.
- You can also select a specific periodic file inside the run, e.g. `--checkpoint checkpoints/periodic/step-000002000.ckpt`.
- Full trainer state is restored: model weights, both VITS optimizers, learning rate schedulers, epoch, and `global_step`.

## Extending training limits or tuning workers on resume

When resuming (including extending an already finished run), you can pass new **total** limits or adjust runtime checkpoint/dataloader settings:

```powershell
python scripts/06_resume.py --run runs/my_voice/default/MY_RUN --checkpoint last --max-epochs 200 --checkpoint-every-steps 500 --num-workers 4
```

- `--max-steps` and `--max-epochs` set the **new overall target** (not the number of extra steps to add).
- `--num-workers` (`>= 0`) and `--checkpoint-every-steps` (`>= 1`) update dataloader worker count and periodic save frequency, recording the change in `resume_history.json`.

## Integrity checks and crash recovery

- **Atomic checkpoints:** every checkpoint is written to a temporary file first and swapped into place atomically alongside its SHA256 digest. If `Ctrl+C` interrupts training cleanly, a final state is saved; after a power loss or hard crash, the previous verified periodic checkpoint remains intact.
- **Dataset lock-in:** resuming verifies the WAV/metadata fingerprint and train/val/test splits. If you changed the dataset, create a new dataset ID and start a fresh `05_train.py` run.
- **Active process lock (`.running`):** prevents accidentally launching two training processes on the same run simultaneously. If a previous process crashed hard and left a stale `.running` file behind, pass `--clear-stale-lock` (it only removes the lock after confirming the recorded PID is no longer alive).
