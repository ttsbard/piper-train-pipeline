#!/usr/bin/env python3
import csv
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

root = Path("/workspace/loca_tts")
event = next((root / "training").rglob("events.out.tfevents.*"))
out = root / "export" / "tensorboard"
out.mkdir(parents=True, exist_ok=True)

acc = EventAccumulator(str(event), size_guidance={"scalars": 0})
acc.Reload()
tags = acc.Tags().get("scalars", [])

for tag in tags:
    values = acc.Scalars(tag)
    safe = tag.replace("/", "_").replace(" ", "_")
    with (out / f"{safe}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["wall_time", "step", "value"])
        writer.writerows((v.wall_time, v.step, v.value) for v in values)
    if plt is not None:
        plt.figure(figsize=(14, 6))
        plt.plot([v.step for v in values], [v.value for v in values], linewidth=0.8)
        plt.title(tag)
        plt.xlabel("step")
        plt.ylabel("value")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(out / f"{safe}.png", dpi=150)
        plt.close()

print(f"Exported {len(tags)} scalar series to {out}")
print("Tags:", ", ".join(tags))
