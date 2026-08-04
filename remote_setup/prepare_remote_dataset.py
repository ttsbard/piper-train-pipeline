#!/usr/bin/env python3
"""Convert the generated CSV metadata to Piper's pipe-delimited format."""

import csv
from pathlib import Path


ROOT = Path("/workspace/loca_tts/dataset_marina_kitagawa_22050")
SOURCE = ROOT / "metadata.csv"
TARGET = ROOT / "metadata.piper.csv"

with SOURCE.open("r", encoding="utf-8", newline="") as src, TARGET.open(
    "w", encoding="utf-8", newline=""
) as dst:
    reader = csv.DictReader(src)
    if reader.fieldnames is None or not {"id", "text"}.issubset(reader.fieldnames):
        raise SystemExit("metadata.csv must contain id,text columns")

    count = 0
    for row in reader:
        utt_id = Path(row["id"].strip()).stem
        text = row["text"].strip().replace("\n", " ")
        if not utt_id or not text:
            continue
        dst.write(f"{utt_id}|{text}\n")
        count += 1

if count == 0:
    raise SystemExit("No usable metadata rows found")

print(f"Prepared {count} Piper metadata rows: {TARGET}")
