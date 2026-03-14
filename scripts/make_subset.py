import json
from pathlib import Path

src = Path(r"D:\project\data\processed\react_train.jsonl")
out = Path(r"D:\project\data\processed\react_train_200.jsonl")

count = 0
with src.open("r", encoding="utf-8") as f_in, out.open("w", encoding="utf-8") as f_out:
    for line in f_in:
        if not line.strip():
            continue
        f_out.write(line)
        count += 1
        if count >= 200:
            break

print(f"Wrote {count} samples to {out}")
