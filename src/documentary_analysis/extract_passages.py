"""Recover focal lines from a controlled directory of hash-matched analytical texts."""
import argparse
import csv
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("texts", type=Path)
parser.add_argument("output", type=Path, help="New CSV in a controlled location outside the repository")
args = parser.parse_args()
if args.output.resolve().is_relative_to(root):
    parser.error("Store excerpt-bearing output outside the public repository.")
with (root / "data/corpus.csv").open(encoding="utf-8", newline="") as stream:
    digests = {r["instrument"]: r["sha256"] for r in csv.DictReader(stream)}
with (root / "supplementary/Comparative-Passages-corrected.csv").open(encoding="utf-8-sig", newline="") as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    identifier = row["instrument"]
    source = (args.texts / (identifier + ".txt")).read_bytes()
    if hashlib.sha256(source).hexdigest() != digests[identifier]:
        raise ValueError(f"Analytical snapshot mismatch for {identifier}")
    lines = source.decode("utf-8").splitlines()
    start, stop = int(row["first_line"]), int(row["last_line"])
    if not 1 <= start <= stop <= len(lines):
        raise ValueError(f"Invalid line range for {identifier}")
    row["focal_lines"] = "\n".join(lines[start-1:stop])
with args.output.open("x", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

