"""Offline integrity and scientific checks for the public research archive."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import re
import subprocess
import sys
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if not __debug__:
    raise RuntimeError("Validation requires Python assertions.")

for line in (ROOT / "SHA256SUMS.txt").read_text("utf-8").splitlines():
    expected, name = line.split("  ", 1)
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name

register = pd.read_csv(ROOT / "data/corpus.csv")
assert register.instrument.is_unique and len(register) == 18 and register.country.nunique() == 10
assert (register.sha256 != register.before_correction_sha256).sum() == 1
assert register.loc[register.sha256 != register.before_correction_sha256, "instrument"].item() == "US_2025"

for row in pd.read_csv(ROOT / "docs/artifact-map.csv").itertuples():
    path = ROOT / row.publication_path
    assert path.is_file()
    if row.distribution == "original bytes":
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row.source_sha256
for row in pd.read_csv(ROOT / "docs/supplement-index.csv").itertuples():
    assert len(pd.read_csv(ROOT / row.distributed_file)) == row.nonempty_data_rows
for row in pd.read_csv(ROOT / "docs/exhibits.csv").fillna("").itertuples():
    if row.renderer_or_check:
        assert (ROOT / row.renderer_or_check).is_file()
    for entry in row.evidence.split("|"):
        if "/" in entry:
            assert (ROOT / entry).is_file()

for notebook in sorted((ROOT / "notebooks").glob("*.ipynb")):
    cells = json.loads(notebook.read_bytes())["cells"]
    for cell in cells:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
            source = "".join(cell["source"])
            ast.parse("\n".join(line for line in source.splitlines() if not line.lstrip().startswith(("!", "%"))))

citation = yaml.safe_load((ROOT / "CITATION.cff").read_bytes())
assert citation["cff-version"] == "1.2.0" and citation["title"] == (ROOT / "README.md").read_text("utf-8").splitlines()[0][2:]
assert [a["family-names"] for a in citation["authors"]] == ["Di Giorgio", "da Silva Reis", "Moreira", "Soares Teles"]
for author in citation["authors"]:
    number = author["orcid"].split("/")[-1].replace("-", "")
    value = 0
    for digit in number[:-1]:
        value = (value + int(digit)) * 2
    assert "0123456789X"[(12 - value % 11) % 11] == number[-1]

for doc in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
    for link in re.findall(r"\[[^\]]*\]\(([^)]+)\)", doc.read_text("utf-8")):
        if "://" not in link:
            assert (doc.parent / link).exists(), link

for program in ["descriptive_tables.py", "reproduce_tables.py"]:
    subprocess.run([sys.executable, str(ROOT / "scripts" / program)], check=True)
generated = list((ROOT / "build/descriptive").glob("*.csv"))
assert len(generated) == 15
for file in generated:
    ref = ROOT / "results/descriptive" / file.name
    if not ref.is_file():
        ref = ROOT / "supplementary" / file.name
    actual = pd.read_csv(file)
    expected = pd.read_csv(ref)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-12, atol=1e-12)
rankings = pd.read_csv(ROOT / "supplementary/pair_rank_changes.csv")
for scope, group in rankings.groupby("scope"):
    for metric, field in [("sbert", "original_rank"), ("centered", "centered_rank")]:
        np.testing.assert_allclose(group[metric].rank(ascending=False), group[field], atol=0, rtol=0)
profile = pd.read_csv(ROOT / "supplementary/Lexical-Profiles.csv")
assert len(profile) == 216 and profile.loc[profile.language != "en", "mentions"].isna().all()
terms = pd.read_csv(ROOT / "supplementary/Topic-Terms.csv")
assert (terms.groupby(["topic", "ranking"]).size() == 15).all() and len(terms) == 300
print("Archive, corpus, citation, notebooks, exhibits, topic weights, 15 descriptive tables and similarity diagnostics verified.")

