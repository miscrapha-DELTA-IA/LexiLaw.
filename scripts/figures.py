"""Generate the eleven analytical figures from the archived numeric inputs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--font-dir", type=Path, help="Directory containing the Liberation Sans TTF files")
args = parser.parse_args()
env = os.environ.copy()
if args.font_dir:
    env["LEXILAW_FONT_DIR"] = str(args.font_dir.resolve())
for script in ["representation_figures.py", "robustness_figures.py", "vocabulary_figure.py"]:
    subprocess.run([sys.executable, str(Path(__file__).with_name(script))], check=True, env=env)

