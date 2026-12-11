import os
from pathlib import Path
from matplotlib import font_manager


def register_fonts():
    directory = os.environ.get("LEXILAW_FONT_DIR")
    if directory:
        for path in Path(directory).glob("LiberationSans*.ttf"):
            font_manager.fontManager.addfont(path)
    font_manager.findfont("Liberation Sans", fallback_to_default=False)

