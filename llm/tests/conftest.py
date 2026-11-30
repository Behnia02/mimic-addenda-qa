import sys
from pathlib import Path

# make "import core..." work when running pytest from the repo root or from llm/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
