import sys
from pathlib import Path

# Run from anywhere without installing: the plugin package beside this folder, and model_serving/ for amphionlive1.
HERE = Path(__file__).resolve().parent
for path in (HERE.parent, HERE.parents[1]):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
