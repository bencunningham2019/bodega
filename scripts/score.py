"""Score a scan JSON file against ground-truth labels."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.score import main

if __name__ == "__main__":
    main()
