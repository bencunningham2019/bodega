"""A/B compare Grok and Claude vision on the same cooler photo."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.ab_vision import main

if __name__ == "__main__":
    main()
