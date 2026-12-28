"""Run one production scan and write full JSON, including stage timings."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.image import sniff_image_mime
from api.scan import resolve_analyzer, run_scan


def main() -> None:
    parser = argparse.ArgumentParser(description="Timed production scan for Grok or Claude.")
    parser.add_argument("photo")
    parser.add_argument("--analyzer", choices=["grok", "claude"], default="claude")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    path = Path(args.photo)
    data = path.read_bytes()
    started = datetime.now(timezone.utc).isoformat()
    result = run_scan(
        data,
        mime=sniff_image_mime(data),
        photo_path=str(path),
        analyzer=resolve_analyzer(args.analyzer),
    )
    payload = {
        "photo": str(path),
        "analyzer": args.analyzer,
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "fresh": True,
        **result,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    timings = result.get("timings") or {}
    usage = result.get("usage") or {}
    print(
        f"{args.analyzer} {path}: drinks={len(result.get('beverages') or [])} "
        f"route={result.get('route_tier')} wall={timings.get('wall_s')}s "
        f"model={usage.get('model')} effort={usage.get('reasoning_effort')} "
        f"cost={usage.get('cost_usd')}"
    )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
