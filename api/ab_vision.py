"""A/B compare Grok and Claude vision on the same cooler photo.

This is vision-only on purpose: it scores the drink lists, timing, and cost
without catalog matching or database writes.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from api.claude_vision import analyze_with_usage as claude_analyze
from api.image import to_data_url
from api.score import score
from api.vision import analyze_with_usage as grok_analyze


DEFAULT_GROK_CACHE = {
    "photos/shelfTest3.jpg": Path("/tmp/bodega-main-scans/shelfTest3.json"),
    "photos/shelfTest4.jpg": Path("/tmp/bodega-main-scans/shelfTest4.json"),
    "photos/shelfTest5.jpg": Path("/tmp/bodega-main-scans/shelfTest5.json"),
    "photos/shelfTest6.jpg": Path("/tmp/bodega-main-scans/shelfTest6.json"),
    "photos/shelfTest7.jpg": Path("/tmp/bodega-main-scans/shelfTest7.json"),
    "photos/shelfTest2.jpg": Path("artifacts/last_scan.json"),
}


def _beverages_from_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("beverages"), list):
        return payload["beverages"]
    raise ValueError("Expected a beverage list or an object with a beverages list")


def load_cached_grok(photo: str, explicit: Optional[str] = None) -> Optional[dict[str, Any]]:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    cached = DEFAULT_GROK_CACHE.get(photo)
    if cached is not None:
        candidates.append(cached)
    for path in candidates:
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            beverages = _beverages_from_payload(payload)
            usage = payload.get("usage") if isinstance(payload, dict) else None
            return {
                "source": str(path),
                "beverages": beverages,
                "usage": usage,
                "route_tier": payload.get("route_tier") if isinstance(payload, dict) else None,
                "wall_s": payload.get("_wall_s") if isinstance(payload, dict) else None,
            }
    return None


def summarize_arm(name: str, beverages: list[dict[str, Any]], usage: Optional[dict[str, Any]]) -> dict[str, Any]:
    confidences = [float(item.get("confidence") or 0) for item in beverages]
    return {
        "arm": name,
        "count": len(beverages),
        "avg_confidence": round(sum(confidences) / len(confidences), 3) if confidences else None,
        "with_variant": sum(1 for item in beverages if item.get("variant")),
        "with_size": sum(1 for item in beverages if item.get("size")),
        "below_0_75": sum(1 for value in confidences if value < 0.75),
        "usage": usage,
    }


def compare_lists(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> dict[str, Any]:
    # Treat the first list as the reference so "missed" means Claude omitted a Grok SKU
    # and "hallucinated" means Claude listed something Grok did not.
    result = score(left, right, threshold=0.75)
    return {
        "overlap": len(result["matched"]),
        "only_grok": result["missed"],
        "only_claude": result["hallucinated"],
        "precision_vs_grok": result["precision"],
        "recall_vs_grok": result["recall"],
        "matched": result["matched"],
    }


def run_ab(
    photo: str,
    *,
    reuse_grok: bool = True,
    grok_json: Optional[str] = None,
    claude_effort: str = "medium",
    grok_effort: str = "low",
    truth_path: Optional[str] = None,
) -> dict[str, Any]:
    load_dotenv()
    photo_path = Path(photo)
    if not photo_path.exists():
        raise FileNotFoundError(photo)

    grok_arm: dict[str, Any]
    cached = load_cached_grok(photo, grok_json) if reuse_grok else None
    if cached is not None:
        grok_arm = {
            "provider": "grok",
            "source": cached["source"],
            "fresh": False,
            "beverages": cached["beverages"],
            "usage": cached["usage"],
            "route_tier": cached["route_tier"],
            "wall_s": cached["wall_s"],
        }
    else:
        t0 = time.perf_counter()
        scan, usage = grok_analyze(to_data_url(str(photo_path)), reasoning_effort=grok_effort)
        grok_arm = {
            "provider": "grok",
            "source": "fresh",
            "fresh": True,
            "beverages": [item.model_dump() for item in scan.beverages],
            "usage": usage,
            "route_tier": grok_effort,
            "wall_s": round(time.perf_counter() - t0, 2),
        }

    t1 = time.perf_counter()
    claude_scan, claude_usage = claude_analyze(photo_path, effort=claude_effort)
    claude_arm = {
        "provider": "claude",
        "source": "fresh",
        "fresh": True,
        "beverages": [item.model_dump() for item in claude_scan.beverages],
        "usage": claude_usage,
        "route_tier": claude_effort,
        "wall_s": round(time.perf_counter() - t1, 2),
    }

    comparison = compare_lists(grok_arm["beverages"], claude_arm["beverages"])
    report: dict[str, Any] = {
        "photo": photo,
        "grok": grok_arm,
        "claude": claude_arm,
        "summaries": {
            "grok": summarize_arm("grok", grok_arm["beverages"], grok_arm.get("usage")),
            "claude": summarize_arm("claude", claude_arm["beverages"], claude_arm.get("usage")),
        },
        "comparison": comparison,
    }

    if truth_path:
        truth = _beverages_from_payload(json.loads(Path(truth_path).read_text(encoding="utf-8")))
        report["vs_truth"] = {
            "grok": score(truth, grok_arm["beverages"]),
            "claude": score(truth, claude_arm["beverages"]),
        }
    return report


def _print_report(report: dict[str, Any]) -> None:
    grok = report["summaries"]["grok"]
    claude = report["summaries"]["claude"]
    print(f"Photo: {report['photo']}")
    print(
        f"Grok   n={grok['count']} avg_conf={grok['avg_confidence']} "
        f"variants={grok['with_variant']} sizes={grok['with_size']} "
        f"source={report['grok']['source']}"
    )
    print(
        f"Claude n={claude['count']} avg_conf={claude['avg_confidence']} "
        f"variants={claude['with_variant']} sizes={claude['with_size']} "
        f"wall={report['claude']['wall_s']}s"
    )
    cmp_ = report["comparison"]
    print(
        f"Overlap {cmp_['overlap']} | only Grok {len(cmp_['only_grok'])} | "
        f"only Claude {len(cmp_['only_claude'])}"
    )
    if report.get("vs_truth"):
        for arm in ("grok", "claude"):
            item = report["vs_truth"][arm]
            print(
                f"{arm} vs truth: precision={item['precision']:.1%} "
                f"recall={item['recall']:.1%} "
                f"missed={len(item['missed'])} extra={len(item['hallucinated'])}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="A/B Grok vs Claude Opus vision on one cooler photo.")
    parser.add_argument("photo", nargs="?", default="photos/shelfTest3.jpg")
    parser.add_argument("--fresh-grok", action="store_true", help="Re-run Grok instead of reusing a cached scan.")
    parser.add_argument("--grok-json", help="Path to a cached Grok scan JSON.")
    parser.add_argument("--claude-effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--grok-effort", default="low", choices=["low", "high"])
    parser.add_argument("--truth", help="Optional ground-truth JSON, e.g. eval/ground_truth.json for shelfTest2.")
    parser.add_argument("--out", default="artifacts/ab/last_ab.json")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned A/B inputs and exit without calling either API.",
    )
    args = parser.parse_args()

    if args.dry_run:
        cached = None if args.fresh_grok else load_cached_grok(args.photo, args.grok_json)
        print(
            json.dumps(
                {
                    "photo": args.photo,
                    "photo_exists": Path(args.photo).exists(),
                    "reuse_grok": cached is not None,
                    "grok_source": None if cached is None else cached["source"],
                    "claude_model": "claude-opus-5-6",
                    "claude_effort": args.claude_effort,
                    "truth": args.truth,
                    "note": "Dry run only. No API calls.",
                },
                indent=2,
            )
        )
        return

    report = run_ab(
        args.photo,
        reuse_grok=not args.fresh_grok,
        grok_json=args.grok_json,
        claude_effort=args.claude_effort,
        grok_effort=args.grok_effort,
        truth_path=args.truth,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    _print_report(report)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
