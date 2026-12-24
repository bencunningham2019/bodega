import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Optional

from sqlalchemy.orm import Session

from api.db import Scan, Sighting, Sku, database_url, make_session_factory
from api.match import best_match, load_candidates, norm, sku_query_text
from api.off_client import build_query, search_products
from api.quality import assess_image
from api.image import bytes_to_data_url, sniff_image_mime
from api.vision import Beverage, ShelfScan, analyze_with_usage, format_beverage, format_usage


CONFIDENCE_FLOOR = 0.75
Analyzer = Callable[..., tuple[ShelfScan, dict[str, Any]]]


def resolve_analyzer(name: Optional[str] = None) -> Analyzer:
    selected = (name or "grok").strip().lower()
    if selected in {"", "grok", "xai"}:
        return analyze_with_usage
    if selected in {"claude", "anthropic"}:
        from api.claude_vision import analyze_for_scan

        return analyze_for_scan
    raise ValueError(f"Unknown analyzer {name!r}; use grok or claude")


def needs_escalation(scan: ShelfScan, quality_status: str) -> bool:
    if quality_status == "warn":
        return True
    if not scan.beverages:
        return True
    confidences = [b.confidence for b in scan.beverages]
    avg = sum(confidences) / len(confidences)
    weak = sum(1 for c in confidences if c < CONFIDENCE_FLOOR)
    return avg < CONFIDENCE_FLOOR or weak >= max(1, len(confidences) // 2)


def analyze_cascade(
    image_url: str,
    quality_status: str,
    analyzer=analyze_with_usage,
) -> tuple[ShelfScan, dict[str, Any], str]:
    scan, usage = analyzer(image_url, reasoning_effort="low")
    effort = "low"
    passes = [
        {
            "cascade_effort": "low",
            "discarded": False,
            "usage": dict(usage),
            "beverages": [b.model_dump() for b in scan.beverages],
        }
    ]
    if needs_escalation(scan, quality_status):
        passes[0]["discarded"] = True
        scan, usage = analyzer(image_url, reasoning_effort="high")
        effort = "high"
        usage = {**usage, "escalated": True}
        passes.append(
            {
                "cascade_effort": "high",
                "discarded": False,
                "usage": dict(usage),
                "beverages": [b.model_dump() for b in scan.beverages],
            }
        )
    else:
        usage = {**usage, "escalated": False}
    usage["cascade_effort"] = effort
    usage.setdefault("reasoning_effort", effort)
    usage["vision_passes"] = passes
    return scan, usage, effort


def _session() -> Optional[Session]:
    url = database_url()
    if not url:
        return None
    try:
        return make_session_factory(url)()
    except Exception as exc:
        print(f"[scan] database unavailable: {exc}")
        return None


def _load_cached_candidates(
    session: Session,
    beverage: Beverage,
    candidate_cache: Optional[dict[str, list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    cache_key = norm(beverage.brand)
    if candidate_cache is not None and cache_key in candidate_cache:
        return candidate_cache[cache_key]
    candidates = load_candidates(
        session,
        beverage.brand,
        product_name=beverage.product_name,
        variant=beverage.variant,
        size=beverage.size,
    )
    if candidate_cache is not None:
        candidate_cache[cache_key] = candidates
    return candidates


def match_beverage(
    session: Optional[Session],
    beverage: Beverage,
    candidate_cache: Optional[dict[str, list[dict[str, Any]]]] = None,
    timings: Optional[dict[str, float]] = None,
) -> dict[str, Any]:
    result = {
        "brand": beverage.brand,
        "product_name": beverage.product_name,
        "variant": beverage.variant,
        "size": beverage.size,
        "confidence": beverage.confidence,
        "category": beverage.category.value,
        "container": beverage.container,
        "match_status": "unmatched",
        "match_score": None,
        "sku": None,
        "off_reason": None,
    }
    candidates: list[dict[str, Any]] = []
    catalog_t0 = time.perf_counter()
    if session is not None:
        try:
            candidates = _load_cached_candidates(session, beverage, candidate_cache)
        except Exception as exc:
            result["off_reason"] = f"db_error:{exc}"
            candidates = []

    hit = best_match(
        beverage.brand,
        beverage.product_name,
        beverage.variant,
        beverage.size,
        candidates,
    )
    if timings is not None:
        timings["catalog_match_s"] = timings.get("catalog_match_s", 0.0) + (
            time.perf_counter() - catalog_t0
        )
    if hit:
        result["match_status"] = "hit"
        result["match_score"] = hit["score"]
        result["sku"] = hit["sku"]
        return result

    off_t0 = time.perf_counter()
    query = build_query(beverage.brand, beverage.product_name, beverage.variant)
    off = search_products(query)
    if off.get("skipped"):
        result["match_status"] = "off_skipped"
        result["off_reason"] = off.get("reason")
        if timings is not None:
            timings["off_fallback_s"] = timings.get("off_fallback_s", 0.0) + (
                time.perf_counter() - off_t0
            )
        return result

    products = off.get("products") or []
    if session is not None:
        for product in products:
            if not product.get("off_code"):
                continue
            existing = session.query(Sku).filter_by(off_code=product["off_code"]).one_or_none()
            if existing is None:
                session.add(
                    Sku(
                        off_code=product["off_code"],
                        brand=product.get("brand"),
                        product_name=product.get("product_name"),
                        quantity=product.get("quantity"),
                        categories=product.get("categories"),
                        image_front_url=product.get("image_front_url"),
                        nutriments=product.get("nutriments"),
                        search_text=product.get("search_text")
                        or sku_query_text(
                            product.get("brand") or "",
                            product.get("product_name") or "",
                            None,
                            product.get("quantity"),
                        ),
                        source="api",
                    )
                )
        session.commit()
        if candidate_cache is not None:
            candidate_cache.pop(norm(beverage.brand), None)
        catalog = _load_cached_candidates(session, beverage, candidate_cache)
        seen = {item.get("off_code") for item in catalog}
        candidates = list(catalog)
        for product in products:
            code = product.get("off_code")
            if code and code not in seen:
                candidates.append(product)
                seen.add(code)
    else:
        candidates = products

    hit = best_match(
        beverage.brand,
        beverage.product_name,
        beverage.variant,
        beverage.size,
        candidates,
    )
    if hit:
        result["match_status"] = "api"
        result["match_score"] = hit["score"]
        result["sku"] = hit["sku"]
    if timings is not None:
        timings["off_fallback_s"] = timings.get("off_fallback_s", 0.0) + (
            time.perf_counter() - off_t0
        )
    return result


def persist_scan(
    session: Session,
    photo_path: Optional[str],
    photo_hash: str,
    quality: dict[str, Any],
    route_tier: str,
    usage: dict[str, Any],
    matches: list[dict[str, Any]],
) -> None:
    scan = Scan(
        photo_path=photo_path,
        photo_hash=photo_hash,
        quality=quality,
        route_tier=route_tier,
        model=usage.get("model"),
        reasoning_effort=usage.get("reasoning_effort"),
        usage=usage,
    )
    session.add(scan)
    session.flush()
    for item in matches:
        sku = item.get("sku") or {}
        session.add(
            Sighting(
                scan_id=scan.id,
                brand=item.get("brand"),
                product_name=item.get("product_name"),
                variant=item.get("variant"),
                size=item.get("size"),
                confidence=item.get("confidence"),
                sku_id=sku.get("id"),
                match_score=item.get("match_score"),
                match_status=item.get("match_status") or "unmatched",
            )
        )
    session.commit()


def run_scan(
    data: bytes,
    mime: str = "image/jpeg",
    photo_path: Optional[str] = None,
    analyzer=analyze_with_usage,
) -> dict[str, Any]:
    wall_t0 = time.perf_counter()
    timings: dict[str, Any] = {
        "quality_s": 0.0,
        "image_encode_s": 0.0,
        "vision_passes": [],
        "catalog_match_s": 0.0,
        "off_fallback_s": 0.0,
        "persist_s": 0.0,
        "db_connect_s": 0.0,
        "wall_s": 0.0,
    }

    quality_t0 = time.perf_counter()
    quality = assess_image(data)
    timings["quality_s"] = round(time.perf_counter() - quality_t0, 4)
    photo_hash = hashlib.sha256(data).hexdigest()
    if quality["status"] == "reject":
        timings["wall_s"] = round(time.perf_counter() - wall_t0, 4)
        return {
            "quality": quality,
            "beverages": [],
            "matches": [],
            "usage": None,
            "route_tier": "reject",
            "rejected": True,
            "timings": timings,
        }

    encode_t0 = time.perf_counter()
    mime = sniff_image_mime(data, mime)
    data_url = bytes_to_data_url(data, mime)
    timings["image_encode_s"] = round(time.perf_counter() - encode_t0, 4)

    vision_passes: list[dict[str, Any]] = []

    def timed_analyzer(image_url: str, reasoning_effort: Optional[str] = None, **kwargs):
        pass_t0 = time.perf_counter()
        scan_result, pass_usage = analyzer(
            image_url, reasoning_effort=reasoning_effort, **kwargs
        )
        pass_wall = round(time.perf_counter() - pass_t0, 4)
        pass_usage = {**pass_usage, "pass_wall_s": pass_wall}
        vision_passes.append(
            {
                "cascade_effort": reasoning_effort,
                "model_effort": pass_usage.get("reasoning_effort"),
                "wall_s": pass_wall,
                "elapsed_s": pass_usage.get("elapsed_s"),
            }
        )
        return scan_result, pass_usage

    scan, usage, effort = analyze_cascade(
        data_url, quality["status"], analyzer=timed_analyzer
    )
    timings["vision_passes"] = vision_passes

    db_t0 = time.perf_counter()
    session = _session()
    timings["db_connect_s"] = round(time.perf_counter() - db_t0, 4)
    matches = []
    candidate_cache: dict[str, list[dict[str, Any]]] = {}
    match_timings = {"catalog_match_s": 0.0, "off_fallback_s": 0.0}
    persist_error = None
    try:
        for beverage in scan.beverages:
            matches.append(
                match_beverage(session, beverage, candidate_cache, timings=match_timings)
            )
        timings["catalog_match_s"] = round(match_timings["catalog_match_s"], 4)
        timings["off_fallback_s"] = round(match_timings["off_fallback_s"], 4)
        if session is not None:
            persist_t0 = time.perf_counter()
            persist_scan(session, photo_path, photo_hash, quality, effort, usage, matches)
            timings["persist_s"] = round(time.perf_counter() - persist_t0, 4)
    except Exception as exc:
        persist_error = str(exc)
        print(f"[scan] persist/match failed: {exc}")
        timings["catalog_match_s"] = round(match_timings["catalog_match_s"], 4)
        timings["off_fallback_s"] = round(match_timings["off_fallback_s"], 4)
        if not matches:
            matches = [
                {
                    "brand": b.brand,
                    "product_name": b.product_name,
                    "variant": b.variant,
                    "size": b.size,
                    "confidence": b.confidence,
                    "match_status": "unmatched",
                    "sku": None,
                }
                for b in scan.beverages
            ]
    finally:
        if session is not None:
            session.close()

    timings["wall_s"] = round(time.perf_counter() - wall_t0, 4)
    result = {
        "quality": quality,
        "beverages": [b.model_dump() for b in scan.beverages],
        "matches": matches,
        "usage": usage,
        "route_tier": effort,
        "rejected": False,
        "timings": timings,
    }
    if persist_error:
        result["persist_error"] = persist_error
    return result


def main() -> None:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Run the production shelf-scan pipeline.")
    parser.add_argument("photo", nargs="?", default="photos/shelfTest2.jpg")
    parser.add_argument(
        "--analyzer",
        default="grok",
        choices=["grok", "claude"],
        help="Vision analyzer. Production default remains grok.",
    )
    parser.add_argument(
        "--out",
        help="Optional path for the full scan JSON, including timings and matches.",
    )
    args = parser.parse_args()

    path = Path(args.photo)
    data = path.read_bytes()
    result = run_scan(
        data,
        mime=sniff_image_mime(data),
        photo_path=str(path),
        analyzer=resolve_analyzer(args.analyzer),
    )
    print(json.dumps({"quality": result["quality"], "route_tier": result["route_tier"]}, indent=2))
    if result["rejected"]:
        print("Scan rejected. Retake the photo.")
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result, indent=2, default=str) + "\n")
        return
    for bev in result["beverages"]:
        print(
            f"{bev['confidence']:.2f} {bev['brand']} | {bev['product_name']} | "
            f"{bev.get('variant') or '-'} | {bev.get('size') or '-'}"
        )
    out_path = Path("artifacts/last_scan.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps({"beverages": result["beverages"]}, indent=2) + "\n")
    if args.out:
        full_out = Path(args.out)
        full_out.parent.mkdir(parents=True, exist_ok=True)
        full_out.write_text(json.dumps(result, indent=2, default=str) + "\n")
        print(f"Wrote {full_out}")
    if result.get("usage"):
        usage = result["usage"]
        if usage.get("provider") == "claude":
            cost = usage.get("cost_usd")
            cost_str = f"${cost:.6f}" if cost is not None else "n/a"
            print(
                f"Usage ({usage.get('model')}, effort={usage.get('reasoning_effort')}, "
                f"{usage.get('elapsed_s')}s): prompt={usage.get('prompt_tokens')}, "
                f"completion={usage.get('completion_tokens')}, "
                f"total={usage.get('total_tokens')} | cost={cost_str}"
            )
        else:
            print(format_usage(usage))
    if result.get("timings"):
        print(json.dumps({"timings": result["timings"]}, indent=2))
    print(json.dumps(result["matches"], indent=2, default=str))


if __name__ == "__main__":
    main()
