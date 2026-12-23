import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from sqlalchemy.orm import Session

from api.db import Scan, Sighting, Sku, database_url, make_session_factory
from api.match import best_match, load_candidates, norm, sku_query_text
from api.off_client import build_query, search_products
from api.quality import assess_image
from api.image import bytes_to_data_url
from api.vision import Beverage, ShelfScan, analyze_with_usage, format_beverage, format_usage


CONFIDENCE_FLOOR = 0.75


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
    if needs_escalation(scan, quality_status):
        scan, usage = analyzer(image_url, reasoning_effort="high")
        effort = "high"
        usage = {**usage, "escalated": True}
    else:
        usage = {**usage, "escalated": False}
    usage["reasoning_effort"] = effort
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
    if hit:
        result["match_status"] = "hit"
        result["match_score"] = hit["score"]
        result["sku"] = hit["sku"]
        return result

    query = build_query(beverage.brand, beverage.product_name, beverage.variant)
    off = search_products(query)
    if off.get("skipped"):
        result["match_status"] = "off_skipped"
        result["off_reason"] = off.get("reason")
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
    quality = assess_image(data)
    photo_hash = hashlib.sha256(data).hexdigest()
    if quality["status"] == "reject":
        return {
            "quality": quality,
            "beverages": [],
            "matches": [],
            "usage": None,
            "route_tier": "reject",
            "rejected": True,
        }

    data_url = bytes_to_data_url(data, mime)
    scan, usage, effort = analyze_cascade(data_url, quality["status"], analyzer=analyzer)
    session = _session()
    matches = []
    candidate_cache: dict[str, list[dict[str, Any]]] = {}
    try:
        for beverage in scan.beverages:
            matches.append(match_beverage(session, beverage, candidate_cache))
        if session is not None:
            persist_scan(session, photo_path, photo_hash, quality, effort, usage, matches)
    except Exception as exc:
        print(f"[scan] persist/match failed: {exc}")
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

    return {
        "quality": quality,
        "beverages": [b.model_dump() for b in scan.beverages],
        "matches": matches,
        "usage": usage,
        "route_tier": effort,
        "rejected": False,
    }


def main() -> None:
    import sys

    photo = sys.argv[1] if len(sys.argv) > 1 else "photos/shelfTest2.jpg"
    path = Path(photo)
    result = run_scan(path.read_bytes(), photo_path=str(path))
    print(json.dumps({"quality": result["quality"], "route_tier": result["route_tier"]}, indent=2))
    if result["rejected"]:
        print("Scan rejected. Retake the photo.")
        return
    for bev in result["beverages"]:
        print(
            f"{bev['confidence']:.2f} {bev['brand']} | {bev['product_name']} | "
            f"{bev.get('variant') or '-'} | {bev.get('size') or '-'}"
        )
    out_path = Path("artifacts/last_scan.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps({"beverages": result["beverages"]}, indent=2) + "\n")
    if result.get("usage"):
        print(format_usage(result["usage"]))
    print(json.dumps(result["matches"], indent=2, default=str))


if __name__ == "__main__":
    main()
