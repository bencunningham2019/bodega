from difflib import SequenceMatcher
import re
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from db import Sku, SkuAlias


def norm(value: Optional[str]) -> str:
    text = re.sub(r"[-_]+", " ", (value or "").lower())
    text = re.sub(r"[^a-z0-9.\s]", " ", text)
    return " ".join(text.split())


def sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def sku_query_text(brand: str, product_name: str, variant: Optional[str], size: Optional[str]) -> str:
    brand_n = norm(brand)
    product_n = norm(product_name)
    variant_n = norm(variant)
    size_n = norm(size)
    parts = [p for p in [brand_n] if p]
    if product_n and product_n != brand_n:
        parts.append(product_n)
    if variant_n and variant_n not in {brand_n, product_n}:
        parts.append(variant_n)
    if size_n:
        parts.append(size_n)
    return " ".join(parts)


def _variant_tokens(text: str) -> set[str]:
    tokens = set(norm(text).split())
    aliases = {
        "zero": {"zero", "sugarfree", "sugar", "free", "diet", "light"},
        "sugarfree": {"zero", "sugarfree", "sugar", "free", "diet"},
    }
    expanded = set(tokens)
    if "sugar" in tokens and "free" in tokens:
        expanded.update(aliases["sugarfree"])
    if "zero" in tokens:
        expanded.update(aliases["zero"])
    return expanded


def score_candidate(
    brand: str,
    product_name: str,
    variant: Optional[str],
    size: Optional[str],
    candidate: dict[str, Any],
) -> float:
    brand_n = norm(brand)
    product_n = norm(product_name)
    variant_n = norm(variant)
    size_n = norm(size)
    cand_brand = norm(candidate.get("brand"))
    cand_name = norm(candidate.get("product_name"))
    cand_qty = norm(candidate.get("quantity"))
    cand_search = norm(candidate.get("search_text") or f"{cand_brand} {cand_name} {cand_qty}")

    brand_score = max(sim(brand_n, cand_brand), sim(brand_n, cand_search))
    if brand_n and brand_n not in cand_search and brand_score < 0.72:
        return 0.0

    query = sku_query_text(brand, product_name, variant, size)
    name_score = max(sim(product_n, cand_name), sim(query, cand_search))

    query_variants = _variant_tokens(" ".join(p for p in [product_n, variant_n] if p))
    cand_variants = _variant_tokens(cand_search)
    variant_markers = {"zero", "sugarfree", "diet", "cherry", "orange", "lemon"}
    query_marks = query_variants & variant_markers
    cand_marks = cand_variants & variant_markers
    variant_score = 1.0
    if query_marks:
        variant_score = 1.0 if query_marks <= cand_marks or query_marks & cand_marks else 0.35
        # Sugar-free / zero must not collapse into the regular SKU.
        wants_diet = bool(query_marks & {"zero", "sugarfree", "diet"})
        cand_diet = bool(cand_marks & {"zero", "sugarfree", "diet"})
        if wants_diet != cand_diet:
            variant_score = 0.2

    size_score = 0.5
    if size_n and cand_qty:
        size_score = 1.0 if size_n in cand_qty or cand_qty in size_n or sim(size_n, cand_qty) > 0.7 else 0.4

    return round(0.4 * brand_score + 0.35 * name_score + 0.2 * variant_score + 0.05 * size_score, 4)


def best_match(
    brand: str,
    product_name: str,
    variant: Optional[str],
    size: Optional[str],
    candidates: list[dict[str, Any]],
    threshold: float = 0.62,
) -> Optional[dict[str, Any]]:
    ranked = []
    for candidate in candidates:
        score = score_candidate(brand, product_name, variant, size, candidate)
        if score >= threshold:
            ranked.append((score, candidate))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[0], reverse=True)
    score, candidate = ranked[0]
    return {"sku": candidate, "score": score}


def sku_to_dict(sku: Sku) -> dict[str, Any]:
    return {
        "id": sku.id,
        "off_code": sku.off_code,
        "brand": sku.brand,
        "product_name": sku.product_name,
        "quantity": sku.quantity,
        "categories": sku.categories,
        "image_front_url": sku.image_front_url,
        "nutriments": sku.nutriments,
        "search_text": sku.search_text,
        "source": sku.source,
    }


def load_candidates(session: Session, brand: str, limit: int = 40) -> list[dict[str, Any]]:
    brand_n = norm(brand)
    rows = session.scalars(select(Sku)).all()
    aliases = session.scalars(select(SkuAlias)).all()
    alias_by_sku: dict[int, list[str]] = {}
    for alias in aliases:
        alias_by_sku.setdefault(alias.sku_id, []).append(alias.alias)

    candidates = []
    for sku in rows:
        payload = sku_to_dict(sku)
        extra = " ".join(alias_by_sku.get(sku.id, []))
        payload["search_text"] = f"{sku.search_text} {extra}".strip()
        if not brand_n or brand_n in norm(payload["search_text"]) or sim(brand_n, norm(sku.brand)) >= 0.72:
            candidates.append(payload)
        if len(candidates) >= limit and brand_n:
            # Keep scanning a bit for better brand hits, but cap work.
            if len(candidates) >= limit * 3:
                break
    return candidates
