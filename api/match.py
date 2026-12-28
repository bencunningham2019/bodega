from difflib import SequenceMatcher
import re
import unicodedata
from typing import Any, Optional

from sqlalchemy import exists, or_, select, text
from sqlalchemy.orm import Session

from api.db import Sku, SkuAlias

CANDIDATE_CAP_MULTIPLIER = 3
WIDEN_IF_FEWER_THAN = 5
PG_BRAND_SIMILARITY = 0.3
BRAND_SIMILARITY_MIN = 0.90
MATCH_THRESHOLD = 0.62

DIET_TOKENS = {"zero", "sugar", "free", "sugarfree", "diet", "light"}
SIZE_TOKENS = {
    "fl",
    "oz",
    "ml",
    "l",
    "ltr",
    "liter",
    "litre",
    "litres",
    "liters",
}
STOP_TOKENS = DIET_TOKENS | SIZE_TOKENS | {
    "soda",
    "sodas",
    "drink",
    "drinks",
    "prebiotic",
    "probiotic",
    "sparkling",
    "energy",
    "juice",
    "water",
    "tea",
    "coffee",
    "organic",
    "natural",
    "original",
    "classic",
    "beverage",
    "beverages",
    "the",
    "and",
    "with",
    "of",
    "a",
    "an",
    "or",
    "can",
    "bottle",
    "carton",
    "flavor",
    "flavour",
    "unreadable",
    "partly",
    "hidden",
    "appears",
    "label",
}


def fold_accents(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def norm(value: Optional[str]) -> str:
    text = fold_accents(value or "").lower()
    text = re.sub(r"[-_]+", " ", text)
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


def _is_size_token(token: str) -> bool:
    return token in SIZE_TOKENS or any(ch.isdigit() for ch in token)


def flavor_tokens(*parts: Optional[str], brand: str = "") -> list[str]:
    brand_tokens = set(norm(brand).split())
    found: list[str] = []
    seen: set[str] = set()
    for part in parts:
        for token in norm(part).split():
            if (
                token in STOP_TOKENS
                or token in brand_tokens
                or _is_size_token(token)
            ):
                continue
            if token not in seen:
                seen.add(token)
                found.append(token)
    return found


def query_flavor_tokens(
    brand: str,
    product_name: str,
    variant: Optional[str],
) -> list[str]:
    variant_flavors = flavor_tokens(variant, brand=brand)
    if variant_flavors:
        return variant_flavors
    return flavor_tokens(product_name, brand=brand)


def candidate_flavor_tokens(candidate: dict[str, Any], brand: str = "") -> list[str]:
    cand_brand = candidate.get("brand") or brand
    flavors = flavor_tokens(candidate.get("product_name"), brand=str(cand_brand or ""))
    if flavors:
        return flavors
    return flavor_tokens(
        candidate.get("search_text"),
        brand=str(cand_brand or brand or ""),
    )


def _flavor_token_match(left: str, right: str) -> bool:
    if left == right:
        return True
    shorter, longer = (left, right) if len(left) <= len(right) else (right, left)
    if len(shorter) >= 4 and longer.startswith(shorter):
        return True
    return sim(left, right) >= 0.86


def flavors_agree(query_flavors: list[str], cand_flavors: list[str]) -> bool:
    if not query_flavors:
        return True
    if not cand_flavors:
        return False
    # Catalog names often include the product line plus flavor ("CBD Soda Organic Ginger").
    # Require every detected flavor to appear on the SKU; extra catalog words are allowed.
    return all(
        any(_flavor_token_match(query, cand) for cand in cand_flavors)
        for query in query_flavors
    )


def _brand_in_text(brand_n: str, text_n: str) -> bool:
    if not brand_n or not text_n:
        return False
    return f" {brand_n} " in f" {text_n} "


def brands_agree(brand: str, candidate: dict[str, Any]) -> bool:
    brand_n = norm(brand)
    if not brand_n:
        return True
    cand_brand = norm(candidate.get("brand"))
    cand_search = norm(
        candidate.get("search_text")
        or f"{candidate.get('brand') or ''} {candidate.get('product_name') or ''}"
    )
    if cand_brand and (brand_n == cand_brand or sim(brand_n, cand_brand) >= BRAND_SIMILARITY_MIN):
        return True
    return _brand_in_text(brand_n, cand_search) or _brand_in_text(brand_n, cand_brand)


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

    if not brands_agree(brand, candidate):
        return 0.0
    if not flavors_agree(
        query_flavor_tokens(brand, product_name, variant),
        candidate_flavor_tokens(candidate, brand=brand),
    ):
        return 0.0

    brand_score = max(sim(brand_n, cand_brand), sim(brand_n, cand_search))
    if brand_n and not _brand_in_text(brand_n, cand_search) and brand_score < BRAND_SIMILARITY_MIN:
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
    threshold: float = MATCH_THRESHOLD,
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


def sku_candidate_dict(row: Any) -> dict[str, Any]:
    return {
        "id": row.id,
        "off_code": row.off_code,
        "brand": row.brand,
        "product_name": row.product_name,
        "quantity": row.quantity,
        "search_text": row.search_text,
        "source": row.source,
    }


def _candidate_cap(limit: int) -> int:
    return max(limit * CANDIDATE_CAP_MULTIPLIER, limit)


def _like_pattern(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _passes_brand_gate(brand_n: str, payload: dict[str, Any]) -> bool:
    return brands_agree(brand_n, payload)


def _alias_map(session: Session, sku_ids: list[int]) -> dict[int, list[str]]:
    alias_by_sku: dict[int, list[str]] = {}
    if not sku_ids:
        return alias_by_sku
    aliases = session.scalars(select(SkuAlias).where(SkuAlias.sku_id.in_(sku_ids))).all()
    for alias in aliases:
        alias_by_sku.setdefault(alias.sku_id, []).append(alias.alias)
    return alias_by_sku


def _finalize_candidates(
    session: Session,
    rows: list[Any],
    brand_n: str,
    cap: int,
    merge_aliases: bool = True,
) -> list[dict[str, Any]]:
    alias_by_sku = _alias_map(session, [row.id for row in rows]) if merge_aliases else {}
    candidates: list[dict[str, Any]] = []
    seen: set[int] = set()
    for row in rows:
        if row.id in seen:
            continue
        seen.add(row.id)
        payload = sku_candidate_dict(row)
        extra = " ".join(alias_by_sku.get(row.id, []))
        payload["search_text"] = f"{row.search_text or ''} {extra}".strip()
        if _passes_brand_gate(brand_n, payload):
            candidates.append(payload)
        if len(candidates) >= cap:
            break
    return candidates


_CANDIDATE_COLUMNS = (
    Sku.id,
    Sku.off_code,
    Sku.brand,
    Sku.product_name,
    Sku.quantity,
    Sku.search_text,
    Sku.source,
)


def _sqlite_prefetch(
    session: Session,
    brand_n: str,
    query_text: str,
    cap: int,
    widen: bool,
) -> list[Any]:
    stmt = select(*_CANDIDATE_COLUMNS)
    if brand_n:
        pattern = _like_pattern(brand_n)
        alias_hit = exists().where(
            SkuAlias.sku_id == Sku.id,
            SkuAlias.alias.ilike(pattern, escape="\\"),
        )
        clauses = [
            Sku.search_text.ilike(pattern, escape="\\"),
            Sku.brand.ilike(pattern, escape="\\"),
            alias_hit,
        ]
        if widen and query_text:
            for token in query_text.split():
                if len(token) < 3:
                    continue
                token_pattern = _like_pattern(token)
                clauses.append(Sku.search_text.ilike(token_pattern, escape="\\"))
        stmt = stmt.where(or_(*clauses))
    stmt = stmt.limit(cap)
    return list(session.execute(stmt).all())


def _postgres_prefetch(
    session: Session,
    brand: str,
    brand_n: str,
    query_text: str,
    cap: int,
    widen: bool,
) -> list[Any]:
    if not brand_n:
        rows = session.execute(
            text(
                """
                SELECT id, off_code, brand, product_name, quantity, search_text, source
                FROM skus
                ORDER BY id
                LIMIT :cap
                """
            ),
            {"cap": cap},
        ).all()
        return list(rows)

    pattern = _like_pattern(brand_n)
    candidate_sql = """
        SELECT id, off_code, brand, product_name, quantity,
               trim(search_text || ' ' || coalesce((
                    SELECT string_agg(alias, ' ')
                    FROM sku_aliases
                    WHERE sku_id = hits.id
               ), '')) AS search_text,
               source
        FROM (
            SELECT id, off_code, brand, product_name, quantity, search_text, source
            FROM skus
            WHERE search_text ILIKE :pattern ESCAPE '\\'
            UNION
            SELECT s.id, s.off_code, s.brand, s.product_name, s.quantity, s.search_text, s.source
            FROM sku_aliases AS a
            JOIN skus AS s ON s.id = a.sku_id
            WHERE a.alias ILIKE :pattern ESCAPE '\\'
               OR similarity(a.alias, :brand) >= :sim_threshold
        ) AS hits
        ORDER BY similarity(search_text, :rank_text) DESC
        LIMIT :cap
    """
    rows = list(
        session.execute(
            text(candidate_sql),
            {
                "pattern": pattern,
                "brand": brand,
                "sim_threshold": PG_BRAND_SIMILARITY,
                "rank_text": brand_n,
                "cap": cap,
            },
        ).all()
    )
    if len(rows) < WIDEN_IF_FEWER_THAN and query_text:
        widen_rows = session.execute(
            text(
                """
                SELECT id, off_code, brand, product_name, quantity,
                       trim(search_text || ' ' || coalesce((
                            SELECT string_agg(alias, ' ')
                            FROM sku_aliases
                            WHERE sku_id = hits.id
                       ), '')) AS search_text,
                       source
                FROM (
                    SELECT id, off_code, brand, product_name, quantity, search_text, source
                    FROM skus
                    WHERE search_text ILIKE :pattern ESCAPE '\\'
                       OR search_text % :query_text
                ) AS hits
                ORDER BY similarity(search_text, :query_text) DESC
                LIMIT :cap
                """
            ),
            {
                "pattern": _like_pattern(query_text),
                "query_text": query_text,
                "cap": cap,
            },
        ).all()
        seen = {row.id for row in rows}
        for row in widen_rows:
            if row.id not in seen:
                rows.append(row)
                seen.add(row.id)
    return rows


def load_candidates(
    session: Session,
    brand: str,
    limit: int = 40,
    product_name: Optional[str] = None,
    variant: Optional[str] = None,
    size: Optional[str] = None,
) -> list[dict[str, Any]]:
    brand_n = norm(brand)
    cap = _candidate_cap(limit)
    query_text = sku_query_text(brand, product_name or "", variant, size)
    dialect = session.get_bind().dialect.name
    if dialect == "postgresql":
        rows = _postgres_prefetch(
            session,
            brand,
            brand_n,
            query_text,
            cap,
            widen=bool(product_name or variant or size),
        )
        return _finalize_candidates(session, rows, brand_n, cap, merge_aliases=False)

    rows = _sqlite_prefetch(session, brand_n, query_text, cap, widen=False)
    candidates = _finalize_candidates(session, rows, brand_n, cap)
    if brand_n and len(candidates) < WIDEN_IF_FEWER_THAN and (product_name or variant or size):
        rows = _sqlite_prefetch(session, brand_n, query_text, cap, widen=True)
        candidates = _finalize_candidates(session, rows, brand_n, cap)
    return candidates
