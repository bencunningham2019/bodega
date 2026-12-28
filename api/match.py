from difflib import SequenceMatcher
import re
import unicodedata
from typing import Any, Optional

from sqlalchemy import exists, func, or_, select, text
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
# One-word categories may be omitted from a catalog name that already stores the flavor.
CATEGORY_TOKENS = {
    "kombucha",
    "kombuchas",
    "lemonade",
    "lemonades",
    "cola",
    "colas",
    "seltzer",
    "cider",
    "smoothie",
    "smoothies",
}
# Generic product lines must not stand in for the printed brand.
GENERIC_LINES = {
    "green tea",
    "prebiotic soda",
}


def fold_accents(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def legacy_norm(value: Optional[str]) -> str:
    """Normalize without accent folding, matching search_text stored before this change."""
    text = re.sub(r"[-_]+", " ", (value or "").lower())
    text = re.sub(r"[^a-z0-9.\s]", " ", text)
    return " ".join(text.split())


def norm(value: Optional[str]) -> str:
    text = fold_accents(value or "").lower()
    text = re.sub(r"[-_]+", " ", text)
    text = re.sub(r"[^a-z0-9.\s]", " ", text)
    return " ".join(text.split())


def compact(value: Optional[str]) -> str:
    return norm(value).replace(" ", "").replace(".", "")


def brand_lookup_keys(brand: Optional[str]) -> list[str]:
    keys: list[str] = []
    for key in (norm(brand), legacy_norm(brand), (brand or "").strip().lower()):
        if key and key not in keys:
            keys.append(key)
    return keys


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


def _strip_brand_tokens(tokens: list[str], brand: str) -> list[str]:
    brand_tokens = set(norm(brand).split())
    brand_c = compact(brand)
    kept: list[str] = []
    i = 0
    while i < len(tokens):
        consumed = False
        if brand_c:
            acc = ""
            for j in range(i, len(tokens)):
                acc += tokens[j]
                if acc == brand_c:
                    i = j + 1
                    consumed = True
                    break
                if not brand_c.startswith(acc):
                    break
        if consumed:
            continue
        token = tokens[i]
        if token in brand_tokens or compact(token) == brand_c:
            i += 1
            continue
        kept.append(token)
        i += 1
    return kept


def flavor_tokens(*parts: Optional[str], brand: str = "") -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for part in parts:
        tokens = _strip_brand_tokens(norm(part).split(), brand)
        for token in tokens:
            if token in STOP_TOKENS or _is_size_token(token):
                continue
            if token not in seen:
                seen.add(token)
                found.append(token)
    return found


def query_flavor_tokens(
    brand: str,
    product_name: str,
    variant: Optional[str],
    candidate: Optional[dict[str, Any]] = None,
) -> list[str]:
    variant_flavors = flavor_tokens(variant, brand=brand)
    if variant_flavors:
        return variant_flavors
    flavors = flavor_tokens(product_name, brand=brand)
    # A named line stored as the catalog brand is not itself a flavor.
    if candidate is not None and _product_line_is_stored_brand(brand, product_name, candidate):
        line_tokens = set(norm(product_name).split())
        flavors = [token for token in flavors if token not in line_tokens]
    return flavors


def candidate_flavor_tokens(candidate: dict[str, Any], brand: str = "") -> list[str]:
    cand_brand = candidate.get("brand") or brand
    flavors = flavor_tokens(candidate.get("product_name"), brand=str(cand_brand or ""))
    if flavors:
        return flavors
    return flavor_tokens(
        candidate.get("search_text"),
        brand=str(cand_brand or brand or ""),
    )


def _singular_flavor(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("ches", "shes", "xes", "zes", "oes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _flavor_token_match(left: str, right: str) -> bool:
    if left == right:
        return True
    if sim(left, right) >= 0.86:
        return True
    left_stem = _singular_flavor(left)
    right_stem = _singular_flavor(right)
    if left_stem == right_stem:
        return True
    return sim(left_stem, right_stem) >= 0.86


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
    if f" {brand_n} " in f" {text_n} ":
        return True
    brand_c = compact(brand_n)
    text_c = compact(text_n)
    return bool(brand_c) and brand_c == text_c


def _product_line_tokens(brand: str, product_name: Optional[str]) -> list[str]:
    return [token for token in flavor_tokens(product_name, brand=brand) if len(token) >= 4]


def _product_line_is_stored_brand(
    brand: str,
    product_name: Optional[str],
    candidate: dict[str, Any],
) -> bool:
    line_n = norm(product_name)
    if not line_n:
        return False
    line_tokens = line_n.split()
    # Generic wording such as Green Tea or Prebiotic Soda is not a named line.
    # A named line may still contain a category word, such as Vitamin Water.
    if line_n in GENERIC_LINES or line_n in STOP_TOKENS or line_n in CATEGORY_TOKENS:
        return False
    if all(token in STOP_TOKENS or token in CATEGORY_TOKENS for token in line_tokens):
        return False
    if len(line_tokens) == 1 and len(line_n) < 4:
        return False
    cand_brand = norm(candidate.get("brand"))
    if not cand_brand:
        return False
    line_c = compact(line_n)
    if line_c and line_c == compact(cand_brand):
        return True
    # A multi-word line stands in only when it is the stored brand itself.
    if len(line_n.split()) != 1 or not line_c:
        return False
    brand_tokens = cand_brand.split()
    if line_n not in brand_tokens:
        return False
    remainder = [token for token in brand_tokens if token != line_n]
    if not remainder:
        return True
    # Spaced spellings such as Gator Ade are the same parent brand as Gatorade.
    parent_c = compact(brand)
    return bool(parent_c) and compact(" ".join(remainder)) == parent_c


def _same_line_spelling(left: str, right: str) -> bool:
    if left == right:
        return True
    if _singular_flavor(left) == _singular_flavor(right):
        return True
    # cookies/cookie: the flavor stemmer rewrites cookies to cooky.
    if left.endswith("s") and not left.endswith("ss") and left[:-1] == right:
        return True
    if right.endswith("s") and not right.endswith("ss") and right[:-1] == left:
        return True
    return False


def _product_line_present(product_n: str, candidate: dict[str, Any]) -> bool:
    if not product_n:
        return True
    tokens = sorted(_candidate_tokens(candidate))
    ordered = norm(
        " ".join(
            part
            for part in (
                candidate.get("brand") or "",
                candidate.get("product_name") or "",
                candidate.get("search_text") or "",
            )
            if part
        )
    ).split()
    if product_n in set(ordered):
        return True
    product_c = compact(product_n)
    if product_c:
        for index in range(len(ordered)):
            joined = ""
            for token in ordered[index:]:
                joined += token
                if joined == product_c:
                    return True
                if not product_c.startswith(joined):
                    break
    # Plurals count. Nearby spellings such as cream and creamy do not.
    return any(_same_line_spelling(product_n, token) for token in ordered)


def _candidate_tokens(candidate: dict[str, Any]) -> set[str]:
    blob = " ".join(
        part
        for part in (
            candidate.get("brand") or "",
            candidate.get("product_name") or "",
            candidate.get("search_text") or "",
        )
        if part
    )
    return set(norm(blob).split())


def brands_agree(
    brand: str,
    candidate: dict[str, Any],
    product_name: Optional[str] = None,
) -> bool:
    brand_n = norm(brand)
    if not brand_n:
        return True
    cand_brand = norm(candidate.get("brand"))
    cand_search = norm(
        candidate.get("search_text")
        or f"{candidate.get('brand') or ''} {candidate.get('product_name') or ''}"
    )
    brand_c = compact(brand_n)
    cand_brand_c = compact(cand_brand)
    if cand_brand and (
        brand_n == cand_brand
        or (brand_c and brand_c == cand_brand_c)
        or sim(brand_n, cand_brand) >= BRAND_SIMILARITY_MIN
    ):
        return True
    if _brand_in_text(brand_n, cand_search) or _brand_in_text(brand_n, cand_brand):
        return True
    # A named product line such as Gatorlyte can be the stored brand.
    return _product_line_is_stored_brand(brand, product_name, candidate)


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

    if not brands_agree(brand, candidate, product_name):
        return 0.0
    product_n = norm(product_name)
    # A one-word product line such as Gatorlyte must appear on the SKU.
    # Categories such as Kombucha may be omitted when the catalog stores the flavor.
    if (
        product_n
        and product_n != brand_n
        and len(product_n.split()) == 1
        and product_n not in STOP_TOKENS
        and product_n not in CATEGORY_TOKENS
        and not _product_line_present(product_n, candidate)
    ):
        return 0.0
    if not flavors_agree(
        query_flavor_tokens(brand, product_name, variant, candidate),
        candidate_flavor_tokens(candidate, brand=brand),
    ):
        return 0.0

    brand_score = max(
        sim(brand_n, cand_brand),
        sim(brand_n, cand_search),
        1.0 if compact(brand_n) and compact(brand_n) == compact(cand_brand) else 0.0,
        1.0 if _product_line_is_stored_brand(brand, product_name, candidate) else 0.0,
    )

    query = sku_query_text(brand, product_name, variant, size)
    name_score = max(sim(product_n, cand_name), sim(query, cand_search))

    query_variants = _variant_tokens(" ".join(p for p in [brand_n, product_n, variant_n] if p))
    cand_variants = _variant_tokens(cand_search)
    variant_markers = {"zero", "sugarfree", "diet", "cherry", "orange", "lemon"}
    query_marks = query_variants & variant_markers
    cand_marks = cand_variants & variant_markers
    wants_diet = bool(query_marks & {"zero", "sugarfree", "diet"})
    cand_diet = bool(cand_marks & {"zero", "sugarfree", "diet"})
    # Sugar-free / zero must not collapse into the regular SKU.
    if wants_diet != cand_diet:
        return 0.0
    variant_score = 1.0
    if query_marks:
        variant_score = 1.0 if query_marks <= cand_marks or query_marks & cand_marks else 0.35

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


def _passes_brand_gate(
    brand_n: str,
    payload: dict[str, Any],
    product_name: Optional[str] = None,
) -> bool:
    return brands_agree(brand_n, payload, product_name)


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
    product_name: Optional[str] = None,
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
        if _passes_brand_gate(brand_n, payload, product_name):
            candidates.append(payload)
        if len(candidates) >= cap:
            break
    return candidates


def _merge_finalized(
    primary: list[dict[str, Any]],
    extra: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in [*primary, *extra]:
        code = str(row.get("off_code") or row.get("id") or "")
        if code in seen:
            continue
        seen.add(code)
        merged.append(row)
    return merged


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
    brand: str,
    brand_n: str,
    query_text: str,
    cap: int,
    widen: bool,
    product_name: Optional[str] = None,
) -> list[Any]:
    stmt = select(*_CANDIDATE_COLUMNS)
    if brand_n:
        clauses = []
        for key in brand_lookup_keys(brand) or [brand_n]:
            pattern = _like_pattern(key)
            clauses.extend(
                [
                    Sku.search_text.ilike(pattern, escape="\\"),
                    Sku.brand.ilike(pattern, escape="\\"),
                    exists().where(
                        SkuAlias.sku_id == Sku.id,
                        SkuAlias.alias.ilike(pattern, escape="\\"),
                    ),
                ]
            )
        brand_c = compact(brand)
        if brand_c:
            clauses.append(func.replace(func.lower(func.coalesce(Sku.brand, "")), " ", "") == brand_c)
            clauses.append(
                func.replace(func.lower(func.coalesce(Sku.search_text, "")), " ", "").like(
                    f"%{brand_c}%"
                )
            )
        # Named lines can be stored as the catalog brand. Variant flavors are not
        # searched across every brand, so a common flavor cannot hide that row.
        for token in _product_line_tokens(brand, product_name):
            token_pattern = _like_pattern(token)
            clauses.append(Sku.brand.ilike(token_pattern, escape="\\"))
            clauses.append(Sku.search_text.ilike(token_pattern, escape="\\"))
        if widen and query_text:
            for token in query_text.split():
                if len(token) < 3:
                    continue
                token_pattern = _like_pattern(token)
                clauses.append(Sku.search_text.ilike(token_pattern, escape="\\"))
        stmt = stmt.where(or_(*clauses))
    rows = list(session.execute(stmt).all())
    rank_text = query_text or brand_n
    rows.sort(key=lambda row: sim(norm(row.search_text), rank_text), reverse=True)
    return rows[:cap]


def _postgres_prefetch(
    session: Session,
    brand: str,
    brand_n: str,
    query_text: str,
    cap: int,
    widen: bool,
    product_name: Optional[str] = None,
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
    legacy_pattern = _like_pattern(legacy_norm(brand) or brand_n)
    raw_pattern = _like_pattern((brand or "").strip().lower() or brand_n)
    brand_c = compact(brand)
    product_tokens = _product_line_tokens(brand, product_name)
    product_clauses = []
    params = {
        "pattern": pattern,
        "legacy_pattern": legacy_pattern,
        "raw_pattern": raw_pattern,
        "brand_c": brand_c,
        "brand": brand,
        "sim_threshold": PG_BRAND_SIMILARITY,
        "rank_text": query_text or brand_n,
        "cap": cap,
    }
    for index, token in enumerate(product_tokens):
        key = f"product_{index}"
        product_clauses.append(
            f"search_text ILIKE :{key} ESCAPE '\\' OR brand ILIKE :{key} ESCAPE '\\'"
        )
        params[key] = _like_pattern(token)
    product_sql = ""
    if product_clauses:
        product_sql = " OR " + " OR ".join(product_clauses)
    candidate_sql = f"""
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
               OR search_text ILIKE :legacy_pattern ESCAPE '\\'
               OR brand ILIKE :pattern ESCAPE '\\'
               OR brand ILIKE :raw_pattern ESCAPE '\\'
               OR replace(lower(coalesce(brand, '')), ' ', '') = :brand_c
               {product_sql}
            UNION
            SELECT s.id, s.off_code, s.brand, s.product_name, s.quantity, s.search_text, s.source
            FROM sku_aliases AS a
            JOIN skus AS s ON s.id = a.sku_id
            WHERE a.alias ILIKE :pattern ESCAPE '\\'
               OR a.alias ILIKE :legacy_pattern ESCAPE '\\'
               OR similarity(a.alias, :brand) >= :sim_threshold
        ) AS hits
        ORDER BY similarity(search_text, :rank_text) DESC
        LIMIT :cap
    """
    rows = list(session.execute(text(candidate_sql), params).all())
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


def _brand_folds_match(query_brand: str, stored_brand: Optional[str]) -> bool:
    brand_n = norm(query_brand)
    brand_c = compact(query_brand)
    return bool(brand_n) and (
        norm(stored_brand) == brand_n or (bool(brand_c) and compact(stored_brand) == brand_c)
    )


_FOLDED_BRAND_INDEX = "bodega_folded_brand_index"


def _folded_brand_index(session: Session) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    cached = session.info.get(_FOLDED_BRAND_INDEX)
    if cached is not None:
        return cached
    by_norm: dict[str, list[int]] = {}
    by_compact: dict[str, list[int]] = {}
    for row in session.execute(select(Sku.id, Sku.brand)):
        brand_n = norm(row.brand)
        if brand_n:
            by_norm.setdefault(brand_n, []).append(row.id)
        brand_c = compact(row.brand)
        if brand_c:
            by_compact.setdefault(brand_c, []).append(row.id)
    cached = (by_norm, by_compact)
    session.info[_FOLDED_BRAND_INDEX] = cached
    return cached


def _folded_brand_rows(
    session: Session,
    brand: str,
    cap: int,
    known_rows: Optional[list[Any]] = None,
) -> list[Any]:
    brand_n = norm(brand)
    if not brand_n:
        return []
    known_ids = {row.id for row in known_rows or []}
    by_norm, by_compact = _folded_brand_index(session)
    matched_ids: list[int] = []
    seen: set[int] = set()
    for sku_id in [*by_norm.get(brand_n, []), *by_compact.get(compact(brand), [])]:
        if sku_id in known_ids or sku_id in seen:
            continue
        seen.add(sku_id)
        matched_ids.append(sku_id)
        if len(matched_ids) >= cap:
            break
    if not matched_ids:
        return []
    return list(
        session.execute(
            select(*_CANDIDATE_COLUMNS).where(Sku.id.in_(matched_ids))
        ).all()
    )


def _merge_candidate_rows(primary: list[Any], extra: list[Any]) -> list[Any]:
    merged: list[Any] = []
    seen: set[int] = set()
    # Keep prefetch order. Folded rows only fill brands the earlier query missed.
    for row in [*primary, *extra]:
        if row.id in seen:
            continue
        seen.add(row.id)
        merged.append(row)
    return merged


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
            product_name=product_name,
        )
        folded_rows = _folded_brand_rows(session, brand, cap, known_rows=rows)
        prefetch_candidates = _finalize_candidates(
            session, rows, brand_n, cap, merge_aliases=False, product_name=product_name
        )
        folded_candidates = _finalize_candidates(
            session, folded_rows, brand_n, cap, merge_aliases=False, product_name=product_name
        )
        return _merge_finalized(prefetch_candidates, folded_candidates)

    rows = _sqlite_prefetch(
        session, brand, brand_n, query_text, cap, widen=False, product_name=product_name
    )
    folded_rows = _folded_brand_rows(session, brand, cap, known_rows=rows)
    candidates = _merge_finalized(
        _finalize_candidates(session, rows, brand_n, cap, product_name=product_name),
        _finalize_candidates(session, folded_rows, brand_n, cap, product_name=product_name),
    )
    if brand_n and len(candidates) < WIDEN_IF_FEWER_THAN and (product_name or variant or size):
        rows = _sqlite_prefetch(
            session, brand, brand_n, query_text, cap, widen=True, product_name=product_name
        )
        folded_rows = _folded_brand_rows(session, brand, cap, known_rows=rows)
        candidates = _merge_finalized(
            _finalize_candidates(session, rows, brand_n, cap, product_name=product_name),
            _finalize_candidates(session, folded_rows, brand_n, cap, product_name=product_name),
        )
    return candidates
