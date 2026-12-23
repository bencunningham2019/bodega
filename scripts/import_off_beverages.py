import argparse
import csv
import gzip
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from sqlalchemy import delete, func, or_, select, update

from api.db import Sighting, Sku, SkuAlias, database_url, init_db, make_session_factory
from api.match import norm

load_dotenv()

DEFAULT_DUMP = ROOT / "data" / "openfoodfacts-products.jsonl.gz"
PROGRESS_EVERY = 50_000

# Exact OFF category tags — not substrings. "en:chocolates" must not match "cola".
BEVERAGE_CATEGORY_TAGS = frozenset(
    {
        "en:beverages",
        "en:alcoholic-beverages",
    }
)


def category_tag_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        items = value
    else:
        text = str(value).strip()
        if not text:
            return []
        items = text.split(",") if ("," in text or text.startswith("en:")) else []
    tags = []
    for item in items:
        tag = str(item).strip().lower()
        if tag:
            tags.append(tag)
    return tags


def is_beverage(categories: Any) -> bool:
    return bool(set(category_tag_list(categories)) & BEVERAGE_CATEGORY_TAGS)


def search_text_for(brand: str, product_name: str, quantity: str) -> str:
    return norm(" ".join(part for part in [brand, product_name, quantity] if part))


def row_from_record(record: dict[str, Any]) -> Optional[dict[str, Any]]:
    code = str(record.get("code") or record.get("_id") or "").strip()
    if not code:
        return None
    tags = category_tag_list(record.get("categories_tags") or record.get("categories") or "")
    if not is_beverage(tags):
        return None
    categories = ",".join(tags)
    brand = record.get("brands") or record.get("brand") or ""
    if isinstance(brand, list):
        brand = ", ".join(str(item) for item in brand)
    product_name = record.get("product_name") or record.get("product_name_en") or ""
    quantity = record.get("quantity") or ""
    nutriments = record.get("nutriments") if isinstance(record.get("nutriments"), dict) else None
    if nutriments is not None:
        nutriments = json_safe(nutriments)
    return {
        "off_code": code,
        "brand": str(brand)[:255] if brand else None,
        "product_name": str(product_name)[:512] if product_name else None,
        "quantity": str(quantity)[:128] if quantity else None,
        "categories": categories,
        "image_front_url": record.get("image_front_url") or record.get("image_url"),
        "nutriments": nutriments,
        "search_text": search_text_for(str(brand), str(product_name), str(quantity)),
        "source": "dump",
        "updated_at": datetime.now(timezone.utc),
    }


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def iter_jsonl(path: Path, skip: int = 0) -> Iterable[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" or path.name.endswith(".jsonl.gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index <= skip:
                continue
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def iter_csv(path: Path) -> Iterable[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" or path.name.endswith(".csv.gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            yield row


def iter_parquet(path: Path) -> Iterable[dict[str, Any]]:
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=1000):
        for record in batch.to_pylist():
            yield record


def iter_dump(path: Path, skip: int = 0) -> Iterable[dict[str, Any]]:
    name = path.name.lower()
    if name.endswith(".parquet"):
        yield from iter_parquet(path)
    elif name.endswith(".csv") or name.endswith(".csv.gz"):
        yield from iter_csv(path)
    else:
        yield from iter_jsonl(path, skip=skip)


def upsert_rows(session, rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        unique[row["off_code"]] = row
    rows = list(unique.values())
    dialect = session.bind.dialect.name
    insert = pg_insert if dialect == "postgresql" else sqlite_insert
    stmt = insert(Sku).values(rows)
    update_cols = {
        "brand": stmt.excluded.brand,
        "product_name": stmt.excluded.product_name,
        "quantity": stmt.excluded.quantity,
        "categories": stmt.excluded.categories,
        "image_front_url": stmt.excluded.image_front_url,
        "nutriments": stmt.excluded.nutriments,
        "search_text": stmt.excluded.search_text,
        "source": stmt.excluded.source,
        "updated_at": stmt.excluded.updated_at,
    }
    stmt = stmt.on_conflict_do_update(index_elements=["off_code"], set_=update_cols)
    try:
        session.execute(stmt)
        return len(rows)
    except Exception as exc:
        session.rollback()
        if len(rows) == 1:
            print(f"  skipped {rows[0]['off_code']}: {exc}", flush=True)
            return 0
        mid = len(rows) // 2
        return upsert_rows(session, rows[:mid]) + upsert_rows(session, rows[mid:])


def _padded_categories():
    return "," + func.lower(func.coalesce(Sku.categories, "")) + ","


def beverage_sku_clause():
    padded = _padded_categories()
    return or_(*[padded.contains(f",{tag},") for tag in sorted(BEVERAGE_CATEGORY_TAGS)])


def purge_non_beverages(db_url: Optional[str] = None) -> dict[str, int]:
    init_db(db_url)
    Session = make_session_factory(db_url)
    keep = beverage_sku_clause()
    stale = select(Sku.id).where(~keep)
    with Session() as session:
        before = session.scalar(select(func.count()).select_from(Sku)) or 0
        session.execute(update(Sighting).where(Sighting.sku_id.in_(stale)).values(sku_id=None))
        session.execute(delete(SkuAlias).where(SkuAlias.sku_id.in_(stale)))
        deleted = session.execute(delete(Sku).where(~keep)).rowcount or 0
        session.commit()
        after = session.scalar(select(func.count()).select_from(Sku)) or 0
    return {"before": before, "deleted": int(deleted), "after": after}


def import_dump(
    path: Path,
    database_url: Optional[str] = None,
    batch_size: int = 1000,
    limit: Optional[int] = None,
    skip: int = 0,
) -> dict[str, int]:
    init_db(database_url)
    Session = make_session_factory(database_url)
    kept = 0
    seen = skip
    batch: list[dict[str, Any]] = []
    started = datetime.now(timezone.utc)
    print(f"Importing beverages from {path} into catalog…", flush=True)
    if skip:
        print(f"Skipping first {skip:,} dump rows…", flush=True)
    with Session() as session:
        for record in iter_dump(path, skip=skip):
            seen += 1
            row = row_from_record(record)
            if row:
                batch.append(row)
            if len(batch) >= batch_size:
                kept += upsert_rows(session, batch)
                session.commit()
                batch = []
            if seen % PROGRESS_EVERY == 0:
                elapsed = (datetime.now(timezone.utc) - started).total_seconds()
                print(
                    f"  scanned {seen:,}  kept {kept + len(batch):,}  {elapsed:.0f}s",
                    flush=True,
                )
            if limit is not None and seen >= limit:
                break
        if batch:
            kept += upsert_rows(session, batch)
            session.commit()
    stamp = ROOT / "data" / "off_import_meta.json"
    stamp.parent.mkdir(exist_ok=True)
    stamp.write_text(
        json.dumps(
            {
                "dump": str(path),
                "imported_at": datetime.now(timezone.utc).isoformat(),
                "seen": seen,
                "kept": kept,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"seen": seen, "kept": kept}


def resolve_dump(path: Optional[str]) -> Path:
    dump = Path(path) if path else DEFAULT_DUMP
    if not dump.exists():
        raise SystemExit(
            f"Dump not found: {dump}\n"
            f"Place openfoodfacts-products.jsonl.gz in {DEFAULT_DUMP.parent}/ "
            "or pass an explicit path."
        )
    return dump


def main() -> None:
    parser = argparse.ArgumentParser(description="Import OFF beverage rows into the catalog")
    parser.add_argument(
        "dump",
        nargs="?",
        default=None,
        help=f"Path to JSONL, JSONL.GZ, CSV.GZ, or Parquet dump (default: {DEFAULT_DUMP})",
    )
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=None, help="Stop after N dump rows (smoke test)")
    parser.add_argument("--skip", type=int, default=0, help="Skip the first N dump rows before importing")
    parser.add_argument(
        "--purge-non-beverages",
        action="store_true",
        help="Delete SKUs that lack en:beverages or en:alcoholic-beverages tags",
    )
    args = parser.parse_args()
    url = args.database_url or database_url(migrations=True)
    if not url:
        raise SystemExit("Set DATABASE_URL_UNPOOLED or DATABASE_URL before importing")
    if args.purge_non_beverages:
        stats = purge_non_beverages(url)
        print(
            f"Purged non-beverages: {stats['deleted']:,} deleted "
            f"({stats['before']:,} → {stats['after']:,})"
        )
        if args.dump is None:
            return
    dump = resolve_dump(args.dump)
    stats = import_dump(
        dump,
        database_url=url,
        batch_size=args.batch_size,
        limit=args.limit,
        skip=args.skip,
    )
    print(f"Scanned {stats['seen']} rows, upserted {stats['kept']} beverages")


if __name__ == "__main__":
    main()
