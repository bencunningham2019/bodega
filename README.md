# bodega

Find the best drinks at bodegas and grocery stores in NYC.

## Layout

- `api/` — FastAPI backend: vision, matching, catalog, scoring
- `web/` — frontend (to be built)
- `scripts/` — CLIs for scanning, scoring, and catalog import
- `alembic/` — database migrations
- `photos/` — sample cooler photos
- `eval/` — labeled ground truth
- `data/` — Open Food Facts dump, import metadata, local SQLite leftovers
- `artifacts/` — generated scan output
- `tests/` — pipeline tests

## Run

```bash
python scripts/scan.py photos/shelfTest2.jpg
python scripts/vision.py photos/shelfTest2.jpg
python scripts/score.py
python scripts/import_off_beverages.py
uvicorn api.app:app --reload
pytest -q
```
