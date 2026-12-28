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
python scripts/scan.py photos/shelfTest2.jpg --analyzer grok
python scripts/vision.py photos/shelfTest2.jpg
python scripts/score.py
python scripts/import_off_beverages.py
python scripts/ab_vision.py photos/shelfTest2.jpg --truth eval/ground_truth.json
uvicorn api.app:app --reload
pytest -q
```

## Vision A/B

Compare the current Grok scan with Claude Opus 5.6 on the same photo. This path is vision-only: no catalog matching and no database writes.

```bash
python scripts/ab_vision.py photos/shelfTest3.jpg --dry-run
python scripts/ab_vision.py photos/shelfTest3.jpg
python scripts/ab_vision.py photos/shelfTest2.jpg --truth eval/ground_truth.json
```
