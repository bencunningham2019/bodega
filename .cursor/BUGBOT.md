# Bodega review rules

Shelf-scan app: Grok vision, Open Food Facts catalog, fuzzy SKU matching, FastAPI upload endpoint.

- Flag leaked secrets (API keys, database URLs, `.env` contents). `.env` and bulk OFF dumps must stay gitignored.
- Tests must not call live xAI or Open Food Facts. Prefer sqlite, fixtures, and mocks.
- Matching bugs: collapsing sugar-free onto regular, wrong brand, or skipping OFF 429/5xx as a hard failure.
- Scan pipeline: uncaught quality-reject paths, missing size limits, or writing scan results without validating image type.
- Database: Postgres-only SQL (pg_trgm, JSONB) that breaks the sqlite test path, or migrations that cannot run from a clean checkout.
