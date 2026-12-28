from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image, ImageFilter

from api.db import init_db, make_session_factory
from api.match import best_match, load_candidates
from api.quality import assess_image
from scripts.import_off_beverages import import_dump, is_beverage, purge_non_beverages
from api.vision import Beverage, Category, ShelfScan


FIXTURE = Path("tests/fixtures/off_beverages_sample.jsonl")


def _jpeg_bytes(image: Image.Image) -> bytes:
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_is_beverage_uses_exact_category_tags():
    assert is_beverage(["en:beverages", "en:sodas"])
    assert is_beverage(["en:alcoholic-beverages", "en:beers"])
    assert is_beverage("en:beverages,en:carbonated-drinks,en:sodas")
    assert not is_beverage(
        ["en:snacks", "en:sweet-snacks", "en:chocolates", "en:dark-chocolates", "en:Trail Mix"]
    )
    assert not is_beverage(
        "en:plant-based-foods-and-beverages,en:plant-based-foods,en:nuts"
    )
    assert not is_beverage("en:breakfast-cereals")


def test_purge_non_beverages_keeps_tagged_drinks(tmp_path):
    url = f"sqlite:///{tmp_path / 'purge.db'}"
    init_db(url)
    from datetime import datetime, timezone

    from api.db import Sku, make_session_factory

    Session = make_session_factory(url)
    with Session() as session:
        session.add_all(
            [
                Sku(
                    off_code="soda",
                    product_name="Cola",
                    categories="en:beverages,en:sodas",
                    search_text="cola",
                    updated_at=datetime.now(timezone.utc),
                ),
                Sku(
                    off_code="beer",
                    product_name="Lager",
                    categories="en:alcoholic-beverages,en:beers",
                    search_text="lager",
                    updated_at=datetime.now(timezone.utc),
                ),
                Sku(
                    off_code="choc",
                    product_name="Dark Chocolate Medley",
                    categories="en:snacks,en:sweet-snacks,en:chocolates,en:dark-chocolates",
                    search_text="chocolate",
                    updated_at=datetime.now(timezone.utc),
                ),
            ]
        )
        session.commit()
    stats = purge_non_beverages(url)
    assert stats["deleted"] == 1
    assert stats["after"] == 2
    with Session() as session:
        codes = {sku.off_code for sku in session.query(Sku).all()}
    assert codes == {"soda", "beer"}


def test_quality_shelftest2_ok():
    result = assess_image(Path("photos/shelfTest2.jpg").read_bytes())
    assert result["status"] == "ok", result


def test_quality_shelftest1_warn_or_reject():
    result = assess_image(Path("photos/shelfTest1.jpg").read_bytes())
    assert result["status"] in {"warn", "reject"}, result


def test_quality_tiny_blurry_reject():
    image = Image.new("RGB", (64, 64), (120, 120, 120)).filter(ImageFilter.GaussianBlur(radius=4))
    result = assess_image(_jpeg_bytes(image))
    assert result["status"] == "reject", result


@pytest.fixture()
def catalog_session(tmp_path):
    url = f"sqlite:///{tmp_path / 'catalog.db'}"
    init_db(url)
    import_dump(FIXTURE, database_url=url)
    Session = make_session_factory(url)
    session = Session()
    try:
        yield session
    finally:
        session.close()


def _match(session, brand, product, variant=None, size=None):
    candidates = load_candidates(
        session,
        brand,
        product_name=product,
        variant=variant,
        size=size,
    )
    return best_match(brand, product, variant, size, candidates)


def test_matcher_shelftest2_strings(catalog_session):
    cases = [
        ("Tango", "Tango", "Orange", "5012345678901"),
        ("Tango", "Tango", "Cherry", "5012345678903"),
        ("7up", "7up", None, "5012345678904"),
        ("Sprite", "Sprite", None, "5012345678906"),
        ("Sprite", "Sprite Zero", "Zero Sugar", "5012345678907"),
        ("Lilt", "Lilt Zero", "Zero Pineapple and Grapefruit", "5012345678905"),
        ("Fanta", "Fanta", "Orange", "5012345678908"),
        ("Tango", "Orange", "Sugar Free", "5012345678902"),
    ]
    for brand, product, variant, code in cases:
        hit = _match(catalog_session, brand, product, variant)
        assert hit is not None, (brand, product, variant)
        assert hit["sku"]["off_code"] == code, (brand, product, variant, hit)


def test_sugar_free_does_not_collapse_to_regular_orange(catalog_session):
    hit = _match(catalog_session, "Tango", "Orange", "Sugar Free")
    assert hit is not None
    assert hit["sku"]["off_code"] == "5012345678902"
    regular = _match(catalog_session, "Tango", "Orange", None)
    assert regular["sku"]["off_code"] == "5012345678901"


def test_load_candidates_filters_by_brand(catalog_session):
    from api.db import Sku

    catalog_size = catalog_session.query(Sku).count()
    candidates = load_candidates(catalog_session, "Sprite")
    codes = {row["off_code"] for row in candidates}
    assert catalog_size == 8
    assert "5012345678906" in codes
    assert "5012345678907" in codes
    assert "5012345678908" not in codes
    assert len(candidates) < catalog_size
    assert all("nutriments" not in row for row in candidates)


def test_load_candidates_finds_alias_only_sku(catalog_session):
    from datetime import datetime, timezone

    from api.db import Sku, SkuAlias

    sku = Sku(
        off_code="alias-only-sprite",
        brand="House Cola",
        product_name="Clear soda",
        quantity="2 L",
        categories="en:beverages,en:sodas",
        search_text="house cola clear soda 2 l",
        source="dump",
        updated_at=datetime.now(timezone.utc),
    )
    catalog_session.add(sku)
    catalog_session.flush()
    catalog_session.add(SkuAlias(sku_id=sku.id, alias="Sprite"))
    catalog_session.commit()

    candidates = load_candidates(catalog_session, "Sprite")
    codes = {row["off_code"] for row in candidates}
    assert "alias-only-sprite" in codes


def test_off_client_success_and_errors():
    import httpx
    from api import off_client

    off_client.BUDGET = off_client.OffBudget(per_minute=10, daily_cap=200)

    class FakeResponse:
        def __init__(self, status_code, payload=None):
            self.status_code = status_code
            self._payload = payload or {}

        def json(self):
            return self._payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=MagicMock(), response=self)

    class FakeClient:
        def __init__(self, response=None, error=None):
            self.response = response
            self.error = error

        def get(self, *args, **kwargs):
            if self.error:
                raise self.error
            return self.response

        def close(self):
            pass

    ok = off_client.search_products(
        "tango",
        client=FakeClient(
            FakeResponse(
                200,
                {"hits": [{"code": "1", "brands": "Tango", "product_name": "Orange", "quantity": "2 L"}]},
            )
        ),
    )
    assert ok["ok"] is True
    assert ok["products"][0]["off_code"] == "1"

    limited = off_client.search_products("tango", client=FakeClient(FakeResponse(429)))
    assert limited["skipped"] is True
    assert limited["reason"] == "http_429"

    unavailable = off_client.search_products("tango", client=FakeClient(FakeResponse(503)))
    assert unavailable["skipped"] is True

    timed = off_client.search_products("tango", client=FakeClient(error=httpx.TimeoutException("slow")))
    assert timed["skipped"] is True
    assert timed["reason"] == "timeout"


def test_cascade_escalates_on_low_confidence():
    from api.scan import analyze_cascade

    low = ShelfScan(
        beverages=[
            Beverage(
                brand="Sprite",
                product_name="Sprite",
                category=Category.soda,
                container="bottle",
                confidence=0.4,
            )
        ]
    )
    high = ShelfScan(
        beverages=[
            Beverage(
                brand="Sprite",
                product_name="Sprite",
                category=Category.soda,
                container="bottle",
                confidence=0.95,
            )
        ]
    )
    calls = []

    def analyzer(image_url, model=None, reasoning_effort=None):
        calls.append(reasoning_effort)
        if reasoning_effort == "low":
            return low, {"reasoning_effort": "low", "model": "grok-4.7"}
        return high, {"reasoning_effort": "high", "model": "grok-4.7"}

    scan, usage, effort = analyze_cascade("data:image/jpeg;base64,xx", "ok", analyzer=analyzer)
    assert calls == ["low", "high"]
    assert effort == "high"
    assert scan.beverages[0].confidence == 0.95
    assert usage["escalated"] is True


def test_cascade_keeps_low_when_confident():
    from api.scan import analyze_cascade

    confident = ShelfScan(
        beverages=[
            Beverage(
                brand="Fanta",
                product_name="Orange",
                category=Category.soda,
                container="bottle",
                confidence=0.96,
            )
        ]
    )
    calls = []

    def analyzer(image_url, model=None, reasoning_effort=None):
        calls.append(reasoning_effort)
        return confident, {"reasoning_effort": reasoning_effort, "model": "grok-4.7"}

    scan, usage, effort = analyze_cascade("data:image/jpeg;base64,xx", "ok", analyzer=analyzer)
    assert calls == ["low"]
    assert effort == "low"
    assert usage["escalated"] is False


def test_analyze_status_codes_and_db_down():
    import asyncio
    import io
    import os

    from fastapi import HTTPException, UploadFile
    from starlette.datastructures import Headers

    from api import app as api_app

    def make_upload(filename, content, content_type):
        return UploadFile(file=io.BytesIO(content), filename=filename, headers=Headers({"content-type": content_type}))

    async def run():
        with pytest.raises(HTTPException) as exc:
            await api_app.analyze_photo(make_upload("note.txt", b"hello", "text/plain"))
        assert exc.value.status_code == 415

        with pytest.raises(HTTPException) as exc:
            await api_app.analyze_photo(make_upload("empty.jpg", b"", "image/jpeg"))
        assert exc.value.status_code == 400

        with pytest.raises(HTTPException) as exc:
            await api_app.analyze_photo(make_upload("big.jpg", b"x" * (25 * 1024 * 1024 + 1), "image/jpeg"))
        assert exc.value.status_code == 413

        with patch.object(api_app, "load_dotenv"), patch.dict(os.environ, {}, clear=True):
            with pytest.raises(HTTPException) as exc:
                await api_app.analyze_photo(make_upload("ok.jpg", b"\xff\xd8\xff", "image/jpeg"))
            assert exc.value.status_code == 500

        photo = Path("photos/shelfTest2.jpg").read_bytes()
        fake = {
            "quality": {"status": "ok", "hints": [], "metrics": {}},
            "beverages": [
                {
                    "brand": "Sprite",
                    "product_name": "Sprite",
                    "variant": None,
                    "category": "soda",
                    "container": "bottle",
                    "size": "2L",
                    "confidence": 0.96,
                }
            ],
            "matches": [],
            "usage": {"model": "grok-4.7"},
            "route_tier": "low",
            "rejected": False,
        }
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}), patch.object(api_app, "run_scan", return_value=fake), patch(
            "api.scan.database_url", return_value=None
        ):
            result = await api_app.analyze_photo(make_upload("ok.jpg", photo, "image/jpeg"))
            assert result.route_tier == "low"
            assert result.beverages[0].brand == "Sprite"

    asyncio.run(run())


def test_catalog_miss_stays_unmatched_without_off(catalog_session):
    from api.scan import match_beverage

    beverage = Beverage(
        brand="UnknownBrand",
        product_name="Mystery",
        category=Category.soda,
        container="bottle",
        confidence=0.9,
    )
    with patch("api.off_client.search_products") as search_products:
        result = match_beverage(catalog_session, beverage)
    search_products.assert_not_called()
    assert result["match_status"] == "unmatched"
    assert result["sku"] is None
    assert result["brand"] == "UnknownBrand"
    assert result["product_name"] == "Mystery"
