from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from api.claude_vision import PROMPT as CLAUDE_PROMPT
from api.db import Sku, init_db, make_session_factory
from api.match import best_match, load_candidates, norm, score_candidate
from api.scan import match_beverage, run_scan
from api.vision import PROMPT, Beverage, Category, ShelfScan
from scripts.import_off_beverages import import_dump
from tests.test_pipeline import _match, catalog_session  # noqa: F401


FIXTURE = Path("tests/fixtures/off_beverages_sample.jsonl")


def test_drink_field_rules_are_in_shared_schema_and_prompt():
    schema = Beverage.model_json_schema()
    brand = schema["properties"]["brand"]["description"].lower()
    product = schema["properties"]["product_name"]["description"].lower()
    variant = schema["properties"]["variant"]["description"].lower()
    prompt = PROMPT.lower()

    assert "printed brand" in brand
    assert "product line" in product or "category" in product
    assert "prebiotic soda" in product
    assert "flavor" in variant
    assert "ginger lime" in variant
    assert "printed brand" in prompt
    assert "prebiotic soda" in prompt
    assert "ginger lime" in prompt
    assert "always the flavor" in prompt
    assert "sugar-free" in prompt or "sugar free" in variant
    assert "do not repeat the same words" in prompt
    assert CLAUDE_PROMPT == PROMPT


def test_norm_folds_accents():
    assert norm("Säti") == "sati"
    assert norm("Sati") == "sati"
    assert norm("Piña") == "pina"


def _session_with_rows(tmp_path, rows):
    url = f"sqlite:///{tmp_path / 'match.db'}"
    init_db(url)
    import_dump(FIXTURE, database_url=url)
    Session = make_session_factory(url)
    session = Session()
    session.add_all(rows)
    session.commit()
    return session


def _sku(off_code, brand, product_name, quantity="12 fl oz"):
    search = norm(" ".join(part for part in [brand, product_name, quantity] if part))
    return Sku(
        off_code=off_code,
        brand=brand,
        product_name=product_name,
        quantity=quantity,
        categories="en:beverages",
        search_text=search,
        source="test",
        updated_at=datetime.now(timezone.utc),
    )


def test_accented_sati_matches_ascii_sati_same_flavor(tmp_path):
    session = _session_with_rows(
        tmp_path,
        [
            _sku("sati-ginger", "Sati", "CBD Soda Organic Ginger"),
            _sku("sati-cafe", "Sati", "Café Bio", "250 g"),
        ],
    )
    try:
        candidates = load_candidates(
            session,
            "Säti",
            product_name="CBD Soda",
            variant="Organic Ginger",
        )
        codes = {row["off_code"] for row in candidates}
        assert "sati-ginger" in codes
        hit = best_match("Säti", "CBD Soda", "Organic Ginger", "12 fl oz", candidates)
        assert hit is not None
        assert hit["sku"]["off_code"] == "sati-ginger"
        cafe_only = [row for row in candidates if row["off_code"] == "sati-cafe"]
        assert best_match("Säti", "CBD Soda", "Organic Ginger", "12 fl oz", cafe_only) is None
    finally:
        session.close()


def test_flavor_disagreement_rejects_same_brand_sku():
    strawberry = {
        "off_code": "mf-strawberry",
        "brand": "Melting Forest",
        "product_name": "Strawberry Lemonade",
        "quantity": "12 fl oz",
        "search_text": "melting forest strawberry lemonade 12 fl oz",
    }
    apple = {
        "off_code": "mf-apple",
        "brand": "Melting Forest",
        "product_name": "Apple Ginger",
        "quantity": "12 fl oz",
        "search_text": "melting forest apple ginger 12 fl oz",
    }
    assert score_candidate(
        "Melting Forest", "Glow Up", "Apple Ginger", None, strawberry
    ) == 0.0
    assert best_match(
        "Melting Forest",
        "Glow Up",
        "Apple Ginger",
        None,
        [strawberry],
    ) is None
    hit = best_match(
        "Melting Forest",
        "Glow Up",
        "Apple Ginger",
        None,
        [strawberry, apple],
    )
    assert hit is not None
    assert hit["sku"]["off_code"] == "mf-apple"


def test_lilt_does_not_match_lillet():
    lillet = {
        "off_code": "lillet-rose",
        "brand": "Lillet",
        "product_name": "Rosé Grapefruit",
        "quantity": None,
        "search_text": "lillet rose grapefruit",
    }
    lilt = {
        "off_code": "lilt-zero",
        "brand": "Lilt",
        "product_name": "Zero Pineapple and Grapefruit",
        "quantity": "2 L",
        "search_text": "lilt zero pineapple and grapefruit 2 l",
    }
    assert score_candidate(
        "Lilt", "Lilt", "Zero Pineapple & Grapefruit", None, lillet
    ) == 0.0
    assert best_match(
        "Lilt",
        "Lilt",
        "Zero Pineapple & Grapefruit",
        None,
        [lillet],
    ) is None
    hit = best_match(
        "Lilt",
        "Lilt",
        "Zero Pineapple & Grapefruit",
        None,
        [lillet, lilt],
    )
    assert hit is not None
    assert hit["sku"]["off_code"] == "lilt-zero"


def test_weak_generic_sku_is_not_attached():
    generic = {
        "off_code": "poppi-generic",
        "brand": "poppi",
        "product_name": "Prebiotic Soda",
        "quantity": "12 fl oz",
        "search_text": "poppi prebiotic soda 12 fl oz",
    }
    ginger = {
        "off_code": "poppi-ginger",
        "brand": "poppi",
        "product_name": "Ginger Lime",
        "quantity": "12 fl oz",
        "search_text": "poppi ginger lime 12 fl oz",
    }
    assert best_match(
        "poppi",
        "Prebiotic Soda",
        "Ginger Lime",
        None,
        [generic],
    ) is None
    hit = best_match(
        "poppi",
        "Prebiotic Soda",
        "Ginger Lime",
        None,
        [generic, ginger],
    )
    assert hit is not None
    assert hit["sku"]["off_code"] == "poppi-ginger"


def test_scan_does_not_call_open_food_facts():
    confident = ShelfScan(
        beverages=[
            Beverage(
                brand="UnknownBrand",
                product_name="Mystery Drink",
                variant="Blue Raspberry",
                category=Category.soda,
                container="can",
                confidence=0.96,
            )
        ]
    )

    def analyzer(image_url, model=None, reasoning_effort=None):
        return confident, {
            "model": "claude-opus-5-6",
            "reasoning_effort": reasoning_effort,
            "elapsed_s": 0.01,
        }

    photo = Path("photos/shelfTest2.jpg").read_bytes()
    with patch("api.scan.database_url", return_value=None), patch(
        "api.off_client.search_products"
    ) as search_products, patch("httpx.Client.get") as http_get:
        result = run_scan(photo, analyzer=analyzer)

    search_products.assert_not_called()
    http_get.assert_not_called()
    assert result["beverages"][0]["brand"] == "UnknownBrand"
    assert result["beverages"][0]["variant"] == "Blue Raspberry"
    assert result["matches"][0]["match_status"] == "unmatched"
    assert result["matches"][0]["sku"] is None
    assert result["matches"][0]["brand"] == "UnknownBrand"


def test_match_beverage_keeps_vision_fields_when_unmatched(tmp_path):
    session = _session_with_rows(
        tmp_path,
        [_sku("mf-strawberry", "Melting Forest", "Strawberry Lemonade")],
    )
    try:
        beverage = Beverage(
            brand="Melting Forest",
            product_name="Glow Up",
            variant="Apple Ginger",
            category=Category.other,
            container="can",
            confidence=0.88,
        )
        with patch("api.off_client.search_products") as search_products:
            result = match_beverage(session, beverage)
        search_products.assert_not_called()
        assert result["match_status"] == "unmatched"
        assert result["sku"] is None
        assert result["brand"] == "Melting Forest"
        assert result["product_name"] == "Glow Up"
        assert result["variant"] == "Apple Ginger"
    finally:
        session.close()


def test_spaced_brand_spellings_match_and_are_not_flavors(tmp_path):
    session = _session_with_rows(tmp_path, [_sku("7up-spaced", "7 Up", "7 Up", "2 L")])
    try:
        candidates = load_candidates(session, "7up", product_name="7 Up")
        hit = best_match("7up", "7 Up", None, "2 L", candidates)
        assert hit is not None
        assert hit["sku"]["off_code"] == "7up-spaced"
        reverse = load_candidates(session, "7 Up", product_name="7up")
        reverse_hit = best_match("7 Up", "7up", None, "2 L", reverse)
        assert reverse_hit is not None
        assert reverse_hit["sku"]["off_code"] in {"7up-spaced", "5012345678904"}
    finally:
        session.close()


def test_flavor_prefixes_do_not_match_different_products():
    lemonade = {
        "off_code": "brand-lemonade",
        "brand": "Brand",
        "product_name": "Lemonade",
        "quantity": "12 fl oz",
        "search_text": "brand lemonade 12 fl oz",
    }
    grapefruit = {
        "off_code": "brand-grapefruit",
        "brand": "Brand",
        "product_name": "Grapefruit",
        "quantity": "12 fl oz",
        "search_text": "brand grapefruit 12 fl oz",
    }
    lemon = {
        "off_code": "brand-lemon",
        "brand": "Brand",
        "product_name": "Lemon",
        "quantity": "12 fl oz",
        "search_text": "brand lemon 12 fl oz",
    }
    assert best_match("Brand", "Soda", "Lemon", None, [lemonade]) is None
    assert best_match("Brand", "Soda", "Grape", None, [grapefruit]) is None
    hit = best_match("Brand", "Soda", "Lemon", None, [lemonade, lemon])
    assert hit is not None
    assert hit["sku"]["off_code"] == "brand-lemon"


def test_sugar_free_flavor_does_not_collapse_to_regular(catalog_session):
    sugar_free = _match(catalog_session, "Tango", "Tango", "Orange Sugar Free")
    assert sugar_free is not None
    assert sugar_free["sku"]["off_code"] == "5012345678902"
    regular = _match(catalog_session, "Tango", "Tango", "Orange")
    assert regular is not None
    assert regular["sku"]["off_code"] == "5012345678901"
    assert score_candidate(
        "Tango",
        "Tango",
        "Orange Sugar Free",
        None,
        {
            "brand": "Tango",
            "product_name": "Orange",
            "quantity": "2 L",
            "search_text": "tango orange 2 l",
        },
    ) == 0.0


def test_plural_flavors_match_without_prefix_collisions():
    peaches = {
        "off_code": "brand-peaches",
        "brand": "Brand",
        "product_name": "Peaches",
        "quantity": "12 fl oz",
        "search_text": "brand peaches 12 fl oz",
    }
    mangoes = {
        "off_code": "brand-mangoes",
        "brand": "Brand",
        "product_name": "Mangoes",
        "quantity": "12 fl oz",
        "search_text": "brand mangoes 12 fl oz",
    }
    cherries = {
        "off_code": "brand-cherries",
        "brand": "Brand",
        "product_name": "Cherries",
        "quantity": "12 fl oz",
        "search_text": "brand cherries 12 fl oz",
    }
    berries = {
        "off_code": "brand-berries",
        "brand": "Brand",
        "product_name": "Berries",
        "quantity": "12 fl oz",
        "search_text": "brand berries 12 fl oz",
    }
    peach = best_match("Brand", "Soda", "Peach", None, [peaches])
    mango = best_match("Brand", "Soda", "Mango", None, [mangoes])
    cherry = best_match("Brand", "Soda", "Cherry", None, [cherries])
    berry = best_match("Brand", "Soda", "Berry", None, [berries])
    assert peach is not None and peach["sku"]["off_code"] == "brand-peaches"
    assert mango is not None and mango["sku"]["off_code"] == "brand-mangoes"
    assert cherry is not None and cherry["sku"]["off_code"] == "brand-cherries"
    assert berry is not None and berry["sku"]["off_code"] == "brand-berries"
    lemonade = {
        "off_code": "brand-lemonade",
        "brand": "Brand",
        "product_name": "Lemonade",
        "quantity": "12 fl oz",
        "search_text": "brand lemonade 12 fl oz",
    }
    grapefruit = {
        "off_code": "brand-grapefruit",
        "brand": "Brand",
        "product_name": "Grapefruit",
        "quantity": "12 fl oz",
        "search_text": "brand grapefruit 12 fl oz",
    }
    cookies = {
        "off_code": "brand-cookies",
        "brand": "Brand",
        "product_name": "Cookies",
        "quantity": "12 fl oz",
        "search_text": "brand cookies 12 fl oz",
    }
    cookie = best_match("Brand", "Soda", "Cookie", None, [cookies])
    assert cookie is not None and cookie["sku"]["off_code"] == "brand-cookies"
    assert best_match("Brand", "Soda", "Lemon", None, [lemonade]) is None
    assert best_match("Brand", "Soda", "Grape", None, [grapefruit]) is None


def test_legacy_accent_storage_still_loads_sati(tmp_path):
    session = _session_with_rows(
        tmp_path,
        [
            Sku(
                off_code="sati-legacy",
                brand="Säti",
                product_name="CBD Soda Organic Ginger",
                quantity="12 fl oz",
                categories="en:beverages",
                search_text="s ti cbd soda organic ginger 12 fl oz",
                source="test",
                updated_at=datetime.now(timezone.utc),
            )
        ],
    )
    try:
        candidates = load_candidates(
            session,
            "Säti",
            product_name="CBD Soda",
            variant="Organic Ginger",
        )
        codes = {row["off_code"] for row in candidates}
        assert "sati-legacy" in codes
        hit = best_match("Sati", "CBD Soda", "Organic Ginger", "12 fl oz", candidates)
        assert hit is not None
        assert hit["sku"]["off_code"] == "sati-legacy"
        ascii_candidates = load_candidates(
            session,
            "Sati",
            product_name="CBD Soda",
            variant="Organic Ginger",
        )
        ascii_codes = {row["off_code"] for row in ascii_candidates}
        assert "sati-legacy" in ascii_codes
        ascii_hit = best_match(
            "Sati", "CBD Soda", "Organic Ginger", "12 fl oz", ascii_candidates
        )
        assert ascii_hit is not None
        assert ascii_hit["sku"]["off_code"] == "sati-legacy"
        assert "bodega_folded_brand_index" in session.info
    finally:
        session.close()


def test_prefetch_hit_survives_many_legacy_brand_rows(tmp_path):
    rows = [
        Sku(
            off_code=f"sati-legacy-{index}",
            brand="Säti",
            product_name=f"Legacy Flavor {index}",
            quantity="12 fl oz",
            categories="en:beverages",
            search_text=f"s ti legacy flavor {index} 12 fl oz",
            source="test",
            updated_at=datetime.now(timezone.utc),
        )
        for index in range(120)
    ]
    rows.append(
        Sku(
            off_code="sati-ginger-ascii",
            brand="Sati",
            product_name="CBD Soda Organic Ginger",
            quantity="12 fl oz",
            categories="en:beverages",
            search_text="sati cbd soda organic ginger 12 fl oz",
            source="test",
            updated_at=datetime.now(timezone.utc),
        )
    )
    session = _session_with_rows(tmp_path, rows)
    try:
        candidates = load_candidates(
            session,
            "Sati",
            product_name="CBD Soda",
            variant="Organic Ginger",
        )
        codes = {row["off_code"] for row in candidates}
        assert "sati-ginger-ascii" in codes
        hit = best_match("Sati", "CBD Soda", "Organic Ginger", "12 fl oz", candidates)
        assert hit is not None
        assert hit["sku"]["off_code"] == "sati-ginger-ascii"
    finally:
        session.close()


def test_legacy_accent_row_survives_full_prefetch_cap(tmp_path):
    rows = [
        Sku(
            off_code=f"sati-ascii-{index}",
            brand="Sati",
            product_name=f"Other Flavor {index}",
            quantity="12 fl oz",
            categories="en:beverages",
            search_text=f"sati other flavor {index} 12 fl oz",
            source="test",
            updated_at=datetime.now(timezone.utc),
        )
        for index in range(120)
    ]
    rows.append(
        Sku(
            off_code="sati-legacy-ginger",
            brand="Säti",
            product_name="CBD Soda Organic Ginger",
            quantity="12 fl oz",
            categories="en:beverages",
            search_text="s ti cbd soda organic ginger 12 fl oz",
            source="test",
            updated_at=datetime.now(timezone.utc),
        )
    )
    session = _session_with_rows(tmp_path, rows)
    try:
        candidates = load_candidates(
            session,
            "Sati",
            product_name="CBD Soda",
            variant="Organic Ginger",
        )
        codes = {row["off_code"] for row in candidates}
        assert "sati-legacy-ginger" in codes
        hit = best_match("Sati", "CBD Soda", "Organic Ginger", "12 fl oz", candidates)
        assert hit is not None
        assert hit["sku"]["off_code"] == "sati-legacy-ginger"
    finally:
        session.close()


def test_candidate_cache_key_includes_flavor(tmp_path):
    session = _session_with_rows(
        tmp_path,
        [
            _sku("trip-peach", "TRIP", "Peach Ginger"),
            _sku("trip-blood", "TRIP", "Blood Orange"),
        ],
    )
    cache = {}
    try:
        peach = Beverage(
            brand="TRIP",
            product_name="Mindful Blend Sparkling Drink",
            variant="Peach Ginger",
            category=Category.other,
            container="can",
            confidence=0.9,
        )
        blood = Beverage(
            brand="TRIP",
            product_name="Mindful Blend Sparkling Drink",
            variant="Blood Orange",
            category=Category.other,
            container="can",
            confidence=0.9,
        )
        peach_hit = match_beverage(session, peach, cache)
        blood_hit = match_beverage(session, blood, cache)
        assert peach_hit["sku"]["off_code"] == "trip-peach"
        assert blood_hit["sku"]["off_code"] == "trip-blood"
        assert len(cache) == 2
    finally:
        session.close()


def test_gatorlyte_line_does_not_match_regular_gatorade(tmp_path):
    session = _session_with_rows(
        tmp_path,
        [
            _sku("gatorade-strawberry", "Gatorade", "Strawberry kiwi", "20 oz"),
            _sku(
                "gatorlyte-strawberry",
                "Gatorade, Gatorlyte",
                "Strawberry Kiwi Electrolyte Beverage",
                "591 mL",
            ),
            _sku(
                "gatorlyte-brand-cherry",
                "Gatorlyte",
                "Gatorlyte Rapid Rehydration Cherry Lime",
            ),
        ],
    )
    try:
        candidates = load_candidates(
            session,
            "Gatorade",
            product_name="Gatorlyte",
            variant="Strawberry Kiwi",
        )
        codes = {row["off_code"] for row in candidates}
        assert "gatorlyte-strawberry" in codes
        hit = best_match("Gatorade", "Gatorlyte", "Strawberry Kiwi", None, candidates)
        assert hit is not None
        assert hit["sku"]["off_code"] == "gatorlyte-strawberry"
        cherry = load_candidates(
            session,
            "Gatorade",
            product_name="Gatorlyte",
            variant="Cherry Lime",
        )
        cherry_codes = {row["off_code"] for row in cherry}
        assert "gatorlyte-brand-cherry" in cherry_codes
        cherry_hit = best_match("Gatorade", "Gatorlyte", "Cherry Lime", None, cherry)
        assert cherry_hit is not None
        assert cherry_hit["sku"]["off_code"] == "gatorlyte-brand-cherry"
        plain = {
            "off_code": "gatorlyte-plain",
            "brand": "Gatorlyte",
            "product_name": "Gatorlyte",
            "quantity": "20 oz",
            "search_text": "gatorlyte 20 oz",
        }
        assert score_candidate("Gatorade", "Gatorlyte", None, "20 oz", plain) >= 0.62
        assert score_candidate("Gatorade", "Gatorlyte", "Zero Sugar", "20 oz", plain) == 0.0
        zero = {
            "off_code": "gatorlyte-zero",
            "brand": "Gatorlyte",
            "product_name": "Gatorlyte Zero",
            "quantity": "20 oz",
            "search_text": "gatorlyte zero 20 oz",
        }
        assert score_candidate("Gatorade", "Gatorlyte", "Zero Sugar", "20 oz", zero) >= 0.62
        regular = {
            "off_code": "gatorade-lemon",
            "brand": "Gatorade",
            "product_name": "Lemon Lime",
            "quantity": "20 oz",
            "search_text": "gatorade lemon lime 20 oz",
        }
        assert best_match("Gatorade", "Gatorlyte", "Lemon Lime", None, [regular]) is None
    finally:
        session.close()


def test_product_line_tokens_do_not_authorize_another_brand():
    wrong = {
        "off_code": "wrong-green",
        "brand": "Green Valley",
        "product_name": "Sparkling Green Tea Lemon",
        "quantity": "12 fl oz",
        "search_text": "green valley sparkling green tea lemon 12 fl oz",
    }
    assert best_match("Arizona", "Sparkling Green Tea", "Lemon", "12 fl oz", [wrong]) is None
    assert score_candidate("Arizona", "Sparkling Green Tea", "Lemon", "12 fl oz", wrong) == 0.0


def test_one_word_product_line_accepts_compact_and_plural_spellings():
    spaced = {
        "off_code": "seven-up",
        "brand": "Seven",
        "product_name": "7 Up",
        "quantity": "2 L",
        "search_text": "seven 7 up 2 l",
    }
    cookie = {
        "off_code": "brand-cookie",
        "brand": "Brand",
        "product_name": "Cookie",
        "quantity": "12 fl oz",
        "search_text": "brand cookie 12 fl oz",
    }
    assert score_candidate("Seven", "7up", None, "2 L", spaced) >= 0.62
    assert score_candidate("Brand", "Cookies", None, None, cookie) >= 0.62
    lemonade = {
        "off_code": "brand-lemonade",
        "brand": "Brand",
        "product_name": "Lemonade",
        "quantity": "12 fl oz",
        "search_text": "brand lemonade 12 fl oz",
    }
    grapefruit = {
        "off_code": "brand-grapefruit",
        "brand": "Brand",
        "product_name": "Grapefruit",
        "quantity": "12 fl oz",
        "search_text": "brand grapefruit 12 fl oz",
    }
    assert best_match("Brand", "Soda", "Lemon", None, [lemonade]) is None
    assert best_match("Brand", "Soda", "Grape", None, [grapefruit]) is None


def test_category_product_name_is_optional_when_catalog_stores_flavor():
    kombucha = {
        "off_code": "health-ade-mint",
        "brand": "Health-Ade",
        "product_name": "Mint Limeade",
        "quantity": "16 fl oz",
        "search_text": "health ade mint limeade 16 fl oz",
    }
    lemonade = {
        "off_code": "brand-pink",
        "brand": "Brand",
        "product_name": "Pink",
        "quantity": "12 fl oz",
        "search_text": "brand pink 12 fl oz",
    }
    assert score_candidate("Health-Ade", "Kombucha", "Mint Limeade", None, kombucha) >= 0.62
    assert score_candidate("Brand", "Lemonade", "Pink", None, lemonade) >= 0.62
    lemon = {
        "off_code": "brand-lemon",
        "brand": "Brand",
        "product_name": "Lemon",
        "quantity": "12 fl oz",
        "search_text": "brand lemon 12 fl oz",
    }
    assert best_match("Brand", "Lemonade", None, None, [lemon]) is None


def test_flavor_window_keeps_product_line_brand(tmp_path):
    rows = [_sku(f"kiwi-{index}", f"Other{index}", "Kiwi Sparkling") for index in range(1300)]
    rows.append(_sku("gatorlyte-kiwi", "Gatorlyte", "Gatorlyte Rapid Rehydration Strawberry Kiwi", "20 oz"))
    session = _session_with_rows(tmp_path, rows)
    try:
        candidates = load_candidates(
            session,
            "Gatorade",
            product_name="Gatorlyte",
            variant="Strawberry Kiwi",
        )
        codes = {row["off_code"] for row in candidates}
        assert "gatorlyte-kiwi" in codes
        hit = best_match("Gatorade", "Gatorlyte", "Strawberry Kiwi", None, candidates)
        assert hit is not None
        assert hit["sku"]["off_code"] == "gatorlyte-kiwi"
    finally:
        session.close()


def test_multiword_product_line_matches_same_catalog_brand(tmp_path):
    session = _session_with_rows(
        tmp_path,
        [_sku("glow-up-apple", "Glow Up", "Glow Up Apple Ginger")],
    )
    try:
        candidates = load_candidates(
            session,
            "Melting Forest",
            product_name="Glow Up",
            variant="Apple Ginger",
        )
        codes = {row["off_code"] for row in candidates}
        assert "glow-up-apple" in codes
        hit = best_match("Melting Forest", "Glow Up", "Apple Ginger", "12 fl oz", candidates)
        assert hit is not None
        assert hit["sku"]["off_code"] == "glow-up-apple"
        wrong = {
            "off_code": "wrong-green",
            "brand": "Green Valley",
            "product_name": "Sparkling Green Tea Lemon",
            "quantity": "12 fl oz",
            "search_text": "green valley sparkling green tea lemon 12 fl oz",
        }
        assert best_match("Arizona", "Sparkling Green Tea", "Lemon", "12 fl oz", [wrong]) is None
    finally:
        session.close()


def test_generic_product_lines_do_not_stand_in_for_brand():
    green_tea = {
        "off_code": "generic-green-tea",
        "brand": "Green Tea",
        "product_name": "Lemon",
        "quantity": "12 fl oz",
        "search_text": "green tea lemon 12 fl oz",
    }
    prebiotic = {
        "off_code": "generic-prebiotic",
        "brand": "Prebiotic Soda",
        "product_name": "Vintage Cola",
        "quantity": "12 fl oz",
        "search_text": "prebiotic soda vintage cola 12 fl oz",
    }
    glow = {
        "off_code": "glow-up-apple",
        "brand": "Glow Up",
        "product_name": "Glow Up Apple Ginger",
        "quantity": "12 fl oz",
        "search_text": "glow up glow up apple ginger 12 fl oz",
    }
    assert best_match("Arizona", "Green Tea", "Lemon", "12 fl oz", [green_tea]) is None
    assert best_match("Olipop", "Prebiotic Soda", "Vintage Cola", "12 fl oz", [prebiotic]) is None
    hit = best_match("Melting Forest", "Glow Up", "Apple Ginger", "12 fl oz", [glow])
    assert hit is not None
    assert hit["sku"]["off_code"] == "glow-up-apple"
    unrelated = {
        "off_code": "green-valley-lemon",
        "brand": "Green Valley",
        "product_name": "Lemon",
        "quantity": "12 fl oz",
        "search_text": "green valley lemon 12 fl oz",
    }
    assert best_match("Arizona", "Green Tea", "Lemon", "12 fl oz", [unrelated]) is None


def test_named_lines_match_when_catalog_brand_is_exactly_the_line():
    cases = [
        ("Glaceau", "Vitamin Water", "XXX", "Vitamin Water", "XXX", "20 oz", "vitamin-water"),
        ("Pure Leaf", "Peace Tea", "Razzleberry", "Peace Tea", "Razzleberry", "16 fl oz", "peace-tea"),
        ("Anheuser", "Bud Light", None, "Bud Light", "Bud Light", "12 fl oz", "bud-light"),
        ("Costa", "Coca-Cola", None, "Coca-Cola", "Coca-Cola", "12 fl oz", "coca-cola"),
        ("Keurig", "A&W", "Root Beer", "A&W", "Root Beer", "12 fl oz", "aw"),
        ("Melting Forest", "Glow Up", "Apple Ginger", "Glow Up", "Apple Ginger", "12 fl oz", "glow-up"),
    ]
    for brand, product, variant, cand_brand, cand_name, quantity, code in cases:
        candidate = {
            "off_code": code,
            "brand": cand_brand,
            "product_name": cand_name,
            "quantity": quantity,
            "search_text": f"{cand_brand} {cand_name} {quantity}".lower(),
        }
        hit = best_match(brand, product, variant, quantity, [candidate])
        assert hit is not None, product
        assert hit["sku"]["off_code"] == code


def test_spaced_parent_brand_can_carry_product_line():
    spaced = {
        "off_code": "gator-ade-lyte",
        "brand": "Gator Ade Gatorlyte",
        "product_name": "Strawberry Kiwi",
        "quantity": "20 oz",
        "search_text": "gator ade gatorlyte strawberry kiwi 20 oz",
    }
    regular = {
        "off_code": "gatorade-kiwi",
        "brand": "Gatorade",
        "product_name": "Strawberry Kiwi",
        "quantity": "20 oz",
        "search_text": "gatorade strawberry kiwi 20 oz",
    }
    hit = best_match("Gatorade", "Gatorlyte", "Strawberry Kiwi", "20 oz", [spaced, regular])
    assert hit is not None
    assert hit["sku"]["off_code"] == "gator-ade-lyte"
    assert best_match("Gatorade", "Gatorlyte", "Strawberry Kiwi", "20 oz", [regular]) is None


def test_similar_word_does_not_satisfy_product_line():
    creamy = {
        "off_code": "brand-creamy",
        "brand": "Brand",
        "product_name": "Creamy Vanilla",
        "quantity": "12 fl oz",
        "search_text": "brand creamy vanilla 12 fl oz",
    }
    cream = {
        "off_code": "brand-cream",
        "brand": "Brand",
        "product_name": "Cream Vanilla",
        "quantity": "12 fl oz",
        "search_text": "brand cream vanilla 12 fl oz",
    }
    assert best_match("Brand", "Cream", "Vanilla", None, [creamy]) is None
    hit = best_match("Brand", "Cream", "Vanilla", None, [creamy, cream])
    assert hit is not None
    assert hit["sku"]["off_code"] == "brand-cream"
    lemonade = {
        "off_code": "brand-lemonade",
        "brand": "Brand",
        "product_name": "Lemonade",
        "quantity": "12 fl oz",
        "search_text": "brand lemonade 12 fl oz",
    }
    grapefruit = {
        "off_code": "brand-grapefruit",
        "brand": "Brand",
        "product_name": "Grapefruit",
        "quantity": "12 fl oz",
        "search_text": "brand grapefruit 12 fl oz",
    }
    assert best_match("Brand", "Soda", "Lemon", None, [lemonade]) is None
    assert best_match("Brand", "Soda", "Grape", None, [grapefruit]) is None
