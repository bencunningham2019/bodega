from pathlib import Path

from api.ab_vision import compare_lists, load_cached_grok, summarize_arm
from api.claude_vision import estimate_cost_usd, photo_payload
from api.score import label


def test_photo_payload_shelftest2_under_claude_limit():
    _b64, media_type, meta = photo_payload(Path("photos/shelfTest2.jpg"))
    assert media_type == "image/jpeg"
    assert meta["within_claude_limit"] is True
    assert meta["bytes"] > 0


def test_photo_payload_shelftest3_under_claude_limit():
    _b64, _media_type, meta = photo_payload(Path("photos/shelfTest3.jpg"))
    assert meta["within_claude_limit"] is True
    assert meta["base64_bytes"] < 10 * 1024 * 1024


def test_compare_lists_overlap_and_uniques():
    grok = [
        {"brand": "Sprite", "product_name": "Sprite", "variant": None},
        {"brand": "Fanta", "product_name": "Orange", "variant": None},
    ]
    claude = [
        {"brand": "Sprite", "product_name": "Sprite", "variant": None},
        {"brand": "Gatorade", "product_name": "Thirst Quencher", "variant": "Orange"},
    ]
    result = compare_lists(grok, claude)
    assert result["overlap"] == 1
    assert result["only_grok"] == [label(grok[1])]
    assert result["only_claude"] == [label(claude[1])]


def test_summarize_arm_counts_variants_and_sizes():
    beverages = [
        {"brand": "Gatorade", "product_name": "Thirst Quencher", "variant": "Orange", "size": None, "confidence": 0.6},
        {"brand": "Sprite", "product_name": "Sprite", "variant": None, "size": "12 oz", "confidence": 0.9},
    ]
    summary = summarize_arm("claude", beverages, {"elapsed_s": 8.0})
    assert summary["count"] == 2
    assert summary["with_variant"] == 1
    assert summary["with_size"] == 1
    assert summary["below_0_75"] == 1
    assert summary["avg_confidence"] == 0.75


def test_cached_grok_shelftest3_if_present():
    cached = load_cached_grok("photos/shelfTest3.jpg")
    if cached is None:
        return
    assert cached["beverages"]
    assert cached["source"].endswith("shelfTest3.json")


def test_estimate_cost_usd():
    assert estimate_cost_usd(1_000_000, 1_000_000) == 24.0
    assert estimate_cost_usd(None, 10) is None
