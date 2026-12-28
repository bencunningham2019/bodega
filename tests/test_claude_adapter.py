from pathlib import Path
from unittest.mock import patch

from api.claude_vision import (
    CASCADE_EFFORT_MAP,
    analyze_for_scan,
    map_cascade_effort,
    payload_from_source,
)
from api.image import bytes_to_data_url, sniff_image_mime
from api.scan import analyze_cascade, resolve_analyzer, run_scan
from api.vision import Beverage, Category, ShelfScan, analyze_with_usage as grok_analyze


def test_default_analyzer_is_claude():
    assert resolve_analyzer() is analyze_for_scan
    assert resolve_analyzer("claude") is analyze_for_scan
    assert resolve_analyzer(None) is analyze_for_scan


def test_grok_analyzer_requires_explicit_flag():
    assert resolve_analyzer("grok") is grok_analyze


def test_cascade_effort_mapping_is_exact():
    assert CASCADE_EFFORT_MAP["low"] == "medium"
    assert CASCADE_EFFORT_MAP["high"] == "high"
    assert map_cascade_effort("low") == "medium"
    assert map_cascade_effort("high") == "high"
    assert map_cascade_effort("medium") == "medium"
    assert map_cascade_effort(None) == "medium"


def test_payload_from_data_url_matches_production_encode():
    data = Path("photos/shelfTest2.jpg").read_bytes()
    data_url = bytes_to_data_url(data, "image/jpeg")
    b64, media_type, meta = payload_from_source(data_url)
    assert media_type == "image/jpeg"
    assert meta["source"] == "data_url"
    assert meta["within_claude_limit"] is True
    assert b64 == data_url.split(",", 1)[1]


def test_analyze_for_scan_maps_low_to_medium_and_accepts_data_url():
    captured = {}

    def fake_analyze(photo_path, model=None, effort=None, max_tokens=None, reasoning_effort=None):
        captured["photo_path"] = photo_path
        captured["effort"] = effort
        captured["reasoning_effort"] = reasoning_effort
        scan = ShelfScan(
            beverages=[
                Beverage(
                    brand="Sprite",
                    product_name="Sprite",
                    category=Category.soda,
                    container="bottle",
                    confidence=0.96,
                )
            ]
        )
        return scan, {"model": "claude-opus-5-6", "reasoning_effort": effort, "provider": "claude"}

    data_url = "data:image/jpeg;base64,abc"
    with patch("api.claude_vision.analyze_with_usage", side_effect=fake_analyze):
        scan, usage = analyze_for_scan(data_url, reasoning_effort="low")

    assert captured["photo_path"] == data_url
    assert captured["effort"] == "medium"
    assert captured["reasoning_effort"] == "low"
    assert scan.beverages[0].brand == "Sprite"
    assert usage["reasoning_effort"] == "medium"


def test_cascade_keeps_discarded_low_pass():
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

    def analyzer(image_url, model=None, reasoning_effort=None):
        if reasoning_effort == "low":
            return low, {"reasoning_effort": "low", "model": "grok-4.7"}
        return high, {"reasoning_effort": "high", "model": "grok-4.7"}

    scan, usage, effort = analyze_cascade("data:image/jpeg;base64,xx", "ok", analyzer=analyzer)
    assert effort == "high"
    assert scan.beverages[0].confidence == 0.95
    assert usage["escalated"] is True
    assert len(usage["vision_passes"]) == 2
    assert usage["vision_passes"][0]["discarded"] is True
    assert usage["vision_passes"][0]["beverages"][0]["confidence"] == 0.4
    assert usage["vision_passes"][1]["discarded"] is False


def test_run_scan_records_stage_timings_without_persist():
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

    def analyzer(image_url, model=None, reasoning_effort=None):
        assert image_url.startswith("data:image/jpeg;base64,")
        return confident, {
            "model": "grok-4.7",
            "reasoning_effort": reasoning_effort,
            "elapsed_s": 0.01,
        }

    photo = Path("photos/shelfTest2.jpg").read_bytes()
    with patch("api.scan.database_url", return_value=None):
        result = run_scan(photo, photo_path="photos/shelfTest2.jpg", analyzer=analyzer)

    timings = result["timings"]
    assert result["rejected"] is False
    assert result["route_tier"] == "low"
    assert timings["quality_s"] >= 0
    assert timings["image_encode_s"] >= 0
    assert len(timings["vision_passes"]) == 1
    assert timings["vision_passes"][0]["cascade_effort"] == "low"
    assert timings["catalog_match_s"] >= 0
    assert timings["off_fallback_s"] == 0
    assert timings["persist_s"] == 0
    assert timings["wall_s"] >= timings["quality_s"]
    assert result["beverages"][0]["brand"] == "Fanta"
    assert result["matches"][0]["brand"] == "Fanta"
    assert result["matches"][0]["match_status"] == "unmatched"
    assert result["matches"][0]["sku"] is None


def _png_bytes() -> bytes:
    from io import BytesIO

    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (32, 32), (20, 80, 140)).save(buf, format="PNG")
    return buf.getvalue()


def test_sniff_image_mime_detects_png_and_jpeg():
    jpeg = Path("photos/shelfTest2.jpg").read_bytes()
    png = _png_bytes()
    assert sniff_image_mime(jpeg) == "image/jpeg"
    assert sniff_image_mime(png) == "image/png"


def _jpeg_with_orientation(width: int, height: int, orientation: int) -> bytes:
    from io import BytesIO

    from PIL import Image

    image = Image.new("RGB", (width, height), (200, 30, 30))
    exif = image.getexif()
    exif[0x0112] = orientation
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=90, exif=exif)
    return buf.getvalue()


def test_fit_image_for_claude_applies_exif_orientation():
    from io import BytesIO

    from PIL import Image

    from api.claude_vision import fit_image_for_claude

    raw = _jpeg_with_orientation(80, 40, 6)
    with patch("api.claude_vision.CLAUDE_MAX_DIMENSION", 60):
        fitted, mime, resized = fit_image_for_claude(raw, "image/jpeg")
    assert resized is True
    assert mime == "image/jpeg"
    image = Image.open(BytesIO(fitted))
    assert image.size[1] > image.size[0]
    assert abs((image.size[1] / image.size[0]) - 2) < 0.2


def test_fit_image_for_claude_passes_through_when_dimension_probe_fails():
    from io import BytesIO

    from PIL import Image

    from api.claude_vision import fit_image_for_claude

    buf = BytesIO()
    Image.new("RGB", (80, 40), (10, 20, 30)).save(buf, format="JPEG", quality=90)
    raw = buf.getvalue()[:-10]
    fitted, mime, resized = fit_image_for_claude(raw, "image/jpeg")
    assert fitted == raw
    assert mime == "image/jpeg"
    assert resized is False


def test_fit_image_for_claude_passes_through_malformed_exif():
    from io import BytesIO

    from PIL import Image

    from api.claude_vision import fit_image_for_claude

    buf = BytesIO()
    Image.new("RGB", (32, 32), (12, 24, 36)).save(buf, format="JPEG", quality=85)
    jpeg = buf.getvalue()
    app1 = b"Exif\x00\x00" + b"II*\x00\x08\x00\x00\x00\xff"
    segment = b"\xff\xe1" + (len(app1) + 2).to_bytes(2, "big") + app1
    raw = b"\xff\xd8" + segment + jpeg[2:]
    fitted, mime, resized = fit_image_for_claude(raw, "image/jpeg")
    assert fitted == raw
    assert mime == "image/jpeg"
    assert resized is False


def test_fit_image_for_claude_enforces_dimension_limit():
    from io import BytesIO

    from PIL import Image

    from api.claude_vision import fit_image_for_claude

    buf = BytesIO()
    Image.new("RGB", (240, 40), (30, 30, 200)).save(buf, format="PNG")
    raw = buf.getvalue()
    with patch("api.claude_vision.CLAUDE_MAX_DIMENSION", 100):
        fitted, mime, resized = fit_image_for_claude(raw, "image/png")
    assert resized is True
    assert mime == "image/jpeg"
    image = Image.open(BytesIO(fitted))
    assert max(image.size) <= 100


def test_fit_image_for_claude_resizes_oversized_payload():
    from io import BytesIO

    from PIL import Image

    from api.claude_vision import CLAUDE_MAX_BASE64_BYTES, fit_image_for_claude

    buf = BytesIO()
    Image.new("RGB", (1200, 1200), (180, 40, 40)).save(buf, format="PNG")
    raw = buf.getvalue()
    with patch("api.claude_vision.CLAUDE_MAX_BASE64_BYTES", 8_000):
        fitted, mime, resized = fit_image_for_claude(raw, "image/png")
    assert resized is True
    assert mime == "image/jpeg"
    import base64

    assert len(base64.b64encode(fitted)) <= 8_000
    assert CLAUDE_MAX_BASE64_BYTES > 8_000


def test_payload_from_mislabeled_png_data_url_uses_png_media_type():
    png = _png_bytes()
    mislabeled = bytes_to_data_url(png, "image/jpeg")
    _b64, media_type, meta = payload_from_source(mislabeled)
    assert media_type == "image/png"
    assert meta["source"] == "data_url"


def test_run_scan_encodes_png_with_png_mime():
    captured = {}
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

    def analyzer(image_url, model=None, reasoning_effort=None):
        captured["image_url"] = image_url
        return confident, {
            "model": "claude-opus-5-6",
            "reasoning_effort": "medium",
            "elapsed_s": 0.01,
        }

    png = _png_bytes()
    with patch("api.scan.database_url", return_value=None), patch(
        "api.scan.assess_image", return_value={"status": "ok", "hints": [], "metrics": {}}
    ):
        run_scan(png, mime="image/jpeg", analyzer=analyzer)

    assert captured["image_url"].startswith("data:image/png;base64,")
