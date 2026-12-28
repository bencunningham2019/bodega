"""Claude vision analyzer that returns the same ShelfScan shape as api.vision."""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from api.image import sniff_image_mime
from api.vision import PROMPT, ShelfScan, _strip_json_fences

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-6")
CLAUDE_EFFORT = os.getenv("CLAUDE_EFFORT", "medium")
CLAUDE_MAX_TOKENS = int(os.getenv("CLAUDE_MAX_TOKENS", "20000"))
# Claude API limit is 10 MB of base64 image payload.
CLAUDE_MAX_BASE64_BYTES = 10 * 1024 * 1024
# Claude rejects images wider or taller than 8000 px.
CLAUDE_MAX_DIMENSION = 8000
INPUT_USD_PER_MTOK = 4.0
OUTPUT_USD_PER_MTOK = 20.0

# Production cascade still requests Grok efforts. Map those onto Claude:
# first pass "low" -> "medium" (the requested Claude default),
# escalation "high" -> "high". Direct Claude effort names pass through.
CASCADE_EFFORT_MAP = {
    "low": "medium",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}


def estimate_cost_usd(input_tokens: Optional[int], output_tokens: Optional[int]) -> Optional[float]:
    if input_tokens is None or output_tokens is None:
        return None
    return round(
        (input_tokens / 1_000_000) * INPUT_USD_PER_MTOK
        + (output_tokens / 1_000_000) * OUTPUT_USD_PER_MTOK,
        6,
    )


def map_cascade_effort(reasoning_effort: Optional[str]) -> str:
    if not reasoning_effort:
        return os.getenv("CLAUDE_EFFORT", CLAUDE_EFFORT)
    mapped = CASCADE_EFFORT_MAP.get(reasoning_effort)
    if mapped is None:
        raise ValueError(
            f"Unsupported cascade effort {reasoning_effort!r}; "
            f"expected one of {sorted(CASCADE_EFFORT_MAP)}"
        )
    return mapped


def _image_dimensions(data: bytes) -> tuple[int, int]:
    from io import BytesIO

    from PIL import Image, ImageOps

    image = ImageOps.exif_transpose(Image.open(BytesIO(data)))
    return image.size


def fit_image_for_claude(data: bytes, mime: str) -> tuple[bytes, str, bool]:
    within_bytes = len(base64.b64encode(data)) <= CLAUDE_MAX_BASE64_BYTES
    try:
        width, height = _image_dimensions(data)
    except Exception:
        # A payload that already fits can still be sent if pixels or EXIF
        # cannot be inspected. Oversized payloads still need a successful decode.
        if within_bytes:
            return data, mime, False
        raise
    within_dimensions = max(width, height) <= CLAUDE_MAX_DIMENSION
    if within_bytes and within_dimensions:
        return data, mime, False

    from io import BytesIO

    from PIL import Image, ImageOps

    image = ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGB")
    if max(image.size) > CLAUDE_MAX_DIMENSION:
        scale = CLAUDE_MAX_DIMENSION / max(image.size)
        image = image.resize(
            (
                max(1, int(image.size[0] * scale)),
                max(1, int(image.size[1] * scale)),
            )
        )
    quality = 85
    scale = 1.0
    fitted = data
    fitted_mime = "image/jpeg"
    for _ in range(10):
        work = image
        if scale < 1.0:
            work = image.resize(
                (
                    max(1, int(image.size[0] * scale)),
                    max(1, int(image.size[1] * scale)),
                )
            )
        buf = BytesIO()
        work.save(buf, format="JPEG", quality=quality, optimize=True)
        fitted = buf.getvalue()
        fitted_width, fitted_height = work.size
        if (
            len(base64.b64encode(fitted)) <= CLAUDE_MAX_BASE64_BYTES
            and max(fitted_width, fitted_height) <= CLAUDE_MAX_DIMENSION
        ):
            return fitted, fitted_mime, True
        if quality > 50:
            quality -= 10
        else:
            scale *= 0.8
    raise ValueError(
        f"image is {len(base64.b64encode(fitted))} base64 bytes after resizing; "
        f"Claude's image limit is {CLAUDE_MAX_BASE64_BYTES} base64 bytes "
        f"and {CLAUDE_MAX_DIMENSION} px."
    )


def photo_payload(path: Path) -> tuple[str, str, dict[str, Any]]:
    data = path.read_bytes()
    media_type = sniff_image_mime(data)
    data, media_type, resized = fit_image_for_claude(data, media_type)
    b64 = base64.b64encode(data).decode("ascii")
    meta = {
        "path": str(path),
        "bytes": len(data),
        "base64_bytes": len(b64),
        "within_claude_limit": len(b64) <= CLAUDE_MAX_BASE64_BYTES,
        "resized_for_claude": resized,
    }
    if not meta["within_claude_limit"]:
        raise ValueError(
            f"{path} is {len(b64)} base64 bytes; Claude's image limit is "
            f"{CLAUDE_MAX_BASE64_BYTES} base64 bytes."
        )
    return b64, media_type, meta


def payload_from_source(source: str | Path) -> tuple[str, str, dict[str, Any]]:
    text = str(source)
    if text.startswith("data:") and ";base64," in text:
        header, b64 = text.split(",", 1)
        declared = header[5:].split(";")[0] or "image/jpeg"
        raw = base64.b64decode(b64)
        media_type = sniff_image_mime(raw, declared)
        raw, media_type, resized = fit_image_for_claude(raw, media_type)
        b64 = base64.b64encode(raw).decode("ascii")
        meta = {
            "path": None,
            "source": "data_url",
            "bytes": len(raw),
            "base64_bytes": len(b64),
            "within_claude_limit": len(b64) <= CLAUDE_MAX_BASE64_BYTES,
            "resized_for_claude": resized,
        }
        if not meta["within_claude_limit"]:
            raise ValueError(
                f"data URL is {len(b64)} base64 bytes; Claude's image limit is "
                f"{CLAUDE_MAX_BASE64_BYTES} base64 bytes."
            )
        return b64, media_type, meta
    return photo_payload(Path(source))


def _usage_dict(response: Any, model: str, effort: str, elapsed_s: float) -> dict[str, Any]:
    usage = getattr(response, "usage", None)
    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    cache_read = getattr(usage, "cache_read_input_tokens", None)
    cache_write = getattr(usage, "cache_creation_input_tokens", None)
    return {
        "model": model,
        "reasoning_effort": effort,
        "elapsed_s": round(elapsed_s, 2),
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": (
            None
            if input_tokens is None or output_tokens is None
            else input_tokens + output_tokens
        ),
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_write,
        "cost_usd": estimate_cost_usd(input_tokens, output_tokens),
        "stop_reason": getattr(response, "stop_reason", None),
    }


def _text_from_response(response: Any) -> str:
    chunks: list[str] = []
    for block in getattr(response, "content", []) or []:
        if getattr(block, "type", None) == "text" and getattr(block, "text", None):
            chunks.append(block.text)
    return "\n".join(chunks).strip()


def analyze_with_usage(
    photo_path: str | Path,
    model: Optional[str] = None,
    effort: Optional[str] = None,
    max_tokens: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
) -> tuple[ShelfScan, dict[str, Any]]:
    load_dotenv()
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is not set")

    import anthropic

    selected_model = model or os.getenv("CLAUDE_MODEL", CLAUDE_MODEL)
    selected_effort = effort or (
        map_cascade_effort(reasoning_effort) if reasoning_effort else None
    ) or os.getenv("CLAUDE_EFFORT", CLAUDE_EFFORT)
    selected_max_tokens = max_tokens or int(os.getenv("CLAUDE_MAX_TOKENS", str(CLAUDE_MAX_TOKENS)))
    image_b64, media_type, image_meta = payload_from_source(photo_path)

    client = anthropic.Anthropic(timeout=3600)
    t0 = time.perf_counter()
    parse = getattr(client.messages, "parse", None)
    if parse is not None:
        response = parse(
            model=selected_model,
            max_tokens=selected_max_tokens,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": image_b64,
                            },
                        },
                        {
                            "type": "text",
                            "text": (
                                f"{PROMPT}\n"
                                "Return only the structured beverage list for this cooler photo."
                            ),
                        },
                    ],
                }
            ],
            output_format=ShelfScan,
            output_config={"effort": selected_effort},
        )
        parsed = getattr(response, "parsed_output", None)
        if parsed is None:
            scan = ShelfScan.model_validate_json(_strip_json_fences(_text_from_response(response)))
        elif isinstance(parsed, ShelfScan):
            scan = parsed
        else:
            scan = ShelfScan.model_validate(parsed)
    else:
        schema = ShelfScan.model_json_schema()
        response = client.messages.create(
            model=selected_model,
            max_tokens=selected_max_tokens,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": image_b64,
                            },
                        },
                        {
                            "type": "text",
                            "text": (
                                f"{PROMPT}\n"
                                "Return ONLY valid JSON matching this JSON Schema:\n"
                                f"{json.dumps(schema)}"
                            ),
                        },
                    ],
                }
            ],
            output_config={
                "effort": selected_effort,
                "format": {"type": "json_schema", "schema": schema},
            },
        )
        scan = ShelfScan.model_validate_json(_strip_json_fences(_text_from_response(response)))

    usage = _usage_dict(response, selected_model, selected_effort, time.perf_counter() - t0)
    usage["image"] = image_meta
    usage["provider"] = "claude"
    if reasoning_effort:
        usage["cascade_effort"] = reasoning_effort
    return scan, usage


def analyze_for_scan(
    image_url: str,
    model: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
) -> tuple[ShelfScan, dict[str, Any]]:
    """Grok-compatible analyzer for api.scan.run_scan / analyze_cascade."""
    return analyze_with_usage(
        image_url,
        model=model,
        reasoning_effort=reasoning_effort,
        effort=map_cascade_effort(reasoning_effort),
    )
