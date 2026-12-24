"""Claude vision analyzer that returns the same ShelfScan shape as api.vision."""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from api.vision import PROMPT, ShelfScan, _strip_json_fences

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-6")
CLAUDE_EFFORT = os.getenv("CLAUDE_EFFORT", "medium")
CLAUDE_MAX_TOKENS = int(os.getenv("CLAUDE_MAX_TOKENS", "20000"))
# Claude API limit is 10 MB of base64 image payload.
CLAUDE_MAX_BASE64_BYTES = 10 * 1024 * 1024
INPUT_USD_PER_MTOK = 4.0
OUTPUT_USD_PER_MTOK = 20.0


def estimate_cost_usd(input_tokens: Optional[int], output_tokens: Optional[int]) -> Optional[float]:
    if input_tokens is None or output_tokens is None:
        return None
    return round(
        (input_tokens / 1_000_000) * INPUT_USD_PER_MTOK
        + (output_tokens / 1_000_000) * OUTPUT_USD_PER_MTOK,
        6,
    )


def photo_payload(path: Path) -> tuple[str, str, dict[str, Any]]:
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    media_type = "image/jpeg"
    meta = {
        "path": str(path),
        "bytes": len(data),
        "base64_bytes": len(b64),
        "within_claude_limit": len(b64) <= CLAUDE_MAX_BASE64_BYTES,
    }
    if not meta["within_claude_limit"]:
        raise ValueError(
            f"{path} is {len(b64)} base64 bytes; Claude's image limit is "
            f"{CLAUDE_MAX_BASE64_BYTES} base64 bytes."
        )
    return b64, media_type, meta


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
) -> tuple[ShelfScan, dict[str, Any]]:
    load_dotenv()
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is not set")

    import anthropic

    selected_model = model or os.getenv("CLAUDE_MODEL", CLAUDE_MODEL)
    selected_effort = effort or os.getenv("CLAUDE_EFFORT", CLAUDE_EFFORT)
    selected_max_tokens = max_tokens or int(os.getenv("CLAUDE_MAX_TOKENS", str(CLAUDE_MAX_TOKENS)))
    path = Path(photo_path)
    image_b64, media_type, image_meta = photo_payload(path)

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
    return scan, usage
