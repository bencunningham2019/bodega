from enum import Enum
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from xai_sdk import Client
from xai_sdk.chat import image, system, user

from api.image import to_data_url

load_dotenv()
MODEL = os.getenv("GROK_MODEL", "grok-4.7")
REASONING_EFFORT = os.getenv("GROK_REASONING_EFFORT", "low")


class Category(str, Enum):
    soda = "soda"
    energy_drink = "energy drink"
    iced_tea = "iced tea"
    juice = "juice"
    water = "water"
    sparkling_water = "sparkling water"
    coffee_drink = "coffee drink"
    sports_drink = "sports drink"
    kombucha = "kombucha"
    beer = "beer"
    other = "other"


class Beverage(BaseModel):
    brand: str = Field(description="Printed brand, e.g. 'poppi' or 'AriZona'")
    product_name: str = Field(
        description=(
            "Generalized product line or category, broader than brand, "
            "e.g. 'Prebiotic Soda' or 'Green Tea'"
        ),
    )
    variant: Optional[str] = Field(
        default=None,
        description=(
            "Flavor when one is visible, e.g. 'Ginger Lime'. "
            "If the label is sugar-free, zero, or diet, include that marker with the flavor, "
            "e.g. 'Orange Sugar Free'. Use a diet marker alone only when no flavor is printed."
        ),
    )
    category: Category = Field(description="Beverage category")
    container: str = Field(description="Container type: can, bottle, carton, or other")
    size: Optional[str] = Field(
        default=None,
        description="Printed size if readable, e.g. '23 fl oz' or '2L'",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence from 0.0 to 1.0 that this beverage is accurately identified",
    )


class ShelfScan(BaseModel):
    beverages: list[Beverage] = Field(
        default_factory=list,
        description="Unique beverage SKUs visible in the cooler (each SKU listed once)",
    )


PROMPT = (
    "You catalogue drinks in NYC deli coolers. "
    "List each unique beverage SKU you can see ONCE (one entry per distinct brand + product + variant + size). "
    "Do not count units or facings, and ignore duplicate bottles or cans beside or behind each other. "
    "Do not guess products you cannot see; if a label is partly hidden or blurry, lower confidence. "
    "Fill the drink fields this way: "
    "brand is the printed brand; "
    "product_name is the generalized product line or category, broader than the brand "
    "(example: Prebiotic Soda); "
    "variant is always the flavor when one is visible (example: Ginger Lime). "
    "If the label is sugar-free, zero, or diet, include that marker with the flavor "
    "(example: Orange Sugar Free). "
    "Do not repeat the same words across brand, product_name, and variant unless the label itself does."
)


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


def _extract_usage(response: Any, model: str, reasoning_effort: str, elapsed_s: float) -> dict[str, Any]:
    usage = getattr(response, "usage", None)
    return {
        "model": model,
        "reasoning_effort": reasoning_effort,
        "elapsed_s": round(elapsed_s, 2),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "prompt_text_tokens": getattr(usage, "prompt_text_tokens", None),
        "prompt_image_tokens": getattr(usage, "prompt_image_tokens", None),
        "reasoning_tokens": getattr(usage, "reasoning_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
        "cost_usd": getattr(response, "cost_usd", None),
    }


def analyze_with_usage(
    image_url: str,
    model: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
) -> tuple[ShelfScan, dict[str, Any]]:
    load_dotenv()
    selected_model = model or os.getenv("GROK_MODEL", MODEL)
    selected_effort = reasoning_effort or os.getenv("GROK_REASONING_EFFORT", REASONING_EFFORT)
    client = Client(api_key=os.getenv("XAI_API_KEY"), timeout=3600)

    # Plan A: structured output via chat.parse
    t0 = time.perf_counter()
    try:
        chat = client.chat.create(
            model=selected_model,
            reasoning_effort=selected_effort,
        )
        chat.append(system(PROMPT))
        chat.append(user(image(image_url, detail="high")))
        response, scan = chat.parse(ShelfScan)
        usage = _extract_usage(response, selected_model, selected_effort, time.perf_counter() - t0)
        return scan, usage
    except Exception as exc:
        print(
            f"[step2] chat.parse failed ({exc}); using JSON mode fallback.",
            file=sys.stderr,
        )

    # Plan B: JSON mode with explicit schema and manual validation
    schema_json = json.dumps(ShelfScan.model_json_schema())
    fallback_prompt = (
        f"{PROMPT}\n\n"
        "Return ONLY valid JSON matching this JSON Schema:\n"
        f"{schema_json}"
    )
    t1 = time.perf_counter()
    chat = client.chat.create(
        model=selected_model,
        reasoning_effort=selected_effort,
        response_format="json_object",
    )
    chat.append(system(fallback_prompt))
    chat.append(user(image(image_url, detail="high")))
    response = chat.sample()
    scan = ShelfScan.model_validate_json(_strip_json_fences(response.content))
    usage = _extract_usage(response, selected_model, selected_effort, time.perf_counter() - t1)
    return scan, usage


def analyze(
    image_url: str,
    model: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
) -> ShelfScan:
    scan, _usage = analyze_with_usage(
        image_url,
        model=model,
        reasoning_effort=reasoning_effort,
    )
    return scan


def format_beverage(b: Beverage) -> str:
    return (
        f"{b.confidence:.2f} {b.brand} | {b.product_name} | "
        f"{b.variant or '-'} | {b.category.value} | {b.size or '-'}"
    )


def format_usage(u: dict[str, Any]) -> str:
    cost_str = f"${u['cost_usd']:.6f}" if u.get("cost_usd") is not None else "n/a"
    return (
        f"Usage ({u['model']}, reasoning={u['reasoning_effort']}, {u['elapsed_s']}s): "
        f"prompt={u['prompt_tokens']} (text={u['prompt_text_tokens']}, image={u['prompt_image_tokens']}), "
        f"reasoning={u['reasoning_tokens']}, completion={u['completion_tokens']}, "
        f"total={u['total_tokens']} | cost={cost_str}"
    )


def main() -> None:
    photo = sys.argv[1] if len(sys.argv) > 1 else "photos/shelfTest2.jpg"
    selected_model = os.getenv("GROK_MODEL", MODEL)
    selected_effort = os.getenv("GROK_REASONING_EFFORT", REASONING_EFFORT)
    print(f"Sending {photo} to {selected_model} (reasoning_effort={selected_effort})...", flush=True)

    scan, usage = analyze_with_usage(
        to_data_url(photo),
        model=selected_model,
        reasoning_effort=selected_effort,
    )
    for bev in scan.beverages:
        print(format_beverage(bev))
    out_path = Path("artifacts/last_scan.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(scan.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {len(scan.beverages)} unique beverages to {out_path}")
    print(format_usage(usage))


if __name__ == "__main__":
    main()
