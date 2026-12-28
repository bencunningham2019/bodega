import os
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from api.scan import run_scan
from api.vision import Beverage

load_dotenv()

app = FastAPI(title="Deli Drinks test API")

ALLOWED = {"image/jpeg", "image/png", "image/webp"}
MAX_BYTES = 25 * 1024 * 1024


class AnalyzeResponse(BaseModel):
    quality: dict[str, Any]
    beverages: list[Beverage] = Field(default_factory=list)
    matches: list[dict[str, Any]] = Field(default_factory=list)
    usage: dict[str, Any] | None = None
    route_tier: str
    rejected: bool = False


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_photo(file: UploadFile = File(...)) -> AnalyzeResponse:
    if file.content_type not in ALLOWED:
        raise HTTPException(
            status_code=415,
            detail=f"Use JPEG, PNG or WebP (got {file.content_type})",
        )

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 25 MiB")

    load_dotenv()
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY is not set")

    try:
        result = await run_in_threadpool(run_scan, data, file.content_type)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Vision analysis failed: {exc}",
        ) from exc

    if result.get("rejected"):
        raise HTTPException(status_code=422, detail=result["quality"])
    return AnalyzeResponse(**result)
