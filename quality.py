from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, ImageFilter


def _laplacian_variance(gray: np.ndarray) -> float:
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    padded = np.pad(gray.astype(np.float32), 1, mode="edge")
    acc = np.zeros_like(gray, dtype=np.float32)
    for i in range(3):
        for j in range(3):
            acc += kernel[i, j] * padded[i : i + gray.shape[0], j : j + gray.shape[1]]
    return float(acc.var())


def assess_image(data: bytes) -> dict[str, Any]:
    hints: list[str] = []
    try:
        image = Image.open(BytesIO(data))
        image.load()
    except Exception:
        return {
            "status": "reject",
            "hints": ["Could not decode image. Use JPEG, PNG, or WebP."],
            "metrics": {},
        }

    rgb = image.convert("RGB")
    width, height = rgb.size
    longest = max(width, height)
    gray_img = rgb.convert("L")
    gray = np.asarray(gray_img, dtype=np.float32)
    blur = _laplacian_variance(gray)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    glare_ratio = float((gray >= 245).mean())

    # Mild sharpen check using PIL edge filter variance as a second signal.
    edges = np.asarray(gray_img.filter(ImageFilter.FIND_EDGES), dtype=np.float32)
    edge_var = float(edges.var())

    metrics = {
        "width": width,
        "height": height,
        "longest_side": longest,
        "blur": round(blur, 2),
        "edge_var": round(edge_var, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "glare_ratio": round(glare_ratio, 4),
    }

    status = "ok"
    if longest < 500 or blur < 20 or contrast < 18:
        status = "reject"
    elif longest < 800 or blur < 45 or contrast < 28 or brightness < 40 or brightness > 220 or glare_ratio > 0.18:
        status = "warn"

    if longest < 800:
        hints.append("Move closer or use a higher-resolution photo so labels are readable.")
    if blur < 45:
        hints.append("Hold steady; this photo looks blurry.")
    if brightness < 40:
        hints.append("The photo is too dark. Add light or open the cooler door.")
    if brightness > 220 or glare_ratio > 0.18:
        hints.append("Reduce glare from cooler glass or overhead lights.")
    if contrast < 28:
        hints.append("Increase contrast: shoot straight-on, one door at a time.")
    if width > height * 1.3 and longest < 900:
        hints.append("This looks like a wide, low-detail shot. Photograph one cooler door.")

    if status == "ok" and not hints:
        hints.append("Photo quality looks good enough to scan.")

    return {"status": status, "hints": hints, "metrics": metrics}
