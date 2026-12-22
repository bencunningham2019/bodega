from collections import deque
from datetime import datetime, timezone
import os
import time
from typing import Any, Optional

import httpx
from dotenv import load_dotenv

load_dotenv()

SEARCH_URL = "https://search.openfoodfacts.org/search"
FIELDS = "code,product_name,brands,quantity,image_front_url,nutriments,categories_tags"


class OffBudget:
    def __init__(self, per_minute: int = 10, daily_cap: Optional[int] = None):
        self.per_minute = per_minute
        self.daily_cap = daily_cap if daily_cap is not None else int(os.getenv("OFF_DAILY_SEARCH_CAP", "200"))
        self._minute: deque[float] = deque()
        self._day = datetime.now(timezone.utc).date()
        self._day_count = 0

    def allow(self) -> tuple[bool, str]:
        now = time.time()
        today = datetime.now(timezone.utc).date()
        if today != self._day:
            self._day = today
            self._day_count = 0
        while self._minute and now - self._minute[0] > 60:
            self._minute.popleft()
        if self._day_count >= self.daily_cap:
            return False, "daily_cap"
        if len(self._minute) >= self.per_minute:
            return False, "rate_limit"
        return True, "ok"

    def record(self) -> None:
        self._minute.append(time.time())
        self._day_count += 1


BUDGET = OffBudget()


def user_agent() -> str:
    return os.getenv("OFF_USER_AGENT", "bodega/0.1 (bodega-dev@example.com)")


def search_products(query: str, client: Optional[httpx.Client] = None) -> dict[str, Any]:
    allowed, reason = BUDGET.allow()
    if not allowed:
        return {"ok": False, "skipped": True, "reason": reason, "products": []}

    own_client = client is None
    http = client or httpx.Client(timeout=10.0)
    try:
        BUDGET.record()
        response = http.get(
            SEARCH_URL,
            params={
                "q": query,
                "page_size": 10,
                "fields": FIELDS,
                "langs": "en",
            },
            headers={"User-Agent": user_agent()},
        )
        if response.status_code in {429, 503}:
            return {
                "ok": False,
                "skipped": True,
                "reason": f"http_{response.status_code}",
                "products": [],
            }
        response.raise_for_status()
        payload = response.json()
        hits = payload.get("hits") or payload.get("products") or []
        products = []
        for hit in hits:
            products.append(
                {
                    "off_code": str(hit.get("code") or ""),
                    "brand": hit.get("brands"),
                    "product_name": hit.get("product_name"),
                    "quantity": hit.get("quantity"),
                    "categories": ",".join(hit.get("categories_tags") or [])
                    if isinstance(hit.get("categories_tags"), list)
                    else hit.get("categories_tags"),
                    "image_front_url": hit.get("image_front_url"),
                    "nutriments": hit.get("nutriments"),
                    "search_text": " ".join(
                        str(part)
                        for part in [hit.get("brands"), hit.get("product_name"), hit.get("quantity")]
                        if part
                    ),
                    "source": "api",
                }
            )
        return {"ok": True, "skipped": False, "reason": None, "products": products}
    except httpx.TimeoutException:
        return {"ok": False, "skipped": True, "reason": "timeout", "products": []}
    except httpx.HTTPError as exc:
        return {"ok": False, "skipped": True, "reason": f"http_error:{exc}", "products": []}
    finally:
        if own_client:
            http.close()


def build_query(brand: str, product_name: str, variant: Optional[str]) -> str:
    terms = [f'categories_tags:"en:beverages"']
    if brand:
        terms.append(f'brands:"{brand}"')
    extra = " ".join(part for part in [product_name, variant] if part)
    if extra:
        terms.append(extra)
    return " ".join(terms)
