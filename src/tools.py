from __future__ import annotations

import re
from difflib import SequenceMatcher

from .data import AgencyData, normalize_postcode, normalize_text


UK_POSTCODE_RE = re.compile(r"^(?=[A-Z0-9 ]{5,8}$)[A-Z]{1,2}\d[A-Z\d]? ?\d[A-Z]{2}$", re.I)


def valid_postcode(value: str) -> bool:
    compact = "".join(value.strip().upper().split())
    return bool(re.fullmatch(r"[A-Z]{1,2}\d[A-Z0-9]?\d[A-Z]{2}", compact))


def parse_budget(text: str) -> int | None:
    cleaned = text.lower().replace("£", "").replace(",", "").strip()
    match = re.search(r"(?:about|around|budget of)?\s*(\d+(?:\.\d+)?)\s*(million|m|k|thousand)?", cleaned)
    if not match:
        return None
    amount = float(match.group(1))
    unit = match.group(2)
    if unit in ("million", "m"):
        amount *= 1_000_000
    elif unit in ("k", "thousand"):
        amount *= 1_000
    return int(amount)


def valid_phone(text: str) -> bool:
    digits = re.sub(r"\D", "", text)
    if text.strip().startswith("+") and text.strip().startswith("+44"):
        digits = "44" + digits
    return 10 <= len(digits) <= 15


def valid_email(text: str) -> bool:
    return bool(re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]{2,}", text.strip(), re.I))


class PropertyTools:
    def __init__(self, data: AgencyData) -> None:
        self.data = data

    def find_specific(self, query: str) -> list[dict[str, str]]:
        wanted = normalize_text(query)
        if not wanted:
            return []
        matches: list[tuple[float, dict[str, str]]] = []
        for row in self.data.properties:
            haystack = normalize_text(" ".join((row["property_name"], row["address"], row["postcode"])))
            score = SequenceMatcher(None, wanted, haystack).ratio()
            if wanted in haystack:
                score = max(score, 0.95)
            if score >= 0.52:
                matches.append((score, row))
        matches.sort(key=lambda item: item[0], reverse=True)
        return [row for _, row in matches[:10]]

    def homes_by_postcode(self, postcode: str, category: str) -> list[dict[str, str]]:
        target = normalize_postcode(postcode)
        return [row for row in self.data.properties
                if normalize_postcode(row["postcode"] ) == target
                and row["listing_category"] == category]

    def available_homes(self, postcode: str, category: str, budget: int | None = None) -> list[dict[str, str]]:
        # Budget is a qualification field for new-build buyers, not a listing-price limit.
        # The supplied flow uses postcode and availability to produce matches.
        del budget
        candidates = [row for row in self.homes_by_postcode(postcode, category)
                      if row["status"].strip().lower() == "available"]
        return candidates[:5]

    def seller_covers(self, postcode: str) -> bool:
        return normalize_postcode(postcode) in self.data.seller_postcodes

    def property_answer(self, query: str) -> dict[str, str] | None:
        matches = self.find_specific(query)
        if not matches:
            return None
        return matches[0]
