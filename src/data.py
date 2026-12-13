from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_csv(name: str) -> list[dict[str, str]]:
    with (DATA_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class AgencyData:
    def __init__(self) -> None:
        self.properties = load_csv("properties_for_buyers.csv")
        self.seller_postcodes = {
            normalize_postcode(row["postcode"])
            for row in load_csv("seller_coverage.csv")
            if row.get("postcode")
        }
        self.faq = load_csv("faq.csv")


def normalize_postcode(postcode: str) -> str:
    compact = "".join(postcode.upper().split())
    if len(compact) < 5:
        return compact
    return compact[:-3] + " " + compact[-3:] 


def normalize_text(value: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()
