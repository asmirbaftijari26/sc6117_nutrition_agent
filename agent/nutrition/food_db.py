"""Singapore food composition table (hawker dishes + add-ons) and fuzzy lookup.

The values in data/food_db.csv are per standard serving and follow the HPB
Energy & Nutrient Composition database style. Verify / replace them with the
official HPB values before reporting results.
"""

from __future__ import annotations

import csv
import difflib
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .. import config
from ..models import Macros

PORTION_FACTORS = {"small": 0.75, "regular": 1.0, "large": 1.3, "extra_large": 1.6}
COUNTED_UNITS = {"piece"}  # items logged by count rather than portion size


def _split(v: str) -> list[str]:
    return [x.strip() for x in v.split("|") if x.strip()] if v else []


def _norm(s: str) -> str:
    s = s.lower().replace("-", " ")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@dataclass
class Dish:
    id: str
    name: str
    aliases: list[str]
    category: str
    unit: str
    serving_desc: str
    serving_g: float
    macros: Macros
    allergens: list[str]
    contains: list[str]
    addons: list[str]
    cv: float
    price_sgd: float
    source: str = ""
    hpb_crid: str = ""
    hpb_description: str = ""

    @property
    def counted(self) -> bool:
        return self.unit in COUNTED_UNITS


@dataclass
class Addon:
    id: str
    label: str
    question: str
    macros: Macros
    allergens: list[str] = field(default_factory=list)
    contains: list[str] = field(default_factory=list)
    source: str = ""


@dataclass
class Match:
    dish: Dish
    score: float  # 0..1


class FoodDB:
    def __init__(self, dishes: list[Dish], addons: list[Addon]):
        self.dishes: dict[str, Dish] = {}
        self.addons = {a.id: a for a in addons}
        self._index: list[tuple[str, str]] = []  # (normalised name/alias, dish id)
        for d in dishes:
            self.add(d)

    def add(self, d: Dish) -> None:
        self.dishes[d.id] = d
        for n in [d.name, d.id.replace("_", " "), *d.aliases]:
            self._index.append((_norm(n), d.id))

    # -- lookup -----------------------------------------------------------
    def get(self, dish_id: str) -> Dish | None:
        return self.dishes.get(dish_id)

    def search(self, query: str, k: int = 5) -> list[Match]:
        q = _norm(query)
        if not q:
            return []
        q_tokens = set(q.split())
        best: dict[str, float] = {}
        for name, did in self._index:
            if name == q:
                score = 1.0
            else:
                ratio = difflib.SequenceMatcher(None, q, name).ratio()
                n_tokens = set(name.split())
                overlap = len(q_tokens & n_tokens) / max(len(n_tokens), 1)
                contained = 0.9 if f" {name} " in f" {q} " else 0.0
                score = max(ratio, 0.5 * ratio + 0.5 * overlap, contained * (0.8 + 0.2 * overlap))
            if score > best.get(did, 0):
                best[did] = score
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [Match(self.dishes[did], round(s, 3)) for did, s in ranked]

    def best(self, query: str, threshold: float = 0.72) -> Match | None:
        hits = self.search(query, k=1)
        return hits[0] if hits and hits[0].score >= threshold else None

    def names_for_prompt(self) -> str:
        return "\n".join(f"- {d.id}: {d.name} ({d.serving_desc})" for d in self.dishes.values())

    # -- computation ------------------------------------------------------
    def compute(
        self, dish: Dish, portion: str = "regular", quantity: float = 1, addons: list[str] | None = None
    ) -> Macros:
        factor = quantity if dish.counted else PORTION_FACTORS.get(portion, 1.0) * quantity
        total = dish.macros.scale(factor)
        for a in addons or []:
            if a in self.addons:
                total = total + self.addons[a].macros
        # Negative add-ons ("less rice") can't take a nutrient below zero.
        return Macros(**{k: max(v, 0.0) for k, v in total.model_dump().items()})

    def allergens_of(self, dish: Dish, addons: list[str] | None = None) -> set[str]:
        out = set(dish.allergens)
        for a in addons or []:
            if a in self.addons:
                out |= set(self.addons[a].allergens)
        return out


LIVE_DISHES = "hpb_cache/live_dishes.csv"  # dishes added at runtime by the HPB live fallback


def _read_dishes(path: Path) -> list[Dish]:
    dishes = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            dishes.append(
                Dish(
                    id=r["id"],
                    name=r["name"],
                    aliases=_split(r["aliases"]),
                    category=r["category"],
                    unit=r["unit"],
                    serving_desc=r["serving_desc"],
                    serving_g=float(r["serving_g"]),
                    macros=Macros(
                        kcal=float(r["kcal"]),
                        protein_g=float(r["protein_g"]),
                        carbs_g=float(r["carbs_g"]),
                        fat_g=float(r["fat_g"]),
                    ),
                    allergens=_split(r["allergens"]),
                    contains=_split(r["contains"]),
                    addons=_split(r["addons"]),
                    cv=float(r["cv"]),
                    price_sgd=float(r["price_sgd"]),
                    source=r.get("source") or "",
                    hpb_crid=r.get("hpb_crid") or "",
                    hpb_description=r.get("hpb_description") or "",
                )
            )
    return dishes


@lru_cache(maxsize=4)
def load_db(data_dir: Path | None = None) -> FoodDB:
    data_dir = Path(data_dir or config.DATA_DIR)
    dishes = _read_dishes(data_dir / "food_db.csv")
    known = {d.id for d in dishes}
    live = data_dir / LIVE_DISHES
    if live.exists():
        dishes += [d for d in _read_dishes(live) if d.id not in known]
    addons = []
    with open(data_dir / "addons.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            addons.append(
                Addon(
                    id=r["id"],
                    label=r["label"],
                    question=r["question"],
                    macros=Macros(
                        kcal=float(r["kcal"]),
                        protein_g=float(r["protein_g"]),
                        carbs_g=float(r["carbs_g"]),
                        fat_g=float(r["fat_g"]),
                    ),
                    allergens=_split(r["allergens"]),
                    contains=_split(r["contains"]),
                    source=r.get("source") or "",
                )
            )
    return FoodDB(dishes, addons)


DISH_FIELDS = ["id", "name", "aliases", "category", "unit", "serving_desc", "serving_g", "kcal", "protein_g",
               "carbs_g", "fat_g", "allergens", "contains", "addons", "cv", "price_sgd", "hpb_crid",
               "hpb_description", "source"]


def save_live_dish(d: Dish, data_dir: Path | None = None) -> None:
    """Persist a dish found by the HPB live fallback so logged entries still resolve after a restart."""
    path = Path(data_dir or config.DATA_DIR) / LIVE_DISHES
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=DISH_FIELDS)
        if new:
            w.writeheader()
        m = d.macros
        w.writerow({"id": d.id, "name": d.name, "aliases": "|".join(d.aliases), "category": d.category,
                    "unit": d.unit, "serving_desc": d.serving_desc, "serving_g": d.serving_g, "kcal": m.kcal,
                    "protein_g": m.protein_g, "carbs_g": m.carbs_g, "fat_g": m.fat_g,
                    "allergens": "|".join(d.allergens), "contains": "|".join(d.contains), "addons": "|".join(d.addons),
                    "cv": d.cv, "price_sgd": d.price_sgd, "hpb_crid": d.hpb_crid,
                    "hpb_description": d.hpb_description, "source": d.source})
