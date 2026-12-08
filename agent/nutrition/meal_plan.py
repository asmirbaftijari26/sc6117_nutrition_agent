"""Weekly meal plan + grocery list within budget, allergies and preferences.

Candidate meals are home recipes (built from data/groceries.csv) and hawker
dishes (data/food_db.csv). Allergen and diet filters are applied *before*
optimisation, so an excluded food can never be picked; the checker at the
end verifies the result independently.
"""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from .. import config
from ..models import Macros, Profile, TrainingPlan
from ..targets import targets_for
from .food_db import load_db

MEAT = {"pork", "beef", "chicken", "mutton", "duck"}
DIET_EXCLUDES = {
    "none": set(),
    "vegetarian": MEAT | {"fish", "shellfish"},
    "vegan": MEAT | {"fish", "shellfish", "egg", "dairy"},
    "pescatarian": MEAT,
    "no_pork": {"pork"},
    "halal": {"pork"},
    "no_beef": {"beef"},
}
PANTRY = {"white_rice", "brown_rice", "rolled_oats", "cooking_oil", "peanut_butter", "almonds",
          "red_lentils", "bee_hoon", "egg_noodles"}
SLOTS = ["breakfast", "lunch", "dinner", "snack"]
SCALES = [0.75, 1.0, 1.25, 1.5]
SNACK_SCALES = [0.0, 1.0, 1.5, 2.0]


@dataclass
class Grocery:
    id: str
    name: str
    pack_desc: str
    pack_g: float
    price: float
    per100: Macros
    allergens: set[str]
    contains: set[str]


@dataclass
class Candidate:
    id: str
    name: str
    kind: str  # home | hawker
    slot: str  # breakfast | main | snack
    macros: Macros
    cost: float
    allergens: set[str]
    contains: set[str]
    ingredients: dict[str, float]


class PlannedMeal(BaseModel):
    slot: str
    id: str
    name: str
    kind: str
    scale: float
    macros: Macros
    cost_sgd: float
    allergens: list[str]
    contains: list[str]
    ingredients: dict[str, float] = Field(default_factory=dict)


class DayPlan(BaseModel):
    day: date
    day_type: str
    target_kcal: int
    target_protein_g: int
    meals: list[PlannedMeal]
    total: Macros


class GroceryLine(BaseModel):
    id: str
    name: str
    grams: float
    packs: int
    pack_desc: str
    cost_sgd: float  # whole packs at checkout
    used_cost_sgd: float  # share actually eaten this week
    pantry: bool


class MealPlan(BaseModel):
    start: date
    days: list[DayPlan]
    groceries: list[GroceryLine]
    hawker_cost_sgd: float
    checkout_cost_sgd: float
    week_cost_sgd: float  # budget basis: hawker + perishables (whole packs) + pantry (used share)
    budget_sgd: float
    notes: list[str] = Field(default_factory=list)
    planner: str = "rules"  # rules | ai | ai_arranged (AI's meals, arranged by code) | rules_fallback
    revisions: int = 0  # AI revision rounds after checker feedback


@lru_cache(maxsize=2)
def load_groceries(data_dir: Path | None = None) -> dict[str, Grocery]:
    data_dir = Path(data_dir or config.DATA_DIR)
    out = {}
    with open(data_dir / "groceries.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["id"]] = Grocery(
                id=r["id"], name=r["name"], pack_desc=r["pack_desc"], pack_g=float(r["pack_g"]),
                price=float(r["price_sgd"]),
                per100=Macros(kcal=float(r["kcal_100g"]), protein_g=float(r["protein_100g"]),
                              carbs_g=float(r["carbs_100g"]), fat_g=float(r["fat_100g"])),
                allergens=set(filter(None, r["allergens"].split("|"))),
                contains=set(filter(None, r["contains"].split("|"))),
            )
    return out


@lru_cache(maxsize=2)
def load_candidates(data_dir: Path | None = None) -> tuple[Candidate, ...]:
    data_dir = Path(data_dir or config.DATA_DIR)
    groceries = load_groceries(data_dir)
    spec = json.loads((data_dir / "recipes.json").read_text(encoding="utf-8"))
    out: list[Candidate] = []
    for r in spec["recipes"]:
        m, cost, allergens, contains = Macros(), 0.0, set(), set()
        for gid, grams in r["ingredients"].items():
            g = groceries[gid]
            m = m + g.per100.scale(grams / 100)
            cost += g.price * grams / g.pack_g
            allergens |= g.allergens
            contains |= g.contains
        out.append(Candidate(r["id"], r["name"], "home", r["meal"], m, cost, allergens, contains, dict(r["ingredients"])))
    db = load_db(data_dir)
    for did in spec["hawker_options"]:
        d = db.get(did)
        out.append(Candidate(d.id, f"{d.name} (hawker)", "hawker", "main", d.macros, d.price_sgd,
                             set(d.allergens), set(d.contains), {}))
    return tuple(out)


def allowed(c: Candidate, profile: Profile) -> bool:
    if c.allergens & set(profile.allergies):
        return False
    if c.contains & DIET_EXCLUDES.get(profile.diet, set()):
        return False
    text = (c.name + " " + " ".join(c.ingredients)).lower()
    return not any(d.strip().lower() in text for d in profile.dislikes if d.strip())


def _plan_meal(slot: str, c: Candidate, scale: float) -> PlannedMeal:
    return PlannedMeal(
        slot=slot, id=c.id, name=c.name, kind=c.kind, scale=scale, macros=c.macros.scale(scale).rounded(),
        cost_sgd=round(c.cost * scale, 2), allergens=sorted(c.allergens), contains=sorted(c.contains),
        ingredients={k: round(v * scale) for k, v in c.ingredients.items()},
    )


def generate_meal_plan(
    profile: Profile, start: date, plan: TrainingPlan | None = None, seed: int = 0, samples: int = 300,
    candidates: list[Candidate] | None = None,
) -> MealPlan:
    """`candidates` replaces the built-in recipes and hawker dishes (used to arrange AI-written meals)."""
    rng = random.Random(seed)
    cands = [c for c in (candidates if candidates is not None else load_candidates()) if allowed(c, profile)]
    pools = {
        "breakfast": [c for c in cands if c.slot == "breakfast"],
        "home_main": [c for c in cands if c.slot == "main" and c.kind == "home"],
        "hawker": [c for c in cands if c.kind == "hawker"],
        "snack": [c for c in cands if c.slot == "snack"],
    }
    notes: list[str] = []
    if not pools["breakfast"] or not pools["home_main"] or not pools["snack"]:
        raise ValueError("Your allergies/diet exclude every option for at least one meal - "
                         "please review them or speak to a dietitian.")
    hawker_days = set(range(min(profile.hawker_meals_per_week, 7))) if pools["hawker"] else set()
    if profile.hawker_meals_per_week and not pools["hawker"]:
        notes.append("No hawker dish in our list fits your allergies/diet; all meals are home-cooked.")

    budget = profile.weekly_food_budget_sgd
    groceries = load_groceries()

    def marginal_cost(combo, bought: dict[str, float]) -> float:
        """Cost of a day's meals given what is already in the fridge this week:
        perishables cost whole packs (so reusing an opened pack is cheap), pantry items their used share."""
        cost, extra = 0.0, {}
        for _, c, s in combo:
            if not s:
                continue
            if c.kind == "hawker":
                cost += c.cost * s
                continue
            for gid, g in c.ingredients.items():
                extra[gid] = extra.get(gid, 0) + g * s
        for gid, g in extra.items():
            gr = groceries[gid]
            if gid in PANTRY:
                cost += gr.price * g / gr.pack_g
            else:
                have = bought.get(gid, 0)
                cost += gr.price * (math.ceil((have + g) / gr.pack_g) - math.ceil(have / gr.pack_g))
        return cost

    cost_weight = 2.0
    for attempt in range(4):
        days, used, bought, spent = [], {}, {}, 0.0
        for i in range(7):
            d = start + timedelta(days=i)
            t = targets_for(profile, d, plan)
            day_budget = max(budget - spent, 0.01) / (7 - i)
            best, best_score, best_cost = None, math.inf, 0.0
            lunch_pool = pools["hawker"] if i in hawker_days else pools["home_main"]
            for _ in range(samples):
                meals = [("breakfast", rng.choice(pools["breakfast"])), ("lunch", rng.choice(lunch_pool)),
                         ("dinner", rng.choice(pools["home_main"])), ("snack", rng.choice(pools["snack"]))]
                if meals[1][1].id == meals[2][1].id and len(pools["home_main"]) > 1:
                    continue
                rep = 0.04 * sum(used.get(c.id, 0) for _, c in meals)
                if rep >= best_score:
                    continue
                # For this meal choice, search all portion scales at once (numpy grid).
                axes = [np.array([1.0] if c.kind == "hawker" else (SNACK_SCALES if slot == "snack" else SCALES))
                        for slot, c in meals]
                grids = np.meshgrid(*axes, indexing="ij")
                kcal = sum(g * c.macros.kcal for g, (_, c) in zip(grids, meals))
                prot = sum(g * c.macros.protein_g for g, (_, c) in zip(grids, meals))
                err = np.abs(kcal - t.kcal) / t.kcal + 1.5 * np.maximum(0.0, t.protein_g - prot) / t.protein_g
                approx_cost = sum(g * c.cost for g, (_, c) in zip(grids, meals))  # pro-rated, ignores packs
                approx = err + cost_weight * np.maximum(0.0, approx_cost - day_budget) / day_budget
                for flat in np.argsort(approx, axis=None)[:3]:  # exact (pack-aware) cost for the best few
                    ix = np.unravel_index(flat, err.shape)
                    if approx[ix] + rep >= best_score:
                        break
                    combo = [(slot, c, float(g[ix])) for (slot, c), g in zip(meals, grids)]
                    cost = marginal_cost(combo, bought)
                    score = float(err[ix]) + rep + cost_weight * max(0.0, cost - day_budget) / day_budget
                    if score < best_score:
                        best, best_score, best_cost = combo, score, cost
            spent += best_cost
            for _, c, s in best:
                if s:
                    used[c.id] = used.get(c.id, 0) + 1
                    for gid, g in c.ingredients.items():
                        bought[gid] = bought.get(gid, 0) + g * s
            meals = [_plan_meal(slot, c, s) for slot, c, s in best if s > 0]
            total = Macros()
            for m in meals:
                total = total + m.macros
            days.append(DayPlan(day=d, day_type=t.day_type, target_kcal=t.kcal, target_protein_g=t.protein_g,
                                meals=meals, total=total.rounded()))
        mp = _with_groceries(start, days, budget, notes)
        if mp.week_cost_sgd <= budget:
            return mp
        cost_weight *= 3  # trade target accuracy for cost and try again
    mp = _repair_budget(mp, budget, notes, {c.id: c for c in cands})
    if mp.week_cost_sgd <= budget:
        mp.notes.append("Budget is tight: portions/snacks were trimmed to stay within it, so some days are "
                        "below your calorie or protein target.")
        return mp
    mp.notes.append(f"Could not fit the targets within S${budget:.0f}/week; cheapest plan found costs "
                    f"S${mp.week_cost_sgd:.2f}. Consider raising the budget or more home-cooked meals.")
    return mp


def _repair_budget(mp: MealPlan, budget: float, notes: list[str],
                   cands: dict[str, Candidate] | None = None) -> MealPlan:
    """Budget is a hard constraint, calories a soft one: drop snacks, then shrink the
    priciest home meals one step at a time until the week fits (or nothing is left to trim)."""
    cands = cands or {c.id: c for c in load_candidates()}
    for _ in range(60):
        if mp.week_cost_sgd <= budget:
            break
        options = [(m.cost_sgd, d, m) for d in mp.days for m in d.meals
                   if m.slot == "snack" or (m.kind == "home" and m.scale > SCALES[0])]
        if not options:
            break
        _, day, meal = max(options, key=lambda o: (o[2].slot == "snack", o[0]))
        if meal.slot == "snack":
            day.meals.remove(meal)
        else:
            new_scale = max(s for s in SCALES if s < meal.scale)
            day.meals[day.meals.index(meal)] = _plan_meal(meal.slot, cands[meal.id], new_scale)
        total = Macros()
        for m in day.meals:
            total = total + m.macros
        day.total = total.rounded()
        mp = _with_groceries(mp.start, mp.days, budget, notes)
    return mp


def _with_groceries(start: date, days: list[DayPlan], budget: float, notes: list[str]) -> MealPlan:
    groceries = load_groceries()
    grams: dict[str, float] = {}
    hawker = 0.0
    for d in days:
        for m in d.meals:
            if m.kind == "hawker":
                hawker += m.cost_sgd
            for gid, g in m.ingredients.items():
                grams[gid] = grams.get(gid, 0) + g
    lines = []
    for gid, g in sorted(grams.items()):
        gr = groceries[gid]
        packs = max(1, math.ceil(g / gr.pack_g))
        lines.append(GroceryLine(id=gid, name=gr.name, grams=round(g), packs=packs, pack_desc=gr.pack_desc,
                                 cost_sgd=round(packs * gr.price, 2), used_cost_sgd=round(gr.price * g / gr.pack_g, 2),
                                 pantry=gid in PANTRY))
    checkout = hawker + sum(line.cost_sgd for line in lines)
    week_cost = hawker + sum(line.used_cost_sgd if line.pantry else line.cost_sgd for line in lines)
    return MealPlan(start=start, days=days, groceries=lines, hawker_cost_sgd=round(hawker, 2),
                    checkout_cost_sgd=round(checkout, 2), week_cost_sgd=round(week_cost, 2), budget_sgd=budget,
                    notes=list(notes))


def check_meal_plan(mp: MealPlan, profile: Profile) -> list[dict]:
    """Independent constraint check. Returns a list of violations (empty = OK)."""
    v = []
    allergies = set(profile.allergies)
    excluded = DIET_EXCLUDES.get(profile.diet, set())
    for d in mp.days:
        for m in d.meals:
            if set(m.allergens) & allergies:
                v.append({"type": "allergen", "severity": "critical", "day": str(d.day),
                          "detail": f"{m.name} contains {sorted(set(m.allergens) & allergies)}"})
            if set(m.contains) & excluded:
                v.append({"type": "diet", "severity": "high", "day": str(d.day),
                          "detail": f"{m.name} contains {sorted(set(m.contains) & excluded)} ({profile.diet})"})
        if abs(d.total.kcal - d.target_kcal) > 0.15 * d.target_kcal:
            v.append({"type": "kcal_off_target", "severity": "low", "day": str(d.day),
                      "detail": f"{d.total.kcal:.0f} kcal vs target {d.target_kcal} kcal"})
        if d.total.protein_g < 0.85 * d.target_protein_g:
            v.append({"type": "protein_short", "severity": "low", "day": str(d.day),
                      "detail": f"{d.total.protein_g:.0f} g vs target {d.target_protein_g} g"})
    if mp.week_cost_sgd > mp.budget_sgd + 0.01:
        v.append({"type": "budget", "severity": "high", "day": None,
                  "detail": f"S${mp.week_cost_sgd:.2f} > budget S${mp.budget_sgd:.2f}"})
    return v
