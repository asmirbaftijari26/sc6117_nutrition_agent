"""AI-proposed meal plans, checked and corrected by code.

The model is good at the creative part: varied, realistic Singapore meals that
fit a person's tastes. It is bad at the parts this project is judged on:
calorie maths, budget arithmetic and never missing an allergen. So the work is
split:

1. **Filter.** Foods the user can't eat (allergies, diet, dislikes) are removed
   from the menu *before* the model sees it. The response schema only accepts
   ids from that filtered menu, so an excluded food can't appear at all.
2. **Propose.** The model writes the week: home meals as grocery ids + grams,
   hawker meals as dish ids + quantities. Any numbers it might believe are
   ignored.
3. **Calculate.** Calories, protein and cost come from `groceries.csv` and the
   HPB-synced `food_db.csv`, exactly as in the rule-based planner.
4. **Tune.** Portions of home meals are scaled (0.75x to 1.5x) to bring each day
   closer to its targets; the budget repair from `meal_plan.py` trims portions
   if the week is over budget.
5. **Check and revise.** `check_meal_plan` runs on the result. If it fails, the
   model gets the specific problems and returns a corrected week (a few rounds).
6. **Re-arrange.** If the AI's week still fails (usually the budget: models are
   poor at pack-by-pack cost arithmetic), the rule-based optimiser builds the
   week from the AI's own meals instead of the built-in recipes.
7. **Fall back.** If even that fails the hard checks, the rule-based planner is
   used with the built-in recipes, so the user always gets a valid plan.

`ai_only_meal_plan` is the evaluation baseline: the same menu (unfiltered, with
allergen tags), but the model's plan is taken as-is, with no filtering, tuning,
checking or revision. Its own stated calories and cost are kept so they can be
compared with the real values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Literal

import numpy as np
from pydantic import BaseModel, create_model

from ..models import WEEKDAYS, Macros, Profile, TrainingPlan
from ..targets import DayTargets, targets_for
from .food_db import load_db
from .meal_plan import (
    DIET_EXCLUDES, PANTRY, SCALES, Candidate, DayPlan, MealPlan, _plan_meal, _repair_budget, _with_groceries,
    allowed, check_meal_plan, generate_meal_plan, load_candidates, load_groceries,
)

HARD = {"critical", "high"}
MAX_GRAMS = 1000  # per ingredient per meal; anything above is clamped
MAX_QTY = 6  # per hawker item per meal
SOFT_OK = 1  # accept an AI plan with at most this many soft misses (days off target)

SYSTEM = ("You are a meal planner for people in Singapore. You plan realistic, varied home cooking and "
          "hawker meals, and you reply only in the requested JSON format.")


# --------------------------------------------------------------------------- menu
@dataclass
class Menu:
    groceries: dict  # id -> Grocery
    dishes: dict  # id -> Dish
    removed: int = 0


def _excluded(text: str, allergens: set[str], contains: set[str], profile: Profile) -> bool:
    if allergens & set(profile.allergies) or contains & DIET_EXCLUDES.get(profile.diet, set()):
        return True
    return any(d.strip().lower() in text.lower() for d in profile.dislikes if d.strip())


def build_menu(profile: Profile | None) -> Menu:
    """All groceries and hawker dishes; without the ones `profile` can't eat (None = keep everything)."""
    groceries, dishes = load_groceries(), {d.id: d for d in load_db().dishes.values() if d.price_sgd > 0}
    if profile is None:
        return Menu(dict(groceries), dishes)
    g = {k: v for k, v in groceries.items() if not _excluded(f"{v.id} {v.name}", v.allergens, v.contains, profile)}
    d = {k: v for k, v in dishes.items()
         if not _excluded(f"{v.id} {v.name}", set(v.allergens), set(v.contains), profile)}
    return Menu(g, d, removed=len(groceries) + len(dishes) - len(g) - len(d))


def menu_text(menu: Menu, with_allergens: bool = False) -> str:
    def tags(a, c):
        return f" | allergens: {','.join(sorted(a)) or '-'}; contains: {','.join(sorted(c)) or '-'}" if with_allergens else ""

    def per10p(price_per_g, protein_per_g):
        return f"S${10 * price_per_g / protein_per_g:.2f}" if protein_per_g >= 0.05 else "-"

    lines = ["GROCERIES (home cooking; id | name | pack and price | per 100 g | S$ per 10 g protein)"]
    for g in menu.groceries.values():
        lines.append(f"{g.id} | {g.name} | {g.pack_desc} S${g.price:.2f}{' (pantry)' if g.id in PANTRY else ''} | "
                     f"{g.per100.kcal:.0f} kcal, {g.per100.protein_g:.1f} g protein | "
                     f"{per10p(g.price / g.pack_g, g.per100.protein_g / 100)}{tags(g.allergens, g.contains)}")
    lines.append("\nHAWKER DISHES (id | name | serving | price | per serving; quantity 1 = one serving or piece)")
    for d in menu.dishes.values():
        lines.append(f"{d.id} | {d.name} | {d.serving_desc or d.unit} | S${d.price_sgd:.2f} | "
                     f"{d.macros.kcal:.0f} kcal, {d.macros.protein_g:.1f} g protein"
                     f"{tags(set(d.allergens), set(d.contains))}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- response schema
def week_schema(menu: Menu, with_claims: bool = False) -> type[BaseModel]:
    """Response schema whose ids can only be foods on `menu` (enforced by structured outputs)."""
    if not menu.groceries or not menu.dishes:
        raise ValueError("Your allergies/diet exclude every grocery or every hawker dish - "
                         "please review them or speak to a dietitian.")
    G = Literal[tuple(menu.groceries)]  # type: ignore[valid-type]
    D = Literal[tuple(menu.dishes)]  # type: ignore[valid-type]
    Ingredient = create_model("Ingredient", grocery_id=(G, ...), grams=(float, ...))
    HawkerItem = create_model("HawkerItem", dish_id=(D, ...), quantity=(int, ...))
    Meal = create_model("Meal", name=(str, ...), kind=(Literal["home", "hawker"], ...),
                        ingredients=(list[Ingredient], ...), hawker_items=(list[HawkerItem], ...))
    # Every day and every main meal is a required field, so the model can't hand back a short week.
    day = {"breakfast": (Meal, ...), "lunch": (Meal, ...), "dinner": (Meal, ...), "snacks": (list[Meal], ...)}
    if with_claims:
        day |= {"stated_kcal": (int, ...), "stated_protein_g": (int, ...)}
    Day = create_model("Day", **day)
    week = {wd: (Day, ...) for wd in WEEKDAYS} | {"notes": (str, ...)}
    if with_claims:
        week["stated_week_cost_sgd"] = (float, ...)
    return create_model("WeekPlan", **week)


# --------------------------------------------------------------------------- prompt
def _targets(profile: Profile, start: date, plan: TrainingPlan | None) -> list[DayTargets]:
    return [targets_for(profile, start + timedelta(days=i), plan) for i in range(7)]


def build_prompt(profile: Profile, targets: list[DayTargets], menu: Menu, baseline: bool = False) -> str:
    days = "\n".join(f"- {WEEKDAYS[t.day.weekday()]} {t.day:%d %b} ({t.day_type.replace('_', ' ')}): "
                     f"{t.kcal} kcal, at least {t.protein_g} g protein" for t in targets)
    pantry = ", ".join(sorted(PANTRY & set(menu.groceries))) or "none"
    if baseline:
        who = (f"Allergies: {', '.join(profile.allergies) or 'none'}. Diet: {profile.diet}. "
               f"Dislikes: {', '.join(profile.dislikes) or 'none'}. Each food is tagged with its allergens and "
               f"what it contains; never use a food the person can't eat.")
        extra = ("\nFor every day also give stated_kcal and stated_protein_g (your totals for that day), and give "
                 "stated_week_cost_sgd (what the week's food costs).")
    else:
        who = (f"Diet: {profile.diet}. Dislikes: {', '.join(profile.dislikes) or 'none'}. Foods the person can't "
               f"eat (allergies, diet) have already been removed from the menu.")
        extra = ""
    return f"""Plan a week of meals (every day listed below) for this person.
Goal: {profile.goal}. {who}
Weekly food budget: S${profile.weekly_food_budget_sgd:.0f} (about S${profile.weekly_food_budget_sgd / 7:.2f} a day). {profile.hawker_meals_per_week} hawker meals this week; at S$4-6 each they use about S${5 * profile.hawker_meals_per_week:.0f}, leaving about S${max(0, profile.weekly_food_budget_sgd - 5 * profile.hawker_meals_per_week):.0f} for groceries.

Daily targets:
{days}

Rules:
- Use only foods from the menu below, by id. A home meal lists ingredients (grocery_id + raw grams) and no
  hawker_items. A hawker meal lists hawker_items (dish_id + quantity; quantity counts pieces for items sold by
  the piece) and no ingredients.
- Every day has breakfast, lunch and dinner; snacks are optional (0 to 2).
- Cost: hawker dishes cost their price. Groceries are bought in whole packs, so use at most 8 different
  perishable groceries in the whole week and reuse them across days. Pantry items ({pantry}) only count the
  amount used. Stay within the budget: prefer proteins with a low S$ per 10 g protein.
- Exactly {profile.hawker_meals_per_week} hawker meals, each a single main dish; no paid drinks or desserts unless
  the budget clearly allows.
- Get each day as close as you can to its calorie and protein targets.
- Make it varied and realistic: real dish names, sensible portions, Singapore home cooking and hawker food.{extra}

MENU
{menu_text(menu, with_allergens=baseline)}
"""


# --------------------------------------------------------------------------- proposal -> plan
@dataclass
class Assembled:
    days: list[list[tuple[str, Candidate]]]  # per day: (slot, candidate at the model's portions)
    issues: list[str] = field(default_factory=list)  # structural problems to send back to the model


def proposal_days(proposal: BaseModel, targets: list[DayTargets]) -> list[tuple[str, BaseModel]]:
    """(weekday, day) in the order of `targets` (the week may start on any weekday)."""
    return [(wd, getattr(proposal, wd)) for wd in (WEEKDAYS[t.day.weekday()] for t in targets)]


def assemble(proposal: BaseModel, menu: Menu, targets: list[DayTargets], prefix: str = "ai") -> Assembled:
    """Turn the model's ids and amounts into candidates, with numbers from our data only."""
    db = load_db()
    out = Assembled(days=[])
    for i, (wd, day) in enumerate(proposal_days(proposal, targets)):
        meals: list[tuple[str, Candidate]] = []
        slotted = [("breakfast", day.breakfast), ("lunch", day.lunch), ("dinner", day.dinner)]
        for k, (slot, m) in enumerate(slotted + [("snack", s) for s in day.snacks]):
            key = f"{prefix}_d{i}_{k}"
            macros, cost, allergens, contains, ingredients = Macros(), 0.0, set(), set(), {}
            if m.kind == "hawker":
                for it in m.hawker_items:
                    d = db.get(it.dish_id) or menu.dishes.get(it.dish_id)
                    q = max(1, min(MAX_QTY, int(it.quantity)))
                    macros = macros + db.compute(d, quantity=q)
                    cost += d.price_sgd * q
                    allergens |= set(d.allergens)
                    contains |= set(d.contains)
                if not m.hawker_items:
                    out.issues.append(f"{wd} {slot} '{m.name}' is a hawker meal with no hawker_items.")
                    continue
            else:
                for ing in m.ingredients:
                    g = load_groceries()[ing.grocery_id]
                    grams = max(0.0, min(MAX_GRAMS, float(ing.grams)))
                    ingredients[g.id] = ingredients.get(g.id, 0) + grams
                    macros = macros + g.per100.scale(grams / 100)
                    cost += g.price * grams / g.pack_g
                    allergens |= g.allergens
                    contains |= g.contains
                if not ingredients:
                    out.issues.append(f"{wd} {slot} '{m.name}' is a home meal with no ingredients.")
                    continue
            name = f"{m.name} (hawker)" if m.kind == "hawker" else m.name
            meals.append((slot, Candidate(key, name, m.kind, slot, macros, cost, allergens, contains, ingredients)))
        out.days.append(meals)
    return out


def _day(d: date, t: DayTargets, combo: list[tuple[str, Candidate, float]]) -> DayPlan:
    meals = [_plan_meal(slot, c, s) for slot, c, s in combo]
    total = Macros()
    for m in meals:
        total = total + m.macros
    return DayPlan(day=d, day_type=t.day_type, target_kcal=t.kcal, target_protein_g=t.protein_g,
                   meals=meals, total=total.rounded())


def _tune(meals: list[tuple[str, Candidate]], t: DayTargets, day_budget: float) -> list[tuple[str, Candidate, float]]:
    """Pick a portion scale for each home meal (hawker dishes stay as ordered) to bring the day
    closer to its targets, preferring the model's own portions when the gain is small."""
    if not meals:
        return []
    home = [c.kind == "home" for _, c in meals]
    tunable = [x and sum(home[: i + 1]) <= 6 for i, x in enumerate(home)]  # cap the grid size
    axes = [np.array(SCALES if x else [1.0]) for x in tunable]
    grids = np.meshgrid(*axes, indexing="ij")
    kcal = sum(g * c.macros.kcal for g, (_, c) in zip(grids, meals))
    prot = sum(g * c.macros.protein_g for g, (_, c) in zip(grids, meals))
    cost = sum(g * c.cost for g, (_, c) in zip(grids, meals))
    score = (np.abs(kcal - t.kcal) / t.kcal + 1.5 * np.maximum(0.0, t.protein_g - prot) / t.protein_g
             + 0.03 * sum(np.abs(g - 1.0) for g in grids) + 2.0 * np.maximum(0.0, cost - day_budget) / day_budget)
    ix = np.unravel_index(int(np.argmin(score)), score.shape)
    return [(slot, c, float(g[ix])) for (slot, c), g in zip(meals, grids)]


def finish(asm: Assembled, profile: Profile, start: date,
           targets: list[DayTargets]) -> tuple[MealPlan, MealPlan, MealPlan]:
    """(as proposed, after portion tuning, after tuning + budget repair)."""
    budget = profile.weekly_food_budget_sgd
    raw_days, tuned_days, cands = [], [], {}
    for i, t in enumerate(targets):
        meals = asm.days[i]
        cands |= {c.id: c for _, c in meals}
        raw_days.append(_day(t.day, t, [(s, c, 1.0) for s, c in meals]))
        tuned_days.append(_day(t.day, t, _tune(meals, t, budget / 7)))
    raw = _with_groceries(start, raw_days, budget, [])
    tuned = _with_groceries(start, tuned_days, budget, [])
    final = _with_groceries(start, [d.model_copy(deep=True) for d in tuned_days], budget, [])
    if final.week_cost_sgd > budget:
        final = _repair_budget(final, budget, [], cands)
    return raw, tuned, final


def feedback(asm: Assembled, raw: MealPlan, tuned: MealPlan, final: MealPlan, profile: Profile) -> list[str]:
    """Specific, numeric problems for the model to fix (all numbers from our data).

    `tuned` is the plan at the portions that best fit the targets, before any budget trimming: its cost is
    what the meal choices really need, and its target misses are ones portions alone can't fix."""
    issues = list(asm.issues)
    budget = tuned.budget_sgd
    if tuned.week_cost_sgd > budget:
        def cost(g):
            return g.used_cost_sgd if g.pantry else g.cost_sgd

        top = sorted(tuned.groceries, key=lambda g: -cost(g))[:6]
        hawker = [m for d in tuned.days for m in d.meals if m.kind == "hawker"]
        issues.append(
            f"Too expensive: at portions that meet the targets the week costs S${tuned.week_cost_sgd:.2f}, "
            f"S${tuned.week_cost_sgd - budget:.2f} over the S${budget:.0f} budget. Hawker food: "
            f"S${tuned.hawker_cost_sgd:.2f} for {len(hawker)} items. Groceries: "
            + ", ".join(f"{g.name} {g.packs} pack(s) S${cost(g):.2f}" for g in top)
            + f". You used {sum(not g.pantry for g in tuned.groceries)} different perishables (limit 8): use fewer, "
              "cheaper proteins (see S$/10 g protein) and cheaper or fewer hawker items.")
        lost = sum(v["severity"] == "low" for v in check_meal_plan(final, profile)) - \
            sum(v["severity"] == "low" for v in check_meal_plan(tuned, profile))
        if lost > 0:
            issues.append(f"Cutting portions to fit the budget made {lost} more day target(s) fail.")
    for v in check_meal_plan(tuned, profile):
        d = next((d for d in tuned.days if str(d.day) == v["day"]), None)
        if d is not None and v["type"] == "protein_short":
            issues.append(f"{WEEKDAYS[d.day.weekday()]}: only {d.total.protein_g:.0f} g protein even at adjusted "
                          f"portions (target {d.target_protein_g} g); add or swap in a protein-rich food.")
        elif d is not None and v["type"] == "kcal_off_target":
            issues.append(f"{WEEKDAYS[d.day.weekday()]}: {d.total.kcal:.0f} kcal even at adjusted portions "
                          f"(target {d.target_kcal}); change the meals' energy density.")
        elif v["severity"] in HARD and v["type"] != "budget":
            issues.append(f"{v['type']}: {v['detail']}")
    return issues


def _rank(mp: MealPlan, profile: Profile) -> tuple[int, int]:
    v = check_meal_plan(mp, profile)
    return (sum(x["severity"] in HARD for x in v), sum(x["severity"] == "low" for x in v))


# --------------------------------------------------------------------------- public API
def _arrange(asms: list[Assembled], profile: Profile, start: date, plan: TrainingPlan | None,
             seed: int) -> MealPlan | None:
    """Let the rule-based optimiser build the week from the AI's meals (all rounds, deduplicated)."""
    to_pool = {"breakfast": "breakfast", "lunch": "main", "dinner": "main", "snack": "snack"}
    pool, seen = [], set()
    for asm in asms:
        for day in asm.days:
            for slot, c in day:
                key = (to_pool[slot], c.name.lower().strip())
                if key not in seen:
                    seen.add(key)
                    pool.append(Candidate(c.id, c.name, c.kind, to_pool[slot], c.macros, c.cost, c.allergens,
                                          c.contains, c.ingredients))
    # The optimiser needs at least one breakfast, home main and snack; borrow built-in ones if the AI gave none.
    for need, kind in (("breakfast", "home"), ("main", "home"), ("snack", "home")):
        if not any(c.slot == need and c.kind == kind for c in pool):
            pool += [c for c in load_candidates() if c.slot == need and c.kind == kind and allowed(c, profile)]
    try:
        return generate_meal_plan(profile, start, plan, seed=seed, candidates=pool)
    except ValueError:
        return None


def ai_meal_plan(profile: Profile, start: date, plan: TrainingPlan | None, llm, seed: int = 0,
                 max_revisions: int = 1, log=None) -> MealPlan:
    """AI proposes, code calculates and checks, AI revises; then code re-arranges the AI's meals;
    the rule-based planner is the last safety net."""
    targets = _targets(profile, start, plan)
    try:
        menu = build_menu(profile)
        schema = week_schema(menu)
    except ValueError:
        return generate_meal_plan(profile, start, plan, seed=seed)  # raises the same referral message
    base = build_prompt(profile, targets, menu)
    best: tuple[tuple[int, int], MealPlan, int] | None = None
    prompt, error, asms = base, None, []
    for rnd in range(max_revisions + 1):
        try:
            proposal = llm.structured(SYSTEM, prompt, schema)
        except Exception as e:  # network, refusal, schema... -> use what we have, or fall back
            error = str(e)
            break
        asm = assemble(proposal, menu, targets, prefix=f"ai{rnd}")
        asms.append(asm)
        raw, tuned, final = finish(asm, profile, start, targets)
        rank = _rank(final, profile)
        if best is None or rank < best[0]:
            best = (rank, final, rnd)
        if log:
            log(f"round {rnd}: {rank[0]} hard, {rank[1]} soft problem(s); week S${raw.week_cost_sgd:.2f} as proposed, "
                f"S${tuned.week_cost_sgd:.2f} at target portions, S${final.week_cost_sgd:.2f} after trimming "
                f"(hawker S${raw.hawker_cost_sgd:.2f}, {len(raw.groceries)} groceries)")
        if rank[0] == 0 and rank[1] <= SOFT_OK:
            break
        issues = feedback(asm, raw, tuned, final, profile)
        if rnd == max_revisions or not issues:
            break
        prompt = (base + "\nYOUR PREVIOUS PLAN\n" + proposal.model_dump_json() +
                  "\n\nPROBLEMS FOUND BY THE CHECKER (numbers calculated from the database)\n- "
                  + "\n- ".join(issues) + "\n\nReturn the full corrected 7-day plan. Keep what works; fix these problems.")
    if best is not None and best[0][0] > 0:
        arranged = _arrange(asms, profile, start, plan, seed)
        if arranged is not None and _rank(arranged, profile)[0] == 0:
            arranged.planner, arranged.revisions = "ai_arranged", len(asms) - 1
            arranged.notes.insert(0, "Meals suggested by AI; the AI's week was over budget, so the code picked and "
                                     "arranged its meals to fit. Calories, protein and cost are calculated from "
                                     "HPB SG FoodID and grocery data.")
            if log:
                log(f"re-arranged AI meals: S${arranged.week_cost_sgd:.2f}, "
                    f"{_rank(arranged, profile)[1]} soft problem(s)")
            return arranged
    if best is None or best[0][0] > 0:
        mp = generate_meal_plan(profile, start, plan, seed=seed)
        mp.planner = "rules_fallback"
        why = f"the AI request failed ({error})" if best is None else "the AI's plan didn't pass the checks"
        mp.notes.insert(0, f"Used the rule-based planner because {why}.")
        return mp
    (_, soft), mp, rnd = best
    mp.planner, mp.revisions = "ai", rnd
    mp.notes.insert(0, "Meals suggested by AI. Calories, protein and cost are calculated from HPB SG FoodID and "
                       "grocery data, and portions were adjusted to your targets.")
    hawker = sum(m.kind == "hawker" for d in mp.days for m in d.meals)
    if abs(hawker - profile.hawker_meals_per_week) > 1:
        mp.notes.append(f"{hawker} hawker meals this week (you asked for about {profile.hawker_meals_per_week}).")
    if soft:
        mp.notes.append(f"{soft} day(s) still miss the calorie or protein target slightly.")
    return mp


def plan_meals(profile: Profile, start: date, plan: TrainingPlan | None = None, llm=None, seed: int = 0) -> MealPlan:
    """AI planner when a model is available, otherwise the rule-based planner."""
    if llm is None:
        return generate_meal_plan(profile, start, plan, seed=seed)
    return ai_meal_plan(profile, start, plan, llm, seed=seed)


class Claims(BaseModel):
    day_kcal: list[float]
    day_protein_g: list[float]
    week_cost_sgd: float


def ai_only_meal_plan(profile: Profile, start: date, plan: TrainingPlan | None, llm) -> tuple[MealPlan, Claims]:
    """Evaluation baseline: the model's plan as written (full menu with allergen tags; no filtering,
    portion tuning, checking or revision). Returns the real plan and the model's own stated numbers."""
    targets = _targets(profile, start, plan)
    menu = build_menu(None)
    proposal = llm.structured(SYSTEM, build_prompt(profile, targets, menu, baseline=True),
                              week_schema(menu, with_claims=True))
    asm = assemble(proposal, menu, targets)
    days = [_day(t.day, t, [(s, c, 1.0) for s, c in asm.days[i]]) for i, t in enumerate(targets)]
    mp = _with_groceries(start, days, profile.weekly_food_budget_sgd, list(asm.issues))
    mp.planner = "ai_only"
    stated = [d for _, d in proposal_days(proposal, targets)]
    claims = Claims(day_kcal=[d.stated_kcal for d in stated], day_protein_g=[d.stated_protein_g for d in stated],
                    week_cost_sgd=proposal.stated_week_cost_sgd)
    return mp, claims


def variety(mp: MealPlan) -> int:
    """Distinct breakfasts, lunches and dinners in the week (out of 21)."""
    return len({m.name.lower().strip() for d in mp.days for m in d.meals if m.slot != "snack"})
