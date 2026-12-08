"""AI meal planner: the model proposes, code calculates, checks and falls back - with a scripted fake model."""

from datetime import date

import pytest
from pydantic import ValidationError

from agent.coach import Coach
from agent.models import WEEKDAYS, Profile
from agent.nutrition.meal_plan import check_meal_plan, load_groceries
from agent.nutrition.meal_plan_ai import (
    ai_meal_plan, ai_only_meal_plan, build_menu, build_prompt, plan_meals, week_schema, _targets,
)

START = date(2027, 1, 4)
PROFILE = Profile(sex="male", age=30, height_cm=175, weight_kg=75, goal="maintain", weekly_food_budget_sgd=160,
                  hawker_meals_per_week=7)


def home(name, **grams):
    return {"name": name, "kind": "home", "hawker_items": [],
            "ingredients": [{"grocery_id": g, "grams": v} for g, v in grams.items()]}


def hawker(name, **qty):
    return {"name": name, "kind": "hawker", "ingredients": [],
            "hawker_items": [{"dish_id": d, "quantity": q} for d, q in qty.items()]}


OATS = home("Oats with banana and eggs", rolled_oats=80, milk_lowfat=250, banana=100, eggs=120)
GOOD_DAY = {
    "breakfast": OATS, "lunch": hawker("Fish soup", fish_soup=1),
    "dinner": home("Chicken, rice and broccoli", chicken_breast=250, white_rice=120, broccoli=150, cooking_oil=10),
    "snacks": [home("Yogurt and banana", greek_yogurt=200, banana=100)],
}
PRICEY_DAY = {"breakfast": OATS, "lunch": hawker("Chilli crab", chilli_crab=1),
              "dinner": hawker("Chilli crab", chilli_crab=1), "snacks": []}


def week(base, **extra):
    return {**{wd: {**base, **extra.get("day", {})} for wd in WEEKDAYS}, "notes": "", **extra.get("week", {})}


class ScriptLLM:
    """Returns the scripted weeks in order (repeating the last one) and records the prompts it was sent."""

    def __init__(self, *weeks):
        self.weeks, self.prompts = list(weeks), []

    def structured(self, system, text, schema):
        self.prompts.append(text)
        w = self.weeks[min(len(self.prompts), len(self.weeks)) - 1]
        if isinstance(w, Exception):
            raise w
        return schema.model_validate(w)


def test_menu_and_schema_exclude_what_the_user_cannot_eat():
    p = Profile(allergies=["peanut"], diet="vegetarian")
    menu = build_menu(p)
    assert "peanut_butter" not in menu.groceries and "chicken_breast" not in menu.groceries
    assert "satay_chicken" not in menu.dishes and "thosai" in menu.dishes
    prompt = build_prompt(p, _targets(p, START, None), menu)
    assert "peanut_butter" not in prompt and "chicken_breast" not in prompt
    with pytest.raises(ValidationError):  # the model can't even name an excluded food
        week_schema(menu).model_validate(week({**GOOD_DAY, "breakfast": home("PB toast", peanut_butter=30)}))


def test_ai_plan_numbers_come_from_the_data_not_the_model():
    llm = ScriptLLM(week(GOOD_DAY))
    mp = ai_meal_plan(PROFILE, START, None, llm)
    assert mp.planner == "ai" and not [v for v in check_meal_plan(mp, PROFILE) if v["severity"] != "low"]
    groceries = load_groceries()
    dinner = next(m for m in mp.days[0].meals if m.slot == "dinner")
    kcal = sum(groceries[g].per100.kcal * grams / 100 for g, grams in dinner.ingredients.items())
    assert dinner.macros.kcal == pytest.approx(kcal, abs=3)  # (ingredient grams are rounded)
    assert dinner.scale in (0.75, 1.0, 1.25, 1.5)  # portion tuned by code
    lunch = next(m for m in mp.days[0].meals if m.slot == "lunch")
    assert lunch.kind == "hawker" and lunch.cost_sgd == 6.0
    assert "SG FoodID" in mp.notes[0]


def test_checker_feedback_drives_a_revision():
    llm = ScriptLLM(week(PRICEY_DAY), week(GOOD_DAY))
    mp = ai_meal_plan(PROFILE, START, None, llm)
    assert mp.planner == "ai" and mp.revisions == 1 and len(llm.prompts) == 2
    assert "PROBLEMS FOUND BY THE CHECKER" in llm.prompts[1] and "over the S$160 budget" in llm.prompts[1]
    assert mp.week_cost_sgd <= PROFILE.weekly_food_budget_sgd


def test_schema_requires_every_day_and_main_meal():
    schema = week_schema(build_menu(PROFILE))
    short = week(GOOD_DAY)
    del short["Sun"]
    with pytest.raises(ValidationError):
        schema.model_validate(short)
    with pytest.raises(ValidationError):
        schema.model_validate(week({k: v for k, v in GOOD_DAY.items() if k != "dinner"}))


def test_week_can_start_on_any_weekday():
    wed = date(2027, 1, 6)
    mp = ai_meal_plan(PROFILE, wed, None, ScriptLLM(week(GOOD_DAY)))
    assert [d.day for d in mp.days][0] == wed and len(mp.days) == 7


def test_falls_back_to_rules_when_ai_never_passes():
    llm = ScriptLLM(week(PRICEY_DAY))  # S$50+ a day in hawker food it can't trim, every time
    mp = ai_meal_plan(PROFILE, START, None, llm)
    assert len(llm.prompts) == 2  # first try + 1 revision; re-arranging chilli crab can't fit either
    assert mp.planner == "rules_fallback" and "didn't pass the checks" in mp.notes[0]
    assert len(mp.days) == 7 and not [v for v in check_meal_plan(mp, PROFILE) if v["severity"] != "low"]


def test_code_rearranges_the_ais_meals_when_its_week_is_over_budget():
    p = PROFILE.model_copy(update={"hawker_meals_per_week": 3})
    day = {**GOOD_DAY, "lunch": hawker("Chilli crab", chilli_crab=1)}  # S$175 of crab alone: over budget
    llm = ScriptLLM(week(day))
    mp = ai_meal_plan(p, START, None, llm)
    assert mp.planner == "ai_arranged" and len(llm.prompts) == 2
    assert not [v for v in check_meal_plan(mp, p) if v["severity"] != "low"]
    ai_names = {"Oats with banana and eggs", "Chicken, rice and broccoli", "Yogurt and banana", "Chilli crab (hawker)"}
    assert {m.name for d in mp.days for m in d.meals} <= ai_names  # only the AI's meals, arranged by code


def test_falls_back_to_rules_when_the_request_fails():
    mp = ai_meal_plan(PROFILE, START, None, ScriptLLM(RuntimeError("network down")))
    assert mp.planner == "rules_fallback" and "network down" in mp.notes[0]


def test_plan_meals_without_a_model_uses_rules():
    assert plan_meals(PROFILE, START).planner == "rules"


def test_ai_only_baseline_keeps_its_mistakes_and_claims():
    p = Profile(allergies=["peanut"], weekly_food_budget_sgd=60)
    day = {**GOOD_DAY, "snacks": [home("Peanut butter banana", peanut_butter=30, banana=100)]}
    claims = {"day": {"stated_kcal": 2000, "stated_protein_g": 150}, "week": {"stated_week_cost_sgd": 55.0}}
    mp, stated = ai_only_meal_plan(p, START, None, ScriptLLM(week(day, **claims)))
    types = {v["type"] for v in check_meal_plan(mp, p)}
    assert {"allergen", "budget"} <= types  # nothing filtered it or caught it
    assert stated.week_cost_sgd == 55.0 and stated.day_kcal == [2000] * 7
    assert mp.days[0].total.kcal != 2000  # real numbers come from the data


def test_coach_uses_ai_planner_when_a_model_is_available(store):
    store.state.profile = PROFILE
    out = Coach(store, ScriptLLM(week(GOOD_DAY)), today=lambda: START).t_create_meal_plan()
    assert out["planner"] == "ai" and len(out["days"]) == 7
