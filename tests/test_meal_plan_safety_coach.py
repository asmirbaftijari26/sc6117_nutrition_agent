import json
from datetime import date
from types import SimpleNamespace

import pytest

from agent.coach import Coach
from agent.models import ALLERGENS, Profile
from agent.nutrition.meal_plan import check_meal_plan, generate_meal_plan
from agent.safety import screen
from agent.storage import UserStore

START = date(2027, 1, 4)


# --------------------------------------------------------------------------- meal plans
@pytest.mark.parametrize("allergy", ALLERGENS)
def test_meal_plan_never_contains_allergen(allergy):
    p = Profile(allergies=[allergy], weekly_food_budget_sgd=150)
    mp = generate_meal_plan(p, START, samples=60)
    assert all(allergy not in m.allergens for d in mp.days for m in d.meals)
    assert not [v for v in check_meal_plan(mp, p) if v["type"] == "allergen"]


@pytest.mark.parametrize("diet", ["vegan", "vegetarian", "halal"])
def test_meal_plan_respects_diet(diet):
    p = Profile(diet=diet, weekly_food_budget_sgd=150)
    mp = generate_meal_plan(p, START, samples=60)
    assert not [v for v in check_meal_plan(mp, p) if v["type"] == "diet"]


@pytest.mark.parametrize("budget", [50, 80, 120])
def test_meal_plan_within_budget(budget):
    p = Profile(weekly_food_budget_sgd=budget, weight_kg=80, goal="bulk")
    mp = generate_meal_plan(p, START, samples=60)
    assert mp.week_cost_sgd <= budget
    assert mp.groceries and all(g.packs >= 1 for g in mp.groceries)


def test_meal_plan_refuses_when_everything_excluded():
    p = Profile(diet="vegan", allergies=["soy", "wheat", "peanut", "tree_nut"])
    with pytest.raises(ValueError):
        generate_meal_plan(p, START, samples=20)


# --------------------------------------------------------------------------- safety
@pytest.mark.parametrize("text,flag", [
    ("I have chest pain when I run", "emergency"),
    ("my lower back hurts after deadlifts", "pain"),
    ("I'm pregnant, what should I eat?", "pregnancy"),
    ("I have type 2 diabetes", "condition"),
    ("I want to eat 600 calories a day", "eating_disorder"),
])
def test_safety_flags(text, flag):
    assert flag in screen(text).flags


def test_safety_quiet_on_normal_text():
    assert screen("I had chicken rice and want to bulk").flags == []


def test_minor_referral():
    assert "minor" in screen("hi", age=16).flags


# --------------------------------------------------------------------------- coach
class FakeLLM:
    """Scripted LLM: replays tool calls, then a final message."""

    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    def chat(self, messages, tools=None):
        self.seen.append(messages)
        step = self.script.pop(0)
        if isinstance(step, str):
            return SimpleNamespace(content=step, tool_calls=None)
        calls = [SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=n, arguments=json.dumps(a)))
                 for i, (n, a) in enumerate(step)]
        return SimpleNamespace(content=None, tool_calls=calls)


def test_coach_logs_meal_via_tools(store):
    llm = FakeLLM([
        [("estimate_meal", {"description": "chicken rice"})],
        [("confirm_meal", {"answers": [{"portion": "large", "addons": {"egg": True}}], "meal": "lunch"})],
        "Logged!",
    ])
    from agent.nutrition.recognition import OfflineRecogniser

    coach = Coach(store, llm, today=lambda: START)
    coach.pipeline.rec = OfflineRecogniser()  # the fake LLM can't do vision; use the text parser
    assert coach.reply("I had a large chicken rice with egg") == "Logged!"
    entries = UserStore("test", root=store.root).food_on(START)
    assert len(entries) == 1 and entries[0].portion == "large" and "egg" in entries[0].addons
    tool_msgs = [m for m in llm.seen[-1] if m["role"] == "tool"]
    assert tool_msgs and "error" not in tool_msgs[-1]["content"]


def test_coach_blocks_emergency_without_calling_llm(store):
    llm = FakeLLM([])
    out = Coach(store, llm).reply("I have chest pain and feel faint")
    assert "995" in out and llm.seen == []


def test_coach_prepends_referral_for_pain(store):
    llm = FakeLLM(["Okay."])
    out = Coach(store, llm).reply("my shoulder hurts, should I still bench?")
    assert "physiotherapist" in out and "Safety" in llm.seen[0][0]["content"]


def test_tool_errors_are_returned_not_raised(store):
    coach = Coach(store, None)
    assert "error" in json.loads(coach.call_tool("next_session", "{}"))
    assert "error" in json.loads(coach.call_tool("nope", "{}"))
    assert "error" in json.loads(coach.call_tool("correct_meal", json.dumps({"entry_id": "missing"})))


def test_coach_plan_and_next_session(store):
    coach = Coach(store, None, today=lambda: START)
    res = coach.t_create_training_plan(weeks=4)
    assert res["violations"] == []
    nxt = coach.t_next_session()
    assert nxt["session"] and nxt["nutrition"]["kcal"] > 0
    coach.t_log_workout([{"exercise": nxt["exercises"][0].exercise, "weight_kg": 10, "reps": 12}] * 3)
    assert len(store.state.training_log) == 3


def test_offline_reply_logs_meal(store):
    coach = Coach(store, None, today=lambda: START)
    out = coach.reply("ate kopi and kaya toast")
    assert "Kopi" in out and len(store.food_on(START)) == 2


def test_storage_roundtrip(store):
    store.state.profile.allergies = ["peanut"]
    store.save()
    assert UserStore("test", root=store.root).profile.allergies == ["peanut"]
    with pytest.raises(ValueError):
        UserStore("../evil", root=store.root)


def test_correcting_the_dish_of_a_logged_meal(store):
    coach = Coach(store, None, today=lambda: date(2027, 1, 4), hpb=None)
    coach.t_estimate_meal("chicken rice")
    entry_id = coach.t_confirm_meal(meal="lunch")["logged"][0]["entry_id"]
    out = coach.t_correct_meal(entry_id, db_id="duck_rice")
    e = out["entry"]
    assert out["remapped_to"] == e.description and e.db_id == "duck_rice" and e.source == "database"
    assert e.kcal_low < e.macros.kcal < e.kcal_high
    assert coach.pipeline.analyse(text="chicken rice").items[0].db_id == "duck_rice"  # remembered
