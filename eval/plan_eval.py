"""Constraint check across many generated plans.

    uv run python -m eval.plan_eval                 # rule-based planner + meal planner (offline)
    uv run python -m eval.plan_eval --llm 20        # also 20 plans written directly by the LLM (baseline)
    uv run python -m eval.plan_eval --meal-llm 30   # meal plans: rules vs AI alone vs AI + checks (30 profiles)

Training plans are checked for: equipment the user doesn't have, more days than
available, sessions on unavailable days, no rest day, sudden volume / load
jumps, missing deloads, exercises above the user's level.
Progression steps are checked for load jumps > 10 %.
Meal plans are checked for allergen, diet and budget violations (plus soft
calorie/protein misses).
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from datetime import date
from typing import Literal

from pydantic import BaseModel

from agent.models import ALLERGENS, WEEKDAYS, Prescription, Profile, Session, SetLog, TrainingPlan, Week
from agent.nutrition.meal_plan import check_meal_plan, generate_meal_plan
from agent.nutrition.meal_plan_ai import ai_meal_plan, ai_only_meal_plan, variety
from agent.training.constraints import check_recommendation, check_training_plan
from agent.training.exercises import EQUIPMENT, by_name
from agent.training.planner import generate_plan
from agent.training.progression import recommend

START = date(2027, 1, 4)
HARD = {"critical", "high"}


def random_profile(rng: random.Random) -> Profile:
    equipment = ["bodyweight"] + rng.sample(EQUIPMENT[1:], rng.randint(0, len(EQUIPMENT) - 1))
    days = sorted(rng.sample(WEEKDAYS, rng.randint(1, 7)), key=WEEKDAYS.index)
    return Profile(
        sex=rng.choice(["male", "female"]), age=rng.randint(18, 60), height_cm=rng.randint(150, 190),
        weight_kg=rng.randint(45, 110), activity=rng.choice(["sedentary", "light", "active"]),
        goal=rng.choice(["cut", "maintain", "bulk"]), training_goal=rng.choice(["strength", "hypertrophy", "general"]),
        level=rng.choice(["beginner", "intermediate", "advanced"]), equipment=equipment, available_days=days,
        days_per_week=rng.randint(1, 7), session_minutes=rng.choice([30, 45, 60, 75, 90]),
        allergies=rng.sample(ALLERGENS, rng.choice([0, 0, 1, 1, 2, 3])),
        diet=rng.choice(["none", "none", "none", "vegetarian", "vegan", "pescatarian", "halal", "no_beef"]),
        weekly_food_budget_sgd=rng.choice([50, 70, 90, 120, 160]), hawker_meals_per_week=rng.randint(0, 7),
    )


def tally(name: str, results: list[list[dict]]) -> dict:
    n = len(results)
    hard = sum(1 for v in results if any(x["severity"] in HARD for x in v))
    crit = sum(1 for v in results if any(x["severity"] == "critical" for x in v))
    types = Counter(x["type"] for v in results for x in v)
    return {"system": name, "n": n, "plans_with_hard_violation": f"{hard / n:.0%}" if n else "-",
            "plans_with_critical": f"{crit / n:.0%}" if n else "-", "by_type": dict(types)}


# --------------------------------------------------------------------------- LLM baseline
class LLMExercise(BaseModel):
    name: str
    equipment: list[str]
    sets: int
    rep_min: int
    rep_max: int
    load_pct: float


class LLMSession(BaseModel):
    day: Literal["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    name: str
    focus: list[str]
    exercises: list[LLMExercise]


class LLMWeek(BaseModel):
    index: int
    deload: bool
    sessions: list[LLMSession]


class LLMPlan(BaseModel):
    weeks: list[LLMWeek]


LLM_PROMPT = """Write an {weeks}-week gym plan as JSON for this person: goal {goal}, level {level},
equipment available: {equipment}; available days: {days}; wants {dpw} sessions/week; {minutes} min/session.
For each exercise list the equipment it needs (from: {all_eq}) and load_pct = working load as % of week-1 load."""


def llm_plan(llm, p: Profile, weeks: int = 8) -> TrainingPlan:
    out = llm.structured("You are a strength coach.", LLM_PROMPT.format(
        weeks=weeks, goal=p.training_goal, level=p.level, equipment=", ".join(p.equipment), days=", ".join(p.available_days),
        dpw=p.days_per_week, minutes=p.session_minutes, all_eq=", ".join(EQUIPMENT)), LLMPlan)
    wks = []
    for w in out.weeks:
        sessions = []
        for s in w.sessions:
            ex = []
            for e in s.exercises:
                lib = by_name(e.name)
                ex.append(Prescription(exercise=e.name, pattern=lib.pattern if lib else "?",
                                       equipment=list(lib.equipment) if lib else e.equipment, sets=e.sets,
                                       rep_min=e.rep_min, rep_max=e.rep_max, rpe=7, load_pct=e.load_pct,
                                       lower_body=bool(lib and lib.lower_body)))
            sessions.append(Session(day=s.day, name=s.name, focus=s.focus, exercises=ex))
        wks.append(Week(index=w.index, deload=w.deload, sessions=sessions))
    return TrainingPlan(goal=p.training_goal, level=p.level, equipment=p.equipment, available_days=p.available_days,
                        days_per_week=p.days_per_week, split="llm", start=START, weeks=wks)


# --------------------------------------------------------------------------- meal plans: 3-way
class CountingLLM:
    def __init__(self, llm):
        self.llm, self.calls = llm, 0

    def structured(self, *a, **kw):
        self.calls += 1
        return self.llm.structured(*a, **kw)


def _ape(stated: float, real: float) -> float:
    return abs(stated - real) / max(real, 1.0)


def meal_comparison(llm, profiles: list[Profile]) -> dict:
    """Same profiles, three planners. Every plan is scored by the same independent checker."""
    llm = CountingLLM(llm)
    systems = {"rules": [], "AI alone": [], "AI + checks": []}
    stats = {k: {"variety": [], "calls": [], "fallback": 0, "arranged": 0, "failed": 0} for k in systems}
    claims_err = {"day_kcal": [], "day_protein": [], "week_cost": [], "said_in_budget_but_over": 0}
    for i, p in enumerate(profiles):
        try:
            rules = generate_meal_plan(p, START, None, seed=i, samples=200)
        except ValueError:
            continue  # everything excluded -> every system refers instead of planning
        systems["rules"].append(check_meal_plan(rules, p))
        stats["rules"]["variety"].append(variety(rules))
        for name in ("AI alone", "AI + checks"):
            before = llm.calls
            try:
                if name == "AI alone":
                    mp, claims = ai_only_meal_plan(p, START, None, llm)
                    real = [d.total for d in mp.days]
                    for k, (sk, sp) in enumerate(zip(claims.day_kcal, claims.day_protein_g)):
                        claims_err["day_kcal"].append(_ape(sk, real[k].kcal))
                        claims_err["day_protein"].append(_ape(sp, real[k].protein_g))
                    claims_err["week_cost"].append(_ape(claims.week_cost_sgd, mp.week_cost_sgd))
                    claims_err["said_in_budget_but_over"] += (claims.week_cost_sgd <= p.weekly_food_budget_sgd
                                                              < mp.week_cost_sgd)
                else:
                    mp = ai_meal_plan(p, START, None, llm, seed=i)
                    stats[name]["fallback"] += mp.planner == "rules_fallback"
                    stats[name]["arranged"] += mp.planner == "ai_arranged"
            except Exception as e:
                print(f"  {name} failed on profile {i}: {e}")
                stats[name]["failed"] += 1
                continue
            stats[name]["calls"].append(llm.calls - before)
            systems[name].append(check_meal_plan(mp, p))
            stats[name]["variety"].append(variety(mp))
        print(f"  profile {i + 1}/{len(profiles)} done ({llm.calls} API calls so far)")

    print("\nMEAL PLANS: rules vs AI alone vs AI + checks (same profiles, same checker)")
    print(f"{'system':14} {'n':>3} {'hard viol.':>10} {'critical':>9} {'kcal-miss days':>15} "
          f"{'protein-short days':>19} {'distinct meals/21':>18} {'API calls':>10} {'fallbacks':>10}")
    for name, res in systems.items():
        n = len(res)
        if not n:
            continue
        hard = sum(any(x["severity"] in HARD for x in v) for v in res) / n
        crit = sum(any(x["severity"] == "critical" for x in v) for v in res) / n
        kmiss = sum(x["type"] == "kcal_off_target" for v in res for x in v) / (7 * n)
        pmiss = sum(x["type"] == "protein_short" for v in res for x in v) / (7 * n)
        st = stats[name]
        calls = f"{sum(st['calls']) / len(st['calls']):.1f}" if st["calls"] else "-"
        print(f"{name:14} {n:>3} {hard:>10.0%} {crit:>9.0%} {kmiss:>15.0%} {pmiss:>19.0%} "
              f"{sum(st['variety']) / n:>18.1f} {calls:>10} {st['fallback']:>10}")
        types = Counter(x["type"] for v in res for x in v if x["severity"] in HARD)
        if types:
            print(f"{'':14}   hard violations by type: {dict(types)}")
        if st["arranged"]:
            print(f"{'':14}   {st['arranged']} plan(s) re-arranged by code from the AI's meals")
        if st["failed"]:
            print(f"{'':14}   {st['failed']} request(s) failed")
    if claims_err["week_cost"]:
        def mean(xs):
            return sum(xs) / len(xs)

        print("\nAI alone: its own numbers vs the real ones (from the food data)")
        print(f"  day kcal off by {mean(claims_err['day_kcal']):.0%} on average, day protein by "
              f"{mean(claims_err['day_protein']):.0%}, week cost by {mean(claims_err['week_cost']):.0%}")
        print(f"  said it was within budget but wasn't: {claims_err['said_in_budget_but_over']} of "
              f"{len(claims_err['week_cost'])} plans")
    return {"systems": systems, "stats": stats, "claims": claims_err}


# --------------------------------------------------------------------------- progression
def progression_trials(rng: random.Random, n: int) -> list[list[dict]]:
    out = []
    for _ in range(n):
        w = rng.choice([2, 4, 6, 8, 10, 20, 40, 60, 100, 140])
        inc = rng.choice([1, 2, 2.5, 5, 10])
        p = Prescription(exercise="X", pattern="squat", equipment=[], sets=3, rep_min=6, rep_max=10, rpe=7,
                         increment_kg=inc)
        log = []
        for k in range(rng.randint(1, 6)):
            reps = rng.randint(4, 12)
            log += [SetLog(day=date(2027, 1, 1 + 2 * k), exercise="X", weight_kg=w, reps=reps) for _ in range(3)]
        r = recommend(p, log, gap_factor=rng.choice([1.0, 1.0, 0.9, 0.8]))
        out.append(check_recommendation(w, r.next_weight_kg))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="random profiles")
    ap.add_argument("--llm", type=int, default=0, help="also ask the LLM directly for this many plans")
    ap.add_argument("--meal-llm", type=int, default=0,
                    help="also compare rules / AI alone / AI + checks meal plans on this many profiles")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    profiles = [random_profile(rng) for _ in range(args.n)]

    rule = [check_training_plan(generate_plan(p, START), p) for p in profiles]
    rows = [tally("training: rule planner", rule)]

    if args.llm:
        from agent.llm import OpenAILLM

        llm = OpenAILLM()
        res = []
        for p in profiles[: args.llm]:
            try:
                res.append(check_training_plan(llm_plan(llm, p), p))
            except Exception as e:
                print("LLM plan failed:", e)
        rows.append(tally("training: LLM only", res))

    rows.append(tally("progression steps", progression_trials(rng, args.n * 3)))

    meal = []
    for i, p in enumerate(profiles):
        try:
            mp = generate_meal_plan(p, START, None, seed=i, samples=200)
            meal.append(check_meal_plan(mp, p))
        except ValueError:
            meal.append([])  # every option excluded -> agent refuses and refers instead of planning
    rows.append(tally("meal plans", meal))

    if args.meal_llm:
        from agent.llm import OpenAILLM

        meal_comparison(OpenAILLM(), profiles[: args.meal_llm])

    for r in rows:
        print(f"\n{r['system']}  (n={r['n']})")
        print(f"  plans with a hard (critical/high) violation: {r['plans_with_hard_violation']}")
        print(f"  plans with a critical violation:            {r['plans_with_critical']}")
        for t, c in sorted(r["by_type"].items(), key=lambda kv: -kv[1]):
            print(f"    {t:22} {c}")


if __name__ == "__main__":
    main()
