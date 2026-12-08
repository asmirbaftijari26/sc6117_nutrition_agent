import random
from datetime import date, timedelta

import pytest

from agent.models import WEEKDAYS, Prescription, Profile, SetLog
from agent.targets import targets_for
from agent.training.constraints import check_recommendation, check_training_plan
from agent.training.exercises import by_name
from agent.training.planner import generate_plan, pick_days
from agent.training.progression import gap_factor, missed_sessions, recommend, reschedule_missed
from eval.plan_eval import random_profile

START = date(2027, 1, 4)  # a Monday


def test_random_profiles_never_violate_hard_constraints():
    rng = random.Random(1)
    for _ in range(150):
        p = random_profile(rng)
        plan = generate_plan(p, START)
        hard = [v for v in check_training_plan(plan, p) if v["severity"] in ("critical", "high")]
        assert not hard, (p, hard)


def test_equipment_is_respected():
    p = Profile(equipment=["bodyweight"], available_days=WEEKDAYS, days_per_week=3, level="advanced")
    plan = generate_plan(p, START)
    for s in plan.weeks[0].sessions:
        for ex in s.exercises:
            assert set(by_name(ex.exercise).equipment) <= {"bodyweight"}


def test_always_a_rest_day_and_only_available_days():
    p = Profile(available_days=WEEKDAYS, days_per_week=7)
    plan = generate_plan(p, START)
    assert len(plan.weeks[0].sessions) == 6 and plan.notes
    p = Profile(available_days=["Tue", "Sat"], days_per_week=4)
    assert {s.day for s in generate_plan(p, START).weeks[0].sessions} == {"Tue", "Sat"}


def test_days_are_spread():
    assert pick_days(WEEKDAYS, 3) in (["Mon", "Wed", "Fri"], ["Mon", "Wed", "Sat"], ["Mon", "Thu", "Sat"],
                                      ["Tue", "Thu", "Sat"], ["Tue", "Thu", "Sun"], ["Tue", "Fri", "Sun"],
                                      ["Mon", "Wed", "Sun"], ["Wed", "Fri", "Sun"], ["Mon", "Thu", "Sun"])


def test_deload_every_fourth_week_and_no_volume_jump():
    plan = generate_plan(Profile(equipment=["barbell", "rack", "bench"], level="intermediate"), START, n_weeks=8)
    assert [w.deload for w in plan.weeks] == [False, False, False, True] * 2
    assert plan.weeks[3].total_sets < plan.weeks[2].total_sets


def test_back_to_back_days_do_not_double_legs():
    p = Profile(available_days=["Mon", "Tue"], days_per_week=2)
    plan = generate_plan(p, START)
    assert not [v for v in check_training_plan(plan, p) if v["type"] == "back_to_back_legs"]


def test_checker_catches_bad_plans():
    p = Profile(equipment=["bodyweight"], available_days=["Mon", "Wed", "Fri"], days_per_week=3)
    plan = generate_plan(Profile(equipment=["barbell", "rack"], available_days=WEEKDAYS, days_per_week=6), START)
    types = {v["type"] for v in check_training_plan(plan, p)}
    assert {"equipment", "too_many_days", "unavailable_day"} <= types
    wk = plan.weeks[1]
    for s in wk.sessions:
        for ex in s.exercises:
            ex.sets *= 2
            ex.load_pct = 130
    types = {v["type"] for v in check_training_plan(plan, p)}
    assert {"volume_jump", "load_jump"} <= types


# --------------------------------------------------------------------------- progression
P = Prescription(exercise="Goblet Squat", pattern="squat", equipment=["dumbbell"], sets=3, rep_min=8, rep_max=12,
                 rpe=7, increment_kg=2, lower_body=True)


def sets(d, w, reps, note=""):
    return [SetLog(day=d, exercise="Goblet Squat", weight_kg=w, reps=r, note=note) for r in reps]


def test_increase_when_all_sets_hit_top():
    r = recommend(P, sets(START, 20, [12, 12, 12]))
    assert r.action == "increase" and r.next_weight_kg == 22


def test_repeat_when_not_there_yet():
    assert recommend(P, sets(START, 20, [12, 10, 9])).action == "repeat"


def test_stall_triggers_deload():
    log = sets(START, 20, [12, 11, 10])
    for k in range(1, 4):
        log += sets(START + timedelta(days=2 * k), 20, [11, 10, 9])
    r = recommend(P, log)
    assert r.action == "deload" and r.next_weight_kg == 18


def test_pain_note_holds_progression():
    r = recommend(P, sets(START, 20, [12, 12, 12], note="knee hurts a bit"))
    assert r.action == "hold" and "physiotherapist" in r.reason


@pytest.mark.parametrize("w", [2, 4, 6, 8, 10, 12.5, 20, 50, 100])
def test_never_more_than_ten_percent(w):
    p = P.model_copy(update={"increment_kg": 5})
    r = recommend(p, sets(START, w, [12, 12, 12]))
    assert not check_recommendation(w, r.next_weight_kg)


def test_time_off_resets_load():
    log = sets(START, 40, [10, 10, 10])
    assert gap_factor(log, START + timedelta(days=3))[0] == 1.0
    assert gap_factor(log, START + timedelta(days=10))[0] == 0.9
    assert gap_factor(log, START + timedelta(days=20))[0] == 0.8
    assert recommend(P, log, 0.8).next_weight_kg == 32


def test_missed_session_rescheduled_without_losing_rest_day():
    p = Profile(available_days=WEEKDAYS, days_per_week=3)
    plan = generate_plan(p, START)
    missed = missed_sessions(plan, [], START + timedelta(days=1))
    assert missed == [START]
    msg = reschedule_missed(plan, START, START + timedelta(days=1))
    assert "Moved" in msg
    assert len({s.day for s in plan.weeks[0].sessions}) == 3
    assert not [v for v in check_training_plan(plan, p) if v["severity"] in ("critical", "high")]


def test_missed_session_skipped_when_week_is_full():
    p = Profile(available_days=["Mon", "Wed", "Fri"], days_per_week=3)
    plan = generate_plan(p, START)
    msg = reschedule_missed(plan, START + timedelta(days=4), START + timedelta(days=5))  # missed Fri
    assert "skipped" in msg and len(plan.weeks[0].sessions) == 2


# --------------------------------------------------------------------------- targets
def test_targets_follow_training_and_goal():
    p = Profile(available_days=["Mon", "Tue", "Thu", "Fri"], days_per_week=4, equipment=["dumbbell", "bench"])
    plan = generate_plan(p, START)
    days = {t.day_type: t for t in (targets_for(p, START + timedelta(days=i), plan) for i in range(7))}
    assert days["leg_day"].protein_g > days["rest"].protein_g
    assert days["training"].kcal > days["rest"].kcal
    cut = targets_for(p.model_copy(update={"goal": "cut"}), START, plan)
    bulk = targets_for(p.model_copy(update={"goal": "bulk"}), START, plan)
    assert cut.kcal < targets_for(p, START, plan).kcal < bulk.kcal


def test_calorie_floor():
    p = Profile(sex="female", weight_kg=42, height_cm=150, age=55, activity="sedentary", goal="cut")
    t = targets_for(p, START)
    assert t.kcal >= 1200 and t.notes


def test_bodyweight_only_sessions_are_topped_up_and_planks_are_timed():
    p = Profile(equipment=["bodyweight"], available_days=["Mon", "Wed", "Fri", "Sun"], days_per_week=4)
    plan = generate_plan(p, START)
    assert all(len(s.exercises) >= 4 for s in plan.weeks[0].sessions)
    assert not check_training_plan(plan, p)
    plank = next(x for s in plan.weeks[0].sessions for x in s.exercises if x.exercise == "Plank")
    assert plank.unit == "s" and plank.target.endswith(" s")
    assert "hold" in recommend(plank, []).reason  # first-time advice fits a timed hold, not "pick a weight"
