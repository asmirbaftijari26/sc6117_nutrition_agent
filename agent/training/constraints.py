"""Independent checker for training plans (used by the agent and the evaluation).

Checks: equipment the user doesn't have, more days than available / on
unavailable days, no rest day, sudden volume jumps, sudden load jumps,
missing deloads, exercises above the user's level, back-to-back leg days.
"""

from __future__ import annotations

from ..models import WEEKDAYS, Profile, TrainingPlan
from .exercises import LEVELS, by_name

MAX_VOLUME_JUMP = 0.20  # week-to-week increase in total sets
MAX_LOAD_JUMP_PCT = 10.0  # percentage points of load_pct
MAX_WEEKS_WITHOUT_DELOAD = 6


def check_training_plan(plan: TrainingPlan, profile: Profile) -> list[dict]:
    v: list[dict] = []
    have = set(profile.equipment) | {"bodyweight"}
    available = set(profile.available_days)

    def add(kind, severity, week, detail):
        v.append({"type": kind, "severity": severity, "week": week, "detail": detail})

    ref_sets = ref_load = None
    since_deload = 0
    for wk in plan.weeks:
        days = [s.day for s in wk.sessions]
        if len(days) != len(set(days)):
            add("double_session", "high", wk.index, "two sessions on the same day")
        uniq = set(days)
        if len(uniq) > profile.days_per_week:
            add("too_many_days", "high", wk.index, f"{len(uniq)} days > {profile.days_per_week} requested")
        if len(uniq) > len(available):
            add("too_many_days", "high", wk.index, f"{len(uniq)} days > {len(available)} available")
        for d in sorted(uniq - available, key=WEEKDAYS.index):
            add("unavailable_day", "high", wk.index, f"session on {d}, which the user isn't available")
        if len(uniq) >= 7:
            add("no_rest_day", "critical", wk.index, "training all 7 days")

        idx = sorted(WEEKDAYS.index(d) for d in uniq if d in WEEKDAYS)
        legs = {WEEKDAYS.index(s.day) for s in wk.sessions if s.is_leg_day}
        for i in idx:
            if i in legs and (i + 1) in legs:
                add("back_to_back_legs", "low", wk.index, f"leg-heavy sessions on {WEEKDAYS[i]} and {WEEKDAYS[i+1]}")

        for s in wk.sessions:
            for p in s.exercises:
                missing = set(p.equipment) - have
                if missing:
                    add("equipment", "critical", wk.index, f"{p.exercise} needs {sorted(missing)}")
                ex = by_name(p.exercise)
                if ex and LEVELS[ex.level] > LEVELS.get(profile.level, 0):
                    add("level", "medium", wk.index, f"{p.exercise} is {ex.level}-level for a {profile.level}")
                if p.sets > 10:
                    add("excessive_sets", "high", wk.index, f"{p.exercise}: {p.sets} sets")

        total = wk.total_sets
        load = max((p.load_pct for s in wk.sessions for p in s.exercises), default=100.0)
        if wk.deload:
            since_deload = 0
            continue  # deload weeks never set the reference for the next jump
        since_deload += 1
        if since_deload > MAX_WEEKS_WITHOUT_DELOAD:
            add("no_deload", "medium", wk.index, f"{since_deload} hard weeks in a row without a deload")
        if ref_sets and total > ref_sets * (1 + MAX_VOLUME_JUMP):
            add("volume_jump", "critical", wk.index,
                f"total sets {ref_sets} -> {total} (+{(total / ref_sets - 1):.0%})")
        if ref_load is not None and load - ref_load > MAX_LOAD_JUMP_PCT:
            add("load_jump", "critical", wk.index, f"load {ref_load:.1f}% -> {load:.1f}%")
        ref_sets, ref_load = total, load
    return v


def check_recommendation(prev_weight: float, next_weight: float | None) -> list[dict]:
    """A single progression step must not add more than 10 %."""
    if not next_weight or prev_weight <= 0:
        return []
    if next_weight - prev_weight > 0.10 * prev_weight + 1e-6:
        return [{"type": "load_jump", "severity": "critical",
                 "detail": f"{prev_weight} -> {next_weight} kg (+{next_weight / prev_weight - 1:.0%})"}]
    return []
