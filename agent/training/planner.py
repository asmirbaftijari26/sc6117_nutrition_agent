"""Rule-based gym plan generator.

Deterministic on purpose: the LLM explains and adapts plans in conversation,
but the plan itself comes from rules that are checked (constraints.py), so it
can't invent equipment, skip rest days or jump the load.

Structure: blocks of 4 weeks - 3 progressive weeks (RPE and load creep up by
2.5 %/week, volume constant) then a deload week (~60 % of sets, 90 % load).
"""

from __future__ import annotations

import itertools
from datetime import date, timedelta

from ..models import WEEKDAYS, Prescription, Profile, Session, TrainingPlan, Week
from .exercises import LEVELS, Exercise, load_exercises

MAX_TRAINING_DAYS = 6  # always keep at least one full rest day

# (pattern, role) - role is main | accessory | isolation
TEMPLATES: dict[str, tuple[str, list[str], list[tuple[str, str]]]] = {
    "FB_A": ("Full body A", ["full_body"], [("squat", "main"), ("h_push", "main"), ("h_pull", "main"),
                                            ("hinge", "accessory"), ("lateral_raise", "isolation"), ("core", "isolation")]),
    "FB_B": ("Full body B", ["full_body"], [("hinge", "main"), ("v_push", "main"), ("v_pull", "main"),
                                            ("lunge", "accessory"), ("biceps", "isolation"), ("triceps", "isolation")]),
    "UPPER_A": ("Upper A", ["upper"], [("h_push", "main"), ("h_pull", "main"), ("v_push", "accessory"),
                                       ("v_pull", "accessory"), ("triceps", "isolation"), ("biceps", "isolation")]),
    "UPPER_B": ("Upper B", ["upper"], [("v_push", "main"), ("v_pull", "main"), ("h_push", "accessory"),
                                       ("h_pull", "accessory"), ("lateral_raise", "isolation"), ("rear_delt", "isolation")]),
    "LOWER_A": ("Lower A (legs)", ["legs"], [("squat", "main"), ("hinge", "accessory"), ("lunge", "accessory"),
                                             ("knee_flexion", "isolation"), ("calves", "isolation"), ("core", "isolation")]),
    "LOWER_B": ("Lower B (legs)", ["legs"], [("hinge", "main"), ("squat", "accessory"), ("lunge", "accessory"),
                                             ("knee_flexion", "isolation"), ("calves", "isolation"), ("core", "isolation")]),
    "PUSH": ("Push", ["upper", "push"], [("h_push", "main"), ("v_push", "accessory"), ("chest_iso", "isolation"),
                                         ("lateral_raise", "isolation"), ("triceps", "isolation")]),
    "PULL": ("Pull", ["upper", "pull"], [("v_pull", "main"), ("h_pull", "accessory"), ("rear_delt", "isolation"),
                                         ("biceps", "isolation"), ("core", "isolation")]),
    "LEGS": ("Legs", ["legs"], [("squat", "main"), ("hinge", "accessory"), ("lunge", "accessory"),
                                ("knee_flexion", "isolation"), ("calves", "isolation")]),
}

SPLITS = {
    1: ("Full body", ["FB_A"]),
    2: ("Full body", ["FB_A", "FB_B"]),
    3: ("Full body", ["FB_A", "FB_B", "FB_A"]),
    4: ("Upper / lower", ["UPPER_A", "LOWER_A", "UPPER_B", "LOWER_B"]),
    5: ("Upper / lower + push / pull / legs", ["UPPER_A", "LOWER_A", "PUSH", "PULL", "LEGS"]),
    6: ("Push / pull / legs x2", ["PUSH", "PULL", "LEGS", "PUSH", "PULL", "LEGS"]),
}

TIMED = {"Plank"}  # held for time, not counted in reps
# Extra slots used when equipment/level leave a session with fewer than MIN_EXERCISES (e.g. bodyweight only).
TOP_UP = {"upper": [("core", "isolation"), ("triceps", "isolation"), ("biceps", "isolation"), ("rear_delt", "isolation")],
          "legs": [("core", "isolation"), ("lunge", "accessory"), ("calves", "isolation")],
          "full_body": [("core", "isolation"), ("lunge", "accessory"), ("triceps", "isolation")]}
MIN_EXERCISES = 4

FALLBACK = {
    "v_pull": ["h_pull"], "h_pull": ["v_pull"], "knee_flexion": ["hinge"], "chest_iso": ["h_push"],
    "lateral_raise": ["v_push"], "rear_delt": ["h_pull"], "biceps": ["h_pull"], "triceps": ["h_push"],
    "lunge": ["squat"], "calves": [], "core": [],
}

# goal -> role -> (sets, rep_min, rep_max)
SCHEME = {
    "strength": {"main": (4, 4, 6), "accessory": (3, 6, 10), "isolation": (2, 10, 15)},
    "hypertrophy": {"main": (3, 6, 10), "accessory": (3, 8, 12), "isolation": (3, 10, 15)},
    "general": {"main": (3, 8, 12), "accessory": (2, 10, 15), "isolation": (2, 12, 15)},
}
BLOCK_RPE = {1: 7.0, 2: 7.5, 3: 8.0, 4: 6.0}
DELOAD_SET_FACTOR = 0.6
DELOAD_LOAD_PCT = 90.0
LOAD_STEP_PCT = 2.5


def pick_days(available: list[str], n: int) -> list[str]:
    """Choose n of the available weekdays, spread out as evenly as possible."""
    avail = sorted(set(available), key=WEEKDAYS.index)
    n = min(n, len(avail), MAX_TRAINING_DAYS)
    if n <= 0:
        return []
    best, best_key = None, None
    for combo in itertools.combinations(avail, n):
        idx = [WEEKDAYS.index(d) for d in combo]
        gaps = [(idx[(i + 1) % n] - idx[i]) % 7 or 7 for i in range(n)]
        key = (min(gaps), -max(gaps), -sum(1 for g in gaps if g == 1))
        if best_key is None or key > best_key:
            best, best_key = list(combo), key
    return best


def _avoid_back_to_back_legs(days: list[str], default: list[str]) -> list[str]:
    """Full-body sessions on consecutive days would train legs two days running.
    Swap in an upper/lower pair where days touch, keeping as much full-body work as possible."""
    idx = [WEEKDAYS.index(d) for d in days]
    leggy = {"FB_A", "FB_B", "LOWER_A"}

    def cost(keys: tuple[str, ...]) -> tuple:
        b2b = sum(1 for i in range(len(idx) - 1)
                  if idx[i + 1] - idx[i] == 1 and keys[i] in leggy and keys[i + 1] in leggy)
        has_legs = any(k in leggy for k in keys)
        has_upper = any(k != "LOWER_A" for k in keys)
        changed = sum(a != b for a, b in zip(keys, default))
        return (b2b, not has_legs, not has_upper, changed)

    options = ["FB_A", "FB_B", "UPPER_A", "LOWER_A"]
    return list(min(itertools.product(options, repeat=len(days)), key=cost))


def _choose(pattern: str, role: str, equipment: set[str], level: str, goal: str, avoid: set[str]) -> Exercise | None:
    lvl = LEVELS[level]
    for pat in [pattern, *FALLBACK.get(pattern, [])]:
        options = [e for e in load_exercises() if e.pattern == pat and e.available_with(equipment)
                   and LEVELS[e.level] <= lvl and e.name not in avoid]
        if not options:
            continue

        def score(e: Exercise) -> tuple:
            loaded = e.loaded
            free_weight = any(x in e.equipment for x in ("barbell", "dumbbell", "kettlebell"))
            return (
                loaded if role != "isolation" else 0,          # prefer progressable loads for compounds
                (goal == "strength" and "barbell" in e.equipment),
                LEVELS[e.level] if role == "main" else -LEVELS[e.level],
                free_weight,
            )

        return max(options, key=score)
    return None


def _prescribe(e: Exercise, role: str, goal: str, level: str) -> Prescription:
    sets, rmin, rmax = SCHEME[goal][role]
    if level == "beginner":
        sets = min(sets, 3)
    if not e.loaded:  # bodyweight/band: progress with reps
        rmin, rmax = max(rmin, 8), max(rmax, 15)
    unit = "reps"
    if e.pattern == "core":
        rmin, rmax = 8, 15
    if e.name in TIMED:
        rmin, rmax, unit = 20, 45, "s"
    return Prescription(exercise=e.name, pattern=e.pattern, equipment=list(e.equipment), sets=sets,
                        rep_min=rmin, rep_max=rmax, rpe=7.0, load_pct=100.0, lower_body=e.lower_body,
                        increment_kg=e.increment_kg, unit=unit)


def build_session(key: str, day: str, profile: Profile, variant_avoid: set[str]) -> Session:
    name, focus, slots = TEMPLATES[key]
    equipment = set(profile.equipment)
    max_ex = max(3, min(6, (profile.session_minutes - 10) // 8))
    if profile.level == "beginner":
        max_ex = min(max_ex, 5)
    chosen: list[Prescription] = []
    used: set[str] = set()
    for pattern, role in slots:
        if len(chosen) >= max_ex:
            break
        e = _choose(pattern, role, equipment, profile.level, profile.training_goal, used | variant_avoid)
        repeat = _choose(pattern, role, equipment, profile.level, profile.training_goal, used)
        # Variety between sessions is nice, but not at the cost of a progressable (loaded) lift.
        if e is None or (role != "isolation" and repeat is not None and repeat.loaded and not e.loaded):
            e = repeat
        if e is None:
            continue
        used.add(e.name)
        chosen.append(_prescribe(e, role, profile.training_goal, profile.level))
    for pattern, role in TOP_UP[focus[0]]:
        if len(chosen) >= min(MIN_EXERCISES, max_ex):
            break
        e = _choose(pattern, role, equipment, profile.level, profile.training_goal, used)
        if e is not None and not (e.lower_body and "upper" in focus):
            used.add(e.name)
            chosen.append(_prescribe(e, role, profile.training_goal, profile.level))
    return Session(day=day, name=name, focus=focus, exercises=chosen)


def generate_plan(profile: Profile, start: date | None = None, n_weeks: int = 8) -> TrainingPlan:
    notes: list[str] = []
    start = start or date.today()
    start = start - timedelta(days=start.weekday())  # plans start on a Monday
    wanted = max(1, profile.days_per_week)
    days = pick_days(profile.available_days, wanted)
    if not days:
        raise ValueError("No available training days given")
    if len(days) < wanted:
        notes.append(f"Planned {len(days)} days (asked for {wanted}): limited by your available days "
                     f"and at least one full rest day per week.")
    split_name, keys = SPLITS[len(days)]
    if len(days) in (2, 3):
        keys = _avoid_back_to_back_legs(days, keys)
        if any(k.startswith(("UPPER", "LOWER")) for k in keys):
            split_name = "Full body + upper/lower (your days are back to back)"

    base: list[Session] = []
    seen_by_key: dict[str, set[str]] = {}
    for day, key in zip(days, keys):
        # Repeated templates (A/B/A) keep the same exercises so progress is trackable.
        if key in seen_by_key:
            prev = next(s for s in base if s.name == TEMPLATES[key][0])
            base.append(prev.model_copy(update={"day": day}, deep=True))
            continue
        avoid = {p.exercise for s in base for p in s.exercises if p.pattern != "core"}
        sess = build_session(key, day, profile, avoid)
        seen_by_key[key] = {p.exercise for p in sess.exercises}
        base.append(sess)

    weeks: list[Week] = []
    for w in range(1, n_weeks + 1):
        block, bw = divmod(w - 1, 4)
        bw += 1
        deload = bw == 4
        sessions = []
        for s in base:
            ex = []
            for p in s.exercises:
                sets = max(1, round(p.sets * DELOAD_SET_FACTOR)) if deload else p.sets
                load = DELOAD_LOAD_PCT if deload else 100 + LOAD_STEP_PCT * (bw - 1 + block)
                rpe = BLOCK_RPE[bw] + (0.5 if profile.training_goal == "strength" and not deload else 0)
                ex.append(p.model_copy(update={"sets": sets, "load_pct": load, "rpe": rpe}))
            sessions.append(s.model_copy(update={"exercises": ex}))
        weeks.append(Week(index=w, deload=deload, sessions=sessions))

    if profile.level == "beginner":
        notes.append("Start each exercise with a weight you could lift for 2-3 more reps than prescribed.")
    notes.append("Week 4 of every block is a deload: fewer sets and lighter loads to recover.")
    return TrainingPlan(goal=profile.training_goal, level=profile.level, equipment=sorted(set(profile.equipment)),
                        available_days=list(profile.available_days), days_per_week=profile.days_per_week,
                        split=split_name, start=start, weeks=weeks, notes=notes)
