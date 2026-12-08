"""Progressive overload from the training log, plus missed-session / stall handling.

Double progression: stay at a weight until every working set reaches the top of
the rep range, then add the smallest increment (never more than 10 %).
Stall: three sessions in a row without a better estimated 1RM -> reduce 10 %.
Missed time: >= 7 days off -> resume at 90 %; >= 14 days -> 80 %.
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, timedelta

from pydantic import BaseModel

from ..models import WEEKDAYS, Prescription, SetLog, TrainingPlan
from ..safety import mentions_pain

MAX_LOAD_JUMP = 0.10
STALL_SESSIONS = 3
STALL_RESET = 0.90


class Recommendation(BaseModel):
    exercise: str
    action: str  # start | increase | repeat | deload | hold | add_reps
    next_weight_kg: float | None
    target_reps: str
    reason: str


def e1rm(weight: float, reps: int) -> float:
    return weight * (1 + reps / 30) if reps > 0 else 0.0


def _round_to(x: float, step: float = 0.5) -> float:
    return round(round(x / step) * step, 2)


def sessions_for(exercise: str, log: list[SetLog]) -> list[tuple[date, list[SetLog]]]:
    by_day: dict[date, list[SetLog]] = defaultdict(list)
    for s in log:
        if s.exercise.lower() == exercise.lower():
            by_day[s.day].append(s)
    return sorted(by_day.items())


def recommend(p: Prescription, log: list[SetLog], gap_factor: float = 1.0) -> Recommendation:
    hist = sessions_for(p.exercise, log)
    reps = p.target
    if not hist:
        if p.increment_kg <= 0:  # bodyweight / band: nothing to pick, progress with reps
            what = "hold as long as you can with good form" if p.unit == "s" else "do as many good reps as you can"
            return Recommendation(exercise=p.exercise, action="start", next_weight_kg=None, target_reps=reps,
                                  reason=f"First time: {what}, stopping 2-3 short of failure (RPE ~7).")
        return Recommendation(exercise=p.exercise, action="start", next_weight_kg=None, target_reps=reps,
                              reason="No history yet: pick a weight you could lift for 2-3 more reps (RPE ~7).")
    last_day, last_sets = hist[-1]
    if any(mentions_pain(s.note) for s in last_sets):
        w = max(s.weight_kg for s in last_sets)
        return Recommendation(exercise=p.exercise, action="hold", next_weight_kg=w, target_reps=reps,
                              reason="You noted pain last time. No increase - please get it checked by a "
                                     "doctor or physiotherapist before loading this movement again.")
    work = max(s.weight_kg for s in last_sets)
    top_sets = [s for s in last_sets if s.weight_kg == work]

    if work <= 0 or p.increment_kg <= 0:  # bodyweight / band
        if all(s.reps >= p.rep_max for s in top_sets) and len(top_sets) >= p.sets:
            return Recommendation(exercise=p.exercise, action="add_reps", next_weight_kg=work or None, target_reps=reps,
                                  reason="All sets at the top of the range: use a harder variation or add load.")
        return Recommendation(exercise=p.exercise, action="repeat", next_weight_kg=work or None, target_reps=reps,
                              reason=("Hold 5-10 s longer per set" if p.unit == "s" else "Add a rep or two per set")
                              + " until you reach the top of the range.")

    # Stall: best e1RM of each of the last N sessions never beat the session before it.
    bests = [max(e1rm(s.weight_kg, s.reps) for s in sets) for _, sets in hist]
    if len(bests) > STALL_SESSIONS:
        recent = bests[-STALL_SESSIONS:]
        if max(recent) <= bests[-STALL_SESSIONS - 1] + 1e-6:
            w = _round_to(work * STALL_RESET * gap_factor)
            return Recommendation(exercise=p.exercise, action="deload", next_weight_kg=w, target_reps=reps,
                                  reason=f"No progress in {STALL_SESSIONS} sessions: drop to {w} kg and build back up.")

    if all(s.reps >= p.rep_max for s in top_sets) and len(top_sets) >= p.sets:
        # Round the step *down* to plates you can load (0.5 kg), so it never exceeds 10 %.
        step = math.floor(min(p.increment_kg, work * MAX_LOAD_JUMP) / 0.5) * 0.5
        if step <= 0:
            return Recommendation(exercise=p.exercise, action="add_reps", next_weight_kg=_round_to(work * gap_factor),
                                  target_reps=reps, reason="The next weight up would be a >10 % jump: add reps or "
                                  "slow the tempo first.")
        w = _round_to((work + step) * gap_factor)
        return Recommendation(exercise=p.exercise, action="increase", next_weight_kg=w, target_reps=reps,
                              reason=f"Hit {p.rep_max} reps on every set: add {step:g} kg.")
    w = _round_to(work * gap_factor)
    why = "Stay at this weight and add reps until every set reaches the top of the range."
    if gap_factor < 1:
        why = f"After time off, resume at {gap_factor:.0%} of your last weight."
    return Recommendation(exercise=p.exercise, action="repeat", next_weight_kg=w, target_reps=reps, reason=why)


def gap_factor(log: list[SetLog], today: date) -> tuple[float, str | None]:
    if not log:
        return 1.0, None
    days_off = (today - max(s.day for s in log)).days
    if days_off >= 14:
        return 0.8, f"{days_off} days since your last session: loads reset to 80 % this week."
    if days_off >= 7:
        return 0.9, f"{days_off} days since your last session: loads reset to 90 % this week."
    return 1.0, None


def next_session(plan: TrainingPlan, log: list[SetLog], today: date) -> dict:
    """The next planned session on/after today, with a weight for every exercise."""
    for i in range(14):
        d = today + timedelta(days=i)
        s = plan.session_for(d)
        if s:
            factor, note = gap_factor(log, today)
            week = plan.week_for(d)
            recs = [recommend(p, log, factor) for p in s.exercises]
            if week and week.deload:
                for r in recs:
                    if r.next_weight_kg:
                        r.next_weight_kg = _round_to(r.next_weight_kg * 0.9)
                        r.reason += " Deload week: 90 % load, fewer sets."
            return {"date": d, "session": s, "deload": bool(week and week.deload), "note": note,
                    "recommendations": recs}
    return {"date": None, "session": None, "note": "No sessions planned in the next two weeks.", "recommendations": []}


def missed_sessions(plan: TrainingPlan, log: list[SetLog], today: date) -> list[date]:
    logged_days = {s.day for s in log}
    out = []
    d = plan.start
    while d < today:
        if plan.session_for(d) and d not in logged_days:
            out.append(d)
        d += timedelta(days=1)
    return out


def reschedule_missed(plan: TrainingPlan, missed: date, today: date) -> str:
    """Move a missed session to a free available day later this week - never double up,
    never remove the last rest day, never put two leg days back to back. Otherwise skip it."""
    week = plan.week_for(missed)
    if week is None:
        return "That date is outside the plan."
    sess = week.session_on(WEEKDAYS[missed.weekday()])
    if sess is None:
        return "No session was planned that day."
    week_start = plan.start + timedelta(days=7 * (week.index - 1))
    used = {s.day for s in week.sessions}
    for i in range(7):
        d = week_start + timedelta(days=i)
        day = WEEKDAYS[d.weekday()]
        if d < max(today, missed + timedelta(days=1)) or day in used or day not in plan.available_days:
            continue
        if len(used) >= 6:
            break
        neighbours = [week.session_on(WEEKDAYS[(d + timedelta(days=k)).weekday()]) for k in (-1, 1)
                      if week_start <= d + timedelta(days=k) < week_start + timedelta(days=7)]
        if sess.is_leg_day and any(n and n.is_leg_day and n is not sess for n in neighbours):
            continue
        sess.day = day  # type: ignore[assignment]
        week.sessions.sort(key=lambda s: WEEKDAYS.index(s.day))
        return f"Moved '{sess.name}' to {day} {d.isoformat()}."
    week.sessions.remove(sess)
    return (f"No free day left this week for '{sess.name}' without losing a rest day - skipped it. "
            "Don't try to make it up by doubling sessions; carry on with the plan.")
