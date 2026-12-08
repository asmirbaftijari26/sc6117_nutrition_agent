"""Daily calorie and protein targets, linked to the training plan.

* Baseline: Mifflin-St Jeor BMR x non-exercise activity factor.
* Training days add the estimated session cost (leg / full-body days cost more).
* Goal: cut -20 %, maintain 0 %, bulk +10 % - applied per day, so a cut
  always gives fewer calories than maintenance on the same kind of day.
* Protein: g/kg by goal (reference weight capped at BMI 27), +0.2 g/kg on leg days.
"""

from __future__ import annotations

from datetime import date, timedelta

from pydantic import BaseModel

from .models import WEEKDAYS, Profile, Session, TrainingPlan

NEAT = {"sedentary": 1.2, "light": 1.35, "active": 1.5}
GOAL_FACTOR = {"cut": 0.80, "maintain": 1.00, "bulk": 1.10}
PROTEIN_G_PER_KG = {"cut": 2.2, "maintain": 1.6, "bulk": 1.8}
LEG_DAY_PROTEIN_BONUS = 0.2  # g/kg
KCAL_PER_MIN = {"upper": 5.0, "legs": 6.5, "full_body": 6.0}
KCAL_FLOOR = {"male": 1500, "female": 1200}
FAT_SHARE = 0.25


class DayTargets(BaseModel):
    day: date
    day_type: str  # rest | training | leg_day
    session: str | None
    kcal: int
    protein_g: int
    carbs_g: int
    fat_g: int
    notes: list[str] = []


def bmr(p: Profile) -> float:
    s = 5 if p.sex == "male" else -161
    return 10 * p.weight_kg + 6.25 * p.height_cm - 5 * p.age + s


def session_kcal(session: Session | None, minutes: int) -> float:
    if session is None:
        return 0.0
    if "full_body" in session.focus:
        rate = KCAL_PER_MIN["full_body"]
    elif "legs" in session.focus:
        rate = KCAL_PER_MIN["legs"]
    else:
        rate = KCAL_PER_MIN["upper"]
    return rate * minutes


def targets_for(profile: Profile, d: date, plan: TrainingPlan | None = None) -> DayTargets:
    session = plan.session_for(d) if plan else None
    if plan is None and WEEKDAYS[d.weekday()] in profile.available_days[: profile.days_per_week]:
        # No plan yet: assume the user trains on their first N available days.
        session = Session(day=WEEKDAYS[d.weekday()], name="Training", focus=["full_body"], exercises=[])
    maintenance = bmr(profile) * NEAT[profile.activity] + session_kcal(session, profile.session_minutes)
    kcal = maintenance * GOAL_FACTOR[profile.goal]
    notes: list[str] = []
    floor = KCAL_FLOOR[profile.sex]
    if kcal < floor:
        kcal = floor
        notes.append(f"Target held at the {floor} kcal safety floor; talk to a dietitian before eating less.")

    leg_day = session is not None and session.is_leg_day
    # Protein per kg of a reference weight: actual weight, capped at BMI 27 so that targets for
    # heavier users aren't inflated by body fat.
    ref_weight = min(profile.weight_kg, 27 * (profile.height_cm / 100) ** 2)
    protein = ref_weight * (PROTEIN_G_PER_KG[profile.goal] + (LEG_DAY_PROTEIN_BONUS if leg_day else 0))
    fat = max(kcal * FAT_SHARE / 9, 0.6 * profile.weight_kg)
    carbs = max((kcal - protein * 4 - fat * 9) / 4, 0)
    day_type = "rest" if session is None else ("leg_day" if leg_day else "training")
    return DayTargets(
        day=d, day_type=day_type, session=session.name if session else None,
        kcal=round(kcal), protein_g=round(protein), carbs_g=round(carbs), fat_g=round(fat), notes=notes,
    )


def week_targets(profile: Profile, start: date, plan: TrainingPlan | None = None) -> list[DayTargets]:
    return [targets_for(profile, start + timedelta(days=i), plan) for i in range(7)]
