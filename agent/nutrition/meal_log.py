"""Daily and weekly intake vs. the user's (training-linked) targets."""

from __future__ import annotations

from datetime import date, timedelta

from pydantic import BaseModel

from ..models import FoodEntry, Macros, Profile, TrainingPlan
from ..targets import DayTargets, targets_for


class DaySummary(BaseModel):
    day: date
    targets: DayTargets
    eaten: Macros
    kcal_low: float
    kcal_high: float
    entries: list[FoodEntry]

    @property
    def kcal_left(self) -> float:
        return self.targets.kcal - self.eaten.kcal

    @property
    def protein_left(self) -> float:
        return self.targets.protein_g - self.eaten.protein_g


def day_summary(log: list[FoodEntry], profile: Profile, d: date, plan: TrainingPlan | None = None) -> DaySummary:
    entries = [e for e in log if e.day == d]
    eaten = Macros()
    for e in entries:
        eaten = eaten + e.macros
    return DaySummary(
        day=d, targets=targets_for(profile, d, plan), eaten=eaten.rounded(),
        kcal_low=sum(e.kcal_low for e in entries), kcal_high=sum(e.kcal_high for e in entries), entries=entries,
    )


def week_summary(log: list[FoodEntry], profile: Profile, end: date, plan: TrainingPlan | None = None) -> dict:
    days = [day_summary(log, profile, end - timedelta(days=i), plan) for i in range(6, -1, -1)]
    logged = [d for d in days if d.entries]
    n = max(len(logged), 1)
    avg_kcal = sum(d.eaten.kcal for d in logged) / n
    avg_target = sum(d.targets.kcal for d in logged) / n if logged else 0
    avg_protein = sum(d.eaten.protein_g for d in logged) / n
    avg_p_target = sum(d.targets.protein_g for d in logged) / n if logged else 0
    within = sum(1 for d in logged if abs(d.kcal_left) <= 0.1 * d.targets.kcal)
    protein_hit = sum(1 for d in logged if d.eaten.protein_g >= 0.9 * d.targets.protein_g)
    return {
        "days": days,
        "days_logged": len(logged),
        "avg_kcal": round(avg_kcal),
        "avg_kcal_target": round(avg_target),
        "avg_protein_g": round(avg_protein),
        "avg_protein_target_g": round(avg_p_target),
        "days_within_10pct_kcal": within,
        "days_protein_hit": protein_hit,
    }
