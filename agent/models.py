"""Pydantic schemas shared across the agent."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

Goal = Literal["cut", "maintain", "bulk"]
Sex = Literal["male", "female"]
Level = Literal["beginner", "intermediate", "advanced"]
TrainingGoal = Literal["strength", "hypertrophy", "general"]
Weekday = Literal["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
WEEKDAYS: list[str] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

ALLERGENS = ["peanut", "tree_nut", "milk", "egg", "soy", "wheat", "fish", "shellfish", "sesame"]
DIETS = ["none", "vegetarian", "vegan", "pescatarian", "no_pork", "no_beef", "halal"]


class Macros(BaseModel):
    kcal: float = 0
    protein_g: float = 0
    carbs_g: float = 0
    fat_g: float = 0

    def __add__(self, other: "Macros") -> "Macros":
        return Macros(
            kcal=self.kcal + other.kcal,
            protein_g=self.protein_g + other.protein_g,
            carbs_g=self.carbs_g + other.carbs_g,
            fat_g=self.fat_g + other.fat_g,
        )

    def scale(self, k: float) -> "Macros":
        return Macros(
            kcal=self.kcal * k,
            protein_g=self.protein_g * k,
            carbs_g=self.carbs_g * k,
            fat_g=self.fat_g * k,
        )

    def rounded(self) -> "Macros":
        return Macros(
            kcal=round(self.kcal),
            protein_g=round(self.protein_g, 1),
            carbs_g=round(self.carbs_g, 1),
            fat_g=round(self.fat_g, 1),
        )


class Profile(BaseModel):
    name: str = "User"
    sex: Sex = "male"
    age: int = 25
    height_cm: float = 172
    weight_kg: float = 70
    activity: Literal["sedentary", "light", "active"] = "light"
    goal: Goal = "maintain"
    # Training
    training_goal: TrainingGoal = "hypertrophy"
    level: Level = "beginner"
    equipment: list[str] = Field(default_factory=lambda: ["bodyweight"])
    available_days: list[Weekday] = Field(default_factory=lambda: ["Mon", "Wed", "Fri"])
    days_per_week: int = 3
    session_minutes: int = 60
    # Food
    allergies: list[str] = Field(default_factory=list)
    diet: str = "none"
    dislikes: list[str] = Field(default_factory=list)
    weekly_food_budget_sgd: float = 80.0
    hawker_meals_per_week: int = 4


class FoodEntry(BaseModel):
    id: str
    day: date
    meal: str = "meal"
    description: str
    source: Literal["database", "hpb_live", "label", "barcode", "model_guess", "manual"] = "database"  # model_guess: old logs only
    db_id: str | None = None
    recognised_as: str | None = None
    portion: str | None = None
    quantity: float = 1
    addons: list[str] = Field(default_factory=list)
    macros: Macros
    kcal_low: float = 0
    kcal_high: float = 0
    allergen_warnings: list[str] = Field(default_factory=list)
    macros_missing: list[str] = Field(default_factory=list)  # e.g. ["fat_g"]: the label didn't list it (not 0 g)


class SetLog(BaseModel):
    day: date
    exercise: str
    weight_kg: float
    reps: int
    rpe: float | None = None
    note: str = ""


class Prescription(BaseModel):
    exercise: str
    pattern: str
    equipment: list[str]
    sets: int
    rep_min: int
    rep_max: int
    rpe: float
    load_pct: float = 100.0  # working load relative to the block's week-1 load
    lower_body: bool = False
    increment_kg: float = 2.5
    unit: str = "reps"  # reps | s (timed holds such as the plank: rep_min/rep_max are seconds)

    @property
    def target(self) -> str:
        return f"{self.sets} x {self.rep_min}-{self.rep_max}{' s' if self.unit == 's' else ''}"


class Session(BaseModel):
    day: Weekday
    name: str
    focus: list[str]  # e.g. ["legs"], ["upper"], ["full_body"]
    exercises: list[Prescription]

    @property
    def is_leg_day(self) -> bool:
        return "legs" in self.focus or "full_body" in self.focus

    @property
    def total_sets(self) -> int:
        return sum(p.sets for p in self.exercises)


class Week(BaseModel):
    index: int
    deload: bool = False
    sessions: list[Session]

    @property
    def total_sets(self) -> int:
        return sum(s.total_sets for s in self.sessions)

    def session_on(self, day: str) -> Session | None:
        return next((s for s in self.sessions if s.day == day), None)


class TrainingPlan(BaseModel):
    goal: str
    level: str
    equipment: list[str]
    available_days: list[str]
    days_per_week: int
    split: str
    start: date
    weeks: list[Week]
    notes: list[str] = Field(default_factory=list)

    def week_for(self, d: date) -> Week | None:
        if d < self.start:
            return None
        idx = (d - self.start).days // 7
        return self.weeks[idx] if idx < len(self.weeks) else None

    def session_for(self, d: date) -> Session | None:
        wk = self.week_for(d)
        return wk.session_on(WEEKDAYS[d.weekday()]) if wk else None


class Correction(BaseModel):
    """Something the user told us about their own meals; reused next time."""

    usual_portion: str | None = None
    usual_quantity: float | None = None
    usual_addons: list[str] | None = None
    portion_history: list[str] = Field(default_factory=list)
    kcal_factor: float = 1.0  # learned personal scale vs database value
    n_factor_updates: int = 0


class Memory(BaseModel):
    dish_corrections: dict[str, Correction] = Field(default_factory=dict)  # by db_id
    name_aliases: dict[str, str] = Field(default_factory=dict)  # recognised name -> db_id
    packaged: dict[str, dict] = Field(default_factory=dict)  # barcode/name -> label facts
