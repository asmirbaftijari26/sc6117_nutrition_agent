"""Per-user JSON store: profile, logs, plan and memory of corrections."""

from __future__ import annotations

import json
import re
import uuid
from datetime import date
from pathlib import Path

from pydantic import BaseModel, Field

from . import config
from .models import FoodEntry, Memory, Profile, SetLog, TrainingPlan


class UserState(BaseModel):
    user_id: str
    profile: Profile = Field(default_factory=Profile)
    food_log: list[FoodEntry] = Field(default_factory=list)
    training_log: list[SetLog] = Field(default_factory=list)
    plan: TrainingPlan | None = None
    memory: Memory = Field(default_factory=Memory)


class UserStore:
    def __init__(self, user_id: str, root: Path | None = None):
        if not re.fullmatch(r"[A-Za-z0-9_\-]{1,64}", user_id):
            raise ValueError("user_id may only contain letters, digits, '_' and '-'")
        self.root = Path(root or config.USERS_DIR)
        self.path = self.root / f"{user_id}.json"
        if self.path.exists():
            self.state = UserState.model_validate_json(self.path.read_text(encoding="utf-8"))
        else:
            self.state = UserState(user_id=user_id)

    # -- persistence ------------------------------------------------------
    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(self.state.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self.path)

    # -- convenience ------------------------------------------------------
    @property
    def profile(self) -> Profile:
        return self.state.profile

    @property
    def memory(self) -> Memory:
        return self.state.memory

    def add_food(self, entry: FoodEntry) -> FoodEntry:
        self.state.food_log.append(entry)
        self.save()
        return entry

    def remove_food(self, entry_id: str) -> bool:
        before = len(self.state.food_log)
        self.state.food_log = [e for e in self.state.food_log if e.id != entry_id]
        self.save()
        return len(self.state.food_log) < before

    def food_on(self, d: date) -> list[FoodEntry]:
        return [e for e in self.state.food_log if e.day == d]

    def add_sets(self, sets: list[SetLog]) -> None:
        self.state.training_log.extend(sets)
        self.save()


def new_id() -> str:
    return uuid.uuid4().hex[:10]


def dump(obj) -> str:
    """JSON for tool results (handles pydantic models and dates)."""

    def default(o):
        if isinstance(o, BaseModel):
            return o.model_dump(mode="json")
        if isinstance(o, date):
            return o.isoformat()
        raise TypeError(type(o))

    return json.dumps(obj, default=default, ensure_ascii=False)
