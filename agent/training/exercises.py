"""Exercise library (data/exercises.csv)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .. import config

LEVELS = {"beginner": 0, "intermediate": 1, "advanced": 2}
EQUIPMENT = ["bodyweight", "dumbbell", "barbell", "rack", "bench", "cable", "machine", "pullup_bar", "kettlebell", "band"]


@dataclass(frozen=True)
class Exercise:
    name: str
    pattern: str
    equipment: tuple[str, ...]
    level: str
    compound: bool
    lower_body: bool
    increment_kg: float
    muscles: tuple[str, ...]

    def available_with(self, equipment: set[str]) -> bool:
        return set(self.equipment) <= (equipment | {"bodyweight"})

    @property
    def loaded(self) -> bool:
        return self.increment_kg > 0


@lru_cache(maxsize=2)
def load_exercises(data_dir: Path | None = None) -> tuple[Exercise, ...]:
    data_dir = Path(data_dir or config.DATA_DIR)
    with open(data_dir / "exercises.csv", encoding="utf-8") as f:
        return tuple(
            Exercise(
                name=r["name"], pattern=r["pattern"], equipment=tuple(r["equipment"].split("|")),
                level=r["level"], compound=r["compound"] == "1", lower_body=r["lower_body"] == "1",
                increment_kg=float(r["increment_kg"]), muscles=tuple(r["muscles"].split("|")),
            )
            for r in csv.DictReader(f)
        )


def by_name(name: str) -> Exercise | None:
    return next((e for e in load_exercises() if e.name.lower() == name.lower()), None)
