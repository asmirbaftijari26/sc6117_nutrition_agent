import os

os.environ["NUTRITION_AGENT_HPB_LIVE"] = "0"  # tests never touch the network

import pytest

from agent.models import Profile
from agent.storage import UserStore


@pytest.fixture
def store(tmp_path):
    s = UserStore("test", root=tmp_path)
    s.state.profile = Profile(sex="male", age=30, height_cm=175, weight_kg=75, goal="maintain",
                              equipment=["dumbbell", "bench"], available_days=["Mon", "Wed", "Fri"], days_per_week=3)
    s.save()
    return s
