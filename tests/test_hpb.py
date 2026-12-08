"""HPB SG FoodID client, mapping, sync and live fallback - against a fake HPB (no network)."""

import csv
import json
import shutil
import urllib.parse

import pytest

from agent import config
from agent.models import Memory
from agent.nutrition import food_db as food_db_mod
from agent.nutrition import hpb
from agent.nutrition.estimator import MealPipeline
from agent.nutrition.recognition import OfflineRecogniser

REAL_DATA = config.DATA_DIR

SEARCH = {
    "chicken rice": [
        {"crId": "F05100022", "name": "Claypot chicken rice", "isDeactivated": False},
        {"crId": "F05100133", "name": "Steamed chicken rice", "isDeactivated": False},
        {"crId": "F06010003", "name": "Vegetarian chicken rice", "isDeactivated": False},
        {"crId": "X0000001", "name": "Old chicken rice", "isDeactivated": True},
    ],
    "fish head curry": [{"crId": "F12000001", "name": "Fish head curry", "l2Category": "Fish dishes",
                         "isDeactivated": False}],
}
DETAILS = {
    "F05100133": {"crId": "F05100133", "name": "Steamed chicken rice", "defaultPortion": "1 plate(s) = 346g",
                  "defaultWeight": 346, "sourceOfData": "Lab Analysis", "yearOfData": 2025,
                  "calculatedFoodNutrients": {"energy": 475, "protein": 19.22, "carbohydrate": 70.67, "fat": 11.63}},
    "F06040099": {"crId": "F06040099", "name": "Chicken satay", "defaultPortion": "10 stick(s) = 250g",
                  "defaultWeight": 250, "sourceOfData": "Lab Analysis", "yearOfData": 2024,
                  "calculatedFoodNutrients": {"energy": 400, "protein": 40, "carbohydrate": 10, "fat": 22}},
    "F12000001": {"crId": "F12000001", "name": "Fish head curry", "defaultPortion": "1 bowl(s) = 500g",
                  "defaultWeight": 500, "sourceOfData": "Lab Analysis", "yearOfData": 2025,
                  "calculatedFoodNutrients": {"energy": 520, "protein": 45, "carbohydrate": 20, "fat": -1}},
}


class FakeHPB:
    def __init__(self):
        self.calls = []

    def __call__(self, url, timeout):
        self.calls.append(url)
        if "/details/" in url:
            return json.dumps(DETAILS[url.rsplit("/", 1)[1]]).encode()
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["searchText"][0]
        return json.dumps(SEARCH.get(q, [])).encode()


@pytest.fixture
def client(tmp_path):
    fake = FakeHPB()
    return hpb.HPBClient(cache_dir=tmp_path / "cache", min_interval=0, fetch=fake), fake


def test_trace_and_missing_values():
    assert hpb.nutrient(-1) == 0.0 and hpb.nutrient(None) is None and hpb.nutrient(5.5) == 5.5


@pytest.mark.parametrize("text,expected", [
    ("1 plate(s) = 346g", (1.0, "plate", 346.0)),
    ("10 stick(s) = 250g", (10.0, "stick", 250.0)),
    ("1 cup(s) = 250ml", (1.0, "cup", 250.0)),
    (None, (1.0, "serving", None)),
])
def test_parse_portion(text, expected):
    assert hpb.parse_portion(text) == expected


def test_search_filters_deactivated_and_caches(client):
    c, fake = client
    assert [i["crId"] for i in c.search("chicken rice")] == ["F05100022", "F05100133", "F06010003"]
    c.search("chicken rice")
    assert len(fake.calls) == 1 and c.network_calls == 1  # second call served from disk cache


def test_details_rejects_bad_ids(client):
    with pytest.raises(ValueError):
        client[0].details("../../etc")


def test_serving_values(client):
    v = hpb.serving_values(client[0].details("F05100133"))
    assert (v["kcal"], v["protein_g"], v["serving_g"]) == (475, 19.22, 346)
    assert "Lab Analysis" in v["source"]


def test_matching_prefers_the_right_dish(client):
    cands = hpb.best_matches(client[0], "Chicken rice (steamed)", ["hainanese chicken rice", "chicken rice"])
    assert cands[0][1]["crId"] == "F05100133" and cands[0][0] >= hpb.AUTO_OK
    scores = {i["name"]: s for s, i in cands}
    assert scores["Vegetarian chicken rice"] < scores["Steamed chicken rice"]


def _tmp_data(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    for f in ("food_db.csv", "addons.csv"):
        shutil.copy(REAL_DATA / f, d / f)
    return d


def test_sync_updates_reviewed_rows_only(client, tmp_path):
    data = _tmp_data(tmp_path)
    before = {r["id"]: r for r in csv.DictReader(open(data / "food_db.csv", encoding="utf-8"))}
    mapping = tmp_path / "mapping.csv"
    hpb.write_mapping([
        {"kind": "dish", "our_id": "chicken_rice_steamed", "our_name": "x", "factor": 1, "status": "ok", "score": 1,
         "hpb_crid": "F05100133", "hpb_name": "Steamed chicken rice", "candidates": "", "note": ""},
        {"kind": "dish", "our_id": "satay_chicken", "our_name": "x", "factor": 1, "status": "auto", "score": 0.9,
         "hpb_crid": "F06040099", "hpb_name": "Chicken satay", "candidates": "", "note": ""},
        {"kind": "addon", "our_id": "extra_rice", "our_name": "x", "factor": 0.5, "status": "ok", "score": 1,
         "hpb_crid": "F05100133", "hpb_name": "(test)", "candidates": "", "note": ""},
        {"kind": "dish", "our_id": "laksa", "our_name": "x", "factor": 1, "status": "review", "score": 0.6,
         "hpb_crid": "F05100133", "hpb_name": "wrong", "candidates": "", "note": ""},
    ], mapping)
    report = hpb.sync(client[0], mapping, data, log=lambda *_: None)
    assert len(report) == 3
    rows = {r["id"]: r for r in csv.DictReader(open(data / "food_db.csv", encoding="utf-8"))}
    assert float(rows["chicken_rice_steamed"]["kcal"]) == 475 and rows["chicken_rice_steamed"]["hpb_crid"] == "F05100133"
    assert float(rows["satay_chicken"]["kcal"]) == 40  # HPB's 10 sticks -> our per-stick unit
    assert rows["laksa"]["kcal"] == before["laksa"]["kcal"]  # 'review' rows are never touched
    addons = {r["id"]: r for r in csv.DictReader(open(data / "addons.csv", encoding="utf-8"))}
    assert float(addons["extra_rice"]["kcal"]) == pytest.approx(237.5)
    meta = json.loads((data / "hpb_meta.json").read_text())
    assert meta["pending_review"] == ["laksa"]
    assert "SG FoodID" in hpb.attribution(data)
    db = food_db_mod.load_db.__wrapped__(data)  # synced file still loads
    assert db.get("chicken_rice_steamed").hpb_crid == "F05100133"


def test_live_fallback_finds_missing_dish(client, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    db = food_db_mod.load_db.__wrapped__(REAL_DATA)  # private copy; don't touch the shared cache
    mem = Memory()
    p = MealPipeline(OfflineRecogniser(db), db=db, memory=mem, hpb=client[0])
    est = p.analyse(text="fish head curry")
    it = est.items[0]
    assert it.source == "hpb_live" and it.macros.kcal == 520 and "allergen" in " ".join(it.notes)
    assert (tmp_path / food_db_mod.LIVE_DISHES).exists()  # persisted for later sessions
    calls = len(client[1].calls)
    again = p.analyse(text="fish head curry")  # now resolved from memory, no new HPB call
    assert again.items[0].db_id == it.db_id and len(client[1].calls) == calls


def test_live_fallback_off_or_unmatched_uses_model_guess(client):
    p = MealPipeline(OfflineRecogniser(), hpb=client[0])
    assert p.analyse(text="pizza margherita").items[0].source == "model_guess"
    p = MealPipeline(OfflineRecogniser(), hpb=None)
    assert p.analyse(text="fish head curry").items[0].source == "model_guess"
