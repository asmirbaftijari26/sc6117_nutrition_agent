from datetime import date

import pytest

from agent.models import Memory
from agent.nutrition.estimator import MealPipeline
from agent.nutrition.food_db import load_db
from agent.nutrition.recognition import (
    ModelOnlyEstimate, OfflineRecogniser, Recognition, RecognisedItem, parse_label_text,
)

db = load_db()


def pipe(**kw):
    return MealPipeline(OfflineRecogniser(), barcode_lookup=lambda b: None, **kw)


# --------------------------------------------------------------------------- database
@pytest.mark.parametrize("query,expected", [
    ("chicken rice", "chicken_rice_steamed"), ("ckt", "char_kway_teow"), ("cai png", "economy_rice_2v1m"),
    ("kopi o kosong", "kopi_o_kosong"), ("roti canai", "roti_prata_plain"), ("bak chor mee", "bak_chor_mee"),
])
def test_alias_lookup(query, expected):
    assert db.best(query).dish.id == expected


def test_db_macros_are_consistent():
    for d in db.dishes.values():
        m = d.macros
        atwater = 4 * m.protein_g + 4 * m.carbs_g + 9 * m.fat_g
        # HPB lab values use their own energy factors (fibre, sugar alcohols...), so allow more slack.
        tol = 0.20 if d.hpb_crid else 0.12
        assert abs(atwater - m.kcal) <= max(25, tol * m.kcal), d.id
        for a in d.addons:
            assert a in db.addons, f"{d.id} references unknown addon {a}"


def test_portion_and_addons():
    d = db.get("chicken_rice_steamed")
    base = db.compute(d).kcal
    assert db.compute(d, "large").kcal == pytest.approx(base * 1.3)
    assert db.compute(d, "regular", addons=["egg"]).kcal == pytest.approx(base + db.addons["egg"].macros.kcal)
    satay = db.get("satay_chicken")
    assert db.compute(satay, quantity=10).kcal == pytest.approx(10 * satay.macros.kcal)


# --------------------------------------------------------------------------- recognition
def test_offline_recognition():
    r = OfflineRecogniser().recognise("large chicken rice with egg and teh tarik less sugar", None)
    assert [(i.db_id, i.portion) for i in r.items] == [("chicken_rice_steamed", "large"), ("teh_tarik", "regular")]
    assert r.items[0].visible_addons == ["egg"] and r.items[1].visible_addons == ["less_sugar"]
    r = OfflineRecogniser().recognise("3 egg prata", None)
    assert r.items[0].db_id == "roti_prata_egg" and r.items[0].quantity == 3


def test_components_are_not_extra_dishes():
    r = OfflineRecogniser().recognise("nasi lemak with fried chicken wing, egg, ikan bilis and peanuts", None)
    assert [i.db_id for i in r.items] == ["nasi_lemak"]


def test_label_parsing():
    f = parse_label_text("Soy drink | per 100ml: energy 52 kcal, protein 2.6g, carbohydrate 6.8g, fat 1.6g | serving 250ml")
    assert (f.kcal_per_100, f.protein_per_100, f.carbs_per_100, f.fat_per_100) == (52, 2.6, 6.8, 1.6)
    assert f.serving_size == 250 and f.unit == "ml"
    f = parse_label_text("Noodles | per serving: energy 290 kcal, protein 6g, carbohydrate 38g, fat 13g | serving 65g")
    assert f.kcal_per_serving == 290 and f.kcal_per_100 is None


# --------------------------------------------------------------------------- pipeline
def test_pipeline_asks_portion_and_addon_questions():
    est = pipe().analyse(text="chicken rice")
    keys = [q.key for _, q in est.questions]
    assert keys[0] == "portion" and "addon:egg" in keys
    assert est.items[0].kcal_low < est.items[0].macros.kcal < est.items[0].kcal_high


def test_answers_change_the_estimate_and_narrow_uncertainty():
    p = pipe()
    est = p.analyse(text="chicken rice")
    draft_cv = est.items[0].cv
    final = p.finalize(est, {0: {"portion": "large", "addons": {"egg": True}}})
    expected = db.compute(db.get("chicken_rice_steamed"), "large", addons=["egg"]).kcal
    assert final.total.kcal == pytest.approx(expected, abs=1)
    assert final.items[0].cv < draft_cv


def test_allergen_warning():
    est = pipe(allergies=["shellfish"]).analyse(text="laksa")
    assert est.items[0].allergen_warnings


def test_usual_order_is_remembered():
    mem = Memory()
    p = pipe(memory=mem)
    for _ in range(2):
        p.finalize(p.analyse(text="chicken rice"), {0: {"portion": "large", "addons": {"egg": True}}})
    est = p.analyse(text="chicken rice")
    assert est.items[0].used_memory and est.items[0].portion == "large" and "egg" in est.items[0].addons
    assert [q.key for _, q in est.questions] == ["usual"]  # one quick confirmation instead of three questions


def test_kcal_correction_is_learned():
    mem = Memory()
    p = pipe(memory=mem)
    base = p.finalize(p.analyse(text="wanton mee"), {0: {"portion": "regular"}}).total.kcal
    p.correct_kcal("wanton_mee", base, base * 1.2)
    again = p.finalize(p.analyse(text="wanton mee"), {0: {"portion": "regular"}}).total.kcal
    assert again == pytest.approx(base * 1.2, rel=0.01)


def test_name_correction_is_remembered():
    mem = Memory()
    p = pipe(memory=mem)
    est = p.analyse(text="chicken rice")
    p.finalize(est, {0: {"db_id": "duck_rice", "portion": "regular"}})
    assert p.analyse(text="chicken rice").items[0].db_id == "duck_rice"


def test_packaged_food_uses_label_not_guess():
    p = pipe()
    est = p.analyse(text="a packet of soy milk")
    assert est.items[0].questions[0].key == "label" and est.total.kcal == 0
    est = p.analyse(label_text="Soy drink | per 100ml: energy 52 kcal, protein 2.6g, carbohydrate 6.8g, fat 1.6g | serving 250ml")
    final = p.finalize(est, {0: {"amount": 250}})
    assert final.total.kcal == pytest.approx(130) and final.items[0].source == "label"


def test_barcode_cache():
    mem = Memory()
    p = pipe(memory=mem)
    p.analyse(barcode="8888888888888", label_text="Bar | per serving: energy 120 kcal, protein 2g, carbohydrate 20g, fat 3.5g | serving 25g")
    est = p.analyse(barcode="8888888888888")  # second scan: no label needed
    assert est.items[0].source == "barcode" and est.items[0].macros.kcal == 120


class GuessingRecogniser(OfflineRecogniser):
    def recognise(self, text, image):
        return Recognition(is_packaged=False, packaged_name=None, barcode=None, notes="", items=[RecognisedItem(
            name="durian pengat", db_id=None, components=[], cooking_method=None, portion="regular", quantity=1,
            visible_addons=[], confidence=0.9)])

    def model_only(self, text, image):
        return ModelOnlyEstimate(dish="durian pengat", kcal=400, protein_g=4, carbs_g=50, fat_g=20)


def test_unknown_dish_falls_back_to_flagged_model_guess():
    p = MealPipeline(GuessingRecogniser())
    est = p.analyse(text="durian pengat")
    it = est.items[0]
    assert it.source == "model_guess" and it.macros.kcal == 400 and it.cv >= 0.4 and it.notes


def test_entries_for_log():
    p = pipe()
    est = p.finalize(p.analyse(text="kopi and kaya toast"), {})
    entries = p.to_entries(est, date(2027, 1, 1), "breakfast")
    assert len(entries) == 2 and all(e.kcal_low <= e.macros.kcal <= e.kcal_high for e in entries)
