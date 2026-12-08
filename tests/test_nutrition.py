from datetime import date

import pytest

from agent.models import Memory
from agent.nutrition.estimator import MealPipeline
from agent.nutrition.food_db import load_db
from agent.nutrition.recognition import (
    OfflineRecogniser, Recognition, RecognisedItem, parse_label_text,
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


class UnknownDishRecogniser(OfflineRecogniser):
    def recognise(self, text, image):
        return Recognition(is_packaged=False, packaged_name=None, barcode=None, notes="", items=[RecognisedItem(
            name="durian pengat", db_id=None, components=[], cooking_method=None, portion="regular", quantity=1,
            visible_addons=[], confidence=0.9)])

    def model_only(self, text, image):
        raise AssertionError("the pipeline must not ask the model for calories")


def test_unknown_dish_asks_the_user_instead_of_guessing():
    p = MealPipeline(UnknownDishRecogniser())
    it = p.analyse(text="durian pengat").items[0]
    assert it.source == "unknown" and it.macros.kcal == 0 and [q.key for q in it.questions] == ["kcal"]
    assert p.to_entries(p.finalize(p.analyse(text="durian pengat"), {}), date(2027, 1, 1)) == []  # not logged at 0
    est = p.finalize(p.analyse(text="durian pengat"), {0: {"kcal": 380, "protein_g": 5}})
    [e] = p.to_entries(est, date(2027, 1, 1))
    assert e.source == "manual" and e.macros.kcal == 380 and e.macros.protein_g == 5


def test_detail_questions_for_another_dish_or_when_not_the_usual():
    mem = Memory()
    p = pipe(memory=mem)
    for _ in range(2):
        p.finalize(p.analyse(text="chicken rice"), {0: {"portion": "large", "addons": {"egg": True}}})
    it = p.analyse(text="chicken rice").items[0]
    assert [q.key for q in it.questions] == ["usual"]
    keys = [q.key for q in p.detail_questions(it)]
    assert keys[0] == "portion" and "addon:egg" in keys
    assert [q.key for q in p.detail_questions(it, "roti_prata_plain")][0] == "quantity"  # counted dish


def test_entries_for_log():
    p = pipe()
    est = p.finalize(p.analyse(text="kopi and kaya toast"), {})
    entries = p.to_entries(est, date(2027, 1, 1), "breakfast")
    assert len(entries) == 2 and all(e.kcal_low <= e.macros.kcal <= e.kcal_high for e in entries)


class BoxedMealRecogniser(OfflineRecogniser):
    """The model says 'packaged' for a canteen meal in a takeaway box."""

    def __init__(self, db_id):
        super().__init__()
        self.db_id = db_id

    def recognise(self, text, image):
        items = [RecognisedItem(name="nasi lemak", db_id=self.db_id, components=[], cooking_method=None,
                                portion="regular", quantity=1, visible_addons=[], confidence=0.8)] if self.db_id else []
        return Recognition(is_packaged=True, packaged_name="Meal from school canteen", barcode=None, items=items, notes="")


def test_cooked_meal_in_a_box_is_not_treated_as_packaged():
    est = MealPipeline(BoxedMealRecogniser("nasi_lemak")).analyse(text="from school canteen")
    assert est.items[0].source == "database" and est.items[0].questions  # dishes known: ask the dish questions


def test_packaged_without_known_dish_asks_for_label_unless_user_says_cooked():
    p = MealPipeline(BoxedMealRecogniser(None))
    assert p.analyse(text="x").items[0].questions[0].key == "label"
    est = p.analyse(text="x", not_packaged=True)
    assert est.items == [] and "describe" in est.notes[-1]
