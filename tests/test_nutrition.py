from datetime import date

import pytest

from agent.models import Memory
from agent.nutrition.estimator import MealPipeline
from agent.nutrition.food_db import load_db
from agent.nutrition.recognition import (
    LabelFacts, OfflineRecogniser, Recognition, RecognisedItem, parse_label_text,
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


# --------------------------------------------------------------------------- packaged: front of pack, memory, checks
BISCOFF_LABEL = ("Cadbury Dairy Milk with Biscoff | per 100g: energy 540 kcal, protein 6g, carbohydrate 67g, fat 30g"
                 " | pack 170g")


def facts(**kw) -> LabelFacts:
    base = dict(product="Bar", nutrition_table_visible=True, panel_fully_legible=True, barcode=None,
                kcal_per_100=None, protein_per_100=None, carbs_per_100=None, fat_per_100=None, serving_size=None,
                servings_per_package=None, kcal_per_serving=None, protein_per_serving=None, carbs_per_serving=None,
                fat_per_serving=None, package_size=None, unit="g")
    return LabelFacts(**(base | kw))


class FrontOfPackRecogniser(OfflineRecogniser):
    """The model sees only the front of a chocolate bar: a product name and an energy badge, no panel."""

    def read_label(self, text, image):
        if text:
            return parse_label_text(text)
        return facts(product="Cadbury Dairy Milk Biscoff", nutrition_table_visible=False, panel_fully_legible=False,
                     kcal_per_100=133, package_size=170)

    def recognise(self, text, image):
        return Recognition(is_packaged=True, packaged_name="Cadbury Dairy Milk Biscoff", barcode=None, items=[], notes="")


def test_front_of_pack_asks_for_the_nutrition_table():
    p = MealPipeline(FrontOfPackRecogniser(), barcode_lookup=lambda b: None)
    est = p.analyse(label_image=b"front")
    it = est.items[0]
    assert it.label_facts is None and it.macros.kcal == 0 and it.questions[0].key == "label"
    assert "front of the pack" in it.notes[0]
    assert p.to_entries(p.finalize(est, {}), date(2027, 1, 1)) == []  # nothing logged from a badge


def test_packaged_product_is_remembered_by_name():
    mem = Memory()
    p = MealPipeline(FrontOfPackRecogniser(), memory=mem, barcode_lookup=lambda b: None)
    first = p.finalize(p.analyse(label_text=BISCOFF_LABEL), {0: {"amount": 170}})
    assert first.total.kcal == pytest.approx(918)
    # Next time: the front of the pack (label mode) or a meal photo is enough.
    for est in (p.analyse(label_image=b"front"), p.analyse(image=b"photo")):
        it = est.items[0]
        assert it.label_facts is not None and it.amount == 170 and "label you gave before" in it.notes[0]
        assert p.finalize(est, {}).total.kcal == pytest.approx(918)
        assert it.macros.protein_g == pytest.approx(10.2) and it.macros_missing == []


def test_label_energy_in_kj_is_converted_and_mismatch_is_flagged():
    p = pipe()
    it = p.analyse(label_text="Bar | per 100g: energy 2260 kcal, protein 6g, carbohydrate 67g, fat 30g").items[0]
    assert it.label_facts.kcal_per_100 == pytest.approx(540) and "kJ" in it.notes[0]
    it = pipe().analyse(label_text="Bar | per 100g: energy 300 kcal, protein 6g, carbohydrate 67g, fat 30g").items[0]
    assert it.label_facts.kcal_per_100 == 300 and "don't add up" in it.notes[0] and it.label_check


def test_macros_missing_from_the_label_are_unknown_not_zero():
    p = pipe()
    est = p.finalize(p.analyse(label_text="Juice | per 100ml: energy 45 kcal, protein 0.5g | pack 250ml"), {})
    [e] = p.to_entries(est, date(2027, 1, 1))
    assert e.macros.kcal == pytest.approx(112.5, abs=1) and e.macros_missing == ["carbs_g", "fat_g"]
    assert any("saved as unknown" in n for n in est.items[0].notes)


def test_old_cached_labels_without_the_panel_flag_still_load():
    raw = parse_label_text("Bar | per serving: energy 120 kcal, protein 2g, carbohydrate 20g, fat 3.5g | serving 25g")
    old = raw.model_dump(exclude={"nutrition_table_visible", "panel_fully_legible", "barcode", "servings_per_package"})
    p = pipe(memory=Memory(packaged={"8888888888888": old}))
    assert p.analyse(barcode="8888888888888").items[0].macros.kcal == 120


class LabelReader(OfflineRecogniser):
    """Returns a fixed reading of a label photo."""

    def __init__(self, reading: LabelFacts):
        super().__init__()
        self.reading = reading

    def read_label(self, text, image):
        return self.reading.model_copy()


# The real case: a sideways, half-folded table. The reader got only the barcode right.
GOOD_BAR = facts(product="Dairy Milk Biscoff", barcode="9300617310822", kcal_per_100=526, protein_per_100=7.6,
                 carbs_per_100=58, fat_per_100=29, serving_size=25, servings_per_package=6.8)


def test_unreadable_table_falls_back_to_the_barcode():
    unreadable = facts(product="Cadbury Dairy Milk Biscoff", nutrition_table_visible=False, panel_fully_legible=False,
                       barcode="9300617310822")
    p = MealPipeline(LabelReader(unreadable), barcode_lookup=lambda b: GOOD_BAR if b == "9300617310822" else None)
    it = p.analyse(label_image=b"back").items[0]
    assert it.source == "barcode" and "9300617310822" in it.notes[0] and not it.label_check
    assert it.label_facts.package_size == 170  # 6.8 servings x 25 g
    assert p.finalize(p.analyse(label_image=b"back"), {0: {"amount": 170}}).total.kcal == pytest.approx(894)


def test_doubtful_reading_must_be_checked_and_is_only_remembered_once_corrected():
    doubtful = facts(product="Cadbury Dairy Milk Biscoff", panel_fully_legible=False, kcal_per_100=132,
                     protein_per_100=3, carbs_per_100=20, fat_per_100=6, serving_size=30, package_size=200)
    mem = Memory()
    p = MealPipeline(LabelReader(doubtful), memory=mem, barcode_lookup=lambda b: None)
    est = p.analyse(label_image=b"back")
    assert est.items[0].label_check and "hard to read" in est.items[0].notes[0]
    assert mem.packaged == {}  # a doubtful reading is not remembered
    fixed = {"kcal_per_100": 526, "protein_per_100": 7.6, "carbs_per_100": 58, "fat_per_100": 29,
             "serving_size": 25, "package_size": 170}
    final = p.finalize(est, {0: {"facts": fixed, "amount": 170}})
    assert final.total.kcal == pytest.approx(894) and not final.items[0].label_check
    # the corrected label wins over the next doubtful reading of the same product
    again = p.analyse(label_image=b"back").items[0]
    assert again.label_facts.kcal_per_100 == 526 and "label you gave before" in again.notes[0]


def test_per_serving_and_per_100_columns_must_agree():
    p = MealPipeline(LabelReader(facts(kcal_per_100=526, kcal_per_serving=40, serving_size=25)),
                     barcode_lookup=lambda b: None)
    it = p.analyse(label_image=b"x").items[0]
    assert it.label_check and any("columns don't match" in n for n in it.notes)
