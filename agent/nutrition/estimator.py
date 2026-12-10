"""The full meal pipeline.

1. The model recognises the dish and its parts (recognition.py) - no numbers.
2. The dish is looked up in the food database for kcal/macros per serving.
3. Portion is estimated from the photo, then confirmed with a quick question.
4. Packaged food is read from its label or barcode instead of being guessed.
5. The user's answers and corrections are remembered (Memory) so their usual
   meals get more accurate and need fewer questions over time.
"""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from collections import Counter
from datetime import date

from pydantic import BaseModel, Field

from ..models import FoodEntry, Macros, Memory
from ..storage import new_id
from .food_db import PORTION_FACTORS, FoodDB, load_db
from .recognition import LabelFacts, Recogniser

PORTION_CV_CONFIRMED = 0.08
PORTION_CV_GUESSED = 0.20
LABEL_CV = 0.10
MANUAL_CV = 0.10  # calories the user typed (stall sign, packaging, or their own estimate)
MAX_ADDON_QUESTIONS = 2
HPB_LIVE_MIN_SCORE = 0.75
HPB_LIVE_CV = 0.25
MACRO_FIELDS = ("protein_g", "carbs_g", "fat_g")
_NAME_STOPWORDS = {"with", "and", "the", "a", "an", "of", "in"}


class Question(BaseModel):
    key: str  # "portion" | "quantity" | "addon:<id>" | "amount"
    text: str
    options: list[str] = Field(default_factory=list)
    default: str | float | bool | None = None


class ItemEstimate(BaseModel):
    label: str
    recognised_as: str | None = None  # the model's own name for it (key for name corrections)
    source: str  # database | hpb_live | label | barcode | unknown (asks the user) | manual
    db_id: str | None = None
    portion: str = "regular"
    quantity: float = 1
    addons: list[str] = Field(default_factory=list)
    macros: Macros = Field(default_factory=Macros)
    cv: float = 0.25
    kcal_low: float = 0
    kcal_high: float = 0
    questions: list[Question] = Field(default_factory=list)
    used_memory: bool = False
    notes: list[str] = Field(default_factory=list)
    allergen_warnings: list[str] = Field(default_factory=list)
    label_facts: LabelFacts | None = None
    amount: float | None = None  # g/ml consumed for packaged food
    macros_missing: list[str] = Field(default_factory=list)  # e.g. ["fat_g"]: not known, not 0
    label_check: bool = False  # the label was hard to read or doesn't add up: the user should check it
    confirmed: bool = False


class MealEstimate(BaseModel):
    items: list[ItemEstimate]
    total: Macros = Field(default_factory=Macros)
    kcal_low: float = 0
    kcal_high: float = 0
    notes: list[str] = Field(default_factory=list)

    @property
    def questions(self) -> list[tuple[int, Question]]:
        return [(i, q) for i, it in enumerate(self.items) for q in it.questions]

    def summary(self) -> str:
        lines = []
        for it in self.items:
            m = it.macros
            lines.append(
                f"- {it.label}: ~{m.kcal:.0f} kcal (range {it.kcal_low:.0f}-{it.kcal_high:.0f}), "
                f"P {m.protein_g:.0f} g / C {m.carbs_g:.0f} g / F {m.fat_g:.0f} g  [{it.source}]"
            )
            lines += [f"    note: {n}" for n in it.notes]
            lines += [f"    WARNING: {w}" for w in it.allergen_warnings]
        t = self.total
        lines.append(
            f"Total: ~{t.kcal:.0f} kcal (range {self.kcal_low:.0f}-{self.kcal_high:.0f}), "
            f"P {t.protein_g:.0f} g / C {t.carbs_g:.0f} g / F {t.fat_g:.0f} g"
        )
        return "\n".join(lines)


def _range(kcal: float, cv: float) -> tuple[float, float]:
    """~68% interval (one standard deviation), never negative."""
    return max(0.0, round(kcal * (1 - cv))), round(kcal * (1 + cv))


class MealPipeline:
    def __init__(
        self,
        recogniser: Recogniser,
        db: FoodDB | None = None,
        memory: Memory | None = None,
        allergies: list[str] | None = None,
        barcode_lookup=None,
        hpb=None,
    ):
        """hpb: an HPBClient for looking up dishes missing from our table (None = off)."""
        self.rec = recogniser
        self.hpb = hpb
        self.db = db or load_db()
        self.memory = memory if memory is not None else Memory()
        self.allergies = set(allergies or [])
        self.barcode_lookup = barcode_lookup or lookup_open_food_facts

    # ------------------------------------------------------------------ analyse
    def analyse(
        self,
        text: str | None = None,
        image: bytes | None = None,
        label_text: str | None = None,
        label_image: bytes | None = None,
        barcode: str | None = None,
        not_packaged: bool = False,
    ) -> MealEstimate:
        """Return a draft estimate plus the clarifying questions to ask.
        not_packaged: the user said it is a cooked meal, so never ask for a label."""
        if label_text or label_image or barcode:
            return self._packaged(text, label_text, label_image, barcode)

        rec = self.rec.recognise(text, image)
        # A meal in a takeaway box can be mistaken for packaged food: if the model also named dishes that
        # are in our table, treat it as those dishes.
        known = any(r.db_id and self.db.get(r.db_id) for r in rec.items)
        if rec.is_packaged and not not_packaged and not known:
            if rec.barcode:
                return self._packaged(rec.packaged_name or text, None, None, rec.barcode)
            known_facts = self._facts_by_name(rec.packaged_name or text or "")
            if known_facts is not None:
                return self._label_estimate(known_facts, "label", text, [self._remembered_note(known_facts)])
            # Do not guess packaged food: ask for the label.
            item = ItemEstimate(
                label=rec.packaged_name or (text or "packaged food"),
                source="label",
                notes=["Packaged food: please photograph or type the nutrition label (or the barcode)."],
                questions=[Question(key="label", text="Can you send a photo of the nutrition label or the barcode?")],
            )
            return MealEstimate(items=[item], notes=["Waiting for the nutrition label."])

        items: list[ItemEstimate] = []
        for r in rec.items:
            db_id = self.memory.name_aliases.get(r.name.lower().strip()) or r.db_id
            dish = self.db.get(db_id) if db_id else None
            if dish is None:
                match = self.db.best(r.name)
                dish = match.dish if match else None
            live_note = None
            if dish is None and self.hpb is not None:
                dish, live_note = self._hpb_lookup(r.name)
            if dish is None:
                items.append(self._unknown(r.name))
                continue

            corr = self.memory.dish_corrections.get(dish.id)
            portion = r.portion
            quantity = r.quantity if dish.counted else 1
            addons = [a for a in r.visible_addons if a in dish.addons]
            used_memory = False
            if corr and corr.usual_portion and not dish.counted:
                portion, used_memory = corr.usual_portion, True
            if corr and corr.usual_quantity and dish.counted and r.quantity <= 1:
                quantity, used_memory = corr.usual_quantity, True
            if corr and corr.usual_addons is not None:
                addons = sorted(set(addons) | set(corr.usual_addons))
                used_memory = True

            it = ItemEstimate(label=dish.name, recognised_as=r.name, source="hpb_live" if live_note else "database",
                              db_id=dish.id, portion=portion, quantity=quantity, addons=addons, used_memory=used_memory)
            if live_note:
                it.notes.append(live_note)
            if r.confidence < 0.5:
                it.notes.append(f"Recognition confidence is low ({r.confidence:.0%}); please confirm it is {dish.name}.")
            it.questions = self._questions(dish, it, corr)
            self._compute(it, confirmed=False)
            items.append(it)
        notes = [rec.notes] if rec.notes else []
        if not items:
            notes.append("No dish recognised - describe the meal in words instead.")
        return self._total(MealEstimate(items=items, notes=notes))

    def _questions(self, dish, it: ItemEstimate, corr) -> list[Question]:
        qs: list[Question] = []
        settled = corr is not None and corr.usual_portion is not None and corr.usual_addons is not None
        if settled:
            return [Question(key="usual", text=f"Same as your usual {dish.name} ({self._describe(it)})?",
                             options=["yes", "no"], default="yes")]
        if dish.counted:
            qs.append(Question(key="quantity", text=f"How many ({dish.serving_desc} each)?", default=it.quantity))
        else:
            qs.append(Question(key="portion", text="Regular or large?", options=list(PORTION_FACTORS), default=it.portion))
        ranked = sorted(dish.addons, key=lambda a: (a not in it.addons, dish.addons.index(a)))
        for a in ranked[:MAX_ADDON_QUESTIONS]:
            addon = self.db.addons.get(a)
            if addon:
                qs.append(Question(key=f"addon:{a}", text=addon.question, options=["yes", "no"], default=a in it.addons))
        return qs

    def _describe(self, it: ItemEstimate) -> str:
        dish = self.db.get(it.db_id or "")
        parts = [f"x{it.quantity:g}" if dish and dish.counted else it.portion]
        parts += [self.db.addons[a].label.lower() for a in it.addons if a in self.db.addons]
        return ", ".join(parts)

    def _hpb_lookup(self, name: str):
        """Dish not in our table: search HPB SG FoodID, take a confident match, and keep it
        (in the table and in memory) so it resolves offline next time."""
        from .food_db import Dish, save_live_dish
        from .hpb import HPBError, best_matches, serving_values

        try:
            cands = best_matches(self.hpb, name, [])
            if not cands or cands[0][0] < HPB_LIVE_MIN_SCORE:
                return None, None
            score, item = cands[0]
            v = serving_values(self.hpb.details(item["crId"]))
        except (HPBError, ValueError, KeyError):
            return None, None
        dish = Dish(
            id=f"hpb_{item['crId'].lower()}", name=item["name"], aliases=[name.lower()],
            category=item.get("l2Category") or "hpb", unit="portion", serving_desc=v["portion_text"] or "1 serving",
            serving_g=v["serving_g"], macros=Macros(kcal=v["kcal"], protein_g=v["protein_g"], carbs_g=v["carbs_g"],
                                                    fat_g=v["fat_g"]),
            allergens=[], contains=[], addons=[], cv=HPB_LIVE_CV, price_sgd=0.0, source=v["source"],
            hpb_crid=item["crId"], hpb_description=v.get("description", ""),
        )
        if self.db.get(dish.id) is None:
            self.db.add(dish)
            save_live_dish(dish)
        self.remember_name(name, dish.id)
        note = (f"Not in our table - matched to HPB SG FoodID '{item['name']}' ({v['portion_text']}, "
                f"match {score:.0%}). No allergen information for this dish: check with the stall if you have allergies.")
        return dish, note

    def _unknown(self, name: str) -> ItemEstimate:
        """Not in our table and not found on HPB: ask the user for the calories instead of letting
        the model guess (a guessed number can be far off and still sound confident)."""
        return ItemEstimate(
            label=name, source="unknown", cv=MANUAL_CV,
            notes=["Not in our food table or HPB's database, so there is no reliable number. Enter the calories "
                   "(from the stall's sign or the packaging), or pick the closest dish instead."],
            questions=[Question(key="kcal", text=f"How many calories was the {name}?")])

    def detail_questions(self, it: ItemEstimate, db_id: str | None = None) -> list[Question]:
        """Portion / quantity / add-on questions for a dish, skipping the 'same as usual?' shortcut
        (for when the user says it was different, or picked another dish)."""
        dish = self.db.get(db_id or it.db_id)
        tmp = it.model_copy(update={"db_id": dish.id, "addons": [a for a in it.addons if a in dish.addons]})
        return self._questions(dish, tmp, None)

    # ------------------------------------------------------------------ packaged
    def _packaged(self, text, label_text, label_image, barcode) -> MealEstimate:
        facts: LabelFacts | None = None
        source = "label"
        if barcode:
            facts = self._facts_from_cache(barcode) or self.barcode_lookup(barcode)
            source = "barcode"
        if facts is None and (label_text or label_image):
            facts = self.rec.read_label(label_text, label_image)
            source = "label"
        if facts is None:
            it = ItemEstimate(label=text or f"barcode {barcode}", source="barcode",
                              notes=["Barcode not found - please photograph the nutrition label."],
                              questions=[Question(key="label", text="Can you send the nutrition label?")])
            return MealEstimate(items=[it])
        notes, ok = self._check_label(facts)
        ok = ok and self._usable(facts)
        name = facts.product if facts.product and facts.product != "packaged food" else (text or "packaged food")
        if not ok and source == "label" and facts.barcode:
            # The table was hard to read, but the barcode was legible: try the product database.
            alt = self._facts_from_cache(facts.barcode) or self.barcode_lookup(facts.barcode)
            if alt is not None and self._usable(alt):
                alt_notes, alt_ok = self._check_label(alt)
                if alt_ok or not self._usable(facts):
                    facts, source, ok = alt, "barcode", alt_ok
                    notes = [f"The nutrition table was hard to read, so these numbers come from barcode "
                             f"{alt.barcode or ''} (Open Food Facts)."] + alt_notes
        if not ok:
            known = self._facts_by_name(name)
            if known is not None:  # a label the user gave or checked before beats a doubtful reading
                return self._label_estimate(known, "label", text, [self._remembered_note(known)], check=False)
        if not self._usable(facts):
            it = ItemEstimate(label=name, source="label", notes=[
                "I can't read the nutrition table in this photo (only the front of the pack, or the table is "
                "cut off, folded or sideways). Photograph the table straight on, or type its values."],
                questions=[Question(key="label", text="Can you send the nutrition table from the back of the pack?")])
            return MealEstimate(items=[it], notes=["Waiting for the nutrition table."])
        if ok:
            self._remember_facts(facts, barcode)
        return self._label_estimate(facts, source, text, notes, check=not ok)

    def _label_estimate(self, facts: LabelFacts, source: str, text: str | None, notes: list[str],
                        check: bool = False) -> MealEstimate:
        it = ItemEstimate(label=facts.product or (text or "packaged food"), source=source, cv=LABEL_CV,
                          label_facts=facts, notes=list(notes), label_check=check)
        default_amount = facts.serving_size or facts.package_size or 100
        it.amount = default_amount
        it.questions = [Question(
            key="amount",
            text=f"How much did you have, in {facts.unit}? (serving {facts.serving_size or '?'}{facts.unit}, "
                 f"pack {facts.package_size or '?'}{facts.unit})",
            default=default_amount)]
        self._compute_label(it)
        return self._total(MealEstimate(items=[it]))

    @staticmethod
    def _usable(f: LabelFacts) -> bool:
        """A label we can compute from: a nutrition panel with the energy per 100 g/ml or per serving."""
        return f.nutrition_table_visible and (f.kcal_per_100 is not None or f.kcal_per_serving is not None)

    @staticmethod
    def _check_label(f: LabelFacts) -> tuple[list[str], bool]:
        """Checks that need no model: energy ~ 4 x protein + 4 x carbs + 9 x fat, the per-serving column
        matches the per-100 column, the pack is servings x serving size. Fixes kJ read as kcal and a missing
        energy; returns notes and whether the numbers can be trusted without the user checking them.
        Changes f in place."""
        notes, ok = [], f.panel_fully_legible
        if not f.panel_fully_legible:
            notes.append("Part of the nutrition table was hard to read.")
        if f.serving_size and f.servings_per_package:
            pack = round(f.serving_size * f.servings_per_package)
            if f.package_size is None or abs(f.package_size - pack) > 0.05 * pack:
                f.package_size = pack
        for basis in ("per_100", "per_serving"):
            kcal = getattr(f, f"kcal_{basis}")
            per100 = kcal if basis == "per_100" else (kcal * 100 / f.serving_size if kcal and f.serving_size else None)
            if kcal is not None and per100 is not None and per100 > 900:  # > pure fat: it was kJ
                kcal = round(kcal / 4.184)
                setattr(f, f"kcal_{basis}", kcal)
                notes.append(f"The energy looked like kJ: converted to {kcal:.0f} kcal.")
            p, c, fat = (getattr(f, f"{m}_{basis}") for m in ("protein", "carbs", "fat"))
            if None in (p, c, fat) or 4 * p + 4 * c + 9 * fat <= 0:
                continue
            atwater = 4 * p + 4 * c + 9 * fat
            if kcal is None:
                setattr(f, f"kcal_{basis}", round(atwater))
                notes.append("The label shows no energy: worked out from protein, carbs and fat.")
            elif abs(kcal / atwater - 1) > 0.25:
                ok = False
                notes.append(f"The numbers don't add up: {kcal:.0f} kcal, but protein, carbs and fat give "
                             f"~{atwater:.0f} kcal.")
        k100, kserv = f.kcal_per_100, f.kcal_per_serving
        if k100 and kserv and f.serving_size and abs(kserv / (k100 * f.serving_size / 100) - 1) > 0.15:
            ok = False
            notes.append("The per-serving and per-100 columns don't match.")
        return notes, ok

    # packaged products are remembered by barcode and by name, so a second photo of the front is enough
    @staticmethod
    def _name_tokens(name: str) -> frozenset[str]:
        return frozenset(re.findall(r"[a-z0-9]+", name.lower())) - _NAME_STOPWORDS

    def _remember_facts(self, f: LabelFacts, barcode: str | None = None) -> None:
        """Only labels that passed the checks, or that the user checked, are remembered."""
        for code in {barcode, f.barcode} - {None, ""}:
            self.memory.packaged[code] = f.model_dump()
        tokens = self._name_tokens(f.product or "")
        if tokens and f.product.lower() != "packaged food" and not f.product.lower().startswith("barcode "):
            self.memory.packaged["name:" + " ".join(sorted(tokens))] = f.model_dump()

    def _facts_by_name(self, name: str) -> LabelFacts | None:
        want = self._name_tokens(name)
        if not want:
            return None
        best, best_score = None, 0.0
        for key, raw in self.memory.packaged.items():
            if not key.startswith("name:"):
                continue
            have = frozenset(key[5:].split())
            score = len(want & have) / len(want | have)
            if score > best_score:
                best, best_score = raw, score
        return self._validate_facts(best) if best is not None and best_score >= 0.75 else None

    @staticmethod
    def _remembered_note(f: LabelFacts) -> str:
        per = (f"{f.kcal_per_100:.0f} kcal per 100 {f.unit}" if f.kcal_per_100 is not None
               else f"{f.kcal_per_serving:.0f} kcal per serving")
        return f"Using the label you gave before for {f.product} ({per}). If this one is different, send its label."

    @staticmethod
    def _validate_facts(raw: dict) -> LabelFacts:
        old = {"nutrition_table_visible": True, "panel_fully_legible": True, "barcode": None,
               "servings_per_package": None}  # older saves lack these
        return LabelFacts.model_validate(old | raw)

    def _facts_from_cache(self, barcode: str) -> LabelFacts | None:
        raw = self.memory.packaged.get(barcode)
        return self._validate_facts(raw) if raw else None

    def _compute_label(self, it: ItemEstimate) -> None:
        f = it.label_facts
        amount = it.amount or 0
        values = None
        if f.kcal_per_100 is not None:
            k = amount / 100
            values = (f.kcal_per_100, f.protein_per_100, f.carbs_per_100, f.fat_per_100)
        elif f.kcal_per_serving is not None:
            k = amount / f.serving_size if f.serving_size else 1
            values = (f.kcal_per_serving, f.protein_per_serving, f.carbs_per_serving, f.fat_per_serving)
        else:
            if "Could not read energy from the label - please type it." not in it.notes:
                it.notes.append("Could not read energy from the label - please type it.")
        if values is not None:
            kcal, *grams = values
            it.macros = Macros(kcal=kcal * k, **{m: (g or 0) * k for m, g in zip(MACRO_FIELDS, grams)})
            it.macros_missing = [m for m, g in zip(MACRO_FIELDS, grams) if g is None]
            if it.macros_missing:
                note = ("The label doesn't list " + ", ".join(m[:-2] for m in it.macros_missing)
                        + ": saved as unknown, not 0.")
                if note not in it.notes:
                    it.notes.append(note)
        it.macros = it.macros.rounded()
        it.kcal_low, it.kcal_high = _range(it.macros.kcal, it.cv)

    # ------------------------------------------------------------------ compute
    def _compute(self, it: ItemEstimate, confirmed: bool) -> None:
        dish = self.db.get(it.db_id)
        macros = self.db.compute(dish, it.portion, it.quantity, it.addons)
        corr = self.memory.dish_corrections.get(dish.id)
        if corr and abs(corr.kcal_factor - 1) > 0.01:
            macros = macros.scale(corr.kcal_factor)
            it.notes.append(f"Adjusted x{corr.kcal_factor:.2f} from your past corrections for this dish.")
        portion_cv = PORTION_CV_CONFIRMED if confirmed else PORTION_CV_GUESSED
        it.cv = round(math.sqrt(dish.cv**2 + portion_cv**2), 3)
        it.macros = macros.rounded()
        it.kcal_low, it.kcal_high = _range(it.macros.kcal, it.cv)
        bad = self.db.allergens_of(dish, it.addons) & self.allergies
        it.allergen_warnings = [f"{dish.name} usually contains {a.replace('_', ' ')} - you listed this allergy."
                                for a in sorted(bad)]
        it.confirmed = confirmed

    def _total(self, est: MealEstimate) -> MealEstimate:
        total = Macros()
        var = 0.0
        for it in est.items:
            total = total + it.macros
            var += (it.macros.kcal * it.cv) ** 2  # items treated as independent
        est.total = total.rounded()
        sd = math.sqrt(var)
        est.kcal_low, est.kcal_high = max(0, round(total.kcal - sd)), round(total.kcal + sd)
        return est

    # ------------------------------------------------------------------ finalize
    def finalize(self, est: MealEstimate, answers: dict[int, dict] | None = None, remember: bool = True) -> MealEstimate:
        """Apply the user's answers. answers = {item_index: {"portion": "large", "quantity": 3,
        "addons": {"egg": True}, "amount": 250, "usual": "yes"}}. Missing answers keep the defaults."""
        answers = answers or {}
        for i, it in enumerate(est.items):
            a = answers.get(i, {})
            if it.source in ("label", "barcode"):
                if it.label_facts is not None:
                    if a.get("facts"):  # the user corrected the numbers read from the label
                        it.label_facts = it.label_facts.model_copy(update=a["facts"])
                        it.notes, it.label_check = [], False
                        if remember:
                            self._remember_facts(it.label_facts)
                    if a.get("amount") is not None:
                        it.amount = float(a["amount"])
                    self._compute_label(it)
                    it.confirmed = True
                it.questions = []
                continue
            if it.source == "unknown":
                if a.get("kcal"):
                    it.macros = Macros(kcal=float(a["kcal"]), protein_g=float(a.get("protein_g", 0)),
                                       carbs_g=float(a.get("carbs_g", 0)), fat_g=float(a.get("fat_g", 0)))
                    it.source, it.cv = "manual", 0.1
                    it.macros_missing = [m for m in MACRO_FIELDS if not a.get(m)]
                    it.kcal_low, it.kcal_high = _range(it.macros.kcal, it.cv)
                it.questions = []
                continue
            dish = self.db.get(it.db_id)
            if a.get("db_id") and self.db.get(a["db_id"]):
                if remember:
                    self.remember_name(it.recognised_as or it.label, a["db_id"])
                dish = self.db.get(a["db_id"])
                it.db_id, it.label = dish.id, dish.name
                it.addons = [x for x in it.addons if x in dish.addons]
            said_no = str(a.get("usual", "yes")).lower() == "no"
            if said_no and not any(k in a for k in ("portion", "quantity", "addons", "db_id")):
                # Not their usual, but no details given: log the default, flag it, don't learn from it.
                it.notes.append("You said this differed from your usual - tell me the portion/add-ons to correct it.")
                self._compute(it, confirmed=False)
                it.questions = []
                continue
            if "portion" in a and a["portion"] in PORTION_FACTORS:
                it.portion = a["portion"]
            if "quantity" in a:
                it.quantity = max(0.0, float(a["quantity"]))
            if "addons" in a:
                chosen = set(it.addons)
                for addon_id, yes in a["addons"].items():
                    if yes is True or str(yes).lower() in ("yes", "y", "true", "1"):
                        chosen.add(addon_id)
                    else:
                        chosen.discard(addon_id)
                it.addons = sorted(x for x in chosen if x in self.db.addons)
            it.notes = [n for n in it.notes if not n.startswith("Adjusted x")]
            self._compute(it, confirmed=True)
            it.questions = []
            if remember:
                self.remember_answers(dish.id, it.portion, it.quantity if dish.counted else None, it.addons)
        return self._total(est)

    # ------------------------------------------------------------------ memory
    def remember_answers(self, db_id: str, portion: str, quantity: float | None, addons: list[str]) -> None:
        from ..models import Correction

        corr = self.memory.dish_corrections.setdefault(db_id, Correction())
        key = json.dumps({"p": portion, "q": quantity, "a": sorted(addons)})
        corr.portion_history = (corr.portion_history + [key])[-5:]
        common, n = Counter(corr.portion_history).most_common(1)[0]
        if n >= 2:  # the same answer at least twice in the last five -> it's their usual
            c = json.loads(common)
            corr.usual_portion, corr.usual_quantity, corr.usual_addons = c["p"], c["q"], c["a"]
        else:
            corr.usual_portion = corr.usual_quantity = corr.usual_addons = None

    def remember_name(self, recognised: str, db_id: str) -> None:
        self.memory.name_aliases[recognised.lower().strip()] = db_id

    def correct_kcal(self, db_id: str, estimated_kcal: float, actual_kcal: float) -> float:
        """User says the real number was different (e.g. from the stall's sign).
        Learn a personal scale factor for this dish (exponential moving average)."""
        from ..models import Correction

        if estimated_kcal <= 0 or actual_kcal <= 0:
            raise ValueError("calories must be positive")
        corr = self.memory.dish_corrections.setdefault(db_id, Correction())
        base = estimated_kcal / corr.kcal_factor
        ratio = min(2.0, max(0.5, actual_kcal / base))
        alpha = 0.5 if corr.n_factor_updates else 1.0
        corr.kcal_factor = round((1 - alpha) * corr.kcal_factor + alpha * ratio, 3)
        corr.n_factor_updates += 1
        return corr.kcal_factor

    # ------------------------------------------------------------------ log
    def to_entries(self, est: MealEstimate, day: date, meal: str = "meal") -> list[FoodEntry]:
        out = []
        for it in est.items:
            if it.macros.kcal <= 0 and (it.source == "unknown" or
                                        (it.source in ("label", "barcode") and it.label_facts is None)):
                continue  # still waiting for a label, or for the calories of an unknown dish
            out.append(FoodEntry(
                id=new_id(), day=day, meal=meal, description=it.label,
                source=it.source if it.source in ("database", "hpb_live", "label", "barcode", "manual") else "manual",
                db_id=it.db_id, recognised_as=it.recognised_as, portion=it.portion, quantity=it.quantity,
                addons=it.addons,
                macros=it.macros, kcal_low=it.kcal_low, kcal_high=it.kcal_high,
                allergen_warnings=it.allergen_warnings, macros_missing=it.macros_missing,
            ))
        return out


def lookup_open_food_facts(barcode: str, timeout: float = 6.0) -> LabelFacts | None:
    """Barcode lookup in the public Open Food Facts database (no personal data sent)."""
    if not barcode.isdigit():
        return None
    url = f"https://world.openfoodfacts.org/api/v2/product/{barcode}.json"
    req = urllib.request.Request(url, headers={"User-Agent": "sc6117-nutrition-agent/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None
    if data.get("status") != 1:
        return None
    p = data.get("product", {})
    n = p.get("nutriments", {})
    kcal = n.get("energy-kcal_100g")
    if kcal is None and n.get("energy_100g") is not None:
        kcal = float(n["energy_100g"]) / 4.184
    if kcal is None:
        return None

    def f(k):
        v = n.get(k)
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    def grams(s):
        m = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:g|ml)\b", str(s), re.I)  # '4 squares (25 g)' -> 25
        if m:
            return float(m.group(1).replace(",", "."))
        try:
            return float("".join(ch for ch in str(s).split()[0] if ch.isdigit() or ch == "."))
        except (ValueError, IndexError):
            return None

    unit = "ml" if "ml" in str(p.get("quantity", "")).lower() else "g"
    return LabelFacts(
        product=p.get("product_name") or f"barcode {barcode}", nutrition_table_visible=True,
        panel_fully_legible=True, barcode=barcode, servings_per_package=None,
        kcal_per_100=float(kcal), protein_per_100=f("proteins_100g"), carbs_per_100=f("carbohydrates_100g"),
        fat_per_100=f("fat_100g"), serving_size=grams(p.get("serving_size")) if p.get("serving_size") else None,
        kcal_per_serving=None, protein_per_serving=None, carbs_per_serving=None, fat_per_serving=None,
        package_size=grams(p.get("quantity")) if p.get("quantity") else None, unit=unit,
    )
