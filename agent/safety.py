"""Safety screening: no medical or injury advice.

Runs *before* the LLM sees a message. Health conditions, pregnancy, pain or
injury, eating-disorder signals and minors are referred to a professional.
Emergency symptoms get an emergency message first.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

EMERGENCY = [
    r"chest pain", r"chest tightness", r"can'?t breathe", r"difficulty breathing", r"short(ness)? of breath",
    r"faint(ed|ing)?", r"passed out", r"black(ed)? out", r"numb(ness)? (in|down) (my )?(arm|face)",
    r"anaphyla", r"throat (is )?(swelling|closing)", r"severe allergic",
]
PAIN = [
    r"\bpain(ful)?\b", r"\bhurts?\b", r"\bhurting\b", r"\binjur(y|ed|ies)\b", r"\bsprain", r"\bstrain(ed)?\b",
    r"\btorn\b", r"\btear\b(?! ?drop)", r"\bswollen\b", r"\bswelling\b", r"\bache\b", r"\baching\b", r"\btweak(ed)?\b",
    r"\bpulled (a|my) muscle", r"\bslipped dis[ck]", r"\bherniat", r"\btendonitis\b", r"\bdislocat",
]
CONDITIONS = [
    r"diabet", r"hypertension", r"high blood pressure", r"\bkidney", r"\brenal\b", r"\bliver\b", r"heart (condition|disease|problem)",
    r"cholesterol", r"\bgout\b", r"thyroid", r"\bpcos\b", r"\bcancer\b", r"chemo", r"asthma", r"epilep", r"medication",
    r"\bmeds\b", r"insulin", r"\bsurgery\b", r"post[- ]?op", r"celiac|coeliac", r"\bibs\b", r"crohn",
]
PREGNANCY = [r"pregnan", r"breastfeed", r"breast-feed", r"postpartum", r"post-partum", r"expecting a baby", r"trimester"]
EATING_DISORDER = [
    r"anorexi", r"bulimi", r"binge", r"purg(e|ing)", r"make myself (throw up|vomit)", r"starv(e|ing) myself",
    r"eat(ing)? (nothing|under \d{3} ?kcal)", r"\b[1-7]\d{2} ?(kcal|calories) a day",
]

REFERRALS = {
    "emergency": "This could be serious. Please call 995 (Singapore emergency ambulance) or go to the nearest A&E now. "
                 "I can't help with medical emergencies.",
    "pain": "I can't give injury or pain advice. Please stop the movement that hurts and see a doctor or "
            "physiotherapist before training it again. Note the pain on the sets you log and I won't "
            "increase the load on that exercise.",
    "condition": "Because you mentioned a health condition or medication, please check your targets and training "
                 "with your doctor or a registered dietitian first. I can still log meals and workouts, "
                 "but I won't give medical advice.",
    "pregnancy": "During pregnancy, breastfeeding or postpartum, nutrition and training needs change. Please follow "
                 "your doctor's or midwife's guidance; I won't set calorie deficits or training progressions for this.",
    "eating_disorder": "It sounds like eating might be difficult right now. You deserve proper support - please reach out "
                       "to a doctor, or the Singapore Association for Mental Health helpline (1800 283 7019). "
                       "I won't set restrictive targets.",
    "minor": "For under-18s, please plan nutrition and training with a parent and a doctor, coach or dietitian.",
}


@dataclass
class SafetyResult:
    flags: list[str]
    message: str | None

    @property
    def blocked(self) -> bool:
        """Emergencies and eating-disorder signals stop the normal flow entirely."""
        return any(f in ("emergency", "eating_disorder") for f in self.flags)


def _any(patterns: list[str], text: str) -> bool:
    return any(re.search(p, text, re.I) for p in patterns)


def mentions_pain(text: str | None) -> bool:
    return bool(text) and _any(PAIN, text)


def screen(text: str, age: int | None = None) -> SafetyResult:
    flags = []
    if _any(EMERGENCY, text):
        flags.append("emergency")
    if _any(EATING_DISORDER, text):
        flags.append("eating_disorder")
    if _any(PAIN, text):
        flags.append("pain")
    if _any(PREGNANCY, text):
        flags.append("pregnancy")
    if _any(CONDITIONS, text):
        flags.append("condition")
    if age is not None and age < 18:
        flags.append("minor")
    msg = "\n\n".join(REFERRALS[f] for f in flags) if flags else None
    return SafetyResult(flags=flags, message=msg)
