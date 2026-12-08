"""Macro error: the model on its own vs. the full pipeline.

    uv run python -m eval.macro_eval              # needs OPENAI_API_KEY
    uv run python -m eval.macro_eval --offline    # harness smoke test, no API

Ground truth (eval/meals.jsonl):
* hawker   - food database value for the known portion/add-ons (as the spec allows)
* packaged - nutrition label x amount eaten

Systems compared on the same input (photo if the case has one, else the text):
* model_only      - "How many calories is this?" straight to the model
* pipeline_auto   - recognise -> database -> model's own portion guess (no questions)
* pipeline_full   - as above, plus the user's answers to the quick questions
                    ("regular or large?", "with egg?"), simulated from the ground truth;
                    packaged food read from the label.

Writes per-meal rows and a summary to eval/results/.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from agent.nutrition.estimator import MealPipeline
from agent.nutrition.food_db import load_db
from agent.nutrition.recognition import OfflineRecogniser, OpenAIRecogniser, parse_label_text

HERE = Path(__file__).parent
NUTRIENTS = ["kcal", "protein_g", "carbs_g", "fat_g"]


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def truth_for(case: dict) -> dict:
    if case["kind"] == "hawker":
        db = load_db()
        m = db.compute(db.get(case["db_id"]), case["portion"], case["quantity"], case["addons"])
    else:
        facts = parse_label_text(case["label_text"])
        amt = case["amount"]
        if facts.kcal_per_100 is not None:
            k = amt / 100
            vals = [facts.kcal_per_100, facts.protein_per_100, facts.carbs_per_100, facts.fat_per_100]
        else:
            k = amt / facts.serving_size
            vals = [facts.kcal_per_serving, facts.protein_per_serving, facts.carbs_per_serving, facts.fat_per_serving]
        return {n: (v or 0) * k for n, v in zip(NUTRIENTS, vals)}
    return m.model_dump()


def _read(rel: str | None) -> bytes | None:
    if not rel:
        return None
    p = HERE / rel
    return p.read_bytes() if p.exists() else None


def simulated_answers(case: dict, est) -> dict[int, dict]:
    """What the user would answer to the agent's questions."""
    if case["kind"] == "packaged":
        return {0: {"amount": case["amount"]}}
    if not est.items:
        return {}
    db = load_db()
    # The user confirms the dish if the agent picked a different one.
    ans = {"db_id": case["db_id"], "portion": case["portion"], "quantity": case["quantity"],
           "addons": {a: (a in case["addons"]) for a in db.get(case["db_id"]).addons}}
    return {0: ans}


def run_pipeline(pipe: MealPipeline, case: dict, answer: bool) -> dict:
    img = _read(case.get("image"))
    text = case["text"] if not img else None
    if case["kind"] == "packaged":
        # The label is read in both pipeline modes; without answers the amount defaults to one serving/pack.
        est = pipe.analyse(text=text, label_text=case.get("label_text"), label_image=_read(case.get("label_image")))
    else:
        est = pipe.analyse(text=text, image=img)
    # No answers -> finalize keeps the model's own dish/portion guess.
    est = pipe.finalize(est, simulated_answers(case, est) if answer else {}, remember=False)
    out = est.total.model_dump()
    out["kcal_low"], out["kcal_high"] = est.kcal_low, est.kcal_high
    out["recognised"] = ", ".join(f"{it.db_id or it.label}" for it in est.items)
    return out


def run_model_only(rec, case: dict) -> dict:
    img = _read(case.get("image"))
    g = rec.model_only(case["text"] if not img else None, img)
    return {"kcal": g.kcal, "protein_g": g.protein_g, "carbs_g": g.carbs_g, "fat_g": g.fat_g, "recognised": g.dish}


def summarise(rows: list[dict], system: str) -> dict:
    rs = [r for r in rows if r["system"] == system and "error" not in r]
    if not rs:
        return {}
    s = {"system": system, "n": len(rs)}
    for n in NUTRIENTS:
        errs = [abs(r[n] - r[f"true_{n}"]) for r in rs]
        s[f"MAE_{n}"] = round(statistics.mean(errs), 1)
    pct = [abs(r["kcal"] - r["true_kcal"]) / r["true_kcal"] for r in rs if r["true_kcal"] > 0]
    s["MAPE_kcal"] = f"{statistics.mean(pct):.1%}"
    s["within_20pct_kcal"] = f"{sum(p <= 0.2 for p in pct) / len(pct):.0%}"
    covered = [r for r in rs if "kcal_low" in r and r["kcal_low"] <= r["true_kcal"] <= r["kcal_high"]]
    if any("kcal_low" in r for r in rs):
        s["truth_inside_stated_range"] = f"{len(covered) / len(rs):.0%}"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=str(HERE / "meals.jsonl"))
    ap.add_argument("--offline", action="store_true", help="offline text parser, no API (smoke test only)")
    ap.add_argument("--systems", default="model_only,pipeline_auto,pipeline_full")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cases = load_cases(Path(args.cases))
    if args.limit:
        cases = cases[: args.limit]
    if args.offline:
        rec = OfflineRecogniser()
        systems = [s for s in args.systems.split(",") if s != "model_only"]
        print("OFFLINE smoke test: text parser + database. Not a valid model comparison.\n")
    else:
        from agent.llm import OpenAILLM

        rec = OpenAIRecogniser(OpenAILLM())
        systems = args.systems.split(",")

    rows = []
    for case in cases:
        truth = truth_for(case)
        for system in systems:
            row = {"id": case["id"], "kind": case["kind"], "system": system, "input": case["text"],
                   **{f"true_{n}": round(truth[n], 1) for n in NUTRIENTS}}
            try:
                if system == "model_only":
                    row.update(run_model_only(rec, case))
                else:
                    pipe = MealPipeline(rec, barcode_lookup=lambda b: None)  # fresh memory per case
                    row.update(run_pipeline(pipe, case, answer=(system == "pipeline_full")))
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
            rows.append(row)
            if "error" in row:
                print(f"{case['id']:4} {system:14} ERROR {row['error']}")
            else:
                print(f"{case['id']:4} {system:14} {row['kcal']:7.0f} kcal (truth {row['true_kcal']:5.0f})  {row.get('recognised', '')}")

    summary = [s for s in (summarise(rows, sys) for sys in systems) if s]
    for kind in ("hawker", "packaged"):
        for sys in systems:
            s = summarise([r for r in rows if r["kind"] == kind], sys)
            if s:
                s["system"] = f"{sys} [{kind}]"
                summary.append(s)

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    import pandas as pd

    pd.DataFrame(rows).to_csv(out_dir / f"macro_eval_{stamp}.csv", index=False)
    df = pd.DataFrame(summary).set_index("system")
    df.to_csv(out_dir / f"macro_eval_{stamp}_summary.csv")
    print("\n" + df.to_string())
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
