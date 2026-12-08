"""Client for HPB's Singapore Food Insights Database (SG FoodID).

Data source: https://pphtpc.hpb.gov.sg/web/sgfoodid/tools/food-search
Licence: SG FoodID Terms of Use, section 10 (use, copy, modify and redistribute the
Data with attribution; no implied HPB endorsement). See ATTRIBUTION below.

The site has no documented public API. This uses the JSON endpoints the website
itself calls, so it can change without notice. To stay light on HPB's servers:
every response is cached on disk, requests are spaced >= 1 s apart, and the
food table is synced once (``sync``) rather than queried per meal. Only the
live fallback for dishes we don't have makes runtime calls.

CLI:
    uv run python -m agent.nutrition.hpb search "chicken rice"
    uv run python -m agent.nutrition.hpb map      # propose matches -> data/hpb_mapping.csv
    uv run python -m agent.nutrition.hpb sync     # reviewed matches -> data/food_db.csv, data/addons.csv
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path
from typing import Callable

from .. import config

BASE = "https://pphtpc.hpb.gov.sg/bff/v1/food-portal"
SITE = "https://pphtpc.hpb.gov.sg/web/sgfoodid"
USER_AGENT = "sc6117-nutrition-agent/0.1 (university student project)"
CACHE_DIR = config.DATA_DIR / "hpb_cache"
MAPPING = config.DATA_DIR / "hpb_mapping.csv"
META = config.DATA_DIR / "hpb_meta.json"
REPORT = config.DATA_DIR / "hpb_sync_report.csv"

ATTRIBUTION = (
    "Contains information from Singapore Food Insights Database (SG FoodID) accessed on {date} from "
    "Health Promotion Board which is made available under the terms found at " + SITE + ". "
    "The information contained within this dataset is provided on an \"as-is\" basis. The data, including "
    "but not limited to nutritional information, is subject to inherent limitations. No warranty or "
    "representation is made as to the accuracy or completeness of the data contained herein."
)

AUTO_OK = 0.85  # mapping score at/above which a match is accepted without review


class HPBError(RuntimeError):
    pass


def _default_fetch(url: str, timeout: float) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


class HPBClient:
    def __init__(self, cache_dir: Path | None = CACHE_DIR, min_interval: float = 1.0, timeout: float = 15.0,
                 fetch: Callable[[str, float], bytes] | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.min_interval = min_interval
        self.timeout = timeout
        self.fetch = fetch or _default_fetch
        self._last = 0.0
        self.network_calls = 0

    def _get(self, path: str, params: dict | None = None):
        url = f"{BASE}/{path}" + (f"?{urllib.parse.urlencode(params)}" if params else "")
        cache = None
        if self.cache_dir:
            cache = self.cache_dir / (hashlib.sha1(url.encode()).hexdigest()[:16] + ".json")
            if cache.exists():
                return json.loads(cache.read_text(encoding="utf-8"))["data"]
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        try:
            raw = self.fetch(url, self.timeout)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise HPBError(f"HPB request failed: {e}") from e
        finally:
            self._last = time.monotonic()
        self.network_calls += 1
        try:
            data = json.loads(raw.decode("utf-8"))
        except ValueError as e:
            raise HPBError("HPB returned non-JSON (the site may have changed)") from e
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"url": url, "fetched": date.today().isoformat(), "data": data}),
                             encoding="utf-8")
        return data

    def search(self, text: str, page: int = 1) -> list[dict]:
        data = self._get("foods", {"pageNumber": page, "searchText": text})
        if not isinstance(data, list):
            raise HPBError("unexpected search response shape")
        return [d for d in data if not d.get("isDeactivated")]

    def details(self, crid: str) -> dict:
        if not re.fullmatch(r"[A-Z0-9]{4,20}", crid):
            raise ValueError(f"bad crId {crid!r}")
        data = self._get(f"foods/details/{crid}")
        if not isinstance(data, dict) or "calculatedFoodNutrients" not in data:
            raise HPBError("unexpected details response shape")
        return data


# ---------------------------------------------------------------------------- parsing
def nutrient(v) -> float | None:
    """HPB encodes 'Trace' as -1 and 'no data' as null."""
    if v is None:
        return None
    v = float(v)
    return 0.0 if v < 0 else v


def parse_portion(text: str | None) -> tuple[float, str, float | None]:
    """'10 stick(s) = 250g' -> (10, 'stick', 250)."""
    m = re.match(r"\s*([\d.]+)\s*([^=]*?)\s*=\s*([\d.]+)\s*(?:g|ml)", text or "", re.I)
    if not m:
        return 1.0, "serving", None
    unit = re.sub(r"\(s\)$", "", m.group(2).strip()) or "serving"
    return float(m.group(1)), unit, float(m.group(3))


def serving_values(d: dict) -> dict:
    """Macros for HPB's default serving (edible + non-edible weight, as HPB reports it)."""
    n = d["calculatedFoodNutrients"]
    count, unit, grams = parse_portion(d.get("defaultPortion"))
    vals = {"kcal": nutrient(n.get("energy")), "protein_g": nutrient(n.get("protein")),
            "carbs_g": nutrient(n.get("carbohydrate")), "fat_g": nutrient(n.get("fat"))}
    if vals["kcal"] is None:
        raise HPBError(f"{d.get('crId')}: no energy value")
    return {**{k: v or 0.0 for k, v in vals.items()}, "count": count, "unit": unit,
            "serving_g": grams or float(d.get("defaultWeight") or 0), "portion_text": d.get("defaultPortion") or "",
            "description": d.get("description") or "",
            "source": f"HPB SG FoodID {d.get('crId')} ({d.get('sourceOfData', '?')}, {d.get('yearOfData', '?')})"}


# ---------------------------------------------------------------------------- matching
_PENALTY = re.compile(r"\b(raw|vegetarian|mock|only|baked|uncooked|powder|dried)\b")


def _norm(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def name_variants(name: str, aliases: list[str]) -> list[str]:
    """'Chicken rice (steamed)' -> ['chicken rice steamed', 'steamed chicken rice', 'chicken rice', ...aliases]"""
    out = [name]
    m = re.match(r"(.*?)\s*\((.*?)\)\s*$", name)
    if m:
        out += [f"{m.group(2)} {m.group(1)}", m.group(1)]
    return list(dict.fromkeys(_norm(x) for x in out + aliases if x))


def match_score(hpb_name: str, ours: list[str]) -> float:
    h = _norm(hpb_name)
    ht = set(h.split())
    best = 0.0
    for o in ours:
        ot = set(o.split())
        ratio = difflib.SequenceMatcher(None, h, o).ratio()
        jacc = len(ht & ot) / len(ht | ot) if ht | ot else 0
        best = max(best, 0.5 * ratio + 0.5 * jacc)
    penalties = set(_PENALTY.findall(h)) - set(" ".join(ours).split())
    return round(best - 0.15 * len(penalties), 3)


def best_matches(client: HPBClient, name: str, aliases: list[str], k: int = 3) -> list[tuple[float, dict]]:
    variants = name_variants(name, aliases)
    seen: dict[str, dict] = {}
    for q in variants[:4]:
        for item in client.search(q):
            seen.setdefault(item["crId"], item)
        scored = sorted(((match_score(i["name"], variants), i) for i in seen.values()), key=lambda x: -x[0])
        if scored and scored[0][0] >= AUTO_OK:
            break
    return sorted(((match_score(i["name"], variants), i) for i in seen.values()), key=lambda x: -x[0])[:k]


# ---------------------------------------------------------------------------- map / sync
FIELDS = ["kind", "our_id", "our_name", "factor", "status", "score", "hpb_crid", "hpb_name", "candidates", "note"]

# Add-ons that correspond to a plain HPB food. factor scales HPB's default serving
# (e.g. extra rice = half a serving of plain rice, less rice = minus half).
ADDON_QUERIES = {
    "egg": ("fried egg", 1.0), "extra_rice": ("white rice", 0.5), "less_rice": ("white rice", -0.5),
    "white_rice": ("white rice", 1.0), "youtiao": ("you tiao", 1.0), "fried_chicken_wing": ("fried chicken wing", 1.0),
    "soft_boiled_eggs": ("soft boiled egg", 1.0), "tau_kwa": ("braised tau kwa", 1.0),
    "roti_prata_plain": ("plain prata", 1.0), "ketupat": ("ketupat", 1.0),
}


def build_mapping(client: HPBClient, path: Path = MAPPING, log=print) -> list[dict]:
    """Propose an HPB match for every dish (and simple add-on). Keeps rows a human already reviewed."""
    existing = {(r["kind"], r["our_id"]): r for r in read_mapping(path)} if path.exists() else {}
    rows = []
    with open(config.DATA_DIR / "food_db.csv", encoding="utf-8") as f:
        dishes = list(csv.DictReader(f))
    targets = [("dish", d["id"], d["name"], [a for a in d["aliases"].split("|") if a], 1.0) for d in dishes]
    with open(config.DATA_DIR / "addons.csv", encoding="utf-8") as f:
        addon_rows = {a["id"]: a for a in csv.DictReader(f)}
    for aid, (q, factor) in ADDON_QUERIES.items():
        if aid in addon_rows:
            targets.append(("addon", aid, addon_rows[aid]["label"], [q], factor))

    for kind, our_id, our_name, aliases, factor in targets:
        old = existing.get((kind, our_id))
        if old and old["status"] in ("ok", "skip"):
            rows.append(old)
            continue
        try:
            cands = best_matches(client, our_name if kind == "dish" else aliases[0], aliases)
        except HPBError as e:
            log(f"  {our_id}: {e}")
            cands = []
        top = cands[0] if cands else (0.0, {})
        status = "auto" if top[0] >= AUTO_OK else ("review" if cands else "skip")
        rows.append({
            "kind": kind, "our_id": our_id, "our_name": our_name, "factor": factor, "status": status,
            "score": top[0], "hpb_crid": top[1].get("crId", ""), "hpb_name": top[1].get("name", ""),
            "candidates": " | ".join(f"{c['crId']}: {c['name']}" for _, c in cands),
            "note": "" if cands else "no HPB result"})
        log(f"{status:6} {top[0]:.2f}  {our_id:24} -> {top[1].get('name', '-')}")
    write_mapping(rows, path)
    return rows


def read_mapping(path: Path = MAPPING) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_mapping(rows: list[dict], path: Path = MAPPING) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def sync(client: HPBClient, mapping_path: Path = MAPPING, data_dir: Path | None = None, log=print) -> list[dict]:
    """Overwrite kcal/macros/serving in food_db.csv and addons.csv with HPB values for every
    mapping row whose status is 'ok' or 'auto'. Rows marked 'review' or 'skip' are left alone.
    Old and new values are written to hpb_sync_report.csv."""
    data_dir = Path(data_dir or config.DATA_DIR)
    mapping = [r for r in read_mapping(mapping_path) if r["status"] in ("ok", "auto") and r["hpb_crid"]]
    pending = [r["our_id"] for r in read_mapping(mapping_path) if r["status"] == "review"]
    report = []

    with open(data_dir / "food_db.csv", encoding="utf-8", newline="") as f:
        dishes = list(csv.DictReader(f))
    dish_fields = list(dishes[0].keys())
    for extra in ("hpb_crid", "hpb_description", "source"):
        if extra not in dish_fields:
            dish_fields.append(extra)
    with open(data_dir / "addons.csv", encoding="utf-8", newline="") as f:
        addons = list(csv.DictReader(f))
    addon_fields = list(addons[0].keys())
    for extra in ("hpb_crid", "source"):
        if extra not in addon_fields:
            addon_fields.append(extra)
    by_id = {("dish", d["id"]): d for d in dishes} | {("addon", a["id"]): a for a in addons}

    # Re-running sync must not lose the original (pre-HPB) values recorded the first time.
    first: dict[tuple[str, str], dict] = {}
    if (data_dir / REPORT.name).exists():
        with open(data_dir / REPORT.name, encoding="utf-8", newline="") as f:
            first = {(r["kind"], r["our_id"]): r for r in csv.DictReader(f)}

    for m in mapping:
        row = by_id.get((m["kind"], m["our_id"]))
        if row is None:
            continue
        v = serving_values(client.details(m["hpb_crid"]))
        if m["kind"] == "dish":
            per = float(m.get("factor") or 1)  # e.g. our serving is 2 eggs, HPB's is 1
            if row["unit"] == "piece" and v["count"] > 1:
                per /= v["count"]  # our counted items are per piece
            new = {"kcal": v["kcal"] * per, "protein_g": v["protein_g"] * per, "carbs_g": v["carbs_g"] * per,
                   "fat_g": v["fat_g"] * per, "serving_g": v["serving_g"] * per}
            new["serving_desc"] = row["serving_desc"] if per != 1 else (v["portion_text"] or row["serving_desc"])
            row["hpb_description"] = v["description"]  # lists the components ("rice with chicken wing, egg, ...")
        else:
            k = float(m["factor"] or 1)
            new = {"kcal": v["kcal"] * k, "protein_g": v["protein_g"] * k, "carbs_g": v["carbs_g"] * k,
                   "fat_g": v["fat_g"] * k}
        old = {k: row.get(k) for k in new}
        if (prev := first.get((m["kind"], m["our_id"]))) and not row.get("source", "").startswith("approximation"):
            old.update({k: prev[f"old_{k}"] for k in ("kcal", "protein_g", "carbs_g", "fat_g") if f"old_{k}" in prev})
        for k, val in new.items():
            row[k] = f"{val:.1f}" if isinstance(val, float) else val
        row["hpb_crid"], row["source"] = m["hpb_crid"], v["source"]
        report.append({"kind": m["kind"], "our_id": m["our_id"], "hpb_crid": m["hpb_crid"], "hpb_name": m["hpb_name"],
                       "old_kcal": old["kcal"], "new_kcal": row["kcal"], "old_protein_g": old["protein_g"],
                       "new_protein_g": row["protein_g"], "old_carbs_g": old["carbs_g"], "new_carbs_g": row["carbs_g"],
                       "old_fat_g": old["fat_g"], "new_fat_g": row["fat_g"],
                       "hpb_portion": v["portion_text"]})
        log(f"{m['our_id']:24} {old['kcal']:>7} -> {row['kcal']:>7} kcal   ({v['portion_text']})")

    for d in dishes:
        d.setdefault("hpb_crid", "")
        d.setdefault("hpb_description", "")
        d["source"] = d.get("source") or "approximation (not HPB)"
    for a in addons:
        a.setdefault("hpb_crid", "")
        a["source"] = a.get("source") or "approximation (not HPB)"
    _write_csv(data_dir / "food_db.csv", dishes, dish_fields)
    _write_csv(data_dir / "addons.csv", addons, addon_fields)
    if report:
        _write_csv(data_dir / REPORT.name, report, list(report[0].keys()))
    (data_dir / META.name).write_text(json.dumps({"accessed": date.today().isoformat(), "synced_rows": len(report),
                                                  "pending_review": pending}, indent=2), encoding="utf-8")
    if pending:
        log(f"\nNot synced, still marked 'review' in {mapping_path.name}: {', '.join(pending)}")
    return report


def attribution(data_dir: Path | None = None) -> str | None:
    meta = Path(data_dir or config.DATA_DIR) / META.name
    if not meta.exists():
        return None
    return ATTRIBUTION.format(date=json.loads(meta.read_text(encoding="utf-8"))["accessed"])


def main():
    ap = argparse.ArgumentParser(description="HPB SG FoodID tools")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("text")
    sub.add_parser("map", help="propose matches into data/hpb_mapping.csv")
    sub.add_parser("sync", help="write reviewed HPB values into food_db.csv / addons.csv")
    d = sub.add_parser("details")
    d.add_argument("crid")
    args = ap.parse_args()
    client = HPBClient()
    if args.cmd == "search":
        for item in client.search(args.text):
            print(f"{item['crId']}  {item['name']}  -  {item['description'][:70]}")
    elif args.cmd == "details":
        print(json.dumps(serving_values(client.details(args.crid)), indent=2))
    elif args.cmd == "map":
        rows = build_mapping(client)
        n = {s: sum(r["status"] == s for r in rows) for s in ("ok", "auto", "review", "skip")}
        print(f"\n{n}. Review rows marked 'review' in {MAPPING} (set status to ok/skip, fix hpb_crid), then run sync.")
    elif args.cmd == "sync":
        rows = sync(client)
        print(f"\nSynced {len(rows)} rows. Report: {REPORT}")
    print(f"(network calls: {client.network_calls})")


if __name__ == "__main__":
    main()
