# EatLift: nutrition and training coach for Singapore food (SC6117 capstone, track 3)

Take a photo of your chicken rice and get a rough idea of what you ate. Get a gym plan that progresses week by week. The two are linked: you get more protein on leg day and fewer calories on a cut.

## Requirements

- **[uv](https://docs.astral.sh/uv/getting-started/installation/)**. It installs the right Python (3.12, pinned in `.python-version`) and the exact package versions from `uv.lock`, so you don't need to install Python yourself.
- **An OpenAI API key** (optional). Without one the app runs in offline mode, see below. The models must support image input and structured outputs (defaults: `gpt-4o-mini`, and `gpt-4o` for label photos).
- **Internet** for `uv sync`, the OpenAI calls, live HPB lookups and barcode lookups. The tests run fully offline.

Developed and tested on Windows 11. macOS and Linux use the same commands, except for copying the `.env` file.

## Setup

```powershell
git clone https://github.com/asmirbaftijari26/sc6117_nutrition_agent.git
cd sc6117_nutrition_agent
uv sync
```

To add your OpenAI key, copy the example file and put the key in it:

```powershell
copy .env.example .env       # Windows
cp .env.example .env         # macOS / Linux
```

```
OPENAI_API_KEY=sk-...
```

`.env` is git-ignored, so the key never ends up in the repository.

## Run

```powershell
uv run streamlit run app.py
```

The app opens at http://localhost:8501. The first load takes 10–20 seconds.

On a fresh checkout there is no user data yet. Open **Profile** in the sidebar, fill in your details, then create a training plan in the **Training** tab. Data is saved per user in `data/users/<name>.json` (git-ignored). The **User data** field in the profile switches between users (default `demo`).

Other commands:

```powershell
uv run python main.py        # chat with the coach in the terminal
uv run pytest                # 112 tests, no API key or network needed
```

The evaluation scripts are described under [Evaluation](#evaluation-eval).

## Offline mode (no API key)

The sidebar shows a notice when no key is found. These still work: logging meals as text, packaged food from typed label values, training plans and progression, rule-based meal plans and all dashboards.

These need the key: photo recognition, reading a label from a photo, AI meal plans and the Ask Coach chat.

## Settings

Set these in `.env` or as environment variables. Restart the app after changing them.

| Variable | Default | What it does |
|---|---|---|
| `OPENAI_API_KEY` | none | Turns on the model features |
| `OPENAI_MODEL` | `gpt-4o-mini` | Recognition, AI meal plans and chat |
| `OPENAI_LABEL_MODEL` | `gpt-4o` | Reading nutrition label photos |
| `NUTRITION_AGENT_HPB_LIVE` | `1` | `0` turns off live HPB lookups for unknown dishes |
| `NUTRITION_AGENT_USERS_DIR` | `data/users` | Where user data is saved |

## Troubleshooting

- **"No OPENAI_API_KEY" in the sidebar although `.env` exists:** check that the file is called `.env` (not `.env.txt`) and is in the project folder, then restart the app.
- **Port 8501 already in use:** `uv run streamlit run app.py --server.port 8502`.
- **Photos, unknown dishes or barcodes fail:** these need internet (OpenAI, HPB, Open Food Facts).
- **Different font:** the theme loads Montserrat from Google Fonts. Without internet the default font is used.

## How the numbers are produced

The model never gives the calories. The work is split into steps (`agent/nutrition/estimator.py`):

1. **Recognise** (`recognition.py`). The vision model names the dish, its parts, the portion (small, regular, large or extra large), the count, and any visible extras. It maps the dish to a database id. It outputs no numbers.
2. **Look up** (`food_db.py`). `data/food_db.csv` gives kcal and macros per standard serving for 72 Singapore dishes, drinks and kueh, synced from HPB's SG FoodID (see below). `data/addons.csv` covers extras such as egg, extra rice, less gravy and siew dai. If a dish isn't in the table, the agent searches SG FoodID live, keeps a confident match for next time. If HPB doesn't have it either, the agent asks the user for the calories (from the stall's sign or the packaging) instead of letting the model guess; nothing is logged until they answer.
3. **Portion question.** The agent asks at most 3 quick questions ("Regular or large?", "Did it come with an egg?"), shown word for word on the confirm screen and in the chat. The model's guesses from the photo are filled in as defaults. The user can also pick a different dish there if the recognition was wrong.
4. **Packaged food.** Values come from the nutrition label: a photo read by the model as a transcription, or typed in. They can also come from a barcode lookup on Open Food Facts, which is cached per user. Packaged food is never estimated.
5. **Memory** (`Memory` in `models.py`). If the user gives the same answer twice, it becomes their "usual" order, and next time they get one "Same as usual?" question. Corrections to calories teach a personal factor for each dish. Corrections to the dish name ("that was duck rice") are remembered too, whether made before logging or later from My journal.

Every estimate has an uncertainty range of about ±1 SD. It combines the variation within each dish (`cv` column) with how uncertain the portion is: ±20 % when guessed, ±8 % after the user confirms it. Dishes found by the live HPB lookup get ±25 % and a note that allergen information is missing. Calories the user types for an unknown dish get ±10 %.

## HPB SG FoodID (`agent/nutrition/hpb.py`)

Nutrient values come from HPB's [Singapore Food Insights Database (SG FoodID)](https://pphtpc.hpb.gov.sg/web/sgfoodid/tools/food-search). There's no documented public API, so the client calls the same JSON endpoints the website uses. Every response is cached in `data/hpb_cache/` (git-ignored), requests are at least 1 second apart, and the table is synced once instead of queried per meal.

```powershell
uv run python -m agent.nutrition.hpb search "chicken rice"   # try a search
uv run python -m agent.nutrition.hpb map                     # propose matches -> data/hpb_mapping.csv
uv run python -m agent.nutrition.hpb sync                    # reviewed matches -> food_db.csv / addons.csv
```

1. **`map`** searches SG FoodID for each of our dishes and simple add-ons and writes the best match to `data/hpb_mapping.csv`, with the top 3 candidates. Matches scoring at least 0.85 are marked `auto`, weaker ones `review`, and items with no result `skip`.
2. **Review the mapping.** For each `review` row, either pick the right `hpb_crid` from `candidates` (or search the site) and set `status` to `ok`, or set it to `skip`. Spot-check the `auto` rows too. Re-running `map` keeps rows you marked `ok` or `skip`.
3. **`sync`** fetches the details for every `ok`/`auto` row and overwrites kcal, protein, carbs, fat and serving in `food_db.csv` and `addons.csv`. It records the HPB id and source in the `hpb_crid` and `source` columns. Old and new values go to `data/hpb_sync_report.csv`, and the access date goes to `data/hpb_meta.json`. Rows not synced keep `source = approximation (not HPB)`.

Notes:
- HPB values are per HPB's default serving, using total weight including inedible parts (bones etc.). For counted items (satay, prata), HPB's serving is divided by its count, so our values stay per piece.
- In HPB's data `-1` means "Trace" and is stored as 0; `null` means no data.
- The live fallback is on by default. Turn it off with `NUTRITION_AGENT_HPB_LIVE=0`. Tests always run with it off.

**Licence and attribution.** SG FoodID's Terms of Use (section 10) allow using, copying, modifying and redistributing the data, commercially or not. Two conditions apply: show a visible attribution notice with a link to the terms, and don't suggest HPB endorses the app. The app shows HPB's notice in the sidebar, using the date from `data/hpb_meta.json`. Anyone reusing the data has to keep that notice. The wording, which follows HPB's example in the terms, is `ATTRIBUTION` in `agent/nutrition/hpb.py`.

## Training (`agent/training/`)

- **`planner.py`** is rule-based and deterministic. It builds the plan from the user's goal, level, equipment, available days and session length. Splits: full body for 1–3 days, upper/lower for 4, a hybrid for 5, and push/pull/legs ×2 for 6. There is always at least 1 rest day. Training days are spread across the week, and leg days never fall back to back. Plans run in 4-week blocks: 3 progressive weeks (RPE goes up and load rises 2.5 % a week), then a deload week (60 % of the sets at 90 % load).
- **`progression.py`** uses double progression: add the smallest weight increment only when every set reaches the top of the rep range, and never jump more than 10 %. A stall (3 sessions without a better e1RM) cuts the weight by 10 %. After ≥7 days off, sessions restart at 90 %; after ≥14 days, at 80 %. A missed session moves to a free available day only if that keeps a rest day and avoids back-to-back leg days. Otherwise it is skipped, never doubled up. A pain note on a logged set holds progression and refers the user to a physio.
- **`constraints.py`** is an independent checker. It looks for equipment the user doesn't have, too many days or days the user isn't available, no rest day, volume jumps over 20 %, load jumps over 10 %, missing deloads, exercises above the user's level, and back-to-back leg days.

## Linked targets (`agent/targets.py`)

The baseline is Mifflin-St Jeor BMR × a non-exercise activity factor. Training days add the session's cost, and leg or full-body days cost more. The goal factor (cut ×0.8, maintain ×1.0, bulk ×1.1) is applied per day. Protein is g/kg by goal (2.2 on a cut, 1.6 on maintain, 1.8 on a bulk), plus 0.2 g/kg on leg days. The weight used for protein is capped at BMI 27. There are calorie safety floors of 1,500 kcal (male) and 1,200 kcal (female).

## Meal plan (`agent/nutrition/meal_plan.py`, `meal_plan_ai.py`)

The plan covers 7 days. Cost counts perishables as whole packs and pantry staples by the share used. Budget, allergies and diet are hard constraints; calorie and protein targets are soft. The `check_meal_plan` checker verifies every plan independently, whichever planner made it.

**AI planner (default when there's a key).** The model suggests the meals; code does the maths and enforces the rules:
1. **Filter.** Foods the user can't eat (allergies, diet, dislikes) are removed from the menu before the model sees it. The response schema only accepts ids from that menu, and requires all 7 days with breakfast, lunch and dinner, so the model can't name an excluded food or return a short week.
2. **Propose.** The model writes the week: home meals as grocery ids + grams (`groceries.csv`), hawker meals as dish ids + quantities (`food_db.csv`, HPB values). The menu shows prices and S$ per 10 g protein.
3. **Calculate and tune.** Calories, protein and cost are calculated from the data, never taken from the model. Home portions are scaled (0.75x to 1.5x) to fit each day's targets, then trimmed if the week is over budget.
4. **Check and revise.** If the checker finds problems, the model gets them as specific numbers (e.g. "S$31 over budget; you used 21 perishables; Fri: 84 g protein vs 144 g") and revises once.
5. **Re-arrange.** If the model's week still fails (in testing with gpt-4o-mini this was usually the budget: it used 20+ perishables despite a limit of 8), the rule-based optimiser builds the week from the AI's own meals instead.
6. **Fall back.** If that fails too, the rule-based planner below is used, so a plan never breaks a hard constraint.

The app and plan show which path produced the plan (`planner`: `ai`, `ai_arranged`, `rules_fallback`). One AI plan takes about 30 s (2 requests).

**Rule-based planner (no key, or the fallback).** Built from home recipes (`data/recipes.json`) and hawker dishes. Allergen and diet filters run **before** optimisation, so an excluded food can never be picked. It samples meal combinations, searches portion sizes with numpy, and trims portions if the budget can't be met.

## Safety (`agent/safety.py`)

Every message is screened before the LLM sees it:
- **Emergency signs** (chest pain, fainting, anaphylaxis) get a 995 / A&E message, and the LLM isn't called.
- **Eating-disorder signals** get a helpline referral and no targets.
- **Pain or injury, health conditions or medication, pregnancy or postpartum, and under-18s** get a referral to a professional, and the LLM is told not to give medical advice.

Allergen warnings appear on any logged dish that usually contains one of the user's allergens.

## Evaluation (`eval/`)

```powershell
uv run python -m eval.macro_eval              # model alone vs. full pipeline (needs API key)
uv run python -m eval.plan_eval               # constraint check over 300 random profiles (offline)
uv run python -m eval.plan_eval --llm 30      # + 30 plans written directly by the LLM, as a baseline
uv run python -m eval.plan_eval --meal-llm 30 # meal plans: rules vs AI alone vs AI + checks (needs API key)
```

**Macro error** uses `eval/meals.jsonl`: 28 hawker meals and 8 packaged foods. Three systems get the same input:
- `model_only` asks the model "How many calories is this?" directly.
- `pipeline_auto` is recognise → database, using the model's own portion guess.
- `pipeline_full` adds the user's answers (simulated from the ground truth) and reads the label for packaged food.

The script reports MAE for kcal, protein, carbs and fat, MAPE, % within 20 %, and how often the truth falls inside the stated range. Results are saved to `eval/results/`. `--offline` only smoke-tests the harness: the text parser plus the database is circular against database ground truth.

**To use real photos**, put them in `eval/photos/` and set `"image": "photos/xxx.jpg"` (and `"label_image"` for labels) on each case. When a case has a photo, both systems get the photo instead of the text.

**Plan constraints** (seed 7, 300 profiles, rule-based planner):

| system | plans with hard violations | notes |
|---|---|---|
| training: rule planner | 0 % | 0 back-to-back leg days |
| progression steps (900) | 0 % | no load jump over 10 % |
| meal plans | 0 % | no allergen, diet or budget violations. Soft misses: protein under 85 % of target on ~22 % of days, kcal more than 15 % off on ~14 % of days (mostly tight budgets on a cut) |

## Data caveats

- **kcal and macros in `data/food_db.csv` come from HPB SG FoodID** (the `source` column names the HPB id, data source and year) for every dish except `nasi_lemak_basic` and `hainanese_curry_rice`, which HPB doesn't list as such. Those two, and the add-ons HPB has no single entry for (extra chicken, less gravy, extra sambal, tau kwa, siew dai...), are our own approximations, marked `approximation (not HPB)`.
- **Some matches are judgement calls.** 52 matches were accepted automatically (score ≥ 0.85) and 27 were picked by hand; see `data/hpb_mapping.csv`. For chilli crab, oyster omelette, sambal kangkong and teh tarik, HPB's serving was scaled to a plate or cup by an estimated factor (the `factor` column). `data/hpb_sync_report.csv` shows each value before and after the sync; several changed a lot (char kway teow 738 → 974 kcal, laksa 634 → 417).
- Price, allergen and `contains` tags are ours, not HPB's. They describe typical recipes, and stalls vary, so the agent says "usually contains".
- **Live HPB matches use HPB's default serving, which is sometimes small** (e.g. fish head curry is "1 scoop = 100 g"). The serving is shown in the note, so check it before confirming.
- **The 8 packaged-food labels in `eval/meals.jsonl` are illustrative values**, not photographed labels (`"illustrative_label": true`).
- Hawker and grocery prices are our own rough estimates (SGD), not live prices.

## Layout

```
agent/
  config.py  models.py  storage.py  llm.py  safety.py  targets.py  coach.py
  nutrition/  food_db.py  recognition.py  estimator.py  meal_log.py  meal_plan.py  meal_plan_ai.py  hpb.py
  training/   exercises.py  planner.py  progression.py  constraints.py
data/   food_db.csv  addons.csv  groceries.csv  recipes.json  exercises.csv
        hpb_mapping.csv  hpb_sync_report.csv  hpb_meta.json   (users/ and hpb_cache/ are git-ignored)
eval/   meals.jsonl  macro_eval.py  plan_eval.py
tests/  112 tests, run offline (HPB and the model are faked)
app.py (Streamlit)   main.py (CLI chat)
```
