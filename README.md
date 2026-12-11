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

The evaluation scripts are described under [Evaluation](#evaluation).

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

## How it works

- **Meals.** The model only recognises the dish. Calories and macros come from HPB's SG FoodID data (`data/food_db.csv`), adjusted by up to three quick portion questions. Packaged food uses the nutrition label or a barcode lookup on [Open Food Facts](https://world.openfoodfacts.org). Every estimate shows a range, and the app remembers your usual orders and corrections.
- **Training.** A rule-based plan from your goal, level, equipment and available days, in 4-week blocks with a lighter deload week. Weights only go up when every set reaches the top of the rep range, and never by more than 10 %.
- **Targets.** Daily calories and protein follow the plan: more on training days, more protein on leg days.
- **Meal plan.** The model suggests a week of meals, code calculates the cost and nutrients and checks budget, allergies and diet. If the checks keep failing, a rule-based planner takes over.
- **Safety.** Messages about pain, health conditions, pregnancy, eating disorders or emergencies are caught by a keyword screen before the model sees them, and the user is referred to a professional.

The design and the evaluation results are described in `Documentation.pdf` and `Evaluation.pdf` in our submission.

## Evaluation

```powershell
uv run python -m eval.macro_eval              # model alone vs. our pipeline (needs API key)
uv run python -m eval.plan_eval               # constraint check over 300 random profiles (offline)
uv run python -m eval.plan_eval --llm 30      # + 30 training plans written by the LLM alone, as a baseline
uv run python -m eval.plan_eval --meal-llm 30 # meal plans: rules vs AI alone vs AI + checks (needs API key)
```

Results are saved to `eval/results/`. The test meals are in `eval/meals.jsonl`.

## Data and licence

- Nutrient data comes from the Health Promotion Board's [Singapore Food Insights Database (SG FoodID)](https://pphtpc.hpb.gov.sg/web/sgfoodid/tools/food-search), used under its Terms of Use (section 10). The app shows HPB's attribution notice in the sidebar (text in `ATTRIBUTION`, `agent/nutrition/hpb.py`). HPB does not endorse this project.
- Two dishes and some add-ons HPB doesn't list are our own approximations (marked in the `source` column of `data/food_db.csv`).
- Prices and allergen tags are our own estimates, not HPB data.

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
