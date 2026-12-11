"""Streamlit UI.  Run:  uv run streamlit run app.py"""

from __future__ import annotations

import html
from datetime import date, timedelta
from urllib.parse import quote
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from agent import config
from agent.coach import Coach
from agent.models import ALLERGENS, DIETS, WEEKDAYS, Prescription, Profile, SetLog
from agent.nutrition.estimator import MealPipeline
from agent.nutrition.food_db import PORTION_FACTORS, load_db
from agent.nutrition.hpb import HPBClient, attribution
from agent.nutrition.meal_log import day_summary, week_summary
from agent.nutrition.meal_plan import check_meal_plan, generate_meal_plan, load_groceries
from agent.nutrition.meal_plan_ai import ai_meal_plan
from agent.nutrition.recognition import OfflineRecogniser, OpenAIRecogniser
from agent.safety import screen
from agent.storage import UserStore
from agent.targets import week_targets
from agent.training.constraints import check_training_plan
from agent.training.exercises import EQUIPMENT, load_exercises
from agent.training.planner import TIMED, generate_plan
from agent.training.progression import (
    gap_factor, missed_sessions, next_session, recommend, reschedule_missed, sessions_for,
)

LOGO = Path(__file__).parent / "assets" / "logo.png"
st.set_page_config(page_title="EatLift - nutrition and training coach", page_icon=str(LOGO), layout="wide")
st.sidebar.image(str(LOGO), width="stretch")
st.sidebar.markdown("<div class='el-brand'>EatLift</div>", unsafe_allow_html=True)

# --------------------------------------------------------------------------- calendar (always open)
def _shift_month(k: int) -> None:
    m = st.session_state.cal_month
    y, mo = divmod(m.year * 12 + m.month - 1 + k, 12)
    st.session_state.cal_month = date(y, mo + 1, 1)


def _pick_day(key: str) -> None:
    d = st.session_state.get(key)
    if d:
        st.session_state.today = d
        st.session_state.cal_month = d.replace(day=1)


def _back_to_today() -> None:
    st.session_state.today = date.today()
    st.session_state.cal_month = date.today().replace(day=1)


st.session_state.setdefault("today", date.today())
st.session_state.setdefault("cal_month", st.session_state.today.replace(day=1))
today: date = st.session_state.today
month = st.session_state.cal_month
first = month - timedelta(days=(month.weekday() + 1) % 7)  # weeks start on Sunday
grid = [first + timedelta(days=i) for i in range(42)]
if grid[35].month != month.month:
    grid = grid[:35]
with st.sidebar.container(key="cal"):
    c = st.columns([1, 5, 1], vertical_alignment="center", gap="small")
    c[0].button("←", key="cal_prev", on_click=_shift_month, args=(-1,), help="Previous month")
    c[1].markdown(f"<div class='el-cal-title'>{month:%B %Y}</div>", unsafe_allow_html=True)
    c[2].button("→", key="cal_next", on_click=_shift_month, args=(1,), help="Next month")
    st.markdown("<div class='el-cal-head'>" + "".join(f"<span>{d}</span>" for d in "SMTWTFS") + "</div>",
                unsafe_allow_html=True)
    pick_key = f"cal_{month:%Y%m}"
    st.pills("Day", grid, key=pick_key, default=today if today in grid else None, label_visibility="collapsed", required=True,
             format_func=lambda d: str(d.day), on_change=_pick_day, args=(pick_key,), width="stretch")
    # fade the days of the previous / next month, mark the real today
    css = [f".st-key-cal [data-testid='stButtonGroup'] button:nth-of-type({i + 1}){{opacity:.35}}"
           for i, d in enumerate(grid) if d.month != month.month]
    if date.today() in grid:
        css.append(f".st-key-cal [data-testid='stButtonGroup'] button:nth-of-type({grid.index(date.today()) + 1}) p"
                   "{text-decoration:underline;text-underline-offset:3px}")
    st.markdown("<style>" + "".join(css) + "</style>", unsafe_allow_html=True)
    if today != date.today():
        st.button(f"Back to today ({date.today():%d %b})", key="cal_today", on_click=_back_to_today, type="tertiary")

# --------------------------------------------------------------------------- state
profile_box = st.sidebar.expander("Profile", expanded=False)
user_id = profile_box.text_input("User data", value="demo",
                                 help="Each user has their own profile, food log, training plan and remembered "
                                      "corrections, saved in data/users/<user>.json.")
try:
    store = UserStore(user_id)
except ValueError as e:
    st.sidebar.error(str(e))
    st.stop()

llm = None
if config.has_openai_key():
    from agent.llm import OpenAILLM

    llm = OpenAILLM()
else:
    st.sidebar.warning("No OPENAI_API_KEY: photo recognition and chat are off. Text logging, plans and "
                       "tracking work offline.")

recogniser = OpenAIRecogniser(llm) if llm else OfflineRecogniser()
hpb = HPBClient() if config.hpb_live() else None
pipeline = MealPipeline(recogniser, memory=store.memory, allergies=store.profile.allergies, hpb=hpb)
db = load_db()

# --------------------------------------------------------------------------- profile
with profile_box:
    p = store.profile
    with st.form("profile"):
        c1, c2 = st.columns(2)
        sex = c1.selectbox("Sex", ["male", "female"], index=["male", "female"].index(p.sex))
        age = c2.number_input("Age", 10, 100, p.age)
        height = c1.number_input("Height (cm)", 120.0, 230.0, float(p.height_cm))
        weight = c2.number_input("Weight (kg)", 30.0, 250.0, float(p.weight_kg))
        activity = st.selectbox("Daily activity (outside the gym)", ["sedentary", "light", "active"],
                                index=["sedentary", "light", "active"].index(p.activity))
        goal = st.selectbox("Body goal", ["cut", "maintain", "bulk"], index=["cut", "maintain", "bulk"].index(p.goal))
        st.markdown("**Training**")
        tgoal = st.selectbox("Training goal", ["strength", "hypertrophy", "general"],
                             index=["strength", "hypertrophy", "general"].index(p.training_goal))
        level = st.selectbox("Level", ["beginner", "intermediate", "advanced"],
                             index=["beginner", "intermediate", "advanced"].index(p.level))
        equipment = st.multiselect("Equipment", EQUIPMENT, default=p.equipment)
        days = st.multiselect("Available days", WEEKDAYS, default=p.available_days)
        dpw = st.slider("Sessions per week", 1, 6, p.days_per_week)
        minutes = st.slider("Minutes per session", 20, 120, p.session_minutes, step=5)
        st.markdown("**Food**")
        allergies = st.multiselect("Allergies", ALLERGENS, default=p.allergies)
        diet = st.selectbox("Diet", DIETS, index=DIETS.index(p.diet) if p.diet in DIETS else 0)
        dislikes = st.text_input("Dislikes (comma separated)", ", ".join(p.dislikes))
        budget = st.number_input("Weekly food budget (S$)", 20.0, 500.0, float(p.weekly_food_budget_sgd), step=5.0)
        hawker = st.slider("Hawker meals per week (in meal plan)", 0, 7, p.hawker_meals_per_week)
        if st.form_submit_button("Save profile"):
            store.state.profile = Profile(
                name=p.name, sex=sex, age=int(age), height_cm=height, weight_kg=weight, activity=activity, goal=goal,
                training_goal=tgoal, level=level, equipment=equipment or ["bodyweight"], available_days=days or ["Mon"],
                days_per_week=dpw, session_minutes=minutes, allergies=allergies, diet=diet,
                dislikes=[d.strip() for d in dislikes.split(",") if d.strip()], weekly_food_budget_sgd=budget,
                hawker_meals_per_week=hawker)
            store.save()
            st.success("Saved")
            st.rerun()
    if store.profile.age < 18:
        st.info(screen("", store.profile.age).message)

st.sidebar.divider()
if (notice := attribution()) is not None:
    st.sidebar.caption(notice)
else:
    st.sidebar.caption("Food values are approximations; run the HPB sync (see README) for official values.")

# Training tab: responsive cards (wrap onto more rows on narrow screens instead of squeezing).
TRAIN_CSS = """<style>
.el-grid{display:grid;gap:.6rem;margin:.2rem 0 1rem}
.el-cards{grid-template-columns:repeat(auto-fill,minmax(210px,1fr))}
.el-week{grid-template-columns:repeat(auto-fill,minmax(135px,1fr))}
.el-card,.el-day{border:1px solid rgba(128,128,128,.35);border-radius:.6rem;padding:.65rem .8rem}
.el-day{min-height:7.2rem}
.el-rest{opacity:.6;border-style:dashed}
.st-key-train_week,.st-key-train_week [data-testid="stButtonGroup"]{width:100% !important}
.st-key-train_week [role=radiogroup]{flex-wrap:nowrap !important;width:100% !important;max-width:100% !important}
.st-key-train_week [role=radiogroup]>button{flex:1 1 0 !important;min-width:0 !important;padding:.3rem .15rem !important}
.st-key-train_week [role=radiogroup]>button p{white-space:nowrap;overflow:hidden;text-overflow:clip}
.st-key-missed_box{background:rgba(255,227,18,.1);color:#926C05;border-radius:.5rem;padding:.75rem 1rem;margin:.2rem 0 .6rem}
.st-key-missed_box p{color:#926C05;margin:0}
.st-key-missed_box{flex-wrap:nowrap !important}
.st-key-missed_box>[data-testid="stElementContainer"]:first-child{flex:1 1 auto !important;width:auto !important;min-width:0}
.st-key-missed_box>[data-testid="stElementContainer"]:not(:first-child){flex:0 0 auto !important}
.st-key-missed_box button{white-space:nowrap;background:#FFFDF5;border-color:rgba(146,108,5,.35)}
.st-key-missed_box button p{color:#5C4503}
.st-key-missed_box button:hover{border-color:#926C05}
/* the two training expanders: a darker green panel */
:is(.st-key-t_hist,.st-key-plan_settings) details{background:#D3EAD1;border-color:#A9C8A6 !important}
:is(.st-key-t_hist,.st-key-plan_settings) summary:hover{background:#C6E1C4}
.st-key-tweek{display:grid !important;align-items:stretch !important;grid-template-columns:repeat(7,minmax(0,1fr));gap:.4rem !important;margin:.2rem 0 1rem}
@media (max-width:640px){.st-key-tweek{grid-template-columns:repeat(auto-fill,minmax(110px,1fr))}}
/* seven narrow cards in one row: tighter text, "Details" gets its own strip at the bottom */
.st-key-tweek .el-day{padding:.5rem .55rem 1.5rem}
.st-key-tweek .el-date{font-size:.76rem;margin-bottom:.3rem}
.st-key-tweek .el-name{font-size:.92rem;line-height:1.2;margin-bottom:.3rem}
.st-key-tweek .el-badge{font-size:.64rem;padding:.02rem .35rem;margin:0 .15rem .15rem 0}
.st-key-tweek .el-meta{font-size:.7rem;line-height:1.3}
[class*="st-key-tday_"]{min-width:0;width:auto !important;position:relative;gap:0}
[class*="st-key-tday_"] .el-day{height:auto !important;flex:1 1 auto;min-height:7rem;box-sizing:border-box}
[class*="st-key-tday_"] [data-testid="stMarkdownContainer"]{margin-bottom:0 !important}
[class*="st-key-topen_"]{position:absolute;inset:0;width:100% !important;z-index:3}
[class*="st-key-topen_"] div,[class*="st-key-topen_"] [data-testid="stTooltipHoverTarget"],
[class*="st-key-topen_"] .stTooltipIcon{width:100%;height:100%}
/* every card fills its grid cell, so all seven are as tall as the tallest */
[class*="st-key-tday_"] div:not(.el-day):not(.el-day *):not([class*="st-key-topen_"]):not([class*="st-key-topen_"] *){display:flex;flex-direction:column;flex:1 1 auto;height:auto}
[class*="st-key-topen_"] button div{width:auto;height:auto}
[class*="st-key-topen_"] button{width:100%;height:100%;min-height:100%;background:transparent;border:none;
  box-shadow:none;border-radius:.6rem;display:flex;align-items:flex-end;justify-content:flex-end;
  padding:.45rem .7rem;color:#4E634E}
[class*="st-key-topen_"] button{position:relative}
[class*="st-key-topen_"] button p{font-size:.7rem;font-weight:700;position:absolute;right:.55rem;bottom:.35rem;margin:0}
[class*="st-key-topen_"] button:hover{background:rgba(78,99,78,.08);color:#1B261B}
[class*="st-key-topen_"] button:focus:not(:focus-visible){background:transparent}
.el-today{border-color:#4E634E;box-shadow:inset 0 0 0 1px #4E634E}
.el-value{font-weight:600;font-size:1.05rem;margin:.15rem 0}
.el-date{font-size:.85rem;margin-bottom:.4rem}
.el-name{font-weight:600;margin-bottom:.3rem}
.el-meta{font-size:.8rem;opacity:.72;margin-top:.3rem}
.el-badge{display:inline-block;font-size:.72rem;padding:.05rem .45rem;border-radius:.4rem;margin-right:.2rem}
.el-upper{background:rgba(28,131,225,.18);color:#1c83e1}
.el-legs{background:rgba(232,137,12,.18);color:#e8890c}
.el-full{background:rgba(128,61,245,.18);color:#8f5cf7}
.el-done{background:rgba(33,195,84,.18);color:#21c354}
.el-missed{background:rgba(255,43,43,.16);color:#ff4b4b}
.el-now{background:rgba(78,99,78,.16);color:#4E634E}
</style>"""


def esc(text) -> str:
    return html.escape(str(text))


# --------------------------------------------------------------------------- "+": log a meal or a training
PLUS_CSS = """<style>
/* side panel calendar: 7 equal day buttons per row */
.st-key-cal{gap:.35rem}
.el-cal-title{text-align:center;font-weight:700;font-size:1.05rem}
.st-key-cal .stButton button{border:none;background:transparent;min-height:2rem;padding:0 .4rem}
.el-cal-head{display:grid;grid-template-columns:repeat(7,1fr);text-align:center;font-size:.8rem;font-weight:600;opacity:.7}
.st-key-cal [data-testid="stButtonGroup"]>div{display:grid !important;grid-template-columns:repeat(7,1fr);gap:.25rem}
.st-key-cal [data-testid="stButtonGroup"] button{width:100%;min-width:0;min-height:2.1rem;padding:0;border-radius:.5rem;
  border:none;background:transparent;color:#C8F0C2;font-weight:500;justify-content:center}
.st-key-cal [data-testid="stButtonGroup"] button:hover{background:#1E1E1E}
.st-key-cal [data-testid="stButtonGroup"] button[aria-checked="true"],
.st-key-cal [data-testid="stButtonGroup"] button[kind*="Active"]{background:#4E634E !important;color:#F2FFF2 !important;font-weight:700}
/* date picker: one dark look everywhere (Streamlit mixes the panel's background with the page's text colour) */
[data-testid="stDateInputCalendar"]{background:#1E1E1E !important;color:#F2FFF2}
[data-testid="stDateInputCalendar"] button,[data-testid="stDateInputCalendar"] th,
[data-testid="stDateInputCalendar"] svg{color:#F2FFF2 !important;fill:currentColor}
[data-testid="stDateInputCalendar"] [role="gridcell"]>div{color:#C8F0C2 !important;font-weight:500}
[data-testid="stDateInputCalendar"] [role="gridcell"]>div[data-hovered="true"]{background:#2E3A2E !important}
[data-testid="stDateInputCalendar"] [role="gridcell"]>div[data-selected="true"]{background:#4E634E !important;
  color:#F2FFF2 !important;font-weight:700}
[data-testid="stDateInputCalendar"] [role="gridcell"]>div[data-outside-month="true"]{opacity:.35}
[data-testid="stSidebar"] [data-testid="stImage"] img{width:78% !important;margin:0 auto;display:block}  /* logo */
.st-key-day_box,[class*="st-key-wk_"]{border-radius:1rem !important;padding:1.1rem 1.4rem}
.el-brand{font-size:2.6rem;font-weight:800;letter-spacing:-.02em;line-height:1;text-align:center;margin:-.4rem 0 1.8rem}
[data-testid="stMetricValue"]{font-weight:600}
button[data-baseweb="tab"] p{font-weight:600}
.el-card b,.el-day b{font-weight:700}
[data-testid="stSidebar"] [data-testid="stMultiSelectTagsContainer"] span{color:#1B261B}  /* chips are light green there */
:is(.st-key-plus_btn,.st-key-plus_x) button{width:3.4rem;height:3.4rem;min-height:3.4rem;border-radius:50%;padding:0;font-size:2rem;
  line-height:1;background:#4E634E;color:#fff;border:none;box-shadow:0 2px 8px rgba(0,0,0,.25)}
:is(.st-key-plus_btn,.st-key-plus_x) button:hover,:is(.st-key-plus_btn,.st-key-plus_x) button:focus{background:#3d4f3d;color:#fff}
:is(.st-key-plus_btn,.st-key-plus_x) button{position:relative}
:is(.st-key-plus_btn,.st-key-plus_x) button>div{position:absolute;inset:0;margin:0;padding:0;display:flex;align-items:center;justify-content:center}
:is(.st-key-plus_btn,.st-key-plus_x) button>div *{margin:0;padding:0}
:is(.st-key-plus_btn,.st-key-plus_x) button p{font-size:2.2rem;font-weight:300;line-height:1;margin:0;transition:transform .2s}
.st-key-plus_x button p{transform:rotate(45deg)}  /* + turns into x */
.st-key-plus{flex-wrap:nowrap !important;column-gap:.6rem !important}
.st-key-plus>[data-testid="stElementContainer"]:first-child{flex:0 1 auto !important;width:auto !important;min-width:0}  /* day title, then + */
.st-key-plus>[data-testid="stElementContainer"]:not(:first-child){flex-shrink:0 !important}
.st-key-plus .el-daytitle{display:flex;align-items:baseline;gap:.7rem;white-space:nowrap;min-width:0}
.el-bigdate{font-size:2.4rem;font-weight:800;letter-spacing:-.02em;line-height:1.1;color:#1B261B}
.el-daysub{font-size:1.05rem;font-weight:600;color:#4E634E;overflow:hidden;text-overflow:ellipsis;min-width:0}
.st-key-plus>[data-testid="stElementContainer"]:first-child [data-testid="stMarkdownContainer"]{margin-bottom:0 !important}
/* the two options next to the +: light green pills with a dark icon circle, sliding in */
.st-key-plus :is(.st-key-open_meal,.st-key-open_train){animation:el-pop .22s ease-out both}
.st-key-plus .st-key-open_train{animation-delay:.06s}
@keyframes el-pop{from{opacity:0;transform:translateX(-10px)}to{opacity:1;transform:none}}
.st-key-plus :is(.st-key-open_meal,.st-key-open_train) button{height:3.4rem;min-height:3.4rem;border-radius:999px;
  padding:0 1rem 0 .45rem;background:#DCEFDB;border:none;box-shadow:0 1px 3px rgba(0,0,0,.14);color:#1B261B;
  gap:0;transition:background .15s,box-shadow .15s}
.st-key-plus :is(.st-key-open_meal,.st-key-open_train) button:hover{background:#C8E3C6;box-shadow:0 2px 6px rgba(0,0,0,.16);color:#1B261B}
.st-key-plus :is(.st-key-open_meal,.st-key-open_train) button:focus:not(:focus-visible){background:#DCEFDB;color:#1B261B}
.st-key-plus :is(.st-key-open_meal,.st-key-open_train) [data-testid="stIconMaterial"]{width:2.4rem !important;
  height:2.4rem !important;min-width:2.4rem;flex-shrink:0;border-radius:50%;background:#4E634E;color:#F2FFF2 !important;
  display:inline-flex !important;align-items:center;justify-content:center;font-size:1.3rem !important;margin:0 !important;
  line-height:1}
.st-key-plus :is(.st-key-open_meal,.st-key-open_train) button p{font-size:1rem;font-weight:600;margin:0}
.st-key-plus :is(.st-key-open_meal,.st-key-open_train) :has(>[data-testid="stIconMaterial"]){width:auto !important;
  height:auto !important;display:inline-flex;margin:0 .5rem 0 0 !important}
</style>"""


def flash(kind: str, text: str) -> None:
    """Message shown at the top of the page after a dialog closes."""
    st.session_state.setdefault("flash", []).append((kind, text))


def yes_no(text: str, default, key: str) -> bool:
    return st.radio(text, ["yes", "no"], index=0 if default in (True, "yes") else 1, horizontal=True, key=key) == "yes"


def label_fields(i: int, f, check: bool) -> dict:
    """The numbers read from the label, editable: returns only what the user changed."""
    if check:
        st.warning("Check these numbers against the pack before logging: part of the label was hard to read "
                   "or the numbers don't add up.", icon="⚠️")
    per100 = f.kcal_per_100 is not None or f.kcal_per_serving is None
    basis = "per_100" if per100 else "per_serving"
    st.caption(f"Read from the label, per {'100 ' + f.unit if per100 else 'serving'}. Correct anything that's wrong; "
               "empty means the label doesn't list it.")
    tag = abs(hash(f.model_dump_json())) % 10**8  # new reading -> fresh inputs
    fields = [("kcal", f"kcal_{basis}"), ("Protein g", f"protein_{basis}"), ("Carbs g", f"carbs_{basis}"),
              ("Fat g", f"fat_{basis}"), (f"Serving {f.unit}", "serving_size"), (f"Pack {f.unit}", "package_size")]
    changed = {}
    for col, (name, field) in zip(st.columns(len(fields)), fields):
        old = getattr(f, field)
        v = col.number_input(name, 0.0, 10000.0, value=None if old is None else float(old), key=f"lf{i}_{field}_{tag}")
        if v != old and not (v is not None and old is not None and abs(v - old) < 1e-9):
            changed[field] = v
    return changed


def confirm_item(i: int, it) -> dict:
    """The quick questions for one item of the draft ('Regular or large?', 'With egg?'), as the pipeline asks them."""
    a: dict = {}
    with st.container(border=True):
        st.markdown(f"**{it.label}** · ~{it.macros.kcal:.0f} kcal" if it.macros.kcal else f"**{it.label}**")
        for n in it.notes:
            st.caption(n)
        if it.source in ("label", "barcode"):
            f = it.label_facts
            if f is not None:
                a["facts"] = label_fields(i, f, it.label_check)
            for q in it.questions:
                if q.key == "amount":
                    a["amount"] = st.number_input(q.text, 0.0, 5000.0, float(q.default or 100), key=f"amt{i}")
            return a
        if it.source == "unknown":
            c = st.columns(2)
            a["kcal"] = c[0].number_input(it.questions[0].text, 0.0, 5000.0, 0.0, step=10.0, key=f"k{i}",
                                          help="Leave at 0 to skip this item.")
            a["protein_g"] = c[1].number_input("Protein in g (if you know it)", 0.0, 300.0, 0.0, key=f"kp{i}")
            return a
        options = [m.dish.id for m in db.search(it.recognised_as or it.label, k=6)]
        if it.db_id not in options:
            options.insert(0, it.db_id)
        chosen = st.selectbox("Is this the right dish?", options, index=options.index(it.db_id), key=f"dish{i}",
                              format_func=lambda d: f"{db.get(d).name} ({db.get(d).serving_desc})")
        if chosen != it.db_id:
            a["db_id"] = chosen
        dish = db.get(chosen)
        qs = it.questions if chosen == it.db_id else pipeline.detail_questions(it, chosen)
        usual = next((q for q in qs if q.key == "usual"), None)
        if usual:
            a["usual"] = "yes" if yes_no(usual.text, usual.default, f"u{i}") else "no"
            qs = pipeline.detail_questions(it, chosen) if a["usual"] == "no" else []
        if not qs:
            return a
        addons: dict[str, bool] = {}
        for q in qs:
            if q.key == "portion":
                a["portion"] = st.radio(q.text, list(PORTION_FACTORS), index=list(PORTION_FACTORS).index(q.default),
                                        horizontal=True, key=f"p{i}_{chosen}", format_func=lambda x: x.replace("_", " "))
            elif q.key == "quantity":
                a["quantity"] = st.number_input(q.text, 0.0, 50.0, float(q.default), step=1.0, key=f"q{i}_{chosen}")
            elif q.key.startswith("addon:"):
                addons[q.key[6:]] = yes_no(q.text, q.default, f"a{i}_{chosen}_{q.key}")
        rest = [x for x in dish.addons if x not in addons]
        if rest:
            more = st.multiselect("Anything else with it?", rest, default=[x for x in it.addons if x in rest],
                                  format_func=lambda x: db.addons[x].label if x in db.addons else x, key=f"m{i}_{chosen}")
            addons |= {x: x in more for x in rest}
        a["addons"] = addons
        if it.used_memory:
            st.caption("Answers pre-filled from your usual order.")
    return a


@st.dialog("Log a meal", width="large")
def meal_dialog() -> None:
    mode = st.radio("Input", key="m_mode", options=["Photo", "Describe it", "Packaged food (label / barcode)"], horizontal=True)
    meal = st.selectbox("Meal", ["breakfast", "lunch", "dinner", "snack"], index=1, key="m_meal")
    if mode == "Photo":
        img = st.file_uploader("Meal photo", type=["jpg", "jpeg", "png", "webp"], key="m_img")
        hint = st.text_input("Optional hint (e.g. 'from the stall at Maxwell')")
        if st.button("Analyse photo", disabled=img is None or llm is None):
            st.session_state.est_input = {"text": hint or None, "image": img.getvalue()}
            st.session_state.est = pipeline.analyse(**st.session_state.est_input)
    elif mode == "Describe it":
        text = st.text_input("e.g. 'large chicken rice with egg and kopi'")
        if st.button("Analyse", disabled=not text):
            st.session_state.est_input = {"text": text, "image": None}
            st.session_state.est = pipeline.analyse(text=text)
    else:
        c1, c2 = st.columns(2)
        label_img = c1.file_uploader("Photo of the nutrition label", type=["jpg", "jpeg", "png", "webp"])
        label_text = c1.text_area("...or type the label",
                                  placeholder="Brand drink | per 100ml: energy 52 kcal, protein 2.6g, carbohydrate 6.8g, "
                                              "fat 1.6g | serving 250ml | pack 250ml")
        barcode = c2.text_input("Barcode digits (looked up on Open Food Facts)")
        if st.button("Read label", disabled=not (label_img or label_text or barcode)):
            st.session_state.est_input = None
            if label_img and llm is None:
                st.error("Reading a label photo needs an OpenAI key - type the values instead.")
            else:
                st.session_state.est = pipeline.analyse(
                    label_text=label_text or None, label_image=label_img.getvalue() if label_img else None,
                    barcode=barcode or None)

    est = st.session_state.get("est")
    if est is not None:
        waiting = [it for it in est.items if it.source in ("label", "barcode") and it.label_facts is None]
        if waiting and not st.session_state.get("est_input"):  # barcode not found and no label given
            st.warning(" ".join(n for it in waiting for n in it.notes))
            return
        if waiting:
            # The model thought it was packaged food. A cooked meal in a box or tray can look like that.
            st.info("This looks like **packaged food**, so the numbers should come from its nutrition label: "
                    "switch to *Packaged food (label / barcode)* above. Is it a cooked meal instead?")
            if st.button("It's a cooked meal: recognise the dishes", key="m_not_packaged"):
                st.session_state.est = pipeline.analyse(**st.session_state.est_input, not_packaged=True)
                st.rerun(scope="fragment")
            return
        if not est.items:
            st.warning("No dish recognised in the photo. Try *Describe it* above (e.g. 'chicken rice with egg').")
            return
        if all(it.source in ("label", "barcode") for it in est.items):
            st.markdown("**Draft estimate**: from the nutrition label, not guessed. Check the numbers, then log it.")
        else:
            st.markdown("**Draft estimate**: from the database, not guessed. Answer the quick questions, then log it.")
        for it in est.items:
            for w_ in it.allergen_warnings:
                st.error(w_)
        answers = {i: confirm_item(i, it) for i, it in enumerate(est.items)}
        if st.button("Confirm and log", type="primary", key="m_log"):
            final = pipeline.finalize(est, answers)
            entries = pipeline.to_entries(final, today, meal)
            for e in entries:
                store.add_food(e)
            store.save()
            st.session_state.est = None
            if entries:
                flash("success", f"Logged {len(entries)} item(s) for {meal}:\n\n"
                      + "\n".join(f"- {e.description}: ~{e.macros.kcal:.0f} kcal" for e in entries))
            for it in final.items:
                if it.source == "unknown":
                    flash("warning", f"{it.label} was not logged: no calories given.")
                for w in it.allergen_warnings:
                    flash("error", w)
            st.rerun()  # closes the dialog; the journal shows the new entries



def training_prescriptions() -> tuple[list[str], dict]:
    """Exercises to offer (next session's first) and their prescriptions; the whole library without a plan."""
    plan, log = store.state.plan, store.state.training_log
    n = next_session(plan, log, today) if plan else {"session": None}
    sessions = ([n["session"]] if n["session"] else [])
    if plan:
        sessions += (plan.week_for(today) or plan.weeks[0]).sessions + [s_ for w in plan.weeks for s_ in w.sessions]
    rx: dict = {}
    for s_ in sessions:
        for p_ in s_.exercises:
            rx.setdefault(p_.exercise, p_)
    in_plan = list(rx)
    # Every library exercise can be logged too (extra push-ups etc.); they come after the plan's.
    for e in load_exercises():
        rx.setdefault(e.name, Prescription(
            exercise=e.name, pattern=e.pattern, equipment=list(e.equipment), sets=3,
            rep_min=20 if e.name in TIMED else 8, rep_max=45 if e.name in TIMED else 12,
            rpe=7, increment_kg=e.increment_kg, unit="s" if e.name in TIMED else "reps"))
    first = [p_.exercise for p_ in n["session"].exercises] if n["session"] else []
    rest_plan = sorted(set(in_plan) - set(first))
    extra = sorted(set(rx) - set(in_plan))
    return first + rest_plan + extra, rx | {"_next": n, "_in_plan": set(in_plan)}


def sets_text(name: str, v: list) -> str:
    """Identical sets in a row become one group: 6 × 8, or 2 × 8 @ 40 kg, 1 × 6 @ 45 kg."""
    groups: list[list] = []
    for x in v:
        if groups and groups[-1][1:] == [x.reps, x.weight_kg]:
            groups[-1][0] += 1
        else:
            groups.append([1, x.reps, x.weight_kg])
    unit = " s" if name in TIMED else ""
    return ", ".join(f"{n} × {r}{unit}" + (f" @ {w:g} kg" if w else "") for n, r, w in groups)


MACRO_COLORS = {"Protein": "#257de0", "Carbs": "#f47230", "Fat": "#00b894", "Not broken down": "#5f5f5f"}
MEAL_CSS = """<style>
.el-legend{display:flex;flex-wrap:wrap;gap:.4rem 1.1rem;font-size:.85rem;margin:.2rem 0 .4rem}
.el-legend span{display:inline-flex;align-items:center;gap:.35rem}
.el-legend i{width:.7rem;height:.7rem;border-radius:2px;display:inline-block}
.el-meal{text-align:center;font-weight:700;margin-bottom:.35rem}
.el-meal small{font-weight:400;opacity:.75}
.el-macros{text-align:center;font-size:.9rem;margin-top:-.5rem;line-height:1.5}
.el-macros span{white-space:nowrap}
[class*="st-key-ring_"]{position:relative}
[class*="st-key-more_"]{position:absolute;inset:0;width:100% !important;display:flex;align-items:center;justify-content:center;z-index:3;
  pointer-events:none}
[class*="st-key-more_"]>div{width:100%;display:flex;justify-content:center}
[class*="st-key-more_"] button{transform:translateY(-10px);pointer-events:auto;width:162px;height:162px;min-height:162px;border-radius:50%;
  background:transparent;border:none;box-shadow:none;padding:60px 0 0;color:#4E634E}
[class*="st-key-more_"] button p{font-size:.85rem;font-weight:700}
[class*="st-key-more_"] button:hover{background:rgba(78,99,78,.07);color:#1B261B}
[class*="st-key-more_"] button:focus:not(:focus-visible){background:transparent}
.el-macros i{width:.55rem;height:.55rem;border-radius:2px;display:inline-block;margin-right:.25rem}
</style>"""


def meal_donut(entries) -> alt.Chart:
    """One meal: the ring splits its calories into protein / carbs / fat (4 / 4 / 9 kcal per g); total in the middle."""
    ink, muted, surface = "#1B261B", "#4E634E", "#F2FFF2"
    kcal = sum(e.macros.kcal for e in entries)
    g = {k: sum(getattr(e.macros, f) for e in entries) for k, f in
         (("Protein", "protein_g"), ("Carbs", "carbs_g"), ("Fat", "fat_g"))}
    rows = [{"part": k, "grams": round(v), "kcal": v * (9 if k == "Fat" else 4)} for k, v in g.items()]
    rest = kcal - sum(r["kcal"] for r in rows)
    if rest > 0.05 * kcal:  # e.g. calories typed in by hand, without macros
        rows.append({"part": "Not broken down", "grams": None, "kcal": rest})
    df = pd.DataFrame(rows)
    df["share"] = df["kcal"] / max(df["kcal"].sum(), 1)
    df["order"] = range(len(df))
    if kcal <= 0:
        df = pd.DataFrame([{"part": "empty", "kcal": 1, "share": 0, "order": 0, "grams": None}])
    ring = alt.Chart(df).mark_arc(innerRadius=56, outerRadius=78, stroke=surface, strokeWidth=2, cornerRadius=3).encode(
        theta=alt.Theta("kcal:Q", stack=True), order=alt.Order("order:Q"),
        color=alt.Color("part:N", legend=None, scale=alt.Scale(domain=list(MACRO_COLORS) + ["empty"],
                                                               range=list(MACRO_COLORS.values()) + ["#DCEFDB"])),
        tooltip=[alt.Tooltip("part:N", title="Part"), alt.Tooltip("grams:Q", title="Grams"),
                 alt.Tooltip("kcal:Q", title="kcal", format=".0f"), alt.Tooltip("share:Q", title="Of this meal", format=".0%")]
        if kcal > 0 else alt.value(None))
    big = alt.Chart(pd.DataFrame({"t": [f"{kcal:,.0f}" if kcal > 0 else "–"]})).mark_text(
        fontSize=24, fontWeight=700, dy=-16, color=ink).encode(text="t:N")
    small = alt.Chart(pd.DataFrame({"t": ["kcal" if kcal > 0 else "nothing yet"]})).mark_text(
        fontSize=12, dy=7, color=muted).encode(text="t:N")
    return (ring + big + small).properties(height=190)


MEALS = ["breakfast", "lunch", "dinner", "snack"]


def meal_entries(entries, meal: str) -> list:
    return [e for e in entries if e.meal == meal or (meal == "snack" and e.meal not in MEALS)]


def entries_table(entries, with_meal: bool = True) -> pd.DataFrame:
    return pd.DataFrame([{**({"meal": e.meal} if with_meal else {}), "food": e.description, "kcal": e.macros.kcal,
                          "range": f"{e.kcal_low:.0f}-{e.kcal_high:.0f}",
                          **{k: None if f in e.macros_missing else getattr(e.macros, f)  # None = not known
                             for k, f in (("protein", "protein_g"), ("carbs", "carbs_g"), ("fat", "fat_g"))},
                          "source": e.source} for e in entries])


def meal_info_dialog(meal: str) -> None:
    es = meal_entries(day_summary(store.state.food_log, store.profile, today, store.state.plan).entries, meal)

    @st.dialog(f"{meal.capitalize()} · {today:%a %d %b}", width="large")
    def show() -> None:
        c = st.columns(4)
        c[0].metric("**Calories**", f"{sum(e.macros.kcal for e in es):.0f}")
        c[1].metric("**Protein** g", f"{sum(e.macros.protein_g for e in es):.0f}")
        c[2].metric("**Carbs** g", f"{sum(e.macros.carbs_g for e in es):.0f}")
        c[3].metric("**Fat** g", f"{sum(e.macros.fat_g for e in es):.0f}")
        st.dataframe(entries_table(es, with_meal=False), hide_index=True)
        st.caption(f"Range: the true calories are probably between {sum(e.kcal_low for e in es):.0f} and "
                   f"{sum(e.kcal_high for e in es):.0f} kcal. To fix an entry, use *Correct or delete a meal* "
                   "in My journal.")
    show()


def session_rows(sess, deload: bool, log, gap: float) -> pd.DataFrame:
    rows = []
    for p in sess.exercises:
        r = recommend(p, log, gap)
        if p.increment_kg <= 0 or not r.next_weight_kg:
            weight = "Bodyweight" if p.increment_kg <= 0 else "Pick one at RPE ~7"
        else:
            weight = f"{r.next_weight_kg * (0.9 if deload else 1):g} kg"
        hist = sessions_for(p.exercise, log)
        last = ""
        if hist:
            day_, sets_ = hist[-1]
            w = max(x.weight_kg for x in sets_)
            unit = " s" if p.unit == "s" else ""
            last = (f"{w:g} kg × " if w else "") + ", ".join(f"{x.reps}{unit}" for x in sets_) + f" ({day_:%d %b})"
        rows.append({"Exercise": p.exercise, "Sets × reps": p.target.replace(" x ", " × "),
                     "Effort": f"RPE {p.rpe:g}", "Weight": weight, "Last time": last or "-",
                     "Equipment": ", ".join(e for e in p.equipment) or "bodyweight"})
    return pd.DataFrame(rows)


def session_dialog(week_index: int, day: str) -> None:
    plan_, log_ = store.state.plan, store.state.training_log
    wk_ = plan_.weeks[week_index - 1]
    sess = wk_.session_on(day)
    if sess is None:
        return
    when = (plan_.start + timedelta(days=7 * (week_index - 1))
            + timedelta(days=(WEEKDAYS.index(day) - plan_.start.weekday()) % 7))
    gap_, _ = gap_factor(log_, today)

    @st.dialog(f"{sess.name.replace(' (legs)', '')} · {when:%a %d %b}", width="large")
    def show() -> None:
        done = when in {x.day for x in log_}
        status = ":green-badge[Done]" if done else ":red-badge[Missed]" if when < today else (
            ":gray-badge[Today]" if when == today else ":gray-badge[Planned]")
        st.markdown(f"{status} &nbsp; Week {week_index}" + (" · :orange-badge[deload]" if wk_.deload else "")
                    + f" · {len(sess.exercises)} exercises · {sess.total_sets} sets · about "
                    f"{store.profile.session_minutes} min")
        st.dataframe(session_rows(sess, wk_.deload, log_, gap_), hide_index=True, width="stretch")
        planned = {p.exercise.lower() for p in sess.exercises}
        extra: dict = {}
        for x in log_:
            if x.day == when and x.exercise.lower() not in planned:
                extra.setdefault(x.exercise, []).append(x)
        if extra:
            st.markdown("**Also done:** " + " &nbsp;·&nbsp; ".join(
                f"{name} {sets_text(name, v)}" for name, v in extra.items()))
        st.caption("RPE 7 = you could do about 3 more reps; RPE 8 = about 2 more. Weights come from your log "
                   "(progressive overload), not from the AI.")
        if not done and when <= today:
            if st.button("🏋️  Log this session", type="primary", key="sess_log"):
                st.session_state.dialog = "train"
                st.rerun()
    show()


@st.dialog("Log a training", width="large")
def training_dialog() -> None:
    log = store.state.training_log
    names, rx = training_prescriptions()
    n = rx.pop("_next")
    in_plan = rx.pop("_in_plan")
    if n["session"]:
        st.caption(f"Next planned: **{n['session'].name}** ({n['date']:%a %d %b}); its exercises are listed first, "
                   "then the rest of your plan, then every other exercise (marked *extra*).")
    elif store.state.plan is None:
        st.caption("No training plan yet, so every exercise is listed. Create a plan in the Training tab to get "
                   "suggested weights.")
    gap, _ = gap_factor(log, today)
    c = st.columns([3, 2])
    ex = c[0].selectbox("Exercise", names, key="t_ex",
                        format_func=lambda x: x if not in_plan or x in in_plan else f"{x} · extra")
    day = c[1].date_input("Date", today, max_value=today, key="t_day")
    p = rx[ex]
    r = recommend(p, log, gap)
    weighted = p.increment_kg > 0
    default_wt = float(r.next_weight_kg or 0.0)
    default_reps = p.rep_max if p.unit == "s" else p.rep_min
    c = st.columns(4)
    n_sets = c[0].number_input("Sets", 1, 10, p.sets, key=f"t_sets_{ex}")
    wt = c[1].number_input("Weight (kg)", 0.0, 500.0, default_wt, step=0.5, key=f"t_wt_{ex}",
                           help="The weight you used (per dumbbell for dumbbell exercises)." if weighted
                           else "0 for bodyweight; add a weight only if you wore a vest or held one.")
    reps = c[2].number_input("Seconds per set" if p.unit == "s" else "Reps per set", 1, 300 if p.unit == "s" else 50,
                             default_reps, key=f"t_reps_{ex}")
    rpe_in = c[3].number_input("RPE (optional)", 0.0, 10.0, 0.0, step=0.5, key=f"t_rpe_{ex}")
    note = st.text_input("Note: any pain? Tell us here and the load won't go up", key=f"t_note_{ex}")
    st.caption(r.reason)
    # what is on screen now; used to tell whether it was saved before "Done"
    sig = (ex, day, int(n_sets), float(wt), int(reps), float(rpe_in), note)
    edited = (int(n_sets), float(wt), int(reps), float(rpe_in), note) != (p.sets, default_wt, default_reps, 0.0, "")
    c = st.columns([1, 1, 3])
    if c[0].button("Log sets", type="primary", key="t_log"):
        if weighted and wt <= 0:
            st.error(f"{ex} uses weights: enter the weight you lifted. With 0 kg the app can't tell when to "
                     "increase it.")
        else:
            store.add_sets([SetLog(day=day, exercise=ex, weight_kg=wt, reps=int(reps), rpe=rpe_in or None, note=note)
                            for _ in range(int(n_sets))])
            st.session_state.setdefault("t_done", []).append(
                f"{int(n_sets)} × {int(reps)}{' s' if p.unit == 's' else ''} {ex}" + (f" at {wt:g} kg" if wt else ""))
            st.session_state["t_last_sig"] = sig
            st.session_state.pop("t_warned", None)
            check = screen(note)
            if check.flags:
                flash("error", check.message)
    if st.session_state.get("t_done"):
        st.success("Logged: " + "; ".join(st.session_state["t_done"]) + ". Pick the next exercise, or finish.")
    if c[1].button("Done", key="t_finish"):
        unsaved = sig != st.session_state.get("t_last_sig") and (edited or not st.session_state.get("t_done"))
        if unsaved and st.session_state.get("t_warned") != sig:
            st.session_state["t_warned"] = sig  # warn once; a second "Done" closes anyway
        else:
            done = st.session_state.pop("t_done", [])
            for k in ("t_last_sig", "t_warned"):
                st.session_state.pop(k, None)
            if done:
                flash("success", f"Training logged for {day:%a %d %b}: " + "; ".join(done))
            st.rerun()
    if st.session_state.get("t_warned") == sig:
        st.warning(f"{int(n_sets)} × {int(reps)} {ex} is not saved yet. Press **Log sets** to save it, "
                   "or **Done** again to close without saving.")


st.markdown(PLUS_CSS, unsafe_allow_html=True)
def _open(dialog: str | None) -> None:
    st.session_state.plus_open = False
    if dialog:
        st.session_state.dialog = dialog


with st.container(key="plus", horizontal=True, vertical_alignment="center", gap="small"):
    is_open = st.session_state.get("plus_open", False)
    # the selected day first, then the + and its options on the same row
    _t = day_summary(store.state.food_log, store.profile, today, store.state.plan).targets
    _sub = _t.day_type.replace("_", " ").capitalize() + (f" · {_t.session.replace(' (legs)', '')}" if _t.session else "")
    st.markdown(f"<div class='el-daytitle'><span class='el-bigdate'>{today:%a %d %b}</span>"
                f"<span class='el-daysub'>{esc(_sub)}</span></div>", unsafe_allow_html=True)
    # the options slide out next to the button, on the same row
    st.button("+", key="plus_x" if is_open else "plus_btn", help="Close" if is_open else "Log a meal or a training",
              on_click=lambda: st.session_state.update(plus_open=not st.session_state.get("plus_open", False)))
    if is_open:
        st.button("Log a meal", key="open_meal", icon=":material/restaurant:", on_click=_open, args=("meal",))
        st.button("Log a training", key="open_train", icon=":material/fitness_center:", on_click=_open, args=("train",))
for kind, text in st.session_state.pop("flash", []):
    getattr(st, kind)(text)
_dialog = st.session_state.pop("dialog", None)
if _dialog == "meal":
    meal_dialog()
elif _dialog == "train":
    training_dialog()
elif isinstance(_dialog, str) and _dialog.startswith("meal:"):
    meal_info_dialog(_dialog[5:])
elif isinstance(_dialog, tuple) and _dialog[0] == "session":
    session_dialog(*_dialog[1:])

# main tabs: one full-width rounded bar, active tab as a dark green pill, sparkle icon on the coach tab
SPARKLE = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><defs><linearGradient id='g' "
           "gradientUnits='userSpaceOnUse' x1='2' y1='2' x2='22' y2='22'><stop offset='0' stop-color='#22D3EE'/>"
           "<stop offset='.55' stop-color='#6F7CF6'/><stop offset='1' stop-color='#C13CF2'/></linearGradient></defs>"
           "<g fill='url(#g)' stroke='url(#g)' stroke-width='1.2' stroke-linejoin='round'>"
           "<path d='M9 6Q10.5 13 17.5 14.5Q10.5 16 9 23Q7.5 16 .5 14.5Q7.5 13 9 6Z'/>"
           "<path d='M18.5 1.2Q19.4 5.1 23.3 6Q19.4 6.9 18.5 10.8Q17.6 6.9 13.7 6Q17.6 5.1 18.5 1.2Z'/></g></svg>")
st.markdown(f"""<style>
.st-key-main_tabs [role=tablist]{{display:flex;width:100%;gap:.3rem;background:#DCEFDB;border-radius:999px;
  padding:.3rem;box-sizing:border-box;border:none}}
.st-key-main_tabs [role=tablist]>[role=tab]{{flex:1 1 0;display:flex;justify-content:center;align-items:center;
  border-radius:999px;padding:.55rem .6rem;margin:0;transition:background .15s}}
.st-key-main_tabs [role=tab] p{{font-size:1rem;font-weight:600;color:#1B261B;white-space:nowrap}}
.st-key-main_tabs [role=tab]:hover{{background:rgba(78,99,78,.12)}}
.st-key-main_tabs [role=tab][aria-selected=true]{{background:#4E634E;box-shadow:0 1px 3px rgba(0,0,0,.18)}}
.st-key-main_tabs [role=tab][aria-selected=true] p{{color:#F2FFF2}}
.st-key-main_tabs [role=tablist] .react-aria-SelectionIndicator{{display:none}}
.st-key-main_tabs [role=tab]:nth-child(4) p::before{{content:"";display:inline-block;width:1.2em;height:1.2em;
  margin-right:.45em;vertical-align:-.22em;background:url("data:image/svg+xml,{quote(SPARKLE)}") no-repeat center/contain}}
</style>""", unsafe_allow_html=True)
tab_day, tab_train, tab_plan, tab_chat = st.tabs(["My journal", "Training", "Meal plan", "Ask Coach Chat"], key="main_tabs")

# --------------------------------------------------------------------------- log a meal
# --------------------------------------------------------------------------- today & week
with tab_day:
    plan = store.state.plan
    s = day_summary(store.state.food_log, store.profile, today, plan)
    with st.container(border=True, key="day_box"):  # totals + meal rings in one rounded box
        c = st.columns(4)
        c[0].metric(f"**Calories** /{s.targets.kcal}", f"{s.eaten.kcal:.0f}",
                    f"{s.kcal_left:.0f} kcal left" if s.kcal_left >= 0 else f"{-s.kcal_left:.0f} kcal surplus",
                    delta_color="off", delta_arrow="off")
        c[1].metric(f"**Protein** g /{s.targets.protein_g}", f"{s.eaten.protein_g:.0f}",
                    f"{s.protein_left:.0f} g left" if s.protein_left >= 0 else f"{-s.protein_left:.0f} g above target",
                    delta_color="off", delta_arrow="off")
        c[2].metric(f"**Carbs** g /{s.targets.carbs_g}", f"{s.eaten.carbs_g:.0f}")
        c[3].metric(f"**Fat** g /{s.targets.fat_g}", f"{s.eaten.fat_g:.0f}")
        st.markdown(MEAL_CSS + "<div class='el-legend'>" + "".join(
            f"<span><i style='background:{c}'></i>{k}</span>" for k, c in MACRO_COLORS.items()
            if k != "Not broken down" or any(e.macros.protein_g + e.macros.carbs_g + e.macros.fat_g == 0 for e in s.entries))
            + "<span style='opacity:.75'>Ring = where each meal's calories come from</span></div>", unsafe_allow_html=True)
        for col, meal_name in zip(st.columns(4), ["breakfast", "lunch", "dinner", "snack"]):
            es = meal_entries(s.entries, meal_name)
            with col:
                n = len(es)
                st.markdown(f"<div class='el-meal'>{meal_name.capitalize()} <small>· {n} item{'s' if n != 1 else ''}</small>"
                            "</div>", unsafe_allow_html=True)
                with st.container(key=f"ring_{meal_name}"):
                    st.altair_chart(meal_donut(es), width="stretch")
                    if es:  # the whole circle is the button
                        st.button("More ›", key=f"more_{meal_name}", help=f"Show what you had for {meal_name}",
                                  on_click=lambda m=meal_name: st.session_state.update(dialog=f"meal:{m}"))
                    else:
                        st.button("+ Log", key=f"more_{meal_name}", help=f"Log your {meal_name}",
                                  on_click=lambda m=meal_name: st.session_state.update(dialog="meal", m_meal=m))
                if es:
                    fields = (("Protein", "protein_g"), ("Carbs", "carbs_g"), ("Fat", "fat_g"))
                    m = {k: sum(getattr(e.macros, f) for e in es) for k, f in fields}
                    missing = {k for k, f in fields if any(f in e.macros_missing for e in es)}

                    def grams_html(k: str, v: float) -> str:
                        # not on the label: '?' instead of a made-up 0 g; '12+ g' when only some items lack it
                        if k not in missing:
                            return f"<b>{v:.0f} g</b>"
                        tip = f"Not known for some of this {meal_name}: the label didn't list it"
                        return f"<b title='{tip}'>?</b>" if v < 0.5 else f"<b title='{tip}'>{v:.0f}+ g</b>"
                    st.markdown("<div class='el-macros'>" + " &nbsp; ".join(
                        f"<span><i style='background:{MACRO_COLORS[k]}'></i>{k[0]} {grams_html(k, v)}</span>"
                        for k, v in m.items()) + "</div>", unsafe_allow_html=True)
        if s.entries:
            st.caption(f"Uncertainty: the true intake is probably between {s.kcal_low:.0f} and {s.kcal_high:.0f} kcal.")
    for n in s.targets.notes:
        st.warning(n)
    todays_sets = [x for x in store.state.training_log if x.day == today]
    if todays_sets:
        by_ex: dict = {}
        for x in todays_sets:
            by_ex.setdefault(x.exercise, []).append(x)
        st.markdown("**Training today:** " + " &nbsp;·&nbsp; ".join(
            f"{name} {sets_text(name, v)}" for name, v in by_ex.items()))
    if s.entries:
        with st.expander("Correct or delete a meal (the agent remembers corrections)"):
            entry = st.selectbox("Entry", s.entries, key="j_entry",
                                 format_func=lambda e: f"{e.meal}: {e.description} ({e.macros.kcal:.0f} kcal)")
            ids = sorted(db.dishes, key=lambda d: db.get(d).name.lower())
            near = [m.dish.id for m in db.search(entry.recognised_as or entry.description, k=5)]
            ids = ["(keep)"] + near + [d for d in ids if d not in near]
            c1, c2 = st.columns(2)
            new_dish = c1.selectbox("Wrong dish? Pick the right one", ids, key=f"j_dish_{entry.id}",
                                    format_func=lambda d: "(keep: " + entry.description + ")" if d == "(keep)"
                                    else f"{db.get(d).name} ({db.get(d).serving_desc})",
                                    help="Next time this is recognised, it maps to the dish you pick.")
            actual = c2.number_input("Actual calories (if you know them)", 0.0, 5000.0, 0.0, key=f"j_actual_{entry.id}",
                                     help="E.g. from the stall's sign. Your next estimates for this dish adjust towards it.")
            c1, c2, _ = st.columns([1, 1, 2])
            if c1.button("Save correction", key="j_save", type="primary",
                         disabled=new_dish == "(keep)" and actual <= 0):
                out = Coach(store, None, lambda: today, hpb=None).t_correct_meal(
                    entry.id, actual_kcal=actual or None, db_id=None if new_dish == "(keep)" else new_dish)
                if "error" in out:
                    st.error(out["error"])
                else:
                    e = out["entry"]
                    flash("success", f"Corrected: {e.description}, now ~{e.macros.kcal:.0f} kcal. "
                          "Remembered for next time.")
                    st.rerun()
            if c2.button("Delete entry", key="j_delete"):
                store.remove_food(entry.id)
                st.rerun()
    if not s.entries and not todays_sets:
        st.info("Nothing logged today yet. Tap **+** at the top to log a meal or a training.")

    st.subheader("Last 7 days")
    w = week_summary(store.state.food_log, store.profile, today, plan)
    kinds = {"rest": "Rest day", "training": "Training day", "leg_day": "Leg day"}
    wdf = pd.DataFrame([{
        "day": "Today" if d.day == today else d.day.strftime("%a %d"),
        "type": "Rest day" if d.targets.day_type == "rest" else "Training day",
        "detail": kinds.get(d.targets.day_type, d.targets.day_type) + (f" ({d.targets.session})" if d.targets.session else ""),
        "kcal": round(d.eaten.kcal), "kcal_target": d.targets.kcal,
        "protein": round(d.eaten.protein_g), "protein_target": d.targets.protein_g,
        "logged": "yes" if d.entries else "nothing logged"} for d in w["days"]])
    dark = getattr(getattr(st.context, "theme", None), "type", None) == "dark"
    # Validated pair (OKLab dE >= 15 normal, >= 8 under CVD; >= 3:1 on the surface): blue = training, gray = rest.
    ink = "#efefef" if dark else "#191919"
    colours = alt.Scale(domain=["Training day", "Rest day", "Target"],
                        range=["#338ced" if dark else "#257de0", "#6e6e6e" if dark else "#8c8c8c", ink])

    def day_chart(value: str, target: str, unit: str) -> alt.LayerChart:
        tip = [alt.Tooltip("day:N", title="Day"), alt.Tooltip("detail:N", title="Type"),
               alt.Tooltip(f"{value}:Q", title=f"Eaten ({unit})"), alt.Tooltip(f"{target}:Q", title=f"Target ({unit})"),
               alt.Tooltip("logged:N", title="Logged")]
        base = alt.Chart(wdf).encode(x=alt.X("day:N", sort=list(wdf["day"]), title=None,
                                             axis=alt.Axis(labelAngle=0, ticks=False, domain=False)))
        bars = base.mark_bar(width={"band": 0.6}, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            y=alt.Y(f"{value}:Q", title=unit, axis=alt.Axis(grid=True, gridOpacity=0.15, domain=False, ticks=False)),
            color=alt.Color("type:N", scale=colours, legend=alt.Legend(title=None, orient="top", direction="horizontal")),
            tooltip=tip)
        ticks = base.mark_tick(thickness=2, size=34).encode(y=f"{target}:Q", color=alt.ColorDatum("Target"), tooltip=tip)
        return (bars + ticks).properties(height=260)

    c1, c2 = st.columns(2)
    with c1.container(border=True, key="wk_kcal"):  # each chart in its own rounded box
        st.markdown("**Calories (kcal)**")
        st.altair_chart(day_chart("kcal", "kcal_target", "kcal"), width="stretch")
    with c2.container(border=True, key="wk_protein"):
        st.markdown("**Protein (g)**")
        st.altair_chart(day_chart("protein", "protein_target", "g"), width="stretch")
    st.caption("Bars show what you ate; the line is that day's target (training days get more calories, "
               "leg days more protein). Hover a bar for the numbers.")
    st.caption(f"Days logged: {w['days_logged']} of 7 · within 10 % of the calorie target: "
               f"{w['days_within_10pct_kcal']} · protein target hit: {w['days_protein_hit']}")

# --------------------------------------------------------------------------- training
with tab_train:
    plan = store.state.plan
    log = store.state.training_log
    logged_days = {s.day for s in log}

    def plan_settings(expanded: bool) -> None:
        with st.expander("Plan settings: create or regenerate", expanded=expanded, key="plan_settings"):
            st.caption("Built from your profile (sidebar): goal, level, equipment, available days and session length. "
                       "Regenerating replaces the current plan; your logged sets are kept.")
            c1, c2 = st.columns([1, 2])
            n_weeks = c1.number_input("Weeks", 4, 16, 8, step=4, help="Plans run in 4-week blocks; week 4 is a deload.")
            if c2.button("Generate plan from profile", type="primary" if plan is None else "secondary"):
                store.state.plan = generate_plan(store.profile, today, n_weeks=int(n_weeks))
                store.save()
                st.rerun()

    def training_history() -> None:
        with st.expander("Training history", key="t_hist"):
            if not log:
                st.caption("No sets logged yet.")
                return
            hist_rows = {}
            for s_ in log:
                k = (s_.day, s_.exercise)
                h = hist_rows.setdefault(k, {"Date": s_.day, "Exercise": s_.exercise, "Sets": 0, "Best set": "",
                                             "_best": -1.0, "Volume (kg)": 0.0, "Notes": ""})
                h["Sets"] += 1
                h["Volume (kg)"] += s_.weight_kg * s_.reps
                if s_.weight_kg * 100 + s_.reps > h["_best"]:
                    h["_best"] = s_.weight_kg * 100 + s_.reps
                    h["Best set"] = (f"{s_.weight_kg:g} kg × " if s_.weight_kg else "") + str(s_.reps)
                if s_.note:
                    h["Notes"] = s_.note
            df = pd.DataFrame(sorted(hist_rows.values(), key=lambda h: (h["Date"], h["Exercise"]), reverse=True))
            st.dataframe(df.drop(columns="_best"), hide_index=True, width="stretch")

    if plan is None:
        st.info("No training plan yet. Check your goal, level, equipment and available days under **Profile** in the "
                "sidebar, then generate a plan.")
        plan_settings(expanded=True)
    else:
        violations = check_training_plan(plan, store.profile)
        cur = plan.week_for(today)
        cur_idx = cur.index if cur else (1 if today < plan.start else len(plan.weeks))

        def session_date(week_index: int, day: str) -> date:
            week_start = plan.start + timedelta(days=7 * (week_index - 1))
            return week_start + timedelta(days=(WEEKDAYS.index(day) - plan.start.weekday()) % 7)

        # ---- overview cards
        cur_wk = plan.weeks[cur_idx - 1]
        done = sum(session_date(cur_idx, s.day) in logged_days for s in cur_wk.sessions)
        cards = [
            ("Programme", plan.split, f"{plan.days_per_week} sessions a week, {plan.level}"),
            ("This week", f"Week {cur_idx} of {len(plan.weeks)}",
             "Deload week: recover" if cur_wk.deload else f"Block week {(cur_idx - 1) % 4 + 1} of 4"),
            ("Sessions done", f"{done} / {len(cur_wk.sessions)}", "this week"),
            ("Plan check", "OK" if not violations else f"{len(violations)} issue(s)",
             "equipment, rest days, load and volume jumps"),
        ]
        st.markdown(TRAIN_CSS + "<div class='el-grid el-cards'>" + "".join(
            f"<div class='el-card'><div class='el-meta'>{esc(label)}</div><div class='el-value'>{esc(value)}</div>"
            f"<div class='el-meta'>{esc(sub)}</div></div>" for label, value, sub in cards) + "</div>",
            unsafe_allow_html=True)
        for v in violations:
            st.warning(f"{v['type']} (week {v['week']}): {v['detail']}")

        # ---- week picker + calendar
        # one row: short labels; deload weeks get a bar under them, this week is bold
        marks = "".join(f".st-key-train_week [role=radiogroup]>button:nth-child({w.index}){{box-shadow:inset 0 -3px 0 #8FB08C}}"
                        for w in plan.weeks if w.deload)
        st.markdown(f"<style>{marks}.st-key-train_week [role=radiogroup]>button:nth-child({cur_idx}) p"
                    "{font-weight:800}</style>", unsafe_allow_html=True)
        sel = st.segmented_control(
            "Week", [w.index for w in plan.weeks], default=cur_idx, key="train_week",
            format_func=lambda i: f"W{i}",
            help="Bold = this week. Bar underneath = deload week (lighter, to recover).")
        wk = plan.weeks[(sel or cur_idx) - 1]
        top = max((p.load_pct for s in wk.sessions for p in s.exercises), default=100)
        rpe = max((p.rpe for s in wk.sessions for p in s.exercises), default=7)
        st.caption(f"Load {top:g} % of week 1 · effort up to RPE {rpe:g} · {wk.total_sets} sets this week")
        if wk.deload:
            st.info("Deload week: about 60 % of the usual sets at 90 % load, so your body can recover before the next block.")

        week_start = plan.start + timedelta(days=7 * (wk.index - 1))
        with st.container(key="tweek", horizontal=True, gap="small"):
            for i in range(7):
                d = week_start + timedelta(days=i)
                s = wk.session_on(WEEKDAYS[d.weekday()])
                head = f"<div class='el-date'><b>{d:%a}</b> {d:%d %b}{' <span class=\"el-badge el-now\">today</span>' if d == today else ''}</div>"
                with st.container(key=f"tday_{i}"):
                    if s is None:
                        extra_ = sorted({x.exercise for x in log if x.day == d})
                        trained = ("<span class='el-badge el-done'>Extra training</span>"
                                   f"<div class='el-meta'>{esc(', '.join(extra_))}</div>") if extra_ else ""
                        st.markdown(f"<div class='el-day el-rest{' el-today' if d == today else ''}'>{head}"
                                    f"<div class='el-meta'>Rest day</div>{trained}</div>", unsafe_allow_html=True)
                        continue
                    kind = "Legs" if "legs" in s.focus else "Full body" if "full_body" in s.focus else "Upper"
                    status = ("<span class='el-badge el-done'>Done</span>" if d in logged_days else
                              "<span class='el-badge el-missed'>Missed</span>" if d < today else "")
                    st.markdown(
                        f"<div class='el-day{' el-today' if d == today else ''}'>{head}"
                        f"<div class='el-name'>{esc(s.name.replace(' (legs)', ''))}</div>"
                        f"<span class='el-badge el-{kind.split()[0].lower()}'>{kind}</span> {status}"
                        f"<div class='el-meta'>{len(s.exercises)} exercises · {s.total_sets} sets</div></div>",
                        unsafe_allow_html=True)
                    # the whole box is the button
                    st.button("Details ›", key=f"topen_{i}", help=f"Show the exercises for {s.name}",
                              on_click=lambda a=("session", wk.index, s.day): st.session_state.update(dialog=a))

        # ---- next session
        n = next_session(plan, log, today)
        if n["session"]:
            with st.container(border=True):
                when = "Today" if n["date"] == today else f"{n['date']:%A %d %b}"
                st.markdown(f"#### Next session: {n['session'].name} · {when}"
                            + (" :orange-badge[deload]" if n["deload"] else ""))
                if n["note"]:
                    st.info(n["note"])
                act = {"start": "New: find your weight", "increase": "Increase", "repeat": "Same weight",
                       "add_reps": "Add reps", "deload": "Reset lighter", "hold": "Hold (pain noted)"}

                def todo(p, r):
                    if p.increment_kg <= 0:
                        return ("Bodyweight", "First time" if r.action == "start" else
                                "Add time" if p.unit == "s" else "Add reps")
                    return (f"{r.next_weight_kg:g} kg" if r.next_weight_kg else "Pick one", act.get(r.action, r.action))

                st.dataframe(pd.DataFrame([{
                    "Exercise": r.exercise, "Do": todo(p, r)[1], "Weight": todo(p, r)[0],
                    "Sets × reps": r.target_reps.replace(" x ", " × "), "Why": r.reason}
                    for p, r in zip(n["session"].exercises, n["recommendations"])]),
                    hide_index=True, width="stretch",
                    column_config={"Why": st.column_config.TextColumn(width="large")})

        missed = [m for m in missed_sessions(plan, log, today) if m >= today - timedelta(days=6)]
        if missed:
            # warning box with the reschedule button(s) inside it
            with st.container(key="missed_box", horizontal=True, vertical_alignment="center", gap="small"):
                st.markdown("Missed this week: " + ", ".join(f"{m:%a %d %b}" for m in missed)
                            + ". Trained but didn't log it? Use + › Log a training and pick that date.")
                for m in missed:
                    label = "Move it to a free day" if len(missed) == 1 else f"Move {m:%a %d %b}"
                    if st.button(label, key=f"move_{m:%Y%m%d}", help="Move this session to a free day later this week"):
                        flash("info", reschedule_missed(plan, m, today))
                        store.save()
                        st.rerun()

        for note_ in plan.notes:
            st.caption(note_)

    # ---- linked nutrition targets
    st.markdown("#### This week's nutrition targets")
    st.caption("Linked to the plan: training days get more calories than rest days, leg days more protein.")
    monday = today - timedelta(days=today.weekday())
    kinds = {"rest": "Rest", "training": "Training", "leg_day": "Leg day"}
    targets = week_targets(store.profile, monday, plan)
    tdf = pd.DataFrame([{
        "Day": f"{t.day:%a %d %b}", "Type": kinds.get(t.day_type, t.day_type), "Session": t.session or "-",
        "Calories (kcal)": t.kcal, "Protein (g)": t.protein_g, "Carbs (g)": t.carbs_g, "Fat (g)": t.fat_g}
        for t in targets])
    # session cells in the same colours as the badges on the day cards (badge tint on white, badge text colour)
    badge = {"Upper": "background-color:#D6E9FA;color:#1c83e1", "Legs": "background-color:#FBEAD3;color:#e8890c",
             "Full body": "background-color:#E8DCFD;color:#8f5cf7"}

    def _session_style(t) -> str:
        sess = plan.session_for(t.day) if plan is not None and t.session else None
        if sess is None:
            return ""
        return badge["Legs" if "legs" in sess.focus else "Full body" if "full_body" in sess.focus else "Upper"]

    styles = [_session_style(t) for t in targets]
    st.dataframe(tdf.style.apply(lambda col: styles, subset=["Session"]), hide_index=True, width="stretch")

    # history and plan settings side by side, under the targets (with no plan, settings sit open at the top)
    if plan is not None:
        h1, h2 = st.columns(2)
        with h1:
            training_history()
        with h2:
            plan_settings(expanded=False)

# --------------------------------------------------------------------------- meal plan
with tab_plan:
    st.subheader("7-day meal plan and grocery list")
    st.caption(f"Budget S${store.profile.weekly_food_budget_sgd:.0f}/week - allergies: "
               f"{', '.join(store.profile.allergies) or 'none'} - diet: {store.profile.diet}")
    planner = st.radio("Planner", ["AI (checked by code)", "Rules only"], horizontal=True,
                       index=0 if llm else 1, disabled=llm is None,
                       help="AI suggests the meals; calories, protein and cost are always calculated from the "
                            "food data and checked. Needs OPENAI_API_KEY.")
    if st.button("Generate meal plan", type="primary"):
        try:
            if llm is not None and planner.startswith("AI"):
                with st.spinner("AI is planning, the checker is checking..."):
                    st.session_state.mp = ai_meal_plan(store.profile, today, store.state.plan, llm)
            else:
                st.session_state.mp = generate_meal_plan(store.profile, today, store.state.plan)
        except ValueError as e:
            st.error(str(e))
    mp = st.session_state.get("mp")
    if mp is not None:
        v = check_meal_plan(mp, store.profile)
        hard = [x for x in v if x["severity"] in ("critical", "high")]
        st.caption({"ai": f"Planned by AI, checked by code ({mp.revisions} revision round(s)).",
                    "ai_arranged": "Meals by AI, arranged by code to fit the budget and targets.",
                    "rules_fallback": "Planned by the rule-based planner (AI plan didn't pass the checks).",
                    }.get(mp.planner, "Planned by the rule-based planner."))
        # ---- week summary: a few headline numbers instead of banners
        n_days = max(len(mp.days), 1)
        avg_kcal = sum(d.total.kcal for d in mp.days) / n_days
        avg_kcal_t = sum(d.target_kcal for d in mp.days) / n_days
        avg_prot = sum(d.total.protein_g for d in mp.days) / n_days
        avg_prot_t = sum(d.target_protein_g for d in mp.days) / n_days
        with st.container(border=True, key="mp_summary"):
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("**Week cost**", f"S${mp.week_cost_sgd:.2f}",
                      f"S${mp.budget_sgd - mp.week_cost_sgd:.2f} under budget" if mp.week_cost_sgd <= mp.budget_sgd
                      else f"S${mp.week_cost_sgd - mp.budget_sgd:.2f} over budget",
                      delta_color="normal" if mp.week_cost_sgd <= mp.budget_sgd else "inverse", delta_arrow="off",
                      help="Hawker meals + fresh groceries + the share of pantry items (rice, oats...) eaten this week.")
            k2.metric("**At the checkout**", f"S${mp.checkout_cost_sgd:.2f}",
                      help="What you pay for whole packs. Pantry items last beyond this week.")
            k3.metric("**Calories / day**", f"{avg_kcal:,.0f}", f"{avg_kcal / avg_kcal_t:.0%} of target",
                      delta_color="off", delta_arrow="off")
            k4.metric("**Protein / day**", f"{avg_prot:.0f} g", f"{avg_prot / avg_prot_t:.0%} of target",
                      delta_color="off", delta_arrow="off")
            if hard:
                st.error(f"{len(hard)} rule(s) broken - see below.", icon="⚠️")
            else:
                st.markdown(":green-badge[✓ Budget, allergies and diet respected]")
        for n in mp.notes:
            st.caption(f"ℹ️ {n}")
        if v:  # checker findings in plain words, folded away (the per-day bars already show calories/protein)
            kind_txt = {"kcal_off_target": "Calories off target", "protein_short": "Protein short"}
            with st.expander(f"Checker notes ({len(v)})"):
                for x in v:
                    when = f"{date.fromisoformat(str(x['day'])):%a %d %b}: " if x.get("day") else ""
                    sev = "⚠️ " if x["severity"] in ("critical", "high") else ""
                    st.markdown(f"- {sev}{when}{kind_txt.get(x['type'], x['type'].replace('_', ' ').capitalize())}"
                                f" - {x['detail']}")

        # ---- one tab per day, a card per meal
        st.markdown("#### Your week")
        day_kind = {"leg_day": ":orange-badge[Leg day]", "training": ":blue-badge[Training day]",
                    "rest": ":gray-badge[Rest day]"}
        slot_icon = {"breakfast": "🌅", "lunch": "🍱", "dinner": "🍽️", "snack": "🍎"}
        names = load_groceries()
        for t_, d in zip(st.tabs([f"{d.day:%a %d}" for d in mp.days]), mp.days):
            with t_:
                st.markdown(f"**{d.day:%A %d %B}** &nbsp; {day_kind.get(d.day_type, d.day_type)}")
                p1, p2 = st.columns(2)
                p1.progress(min(d.total.kcal / d.target_kcal, 1.0),
                            text=f"Calories: {d.total.kcal:,.0f} of {d.target_kcal:,} kcal")
                p2.progress(min(d.total.protein_g / d.target_protein_g, 1.0),
                            text=f"Protein: {d.total.protein_g:.0f} of {d.target_protein_g} g")
                meals = [m for m in d.meals if m.scale > 0]
                for col, m in zip(st.columns(max(len(meals), 1)), meals):
                    with col.container(border=True, height="stretch"):
                        st.caption(f"{slot_icon.get(m.slot, '')} {m.slot.title()}")
                        st.markdown(f"**{m.name.replace(' (hawker)', '')}**")
                        tags = ":violet-badge[Hawker]" if m.kind == "hawker" else ":green-badge[Home-cooked]"
                        if m.scale != 1:
                            tags += f" :gray-badge[{m.scale:g}× portion]"
                        st.markdown(tags)
                        st.markdown(f"{m.macros.kcal:.0f} kcal · {m.macros.protein_g:.0f} g protein  \n"
                                    f"S${m.cost_sgd:.2f}")
                        if m.ingredients:
                            st.caption(", ".join(f"{names[g].name} {grams:.0f} g"
                                                 for g, grams in m.ingredients.items() if g in names))

        # ---- grocery list, readable
        st.markdown("#### Grocery list")
        groc = pd.DataFrame([{
            "Item": g.name, "Needed": f"{g.grams:,.0f} g", "Buy": f"{g.packs} × {g.pack_desc}",
            "Price": g.cost_sgd, "Used this week": g.used_cost_sgd, "Pantry staple": g.pantry}
            for g in sorted(mp.groceries, key=lambda g: g.name.lower())])
        st.dataframe(groc, hide_index=True, width="stretch", column_config={
            "Price": st.column_config.NumberColumn("Price", format="S$%.2f", help="Paid at the checkout (whole packs)."),
            "Used this week": st.column_config.NumberColumn("Used this week", format="S$%.2f",
                                                            help="The part of the pack you eat this week."),
            "Pantry staple": st.column_config.CheckboxColumn("Pantry staple", help="Keeps for weeks; the rest is "
                                                             "left over for next week."),
        })
        st.caption(f"Groceries at the checkout S${sum(g.cost_sgd for g in mp.groceries):.2f} · "
                   f"hawker meals S${mp.hawker_cost_sgd:.2f}")

# --------------------------------------------------------------------------- chat
with tab_chat:
    if "coach" not in st.session_state or st.session_state.get("coach_user") != user_id:
        st.session_state.coach = Coach(store, llm, lambda: today, hpb=hpb)
        st.session_state.coach_user = user_id
        st.session_state.chat = []
    coach: Coach = st.session_state.coach
    coach.store = store
    coach.pipeline.memory = store.memory
    for role, msg in st.session_state.chat:
        st.chat_message(role).markdown(msg)
    if prompt := st.chat_input("e.g. 'I had laksa for lunch' or 'what's my next workout?'"):
        st.session_state.chat.append(("user", prompt))
        st.chat_message("user").markdown(prompt)
        with st.spinner("Thinking..."):
            answer = coach.reply(prompt)
        st.session_state.chat.append(("assistant", answer))
        st.chat_message("assistant").markdown(answer)
