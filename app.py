"""Streamlit UI.  Run:  uv run streamlit run app.py"""

from __future__ import annotations

import html
from datetime import date, timedelta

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

st.set_page_config(page_title="Eat & Lift lah - nutrition and training coach", page_icon="💪", layout="wide")
st.sidebar.markdown("## 💪 Eat & Lift lah")

# --------------------------------------------------------------------------- state
user_id = st.sidebar.text_input("User id", value="demo")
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
today = st.sidebar.date_input("Today", value=date.today())

# --------------------------------------------------------------------------- profile
with st.sidebar.expander("Profile", expanded=False):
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
[data-testid="stMetricValue"]{font-weight:600}
button[data-baseweb="tab"] p{font-weight:600}
.el-card b,.el-day b{font-weight:700}
[data-testid="stSidebar"] [data-testid="stMultiSelectTagsContainer"] span{color:#1B261B}  /* chips are light green there */
.st-key-plus button{width:3.4rem;height:3.4rem;min-height:3.4rem;border-radius:50%;padding:0;font-size:2rem;
  line-height:1;background:#4E634E;color:#fff;border:none;box-shadow:0 2px 8px rgba(0,0,0,.25)}
.st-key-plus button:hover,.st-key-plus button:focus{background:#3d4f3d;color:#fff}
.st-key-plus button div[aria-hidden="true"],.st-key-plus button svg{display:none}  /* popover arrow + its slot */
.st-key-plus button{position:relative}
.st-key-plus button>div{position:absolute;inset:0;margin:0;padding:0;display:flex;align-items:center;justify-content:center}
.st-key-plus button>div *{margin:0;padding:0}
.st-key-plus button p{font-size:2.2rem;font-weight:300;line-height:1;margin:0}
</style>"""


def flash(kind: str, text: str) -> None:
    """Message shown at the top of the page after a dialog closes."""
    st.session_state.setdefault("flash", []).append((kind, text))


def yes_no(text: str, default, key: str) -> bool:
    return st.radio(text, ["yes", "no"], index=0 if default in (True, "yes") else 1, horizontal=True, key=key) == "yes"


def confirm_item(i: int, it) -> dict:
    """The quick questions for one item of the draft ('Regular or large?', 'With egg?'), as the pipeline asks them."""
    a: dict = {}
    with st.container(border=True):
        st.markdown(f"**{it.label}** · ~{it.macros.kcal:.0f} kcal" if it.macros.kcal else f"**{it.label}**")
        for n in it.notes:
            st.caption(n)
        if it.source in ("label", "barcode"):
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
    if not rx:
        for e in load_exercises():
            rx[e.name] = Prescription(exercise=e.name, pattern=e.pattern, equipment=list(e.equipment), sets=3,
                                      rep_min=20 if e.name in TIMED else 8, rep_max=45 if e.name in TIMED else 12,
                                      rpe=7, increment_kg=e.increment_kg, unit="s" if e.name in TIMED else "reps")
    first = [p_.exercise for p_ in n["session"].exercises] if n["session"] else []
    return first + sorted(set(rx) - set(first)), rx | {"_next": n}


MACRO_COLORS = {"Protein": "#257de0", "Carbs": "#f47230", "Fat": "#00b894", "Not broken down": "#5f5f5f"}
MEAL_CSS = """<style>
.el-legend{display:flex;flex-wrap:wrap;gap:.4rem 1.1rem;font-size:.85rem;margin:.2rem 0 .4rem}
.el-legend span{display:inline-flex;align-items:center;gap:.35rem}
.el-legend i{width:.7rem;height:.7rem;border-radius:2px;display:inline-block}
.el-meal{text-align:center;font-weight:700;margin-bottom:.35rem}
.el-meal small{font-weight:400;opacity:.75}
.el-macros{text-align:center;font-size:.9rem;margin-top:-.5rem;line-height:1.5}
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
        fontSize=24, fontWeight=700, dy=-7, color=ink).encode(text="t:N")
    small = alt.Chart(pd.DataFrame({"t": ["kcal" if kcal > 0 else "nothing yet"]})).mark_text(
        fontSize=12, dy=16, color=muted).encode(text="t:N")
    return (ring + big + small).properties(height=190)


@st.dialog("Log a training", width="large")
def training_dialog() -> None:
    log = store.state.training_log
    names, rx = training_prescriptions()
    n = rx.pop("_next")
    if n["session"]:
        st.caption(f"Next planned: **{n['session'].name}** ({n['date']:%a %d %b}); its exercises are listed first.")
    elif store.state.plan is None:
        st.caption("No training plan yet, so every exercise is listed. Create a plan in the Training tab to get "
                   "suggested weights.")
    gap, _ = gap_factor(log, today)
    c = st.columns([3, 2])
    ex = c[0].selectbox("Exercise", names, key="t_ex")
    day = c[1].date_input("Date", today, max_value=today, key="t_day")
    p = rx[ex]
    r = recommend(p, log, gap)
    c = st.columns(4)
    n_sets = c[0].number_input("Sets", 1, 10, p.sets, key=f"t_sets_{ex}")
    wt = c[1].number_input("Weight (kg)", 0.0, 500.0, float(r.next_weight_kg or 0.0), step=0.5, key=f"t_wt_{ex}",
                           help="0 for bodyweight exercises.")
    reps = c[2].number_input("Seconds per set" if p.unit == "s" else "Reps per set", 1, 300 if p.unit == "s" else 50,
                             p.rep_max if p.unit == "s" else p.rep_min, key=f"t_reps_{ex}")
    rpe_in = c[3].number_input("RPE (optional)", 0.0, 10.0, 0.0, step=0.5, key=f"t_rpe_{ex}")
    note = st.text_input("Note: any pain? Tell us here and the load won't go up", key=f"t_note_{ex}")
    st.caption(r.reason)
    c = st.columns([1, 1, 3])
    if c[0].button("Log sets", type="primary", key="t_log"):
        store.add_sets([SetLog(day=day, exercise=ex, weight_kg=wt, reps=int(reps), rpe=rpe_in or None, note=note)
                        for _ in range(int(n_sets))])
        st.session_state.setdefault("t_done", []).append(
            f"{int(n_sets)} × {int(reps)}{' s' if p.unit == 's' else ''} {ex}" + (f" at {wt:g} kg" if wt else ""))
        check = screen(note)
        if check.flags:
            flash("error", check.message)
    if st.session_state.get("t_done"):
        st.success("Logged: " + "; ".join(st.session_state["t_done"]) + ". Pick the next exercise, or finish.")
    if c[1].button("Done", key="t_finish"):
        done = st.session_state.pop("t_done", [])
        if done:
            flash("success", f"Training logged for {day:%a %d %b}: " + "; ".join(done))
        st.rerun()


st.markdown(PLUS_CSS, unsafe_allow_html=True)
with st.container(key="plus"):
    with st.popover("+", help="Log a meal or a training", key="plus_menu", on_change="rerun"):
        # picking one closes the menu and opens that dialog
        st.button("🍜  Log a meal", key="open_meal", width="stretch",
                  on_click=lambda: st.session_state.update(dialog="meal", plus_menu=False))
        st.button("🏋️  Log a training", key="open_train", width="stretch",
                  on_click=lambda: st.session_state.update(dialog="train", plus_menu=False))
for kind, text in st.session_state.pop("flash", []):
    getattr(st, kind)(text)
_dialog = st.session_state.pop("dialog", None)
if _dialog == "meal":
    meal_dialog()
elif _dialog == "train":
    training_dialog()

tab_day, tab_train, tab_plan, tab_chat = st.tabs(["My journal", "Training", "Meal plan", "Coach chat"])

# --------------------------------------------------------------------------- log a meal
# --------------------------------------------------------------------------- today & week
with tab_day:
    plan = store.state.plan
    s = day_summary(store.state.food_log, store.profile, today, plan)
    st.subheader(f"{today:%a %d %b} - {s.targets.day_type.replace('_', ' ')}"
                 + (f" ({s.targets.session})" if s.targets.session else ""))
    c = st.columns(4)
    c[0].metric(f"Calories (target {s.targets.kcal})", f"{s.eaten.kcal:.0f}", f"{s.kcal_left:.0f} left", delta_color="off")
    c[1].metric(f"Protein g (target {s.targets.protein_g})", f"{s.eaten.protein_g:.0f}",
                f"{s.protein_left:.0f} left", delta_color="off")
    c[2].metric(f"Carbs g (target {s.targets.carbs_g})", f"{s.eaten.carbs_g:.0f}")
    c[3].metric(f"Fat g (target {s.targets.fat_g})", f"{s.eaten.fat_g:.0f}")
    st.markdown(MEAL_CSS + "<div class='el-legend'>" + "".join(
        f"<span><i style='background:{c}'></i>{k}</span>" for k, c in MACRO_COLORS.items()
        if k != "Not broken down" or any(e.macros.protein_g + e.macros.carbs_g + e.macros.fat_g == 0 for e in s.entries))
        + "<span style='opacity:.75'>Ring = where each meal's calories come from</span></div>", unsafe_allow_html=True)
    for col, meal_name in zip(st.columns(4), ["breakfast", "lunch", "dinner", "snack"]):
        es = [e for e in s.entries if e.meal == meal_name or (meal_name == "snack" and e.meal not in
                                                              ("breakfast", "lunch", "dinner", "snack"))]
        with col:
            n = len(es)
            st.markdown(f"<div class='el-meal'>{meal_name.capitalize()} <small>· {n} item{'s' if n != 1 else ''}</small>"
                        "</div>", unsafe_allow_html=True)
            st.altair_chart(meal_donut(es), width="stretch")
            if es:
                m = {k: sum(getattr(e.macros, f) for e in es) for k, f in
                     (("Protein", "protein_g"), ("Carbs", "carbs_g"), ("Fat", "fat_g"))}
                st.markdown("<div class='el-macros'>" + " &nbsp; ".join(
                    f"<span><i style='background:{MACRO_COLORS[k]}'></i>{k[0]} <b>{v:.0f} g</b></span>" for k, v in m.items())
                    + "</div>", unsafe_allow_html=True)
    if s.entries:
        st.caption(f"Uncertainty: the true intake is probably between {s.kcal_low:.0f} and {s.kcal_high:.0f} kcal.")
        st.dataframe(pd.DataFrame([{"meal": e.meal, "food": e.description, "kcal": e.macros.kcal,
                                    "range": f"{e.kcal_low:.0f}-{e.kcal_high:.0f}", "protein": e.macros.protein_g,
                                    "carbs": e.macros.carbs_g, "fat": e.macros.fat_g, "source": e.source}
                                   for e in s.entries]), hide_index=True)
    for n in s.targets.notes:
        st.warning(n)
    todays_sets = [x for x in store.state.training_log if x.day == today]
    if todays_sets:
        by_ex: dict = {}
        for x in todays_sets:
            by_ex.setdefault(x.exercise, []).append(x)
        st.markdown("**Training today:** " + "; ".join(
            f"{name} {len(v)} × " + "/".join(str(x.reps) for x in v) + (" s" if name in TIMED else "") + (f" at {max(x.weight_kg for x in v):g} kg"
                                                                         if max(x.weight_kg for x in v) else "")
            for name, v in by_ex.items()))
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
    with c1:
        st.markdown("**Calories (kcal)**")
        st.altair_chart(day_chart("kcal", "kcal_target", "kcal"), width="stretch")
    with c2:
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
        with st.expander("Plan settings: create or regenerate", expanded=expanded):
            st.caption("Built from your profile (sidebar): goal, level, equipment, available days and session length. "
                       "Regenerating replaces the current plan; your logged sets are kept.")
            c1, c2 = st.columns([1, 2])
            n_weeks = c1.number_input("Weeks", 4, 16, 8, step=4, help="Plans run in 4-week blocks; week 4 is a deload.")
            if c2.button("Generate plan from profile", type="primary" if plan is None else "secondary"):
                store.state.plan = generate_plan(store.profile, today, n_weeks=int(n_weeks))
                store.save()
                st.rerun()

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
        sel = st.segmented_control(
            "Week", [w.index for w in plan.weeks], default=cur_idx, key="train_week",
            format_func=lambda i: f"W{i}" + (" (deload)" if plan.weeks[i - 1].deload else "") + (" (now)" if i == cur_idx else ""))
        wk = plan.weeks[(sel or cur_idx) - 1]
        top = max((p.load_pct for s in wk.sessions for p in s.exercises), default=100)
        rpe = max((p.rpe for s in wk.sessions for p in s.exercises), default=7)
        st.caption(f"Load {top:g} % of week 1 · effort up to RPE {rpe:g} · {wk.total_sets} sets this week")
        if wk.deload:
            st.info("Deload week: about 60 % of the usual sets at 90 % load, so your body can recover before the next block.")

        week_start = plan.start + timedelta(days=7 * (wk.index - 1))
        cells = []
        for i in range(7):
            d = week_start + timedelta(days=i)
            s = wk.session_on(WEEKDAYS[d.weekday()])
            head = f"<div class='el-date'><b>{d:%a}</b> {d:%d %b}{' <span class=\"el-badge el-now\">today</span>' if d == today else ''}</div>"
            if s is None:
                cells.append(f"<div class='el-day el-rest{' el-today' if d == today else ''}'>{head}"
                             "<div class='el-meta'>Rest day</div></div>")
                continue
            kind = "Legs" if "legs" in s.focus else "Full body" if "full_body" in s.focus else "Upper"
            status = ("<span class='el-badge el-done'>Done</span>" if d in logged_days else
                      "<span class='el-badge el-missed'>Missed</span>" if d < today else "")
            cells.append(
                f"<div class='el-day{' el-today' if d == today else ''}'>{head}"
                f"<div class='el-name'>{esc(s.name.replace(' (legs)', ''))}</div>"
                f"<span class='el-badge el-{kind.split()[0].lower()}'>{kind}</span> {status}"
                f"<div class='el-meta'>{len(s.exercises)} exercises · {s.total_sets} sets</div></div>")
        st.markdown("<div class='el-grid el-week'>" + "".join(cells) + "</div>", unsafe_allow_html=True)

        # ---- session details
        gap, gap_note = gap_factor(log, today)
        tabs = st.tabs([f"{s.day} · {s.name}" for s in wk.sessions])
        for t, s in zip(tabs, wk.sessions):
            with t:
                rows = []
                for p in s.exercises:
                    r = recommend(p, log, gap)
                    if p.increment_kg <= 0 or not r.next_weight_kg:
                        weight = "Bodyweight" if p.increment_kg <= 0 else "Pick one at RPE ~7"
                    else:
                        weight = f"{r.next_weight_kg * (0.9 if wk.deload else 1):g} kg"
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
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                st.caption(f"{session_date(wk.index, s.day):%A %d %b} · about {store.profile.session_minutes} min. "
                           "RPE 7 = you could do about 3 more reps; RPE 8 = about 2 more.")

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
            st.warning("Missed this week: " + ", ".join(f"{m:%a %d %b}" for m in missed)
                       + ". Trained but didn't log it? Log the sets below with that date.")
            c1, c2 = st.columns([2, 1])
            m = c1.selectbox("Reschedule which?", missed, format_func=lambda d: f"{d:%a %d %b}")
            if c2.button("Move it to a free day"):
                st.info(reschedule_missed(plan, m, today))
                store.save()

        st.button("➕  Log sets", type="primary", key="train_log_btn",
                  on_click=lambda: st.session_state.update(dialog="train"))

        if log:
            with st.expander("Training history"):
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

        for note_ in plan.notes:
            st.caption(note_)
        plan_settings(expanded=False)

    # ---- linked nutrition targets
    st.markdown("#### This week's nutrition targets")
    st.caption("Linked to the plan: training days get more calories than rest days, leg days more protein.")
    monday = today - timedelta(days=today.weekday())
    kinds = {"rest": "Rest", "training": "Training", "leg_day": "Leg day"}
    st.dataframe(pd.DataFrame([{
        "Day": f"{t.day:%a %d %b}", "Type": kinds.get(t.day_type, t.day_type), "Session": t.session or "-",
        "Calories (kcal)": t.kcal, "Protein (g)": t.protein_g, "Carbs (g)": t.carbs_g, "Fat (g)": t.fat_g}
        for t in week_targets(store.profile, monday, plan)]), hide_index=True, width="stretch")

# --------------------------------------------------------------------------- meal plan
with tab_plan:
    st.subheader("7-day meal plan and grocery list")
    st.caption(f"Budget S${store.profile.weekly_food_budget_sgd:.0f}/week - allergies: "
               f"{', '.join(store.profile.allergies) or 'none'} - diet: {store.profile.diet}")
    planner = st.radio("Planner", ["AI (checked by code)", "Rules only"], horizontal=True,
                       index=0 if llm else 1, disabled=llm is None,
                       help="AI suggests the meals; calories, protein and cost are always calculated from the "
                            "food data and checked. Needs OPENAI_API_KEY.")
    if st.button("Generate meal plan"):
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
        (st.error if hard else st.success)(
            f"Week cost S${mp.week_cost_sgd:.2f} (checkout S${mp.checkout_cost_sgd:.2f}, pantry items last longer). "
            + ("Hard constraints OK." if not hard else f"{len(hard)} hard violation(s)!"))
        for x in v:
            st.caption(f"{x['severity']}: {x['type']} {x['day'] or ''} - {x['detail']}")
        for n in mp.notes:
            st.warning(n)
        for d in mp.days:
            with st.expander(f"{d.day:%a %d %b} ({d.day_type}) - {d.total.kcal:.0f}/{d.target_kcal} kcal, "
                             f"{d.total.protein_g:.0f}/{d.target_protein_g} g protein"):
                for m in d.meals:
                    st.markdown(f"- **{m.slot}**: {m.name} x{m.scale:g} - {m.macros.kcal:.0f} kcal, "
                                f"{m.macros.protein_g:.0f} g protein, S${m.cost_sgd:.2f}")
                    if m.ingredients:
                        names = load_groceries()
                        st.caption("  " + ", ".join(f"{names[g].name} {grams:.0f} g" for g, grams in m.ingredients.items()
                                                    if g in names))
        st.markdown("**Grocery list**")
        st.dataframe(pd.DataFrame([g.model_dump() for g in mp.groceries]), hide_index=True)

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
