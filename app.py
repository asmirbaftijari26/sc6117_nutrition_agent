"""Streamlit UI.  Run:  uv run streamlit run app.py"""

from __future__ import annotations

import html
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from agent import config
from agent.coach import Coach
from agent.models import ALLERGENS, DIETS, WEEKDAYS, Profile, SetLog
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
from agent.training.exercises import EQUIPMENT
from agent.training.planner import generate_plan
from agent.training.progression import (
    gap_factor, missed_sessions, next_session, recommend, reschedule_missed, sessions_for,
)

st.set_page_config(page_title="Eat & Lift lah - nutrition and training coach", page_icon="💪", layout="wide")
st.title("Eat & Lift lah")
st.caption("Your nutrition & training coach for Singapore food")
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
.el-today{border-color:#ff4b4b;box-shadow:inset 0 0 0 1px #ff4b4b}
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
.el-now{background:rgba(255,75,75,.16);color:#ff4b4b}
</style>"""


def esc(text) -> str:
    return html.escape(str(text))


tab_log, tab_day, tab_train, tab_plan, tab_chat = st.tabs(
    ["Log a meal", "Today & week", "Training", "Meal plan", "Coach chat"])

# --------------------------------------------------------------------------- log a meal
with tab_log:
    st.subheader("What did you eat?")
    mode = st.radio("Input", ["Photo", "Describe it", "Packaged food (label / barcode)"], horizontal=True)
    meal = st.selectbox("Meal", ["breakfast", "lunch", "dinner", "snack"], index=1)
    if mode == "Photo":
        img = st.file_uploader("Meal photo", type=["jpg", "jpeg", "png", "webp"])
        hint = st.text_input("Optional hint (e.g. 'from the stall at Maxwell')")
        if st.button("Analyse photo", disabled=img is None or llm is None):
            st.session_state.est = pipeline.analyse(text=hint or None, image=img.getvalue())
    elif mode == "Describe it":
        text = st.text_input("e.g. 'large chicken rice with egg and kopi'")
        if st.button("Analyse", disabled=not text):
            st.session_state.est = pipeline.analyse(text=text)
    else:
        c1, c2 = st.columns(2)
        label_img = c1.file_uploader("Photo of the nutrition label", type=["jpg", "jpeg", "png", "webp"])
        label_text = c1.text_area("...or type the label",
                                  placeholder="Brand drink | per 100ml: energy 52 kcal, protein 2.6g, carbohydrate 6.8g, "
                                              "fat 1.6g | serving 250ml | pack 250ml")
        barcode = c2.text_input("Barcode digits (looked up on Open Food Facts)")
        if st.button("Read label", disabled=not (label_img or label_text or barcode)):
            if label_img and llm is None:
                st.error("Reading a label photo needs an OpenAI key - type the values instead.")
            else:
                st.session_state.est = pipeline.analyse(
                    label_text=label_text or None, label_image=label_img.getvalue() if label_img else None,
                    barcode=barcode or None)

    est = st.session_state.get("est")
    if est is not None:
        st.markdown("**Draft estimate** (from the database - confirm below)")
        st.text(est.summary())
        answers: dict[int, dict] = {}
        with st.form("confirm"):
            for i, it in enumerate(est.items):
                st.markdown(f"**{it.label}**")
                a: dict = {}
                if it.source in ("label", "barcode"):
                    if it.label_facts is not None:
                        a["amount"] = st.number_input(f"Amount eaten ({it.label_facts.unit})", 0.0, 5000.0,
                                                      float(it.amount or 100), key=f"amt{i}")
                elif it.source == "model_guess":
                    a["kcal"] = st.number_input("Calories if you know them", 0.0, 5000.0, float(it.macros.kcal), key=f"k{i}")
                else:
                    dish = db.get(it.db_id)
                    options = [m.dish.id for m in db.search(it.label, k=6)]
                    if it.db_id not in options:
                        options.insert(0, it.db_id)
                    chosen = st.selectbox("Dish", options, index=options.index(it.db_id), key=f"dish{i}",
                                          format_func=lambda d: f"{db.get(d).name} ({db.get(d).serving_desc})")
                    if chosen != it.db_id:
                        a["db_id"] = chosen
                        dish = db.get(chosen)
                    if dish.counted:
                        a["quantity"] = st.number_input("How many?", 0.0, 50.0, float(it.quantity), step=1.0, key=f"q{i}")
                    else:
                        a["portion"] = st.radio("Portion", list(PORTION_FACTORS), horizontal=True,
                                                index=list(PORTION_FACTORS).index(it.portion), key=f"p{i}")
                    addon_ids = st.multiselect("Extras", dish.addons, default=[x for x in it.addons if x in dish.addons],
                                               format_func=lambda x: db.addons[x].label if x in db.addons else x, key=f"a{i}")
                    a["addons"] = {x: (x in addon_ids) for x in dish.addons}
                    if it.used_memory:
                        st.caption("Pre-filled from your usual order.")
                answers[i] = a
            if st.form_submit_button("Confirm and log"):
                final = pipeline.finalize(est, answers)
                entries = pipeline.to_entries(final, today, meal)
                for e in entries:
                    store.add_food(e)
                store.save()
                st.session_state.est = None
                st.success(f"Logged {len(entries)} item(s):\n\n" + final.summary())
                for it in final.items:
                    for w in it.allergen_warnings:
                        st.error(w)

    st.divider()
    st.markdown("**Correct a logged meal** - the agent remembers it next time.")
    todays = store.food_on(today)
    if todays:
        entry = st.selectbox("Entry", todays, format_func=lambda e: f"{e.meal}: {e.description} ({e.macros.kcal:.0f} kcal)")
        c1, c2, c3 = st.columns(3)
        actual = c1.number_input("Actual calories (if you know)", 0.0, 5000.0, 0.0)
        if c2.button("Save correction") and actual > 0:
            Coach(store, None, lambda: today, hpb=None).t_correct_meal(entry.id, actual_kcal=actual)
            st.success("Correction saved")
            st.rerun()
        if c3.button("Delete entry"):
            store.remove_food(entry.id)
            st.rerun()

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
    if s.entries:
        st.caption(f"Uncertainty: the true intake is probably between {s.kcal_low:.0f} and {s.kcal_high:.0f} kcal.")
        st.dataframe(pd.DataFrame([{"meal": e.meal, "food": e.description, "kcal": e.macros.kcal,
                                    "range": f"{e.kcal_low:.0f}-{e.kcal_high:.0f}", "protein": e.macros.protein_g,
                                    "carbs": e.macros.carbs_g, "fat": e.macros.fat_g, "source": e.source}
                                   for e in s.entries]), hide_index=True)
    for n in s.targets.notes:
        st.warning(n)

    st.subheader("Last 7 days")
    w = week_summary(store.state.food_log, store.profile, today, plan)
    df = pd.DataFrame([{"day": d.day.strftime("%a %d"), "eaten kcal": d.eaten.kcal, "target kcal": d.targets.kcal,
                        "protein g": d.eaten.protein_g, "protein target": d.targets.protein_g,
                        "type": d.targets.day_type} for d in w["days"]]).set_index("day")
    st.bar_chart(df[["eaten kcal", "target kcal"]], stack=False)
    st.dataframe(df)
    st.caption(f"Days logged: {w['days_logged']} - within 10% of calorie target: {w['days_within_10pct_kcal']} - "
               f"protein target hit: {w['days_protein_hit']}")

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

        # ---- logging
        st.markdown("#### Log sets")
        first = [p.exercise for p in (n["session"].exercises if n["session"] else [])]
        all_ex = first + sorted({p.exercise for w in plan.weeks for s in w.sessions for p in s.exercises} - set(first))
        rx = {}  # prescription per exercise: next session first, then this week, then anything in the plan
        for s_ in ([n["session"]] if n["session"] else []) + cur_wk.sessions + [s_ for w in plan.weeks for s_ in w.sessions]:
            for p_ in s_.exercises:
                rx.setdefault(p_.exercise, p_)
        c = st.columns([3, 2])
        ex = c[0].selectbox("Exercise", all_ex, help="Exercises of your next session come first.")
        day = c[1].date_input("Date", today, max_value=today)
        p = rx[ex]
        r = recommend(p, log, gap)
        c = st.columns(4)
        n_sets = c[0].number_input("Sets", 1, 10, p.sets, key=f"sets_{ex}")
        wt = c[1].number_input("Weight (kg)", 0.0, 500.0, float(r.next_weight_kg or 0.0), step=0.5, key=f"wt_{ex}",
                               help="0 for bodyweight exercises.")
        reps = c[2].number_input("Seconds per set" if p.unit == "s" else "Reps per set", 1, 300 if p.unit == "s" else 50,
                                 p.rep_max if p.unit == "s" else p.rep_min, key=f"reps_{ex}")
        rpe_in = c[3].number_input("RPE (optional)", 0.0, 10.0, 0.0, step=0.5, key=f"rpe_{ex}")
        note = st.text_input("Note: any pain? Tell us here and the load won't go up", key=f"note_{ex}")
        if st.button("Log sets", type="primary"):
            store.add_sets([SetLog(day=day, exercise=ex, weight_kg=wt, reps=int(reps), rpe=rpe_in or None, note=note)
                            for _ in range(int(n_sets))])
            check = screen(note)
            if check.flags:
                st.error(check.message)
            st.success(f"Logged {int(n_sets)} × {int(reps)}{' s' if p.unit == 's' else ''} {ex}"
                       + (f" at {wt:g} kg" if wt else "") + f" on {day:%d %b}.")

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
