"""Streamlit UI.  Run:  uv run streamlit run app.py"""

from __future__ import annotations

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
from agent.training.progression import missed_sessions, next_session, reschedule_missed

st.set_page_config(page_title="Makan & Lift - nutrition and training agent", layout="wide")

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
    c1, c2 = st.columns([1, 3])
    n_weeks = c1.number_input("Weeks", 4, 16, 8, step=4)
    if c1.button("Generate plan from profile"):
        store.state.plan = generate_plan(store.profile, today, n_weeks=int(n_weeks))
        store.save()
        st.rerun()
    if plan is None:
        st.info("No plan yet - fill in your profile (sidebar) and generate one.")
    else:
        violations = check_training_plan(plan, store.profile)
        c2.markdown(f"**{plan.split}**, {plan.days_per_week} days/week from {plan.start:%d %b %Y}. "
                    + ("Constraint check: OK" if not violations else f"Constraint check: {len(violations)} issue(s)"))
        for v in violations:
            c2.warning(f"{v['type']} (week {v['week']}): {v['detail']}")
        for n in plan.notes:
            c2.caption(n)
        wk = plan.week_for(today) or plan.weeks[0]
        st.markdown(f"### Week {wk.index}" + (" - deload" if wk.deload else ""))
        cols = st.columns(max(1, len(wk.sessions)))
        for col, sess in zip(cols, wk.sessions):
            col.markdown(f"**{sess.day} - {sess.name}**")
            for p in sess.exercises:
                col.markdown(f"- {p.exercise}: {p.sets}x{p.rep_min}-{p.rep_max} @RPE {p.rpe:g}")

        st.markdown("### Next session")
        n = next_session(plan, store.state.training_log, today)
        if n["session"]:
            st.markdown(f"**{n['date']:%a %d %b} - {n['session'].name}**" + (" (deload)" if n["deload"] else ""))
            if n["note"]:
                st.info(n["note"])
            st.dataframe(pd.DataFrame([r.model_dump() for r in n["recommendations"]]), hide_index=True)

        missed = [m for m in missed_sessions(plan, store.state.training_log, today) if m >= today - timedelta(days=6)]
        if missed:
            st.warning("Missed this week: " + ", ".join(f"{m:%a %d %b}" for m in missed))
            m = st.selectbox("Reschedule which?", missed, format_func=lambda d: f"{d:%a %d %b}")
            if st.button("Reschedule safely"):
                st.info(reschedule_missed(plan, m, today))
                store.save()

        st.markdown("### Log sets")
        all_ex = sorted({p.exercise for wk_ in plan.weeks for s_ in wk_.sessions for p in s_.exercises})
        with st.form("sets"):
            ex = st.selectbox("Exercise", all_ex)
            c = st.columns(4)
            n_sets = c[0].number_input("Sets", 1, 10, 3)
            wt = c[1].number_input("Weight (kg)", 0.0, 500.0, 20.0, step=0.5)
            reps = c[2].number_input("Reps per set", 1, 50, 8)
            rpe = c[3].number_input("RPE (optional)", 0.0, 10.0, 0.0, step=0.5)
            note = st.text_input("Note (any pain? tell us here)")
            if st.form_submit_button("Log"):
                store.add_sets([SetLog(day=today, exercise=ex, weight_kg=wt, reps=int(reps), rpe=rpe or None, note=note)
                                for _ in range(int(n_sets))])
                check = screen(note)
                if check.flags:
                    st.error(check.message)
                st.success("Logged")
        if store.state.training_log:
            st.dataframe(pd.DataFrame([s.model_dump() for s in store.state.training_log[-30:]]), hide_index=True)

    st.markdown("### This week's nutrition targets (linked to the plan)")
    monday = today - timedelta(days=today.weekday())
    st.dataframe(pd.DataFrame([t.model_dump(exclude={"notes"}) for t in week_targets(store.profile, monday, plan)]),
                 hide_index=True)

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
