"""AI Release Planning Agent - Streamlit UI.

The UI only collects input and shows results. Every number comes from
engine.analysis.analyze(); the LLM in agent/ only explains and runs what-if
changes through the same engine.
"""
from __future__ import annotations

import json
import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from agent.facts import (ROLE_LABEL, build_facts, decision_text, describe_changes, num, schedule_en,
                         whatif_compare, working_days_text)
from agent.llm_agent import ask_what_if, executive_summary, get_client, model_name
from agent.tools import apply_changes
from engine.analysis import analyze
from engine.capacity import OverAllocationError, person_daily_breakdown
from engine.models import scenario_from_dict
from engine.prioritization import explain_score
from engine.tables import (TableError, fingerprint, reset_outputs_if_changed, tables_to_dict,
                           validate_scope, validate_team)
from ui_tables import empty_plan, is_empty, md_list, options_table_html, plan_from_dict

SCENARIOS = Path(__file__).parent / "scenarios"
EXAMPLE = SCENARIOS / "clinic_booking_v3.json"
REASONS = {
    "dev_shortage": "Development needs more person-days than the team has.",
    "qa_shortage": "QA needs more person-days than the team has.",
    "dev_after_deadline": "Development finishes after the release date (day-by-day schedule).",
    "qa_after_deadline": "QA finishes after the release date: it can only test what development has finished.",
    "missing_estimates": "Some features have no effort estimate and are not ranked.",
    "must_have_unestimated": "A must-have feature has no effort estimate, so no option can be recommended.",
    "no_scope": "There are no features, so there is nothing to check against the release date.",
    "schedule_unknown": "The finish date is unknown: the work does not finish in the day-by-day schedule "
                        "(no delay figure is shown, because there is none).",
    "no_dev_capacity": "The team has no developer with time for this project.",
    "no_qa_capacity": "The team has no tester with time for this project, so QA work can never finish.",
}

st.set_page_config(page_title="AI Release Planning Agent", page_icon="🚀", layout="wide")


# ---------------- state <-> tables ----------------

def set_plan(plan: dict) -> None:
    """Replace the whole plan in the session (used for a new session, the example and JSON import)."""
    for k in ("project", "start", "end", "focus", "people_df", "loans_df", "features_df", "streams_df"):
        st.session_state[k] = plan[k]
    st.session_state.summary = None
    st.session_state.chat = []
    # Editors restart from the new tables (otherwise old cell edits would be re-applied).
    st.session_state.editor_gen = st.session_state.get("editor_gen", 0) + 1


def load_into_state(data: dict) -> None:
    set_plan(plan_from_dict(data))


def _header() -> dict:
    return {"project": st.session_state.project, "start": str(st.session_state.start),
            "end": str(st.session_state.end), "focus_factor": st.session_state.focus}


def state_to_dict(people_df, loans_df, features_df, streams_df) -> dict:
    """Raises TableError (listing every problem) instead of dropping rows silently."""
    return tables_to_dict(_header(), people_df.to_dict("records"), loans_df.to_dict("records"),
                          features_df.to_dict("records"), streams_df.to_dict("records"))


if "people_df" not in st.session_state:  # only a new session; existing edits are kept
    set_plan(empty_plan())


def load_clinic_example() -> None:
    load_into_state(json.loads(EXAMPLE.read_text(encoding="utf-8")))
    st.session_state["pending_step"] = "1. Team & timeline"


def api_key():
    try:
        return st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:
        return os.environ.get("ANTHROPIC_API_KEY")


client = get_client(api_key())

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Scenario")
    st.caption("Load an example, start empty, or open a saved scenario.")
    st.button("📋 Load the clinic example", key="load_clinic", type="primary", width="stretch",
              on_click=load_clinic_example,
              help="Clinic booking system v3.0: 4 developers, 2 testers, 4 features. Replaces the current plan.")
    with st.expander("Other examples"):
        examples = sorted(p.name for p in SCENARIOS.glob("*.json"))
        pick = st.selectbox("Example scenario", examples,
                            index=examples.index(EXAMPLE.name) if EXAMPLE.name in examples else 0,
                            help="loan_and_vacation_check = one developer with 50% on another project and a "
                                 "vacation day: check the 6.0 person-days by hand.")
        if st.button("Load this example", help="Replaces the current plan."):
            load_into_state(json.loads((SCENARIOS / pick).read_text(encoding="utf-8")))
            st.rerun()
    if st.button("Start an empty plan", key="new_plan", width="stretch", help="Clears every table."):
        set_plan(empty_plan())
        st.rerun()
    up = st.file_uploader("Load a scenario (JSON)", type="json",
                          help="A file saved with 'Save scenario (JSON)'. Replaces the current plan.")
    if up is not None and st.session_state.get("loaded_file") != up.name + str(up.size):
        try:
            load_into_state(json.load(up))
            st.session_state.loaded_file = up.name + str(up.size)
            st.rerun()
        except Exception as exc:
            st.error(f"Could not read this file: {exc}")
    st.divider()
    if client:
        st.caption(f"AI connected: {model_name()}.")
    else:
        st.info("**Offline mode:** no API key. Everything works except free-text questions in step 4.")

# ---------------- header ----------------
st.title("AI Release Planning Agent 🚀")
st.markdown("Check whether your team can deliver the planned scope by the release date.")
with st.expander("How it works"):
    st.markdown(
        "This tool checks whether your team can deliver the planned scope by the release date.  \n"
        "You enter the team (with vacations and time on other projects), the features and their effort "
        "estimates.  \n"
        "It calculates capacity per person and a day-by-day schedule, so you see both the gap and the timing.  \n"
        "You can test changes on a copy of the plan, and the product manager makes the final decision.")

STEPS = ["1. Team & timeline", "2. Scope", "3. Analysis", "4. Ask the agent"]
if "pending_step" in st.session_state:  # set by Back / Next; must be applied before the tabs exist
    st.session_state["step"] = st.session_state.pop("pending_step")
# Top navigation stays: every step's content still runs on each rerun, so entered values are kept.
tab_team, tab_scope, tab_result, tab_agent = st.tabs(STEPS, key="step", on_change="rerun")


# Messages from the step checks that mean "not filled in yet" rather than "filled in wrong".
# They disable Next with neutral guidance; every other error is real bad input and shown in red.
MISSING_MARKS = ("Add at least one", "the name is empty", "no team member is selected",
                 "are both required", "no feature is selected")
EMPTY_MARK = "Add at least one"  # an empty table: the hint at the top of the step already says what to do


def is_missing(message: str) -> bool:
    return any(mark in message for mark in MISSING_MARKS)


def bullets(items) -> str:
    return "\n".join(f"- {x}" for x in items)


def step_footer(i: int, check=None) -> None:
    """Back / Next at the bottom of step i. `check()` returns (errors, warnings).

    Any error disables Next. Real bad input is shown in red; missing input gets a short neutral
    note (none for an empty table, whose hint is at the top); warnings never block.
    """
    errors, warnings = check() if check else ([], [])
    invalid = [e for e in errors if not is_missing(e)]
    missing = [e for e in errors if is_missing(e) and EMPTY_MARK not in e]
    st.divider()
    if invalid:
        st.error("**Fix before continuing:**\n" + bullets(invalid))
    if missing:
        st.info("**To continue, complete:**\n" + bullets(missing))
    if warnings:
        st.warning("**Check** (does not block Next):\n" + bullets(warnings))
    back, _, nxt = st.columns([1, 4, 1])
    if i > 0 and back.button(f"← Back: {STEPS[i - 1]}", key=f"back_{i}", width="stretch"):
        st.session_state["pending_step"] = STEPS[i - 1]
        st.rerun()
    if i < len(STEPS) - 1:
        clicked = nxt.button(f"Next: {STEPS[i + 1]} →", key=f"next_{i}", type="primary", width="stretch",
                             disabled=bool(errors),
                             help="Complete this step to continue." if errors else None)
        if clicked and not errors:  # disabled already; checked again so a stale click never skips a step
            st.session_state["pending_step"] = STEPS[i + 1]
            st.rerun()


GEN = st.session_state.get("editor_gen", 0)
START_HINT = "**Start here.** Add one row per team member below, or use **📋 Load the clinic example** in the sidebar."
SCOPE_HINT = "**Add the scope.** Add each feature, then at least one stream per feature."

with tab_team:
    team_hint = st.empty()  # filled after the editor, so it reacts to rows just added
    c1, c2, c3, c4 = st.columns(4)
    st.session_state.project = c1.text_input("Project", st.session_state.project,
                                             placeholder="e.g. Clinic booking v3.0")
    st.session_state.start = c2.date_input("Start date", st.session_state.start)
    st.session_state.end = c3.date_input("Release date", st.session_state.end)
    st.session_state.focus = c4.slider("Focus factor", 0.1, 1.0, float(st.session_state.focus), 0.05,
                                       help="Share of work time that goes to project work "
                                            "(not meetings, incidents, support).")
    st.subheader("Team", help="Allocation = share of the person's day planned for this project. Vacation "
                              "without a date is spread evenly over the period; a dated vacation day "
                              "(YYYY-MM-DD, comma separated) removes that exact day.")
    st.caption("Add one row per person: name, role and allocation.")
    people_df = st.data_editor(
        st.session_state.people_df, num_rows="dynamic", key=f"people_editor_{GEN}", width="stretch",
        column_config={"Name": st.column_config.TextColumn(required=True),
                       "Role": st.column_config.SelectboxColumn(options=["dev", "qa"], required=True,
                                                                default="dev"),
                       "Allocation %": st.column_config.NumberColumn(
                           min_value=0, max_value=100, step=5, default=100, format="%g",
                           help="Share of this person's working day planned for this release. 100 = full time."),
                       "Vacation days (no date)": st.column_config.NumberColumn(
                           min_value=0, step=1, default=0, help="Vacation days without a date, spread evenly over the period."),
                       "Vacation dates": st.column_config.TextColumn(
                           help="Exact vacation days, YYYY-MM-DD, comma separated."),
                       "Available from": st.column_config.DateColumn(
                           help="Optional: first day on the project (temporary hire). Empty = from the start."),
                       "Available to": st.column_config.DateColumn(
                           help="Optional: last day on the project. The person does not come back after it, "
                                "even after the release date. Empty = stays to the end.")})
    st.subheader("Team Allocation Across Projects",
                 help="On the dates entered, time for this release = the person's allocation above minus the "
                      "allocation here. Allocation (%) is a share of one working day: 50 means half a day, 100 "
                      "the whole day. Next is disabled while anyone is above 100% on any day.")
    st.caption("Add time a team member spends on other projects; it is deducted from this release "
               "(50 means half a day).")
    loans_df = st.data_editor(
        st.session_state.loans_df, num_rows="dynamic", key=f"loans_editor_{GEN}", width="stretch",
        column_config={"Team Member": st.column_config.SelectboxColumn(
                           options=[n for n in people_df["Name"].dropna() if str(n).strip()], required=True),
                       "Project Name": st.column_config.TextColumn(help="The other project."),
                       "Start Date": st.column_config.DateColumn(required=True),
                       "End Date": st.column_config.DateColumn(required=True),
                       "Allocation (%)": st.column_config.NumberColumn(
                           min_value=0, max_value=100, step=5, default=50, format="%g",
                           help="Share of the working day on the other project: 50 = half a day.")})
    step_footer(0, lambda: validate_team(_header(), people_df.to_dict("records"), loans_df.to_dict("records")))

with tab_scope:
    scope_hint = st.empty()
    st.subheader("Features", help="The product manager sets the business value (1-10) and may mark a feature "
                                  "as must-have. The system computes the priority score from it.")
    st.caption("Add each feature with its business value.")
    features_df = st.data_editor(
        st.session_state.features_df, num_rows="dynamic", key=f"features_editor_{GEN}", width="stretch",
        column_config={"Feature": st.column_config.TextColumn(required=True),
                       "Business value (1-10)": st.column_config.NumberColumn(min_value=1, max_value=10, step=1,
                                                                              default=5),
                       "Must-have": st.column_config.CheckboxColumn(default=False)})
    st.subheader("Streams (parts of a feature)",
                 help="Days are per person: effort = people × days. QA of a stream starts after its development "
                      "ends. A feature without a stream has no effort estimate.")
    st.caption("Add at least one stream per feature with people and days per person.")
    streams_df = st.data_editor(
        st.session_state.streams_df, num_rows="dynamic", key=f"streams_editor_{GEN}", width="stretch",
        column_config={"Feature": st.column_config.SelectboxColumn(
                           options=[n for n in features_df["Feature"].dropna() if str(n).strip()], required=True),
                       "Stream": st.column_config.TextColumn(default="Main"),
                       "Devs": st.column_config.NumberColumn(min_value=0, step=1, default=1),
                       "Dev days per person": st.column_config.NumberColumn(min_value=0, step=0.5, default=0),
                       "Testers": st.column_config.NumberColumn(min_value=0, step=1, default=1),
                       "QA days per person": st.column_config.NumberColumn(min_value=0, step=0.5, default=0)})
    step_footer(1, lambda: validate_scope(features_df.to_dict("records"), streams_df.to_dict("records")))

empty_now = is_empty(people_df, features_df)
if empty_now["people"]:
    team_hint.info(START_HINT)
if empty_now["features"]:
    scope_hint.info(SCOPE_HINT)

# Any change to any input clears the old summary and chat: they described another plan.
reset_outputs_if_changed(st.session_state, fingerprint(
    _header(), people_df.to_dict("records"), loans_df.to_dict("records"),
    features_df.to_dict("records"), streams_df.to_dict("records")))

# ---------------- analysis (runs on every change, it takes milliseconds) ----------------
error = None
try:
    scenario_dict = state_to_dict(people_df, loans_df, features_df, streams_df)
    with st.sidebar:
        st.download_button("Save scenario (JSON)", json.dumps(scenario_dict, ensure_ascii=False, indent=2),
                           file_name="scenario.json", mime="application/json")
    scenario = scenario_from_dict(scenario_dict)
    a = analyze(scenario)
except OverAllocationError as exc:
    error = exc
except Exception as exc:  # bad input, including TableError
    error = exc


def show_block(exc):
    if isinstance(exc, OverAllocationError):
        st.error("The plan is blocked: someone is planned above 100%. Fix the Team or Team Allocation Across Projects tables first.")
        st.dataframe(pd.DataFrame([{"Person": c.person, "Day": c.day, "Problem": c.detail}
                                   for c in exc.conflicts[:200]]), width="stretch")
    elif isinstance(exc, TableError) and all(is_missing(p) for p in exc.problems):
        # incomplete rows, nothing wrong yet: neutral note, no red error
        st.info("**Not ready yet.** Complete these fields in step 1 or 2:\n" + bullets(exc.problems))
    elif isinstance(exc, TableError):
        st.error("The plan is blocked: the input tables do not match. Nothing was dropped silently; "
                 "fix these rows first.")
        st.dataframe(pd.DataFrame({"Problem": exc.problems}), width="stretch", hide_index=True)
    else:
        st.error(f"Cannot analyze this input: {exc}")


NOT_READY = "**No analysis yet.** " + " ".join(
    t for t, missing in (("Add a team in step 1.", empty_now["people"]),
                         ("Add a scope in step 2.", empty_now["features"]))
    if missing)

with tab_result:
    if empty_now["people"] or empty_now["features"]:
        st.info(NOT_READY)  # no capacity, gap or "on time" claims from an empty plan
    elif error:
        show_block(error)
    else:
        facts = build_facts(a)
        if a.feasible:
            st.success("The scope fits the capacity and the schedule finishes by the release date.")
        else:
            st.warning("The plan does not fit as it is:\n\n" + "\n".join(f"- {REASONS[r]}" for r in a.reasons))

        m = st.columns(5)
        m[0].metric("Working days", a.working_days)
        m[1].metric("Dev capacity / effort", f"{num(a.dev_capacity)} / {num(a.dev_effort)}",
                    f"{a.dev_balance:+.1f} days")
        m[2].metric("QA capacity / effort", f"{num(a.qa_capacity)} / {num(a.qa_effort)}",
                    f"{a.qa_balance:+.1f} days")
        m[3].metric("Schedule", schedule_en(a.schedule) if a.unscored != a.work_order else "No forecast")
        m[4].metric("Bottleneck", {None: "None", "dev": "Development", "qa": "QA", "both": "Both"}[a.bottleneck])

        st.subheader("How the capacity was calculated",
                     help="Per person: available days = Σ over working days of (allocation − allocation to other "
                          "projects that day), 0 on a dated vacation day, then undated vacation spread evenly; "
                          f"capacity = available × focus {scenario.focus_factor:g}. Entered by the team lead "
                          "(allocation, vacations, other projects); calculated by the system.")
        if a.holidays:
            st.caption("Holidays deducted: " + ", ".join(f"{n} ({d:%d/%m})" for d, n in a.holidays))
        st.caption("Capacity per person, after vacations, other projects and the focus factor.")
        person_of = {p.name: p for p in scenario.people}
        cap_rows = []
        for role in ("dev", "qa"):
            for p in a.people[role]:
                src = person_of[p.name]
                cap_rows.append({
                    "Person": p.name, "Role": role, "Allocation": f"{src.allocation:.0%}",
                    "Working days": p.working_days,
                    "Vacation dates": ", ".join(d.strftime("%d/%m") for d in src.vacation_dates) or "-",
                    "Vacation days (no date)": src.vacation_days,
                    "Other projects": "; ".join(
                        f"{l.project} {l.share:.0%} {l.start:%d/%m}–{l.end:%d/%m}" for l in src.loans) or "-",
                    "Vacation days counted": p.vacation_days, "Days on other projects": round(p.lent_days, 1),
                    "Available days": round(p.available_days, 1),
                    f"× focus {scenario.focus_factor:g} = capacity": round(p.capacity_days, 1)})
        st.dataframe(pd.DataFrame(cap_rows), width="stretch", hide_index=True)
        st.caption(f"Development: {num(a.dev_capacity)} − {num(a.dev_effort)} = {a.dev_balance:+.1f}.   "
                   f"QA: {num(a.qa_capacity)} − {num(a.qa_effort)} = {a.qa_balance:+.1f}.")

        with st.expander("Check one person day by day (vacations and time on other projects)",
                         expanded=any(p.loans for p in scenario.people)):
            names = [p.name for p in scenario.people]
            default = next((i for i, p in enumerate(scenario.people) if p.loans), 0)
            who = st.selectbox("Person", names, index=default, key="daily_person")
            daily = pd.DataFrame(person_daily_breakdown(person_of[who], scenario))
            st.dataframe(daily, width="stretch", hide_index=True, column_config={
                "Allocation": st.column_config.NumberColumn(format="percent"),
                "Allocated to other projects": st.column_config.NumberColumn(format="percent"),
                "Share for this project": st.column_config.NumberColumn(format="%.2f"),
                "Capacity (× focus)": st.column_config.NumberColumn(format="%.2f")})
            total = daily["Capacity (× focus)"].sum()
            st.info(f"**{who}: total = {num(total)} person-days.** Each day: (allocation − other projects) × focus "
                    f"{scenario.focus_factor:g}; a dated vacation day is 0 and is not counted twice "
                    "with other-project time on the same day.")

        cap_df = pd.DataFrame({"Team": ["Development", "Development", "QA", "QA"],
                               "Type": ["Capacity", "Required effort"] * 2,
                               "Person-days": [a.dev_capacity, a.dev_effort, a.qa_capacity, a.qa_effort]})
        st.plotly_chart(px.bar(cap_df, x="Team", y="Person-days", color="Type", barmode="group",
                               title="Capacity vs. required effort"), width="stretch")

        st.subheader("Priority score",
                     help="Score = business value ÷ (dev person-days + QA person-days) = value per person-day; "
                          "× 100 = value per 100 person-days. Business value: product manager. Effort: team leads. "
                          "Score: system. Decision: product manager. 'Per bottleneck' divides only by the "
                          "bottleneck team's days.")
        st.caption("Business value per 100 person-days; must-have features come first.")
        st.dataframe(pd.DataFrame([{
            "Rank": p.rank, "Feature": p.name, "Must-have": p.must_have, "Business value": p.business_value,
            "Dev days": p.dev_effort, "QA days": p.qa_effort, "Calculation": p.formula,
            "Per bottleneck": None if p.bottleneck_score is None else round(p.bottleneck_score, 1),
            "Tier": p.tier} for p in a.priorities]), width="stretch", hide_index=True)
        fnames = [f.name for f in scenario.features]
        if fnames:
            reminders = next((i for i, n in enumerate(fnames) if "reminder" in n.lower()), 0)
            pick_f = st.selectbox("Show the full calculation for", fnames, index=reminders, key="score_feature")
            feat = scenario.feature(pick_f)
            steps = explain_score(feat, decision_text(pick_f, a))
            st.info(f"**{pick_f}: {steps[3]['Calculation']}**")
            st.table(pd.DataFrame(steps).set_index("Step"))

        st.subheader("Schedule: development, then QA")
        bars = []
        for s in a.schedule.streams:
            if s.dev_start:
                bars.append({"Task": f"{s.feature} · {s.stream}", "Phase": "Development", "Start": s.dev_start,
                             "Finish": (s.dev_end or s.dev_start) + timedelta(days=1)})
            if s.qa_start:
                bars.append({"Task": f"{s.feature} · {s.stream}", "Phase": "QA", "Start": s.qa_start,
                             "Finish": (s.qa_end or s.qa_start) + timedelta(days=1)})
        if bars:
            fig = px.timeline(pd.DataFrame(bars), x_start="Start", x_end="Finish", y="Task", color="Phase")
            fig.update_yaxes(autorange="reversed")
            fig.add_vline(x=pd.Timestamp(scenario.end + timedelta(days=1)).timestamp() * 1000,
                          line_dash="dash", annotation_text="Release date")
            st.plotly_chart(fig, width="stretch")
            bd = pd.DataFrame(a.schedule.burndown)
            st.plotly_chart(px.line(bd, x="date", y="remaining", markers=False,
                                    title="Remaining work (person-days)"), width="stretch")

        st.subheader("Options to close the gap",
                     help="Every feature set that fits both capacities (must-haves always in) is checked, best "
                          "business value first. Only sets that finish by the release date in the day-by-day "
                          "schedule are offered. The system proposes; the product manager decides.")
        if a.search_exhaustive:
            st.caption("Exact search: only sets that finish on time are offered.")
        else:
            st.warning("**Limited search** – not an exact search: " + "; ".join(a.search_notes)
                       + ". A better option may exist that was not checked.")
        if a.recommendation_blocked:
            st.error("No option is recommended. " + a.recommendation_blocked)
        if a.late_reference:
            r = a.late_reference
            when = ("**finish date unknown**" if r.late_working_days is None
                    else f"still **{working_days_text(r.late_working_days)} late**")
            st.warning(f"Not an option: deferring {', '.join(r.deferred) or 'nothing'} balances the totals "
                       f"(QA {r.qa_balance:+.1f}, dev {r.dev_balance:+.1f}) but the day-by-day schedule is "
                       f"{when} (order: {' → '.join(r.work_order)}). "
                       f"It is shown only to explain why it is not enough.")
        if a.plans:
            # Full text, wrapped, one feature per line; every name is HTML-escaped.
            st.html(options_table_html(a.plans, {f.name: f.business_value for f in scenario.features}))
            st.caption("Total business value kept = sum of the kept features (each 1-10); balances in "
                       "person-days (+ surplus, − shortage).")
        mh = a.must_have_cost
        if mh and mh.get("value_lost") is not None and mh["value_lost"] > 0:
            st.info(f"The must-have marks cost {mh['value_lost']} business-value points compared with the best "
                    f"on-time plan without them ({mh['value_with_must_have']} vs {mh['value_without']}).")
        elif mh and mh.get("value_lost") is None:
            st.info("The cost of the must-have marks cannot be computed: there is no on-time plan "
                    + ("with them." if mh["value_with_must_have"] is None else "without them."))

        st.subheader("Test changes to your release plan",
                     help="The preview is calculated on a copy of the plan: your tables are not changed. If you "
                          "choose both a feature to defer and a person to add, the preview shows their combined "
                          "effect.")
        st.caption("Choose a change to preview it on a copy of the plan.")
        w1, w2 = st.columns(2)
        with w1:
            defer = st.multiselect("1. Defer features from this release (optional)",
                                   [f.name for f in scenario.features], key="wi_defer")
        with w2:
            role_pick = st.radio("2. Add one full-time person (optional)", ["none", "dev", "qa"],
                                 format_func=lambda r: ROLE_LABEL[None if r == "none" else r],
                                 horizontal=True, key="wi_role")
            add_role = None if role_pick == "none" else role_pick
            f_date, t_date = scenario.start, scenario.end
            if add_role:  # dates only matter when someone is added
                add_from, add_to = st.columns(2)
                f_date = add_from.date_input("Joins on", scenario.start, min_value=scenario.start,
                                             max_value=scenario.end, key="wi_from")
                t_date = add_to.date_input("Leaves after", scenario.end, min_value=scenario.start,
                                           max_value=scenario.end, key="wi_to")
                st.caption("Keep the whole period, or narrow it for a temporary hire.")
        if not defer and not add_role:
            st.info("Choose a feature to defer and/or a person to add to see a preview.")
        else:
            try:
                if t_date < f_date:
                    raise ValueError("'Leaves after' is before 'Joins on'.")
                changes = describe_changes(defer, add_role, f_date, t_date, scenario.start, scenario.end)
                st.markdown("**Selected changes** (applied together):\n" + "\n".join(f"- {c}" for c in changes))
                b = analyze(apply_changes(scenario, defer, add_role, f_date, t_date))
                cmp = whatif_compare(a, b)
                st.dataframe(pd.DataFrame(cmp["rows"]), width="stretch", hide_index=True)
                st.markdown(f"**Schedule impact:** {cmp['impact']}")
                cols = st.columns(3 if cmp["alt_order"] else 2)
                cols[0].markdown("**Work order – current plan**\n" + md_list(cmp["current_order"]))
                cols[1].markdown(f"**Work order – preview** ({schedule_en(b.schedule).lower()})\n"
                                 + (md_list(cmp["new_order"]) or "No features left."))
                if cmp["alt_order"]:
                    alt = "on time" if cmp["alt_late"] == 0 else f"{working_days_text(cmp['alt_late'])} late"
                    cols[2].markdown(f"**Best alternative order, same scope** ({alt})\n"
                                     + md_list(cmp["alt_order"]))
                if cmp["caveat"]:
                    st.warning(cmp["caveat"])
                else:
                    st.success("With these changes the day-by-day schedule finishes by the release date.")
                st.caption("This is a preview only. To adopt it, change the tables in tabs 1 and 2.")
            except Exception as exc:
                show_block(exc)

        st.subheader("Executive summary")
        st.caption("Summarizes the current plan from steps 1 and 2, not the preview above.")
        if st.button("Write the summary with AI" if client else "Write the summary (template, no API key)"):
            st.session_state.summary = executive_summary(a, client)
        ans = st.session_state.get("summary")
        if ans:
            st.markdown(ans.text.replace("\n", "  \n"))
            st.caption({"llm": "Written by the model; every number was filled in from the engine.",
                        "template": "Template text. " + ans.note}.get(ans.source, ans.note))
    step_footer(2)

with tab_agent:
    st.caption("Ask a what-if question, for example: \"What if we hire another tester for April?\"")
    with st.expander("How the agent answers"):
        st.markdown("The agent changes a **copy** of the plan with tools, the engine recomputes, and the answer "
                    "can only quote the engine's numbers. The changes it tried are listed under each answer.")
    if empty_now["people"] or empty_now["features"]:
        st.info(NOT_READY)
    elif error:
        show_block(error)
    else:
        for turn in st.session_state.get("chat", []):
            with st.chat_message("user"):
                st.write(turn["q"])
            with st.chat_message("assistant"):
                st.markdown(turn["a"].text.replace("\n", "  \n"))
                if turn["a"].tool_calls:
                    st.caption("Changes tried: " + "; ".join(
                        f"{c['tool']}({', '.join(f'{k}={v}' for k, v in c['input'].items())})"
                        + ("" if c["ok"] else f" → rejected: {c.get('error')}") for c in turn["a"].tool_calls))
        q = st.chat_input("Your question", disabled=client is None)
        if client is None:
            st.info("**Offline mode:** free-text questions need an API key. Use **Test changes to your "
                    "release plan** in step 3 instead.")
        if q:
            with st.spinner("Thinking…"):
                st.session_state.chat.append({"q": q, "a": ask_what_if(q, scenario, a, client)})
            st.rerun()
    step_footer(3)
