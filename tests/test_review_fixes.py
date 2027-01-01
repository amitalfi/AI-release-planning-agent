"""Regression tests for the review fixes (no API key, no network)."""
from datetime import date
from pathlib import Path

import pytest

from agent.facts import build_facts, whatif_compare
from agent.llm_agent import executive_summary
from agent.tools import add_person, defer_feature
from engine import optimizer
from engine.analysis import analyze
from engine.capacity import person_daily_breakdown
from engine.models import Feature, Person, Scenario, Stream, load_scenario
from engine.schedule import MAX_EXTRA_DAYS
from engine.prioritization import explain_score
from engine.tables import TableError, fingerprint, reset_outputs_if_changed, tables_to_dict

ROOT = Path(__file__).resolve().parents[1] / "scenarios"
EXAMPLE = ROOT / "clinic_booking_v3.json"
CHECK = ROOT / "loan_and_vacation_check.json"
CAL = "Doctor calendar drag and drop"
REMINDERS = "Automatic patient reminders"


@pytest.fixture
def example():
    return load_scenario(EXAMPLE)


# ---------- 1. optimizer: only on-time options, honest about its limits ----------

def test_late_plan_is_never_offered(example):
    a = analyze(example)
    assert a.plans and all(p.schedule_ok for p in a.plans)
    assert a.late_reference is not None and not a.late_reference.schedule_ok
    assert a.search_exhaustive and a.search_notes == []
    assert a.recommendation_blocked is None


def test_schedule_check_limit_marks_search_as_limited(example, monkeypatch):
    monkeypatch.setattr(optimizer, "MAX_SCHEDULE_CHECKS", 1)
    a = analyze(example)
    assert a.search_exhaustive is False
    assert any("daily schedule" in n for n in a.search_notes)
    assert a.plans == []  # the one checked set is late: nothing is offered
    assert a.recommendation_blocked
    assert "search_limited" in build_facts(a)


def test_fitting_set_limit_marks_search_as_limited(example, monkeypatch):
    monkeypatch.setattr(optimizer, "MAX_FITTING_SETS", 1)
    a = analyze(example)
    assert a.search_exhaustive is False
    assert any("fitting feature sets" in n for n in a.search_notes)


def test_skipped_order_search_marks_search_as_limited(example, monkeypatch):
    monkeypatch.setattr(optimizer, "MAX_ORDER_SEARCH", 0)
    a = analyze(example)
    assert a.search_exhaustive is False
    assert any("work orders" in n for n in a.search_notes)


def test_must_have_cost_compares_on_time_plans_only(example):
    example.feature(CAL).must_have = True
    a = analyze(example)
    mh = a.must_have_cost
    # Without marks the best plan by totals (value 20) is late, so the honest
    # comparison is with the best on-time plan (value 17), not 20.
    assert mh["value_without"] == 17
    assert mh["value_with_must_have"] == 17
    assert mh["value_lost"] == 0


def test_must_have_without_estimate_blocks_recommendation(example):
    example.features.append(Feature("Audit log", 7, [], must_have=True))
    a = analyze(example)
    assert a.plans == [] and a.late_reference is None
    assert "must_have_unestimated" in a.reasons
    assert "Audit log" in a.recommendation_blocked
    text = executive_summary(a, client=None).text
    assert "No option is recommended" in text and "Audit log" in text


def test_must_have_with_zero_effort_stream_also_blocks(example):
    example.features.append(Feature("Audit log", 7, [Stream("s", 1, 0, 1, 0)], must_have=True))
    assert analyze(example).recommendation_blocked


# ---------- 2. tables -> scenario: nothing dropped silently ----------

HEADER = {"project": "t", "start": "2027-01-03", "end": "2027-01-14", "focus_factor": 0.8}
PERSON = {"Name": "Dev A", "Role": "dev", "Allocation %": 100, "Vacation days (no date)": 0, "Vacation dates": ""}
FEATURE = {"Feature": "F", "Business value (1-10)": 5, "Must-have": False}
STREAM = {"Feature": "F", "Stream": "s", "Devs": 1, "Dev days per person": 4, "Testers": 1, "QA days per person": 2}
LOAN = {"Person": "Dev A", "Other project": "X", "From": date(2027, 1, 3), "To": date(2027, 1, 6), "Share %": 50}


def _problems(people=(PERSON,), loans=(), features=(FEATURE,), streams=(STREAM,), header=HEADER):
    with pytest.raises(TableError) as err:
        tables_to_dict(header, list(people), list(loans), list(features), list(streams))
    return " | ".join(err.value.problems)


def test_valid_tables_convert():
    d = tables_to_dict(HEADER, [PERSON], [LOAN], [FEATURE], [STREAM])
    assert d["people"][0]["loans"][0] == {"project": "X", "start": "2027-01-03", "end": "2027-01-06",
                                          "share": 0.5}
    assert d["features"][0]["streams"][0]["dev_days"] == 4


def test_loan_of_renamed_person_is_blocked():
    renamed = dict(PERSON, Name="Dev Alpha")
    assert "'Dev A' is not in the team table" in _problems(people=[renamed], loans=[LOAN])


def test_orphan_stream_is_blocked():
    renamed = dict(FEATURE, Feature="F2")
    assert "feature 'F' is not in the features table" in _problems(features=[renamed])


def test_duplicate_names_are_blocked():
    p = _problems(people=[PERSON, dict(PERSON)], features=[FEATURE, dict(FEATURE)],
                  streams=[STREAM, dict(STREAM)])
    assert "'Dev A' appears more than once" in p
    assert "'F' appears more than once" in p
    assert "two streams named 's'" in p


def test_invalid_dates_are_blocked():
    assert "not a valid date" in _problems(people=[dict(PERSON, **{"Vacation dates": "2027-02-30"})])
    assert "not a valid date" in _problems(loans=[dict(LOAN, From="07/01/2027")])
    assert "'End Date' (2027-01-06) is before 'Start Date' (2027-01-09)" in _problems(loans=[dict(LOAN, From=date(2027, 1, 9))])
    assert "both required" in _problems(loans=[dict(LOAN, To=None)])
    assert "before the start date" in _problems(header=dict(HEADER, end="2027-01-01"))


def test_loan_without_person_is_blocked():
    assert "no team member is selected" in _problems(loans=[dict(LOAN, Person=None)])


def test_empty_editor_rows_are_ignored():
    empty = {k: float("nan") for k in PERSON}
    d = tables_to_dict(HEADER, [PERSON, empty], [], [FEATURE], [STREAM])
    assert len(d["people"]) == 1


# ---------- 3. summary and chat are cleared on every scenario change ----------

def test_outputs_reset_when_scenario_changes():
    state = {}
    fp1 = fingerprint(HEADER, [PERSON], [], [FEATURE], [STREAM])
    assert reset_outputs_if_changed(state, fp1)
    state["summary"], state["chat"] = "old summary", [{"q": "old"}]
    assert not reset_outputs_if_changed(state, fp1)  # same input: kept
    assert state["summary"] == "old summary"
    fp2 = fingerprint(HEADER, [dict(PERSON, **{"Allocation %": 50})], [], [FEATURE], [STREAM])
    assert fp2 != fp1
    assert reset_outputs_if_changed(state, fp2)
    assert state["summary"] is None and state["chat"] == []


# ---------- 4. deferring the doctor calendar: new order + caveat ----------

def test_defer_doctor_calendar_shows_new_order_and_caveat(example):
    a = analyze(example)
    b = analyze(defer_feature(example, CAL))
    cmp = whatif_compare(a, b)
    assert cmp["new_order"] == ["Monthly cancellations report", REMINDERS, "Online deposit payment"]
    assert cmp["late_working_days"] == 9
    assert "Not a full solution" in cmp["caveat"] and "9 working days" in cmp["caveat"]
    assert "Every order of these 3 features was tried; none is less late." in cmp["caveat"]
    assert cmp["alt_order"] is None  # the priority order is already the least late
    assert [r[""] for r in cmp["rows"]] == ["Development balance", "QA balance", "Schedule (each plan's priority order)",
                                            "Business value in scope"]


def test_template_summary_does_not_sell_the_late_cut(example):
    text = executive_summary(analyze(example), client=None).text
    assert "not a full solution" in text and "still 9 working days late" in text
    assert f"Option 1: defer {CAL}" not in text
    assert "Best option that finishes on time: Option 1: defer Online deposit payment" in text


def test_all_plan_facts_are_on_time(example):
    f = build_facts(analyze(example))
    plan_keys = [k for k in f if k.startswith("plan_")]
    assert plan_keys and all("finishes on time" in f[k] and "late" not in f[k] for k in plan_keys)


# ---------- 5. visible calculation with who enters and who decides ----------

def test_reminders_score_full_calculation(example):
    steps = {s["Step"]: s for s in explain_score(example.feature(REMINDERS))}
    assert steps["Business value (1-10)"]["Calculation"] == "8"
    assert steps["Business value (1-10)"]["Who"] == "product manager"
    assert steps["Development effort"]["Calculation"] == "Server: 2 × 10 = 20 person-days"
    assert steps["QA effort"]["Calculation"] == "Server: 1 × 10 = 10 person-days"
    assert steps["Priority score"]["Calculation"] == \
        "8 ÷ (20 + 10) = 0.267 per person-day = 26.7 per 100 person-days"
    assert steps["Priority score"]["Who"] == "calculated by the system"
    assert steps["Decision (keep / defer)"]["Who"].startswith("product manager")


def test_daily_breakdown_shows_six_person_days():
    sc = load_scenario(CHECK)
    dev = sc.people[0]
    rows = person_daily_breakdown(dev, sc)
    assert len(rows) == 10
    caps = [round(r["Capacity (× focus)"], 4) for r in rows]
    assert caps == [0.4, 0.0, 0.4, 0.4, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8]
    assert rows[1]["Vacation (dated)"] and rows[0]["Other projects"] == "Other project 50%"
    assert sum(caps) == pytest.approx(6.0)
    a = analyze(sc)
    assert a.people["dev"][0].capacity_days == pytest.approx(6.0)


def test_daily_breakdown_matches_capacity_with_undated_vacation(example):
    a = analyze(example)
    rows = person_daily_breakdown(example.people[0], example)
    assert sum(r["Capacity (× focus)"] for r in rows) == pytest.approx(a.people["dev"][0].capacity_days)
    assert sum(r["Capacity (× focus)"] for r in rows) == pytest.approx(31.2)


# ---------- 6. unfinished schedule: unknown finish, never the simulation cap ----------

def _no_tester():
    # 1-12/11/2026, one developer, no tester, one task: 1 dev day + 1 QA day
    return Scenario("No tester", date(2026, 11, 1), date(2026, 11, 12), 1.0, [Person("Dev", "dev")],
                    [Feature("Task 1", 5, [Stream("s", 1, 1, 1, 1)])])


def _no_cap_number(text):
    return str(MAX_EXTRA_DAYS) not in text


def test_no_tester_schedule_is_unknown_not_400_days():
    a = analyze(_no_tester())
    s = a.schedule
    assert s.finished is False and s.late_working_days is None
    assert s.stuck_roles == ["qa"] and s.missing_roles == ["qa"]
    assert "schedule_unknown" in a.reasons and "no_qa_capacity" in a.reasons
    assert "dev_after_deadline" not in a.reasons
    f = build_facts(a)
    assert "finish date is unknown" in f["schedule"] and "no tester" in f["schedule"]
    assert "development finishes" not in f["schedule"] and _no_cap_number(f["schedule"])


def test_no_tester_summary_and_options_have_no_fake_numbers():
    a = analyze(_no_tester())
    assert a.plans == []  # "defer everything" (value 0) is not an option
    assert "tester" in a.recommendation_blocked
    text = executive_summary(a, client=None).text
    assert "finish date is unknown" in text and "the team has no tester" in text
    assert _no_cap_number(text) and "Option 1" not in text


def test_no_tester_what_if_caveat_has_no_fake_numbers():
    sc = _no_tester()
    a = analyze(sc)
    b = analyze(add_person(sc, "Helper", "dev", 1.0, "2026-11-01", "2026-11-12"))
    cmp = whatif_compare(a, b)
    assert cmp["late_working_days"] is None
    assert "finish date is unknown" in cmp["caveat"] and "no tester" in cmp["caveat"]
    assert all(_no_cap_number(str(v)) for r in cmp["rows"] for v in r.values())
    # adding a tester fixes it, and the what-if says so with real numbers
    c = analyze(add_person(sc, "Tester", "qa", 1.0, "2026-11-01", "2026-11-12"))
    assert c.schedule.finished and c.schedule.late_working_days == 0
    assert whatif_compare(a, c)["caveat"] is None


def test_unfinished_plan_ranks_below_any_known_delay(example):
    from engine.optimizer import find_work_order
    sc = _no_tester()
    order, late, searched = find_work_order(sc, ["Task 1"])
    assert late is None and searched


# ---------- 7. missing estimates: no misleading summary ----------

def test_no_estimates_at_all_gives_no_forecast():
    sc = Scenario("No estimates", date(2026, 11, 1), date(2026, 11, 12), 1.0,
                  [Person("Dev", "dev"), Person("QA", "qa")], [Feature("Task 1", 5, [Stream("s", 1, 0, 1, 0)])])
    a = analyze(sc)
    assert a.feasible is False and "missing_estimates" in a.reasons
    f = build_facts(a)
    assert "no_estimates" in f and "No schedule forecast" in f["schedule"]
    text = executive_summary(a, client=None).text
    assert "no forecast" in text
    assert "surplus" not in text and "finishes by the release date" not in text and "No bottleneck" not in text
    cmp = whatif_compare(a, a)
    assert cmp["caveat"].startswith("No forecast")


def test_partial_estimates_are_flagged_first(example):
    example.features.append(Feature("Audit log", 7, []))
    text = executive_summary(analyze(example), client=None).text
    lines = text.split("\n")
    assert "Audit log" in lines[2] and "has no effort estimate" in lines[2] and "the picture is partial" in lines[2]
    assert "Audit log" not in build_facts(analyze(example))["work_order"]


# ---------- 8. English output and a self-explanatory what-if ----------

import re

from agent.facts import describe_changes
from agent.tools import apply_changes

HEBREW = re.compile(r"[֐-׿]")


def test_all_generated_output_is_english(example):
    a = analyze(example)
    for text in list(build_facts(a).values()) + [executive_summary(a, client=None).text]:
        assert not HEBREW.search(text), text
    assert all(not HEBREW.search(n) for _, n in a.holidays)  # holiday names too ("Pesach")
    b = analyze(defer_feature(example, CAL))
    cmp = whatif_compare(a, b)
    assert not HEBREW.search(str(cmp))


def test_agent_and_prompts_are_english():
    from agent import llm_agent, prompts
    assert "Write in English" in prompts.SYSTEM
    for text in (prompts.SYSTEM, prompts.SUMMARY_TASK, prompts.WHAT_IF_TASK):
        assert not HEBREW.search(text)
    ans = llm_agent.ask_what_if("What if?", None, None, client=None)
    assert not HEBREW.search(ans.text) and "Test changes to your release plan" in ans.text


def test_whatif_preview_is_a_copy_and_combines_both_choices(example):
    before = [f.name for f in example.features], [p.name for p in example.people]
    combined = apply_changes(example, [CAL], "qa")
    assert ([f.name for f in example.features], [p.name for p in example.people]) == before  # untouched
    assert CAL not in [f.name for f in combined.features]
    assert "Extra QA tester" in [p.name for p in combined.people]
    a = analyze(example)
    only_defer = analyze(apply_changes(example, [CAL]))
    both = analyze(combined)
    assert both.qa_capacity > only_defer.qa_capacity  # the person adds to the deferral
    cmp = whatif_compare(a, both)
    assert cmp["rows"][0]["Current plan"] and cmp["rows"][0]["Preview"]
    assert set(cmp["rows"][0]) == {"", "Current plan", "Preview"}


def test_whatif_selected_changes_and_dates_only_when_needed(example):
    s, e = example.start, example.end
    assert describe_changes([CAL], None, s, e, s, e) == [f"Defer {CAL}"]
    assert describe_changes([], "qa", s, e, s, e) == ["Add one QA tester (full time) for the whole period (the contract ends on the release date)"]
    assert describe_changes([], "dev", date(2027, 4, 1), date(2027, 4, 30), s, e) == \
        ["Add one Developer (full time) from 01/04/2027 to 30/04/2027"]


def test_whatif_schedule_impact_and_orders_listed_once(example):
    a = analyze(example)
    cmp = whatif_compare(a, analyze(apply_changes(example, [CAL])))
    assert cmp["impact"] == "24 days late → 9 days late: delay reduced by 15 working days"
    assert "earlier" not in cmp["impact"] and "later" not in cmp["impact"]
    assert cmp["current_order"] == a.work_order and len(cmp["current_order"]) == 4
    assert cmp["new_order"] == ["Monthly cancellations report", REMINDERS, "Online deposit payment"]
    assert not any(r[""] == "Work order" for r in cmp["rows"])  # orders are not repeated in the table


def test_executive_summary_is_for_the_current_plan(example):
    text = executive_summary(analyze(example), client=None).text
    assert "Doctor calendar drag and drop" in text.split("Recommended work order:")[1].split("\n")[0]
