"""Realistic scenarios: availability, invalid what-if input, zero staff, partial allocation,
holidays, overbooking, missing estimates, impossible must-have scope, timing vs. capacity.
The wording rule checked at the end: no text may claim the deadline is met without evidence."""
from datetime import date

import pytest

from agent.facts import build_facts, schedule_en, whatif_compare
from agent.llm_agent import executive_summary
from agent.tools import ToolError, add_person, lend_person, set_release_date
from engine.analysis import analyze
from engine.capacity import OverAllocationError
from engine.models import Feature, Loan, Person, Scenario, Stream, scenario_from_dict, scenario_to_dict
from engine.tables import TableError, tables_to_dict, validate_scope, validate_team

NOV1, NOV3, NOV12 = date(2026, 11, 1), date(2026, 11, 3), date(2026, 11, 12)


def nov(people, features, focus=1.0, end=NOV12):
    return Scenario("Trial", NOV1, end, focus, people, features)


def launch(dev_days=5, qa_days=2, must=False, value=7):
    return Feature("Launch", value, [Stream("Build", 1, dev_days, 1, qa_days)], must_have=must)


def summary(a):
    return executive_summary(a, client=None).text


# ---------- temporary availability (confirmed failure 2) ----------

def expired_tester():
    sc = nov([Person("D", "dev")], [launch(5, 2)])
    return add_person(sc, "Temp", "qa", 1, "2026-11-01", "2026-11-03")


def test_temporary_tester_never_returns_after_release_date():
    a = analyze(expired_tester())
    s = a.schedule
    assert s.finished is False and s.late_working_days is None  # not "2 days late"
    assert s.capacity_ended == {"qa": NOV3}
    assert a.qa_capacity == pytest.approx(3)  # Nov 1, 2, 3 only
    assert schedule_en(s) == "Finish unknown: no tester after 03/11"
    text = summary(a)
    assert "finish date is unknown" in text and "no tester has time for this project after 03/11/2026" in text
    assert "days late" not in text and "working days after the release date" not in text


def test_temporary_tester_stays_gone_when_release_date_moves():
    later = analyze(set_release_date(expired_tester(), "2026-11-30"))
    assert later.schedule.finished is False and later.schedule.capacity_ended == {"qa": NOV3}


def test_temporary_tester_who_covers_the_qa_days_finishes():
    sc = add_person(nov([Person("D", "dev")], [launch(5, 2)]), "Temp", "qa", 1, "2026-11-08", "2026-11-12")
    a = analyze(sc)
    assert a.schedule.finished and a.schedule.late_working_days == 0 and a.feasible


def test_contract_ending_on_release_day_does_not_continue_in_overtime():
    sc = add_person(nov([Person("D", "dev")], [launch(8, 4)]), "QA", "qa", 1, "2026-11-01", "2026-11-12")
    a = analyze(sc)
    # 8 dev + 4 QA days need 12 working days, but the tester's contract ends on Nov 12
    assert not a.schedule.finished and a.schedule.capacity_ended == {"qa": NOV12}
    assert not analyze(set_release_date(sc, "2026-11-19")).schedule.finished  # moving the date keeps the end
    permanent = analyze(nov([Person("D", "dev"), Person("Q", "qa")], [launch(8, 4)]))
    assert permanent.schedule.late_working_days == 2  # a team member without an end date does continue


def test_availability_survives_json_round_trip():
    sc = scenario_from_dict(scenario_to_dict(expired_tester()))
    assert sc.people[-1].available_to == NOV3 and not analyze(sc).schedule.finished


# ---------- invalid what-if input (confirmed failure 1) ----------

@pytest.mark.parametrize("start,end,alloc,why", [
    ("2026-11-12", "2026-11-01", 1, "before from_date"),
    ("2026-10-01", "2026-11-03", 1, "within the project period"),
    ("2026-11-13", "2026-11-20", 1, "within the project period"),
    ("not a date", "2026-11-03", 1, "not a valid date"),
    ("2026-11-01", "2026-11-03", 0, "more than 0"),
    ("2026-11-01", "2026-11-03", 1.5, "at most 1"),
])
def test_add_person_rejects_invalid_input(start, end, alloc, why):
    sc = nov([Person("D", "dev")], [launch()])
    with pytest.raises(ValueError, match=why):
        add_person(sc, "Temp", "qa", alloc, start, end)


def test_other_tools_reject_reversed_dates():
    sc = nov([Person("D", "dev")], [launch()])
    with pytest.raises(ToolError):
        lend_person(sc, "D", "Other", "2026-11-10", "2026-11-02", 0.5)
    with pytest.raises(ToolError):
        set_release_date(sc, "2026-10-01")
    assert issubclass(ToolError, ValueError)


# ---------- zero staff ----------

def test_zero_staff_has_unknown_finish_and_says_why():
    a = analyze(nov([], [launch()]))
    assert not a.feasible and not a.schedule.finished
    assert a.schedule.missing_roles == ["dev"]  # QA waits for development
    text = summary(a)
    assert "the team has no developer" in text and "No option is recommended" in text


# ---------- partial allocation ----------

def test_partial_allocation_halves_capacity_and_stretches_schedule():
    a = analyze(nov([Person("D", "dev", 0.5), Person("Q", "qa", 0.5)], [launch(4, 2)]))
    assert a.dev_capacity == pytest.approx(5) and a.qa_capacity == pytest.approx(5)
    # 4 dev days at 0.5/day = 8 working days, then 2 QA days at 0.5/day = 4 more: 12 > 10
    assert a.schedule.late_working_days == 2 and not a.feasible
    assert a.dev_balance > 0 and a.qa_balance > 0  # enough capacity in total, still late


# ---------- holidays ----------

def test_holiday_period_uses_english_names_and_fewer_days():
    sc = Scenario("Pesach", date(2027, 4, 18), date(2027, 4, 29), 1.0,
                  [Person("D", "dev"), Person("Q", "qa")], [launch(3, 2)])
    a = analyze(sc)
    assert a.working_days == 8 and a.dev_capacity == pytest.approx(8)
    assert all(n.isascii() for _, n in a.holidays)
    assert "Holidays deducted: Pesach" in build_facts(a)["holidays"]


# ---------- overbooking ----------

def test_overbooking_is_blocked_with_actionable_message():
    people = [{"Name": "D", "Role": "dev", "Allocation %": 50, "Vacation days (no date)": 0, "Vacation dates": ""}]
    loans = [{"Person": "D", "Other project": "Support", "From": NOV1, "To": NOV3, "Share %": 75}]
    errors, _ = validate_team({"project": "t", "start": "2026-11-01", "end": "2026-11-12", "focus_factor": 1},
                              people, loans)
    assert any("D is planned above 100% on 3 day(s), first 01/11/2026" in e and "Lower the Allocation (%) on the other project" in e
               for e in errors)
    sc = nov([Person("D", "dev", 0.5, loans=[Loan("Support", NOV1, NOV3, 0.75)])], [launch()])
    with pytest.raises(OverAllocationError):
        analyze(sc)


# ---------- missing estimates ----------

def test_missing_estimates_are_never_reported_as_on_time():
    a = analyze(nov([Person("D", "dev"), Person("Q", "qa")], [launch(1, 1), Feature("Reports", 5, [])]))
    assert not a.feasible and "missing_estimates" in a.reasons
    text = summary(a)
    assert text.split("\n")[2].startswith("- **Reports has no effort estimate")
    b = analyze(nov([Person("D", "dev"), Person("Q", "qa")], [launch(1, 1)]))
    cmp = whatif_compare(b, a)
    assert cmp["caveat"].startswith("Only partly checked: Reports")


def test_empty_scope_is_not_feasible():
    a = analyze(nov([Person("D", "dev"), Person("Q", "qa")], []))
    assert not a.feasible and "no_scope" in a.reasons
    text = summary(a)
    assert "no forecast" in text and "surplus" not in text and "finishes by the release date" not in text


# ---------- impossible must-have scope ----------

def test_impossible_must_have_scope_gets_no_option():
    a = analyze(nov([Person("D", "dev"), Person("Q", "qa")], [launch(11, 1, must=True)]))
    assert a.plans == [] and not a.feasible
    assert "No option is recommended" in summary(a)


# ---------- timing vs. capacity ----------

@pytest.mark.parametrize("dev,qa,feasible,late,reasons", [
    (4, 4, True, 0, []),                                   # fits both ways
    (8, 4, False, 2, ["qa_after_deadline"]),               # enough capacity, QA waits: late
    (12, 1, False, 3, ["dev_shortage", "dev_after_deadline"]),  # short and late
    (2, 11, False, 3, ["qa_shortage", "qa_after_deadline"]),
])
def test_timing_vs_capacity(dev, qa, feasible, late, reasons):
    a = analyze(nov([Person("D", "dev"), Person("Q", "qa")], [launch(dev, qa)]))
    assert a.feasible is feasible and a.schedule.late_working_days == late and a.reasons == reasons


# ---------- wording: no claim of meeting the deadline without evidence ----------

def all_cases():
    team = [Person("D", "dev"), Person("Q", "qa")]
    yield analyze(expired_tester())
    yield analyze(nov([], [launch()]))
    yield analyze(nov([Person("D", "dev", 0.5), Person("Q", "qa", 0.5)], [launch(4, 2)]))
    yield analyze(nov(team, [launch(1, 1), Feature("Reports", 5, [])]))
    yield analyze(nov(team, []))
    yield analyze(nov(team, [launch(11, 1, must=True)]))
    for d, q in [(4, 4), (8, 4), (12, 1), (2, 11)]:
        yield analyze(nov(team, [launch(d, q)]))


def test_no_text_implies_a_met_deadline_without_evidence():
    for a in all_cases():
        text = summary(a)
        facts = build_facts(a)
        evidence = a.schedule.finished and a.schedule.late_working_days == 0 and bool(a.scenario.features)
        if "all work finishes by the release date" in text:
            assert evidence
            assert not a.unscored or "no effort estimate" in text.split("\n")[2]
        if not a.schedule.finished:
            assert "finish date is unknown" in text or "no forecast" in text
            assert "days late" not in text
        for k, v in facts.items():
            if k.startswith("plan_"):
                assert "finishes on time" in v and a.plans[int(k[5:]) - 1].schedule_ok
        if a.feasible:
            assert evidence and not a.unscored and a.dev_balance >= 0 and a.qa_balance >= 0


# ---------- step validation ----------

HEADER = {"project": "t", "start": "2026-11-01", "end": "2026-11-12", "focus_factor": 0.8}


def person(**kw):
    row = {"Name": "D", "Role": "dev", "Allocation %": 100, "Vacation days (no date)": 0, "Vacation dates": ""}
    row.update(kw)
    return row


def test_team_validation_messages():
    tester = person(Name="Q", Role="qa")
    assert validate_team(HEADER, [], [])[0] == [
        "Add at least one person to the team table (one row per developer or tester)."]
    errs, _ = validate_team(HEADER, [person(), tester], [{"Person": "D", "Other project": "X", "From": NOV1,
                                                         "To": None, "Share %": 50}])
    assert any("'Start Date' and 'End Date' are both required" in e for e in errs)
    errs, warns = validate_team(HEADER, [person(**{"Vacation days (no date)": 2,
                                                   "Vacation dates": "2026-11-02, 2026-11-04"}), tester], [])
    assert not errs and any("counted separately (4 days in total)" in w and "set 'Vacation days (no date)' to 0"
                            in w for w in warns)
    errs, _ = validate_team(HEADER, [person(**{"Vacation days (no date)": 11}), tester], [])
    assert any("11 undated + 0 dated vacation days = 11, more than the 10 working days" in e for e in errs)
    errs, _ = validate_team(HEADER, [person(**{"Vacation dates": "2026-12-01"}), tester], [])
    assert any("outside the project period" in e for e in errs)
    _, warns = validate_team(HEADER, [person(**{"Vacation dates": "2026-11-06"})], [])  # Friday, no tester
    assert any("weekend or holiday" in w for w in warns) and any("No QA tester" in w for w in warns)
    errs, _ = validate_team(HEADER, [person(**{"Available from": date(2026, 11, 5),
                                               "Available to": date(2026, 11, 2)}), tester], [])
    assert any("'Available to'" in e and "before 'Available from'" in e for e in errs)


def test_scope_validation_messages():
    assert validate_scope([], [])[0] == ["Add at least one feature to the features table."]
    f = {"Feature": "F", "Business value (1-10)": 5, "Must-have": True}
    s = {"Feature": "F", "Stream": "s", "Devs": 0, "Dev days per person": 3, "Testers": 1, "QA days per person": 1}
    errs, _ = validate_scope([f], [s])
    assert any("Devs is 0" in e and "Set Devs to at least 1" in e for e in errs)
    errs, warns = validate_scope([f], [])
    assert not errs and any("F has no effort estimate" in w and "must-have" in w for w in warns)


def test_available_columns_flow_into_the_scenario():
    d = tables_to_dict(HEADER, [person(**{"Available to": NOV3})], [], [], [])
    assert d["people"][0]["available_to"] == "2026-11-03" and d["people"][0]["available_from"] is None
    with pytest.raises(TableError):
        tables_to_dict(HEADER, [person(**{"Available from": "soon"})], [], [], [])


# ---------- explicit end date on the release day; delay wording ----------

def release_day_contract():
    # Nov 1-12 2026: one permanent dev with 10 dev days, the only tester is hired Nov 1-12, 1 QA day
    base = nov([Person("D", "dev")], [launch(10, 1)])
    return base, add_person(base, "Temp QA", "qa", 1, "2026-11-01", "2026-11-12")


def test_end_date_on_release_day_is_honoured():
    base, sc = release_day_contract()
    assert sc.people[-1].available_to == NOV12  # explicit, even though it equals the release date
    a = analyze(sc)
    assert not a.schedule.finished and a.schedule.late_working_days is None  # not "1 day late"
    assert schedule_en(a.schedule) == "Finish unknown: no tester after 12/11"
    extended = analyze(set_release_date(sc, "2026-11-19"))
    assert not extended.schedule.finished and extended.schedule.capacity_ended == {"qa": NOV12}


def test_end_date_on_release_day_from_team_table():
    row = {"Name": "Temp QA", "Role": "qa", "Allocation %": 100, "Vacation days (no date)": 0,
           "Vacation dates": "", "Available to": NOV12}
    dev = {"Name": "D", "Role": "dev", "Allocation %": 100, "Vacation days (no date)": 0, "Vacation dates": ""}
    feat = [{"Feature": "Launch", "Business value (1-10)": 7, "Must-have": False}]
    stream = [{"Feature": "Launch", "Stream": "Build", "Devs": 1, "Dev days per person": 10,
               "Testers": 1, "QA days per person": 1}]
    sc = scenario_from_dict(tables_to_dict({"project": "t", "start": "2026-11-01", "end": "2026-11-12",
                                            "focus_factor": 1}, [dev, row], [], feat, stream))
    assert not analyze(sc).schedule.finished


def test_only_permanent_staff_continue_after_release():
    team = nov([Person("D", "dev"), Person("Q", "qa")], [launch(10, 1)])
    a = analyze(team)
    assert a.schedule.finished and a.schedule.late_working_days == 1
    assert schedule_en(a.schedule) == "1 day late"
    assert "1 working day after the release date" in build_facts(a)["schedule"]


def test_impact_reports_delay_change_not_finish_difference():
    team = nov([Person("D", "dev"), Person("Q", "qa")], [launch(10, 1)])  # 1 working day late
    late = analyze(team)
    later = analyze(nov([Person("D", "dev"), Person("Q", "qa")], [launch(10, 3)]))  # 3 days late
    on_time = analyze(nov([Person("D", "dev"), Person("Q", "qa")], [launch(8, 1)]))
    assert whatif_compare(late, on_time)["impact"] == "1 day late → On time: delay reduced by 1 working day"
    assert whatif_compare(late, later)["impact"] == "1 day late → 3 days late: delay increased by 2 working days"
    assert whatif_compare(late, late)["impact"] == "1 day late → 1 day late: no change in delay"
    for cmp in (whatif_compare(late, on_time), whatif_compare(late, later)):
        assert "earlier" not in cmp["impact"] and "later" not in cmp["impact"]
