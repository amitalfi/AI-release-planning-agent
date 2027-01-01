"""Acceptance tests: every expected number here was calculated by hand."""
from datetime import date
from pathlib import Path

import pytest

from engine.analysis import analyze
from engine.calendar_il import working_days
from engine.capacity import OverAllocationError, person_capacity, validate_allocations, validate_portfolio
from engine.models import Feature, Loan, Person, Scenario, Stream, load_scenario
from engine.prioritization import rank_features, score_feature

EXAMPLE = Path(__file__).resolve().parents[1] / "scenarios" / "clinic_booking_v3.json"

# 3/1/2027 is a Sunday; January 2027 has no Israeli holidays.
JAN = working_days(date(2027, 1, 3), date(2027, 1, 14))


def _scenario(people, features, end=None, focus=1.0):
    return Scenario("test", date(2027, 1, 3), end or date(2027, 1, 14), focus, people, features)


# ---------- calendar ----------

def test_ten_working_days_in_two_weeks():
    assert len(JAN) == 10
    assert all(d.weekday() in {6, 0, 1, 2, 3} for d in JAN)


def test_example_period_has_43_working_days_and_two_pesach_days():
    a = analyze(load_scenario(EXAMPLE))
    assert a.working_days == 43
    assert [d for d, _ in a.holidays] == [date(2027, 4, 22), date(2027, 4, 28)]


# ---------- capacity (proposal example) ----------

def test_example_capacity_matches_proposal():
    a = analyze(load_scenario(EXAMPLE))
    # (43 - 4) x 0.8 = 31.2 per person
    assert all(p.capacity_days == pytest.approx(31.2) for p in a.people["dev"] + a.people["qa"])
    assert a.dev_capacity == pytest.approx(124.8)  # 4 x 31.2
    assert a.qa_capacity == pytest.approx(62.4)  # 2 x 31.2
    assert a.dev_effort == 107 and a.qa_effort == 78
    assert a.dev_balance == pytest.approx(17.8)
    assert a.qa_balance == pytest.approx(-15.6)
    assert a.bottleneck == "qa"


def test_deferring_doctor_calendar_balances():
    sc = load_scenario(EXAMPLE)
    sc.features = [f for f in sc.features if f.name != "Doctor calendar drag and drop"]
    a = analyze(sc)
    assert a.dev_effort == 71 and a.qa_effort == 54
    assert a.dev_balance == pytest.approx(53.8)  # 124.8 - 71
    assert a.qa_balance == pytest.approx(8.4)  # 62.4 - 54
    assert a.work_order == ["Monthly cancellations report", "Automatic patient reminders", "Online deposit payment"]


# ---------- capacity (review example: loan + vacation on the same day) ----------

def test_person_with_loan_and_vacation():
    # 10 working days, lent 50% on days 1-4, vacation on day 2, focus 80%
    p = Person("A", "dev", 1.0, 0, [JAN[1]], [Loan("Other", JAN[0], JAN[3], 0.5)])
    c = person_capacity(p, _scenario([p], [], focus=0.8))
    assert c.available_days == pytest.approx(7.5)  # 0.5 x 3 + 1 x 6
    assert c.capacity_days == pytest.approx(6.0)  # 7.5 x 0.8, vacation not counted twice
    assert c.vacation_days == 1
    assert c.lent_days == pytest.approx(1.5)


def test_part_time_allocation():
    p = Person("B", "qa", 0.5)
    assert person_capacity(p, _scenario([p], [])).capacity_days == pytest.approx(5.0)


# ---------- hard block above 100% ----------

def test_loan_above_allocation_is_blocked():
    p = Person("C", "dev", 0.5, loans=[Loan("Other", JAN[0], JAN[1], 0.75)])
    with pytest.raises(OverAllocationError) as err:
        validate_allocations(_scenario([p], []))
    assert {c.day for c in err.value.conflicts} == {JAN[0], JAN[1]}


def test_allocation_above_100_is_blocked():
    with pytest.raises(OverAllocationError):
        analyze(_scenario([Person("D", "dev", 1.2)], []))


def test_portfolio_overlap_is_blocked():
    a = _scenario([Person("E", "dev", 0.6)], [])
    b = Scenario("other", date(2027, 1, 10), date(2027, 1, 20), 1.0, [Person("E", "dev", 0.6)], [])
    with pytest.raises(OverAllocationError) as err:
        validate_portfolio([a, b])
    assert err.value.conflicts[0].day == date(2027, 1, 10)


# ---------- priority score ----------

def test_priority_formula_is_shown():
    f = Feature("Reminders", 8, [Stream("s", 1, 20, 1, 10)])
    p = score_feature(f)
    assert p.score == pytest.approx(26.67, abs=0.01)
    assert p.formula == "8 ÷ (20 + 10) = 0.267 per person-day = 26.7 per 100 person-days"


def test_zero_effort_is_not_ranked():
    ranked = rank_features([Feature("No estimate", 9, [Stream("s", 1, 0, 1, 0)]),
                            Feature("Small", 3, [Stream("s", 1, 6, 1, 4)])])
    assert ranked[0].name == "Small" and ranked[0].rank == 1
    assert ranked[1].score is None and ranked[1].rank is None


def test_must_have_goes_first():
    ranked = rank_features([Feature("Cheap", 5, [Stream("s", 1, 1, 1, 1)]),
                            Feature("Big", 9, [Stream("s", 1, 50, 1, 50)], must_have=True)])
    assert [p.name for p in ranked] == ["Big", "Cheap"]


# ---------- schedule: enough capacity, QA still late ----------

def test_day_15_qa_finishes_late():
    people = [Person("Dev", "dev"), Person("QA", "qa")]
    sc = _scenario(people, [Feature("F", 5, [Stream("s", 1, 10, 1, 5)])], focus=1.0)
    a = analyze(sc)
    assert a.dev_balance == pytest.approx(0)
    assert a.qa_balance == pytest.approx(5)
    s = a.schedule
    assert s.dev_end == JAN[9]  # working day 10
    assert s.streams[0].qa_start == date(2027, 1, 17)  # working day 11
    assert s.finish_working_day == 15
    assert s.late_working_days == 5
    assert a.feasible is False
    assert "qa_after_deadline" in a.reasons


# ---------- optimizer ----------

def test_optimizer_respects_both_capacities_and_must_have():
    sc = load_scenario(EXAMPLE)
    a = analyze(sc)
    for plan in a.plans:
        assert plan.schedule_ok  # only on-time plans are offered
        assert plan.dev_balance >= 0 and plan.qa_balance >= 0
    # best by totals alone = defer the doctor calendar (value 20), as in the proposal,
    # but it is 9 working days late, so it is a reference, not an option
    assert a.late_reference.deferred == ["Doctor calendar drag and drop"]
    assert a.late_reference.value == 20 and a.late_reference.late_working_days == 9
    assert a.plans[0].deferred == ["Online deposit payment"] and a.plans[0].value == 17


def test_must_have_is_always_kept():
    sc = load_scenario(EXAMPLE)
    sc.feature("Doctor calendar drag and drop").must_have = True
    a = analyze(sc)
    assert all("Doctor calendar drag and drop" in p.included for p in a.plans)
    assert a.must_have_cost["value_lost"] >= 0
