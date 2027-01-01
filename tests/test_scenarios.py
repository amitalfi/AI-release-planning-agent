"""The five scenario types from the proposal's success metric (gap detection accuracy).

Team: 2 devs + 1 QA, focus 1.0, 10 working days (3-14/1/2027) unless stated.
Dev capacity = 2 x 10 = 20, QA capacity = 1 x 10 = 10 (hand calculation).
"""
from datetime import date

import pytest

from engine.analysis import analyze
from engine.models import Feature, Person, Scenario, Stream

TEAM = [Person("D1", "dev"), Person("D2", "dev"), Person("Q1", "qa")]


def run(dev_days, qa_days, start=date(2027, 1, 3), end=date(2027, 1, 14)):
    f = Feature("F", 5, [Stream("s", 2, dev_days / 2, 1, qa_days)])
    return analyze(Scenario("t", start, end, 1.0, TEAM, [f]))


def test_no_gap():
    a = run(dev_days=10, qa_days=3)  # dev ends day 3 (2 ppl x 5), QA days 4-6
    assert a.dev_balance == pytest.approx(10) and a.qa_balance == pytest.approx(7)
    assert a.bottleneck is None and a.feasible


def test_dev_shortage():
    a = run(dev_days=26, qa_days=2)
    assert a.dev_balance == pytest.approx(-6) and a.qa_balance == pytest.approx(8)
    assert a.bottleneck == "dev" and "dev_shortage" in a.reasons


def test_qa_shortage():
    a = run(dev_days=4, qa_days=13)
    assert a.dev_balance == pytest.approx(16) and a.qa_balance == pytest.approx(-3)
    assert a.bottleneck == "qa" and "qa_shortage" in a.reasons


def test_both_short():
    a = run(dev_days=30, qa_days=12)
    assert a.dev_balance == pytest.approx(-10) and a.qa_balance == pytest.approx(-2)
    assert a.bottleneck == "both"


def test_israeli_holiday_period():
    # 18-29/4/2027 has 10 Sun-Thu days; Pesach (22/4) and 7th day of Pesach (28/4) fall on them
    a = run(dev_days=10, qa_days=3, start=date(2027, 4, 18), end=date(2027, 4, 29))
    assert a.working_days == 8
    assert a.dev_capacity == pytest.approx(16) and a.qa_capacity == pytest.approx(8)
    assert a.dev_balance == pytest.approx(6) and a.qa_balance == pytest.approx(5)
