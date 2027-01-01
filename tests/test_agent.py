"""LLM layer, tested without network: fixed fields, rendering guard, tools, fake model."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.facts import build_facts
from agent.llm_agent import ask_what_if, executive_summary
from agent.render import RenderError, render
from agent.tools import add_person, defer_feature, lend_person
from engine.analysis import analyze
from engine.capacity import OverAllocationError
from engine.models import load_scenario

EXAMPLE = Path(__file__).resolve().parents[1] / "scenarios" / "clinic_booking_v3.json"
CAL = "Doctor calendar drag and drop"


@pytest.fixture
def base():
    sc = load_scenario(EXAMPLE)
    return sc, analyze(sc)


def test_fixed_fields_carry_sign_and_team(base):
    _, a = base
    f = build_facts(a)
    assert f["dev_balance"] == "surplus of 17.8 person-days in development"
    assert f["qa_balance"] == "shortage of 15.6 person-days in QA"


def test_render_fills_markers(base):
    _, a = base
    out = render("By the calculation there is a {qa_balance}.", build_facts(a))
    assert out == "By the calculation there is a shortage of 15.6 person-days in QA."


def test_render_rejects_numbers_written_by_model(base):
    _, a = base
    with pytest.raises(RenderError):
        render("There is a shortage of 8.4 days", build_facts(a))


def test_render_rejects_unknown_marker(base):
    _, a = base
    with pytest.raises(RenderError):
        render("{qa_gap}", build_facts(a))


def test_render_allows_names_with_digits(base):
    _, a = base
    out = render("Version 3.0: {bottleneck}", build_facts(a), ["Version 3.0"])
    assert "The bottleneck is QA" in out


def test_defer_tool_recomputes(base):
    sc, _ = base
    a = analyze(defer_feature(sc, CAL))
    f = build_facts(a)
    assert f["dev_balance"] == "surplus of 53.8 person-days in development"
    assert f["qa_balance"] == "surplus of 8.4 person-days in QA"


def test_tool_cannot_overallocate(base):
    sc, _ = base
    bad = lend_person(sc, "QA 1", "Other", "2027-03-07", "2027-03-20", 1.5)
    with pytest.raises(OverAllocationError):
        analyze(bad)


def test_add_tester_for_a_month(base):
    sc, a = base
    b = analyze(add_person(sc, "QA 3", "qa", 1.0, "2027-04-01", "2027-04-30"))
    assert b.qa_capacity > a.qa_capacity


def test_summary_without_key_uses_template(base):
    _, a = base
    ans = executive_summary(a, client=None)
    assert ans.source == "template" and "shortage of 15.6 person-days in QA" in ans.text


# ---------- fake model: checks the loop without calling the API ----------

class FakeClient:
    """Plays a fixed script of responses."""

    def __init__(self, script):
        self.script = list(script)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        return self.script.pop(0)


def _tool_use(name, inp):
    return SimpleNamespace(stop_reason="tool_use", content=[SimpleNamespace(type="tool_use", id="t1", name=name, input=inp)])


def _final(text):
    return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)])


def test_what_if_loop_uses_engine_numbers(base):
    sc, a = base
    client = FakeClient([_tool_use("defer_feature", {"feature": CAL}),
                         _final("If the calendar is deferred: {whatif.qa_balance} instead of {base.qa_balance}.")])
    ans = ask_what_if("What if we defer the doctor calendar?", sc, a, client)
    assert ans.source == "llm"
    assert ans.text == "If the calendar is deferred: surplus of 8.4 person-days in QA instead of shortage of 15.6 person-days in QA."


def test_what_if_rejects_model_numbers(base):
    sc, a = base
    client = FakeClient([_tool_use("defer_feature", {"feature": CAL}), _final("There will be a surplus of 53.8 in QA")])
    ans = ask_what_if("What if?", sc, a, client)
    assert ans.source == "error" and "rejected" in ans.text


def test_summary_rejected_falls_back(base):
    _, a = base
    ans = executive_summary(a, FakeClient([_final("A shortage of 16 days")]))
    assert ans.source == "template"
