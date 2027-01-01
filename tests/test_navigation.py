"""Step navigation in the real app (Streamlit AppTest, pinned Streamlit), offline."""
import os
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.errors import AppTestError

APP = str(Path(__file__).resolve().parents[1] / "app.py")
STEPS = ["1. Team & timeline", "2. Scope", "3. Analysis", "4. Ask the agent"]


@pytest.fixture
def at(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return clinic(AppTest.from_file(APP, default_timeout=120).run())


def clinic(app):
    """The app starts empty; load the example explicitly."""
    app.button(key="load_clinic").click().run()
    return app


def labels(at):
    return [b.label for b in at.button]


def test_every_step_has_next_and_later_steps_have_back(at):
    assert not at.exception
    found = labels(at)
    for i in range(3):
        assert f"Next: {STEPS[i + 1]} →" in found  # steps 1-3 have Next
    for i in range(1, 4):
        assert f"← Back: {STEPS[i - 1]}" in found  # steps 2-4 have Back
    assert sum(lbl.startswith("Next:") for lbl in found) == 3  # none on step 4
    assert sum(lbl.startswith("← Back:") for lbl in found) == 3  # none on step 1


def test_next_and_back_move_between_steps_and_keep_values(at):
    at.text_input[0].set_value("Clinic v3.1").run()
    for i in range(3):
        at.button(key=f"next_{i}").click().run()
        assert not at.exception
        assert at.session_state["step"] == STEPS[i + 1]
    at.button(key="back_3").click().run()
    assert at.session_state["step"] == STEPS[2]
    at.button(key="back_2").click().run()
    at.button(key="back_1").click().run()
    assert at.session_state["step"] == STEPS[0]
    assert at.text_input[0].value == "Clinic v3.1"  # value kept across transitions
    assert len(at.session_state["people_df"]) == 6


def test_top_navigation_still_works(at):
    at.session_state["pending_step"] = STEPS[2]
    at.run()
    assert at.session_state["step"] == STEPS[2] and not at.exception


def test_invalid_team_blocks_next_with_message(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = clinic(AppTest.from_file(APP, default_timeout=120).run())
    assert not app.button(key="next_0").disabled  # valid example: Next is active
    df = app.session_state["people_df"].copy()
    df.loc[0, "Vacation days (no date)"] = 99
    app.session_state["people_df"] = df
    app.run()
    assert app.button(key="next_0").disabled  # real bad input disables Next
    with pytest.raises(AppTestError):  # a disabled button cannot be clicked
        app.button(key="next_0").click()
    app.run()
    assert app.session_state["step"] == STEPS[0]  # stayed on step 1
    errors = " ".join(e.value for e in app.error)
    assert "Fix before continuing" in errors and "Dev 1: 99 undated" in errors and "Lower the vacation count" in errors


def test_missing_loan_dates_are_shown_in_step_one(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = clinic(AppTest.from_file(APP, default_timeout=120).run())
    app.session_state["loans_df"] = pd.DataFrame([{"Team Member": "QA 1", "Project Name": "Support",
                                                   "Start Date": None, "End Date": None, "Allocation (%)": 50}])
    app.run()
    assert app.button(key="next_0").disabled
    with pytest.raises(AppTestError):  # a disabled button cannot be clicked
        app.button(key="next_0").click()
    assert app.session_state["step"] == STEPS[0]
    # missing input: a neutral note that names the fields, not a red error
    assert "'Start Date' and 'End Date' are both required" in " ".join(i.value for i in app.info)
    assert not app.error


def test_empty_form_gives_neutral_guidance_and_disabled_next(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    assert not app.error  # nothing is wrong yet: no red error, no "Fix before continuing"
    shown = " ".join([i.value for i in app.info] + [w.value for w in app.warning])
    assert "Fix before continuing" not in shown
    assert "Start here." in shown and "Add the scope." in shown
    assert app.button(key="next_0").disabled and app.button(key="next_1").disabled
    with pytest.raises(AppTestError):
        app.button(key="next_0").click()
    assert app.session_state["step"] == STEPS[0]


def test_next_becomes_active_after_valid_input(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert app.button(key="next_0").disabled
    app.session_state["people_df"] = pd.DataFrame([{"Name": "Ana", "Role": "dev", "Allocation %": 100.0},
                                                   {"Name": "Ben", "Role": "qa", "Allocation %": 100.0}])
    app.run()
    assert not app.button(key="next_0").disabled and not app.error
    app.button(key="next_0").click().run()
    assert app.session_state["step"] == STEPS[1]
    assert app.button(key="next_1").disabled  # scope still empty
    app.button(key="back_1").click().run()
    assert app.session_state["step"] == STEPS[0] and len(app.session_state["people_df"]) == 2  # values kept


def test_offline_status_and_agent_step_are_short_and_clear(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = clinic(AppTest.from_file(APP, default_timeout=120).run())
    side = " ".join(i.value for i in app.sidebar.info)
    assert "Offline mode" in side and "free-text questions" in side and len(side) < 120
    shown = " ".join(i.value for i in app.info)
    assert "free-text questions need an API key" in shown and "Test changes to your release plan" in shown
    assert app.chat_input[0].disabled


def test_scope_warning_does_not_block(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = clinic(AppTest.from_file(APP, default_timeout=120).run())
    f = app.session_state["features_df"].copy()
    f.loc[len(f)] = ["Audit log", 4, False]
    app.session_state["features_df"] = f
    app.session_state["pending_step"] = STEPS[1]
    app.run()
    assert "Audit log has no effort estimate" in " ".join(w.value for w in app.warning)
    app.button(key="next_1").click().run()
    assert app.session_state["step"] == STEPS[2] and not app.exception
