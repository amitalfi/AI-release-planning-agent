"""Empty start, example loading, Team Allocation Across Projects, intro, decision text,
wrapped options table and the preview's alternative order."""
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from agent.facts import decision_text, whatif_compare
from agent.tools import apply_changes
from engine import optimizer
from engine.analysis import analyze
from engine.models import Feature, Stream, load_scenario, scenario_from_dict
from engine.prioritization import explain_score
from engine.tables import tables_to_dict
from ui_tables import ALLOC_COLS, empty_plan, md_list, options_table_html, plan_from_dict

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
EXAMPLE = ROOT / "scenarios" / "clinic_booking_v3.json"
CHECK = ROOT / "scenarios" / "loan_and_vacation_check.json"
REM = "Automatic patient reminders"


@pytest.fixture
def app(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return AppTest.from_file(APP, default_timeout=120).run()


def texts(at):
    return " ".join([m.value for m in at.markdown] + [i.value for i in at.info] + [c.value for c in at.caption]
                    + [w.value for w in at.warning] + [e.value for e in at.error] + [s.value for s in at.success])


# ---------- 1. empty start, explicit example ----------

def test_empty_plan_is_typed_and_has_sensible_defaults():
    p = empty_plan(date(2026, 12, 13))
    assert p["project"] == "" and p["focus"] == 0.8
    assert p["start"] == date(2026, 12, 13) and p["end"] == date(2027, 2, 7)  # 8 weeks
    for k in ("people_df", "loans_df", "features_df", "streams_df"):
        assert p[k].empty
    assert str(p["people_df"]["Allocation %"].dtype) == "Float64"
    assert str(p["features_df"]["Must-have"].dtype) == "boolean"
    assert str(p["streams_df"]["Devs"].dtype) == "Int64"
    assert str(p["loans_df"]["Start Date"].dtype).startswith("datetime64")


def test_new_rows_with_pandas_na_are_handled():
    p = empty_plan(date(2026, 11, 1))
    people = pd.concat([p["people_df"], pd.DataFrame([{"Name": "Ana", "Role": "dev"}])], ignore_index=True)
    people = people.astype({"Allocation %": "Float64", "Vacation days (no date)": "Int64"})
    feats = pd.DataFrame([{"Feature": "F", "Business value (1-10)": pd.NA, "Must-have": pd.NA}]).astype(
        {"Business value (1-10)": "Int64", "Must-have": "boolean"})
    blank_row = pd.DataFrame([{c: pd.NA for c in p["streams_df"].columns}])
    d = tables_to_dict({"project": "", "start": "2026-11-01", "end": "2026-11-12", "focus_factor": 0.8},
                       people.to_dict("records"), [], feats.to_dict("records"), blank_row.to_dict("records"))
    assert d["people"][0]["name"] == "Ana" and d["features"][0]["must_have"] is False


def test_new_session_starts_empty_without_misleading_results(app):
    assert not app.exception
    assert app.session_state["project"] == "" and app.session_state["people_df"].empty
    assert app.session_state["features_df"].empty and app.session_state["loans_df"].empty
    t = texts(app)
    assert "Start here." in t and "Load the clinic example" in t and "Add the scope." in t
    assert "No analysis yet." in t
    assert not app.metric  # no capacity / schedule figures from an empty plan
    assert "fits the capacity" not in t and "On time" not in t


def test_load_example_button_and_edits_are_kept(app):
    app.button(key="load_clinic").click().run()
    assert not app.exception and len(app.session_state["people_df"]) == 6
    assert app.session_state["project"] == "Clinic booking system - version 3.0"
    app.text_input[0].set_value("My release").run()
    app.run()  # another rerun must not reload anything
    assert app.text_input[0].value == "My release" and len(app.session_state["people_df"]) == 6
    app.button(key="new_plan").click().run()
    assert app.session_state["people_df"].empty and app.session_state["project"] == ""


def test_intro_is_one_line_with_details_on_demand(app):
    top = [m.value for m in app.markdown if m.value.startswith("Check whether your team")]
    assert len(top) == 1 and top[0].count(". ") == 0  # one short sentence on the page
    how = next(e for e in app.expander if e.label == "How it works")
    intro = " ".join(m.value for m in how.markdown)
    sentences = [s for s in intro.replace("  \n", " ").split(". ") if s.strip()]
    assert len(sentences) == 4  # the full explanation is kept, behind the expander
    assert "product manager makes the final decision" in intro and "copy of the plan" in intro


# ---------- 2. Team Allocation Across Projects ----------

def test_allocation_table_labels_and_old_json_format():
    plan = plan_from_dict(load_scenario_dict(CHECK))
    assert list(plan["loans_df"].columns) == list(ALLOC_COLS) == \
        ["Team Member", "Project Name", "Start Date", "End Date", "Allocation (%)"]
    row = plan["loans_df"].iloc[0]
    assert row["Team Member"] == "Dev A" and row["Allocation (%)"] == 50  # share 0.5 = 50 = half a day
    d = tables_to_dict({"project": "x", "start": "2027-01-03", "end": "2027-01-14", "focus_factor": 0.8},
                       plan["people_df"].to_dict("records"), plan["loans_df"].to_dict("records"),
                       plan["features_df"].to_dict("records"), plan["streams_df"].to_dict("records"))
    assert d["people"][0]["loans"] == [{"project": "Other project", "start": "2027-01-03",
                                        "end": "2027-01-06", "share": 0.5}]  # JSON keeps "loans"/"share"
    assert analyze(scenario_from_dict(d)).people["dev"][0].capacity_days == pytest.approx(6.0)


def test_allocation_out_of_range_is_explained():
    with pytest.raises(ValueError, match="50 = half a day"):
        tables_to_dict({"project": "x", "start": "2027-01-03", "end": "2027-01-14", "focus_factor": 1},
                       [{"Name": "A", "Role": "dev", "Allocation %": 100}],
                       [{"Team Member": "A", "Project Name": "P", "Start Date": date(2027, 1, 3),
                         "End Date": date(2027, 1, 4), "Allocation (%)": 150}], [], [])


def test_app_shows_team_allocation_section(app):
    t = texts(app)
    assert "Team Allocation Across Projects" in [s.value for s in app.subheader]
    assert "deducted from this release" in t and "50 means half a day" in t
    assert "Loans to other projects" not in t


def load_scenario_dict(path):
    import json
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------- 4. decision row ----------

def test_decision_row_is_informative_and_never_a_saved_decision():
    sc = load_scenario(EXAMPLE)
    a = analyze(sc)
    for f in sc.features:
        text = explain_score(f, decision_text(f.name, a))[-1]["Calculation"]
        assert text not in ("-", "", "–") and text.startswith("Not recorded in this tool")
        assert "the product manager decides" in text
    assert "consider deferring it" in decision_text("Online deposit payment", a)
    assert "keep it" in decision_text(REM, a)
    assert explain_score(sc.features[0])[-1]["Calculation"].startswith("Not recorded in this tool")
    sc.feature(REM).must_have = True
    assert "marked must-have" in decision_text(REM, analyze(sc))
    sc.features.append(Feature("Audit", 3, []))
    assert "No recommendation: it has no effort estimate." in decision_text("Audit", analyze(sc))


# ---------- 5. options table ----------

def test_options_table_wraps_one_feature_per_line_and_escapes():
    sc = load_scenario(EXAMPLE)
    sc.features[0].name = "<script>alert('x')</script> & Co"
    html_out = options_table_html(analyze(sc).plans, {f.name: f.business_value for f in sc.features})
    assert "<script>" not in html_out and "&lt;script&gt;" in html_out and "&amp; Co" in html_out
    assert "table-layout:fixed" in html_out and "white-space:normal" in html_out
    assert "overflow-x" not in html_out and "overflow-wrap:anywhere" in html_out
    first_keep = html_out.split("<tr>")[2].split("</td>")[1]
    assert first_keep.count("<br>") == 2  # three kept features, one per line
    assert md_list(["a*b", "[x](y)"]) == "1. a\\*b\n2. \\[x\\]\\(y\\)"


def test_options_table_renders_in_app(app):
    app.button(key="load_clinic").click().run()
    assert not app.exception
    assert any("rp-options" in h.proto.body for h in app.get("html"))


# ---------- 6. preview: preview order vs. best alternative order ----------

def test_defer_reminders_names_preview_and_alternative_orders():
    sc = load_scenario(EXAMPLE)
    cmp = whatif_compare(analyze(sc), analyze(apply_changes(sc, [REM])))
    assert cmp["late_working_days"] == 17 and cmp["alt_late"] == 15
    assert cmp["alt_order"] == ["Online deposit payment", "Monthly cancellations report",
                                "Doctor calendar drag and drop"]
    c = cmp["caveat"]
    assert "with the preview work order (priority order, listed below)" in c and "17 working days after" in c
    assert "For the same scope, the best alternative order found is 15 working days late" in c
    assert "Every order of these 3 features was tried and none finishes on time." in c


def test_limited_order_search_makes_no_absolute_claim(monkeypatch):
    monkeypatch.setattr(optimizer, "MAX_ORDER_SEARCH", 2)
    sc = load_scenario(EXAMPLE)
    cmp = whatif_compare(analyze(sc), analyze(apply_changes(sc, [REM])))
    assert "Other orders were not tried (more than 2 features), so a better order may exist." in cmp["caveat"]
    assert "Every order" not in cmp["caveat"] and "none" not in cmp["caveat"]


def test_total_business_value_kept_shows_sum_and_breakdown():
    sc = load_scenario(EXAMPLE)
    values = {f.name: f.business_value for f in sc.features}
    out = options_table_html(analyze(sc).plans, values)
    assert "Total business value kept" in out and ">Business value<" not in out
    assert "17 of 26 (8 + 6 + 3)" in out and "14 of 26 (8 + 6)" in out and "11 of 26 (8 + 3)" in out
    assert "Online deposit payment (value 9)" in out and "Automatic patient reminders (value 8)" in out
