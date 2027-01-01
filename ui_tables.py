"""Pandas side of the UI: typed (also empty) input tables, JSON <-> tables, HTML options table.

Kept out of app.py so it can be tested without Streamlit.
"""
from __future__ import annotations

import html
from datetime import date, timedelta
from typing import Dict, List

import pandas as pd

# Column name -> pandas dtype. Typed even when empty, so new rows get the right editor
# (number, date, checkbox) instead of free text.
PEOPLE_COLS = {"Name": "object", "Role": "object", "Allocation %": "Float64",
               "Vacation days (no date)": "Int64", "Vacation dates": "object",
               "Available from": "datetime64[ns]", "Available to": "datetime64[ns]"}
ALLOC_COLS = {"Team Member": "object", "Project Name": "object", "Start Date": "datetime64[ns]",
              "End Date": "datetime64[ns]", "Allocation (%)": "Float64"}
FEATURE_COLS = {"Feature": "object", "Business value (1-10)": "Int64", "Must-have": "boolean"}
STREAM_COLS = {"Feature": "object", "Stream": "object", "Devs": "Int64", "Dev days per person": "Float64",
               "Testers": "Int64", "QA days per person": "Float64"}

DEFAULT_FOCUS = 0.8
DEFAULT_WEEKS = 8


def typed(records: List[dict], schema: Dict[str, str]) -> pd.DataFrame:
    df = pd.DataFrame(records, columns=list(schema))
    for col, dtype in schema.items():
        df[col] = pd.to_datetime(df[col]) if dtype.startswith("datetime") else df[col].astype(dtype)
    return df


def empty_plan(today: date | None = None) -> dict:
    """A new session: no project name, people, scope or loans; sensible dates and focus."""
    start = today or date.today()
    return {"project": "", "start": start, "end": start + timedelta(weeks=DEFAULT_WEEKS),
            "focus": DEFAULT_FOCUS,
            "people_df": typed([], PEOPLE_COLS), "loans_df": typed([], ALLOC_COLS),
            "features_df": typed([], FEATURE_COLS), "streams_df": typed([], STREAM_COLS)}


def plan_from_dict(data: dict) -> dict:
    """Scenario JSON (the saved format, with 'loans') -> header values and typed tables."""
    def d(v):
        return date.fromisoformat(str(v)) if v else None

    people, allocs, features, streams = [], [], [], []
    for p in data.get("people", []):
        people.append({"Name": p["name"], "Role": p["role"],
                       "Allocation %": round(float(p.get("allocation", 1)) * 100, 2),
                       "Vacation days (no date)": int(p.get("vacation_days", 0)),
                       "Vacation dates": ", ".join(str(x) for x in p.get("vacation_dates", [])),
                       "Available from": d(p.get("available_from")), "Available to": d(p.get("available_to"))})
        for l in p.get("loans", []):  # old JSON key kept: "loans" = time on other projects
            allocs.append({"Team Member": p["name"], "Project Name": l["project"],
                           "Start Date": d(l["start"]), "End Date": d(l["end"]),
                           "Allocation (%)": round(float(l["share"]) * 100, 2)})
    for f in data.get("features", []):
        features.append({"Feature": f["name"], "Business value (1-10)": int(f["business_value"]),
                         "Must-have": bool(f.get("must_have", False))})
        for s in f.get("streams", []):
            streams.append({"Feature": f["name"], "Stream": s["name"],
                            "Devs": int(s.get("dev_people", 1)), "Dev days per person": float(s.get("dev_days", 0)),
                            "Testers": int(s.get("qa_people", 1)), "QA days per person": float(s.get("qa_days", 0))})
    return {"project": data.get("project", ""), "start": d(data["start"]), "end": d(data["end"]),
            "focus": float(data.get("focus_factor", DEFAULT_FOCUS)),
            "people_df": typed(people, PEOPLE_COLS), "loans_df": typed(allocs, ALLOC_COLS),
            "features_df": typed(features, FEATURE_COLS), "streams_df": typed(streams, STREAM_COLS)}


def is_empty(people_df: pd.DataFrame, features_df: pd.DataFrame) -> dict:
    """Which parts are still empty (ignoring blank editor rows)."""
    def filled(df, col):
        return int(df[col].dropna().astype(str).str.strip().ne("").sum()) if len(df) else 0
    return {"people": filled(people_df, "Name") == 0, "features": filled(features_df, "Feature") == 0}


_MD_SPECIAL = "\\`*_{}[]<>()#+-.!|~"


def md_escape(text: str) -> str:
    return "".join("\\" + ch if ch in _MD_SPECIAL else ch for ch in str(text))


def md_list(names: List[str]) -> str:
    """Numbered Markdown list of user-entered names, escaped."""
    return "\n".join(f"{i}. {md_escape(n)}" for i, n in enumerate(names, start=1))


# ---------- options table: full text, wrapped, escaped ----------

OPTIONS_CSS = """
<style>
table.rp-options {width:100%; table-layout:fixed; border-collapse:collapse; font-size:0.9rem;}
table.rp-options th, table.rp-options td {border:1px solid rgba(128,128,128,.35); padding:6px 8px;
  vertical-align:top; text-align:left; white-space:normal; overflow-wrap:anywhere; word-break:break-word;}
table.rp-options th {background:rgba(128,128,128,.12);}
table.rp-options td.num {text-align:right; white-space:nowrap;}
</style>
"""


def _lines(items: List[str], numbered: bool = False) -> str:
    if not items:
        return "–"
    return "<br>".join(f"{i}. {html.escape(x)}" if numbered else html.escape(x)
                       for i, x in enumerate(items, start=1))


def value_kept_text(plan, values: Dict[str, int]) -> str:
    """'17 of 26 (8 + 6 + 3)': the sum of the 1-10 values of the kept features, out of all of them."""
    total = sum(values.get(n, 0) for n in plan.included + plan.deferred)
    parts = " + ".join(str(values.get(n, 0)) for n in plan.included)
    return f"{plan.value} of {total}" + (f" ({parts})" if len(plan.included) > 1 else "")


def options_table_html(plans, values: Dict[str, int]) -> str:
    """One row per option; one feature per line; every user value HTML-escaped.

    `values` maps feature name -> business value (1-10), for the 'Total business value kept' breakdown.
    """
    head = ("<tr><th style='width:6%'>Option</th><th style='width:19%'>Keep</th><th style='width:17%'>Defer</th>"
            "<th style='width:11%' title='Sum of the business values (1-10 each) of the kept features, "
            "out of the sum for all features'>Total business value kept</th>"
            "<th style='width:8%'>Dev balance</th><th style='width:8%'>QA balance</th>"
            "<th style='width:8%'>Schedule</th><th style='width:23%'>Work order</th></tr>")
    body = []
    for i, p in enumerate(plans, start=1):
        order = _lines(p.work_order, numbered=True) + (" <em>(changed order)</em>" if p.order_changed else "")
        def with_values(names):
            return "<br>".join(f"{html.escape(n)} (value {values.get(n, 0)})" for n in names) or "–"
        body.append(f"<tr><td class='num'>{i}</td><td>{with_values(p.included)}</td>"
                    f"<td>{with_values(p.deferred)}</td>"
                    f"<td>{value_kept_text(p, values)}</td><td class='num'>{p.dev_balance:+.1f}</td>"
                    f"<td class='num'>{p.qa_balance:+.1f}</td><td>On time</td><td>{order}</td></tr>")
    return OPTIONS_CSS + f"<table class='rp-options'>{head}{''.join(body)}</table>"
