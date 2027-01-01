"""What-if changes. Each tool changes a copy of the scenario; the engine then
recomputes everything. The same functions serve the LLM and the manual
what-if form, so both go through the same validation (including the hard
block above 100%)."""
from __future__ import annotations

import copy
from datetime import date
from typing import Callable, Dict

from engine.models import Loan, Person, Scenario


class ToolError(ValueError):
    pass


def _feature(sc: Scenario, name: str):
    f = sc.feature(name)
    if f is None:
        raise ToolError(f"no feature named '{name}'. Features: {[x.name for x in sc.features]}")
    return f


def _person(sc: Scenario, name: str):
    for p in sc.people:
        if p.name == name:
            return p
    raise ToolError(f"no person named '{name}'. People: {[p.name for p in sc.people]}")


def defer_feature(sc: Scenario, feature: str) -> Scenario:
    sc = copy.deepcopy(sc)
    _feature(sc, feature)
    sc.features = [f for f in sc.features if f.name != feature]
    return sc


def _iso(value, label: str) -> date:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except (TypeError, ValueError):
        raise ToolError(f"{label} '{value}' is not a valid date (use YYYY-MM-DD)")


def add_person(sc: Scenario, name: str, role: str, allocation: float, from_date: str, to_date: str) -> Scenario:
    """Add someone for part of the period. Outside [from, to] the person is not on the project.

    to_date is a hard contract end: the person never works after it, also not
    in overtime after the release date and not when the release date is moved
    later. Raises ToolError (a ValueError) for reversed dates, dates outside the
    project period, an unknown role, an allocation outside 0-100% or a duplicate name.
    """
    if role not in ("dev", "qa"):
        raise ToolError("role must be 'dev' or 'qa'")
    if not name or not str(name).strip():
        raise ToolError("the new person needs a name")
    try:
        allocation = float(allocation)
    except (TypeError, ValueError):
        raise ToolError(f"allocation '{allocation}' is not a number")
    if not 0 < allocation <= 1:
        raise ToolError(f"allocation must be more than 0 and at most 1 (100%), got {allocation}")
    start, end = _iso(from_date, "from_date"), _iso(to_date, "to_date")
    if end < start:
        raise ToolError(f"to_date {end} is before from_date {start}")
    if start < sc.start or start > sc.end:
        raise ToolError(f"from_date {start} must be within the project period {sc.start} to {sc.end}")
    if end < sc.start:
        raise ToolError(f"to_date {end} is before the project starts ({sc.start})")
    sc = copy.deepcopy(sc)
    if any(p.name == name for p in sc.people):
        raise ToolError(f"'{name}' is already on the team")
    sc.people.append(Person(name, role, allocation, 0, [], [],
                            available_from=start if start > sc.start else None,
                            available_to=end))
    return sc


def change_allocation(sc: Scenario, person: str, allocation: float) -> Scenario:
    sc = copy.deepcopy(sc)
    _person(sc, person).allocation = allocation
    return sc


def lend_person(sc: Scenario, person: str, project: str, from_date: str, to_date: str, share: float) -> Scenario:
    start, end = _iso(from_date, "from_date"), _iso(to_date, "to_date")
    if end < start:
        raise ToolError(f"to_date {end} is before from_date {start}")
    sc = copy.deepcopy(sc)
    _person(sc, person).loans.append(Loan(project, start, end, share))
    return sc


def set_release_date(sc: Scenario, release_date: str) -> Scenario:
    new_end = _iso(release_date, "release_date")
    if new_end < sc.start:
        raise ToolError(f"release date {new_end} is before the start date {sc.start}")
    sc = copy.deepcopy(sc)
    sc.end = new_end  # availability windows of temporary hires are kept as dates
    return sc


def set_focus_factor(sc: Scenario, focus_factor: float) -> Scenario:
    sc = copy.deepcopy(sc)
    sc.focus_factor = focus_factor
    return sc


def set_must_have(sc: Scenario, feature: str, must_have: bool) -> Scenario:
    sc = copy.deepcopy(sc)
    _feature(sc, feature).must_have = must_have
    return sc


def apply_changes(sc: Scenario, deferred=(), role=None, from_date=None, to_date=None) -> Scenario:
    """The what-if form: defer features and/or add one full-time person, together.

    Works on a copy; the original scenario is never changed.
    """
    changed = sc
    for name in deferred:
        changed = defer_feature(changed, name)
    if role:
        label = {"dev": "Extra developer", "qa": "Extra QA tester"}[role]
        changed = add_person(changed, label, role, 1.0, str(from_date or sc.start), str(to_date or sc.end))
    return changed if changed is not sc else copy.deepcopy(sc)


TOOLS: Dict[str, Callable] = {
    "defer_feature": defer_feature,
    "add_person": add_person,
    "change_allocation": change_allocation,
    "lend_person": lend_person,
    "set_release_date": set_release_date,
    "set_focus_factor": set_focus_factor,
    "set_must_have": set_must_have,
}


def _schema(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


S, N, B = {"type": "string"}, {"type": "number"}, {"type": "boolean"}
DATE = {"type": "string", "description": "YYYY-MM-DD"}

TOOL_SPECS = [
    {"name": "defer_feature", "description": "Move a feature out of this release.",
     "input_schema": _schema({"feature": S})},
    {"name": "add_person", "description": "Add a developer ('dev') or tester ('qa') for part of the period. "
     "allocation is the share of their day for this project (0-1). Dates must be within the project "
     "period; to_date is a hard contract end: the person never works after it, also not in overtime "
     "after the release date.",
     "input_schema": _schema({"name": S, "role": {"type": "string", "enum": ["dev", "qa"]},
                              "allocation": N, "from_date": DATE, "to_date": DATE})},
    {"name": "change_allocation", "description": "Change the share (0-1) of a person's day planned for this project.",
     "input_schema": _schema({"person": S, "allocation": N})},
    {"name": "lend_person", "description": "Lend a person to another project between two dates, share 0-1 of the day.",
     "input_schema": _schema({"person": S, "project": S, "from_date": DATE, "to_date": DATE, "share": N})},
    {"name": "set_release_date", "description": "Move the release date.",
     "input_schema": _schema({"release_date": DATE})},
    {"name": "set_focus_factor", "description": "Change the focus factor (0-1).",
     "input_schema": _schema({"focus_factor": N})},
    {"name": "set_must_have", "description": "Mark or unmark a feature as must-have (always kept in the plan).",
     "input_schema": _schema({"feature": S, "must_have": B})},
]
for spec in TOOL_SPECS:
    spec["strict"] = True
