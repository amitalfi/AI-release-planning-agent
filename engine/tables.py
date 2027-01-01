"""Convert the four input tables (team, loans, features, streams) to a scenario dict.

Nothing is dropped silently. A loan whose person is not in the team table
(for example after a rename), a stream whose feature is not in the features
table, duplicate names and dates that cannot be read all raise TableError,
and the app shows the list of problems instead of analysing a partial plan.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from typing import Iterable, List, Optional


class TableError(ValueError):
    def __init__(self, problems: List[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


def blank(v) -> bool:
    """None, empty text, NaN and NaT are all 'empty'."""
    if v is None or type(v).__name__ == "NAType":  # pandas NA from nullable columns
        return True
    if isinstance(v, str):
        return v.strip() == ""
    try:
        return bool(v != v)  # NaN / NaT
    except Exception:
        return False


def _col(row: dict, name: str, old: str):
    """Read a column by its current name, or by its old name (older saved tables)."""
    v = row.get(name)
    return row.get(old) if blank(v) else v


def rows(records: Iterable[dict]) -> List[dict]:
    """Drop rows where every cell is empty (the editor's new empty row)."""
    return [r for r in records if any(not blank(v) for v in r.values())]


def _date(v) -> Optional[date]:
    if blank(v):
        return None
    if isinstance(v, datetime):  # includes pandas Timestamp
        return v.date()
    if isinstance(v, date):
        return v
    text = str(v).strip().split("T")[0].split(" ")[0]  # "2027-03-07 00:00:00" -> "2027-03-07"
    return date.fromisoformat(text)


def _num(v, default=0.0) -> float:
    return default if blank(v) else float(v)


def _text(v) -> str:
    return "" if blank(v) else str(v).strip()


def tables_to_dict(header: dict, people: Iterable[dict], loans: Iterable[dict],
                   features: Iterable[dict], streams: Iterable[dict]) -> dict:
    """header: project, start, end, focus_factor. Raises TableError listing every problem."""
    problems: List[str] = []
    people, loans, features, streams = rows(people), rows(loans), rows(features), rows(streams)

    names = []
    for i, p in enumerate(people, start=1):
        n = _text(p.get("Name"))
        if not n:
            problems.append(f"Team row {i}: the name is empty.")
        names.append(n)
    for n in sorted({n for n in names if n and names.count(n) > 1}):
        problems.append(f"Team: the name '{n}' appears more than once.")

    loans_by_person = {}
    for i, l in enumerate(loans, start=1):
        where = f"Team allocation row {i}"
        who = _text(_col(l, "Team Member", "Person"))
        if not who:
            problems.append(f"{where}: no team member is selected.")
            continue
        if who not in names:
            problems.append(f"{where}: '{who}' is not in the team table (renamed or deleted?). "
                            f"Pick the team member again or delete the row.")
            continue
        try:
            start, end = _date(_col(l, "Start Date", "From")), _date(_col(l, "End Date", "To"))
        except (ValueError, TypeError):
            problems.append(f"{where} ({who}): a date is not a valid date (use YYYY-MM-DD).")
            continue
        if start is None or end is None:
            problems.append(f"{where} ({who}): 'Start Date' and 'End Date' are both required.")
            continue
        if end < start:
            problems.append(f"{where} ({who}): 'End Date' ({end}) is before 'Start Date' ({start}).")
            continue
        share = _num(_col(l, "Allocation (%)", "Share %"))
        if not 0 <= share <= 100:
            problems.append(f"{where} ({who}): 'Allocation (%)' must be 0 to 100 (50 = half a day), "
                            f"now {share:g}.")
            continue
        loans_by_person.setdefault(who, []).append({  # saved in the old JSON format ("loans")
            "project": _text(_col(l, "Project Name", "Other project")) or "Other project",
            "start": start.isoformat(), "end": end.isoformat(), "share": share / 100})

    out_people = []
    for i, p in enumerate(people, start=1):
        n = names[i - 1]
        dates = []
        for d in str(_text(p.get("Vacation dates"))).split(","):
            d = d.strip()
            if not d:
                continue
            try:
                dates.append(date.fromisoformat(d).isoformat())
            except ValueError:
                problems.append(f"Team row {i} ({n or 'no name'}): vacation date '{d}' is not a valid "
                                f"date (use YYYY-MM-DD).")
        dup = sorted({d for d in dates if dates.count(d) > 1})
        if dup:
            problems.append(f"Team row {i} ({n}): vacation date(s) {', '.join(dup)} written twice.")
        try:
            av_from, av_to = _date(p.get("Available from")), _date(p.get("Available to"))
        except (ValueError, TypeError):
            problems.append(f"Team row {i} ({n or 'no name'}): 'Available from/to' is not a valid date.")
            av_from = av_to = None
        if av_from and av_to and av_to < av_from:
            problems.append(f"Team row {i} ({n}): 'Available to' ({av_to}) is before 'Available from' ({av_from}).")
        out_people.append({"name": n, "role": _text(p.get("Role")) or "dev",
                           "allocation": _num(p.get("Allocation %")) / 100,
                           "vacation_days": int(_num(p.get("Vacation days (no date)"))),
                           "vacation_dates": sorted(set(dates)), "loans": loans_by_person.get(n, []),
                           "available_from": av_from.isoformat() if av_from else None,
                           "available_to": av_to.isoformat() if av_to else None})

    fnames = []
    for i, f in enumerate(features, start=1):
        n = _text(f.get("Feature"))
        if not n:
            problems.append(f"Features row {i}: the name is empty.")
        fnames.append(n)
    for n in sorted({n for n in fnames if n and fnames.count(n) > 1}):
        problems.append(f"Features: the name '{n}' appears more than once.")

    streams_by_feature = {}
    for i, s in enumerate(streams, start=1):
        fn = _text(s.get("Feature"))
        if not fn:
            problems.append(f"Streams row {i}: no feature is selected.")
            continue
        if fn not in fnames:
            problems.append(f"Streams row {i}: feature '{fn}' is not in the features table "
                            f"(renamed or deleted?). Pick the feature again or delete the row.")
            continue
        sname = _text(s.get("Stream")) or "Main"
        if any(x["name"] == sname for x in streams_by_feature.get(fn, [])):
            problems.append(f"Streams: '{fn}' has two streams named '{sname}'.")
        streams_by_feature.setdefault(fn, []).append({
            "name": sname, "dev_people": int(_num(s.get("Devs"))),
            "dev_days": _num(s.get("Dev days per person")), "qa_people": int(_num(s.get("Testers"))),
            "qa_days": _num(s.get("QA days per person"))})

    out_features = [{"name": n, "business_value": int(_num(f.get("Business value (1-10)"), 1)),
                     "must_have": bool(f.get("Must-have")) and not blank(f.get("Must-have")),
                     "streams": streams_by_feature.get(n, [])}
                    for n, f in zip(fnames, features)]

    try:
        start, end = _date(header.get("start")), _date(header.get("end"))
        if start is None or end is None:
            problems.append("Start date and release date are both required.")
        elif end < start:
            problems.append(f"The release date ({end}) is before the start date ({start}).")
    except (ValueError, TypeError):
        problems.append("Start date or release date is not a valid date.")
        start = end = None

    if problems:
        raise TableError(problems)
    return {"project": header.get("project") or "Release", "start": start.isoformat(),
            "end": end.isoformat(), "focus_factor": float(header.get("focus_factor", 0.8)),
            "people": out_people, "features": out_features}


# ---------- step validation (shown in the step, before "Next") ----------

_SCOPE_ONLY_HEADER = {"project": "check", "start": "2000-01-02", "end": "2000-01-02", "focus_factor": 1.0}


def validate_team(header: dict, people: Iterable[dict], loans: Iterable[dict]) -> tuple:
    """Step 1 check. Returns (errors, warnings); errors block 'Next'."""
    from .calendar_il import is_working_day, working_days
    from .capacity import OverAllocationError, validate_allocations
    from .models import scenario_from_dict

    people, loans = rows(people), rows(loans)
    errors: List[str] = []
    warnings: List[str] = []
    if not people:
        return ["Add at least one person to the team table (one row per developer or tester)."], []
    try:
        data = tables_to_dict(header, people, loans, [], [])
    except TableError as exc:
        return list(exc.problems), []
    try:
        focus = float(header.get("focus_factor", 0))
    except (TypeError, ValueError):
        focus = 0
    if not 0 < focus <= 1:
        errors.append("Focus factor must be more than 0 and at most 1.")
    sc = scenario_from_dict(data)
    period = working_days(sc.start, sc.end)
    roles = {p.role for p in sc.people if p.allocation > 0}
    if "dev" not in roles:
        warnings.append("No developer has time for this project: development work can never finish.")
    if "qa" not in roles:
        warnings.append("No QA tester has time for this project: QA work can never finish.")
    for p in sc.people:
        if p.role not in ("dev", "qa"):
            errors.append(f"{p.name}: choose a role, 'dev' or 'qa'.")
        if p.allocation <= 0:
            warnings.append(f"{p.name}: allocation is 0%, so this person adds no capacity.")
        outside = [d for d in p.vacation_dates if not sc.start <= d <= sc.end]
        if outside:
            errors.append(f"{p.name}: vacation date(s) {', '.join(f'{d:%d/%m/%Y}' for d in outside)} are outside "
                          f"the project period {sc.start:%d/%m/%Y}–{sc.end:%d/%m/%Y}. Fix or remove them.")
        idle = [d for d in p.vacation_dates if sc.start <= d <= sc.end and not is_working_day(d)]
        if idle:
            warnings.append(f"{p.name}: vacation date(s) {', '.join(f'{d:%d/%m/%Y}' for d in idle)} fall on a "
                            f"weekend or holiday and change nothing.")
        dated = sum(1 for d in p.vacation_dates if d in period)
        if p.vacation_days + dated > len(period):
            errors.append(f"{p.name}: {p.vacation_days} undated + {dated} dated vacation days = "
                          f"{p.vacation_days + dated}, more than the {len(period)} working days in the period. "
                          f"Lower the vacation count.")
        if p.vacation_days > 0 and p.vacation_days == len(p.vacation_dates):
            warnings.append(f"{p.name}: {p.vacation_days} vacation days without a date AND {len(p.vacation_dates)} "
                            f"vacation dates. They are counted separately ({p.vacation_days + len(p.vacation_dates)} "
                            f"days in total). If they are the same days, set 'Vacation days (no date)' to 0.")
    try:
        validate_allocations(sc)
    except OverAllocationError as exc:
        by_person = {}
        for c in exc.conflicts:
            by_person.setdefault(c.person, []).append(c)
        for name, cs in by_person.items():
            errors.append(f"{name} is planned above 100% on {len(cs)} day(s), first {cs[0].day:%d/%m/%Y}: "
                          f"{cs[0].detail}. Lower the Allocation (%) on the other project, or raise this "
                          f"project's allocation in the Team table.")
    return errors, warnings


def validate_scope(features: Iterable[dict], streams: Iterable[dict]) -> tuple:
    """Step 2 check. Returns (errors, warnings); errors block 'Next'."""
    features, streams = rows(features), rows(streams)
    errors: List[str] = []
    warnings: List[str] = []
    if not features:
        return ["Add at least one feature to the features table."], []
    try:
        data = tables_to_dict(_SCOPE_ONLY_HEADER, [], [], features, streams)
    except TableError as exc:
        return list(exc.problems), []
    for f in data["features"]:
        if not 1 <= f["business_value"] <= 10:
            errors.append(f"{f['name']}: business value must be 1 to 10 (now {f['business_value']}).")
        for s in f["streams"]:
            for kind, people_key, days_key, label in (("Dev", "dev_people", "dev_days", "Devs"),
                                                      ("QA", "qa_people", "qa_days", "Testers")):
                if s[people_key] < 0 or s[days_key] < 0:
                    errors.append(f"{f['name']} · {s['name']}: {label} and {kind} days cannot be negative.")
                elif s[people_key] == 0 and s[days_key] > 0:
                    errors.append(f"{f['name']} · {s['name']}: {s[days_key]:g} {kind} days per person but "
                                  f"{label} is 0, so this work would count as 0. Set {label} to at least 1, "
                                  f"or {kind} days to 0.")
        effort = sum(s["dev_people"] * s["dev_days"] + s["qa_people"] * s["qa_days"] for s in f["streams"])
        if effort <= 0:
            note = (" It is a must-have, so no option can be recommended until it has an estimate."
                    if f["must_have"] else " It will not be ranked or scheduled.")
            warnings.append(f"{f['name']} has no effort estimate (add a stream with days).{note}")
    return errors, warnings


def fingerprint(header: dict, *tables: Iterable[dict]) -> str:
    """A short hash of every input; it changes whenever any cell changes."""
    payload = {"header": header, "tables": [rows(t) for t in tables]}
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def reset_outputs_if_changed(state, fp: str) -> bool:
    """Clear the summary and the chat when the scenario changed. Returns True if cleared.

    `state` is any dict-like object (st.session_state in the app).
    """
    if state.get("scenario_fp") == fp:
        return False
    state["scenario_fp"] = fp
    state["summary"] = None
    state["chat"] = []
    return True
