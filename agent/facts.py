"""Fixed, signed fields built from the engine's result.

Each fact is a full phrase that names its subject and its sign, written by
code ("surplus of 53.8 person-days in development"). The LLM only places
{key} markers, so it cannot swap the dev and QA numbers or turn a surplus
into a shortage. All generated output is in English.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from engine.analysis import Analysis

TEAM_EN = {"dev": "in development", "qa": "in QA"}
BOTTLENECK_EN = {
    None: "No bottleneck: both teams have enough capacity",
    "dev": "The bottleneck is development",
    "qa": "The bottleneck is QA",
    "both": "Capacity is short in both development and QA",
}
MISSING_EN = {"dev": "developer", "qa": "tester"}
ROLE_LABEL = {None: "No extra person", "dev": "Developer", "qa": "QA tester"}


def num(x: float) -> str:
    x = round(x, 1)
    return f"{x:g}" if float(x).is_integer() else f"{x:.1f}"


def balance_phrase(value: float, team: str) -> str:
    word = "surplus" if value >= 0 else "shortage"
    return f"{word} of {num(abs(value))} person-days {TEAM_EN[team]}"


def balance_short(value: float) -> str:
    return f"{value:+.1f} person-days ({'surplus' if value >= 0 else 'shortage'})"


def _no_one(roles) -> str:
    return " and no ".join(MISSING_EN[r] for r in roles)


def stuck_reason(s) -> str:
    """Why an unfinished schedule cannot finish, in a clause. Never a number of days."""
    parts = []
    if s.missing_roles:
        parts.append(f"the team has no {_no_one(s.missing_roles)} with time for this project")
    ended = getattr(s, "capacity_ended", {}) or {}
    for role, last in ended.items():
        parts.append(f"no {MISSING_EN[role]} has time for this project after {last:%d/%m/%Y}")
    if parts:
        return " and ".join(parts) + ", so this work can never finish"
    return "the work does not finish even long after the release date"


def schedule_phrase(s, reasons, has_estimates: bool = True) -> str:
    """The schedule in words. An unfinished schedule never gets a number of days."""
    if not has_estimates:
        return "No schedule forecast: no feature has an effort estimate"
    if not s.finished:
        return f"In the day-by-day schedule the finish date is unknown: {stuck_reason(s)}"
    if s.late_working_days == 0:
        return "In the day-by-day schedule, all work finishes by the release date"
    who = "QA finishes" if "qa_after_deadline" in reasons else "development finishes"
    return f"In the day-by-day schedule, {who} {working_days_text(s.late_working_days)} after the release date"


def schedule_en(s) -> str:
    """Short status for the UI. Never shows the simulation cap as a delay."""
    if not s.finished:
        if s.missing_roles:
            return "Finish unknown: no " + _no_one(s.missing_roles)
        ended = getattr(s, "capacity_ended", {}) or {}
        if ended:
            return "Finish unknown: " + ", ".join(f"no {MISSING_EN[r]} after {d:%d/%m}" for r, d in ended.items())
        return "Finish unknown"
    n = s.late_working_days
    return "On time" if n == 0 else f"{n} day late" if n == 1 else f"{n} days late"


def _has_estimates(a: Analysis) -> bool:
    return any(n not in a.unscored for n in a.work_order)


def build_facts(a: Analysis) -> Dict[str, str]:
    sc = a.scenario
    f: Dict[str, str] = {
        "project": sc.project,
        "release_date": sc.end.strftime("%d/%m/%Y"),
        "working_days": f"{a.working_days} working days (Sunday to Thursday, without holidays)",
        "dev_capacity": f"development capacity of {num(a.dev_capacity)} person-days",
        "qa_capacity": f"QA capacity of {num(a.qa_capacity)} person-days",
        "dev_effort": f"required development effort of {num(a.dev_effort)} person-days",
        "qa_effort": f"required QA effort of {num(a.qa_effort)} person-days",
        "dev_balance": balance_phrase(a.dev_balance, "dev"),
        "qa_balance": balance_phrase(a.qa_balance, "qa"),
        "bottleneck": BOTTLENECK_EN[a.bottleneck],
    }
    unscored = list(a.unscored)
    scored_order = [n for n in a.work_order if n not in unscored]
    if scored_order:
        f["work_order"] = "Recommended work order: " + ", ".join(scored_order)
    else:
        f["work_order"] = "No recommended work order: no feature has an effort estimate"
    if unscored and scored_order:
        f["missing_estimates"] = (f"{', '.join(unscored)} has no effort estimate: capacity, schedule and options "
                                  f"do not include it, so the picture is partial and is not a release approval")
    elif unscored:
        f["no_estimates"] = (f"No feature ({', '.join(unscored)}) has an effort estimate, so there is no forecast: "
                             f"it is not possible to say whether the release will be on time until the team "
                             f"leads enter estimates")
    elif not scored_order:  # no features at all
        f["no_estimates"] = ("There are no features in the scope, so there is no forecast: add features with "
                             "effort estimates first")
    f["schedule"] = schedule_phrase(a.schedule, a.reasons, bool(scored_order))
    if a.holidays:
        f["holidays"] = "Holidays deducted: " + ", ".join(f"{n} ({d.strftime('%d/%m')})" for d, n in a.holidays)
    for i, p in enumerate(a.priorities, start=1):
        if p.score is None:
            f[f"feature_{i}"] = f"{p.name} has no effort estimate, so it has no priority score"
        else:
            f[f"feature_{i}"] = (f"The priority score of {p.name} is {num(p.score)} "
                                 f"(business value {p.business_value}, effort {num(p.total_effort)} person-days)")
    # Only on-time plans are options (a.plans holds no late plan).
    for i, plan in enumerate(a.plans, start=1):
        deferred = ", ".join(plan.deferred) if plan.deferred else "no feature"
        f[f"plan_{i}"] = (f"Option {i}: defer {deferred}. Business value {plan.value}, "
                          f"{balance_phrase(plan.dev_balance, 'dev')}, {balance_phrase(plan.qa_balance, 'qa')}, "
                          f"the plan finishes on time. Work order: {', '.join(plan.work_order)}")
    ref = a.late_reference
    if ref is not None:
        deferred = ", ".join(ref.deferred) if ref.deferred else "no feature"
        when = ("its finish date is unknown" if ref.late_working_days is None
                else f"it is still {working_days_text(ref.late_working_days)} late")
        f["late_reference"] = (f"Deferring only {deferred} balances the totals ({balance_phrase(ref.qa_balance, 'qa')}), "
                               f"but in the day-by-day schedule {when} "
                               f"(work order: {', '.join(ref.work_order)}), so it is not a full solution")
    if a.recommendation_blocked:
        must_unest = [x.name for x in sc.features if x.must_have and x.total_effort <= 0]
        if must_unest:
            why = f"the must-have feature {', '.join(must_unest)} has no effort estimate"
        else:
            why = "no set of features finishes by the release date"
            if not a.schedule.finished:
                why += ", because " + stuck_reason(a.schedule)
        f["blocked"] = "No option is recommended: " + why + "."
    if not a.search_exhaustive:
        f["search_limited"] = ("The search was limited (" + "; ".join(a.search_notes)
                               + "), so a better option may exist that was not checked")
    mh = a.must_have_cost
    if mh and mh.get("value_lost") is not None and mh["value_lost"] > 0:
        f["must_have_cost"] = (f"Marking features as must-have costs {mh['value_lost']} business-value points "
                               f"compared with the best on-time plan without the marks")
    return f


def decision_text(feature_name: str, a: Analysis) -> str:
    """Status and recommendation for one feature. Describes; never records or invents a decision."""
    f = a.scenario.feature(feature_name)
    status = "It is in the current scope of this release"
    status += (" and is marked must-have, so every option keeps it." if f is not None and f.must_have
               else " (not must-have).")
    if f is not None and f.total_effort <= 0:
        rec = "No recommendation: it has no effort estimate."
    elif a.recommendation_blocked:
        rec = "No recommendation: no option finishes by the release date."
    elif a.feasible:
        rec = "Recommendation: keep it – the whole scope fits and finishes on time."
    elif a.plans:
        best = a.plans[0]
        if feature_name in best.included:
            rec = "Recommendation: keep it – the best on-time option (Option 1) includes it."
        else:
            rec = "Recommendation: consider deferring it – the best on-time option (Option 1) defers it."
        if not a.search_exhaustive:
            rec += " The search was limited, so this is the best option found, not proven best."
    else:
        rec = "No recommendation yet."
    return f"Not recorded in this tool – the product manager decides. {status} {rec}"


# ---------- what-if ----------

def describe_changes(deferred: List[str], role: Optional[str], start=None, end=None,
                     period_start=None, period_end=None) -> List[str]:
    """The selected changes in plain words, so the user sees what the preview contains."""
    out = [f"Defer {name}" for name in deferred]
    if role:
        when = ("for the whole period (the contract ends on the release date)"
                if (start, end) == (period_start, period_end)
                else f"from {start:%d/%m/%Y} to {end:%d/%m/%Y}")
        out.append(f"Add one {ROLE_LABEL[role]} (full time) {when}")
    return out


def working_days_text(n: int) -> str:
    return f"{n} working day" if n == 1 else f"{n} working days"


def _impact(base, changed) -> str:
    sb, sc = base.schedule, changed.schedule
    before, after = schedule_en(sb), schedule_en(sc)
    if not _has_estimates(changed):
        return f"{before} → no forecast (no feature in the preview has an effort estimate)"
    if sb.finished and sc.finished:
        # Only the delay past the release date is compared; that is not an exact finish-date difference
        # (an on-time plan has delay 0 whatever its finish date).
        diff = sb.late_working_days - sc.late_working_days
        if diff > 0:
            return f"{before} → {after}: delay reduced by {working_days_text(diff)}"
        if diff < 0:
            return f"{before} → {after}: delay increased by {working_days_text(-diff)}"
        return f"{before} → {after}: no change in delay"
    if not sc.finished:
        return f"{before} → {after}: the finish date is unknown"
    return f"{before} → {after}: the finish date becomes known"


def whatif_compare(base: Analysis, changed: Analysis) -> dict:
    """Current plan vs. preview: short rows, both work orders once each, impact and caveat."""
    from engine.optimizer import MAX_ORDER_SEARCH, find_work_order  # local import: facts stays light

    rows = [
        {"": "Development balance", "Current plan": balance_short(base.dev_balance),
         "Preview": balance_short(changed.dev_balance)},
        {"": "QA balance", "Current plan": balance_short(base.qa_balance),
         "Preview": balance_short(changed.qa_balance)},
        {"": "Schedule (each plan's priority order)", "Current plan": schedule_en(base.schedule) if _has_estimates(base) else "No forecast",
         "Preview": schedule_en(changed.schedule) if _has_estimates(changed) else "No forecast"},
        {"": "Business value in scope", "Current plan": str(sum(x.business_value for x in base.scenario.features)),
         "Preview": str(sum(x.business_value for x in changed.scenario.features))},
    ]
    caveat = None
    alt_order, alt_late = None, None  # best other order for the same preview scope, if better
    s = changed.schedule
    late = s.late_working_days
    if not _has_estimates(changed):
        caveat = "No forecast: no feature in this preview has an effort estimate."
    elif not s.finished:
        caveat = (f"Not a full solution: the finish date is unknown – {stuck_reason(s)}. "
                  f"No delay figure is shown because there is none.")
    elif late > 0:
        order, best_late, searched = find_work_order(changed.scenario, changed.work_order)
        n = len(changed.work_order)
        caveat = (f"Not a full solution: with the preview work order (priority order, listed below) the "
                  f"day-by-day schedule finishes {working_days_text(late)} after the release date.")
        if order != changed.work_order and best_late is not None:
            alt_order, alt_late = list(order), best_late
            if best_late == 0:
                caveat += (f" For the same scope, the best alternative order finishes on time: "
                           f"{' → '.join(order)}.")
            else:
                caveat += (f" For the same scope, the best alternative order found is "
                           f"{working_days_text(best_late)} late: {' → '.join(order)}.")
                if searched:
                    caveat += f" Every order of these {n} features was tried and none finishes on time."
        elif searched:
            caveat += f" Every order of these {n} features was tried; none is less late."
        if not searched:
            caveat += (f" Other orders were not tried (more than {MAX_ORDER_SEARCH} features), "
                       f"so a better order may exist.")
    if caveat is None and changed.unscored:
        caveat = (f"Only partly checked: {', '.join(changed.unscored)} has no effort estimate and is not in "
                  f"the schedule, so 'on time' covers the estimated features only.")
    return {"rows": rows, "current_order": list(base.work_order), "new_order": list(changed.work_order),
            "late_working_days": late, "impact": _impact(base, changed), "caveat": caveat,
            "alt_order": alt_order, "alt_late": alt_late}


def names_in(a: Analysis) -> list:
    """Names the model may write as text (they can contain digits)."""
    return [a.scenario.project] + [x.name for x in a.scenario.features] + [p.name for p in a.scenario.people]
