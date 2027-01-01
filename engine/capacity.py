"""Capacity per person, per day.

On each working day a person gives this project:
    share(day) = allocation - sum of loans to other projects on that day
and 0 on a vacation day. Capacity = sum of share(day) x focus factor.

Planning above 100% is blocked: validate_allocations() raises
OverAllocationError and analysis does not run until it is fixed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List

from .calendar_il import working_days
from .models import Person, ROLES, Scenario

EPS = 1e-9


@dataclass
class Conflict:
    person: str
    day: date
    detail: str


class OverAllocationError(ValueError):
    def __init__(self, conflicts: List[Conflict]):
        self.conflicts = conflicts
        first = conflicts[0]
        super().__init__(
            f"{len(conflicts)} over-allocation conflict(s); first: {first.person} on {first.day}: {first.detail}"
        )


def _loans_on(person: Person, day: date) -> float:
    return sum(l.share for l in person.loans if l.start <= day <= l.end)


def validate_allocations(scenario: Scenario) -> None:
    """Raise OverAllocationError if anyone is planned above 100% on any day."""
    conflicts: List[Conflict] = []
    days = working_days(scenario.start, scenario.end)
    for p in scenario.people:
        if p.role not in ROLES:
            conflicts.append(Conflict(p.name, scenario.start, f"unknown role '{p.role}'"))
        if p.allocation < -EPS or p.allocation > 1 + EPS:
            conflicts.append(Conflict(p.name, scenario.start, f"allocation {p.allocation:.0%} is outside 0%-100%"))
            continue
        for loan in p.loans:
            if loan.share < -EPS or loan.share > 1 + EPS:
                conflicts.append(Conflict(p.name, loan.start, f"loan to {loan.project} is {loan.share:.0%}"))
        for day in days:
            lent = _loans_on(p, day)
            if lent > p.allocation + EPS:
                projects = ", ".join(sorted({l.project for l in p.loans if l.start <= day <= l.end}))
                conflicts.append(Conflict(
                    p.name, day,
                    f"allocated {lent:.0%} to {projects} but only {p.allocation:.0%} is planned for this project "
                    f"(total {1 - p.allocation + lent:.0%} of the day)",
                ))
        if p.available_from and p.available_to and p.available_to < p.available_from:
            conflicts.append(Conflict(p.name, p.available_from,
                                      f"available to {p.available_to} is before available from {p.available_from}"))
        if p.vacation_days < 0:
            conflicts.append(Conflict(p.name, scenario.start, "negative vacation days"))
    if conflicts:
        raise OverAllocationError(conflicts)


def validate_portfolio(scenarios: List[Scenario]) -> None:
    """Across several projects, a person's shares on one day must not pass 100%."""
    load: Dict[tuple, List[tuple]] = {}
    for sc in scenarios:
        for p in sc.people:
            for day in working_days(sc.start, sc.end):
                share = p.allocation - _loans_on(p, day) if p.available(day) else 0.0
                if share > EPS:
                    load.setdefault((p.name, day), []).append((sc.project, share))
    conflicts = []
    for (name, day), parts in sorted(load.items()):
        total = sum(s for _, s in parts)
        if total > 1 + EPS:
            detail = " + ".join(f"{proj} {s:.0%}" for proj, s in parts) + f" = {total:.0%}"
            conflicts.append(Conflict(name, day, detail))
    if conflicts:
        raise OverAllocationError(conflicts)


@dataclass
class PersonCapacity:
    name: str
    role: str
    working_days: int
    vacation_days: float
    lent_days: float  # days given to other projects, in person-days
    available_days: float  # before focus factor
    capacity_days: float  # after focus factor
    daily: Dict[date, float] = field(default_factory=dict)  # share per working day, after focus factor


def person_daily_share(person: Person, days: List[date]) -> tuple:
    """Share of each working day this person gives the project, before focus factor.

    Returns (share by day, set of vacation days).
    """
    lent = {d: _loans_on(person, d) for d in days}
    share = {d: max(person.allocation - lent[d], 0.0) if person.available(d) else 0.0 for d in days}
    vacation = {d for d in person.vacation_dates if d in share}
    for d in vacation:
        share[d] = 0.0
    # Vacation days without a date are spread evenly over the days the person
    # works on the project: each such day is reduced by V / n.
    open_days = [d for d in days if share[d] > EPS]
    if person.vacation_days > 0 and open_days:
        factor = max(1.0 - person.vacation_days / len(open_days), 0.0)
        for d in open_days:
            share[d] *= factor
    return share, vacation


def person_capacity(person: Person, scenario: Scenario) -> PersonCapacity:
    days = working_days(scenario.start, scenario.end)
    share, vacation = person_daily_share(person, days)
    on = [d for d in days if person.available(d) and d not in vacation]
    lent = sum(min(_loans_on(person, d), person.allocation) for d in on)
    open_days = sum(1 for d in on if person.allocation - _loans_on(person, d) > EPS)
    available = sum(share.values())
    ff = scenario.focus_factor
    return PersonCapacity(
        name=person.name,
        role=person.role,
        working_days=sum(1 for d in days if person.available(d)),
        vacation_days=len(vacation) + min(person.vacation_days, open_days),
        lent_days=lent,
        available_days=available,
        capacity_days=available * ff,
        daily={d: s * ff for d, s in share.items()},
    )


def person_daily_breakdown(person: Person, scenario: Scenario) -> List[dict]:
    """One row per working day: allocation - loans, vacation, x focus = capacity.

    The rows sum to person_capacity(...).capacity_days, so the user can check
    the number by hand (for example 10 days, 50% loan on days 1-4, vacation on
    day 2, focus 0.8 -> 0.4 x 3 + 0 + 0.8 x 6 = 6.0 person-days).
    """
    days = working_days(scenario.start, scenario.end)
    share, vacation = person_daily_share(person, days)
    ff = scenario.focus_factor
    open_days = [d for d in days if d not in vacation and person.available(d)
                 and person.allocation - _loans_on(person, d) > EPS]
    spread = (max(1.0 - person.vacation_days / len(open_days), 0.0)
              if person.vacation_days > 0 and open_days else 1.0)
    rows = []
    for d in days:
        loans = [l for l in person.loans if l.start <= d <= l.end]
        lent = sum(l.share for l in loans)
        rows.append({
            "Date": d,
            "On the project": person.available(d),
            "Allocation": person.allocation,
            "Allocated to other projects": lent,
            "Other projects": ", ".join(f"{l.project} {l.share:.0%}" for l in loans),
            "Vacation (dated)": d in vacation,
            "Undated vacation factor": 1.0 if d in vacation or d not in open_days else round(spread, 4),
            "Share for this project": share[d],
            "Capacity (× focus)": share[d] * ff,
        })
    return rows


def team_capacity(scenario: Scenario) -> Dict[str, List[PersonCapacity]]:
    out: Dict[str, List[PersonCapacity]] = {r: [] for r in ROLES}
    for p in scenario.people:
        out[p.role].append(person_capacity(p, scenario))
    return out
