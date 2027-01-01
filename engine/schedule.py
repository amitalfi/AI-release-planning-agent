"""Day-by-day schedule: QA of a stream starts only after its development ends.

Each working day the dev pool and the QA pool (people's daily share x focus
factor) are given to streams in priority order. A stream cannot use more
than its own people per day (people x focus factor). QA of a stream may
start on the working day after its development is finished.

This catches the case the totals hide: enough capacity overall, but QA
finishes after the release date because it waits for development.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Dict, List, Optional

from .calendar_il import is_working_day
from .capacity import person_daily_share
from .models import Scenario

EPS = 1e-9
MAX_EXTRA_DAYS = 400  # how far past the release date we keep simulating


@dataclass
class StreamSchedule:
    feature: str
    stream: str
    dev_start: Optional[date] = None
    dev_end: Optional[date] = None
    qa_start: Optional[date] = None
    qa_end: Optional[date] = None
    dev_left: float = 0.0
    qa_left: float = 0.0


@dataclass
class ScheduleResult:
    streams: List[StreamSchedule]
    feature_end: Dict[str, Optional[date]]
    dev_end: Optional[date]
    qa_end: Optional[date]
    release_date: date
    working_days_in_period: int
    finish_working_day: Optional[int]  # index (1-based) of the last working day with work
    # Working days after the release date (0 = on time). None when the work does
    # not finish within the simulation: the finish date is unknown, and the
    # simulation cap (MAX_EXTRA_DAYS) must never be shown as a forecast.
    late_working_days: Optional[int]
    finished: bool
    burndown: List[dict] = field(default_factory=list)
    stuck_roles: List[str] = field(default_factory=list)  # roles with work left when the simulation stopped
    missing_roles: List[str] = field(default_factory=list)  # of those: roles with no capacity on any day
    capacity_ended: Dict[str, date] = field(default_factory=dict)  # stuck role -> last day it had capacity


def _daily_pool(scenario: Scenario, role: str, day: date, shares: Dict[str, Dict[date, float]]) -> float:
    total = 0.0
    for p in scenario.people:
        if p.role != role:
            continue
        s = shares[p.name].get(day)
        if s is None:  # after the release date: no vacation info; loans and availability still apply
            if not p.available(day):
                s = 0.0
            else:
                lent = sum(l.share for l in p.loans if l.start <= day <= l.end)
                s = max(p.allocation - lent, 0.0)
        total += s
    return total * scenario.focus_factor


def build_schedule(scenario: Scenario, feature_order: List[str]) -> ScheduleResult:
    ff = scenario.focus_factor
    period_days = []
    d = scenario.start
    while d <= scenario.end:
        if is_working_day(d):
            period_days.append(d)
        d += timedelta(days=1)
    shares = {p.name: person_daily_share(p, period_days)[0] for p in scenario.people}

    streams: List[StreamSchedule] = []
    limits = []
    by_name = {f.name: f for f in scenario.features}
    for fname in feature_order:
        f = by_name[fname]
        for s in f.streams:
            streams.append(StreamSchedule(f.name, s.name, dev_left=s.dev_effort, qa_left=s.qa_effort))
            limits.append((s.dev_people * ff, s.qa_people * ff))

    total_work = sum(s.dev_left + s.qa_left for s in streams)
    burndown = [{"day": 0, "date": scenario.start, "remaining": total_work}]
    day = scenario.start
    index = 0
    last_work_index = None
    extra = 0
    pool_seen = {"dev": False, "qa": False}
    last_capacity: Dict[str, Optional[date]] = {"dev": None, "qa": None}
    last_day = None
    while any(s.dev_left > EPS or s.qa_left > EPS for s in streams):
        if not is_working_day(day):
            day += timedelta(days=1)
            continue
        if day > scenario.end:
            extra += 1
            if extra > MAX_EXTRA_DAYS:
                break
        index += 1
        dev_pool = _daily_pool(scenario, "dev", day, shares)
        qa_pool = _daily_pool(scenario, "qa", day, shares)
        for role, pool in (("dev", dev_pool), ("qa", qa_pool)):
            if pool > EPS:
                pool_seen[role] = True
                last_capacity[role] = day
        last_day = day
        dev_done_before_today = [s.dev_left <= EPS for s in streams]
        worked = False
        for s, (dev_lim, qa_lim) in zip(streams, limits):
            if s.dev_left > EPS and dev_pool > EPS:
                use = min(s.dev_left, dev_lim, dev_pool)
                if use > EPS:
                    s.dev_start = s.dev_start or day
                    s.dev_left -= use
                    dev_pool -= use
                    worked = True
                    if s.dev_left <= EPS:
                        s.dev_left, s.dev_end = 0.0, day
        for s, done, (_, qa_lim) in zip(streams, dev_done_before_today, limits):
            if done and s.qa_left > EPS and qa_pool > EPS:
                use = min(s.qa_left, qa_lim, qa_pool)
                if use > EPS:
                    s.qa_start = s.qa_start or day
                    s.qa_left -= use
                    qa_pool -= use
                    worked = True
                    if s.qa_left <= EPS:
                        s.qa_left, s.qa_end = 0.0, day
        if worked:
            last_work_index = index
        remaining = sum(s.dev_left + s.qa_left for s in streams)
        burndown.append({"day": index, "date": day, "remaining": remaining})
        day += timedelta(days=1)

    # streams with no QA or no dev finish when their other part finishes
    for s in streams:
        if s.dev_end is None and s.dev_left <= EPS:
            s.dev_end = s.dev_start
        if s.qa_end is None and s.qa_left <= EPS:
            s.qa_end = s.dev_end

    finished = all(s.dev_left <= EPS and s.qa_left <= EPS for s in streams)
    feature_end: Dict[str, Optional[date]] = {}
    for fname in feature_order:
        ends = [s.qa_end or s.dev_end for s in streams if s.feature == fname]
        feature_end[fname] = max([e for e in ends if e], default=None) if finished or all(ends) else None
    dev_ends = [s.dev_end for s in streams if s.dev_end]
    qa_ends = [s.qa_end for s in streams if s.qa_end]
    n_period = len(period_days)
    late = max((last_work_index or 0) - n_period, 0) if finished else None
    stuck = []
    for s in streams:
        role = "dev" if s.dev_left > EPS else "qa" if s.qa_left > EPS else None
        if role and role not in stuck:
            stuck.append(role)
    missing = [r for r in stuck if not pool_seen[r]]
    # Roles that had capacity once but none for the rest of the simulation (a temporary hire who left).
    ended = {r: last_capacity[r] for r in stuck
             if pool_seen[r] and last_day is not None and last_capacity[r] < last_day}
    return ScheduleResult(
        streams=streams,
        feature_end=feature_end,
        dev_end=max(dev_ends) if dev_ends else None,
        qa_end=max(qa_ends) if qa_ends else None,
        release_date=scenario.end,
        working_days_in_period=n_period,
        finish_working_day=last_work_index,
        late_working_days=late,
        finished=finished,
        burndown=burndown,
        stuck_roles=stuck,
        missing_roles=missing,
        capacity_ended=ended,
    )
