"""analyze(scenario): one call that produces every number the app shows."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .calendar_il import holidays_on_workweek, working_days
from .capacity import PersonCapacity, team_capacity, validate_allocations
from .models import Scenario
from .optimizer import Plan, must_have_cost, search_plans
from .prioritization import FeaturePriority, rank_features
from .schedule import ScheduleResult, build_schedule


@dataclass
class Analysis:
    scenario: Scenario
    working_days: int
    holidays: List[tuple]
    people: Dict[str, List[PersonCapacity]]
    dev_capacity: float
    qa_capacity: float
    dev_effort: float
    qa_effort: float
    dev_balance: float  # capacity - effort; negative = shortage
    qa_balance: float
    bottleneck: Optional[str]  # "dev", "qa", "both" or None
    priorities: List[FeaturePriority]
    work_order: List[str]
    schedule: ScheduleResult
    feasible: bool
    reasons: List[str]
    plans: List[Plan] = field(default_factory=list)  # on-time options only
    must_have_cost: Optional[dict] = None
    unscored: List[str] = field(default_factory=list)
    late_reference: Optional[Plan] = None  # best cut by totals, but late: shown, never recommended
    search_exhaustive: bool = True
    search_notes: List[str] = field(default_factory=list)
    recommendation_blocked: Optional[str] = None  # why no option is recommended


def _bottleneck(dev_bal: float, qa_bal: float) -> Optional[str]:
    if dev_bal < 0 and qa_bal < 0:
        return "both"
    if dev_bal < 0:
        return "dev"
    if qa_bal < 0:
        return "qa"
    return None


def analyze(scenario: Scenario, with_plans: bool = True) -> Analysis:
    validate_allocations(scenario)  # raises OverAllocationError: no analysis above 100%
    if not (0 < scenario.focus_factor <= 1):
        raise ValueError("Focus factor must be between 0 and 1.")
    if scenario.end < scenario.start:
        raise ValueError("Release date is before the start date.")

    days = working_days(scenario.start, scenario.end)
    people = team_capacity(scenario)
    dev_cap = sum(p.capacity_days for p in people["dev"])
    qa_cap = sum(p.capacity_days for p in people["qa"])
    dev_eff = sum(f.dev_effort for f in scenario.features)
    qa_eff = sum(f.qa_effort for f in scenario.features)
    dev_bal, qa_bal = dev_cap - dev_eff, qa_cap - qa_eff
    bottleneck = _bottleneck(dev_bal, qa_bal)

    priorities = rank_features(scenario.features, bottleneck if bottleneck in ("dev", "qa") else None)
    rank_of = {p.name: i for i, p in enumerate(priorities)}
    work_order = [p.name for p in priorities]
    schedule = build_schedule(scenario, work_order)

    reasons = []
    if dev_bal < 0:
        reasons.append("dev_shortage")
    if qa_bal < 0:
        reasons.append("qa_shortage")
    if not schedule.finished:
        reasons.append("schedule_unknown")
        reasons.extend(f"no_{r}_capacity" for r in schedule.missing_roles)
    elif schedule.late_working_days > 0:
        if schedule.dev_end and schedule.dev_end > scenario.end:
            reasons.append("dev_after_deadline")
        elif schedule.qa_end and schedule.qa_end > scenario.end:
            reasons.append("qa_after_deadline")
    unscored = [p.name for p in priorities if p.score is None]
    if not scenario.features:
        reasons.append("no_scope")  # nothing to check: never report "fits"
    if unscored:
        reasons.append("missing_estimates")
    must_unestimated = [f.name for f in scenario.features if f.must_have and f.total_effort <= 0]
    if must_unestimated:
        reasons.append("must_have_unestimated")

    def order_key(names):
        return sorted(names, key=lambda n: rank_of[n])

    plans, mh_cost, late_ref, exhaustive, notes, blocked = [], None, None, True, [], None
    estimated = copy.copy(scenario)
    estimated.features = [f for f in scenario.features if f.total_effort > 0]
    if must_unestimated:
        # A must-have without an estimate cannot be placed in any plan: any
        # option would silently leave it out, so no option is recommended.
        blocked = ("Must-have feature(s) without an effort estimate: " + ", ".join(must_unestimated)
                   + ". Enter the estimate before options can be recommended.")
    elif with_plans and estimated.features:
        search = search_plans(estimated, dev_cap, qa_cap, order_key)
        plans, late_ref, exhaustive, notes = search.plans, search.late_reference, search.exhaustive, search.notes
        mh_cost = must_have_cost(estimated, dev_cap, qa_cap, order_key)
        if not plans:
            blocked = "No set of features (with every must-have kept) finishes by the release date."
            missing = {"dev": "developer", "qa": "tester"}
            if schedule.missing_roles:
                blocked += (" The team has no " + " and no ".join(missing[r] for r in schedule.missing_roles)
                            + " with time for this project, so that work can never finish.")
            for role, last in schedule.capacity_ended.items():
                blocked += (f" No {missing[role]} has time for this project after {last:%d/%m/%Y}, "
                            f"so that work can never finish.")

    return Analysis(
        scenario=scenario,
        working_days=len(days),
        holidays=holidays_on_workweek(scenario.start, scenario.end),
        people=people,
        dev_capacity=dev_cap, qa_capacity=qa_cap,
        dev_effort=dev_eff, qa_effort=qa_eff,
        dev_balance=dev_bal, qa_balance=qa_bal,
        bottleneck=bottleneck,
        priorities=priorities,
        work_order=work_order,
        schedule=schedule,
        feasible=not reasons,
        reasons=reasons,
        plans=plans,
        must_have_cost=mh_cost,
        unscored=unscored,
        late_reference=late_ref,
        search_exhaustive=exhaustive,
        search_notes=notes,
        recommendation_blocked=blocked,
    )
