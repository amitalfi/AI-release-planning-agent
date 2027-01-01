"""Choose the release scope: the most business value that fits the capacity.

A two-constraint 0/1 knapsack (development days, QA days). Must-have
features are always in. Each candidate set is also run through the
day-by-day schedule, and only sets that finish by the release date are
offered as options.

The search has three limits, so it is exact only when none of them is hit:
- at most MAX_FITTING_SETS feature sets are listed,
- at most MAX_SCHEDULE_CHECKS sets are run through the schedule,
- other work orders are tried only for sets of up to MAX_ORDER_SEARCH features.
When a limit is hit, PlanSearch.exhaustive is False and the UI says
"limited search" instead of "exact search".
"""
from __future__ import annotations

import copy
import itertools
import math
from dataclasses import dataclass, field
from typing import List, Optional

from .models import Feature, Scenario
from .schedule import build_schedule

EPS = 1e-9
MAX_FITTING_SETS = 5000
MAX_SCHEDULE_CHECKS = 300
MAX_ORDER_SEARCH = 6


@dataclass
class Plan:
    included: List[str]
    deferred: List[str]
    value: int
    dev_effort: float
    qa_effort: float
    dev_balance: float
    qa_balance: float
    schedule_ok: bool
    late_working_days: Optional[int]  # None = the work does not finish: finish date unknown
    work_order: List[str]
    order_changed: bool  # True when the priority order was late and another order fits


@dataclass
class PlanSearch:
    plans: List[Plan]  # on-time options only, best value first: the only ones offered
    late_reference: Optional[Plan]  # best plan by totals when its schedule is late (shown, never offered)
    exhaustive: bool  # False when one of the search limits was hit
    notes: List[str] = field(default_factory=list)  # which limit was hit


def _all_fitting_sets(features: List[Feature], dev_cap: float, qa_cap: float,
                      limit: Optional[int] = None) -> tuple:
    """Feature sets that fit both capacities (must-haves always in), best value first.

    Returns (sets, truncated). truncated is True when the limit cut the list.
    """
    limit = MAX_FITTING_SETS if limit is None else limit
    must = [f for f in features if f.must_have]
    optional = sorted([f for f in features if not f.must_have], key=lambda f: -f.business_value)
    base_dev = sum(f.dev_effort for f in must)
    base_qa = sum(f.qa_effort for f in must)
    results = []
    truncated = [False]

    def rec(i, chosen, dev, qa):
        if dev > dev_cap + EPS or qa > qa_cap + EPS:
            return
        if len(results) >= limit:
            truncated[0] = True
            return
        if i == len(optional):
            results.append(list(chosen))
            return
        f = optional[i]
        chosen.append(f)
        rec(i + 1, chosen, dev + f.dev_effort, qa + f.qa_effort)
        chosen.pop()
        rec(i + 1, chosen, dev, qa)

    if base_dev <= dev_cap + EPS and base_qa <= qa_cap + EPS:
        rec(0, [], base_dev, base_qa)
    sets = [must + s for s in results]
    sets.sort(key=lambda s: (-sum(f.business_value for f in s), len(features) - len(s),
                             sum(f.total_effort for f in s)))
    return sets, truncated[0]


def find_work_order(scenario: Scenario, priority_order: List[str]) -> tuple:
    """Work order for a set of features: the priority order if it finishes on time.

    Otherwise search other orders (all of them up to MAX_ORDER_SEARCH features)
    and return the on-time order closest to the priority order, or the least
    late one. Returns (order, late working days, searched) where searched is
    False when the set was too large to try other orders.
    """
    if not priority_order:
        return [], 0, True

    def lateness(order):  # an unknown finish is worse than any known delay
        late_days = build_schedule(scenario, order).late_working_days
        return math.inf if late_days is None else late_days

    def out(late_days):
        return None if late_days == math.inf else late_days

    late = lateness(priority_order)
    if late == 0:
        return priority_order, 0, True
    if len(priority_order) > MAX_ORDER_SEARCH:
        return priority_order, out(late), False
    pos = {n: i for i, n in enumerate(priority_order)}
    best = (late, 0, priority_order)
    for perm in itertools.permutations(priority_order):
        perm = list(perm)
        if perm == priority_order:
            continue
        displacement = sum(abs(i - pos[n]) for i, n in enumerate(perm))
        if (best[0], best[1]) <= (0, displacement):
            continue
        l = lateness(perm)
        if (l, displacement) < (best[0], best[1]):
            best = (l, displacement, perm)
    return best[2], out(best[0]), True


def search_plans(scenario: Scenario, dev_cap: float, qa_cap: float, order_key, top: int = 3) -> PlanSearch:
    """Up to `top` on-time plans, best value first. `order_key(names)` gives the priority order."""
    if len(scenario.features) > 22:
        raise ValueError("Too many features for the search (max 22).")
    all_names = [f.name for f in scenario.features]
    sets, truncated = _all_fitting_sets(scenario.features, dev_cap, qa_cap)
    sets = [s for s in sets if s]  # releasing nothing is not an option
    notes = []
    if truncated:
        notes.append(f"only the first {MAX_FITTING_SETS} fitting feature sets were listed")
    checked: List[Plan] = []
    order_skipped = False
    hit_check_limit = False
    for i, subset in enumerate(sets):
        if i >= MAX_SCHEDULE_CHECKS:
            hit_check_limit = True
            break
        names = [f.name for f in subset]
        priority = order_key(names)
        order, late, searched = find_work_order(scenario, priority)
        order_skipped = order_skipped or not searched
        dev = sum(f.dev_effort for f in subset)
        qa = sum(f.qa_effort for f in subset)
        checked.append(Plan(
            included=names, deferred=[n for n in all_names if n not in names],
            value=sum(f.business_value for f in subset),
            dev_effort=dev, qa_effort=qa, dev_balance=dev_cap - dev, qa_balance=qa_cap - qa,
            schedule_ok=late == 0, late_working_days=late,
            work_order=order, order_changed=order != priority,
        ))
        if sum(p.schedule_ok for p in checked) >= top:
            break
    if hit_check_limit:
        notes.append(f"only the {MAX_SCHEDULE_CHECKS} best fitting sets were run through the daily schedule")
    if order_skipped:
        notes.append(f"other work orders were tried only for sets of up to {MAX_ORDER_SEARCH} features")
    on_time = [p for p in checked if p.schedule_ok][:top]
    late_ref = checked[0] if checked and not checked[0].schedule_ok else None
    return PlanSearch(plans=on_time, late_reference=late_ref, exhaustive=not notes, notes=notes)


def best_plans(scenario: Scenario, dev_cap: float, qa_cap: float, order_key, top: int = 3) -> List[Plan]:
    """On-time plans only (a late plan is never offered as an option)."""
    return search_plans(scenario, dev_cap, qa_cap, order_key, top).plans


def must_have_cost(scenario: Scenario, dev_cap: float, qa_cap: float, order_key) -> Optional[dict]:
    """What the must-have marks cost, compared only between on-time plans.

    value_lost is None when one side has no on-time plan (then there is no
    honest number to show).
    """
    if not any(f.must_have for f in scenario.features):
        return None
    free = copy.deepcopy(scenario)
    for f in free.features:
        f.must_have = False
    with_marks = search_plans(scenario, dev_cap, qa_cap, order_key, top=1)
    without = search_plans(free, dev_cap, qa_cap, order_key, top=1)
    v_with = with_marks.plans[0].value if with_marks.plans else None
    v_without = without.plans[0].value if without.plans else None
    lost = v_without - v_with if v_with is not None and v_without is not None else None
    return {"value_with_must_have": v_with, "value_without": v_without, "value_lost": lost,
            "exhaustive": with_marks.exhaustive and without.exhaustive}
