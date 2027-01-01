"""Data model for a release-planning scenario, with JSON load/save."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import List, Optional

ROLES = ("dev", "qa")


@dataclass
class Loan:
    """Time a person gives to another project on certain dates.

    `share` is a fraction of the person's full day (0.5 = half a day).
    It is taken out of the time the person has for this project.
    """
    project: str
    start: date
    end: date
    share: float


@dataclass
class Person:
    name: str
    role: str  # "dev" or "qa"
    allocation: float = 1.0  # share of the person's day planned for this project
    vacation_days: int = 0  # vacation days with no known date
    vacation_dates: List[date] = field(default_factory=list)  # vacation days with a known date
    loans: List[Loan] = field(default_factory=list)
    # Optional availability window (a temporary hire). None = no limit on that side.
    # Outside the window the person gives 0, also after the release date (overtime).
    available_from: Optional[date] = None
    available_to: Optional[date] = None

    def available(self, day: date) -> bool:
        return ((self.available_from is None or day >= self.available_from)
                and (self.available_to is None or day <= self.available_to))


@dataclass
class Stream:
    """A part of a feature (for example server side, app).

    Days are per person: effort = people x days.
    """
    name: str
    dev_people: int = 1
    dev_days: float = 0.0
    qa_people: int = 1
    qa_days: float = 0.0

    @property
    def dev_effort(self) -> float:
        return self.dev_people * self.dev_days

    @property
    def qa_effort(self) -> float:
        return self.qa_people * self.qa_days


@dataclass
class Feature:
    name: str
    business_value: int  # 1..10, entered by the product manager
    streams: List[Stream] = field(default_factory=list)
    must_have: bool = False  # set by the product manager: always kept in the plan

    @property
    def dev_effort(self) -> float:
        return sum(s.dev_effort for s in self.streams)

    @property
    def qa_effort(self) -> float:
        return sum(s.qa_effort for s in self.streams)

    @property
    def total_effort(self) -> float:
        return self.dev_effort + self.qa_effort


@dataclass
class Scenario:
    project: str
    start: date
    end: date  # inclusive: the release date
    focus_factor: float
    people: List[Person] = field(default_factory=list)
    features: List[Feature] = field(default_factory=list)

    def feature(self, name: str) -> Optional[Feature]:
        for f in self.features:
            if f.name == name:
                return f
        return None


# ---------- JSON ----------

def _d(value) -> date:
    return value if isinstance(value, date) else date.fromisoformat(value)


def scenario_from_dict(data: dict) -> Scenario:
    people = [
        Person(
            name=p["name"],
            role=p["role"],
            allocation=float(p.get("allocation", 1.0)),
            vacation_days=int(p.get("vacation_days", 0)),
            vacation_dates=[_d(x) for x in p.get("vacation_dates", [])],
            loans=[
                Loan(project=l["project"], start=_d(l["start"]), end=_d(l["end"]), share=float(l["share"]))
                for l in p.get("loans", [])
            ],
            available_from=_d(p["available_from"]) if p.get("available_from") else None,
            available_to=_d(p["available_to"]) if p.get("available_to") else None,
        )
        for p in data.get("people", [])
    ]
    features = [
        Feature(
            name=f["name"],
            business_value=int(f["business_value"]),
            must_have=bool(f.get("must_have", False)),
            streams=[
                Stream(
                    name=s["name"],
                    dev_people=int(s.get("dev_people", 1)),
                    dev_days=float(s.get("dev_days", 0)),
                    qa_people=int(s.get("qa_people", 1)),
                    qa_days=float(s.get("qa_days", 0)),
                )
                for s in f.get("streams", [])
            ],
        )
        for f in data.get("features", [])
    ]
    return Scenario(
        project=data.get("project", "Release"),
        start=_d(data["start"]),
        end=_d(data["end"]),
        focus_factor=float(data.get("focus_factor", 0.8)),
        people=people,
        features=features,
    )


def scenario_to_dict(scenario: Scenario) -> dict:
    def conv(obj):
        if isinstance(obj, date):
            return obj.isoformat()
        if isinstance(obj, list):
            return [conv(x) for x in obj]
        if isinstance(obj, dict):
            return {k: conv(v) for k, v in obj.items()}
        return obj

    return conv(asdict(scenario))


def load_scenario(path: str) -> Scenario:
    with open(path, encoding="utf-8") as fh:
        return scenario_from_dict(json.load(fh))


def save_scenario(scenario: Scenario, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(scenario_to_dict(scenario), fh, ensure_ascii=False, indent=2)
