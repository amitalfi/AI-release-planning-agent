"""Priority score.

The product manager enters the business value (1-10) and the effort.
The system computes:  score = business value / (dev days + QA days) x 100
= business-value points per 100 person-days. A feature with no effort
estimate gets no score and is not ranked (it is flagged instead).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .models import Feature

SCORE_SCALE = 100  # 0.267 -> 26.7 points per 100 person-days


@dataclass
class FeaturePriority:
    name: str
    business_value: int
    dev_effort: float
    qa_effort: float
    total_effort: float
    score: Optional[float]  # None when the effort is missing
    formula: str  # the calculation, shown next to the score
    bottleneck_score: Optional[float]  # value per 100 days of the bottleneck team
    must_have: bool
    rank: Optional[int] = None
    tier: Optional[str] = None


def _fmt(x: float) -> str:
    return f"{x:g}" if float(x).is_integer() else f"{x:.1f}"


def score_feature(feature: Feature, bottleneck: Optional[str] = None) -> FeaturePriority:
    dev, qa, total = feature.dev_effort, feature.qa_effort, feature.total_effort
    if total <= 0:
        score, formula = None, "no effort estimate - not ranked"
    else:
        per_day = feature.business_value / total
        score = per_day * SCORE_SCALE
        formula = (f"{feature.business_value} ÷ ({_fmt(dev)} + {_fmt(qa)}) = {per_day:.3f} per person-day "
                   f"= {score:.1f} per {SCORE_SCALE} person-days")
    bn_effort = {"dev": dev, "qa": qa}.get(bottleneck or "", 0)
    bn_score = feature.business_value / bn_effort * SCORE_SCALE if bn_effort > 0 else None
    return FeaturePriority(
        name=feature.name, business_value=feature.business_value, dev_effort=dev, qa_effort=qa,
        total_effort=total, score=score, formula=formula, bottleneck_score=bn_score,
        must_have=feature.must_have,
    )


ENTERED_BY = {
    "business_value": "product manager",
    "dev": "development team lead (people × days per stream)",
    "qa": "QA lead (testers × days per stream)",
    "score": "calculated by the system",
    "decision": "product manager (the system ranks and proposes; it does not decide)",
}


DEFAULT_DECISION = ("Not recorded in this tool: the product manager decides whether to keep or defer it. "
                    "It is currently in this release's scope.")


def explain_score(feature: Feature, decision: Optional[str] = None) -> List[dict]:
    """Every step of the score, with who enters or decides it. Shown on screen.

    `decision` is a description of the current status and the system's recommendation
    (agent.facts.decision_text); no decision is ever stored or invented here.
    """
    def effort_steps(kind: str) -> str:
        parts = [f"{s.name}: {s.dev_people if kind == 'dev' else s.qa_people} × "
                 f"{_fmt(s.dev_days if kind == 'dev' else s.qa_days)}" for s in feature.streams]
        total = feature.dev_effort if kind == "dev" else feature.qa_effort
        return (" + ".join(parts) or "no streams") + f" = {_fmt(total)} person-days"

    rows = [
        {"Step": "Business value (1-10)", "Calculation": str(feature.business_value),
         "Who": ENTERED_BY["business_value"]},
        {"Step": "Development effort", "Calculation": effort_steps("dev"), "Who": ENTERED_BY["dev"]},
        {"Step": "QA effort", "Calculation": effort_steps("qa"), "Who": ENTERED_BY["qa"]},
    ]
    p = score_feature(feature)
    rows.append({"Step": "Priority score", "Calculation": p.formula, "Who": ENTERED_BY["score"]})
    rows.append({"Step": "Decision (keep / defer)", "Calculation": decision or DEFAULT_DECISION,
                 "Who": ENTERED_BY["decision"]})
    return rows


def rank_features(features: List[Feature], bottleneck: Optional[str] = None) -> List[FeaturePriority]:
    """Must-have first, then by score (high to low). Unscored features last, unranked."""
    scored = [score_feature(f, bottleneck) for f in features]
    ranked = sorted(
        [p for p in scored if p.score is not None],
        key=lambda p: (not p.must_have, -p.score, p.total_effort, p.name),
    )
    n = len(ranked)
    high_cut, med_cut = max(1, round(n * 0.3)), max(1, round(n * 0.7))
    for i, p in enumerate(ranked, start=1):
        p.rank = i
        p.tier = "High" if i <= high_cut else "Medium" if i <= med_cut else "Low"
    return ranked + [p for p in scored if p.score is None]
