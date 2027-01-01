"""Fill {key} markers with facts, and reject model text that writes its own numbers."""
from __future__ import annotations

import re
from typing import Dict, Iterable

MARKER = re.compile(r"\{([a-z0-9_.]+)\}")
DIGIT = re.compile(r"\d")


class RenderError(ValueError):
    pass


def render(template: str, facts: Dict[str, str], allowed_names: Iterable[str] = ()) -> str:
    """Return the text with markers replaced. Raise RenderError if the model
    used an unknown marker or wrote any digit outside a marker."""
    unknown = [k for k in MARKER.findall(template) if k not in facts]
    if unknown:
        raise RenderError(f"unknown fields: {unknown}")
    bare = MARKER.sub("", template)
    for name in sorted(allowed_names, key=len, reverse=True):
        if name:
            bare = bare.replace(name, "")
    if DIGIT.search(bare):
        raise RenderError("the model wrote a number itself")
    return MARKER.sub(lambda m: facts[m.group(1)], template)


def template_summary(facts: Dict[str, str]) -> str:
    """Text used when there is no LLM or its answer was rejected."""
    def cap(text: str) -> str:
        return text[:1].upper() + text[1:]

    head = [
        f"**{facts['project']}**, release date {facts['release_date']}.",
        f"The period has {facts['working_days']}.",
    ]
    if "no_estimates" in facts:
        # No estimate at all: a surplus or "on time" line would be misleading.
        return "\n".join(head + [
            f"- **{facts['no_estimates']}.**",
            f"- {cap(facts['dev_capacity'])}, {facts['qa_capacity']}.",
            "- The decision belongs to the product manager, after effort estimates are entered.",
        ])
    if "missing_estimates" in facts:
        head.append(f"- **{facts['missing_estimates']}.**")
    lines = head + [
        f"- {cap(facts['dev_capacity'])} vs. {facts['dev_effort']}: {facts['dev_balance']}.",
        f"- {cap(facts['qa_capacity'])} vs. {facts['qa_effort']}: {facts['qa_balance']}.",
        f"- {facts['bottleneck']}.",
        f"- {facts['schedule']}.",
        f"- {facts['work_order']}.",
    ]
    # A late plan is never presented as the solution: it appears only with its caveat.
    if "late_reference" in facts:
        lines.append(f"- {facts['late_reference']}.")
    if "plan_1" in facts:
        lines.append(f"- Best option that finishes on time: {facts['plan_1']}.")
    if "blocked" in facts:
        lines.append(f"- {facts['blocked']}")
    if "search_limited" in facts:
        lines.append(f"- {facts['search_limited']}.")
    lines.append("- The decision to defer features, add people or move the release date belongs to the "
                 "product manager.")
    return "\n".join(lines)
