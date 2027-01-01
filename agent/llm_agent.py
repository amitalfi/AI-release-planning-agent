"""Executive summary and what-if answers with Claude.

The model gets fixed fields from the engine and answers with {markers} only;
render() fills them in code and rejects any number the model wrote itself.
Without an API key, or when an answer is rejected, the app uses a template.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import List, Optional

from engine.analysis import analyze
from engine.capacity import OverAllocationError
from engine.models import Scenario

from . import prompts
from .facts import build_facts, names_in
from .render import RenderError, render, template_summary
from .tools import TOOL_SPECS, TOOLS, ToolError

DEFAULT_MODEL = "claude-opus-5-5"
MAX_TOOL_ROUNDS = 6


def model_name() -> str:
    return os.environ.get("CLAUDE_MODEL", DEFAULT_MODEL)


def get_client(api_key: Optional[str] = None):
    """Anthropic client, or None when no key is configured (the app then uses templates)."""
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    import anthropic
    return anthropic.Anthropic(api_key=key)


def _fields_list(facts: dict, prefix: str = "") -> str:
    return "\n".join(f"{{{prefix}{k}}} -> {v}" for k, v in facts.items())


def _create(client, **kwargs):
    """One Messages call; on a refusal the API falls back to another model by itself."""
    try:
        return client.beta.messages.create(
            model=model_name(), max_tokens=4000, output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
    except TypeError:  # older SDK without the fallbacks parameter
        return client.messages.create(model=model_name(), max_tokens=4000,
                                      output_config={"effort": "low"}, **kwargs)


def _text(response) -> str:
    return "".join(b.text for b in response.content if b.type == "text").strip()


@dataclass
class AgentAnswer:
    text: str
    source: str  # "llm", "template" or "error"
    note: str = ""
    whatif_scenario: Optional[Scenario] = None
    tool_calls: List[dict] = field(default_factory=list)


def executive_summary(analysis, client=None) -> AgentAnswer:
    facts = build_facts(analysis)
    if client is None:
        return AgentAnswer(template_summary(facts), "template", "no API key: template text")
    try:
        resp = _create(client, system=prompts.SYSTEM, messages=[
            {"role": "user", "content": prompts.SUMMARY_TASK.format(fields=_fields_list(facts))}])
        if resp.stop_reason == "refusal":
            raise RenderError("model declined")
        return AgentAnswer(render(_text(resp), facts, names_in(analysis)), "llm")
    except Exception as exc:  # any failure -> safe template, never a made-up number
        return AgentAnswer(template_summary(facts), "template", f"LLM answer not used: {exc}")


def run_tool(scenario: Scenario, name: str, args: dict):
    """Apply one what-if tool and recompute. Returns (new scenario, facts) or raises."""
    if name not in TOOLS:
        raise ToolError(f"unknown tool {name}")
    new = TOOLS[name](scenario, **args)
    result = analyze(new)  # raises OverAllocationError above 100%
    return new, result, build_facts(result)


def ask_what_if(question: str, scenario: Scenario, base_analysis, client) -> AgentAnswer:
    if client is None:
        return AgentAnswer("Free-text questions need an API key. Use the \"Test changes to your release plan\" "
                           "form in the Analysis tab instead.", "error")
    base = build_facts(base_analysis)
    facts = {f"base.{k}": v for k, v in base.items()}
    current, current_analysis = scenario, base_analysis
    calls: List[dict] = []
    task = prompts.WHAT_IF_TASK.format(
        question=question,
        features=[f.name for f in scenario.features],
        people=[f"{p.name} ({p.role})" for p in scenario.people],
        start=scenario.start.isoformat(), end=scenario.end.isoformat(),
        fields=_fields_list(base, "base."),
    )
    messages = [{"role": "user", "content": task}]
    try:
        for _ in range(MAX_TOOL_ROUNDS):
            resp = _create(client, system=prompts.SYSTEM, tools=TOOL_SPECS, messages=messages)
            if resp.stop_reason == "refusal":
                return AgentAnswer("The model did not answer this question.", "error")
            if resp.stop_reason != "tool_use":
                break
            messages.append({"role": "assistant", "content": resp.content})
            results = []
            for block in resp.content:
                if block.type != "tool_use":
                    continue
                try:
                    current, current_analysis, new_facts = run_tool(current, block.name, dict(block.input))
                    calls.append({"tool": block.name, "input": dict(block.input), "ok": True})
                    content, is_error = json.dumps(
                        {f"whatif.{k}": v for k, v in new_facts.items()}, ensure_ascii=False), False
                except (ToolError, OverAllocationError, ValueError, TypeError) as exc:
                    calls.append({"tool": block.name, "input": dict(block.input), "ok": False, "error": str(exc)})
                    content, is_error = f"Rejected: {exc}", True
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": content, "is_error": is_error})
            messages.append({"role": "user", "content": results})
        else:
            return AgentAnswer("The question needed too many changes. Try a more focused question.", "error",
                               tool_calls=calls)

        if current is not scenario:
            facts.update({f"whatif.{k}": v for k, v in build_facts(current_analysis).items()})
        allowed = names_in(base_analysis) + names_in(current_analysis) + [c["input"].get("name", "") for c in calls]
        text = render(_text(resp), facts, allowed)
        return AgentAnswer(text, "llm", whatif_scenario=current if current is not scenario else None,
                           tool_calls=calls)
    except RenderError as exc:
        return AgentAnswer("The model's answer was rejected because it wrote numbers itself. "
                           "The calculated results are shown below.",
                           "error", str(exc), whatif_scenario=current if current is not scenario else None,
                           tool_calls=calls)
    except Exception as exc:
        return AgentAnswer("Could not get an answer from the model.", "error", str(exc), tool_calls=calls)
