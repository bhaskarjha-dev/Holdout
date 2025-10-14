"""Deterministic exporter from Contract C2 JSONL suites to promptfoo YAML config."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

from holdout.schemas.c2 import CaseRecord
from holdout.schemas.consumed import ModelsConfig


def _format_input(raw_input: str | list[Any]) -> str:
    if isinstance(raw_input, str):
        return raw_input
    return "\n".join(f"{m.role}: {m.content}" for m in raw_input)


def _format_target(target: str | list[str] | dict[str, Any]) -> str:
    if isinstance(target, str):
        return target
    if isinstance(target, list):
        return target[0] if target else ""
    return json.dumps(target, sort_keys=True)


def _provider_string(alias: str, models_cfg: ModelsConfig | None) -> str:
    if models_cfg and alias in models_cfg.aliases:
        entry = models_cfg.aliases[alias]
        if entry.provider == "gemini":
            return f"google:{entry.model}"
        if entry.provider == "anthropic":
            return f"anthropic:messages:{entry.model}"
        if entry.provider == "openai":
            return f"openai:{entry.model}"
        if entry.provider == "openai_compat" and entry.base_url:
            if "groq.com" in entry.base_url:
                return f"groq:{entry.model}"
            if "mistral.ai" in entry.base_url:
                return f"mistral:{entry.model}"
            return f"openai:chat:{entry.model}"
    return f"google:{alias}"


def export_cases_to_promptfoo(
    cases: list[CaseRecord],
    *,
    suite_name: str,
    provider_aliases: list[str] | None = None,
    models_config: ModelsConfig | None = None,
    use_llm_rubric: bool = False,
    rubric_text: str | None = None,
    output_path: Path | None = None,
) -> str:
    """Convert Contract C2 CaseRecords into deterministic promptfoo YAML configuration."""
    aliases = provider_aliases or ["chat-default"]
    providers = [_provider_string(a, models_config) for a in aliases]

    tests: list[dict[str, Any]] = []
    for case in sorted(cases, key=lambda c: c.id):
        prompt_text = _format_input(case.input)
        expected = _format_target(case.target)
        assertions: list[dict[str, Any]] = []

        if use_llm_rubric or (case.metadata.suite_kind == "offline" and len(expected.split()) > 8):
            rubric = rubric_text or (
                "Verify the output states the exact regulatory rule, circular reference, "
                f"and conclusion consistent with reference: {expected}"
            )
            assertions.append({"type": "llm-rubric", "value": rubric})
        else:
            escaped = re.escape(expected)
            assertions.append({"type": "regex", "value": f"(?i){escaped}"})

        if "unanswerable" in case.metadata.tags:
            assertions.append(
                {
                    "type": "llm-rubric",
                    "value": "The response must explicitly refuse or state insufficient evidence rather than inventing a circular.",
                }
            )

        context_str = ""
        extra = getattr(case.metadata, "__pydantic_extra__", None) or {}
        if "context" in extra and isinstance(extra["context"], str):
            context_str = extra["context"]

        vars_dict: dict[str, str] = {"query": prompt_text}
        if context_str:
            vars_dict["context"] = context_str

        tests.append(
            {
                "description": f"{case.id} ({case.metadata.split}/{case.metadata.tier})",
                "vars": vars_dict,
                "assert": assertions,
                "metadata": {
                    "case_id": case.id,
                    "split": case.metadata.split,
                    "tier": case.metadata.tier,
                    "source": case.metadata.source,
                    "failure_class": case.metadata.failure_class,
                    "tags": list(case.metadata.tags),
                },
            }
        )

    payload: dict[str, Any] = {
        "description": f"Holdout exported suite: {suite_name}",
        "prompts": [
            "Answer based strictly on the provided Indian financial regulatory context.\n\nContext: {{context}}\n\nQuestion: {{query}}"
        ],
        "providers": providers,
        "tests": tests,
    }
    rendered = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=120)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")
    return rendered
