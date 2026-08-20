"""Public, deterministic reflection diagnostics for AutomationBench."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Iterable, Mapping
from urllib.parse import urlparse


PUBLIC_SCHEMA_VERSION = "automationbench_public_reflection_v2"
VERIFIER_SCHEMA_VERSION = "automationbench_verifier_reflection_v1"
_MUTATING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
_FORBIDDEN_KEYS = {
    "_assertion_results",
    "_end_state",
    "assertion",
    "assertions",
    "expected",
    "expected_value",
    "target_state",
}


def _plain_message(message: Any) -> dict[str, Any]:
    if hasattr(message, "model_dump"):
        return dict(message.model_dump(exclude_none=True))
    if isinstance(message, Mapping):
        return dict(message)
    return {"role": "unknown", "content": str(message)}


def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if not isinstance(value, str):
        return {}
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def _tool_call(call: Any) -> dict[str, Any]:
    raw = _json_object(call) if isinstance(call, str) else _plain_message(call)
    function = raw.get("function")
    if isinstance(function, Mapping):
        name = function.get("name")
        arguments = function.get("arguments")
    else:
        name = raw.get("name")
        arguments = raw.get("arguments")
    return {
        "id": str(raw.get("id") or ""),
        "name": str(name or "unknown"),
        "arguments": _json_object(arguments),
    }


def _tool_calls(messages: Iterable[Any]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for message in messages:
        plain = _plain_message(message)
        for call in plain.get("tool_calls") or []:
            calls.append(_tool_call(call))
    return calls


def _tool_results(messages: Iterable[Any]) -> dict[str, str]:
    results: dict[str, str] = {}
    for message in messages:
        plain = _plain_message(message)
        if plain.get("role") != "tool":
            continue
        call_id = str(plain.get("tool_call_id") or "")
        if call_id:
            results[call_id] = str(plain.get("content") or "")
    return results


def _api_request(call: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    name = str(call.get("name") or "unknown")
    arguments = dict(call.get("arguments") or {})
    method = str(arguments.get("method") or "CALL").upper()
    url = str(arguments.get("url") or "")
    if name != "api_fetch":
        method = "CALL"
    body = _json_object(arguments.get("body"))
    return name, method, url, body


def _service(name: str, url: str) -> str:
    host = urlparse(url).netloc.lower()
    path = urlparse(url).path.lower()
    known = {
        "gmail": ("gmail",),
        "slack": ("slack",),
        "sheets": ("sheets", "spreadsheets"),
        "hubspot": ("hubspot",),
        "hiver": ("hiver",),
        "helpscout": ("helpscout",),
        "mailchimp": ("mailchimp",),
    }
    haystack = " ".join((name.lower(), host, path))
    for service, tokens in known.items():
        if any(token in haystack for token in tokens):
            return service
    return name.split(".", 1)[0].split("_", 1)[0] or "unknown"


def _response_failed(content: str) -> bool:
    parsed = _json_object(content)
    if parsed:
        status = parsed.get("status") or parsed.get("status_code")
        try:
            if status is not None and int(status) >= 400:
                return True
        except (TypeError, ValueError):
            pass
        if parsed.get("ok") is False or parsed.get("success") is False:
            return True
        if any(key in parsed for key in ("error", "errors", "exception")):
            return True
    text = content.lower()
    return any(
        token in text
        for token in (
            "not found",
            "unavailable",
            "not connected",
            "invalid argument",
            "invalid field",
            "validation failed",
            "permission denied",
            "unauthorized",
            "forbidden",
            "timed out",
            "timeout",
        )
    )


def _error_category(content: str) -> str:
    text = content.lower()
    if "not connected" in text or "unavailable" in text:
        return "unavailable_service"
    if "not found" in text or "does not exist" in text:
        return "resource_not_found"
    if "invalid" in text or "validation" in text:
        return "invalid_arguments"
    if "permission" in text or "unauthorized" in text or "forbidden" in text:
        return "permission_denied"
    if "timeout" in text or "timed out" in text:
        return "timeout"
    return "tool_error"


def _short_example(content: str, limit: int = 180) -> str:
    compact = re.sub(r"\s+", " ", str(content)).strip()
    return compact[:limit]


def _steps(output: Mapping[str, Any], completion: list[Any]) -> int:
    perf = output.get("_perf") or {}
    if isinstance(perf, Mapping):
        value = perf.get("model_calls")
        if isinstance(value, (int, float)):
            return int(value)
    return sum(
        _plain_message(message).get("role") == "assistant"
        for message in completion
    )


def _gmail_mutation_counters(
    *, url: str, body: Mapping[str, Any], succeeded: bool
) -> Counter[str]:
    counters: Counter[str] = Counter()
    if not succeeded:
        return counters
    path = urlparse(url).path.lower()
    host = urlparse(url).netloc.lower()
    if (
        "/gmail/" not in path
        and "gmailapis.com" not in url.lower()
        and "gmail" not in host
    ):
        return counters
    if path.endswith("/send"):
        counters["emails_sent_successfully"] += 1
    if path.endswith("/labels"):
        counters["labels_created"] += 1
    if "/messages/" in path and path.endswith("/modify"):
        removed = {str(value).upper() for value in body.get("removeLabelIds") or []}
        added = list(body.get("addLabelIds") or [])
        if "UNREAD" in removed:
            counters["gmail_messages_marked_read"] += 1
        if added:
            counters["labels_applied"] += 1
    return counters


def validate_public_diagnostics(diagnostics: Mapping[str, Any]) -> None:
    """Reject accidental verifier/oracle fields before prompt rendering."""

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                normalized = str(key).strip().lower()
                if normalized in _FORBIDDEN_KEYS or "assertion" in normalized:
                    raise ValueError(
                        f"public reflection diagnostics contain oracle key: {key}"
                    )
                visit(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child)

    visit(diagnostics)


def validate_reflection_diagnostics(diagnostics: Mapping[str, Any]) -> None:
    """Validate either public-only or explicitly verifier-backed diagnostics."""
    assertions = diagnostics.get("benchmark_assertions")
    if assertions is None:
        validate_public_diagnostics(diagnostics)
        return
    if not isinstance(assertions, list):
        raise ValueError("benchmark_assertions must be a list")
    for index, assertion in enumerate(assertions):
        if not isinstance(assertion, Mapping):
            raise ValueError(f"benchmark_assertions[{index}] must be an object")
        unexpected = set(assertion) - {"type", "passed", "excluded", "params"}
        if unexpected:
            raise ValueError(
                f"benchmark_assertions[{index}] has unsupported keys: "
                + ", ".join(sorted(str(key) for key in unexpected))
            )
        if not isinstance(assertion.get("params", {}), Mapping):
            raise ValueError(f"benchmark_assertions[{index}].params must be an object")
    public_part = dict(diagnostics)
    public_part.pop("benchmark_assertions", None)
    validate_public_diagnostics(public_part)


def _benchmark_assertion_feedback(output: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Copy deterministic verifier results without exposing the final world state."""
    feedback: list[dict[str, Any]] = []
    for raw in output.get("_assertion_results") or []:
        if not isinstance(raw, Mapping):
            continue
        feedback.append(
            {
                "type": str(raw.get("type") or "unknown"),
                "passed": bool(raw.get("passed")),
                "excluded": bool(raw.get("excluded")),
                "params": dict(raw.get("params") or {}),
            }
        )
    return feedback


def build_reflection_diagnostics(
    *,
    output: Mapping[str, Any],
    max_steps: int,
    include_benchmark_assertions: bool = False,
) -> dict[str, Any]:
    """Build deterministic execution feedback, optionally with verifier assertions."""
    completion = list(output.get("completion") or [])
    calls = _tool_calls(completion)
    results = _tool_results(completion)
    methods: Counter[str] = Counter()
    services: Counter[str] = Counter()
    mutation_methods: Counter[str] = Counter()
    domain_mutations: Counter[str] = Counter()
    error_counts: Counter[str] = Counter()
    error_examples: dict[str, str] = {}
    attempted = succeeded = failed = 0
    mutation_attempted = mutation_succeeded = mutation_failed = 0

    for call in calls:
        name, method, url, body = _api_request(call)
        service = _service(name, url)
        methods[method] += 1
        services[service] += 1
        attempted += 1
        response = results.get(str(call.get("id") or ""))
        call_failed = response is None or _response_failed(response)
        if call_failed:
            failed += 1
            if response is not None:
                category = _error_category(response)
                error_counts[category] += 1
                error_examples.setdefault(category, _short_example(response))
        else:
            succeeded += 1
        if method in _MUTATING_METHODS:
            mutation_methods[method] += 1
            mutation_attempted += 1
            if call_failed:
                mutation_failed += 1
            else:
                mutation_succeeded += 1
            domain_mutations.update(
                _gmail_mutation_counters(
                    url=url,
                    body=body,
                    succeeded=not call_failed,
                )
            )

    metrics = output.get("metrics") or {}
    exact_success = bool(
        isinstance(metrics, Mapping)
        and float(metrics.get("task_completed_correctly", 0.0) or 0.0) == 1.0
    )
    partial_credit = max(0.0, min(1.0, float(output.get("reward", 0.0) or 0.0)))
    step_count = _steps(output, completion)
    step_budget_remaining = (
        max(0.0, min(1.0, 1.0 - step_count / int(max_steps)))
        if int(max_steps) > 0
        else 0.0
    )
    diagnostics: dict[str, Any] = {
        "schema_version": (
            VERIFIER_SCHEMA_VERSION
            if include_benchmark_assertions
            else PUBLIC_SCHEMA_VERSION
        ),
        "evidence_scope": (
            "public_trajectory_aggregate_reward_and_benchmark_assertions"
            if include_benchmark_assertions
            else "public_trajectory_and_aggregate_reward_only"
        ),
        "exact_success": exact_success,
        "partial_credit": partial_credit,
        "steps": step_count,
        "max_steps": int(max_steps),
        "step_limit_hit": step_count >= int(max_steps),
        # Fewer steps are useful only after the task is exactly correct. This
        # mask prevents the degenerate zero-action policy from earning an
        # efficiency signal.
        "success_conditioned_step_efficiency": (
            step_budget_remaining if exact_success else None
        ),
        "aborted": bool(output.get("_memq_aborted")),
        "tool_error_summary": [
            {
                "category": category,
                "count": int(error_counts[category]),
                "example": error_examples.get(category, ""),
            }
            for category in sorted(error_counts)
        ],
        "action_summary": {
            "attempted": attempted,
            "succeeded": succeeded,
            "failed": failed,
            "methods": dict(sorted(methods.items())),
            "services": dict(sorted(services.items())),
        },
        "mutation_summary": {
            "attempted": mutation_attempted,
            "succeeded": mutation_succeeded,
            "failed": mutation_failed,
            "methods": dict(sorted(mutation_methods.items())),
            **dict(sorted(domain_mutations.items())),
        },
    }
    if include_benchmark_assertions:
        diagnostics["benchmark_assertions"] = _benchmark_assertion_feedback(output)
    validate_reflection_diagnostics(diagnostics)
    return diagnostics


def render_reflection_diagnostics(diagnostics: Mapping[str, Any]) -> str:
    validate_reflection_diagnostics(diagnostics)
    return json.dumps(dict(diagnostics), ensure_ascii=False, indent=2)
