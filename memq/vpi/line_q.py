"""Deterministic projection helpers for line-list regional criteria."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, List, Mapping, Sequence, Tuple


_LINE_DECOR_RE = re.compile(
    r"^\s*(?:(?:\[BASE\]\s*)|(?:\d+\s*[.)]\s*))*\[*\s*",
    flags=re.IGNORECASE,
)


def normalize_line(raw: str) -> str:
    """Return the canonical representation of one rule line."""
    return " ".join(_LINE_DECOR_RE.sub("", str(raw)).split())


def parse_axis_lines(text: str) -> List[str]:
    """Parse text into ordered, exactly deduplicated canonical rule lines."""
    seen: set[str] = set()
    lines: List[str] = []
    for raw in str(text).splitlines():
        line = normalize_line(raw)
        if line and line not in seen:
            seen.add(line)
            lines.append(line)
    return lines


def render_axis_lines(
    lines: Sequence[str], *, protected: Sequence[str] = ()
) -> str:
    """Render canonical rules with stable display-only numbering."""
    protected_set = set(protected)
    rendered = []
    for index, raw in enumerate(lines, start=1):
        line = normalize_line(raw)
        if not line:
            continue
        marker = "[BASE] " if line in protected_set else ""
        rendered.append(f"{index}. {marker}{line}")
    return "\n".join(rendered)


@dataclass(frozen=True)
class LineStepVerdict:
    ok: bool
    reason: str = ""
    lines: Tuple[str, ...] = ()


def project_axis_lines(
    before: Sequence[str],
    candidate: Sequence[str],
    *,
    budget: int,
) -> LineStepVerdict:
    """Project a textual optimizer candidate into the Line-Q feasible set.

    The optimizer owns the complete axis list, including deletion of any prior
    or initial rule. Code only enforces normalization, exact deduplication, and
    the configured line budget.
    """
    after: List[str] = []
    seen: set[str] = set()
    for item in candidate:
        line = normalize_line(item)
        if line and line not in seen:
            seen.add(line)
            after.append(line)
    if len(after) > int(budget):
        return LineStepVerdict(False, "budget_exceeded")
    return LineStepVerdict(True, lines=tuple(after))


def validate_axis_replacements(
    payload: Mapping[str, Any], axes: Sequence[str]
) -> None:
    """Reject incomplete or lossy optimizer output before applying any axis."""
    if set(payload) != set(axes):
        raise ValueError("optimizer output must contain exactly the five axes")
    for axis in axes:
        value = payload[axis]
        if value is None:
            continue
        if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
            raise ValueError(f"optimizer axis {axis} must be null or a string array")
