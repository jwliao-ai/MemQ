#!/usr/bin/env python3
"""Audit local GDPval artifact inspection coverage without invoking an LLM."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from mrl_tg.gdpval_eval.artifacts import ArtifactInspector
from mrl_tg.gdpval_eval.dataset import load_tasks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--render-root", required=True)
    args = parser.parse_args()

    root = Path(args.dataset_root).resolve()
    inspector = ArtifactInspector(render_root=args.render_root)
    paths: dict[str, Path] = {}
    for task in load_tasks(root):
        for field in ("reference_files", "deliverable_files"):
            values = task[field]
            if hasattr(values, "tolist"):
                values = values.tolist()
            for relative in values:
                path = (root / str(relative)).resolve()
                paths[str(path)] = path

    methods: Counter[str] = Counter()
    extensions: Counter[str] = Counter()
    warning_types: Counter[str] = Counter()
    invalid: list[dict[str, object]] = []
    warning_files: list[dict[str, object]] = []
    for path in sorted(paths.values()):
        result = inspector.inspect_file(path)
        methods[str(result.get("inspection_method") or "failed")] += 1
        extensions[path.suffix.lower() or "<none>"] += 1
        if not result.get("valid"):
            invalid.append({"path": str(path), "warnings": result.get("warnings", [])})
        warnings = [str(item) for item in result.get("warnings", [])]
        if warnings:
            warning_files.append({"path": str(path), "warnings": warnings})
            for warning in warnings:
                warning_types[warning.split(":", 1)[0]] += 1

    report = {
        "dataset_root": str(root),
        "files": len(paths),
        "valid_files": len(paths) - len(invalid),
        "invalid_files": len(invalid),
        "inspection_methods": dict(sorted(methods.items())),
        "extensions": dict(sorted(extensions.items())),
        "warning_files": len(warning_files),
        "warning_types": dict(sorted(warning_types.items())),
        "invalid": invalid,
        "warnings": warning_files,
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "files": report["files"],
        "valid_files": report["valid_files"],
        "invalid_files": report["invalid_files"],
        "warning_files": report["warning_files"],
        "output": str(output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
