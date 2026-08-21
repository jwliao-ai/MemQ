#!/usr/bin/env python3
"""Validate an official GDPval snapshot before model sampling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mrl_tg.gdpval_eval.dataset import validate_dataset, write_routing_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--routing-manifest", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    report = validate_dataset(args.dataset_root)
    manifest = write_routing_manifest(args.dataset_root, args.routing_manifest)
    report["routing_manifest"] = str(manifest)
    report_path = Path(args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
