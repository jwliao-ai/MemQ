#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from memq.healthbench import load_healthbench, serialize_conversation
from memq.providers.embedding import OpenAIEmbedder
from memq.vpi.router import FixedRegionRouter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--model", default="qwen3-embedding-8b")
    args = parser.parse_args()
    rows = load_healthbench(args.data)
    queries = [serialize_conversation(row["prompt"]) for row in rows]
    embedder = OpenAIEmbedder(
        api_key="muxi-local",
        base_url=args.base_url,
        model=args.model,
        provider="openai",
    )
    router = FixedRegionRouter.fit(
        embedder, queries, n_regions=200, iterations=300, seed=42
    )
    sizes = Counter(router.training_assignments)
    if len(sizes) != 200 or min(sizes.values()) < 1:
        raise RuntimeError(f"Expected 200 non-empty regions, got {dict(sizes)}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row, query, region_id, similarity in zip(
            rows,
            queries,
            router.training_assignments,
            router.training_similarities,
            strict=True,
        ):
            handle.write(json.dumps({
                "task_id": str(row["prompt_id"]),
                "instruction": query,
                "region_id": int(region_id),
                "centroid_similarity": float(similarity),
            }, ensure_ascii=False) + "\n")
    print(json.dumps({
        "task_count": len(rows),
        "region_count": len(sizes),
        "min_region_size": min(sizes.values()),
        "max_region_size": max(sizes.values()),
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
