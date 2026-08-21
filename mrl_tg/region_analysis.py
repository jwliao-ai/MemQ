"""Evidence-based selection of fixed VPI routing regions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from mrl_tg.providers.base import BaseEmbedder


def analyze_regions(
    *,
    embedder: BaseEmbedder,
    queries: Sequence[str],
    task_ids: Sequence[Any],
    candidates: Iterable[int],
    output_dir: str | Path,
    seed: int = 42,
    examples_per_region: int = 3,
) -> Dict[str, Any]:
    if len(queries) != len(task_ids):
        raise ValueError("queries and task_ids must have equal length")
    if len(queries) < 3:
        raise ValueError("At least three tasks are required for region analysis")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    vectors = normalize(np.asarray(embedder.embed(list(queries)), dtype=np.float32))
    reports: List[Dict[str, Any]] = []
    fitted: Dict[int, tuple[KMeans, np.ndarray]] = {}

    for raw_k in candidates:
        k = int(raw_k)
        if k < 2 or k >= len(queries):
            continue
        model = KMeans(n_clusters=k, random_state=seed, n_init=10, max_iter=300)
        assignments = model.fit_predict(vectors)
        sizes = np.bincount(assignments, minlength=k)
        centers = normalize(model.cluster_centers_)
        examples: Dict[str, List[Dict[str, Any]]] = {}
        for region_id in range(k):
            member_indices = np.flatnonzero(assignments == region_id)
            ranked = sorted(
                member_indices.tolist(),
                key=lambda index: float(vectors[index] @ centers[region_id]),
                reverse=True,
            )[:examples_per_region]
            examples[str(region_id)] = [
                {
                    "task_id": task_ids[index],
                    "instruction": queries[index],
                    "centroid_similarity": float(vectors[index] @ centers[region_id]),
                }
                for index in ranked
            ]
        report = {
            "k": k,
            "silhouette_cosine": float(
                silhouette_score(vectors, assignments, metric="cosine")
            ),
            "region_sizes": sizes.tolist(),
            "min_region_size": int(sizes.min()),
            "max_region_size": int(sizes.max()),
            "imbalance_ratio": float(sizes.max() / max(1, sizes.min())),
            "centroid_examples": examples,
        }
        reports.append(report)
        fitted[k] = (model, assignments)

    if not reports:
        raise ValueError("No valid candidate region counts")
    eligible = [
        item for item in reports
        if item["min_region_size"] >= 5 and item["imbalance_ratio"] <= 4.0
    ]
    recommended = max(
        eligible or reports,
        key=lambda item: item["silhouette_cosine"],
    )
    recommended_k = int(recommended["k"])
    model, assignments = fitted[recommended_k]
    payload = {
        "task_count": len(queries),
        "embedding_dim": int(vectors.shape[1]),
        "candidates": reports,
        "selection_rule": (
            "highest cosine silhouette among candidates with min region size >= 5 "
            "and imbalance ratio <= 4; otherwise highest silhouette"
        ),
        "recommended_k": recommended_k,
    }
    (output_path / "region_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (output_path / "region_assignments.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for index, (task_id, query) in enumerate(zip(task_ids, queries)):
            region_id = int(assignments[index])
            handle.write(json.dumps({
                "task_id": task_id,
                "instruction": query,
                "region_id": region_id,
                "centroid_similarity": float(
                    vectors[index] @ normalize(model.cluster_centers_)[region_id]
                ),
            }, ensure_ascii=False) + "\n")
    return payload
