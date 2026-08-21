"""Fixed offline embedding router for regional TextGrad critics."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

from mrl_tg.providers.base import BaseEmbedder


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


class FixedRegionRouter:
    def __init__(
        self,
        embedder: BaseEmbedder,
        centroids: Dict[int, List[float]],
        *,
        training_assignments: Optional[List[int]] = None,
        training_similarities: Optional[List[float]] = None,
    ) -> None:
        if not centroids:
            raise ValueError("At least one VPI region is required")
        self.embedder = embedder
        self.centroids = centroids
        self.training_assignments = training_assignments or []
        self.training_similarities = training_similarities or []

    def route(self, text: str) -> int:
        return self.route_embedding(self.embedder.embed_single(text))

    def route_embedding(self, embedding: Sequence[float]) -> int:
        return max(
            self.centroids,
            key=lambda region_id: cosine_similarity(
                embedding,
                self.centroids[region_id],
            ),
        )

    @classmethod
    def fit(
        cls,
        embedder: BaseEmbedder,
        queries: Sequence[str],
        *,
        n_regions: int,
        iterations: int = 50,
        seed: int = 42,
    ) -> "FixedRegionRouter":
        if not queries:
            raise ValueError("Cannot fit VPI router without queries")
        vectors = normalize(
            np.asarray(embedder.embed(list(queries)), dtype=np.float32)
        )
        n_regions = max(1, min(int(n_regions), len(vectors)))
        model = KMeans(
            n_clusters=n_regions,
            random_state=seed,
            n_init=10,
            max_iter=int(iterations),
        )
        assignments_array = model.fit_predict(vectors)
        centroids_array = normalize(model.cluster_centers_)
        assignments = [int(value) for value in assignments_array]
        similarities = [
            float(vectors[index] @ centroids_array[region_id])
            for index, region_id in enumerate(assignments)
        ]

        return cls(
            embedder,
            {
                region_id: centroids_array[region_id].tolist()
                for region_id in range(n_regions)
            },
            training_assignments=assignments,
            training_similarities=similarities,
        )
