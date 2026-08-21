from __future__ import annotations

import unittest
from types import SimpleNamespace

from mrl_tg.service.memory_service import MemoryService
from mrl_tg.service.memory_store import MemoryStore


class FixedEmbedder:
    def __init__(self, vectors):
        self.vectors = vectors

    def embed(self, texts):
        return [self.vectors[text] for text in texts]


class RegionConstrainedRetrievalTest(unittest.TestCase):
    def test_region_history_backfill_excludes_exact_task_history(self):
        vectors = {
            "current": [1.0, 0.0],
            "other task": [0.8, 0.2],
        }
        service = object.__new__(MemoryService)
        service._store = MemoryStore(vector_dim=2)
        service.query_embeddings = {"other task": vectors["other task"]}
        service.embedding_provider = FixedEmbedder(vectors)
        for memory_id, task_id, source_query, epoch in (
            ("exact-old", "current-id", "current", 1),
            ("other-old", "other-id", "other task", 1),
            ("other-newer", "other-id", "other task", 2),
        ):
            service._store.add(
                memory_id,
                vectors[source_query],
                {
                    "id": memory_id,
                    "memory": memory_id,
                    "metadata": {
                        "task_id": task_id,
                        "vpi_source_query": source_query,
                        "vpi_region_id": 7,
                        "vpi_created_epoch": epoch,
                        "full_content": memory_id,
                    },
                },
            )
        result = service.retrieve_region_history_candidates(
            "current",
            region_id=7,
            k=2,
            exclude_task_id="current-id",
        )
        self.assertEqual(
            [item["memory_id"] for item in result],
            ["other-newer", "other-old"],
        )

    def test_filter_scans_past_nearer_other_region_memories(self):
        vectors = {
            "current": [1.0, 0.0],
            "other": [0.999, 0.001],
            "same-one": [0.90, 0.10],
            "same-two": [0.80, 0.20],
        }
        service = object.__new__(MemoryService)
        service._store = MemoryStore(vector_dim=2)
        service.dict_memory = {
            "other": ["other-memory"],
            "same-one": ["same-memory-1"],
            "same-two": ["same-memory-2"],
        }
        service.query_embeddings = {
            key: vectors[key] for key in service.dict_memory
        }
        service.embedding_provider = FixedEmbedder(vectors)
        service.rl_config = SimpleNamespace(
            q_init_pos=0.0,
            recency_boost=0.0,
            q_floor=None,
            q_min_threshold=None,
            topk=2,
            epsilon=0.0,
        )
        service.weight_sim = 1.0
        service.weight_q = 0.0
        service._q_max = 0.0
        service.dedup_by_task_id = False
        service._mem2skill_config = None
        service._normalize_sim_score = lambda value: value
        service._normalize_q_score = lambda value: value

        for memory_id, query, region_id in (
            ("other-memory", "other", 2),
            ("same-memory-1", "same-one", 1),
            ("same-memory-2", "same-two", 1),
        ):
            service._store.add(
                memory_id,
                vectors[query],
                {
                    "id": memory_id,
                    "memory": query,
                    "metadata": {
                        "full_content": query,
                        "vpi_region_id": region_id,
                        "q_value": 0.0,
                    },
                },
            )

        result, _ = service.retrieve_query(
            "current",
            k=2,
            metadata_filter={"vpi_region_id": 1},
        )

        self.assertEqual(result["actions"], ["same-memory-1", "same-memory-2"])
        self.assertTrue(all(
            item["metadata"]["vpi_region_id"] == 1
            for item in result["selected"]
        ))


if __name__ == "__main__":
    unittest.main()
