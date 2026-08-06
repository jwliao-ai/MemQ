from __future__ import annotations

import unittest
from types import SimpleNamespace

from memq.service.memory_service import MemoryService


class _FakeStore:
    def __init__(self, q_values: dict[str, float] | None = None):
        self.q_values = q_values or {}

    def get(self, memory_id: str):
        if memory_id not in self.q_values:
            return None
        return {
            "id": memory_id,
            "memory": memory_id,
            "metadata": {"q_value": self.q_values[memory_id]},
        }

    def __len__(self) -> int:
        return len(self.q_values)


def _service(
    dag: dict[str, list[str]],
    *,
    decay: float = 0.5,
    max_depth: int = 7,
    normalize_dq: bool = False,
) -> MemoryService:
    service = MemoryService.__new__(MemoryService)
    service.rl_config = SimpleNamespace(
        alpha=1.0,
        alpha_min=0.0,
        alpha_schedule="constant",
        gamma=decay,
        lambd=1.0,
        structural_max_depth=max_depth,
        normalize_dq=normalize_dq,
        q_init_pos=0.0,
        q_floor=None,
        q_ceiling=None,
    )
    service._current_epoch = 0
    service._total_epochs = 1
    service._memid_pair = dag
    service._accumulated_dq = {}
    service._accumulated_dq_count = {}
    service.enable_value_driven = True
    service._store = _FakeStore()
    return service


class ProvenancePathCreditTest(unittest.TestCase):
    def test_bellman_without_rl_config_has_stable_return_shape(self):
        service = MemoryService.__new__(MemoryService)
        service.rl_config = None

        self.assertEqual(
            service.compute_bellman_td_and_accumulate([], {}),
            (0.0, 0.0, 0),
        )

    def test_diamond_sums_both_paths(self):
        service = _service(
            {
                "root": ["A", "B"],
                "A": ["X"],
                "B": ["X"],
            },
            decay=0.5,
        )

        service._accumulate_structural([1.0], [["root"]])

        self.assertAlmostEqual(service._accumulated_dq["X"], 2 * 0.5**2)
        self.assertEqual(service._accumulated_dq_count["X"], 1)

    def test_paths_of_different_lengths_are_both_counted(self):
        service = _service(
            {
                "root": ["A", "B"],
                "A": ["X"],
                "B": ["C"],
                "C": ["X"],
            },
            decay=0.5,
        )

        service._accumulate_structural([1.0], [["root"]])

        self.assertAlmostEqual(
            service._accumulated_dq["X"],
            0.5**2 + 0.5**3,
        )
        self.assertEqual(service._accumulated_dq_count["X"], 1)

    def test_different_retrieved_roots_accumulate_separately(self):
        service = _service(
            {
                "root_a": ["X"],
                "root_b": ["X"],
            },
            decay=0.5,
        )

        service._accumulate_structural([1.0], [["root_a", "root_b"]])

        self.assertAlmostEqual(service._accumulated_dq["X"], 2 * 0.5)
        self.assertEqual(service._accumulated_dq_count["X"], 2)

    def test_max_depth_truncates_longer_paths(self):
        service = _service(
            {
                "root": ["A"],
                "A": ["B"],
                "B": ["C"],
            },
            decay=0.5,
            max_depth=2,
        )

        service._accumulate_structural([1.0], [["root"]])

        self.assertAlmostEqual(service._accumulated_dq["B"], 0.5**2)
        self.assertNotIn("C", service._accumulated_dq)

    def test_duplicate_parent_ids_do_not_create_parallel_paths(self):
        service = _service(
            {
                "root": ["A", "A"],
                "A": ["X", "X"],
            },
            decay=0.5,
        )

        service._accumulate_structural([1.0], [["root"]])

        self.assertAlmostEqual(service._accumulated_dq["A"], 0.5)
        self.assertAlmostEqual(service._accumulated_dq["X"], 0.5**2)

    def test_normalize_dq_preserves_all_path_multiplicity(self):
        service = _service(
            {
                "root": ["A", "B"],
                "A": ["X"],
                "B": ["X"],
            },
            decay=0.5,
            normalize_dq=True,
        )
        service._update_memory_item_memq = (
            lambda mem_id, increment: (mem_id, increment)
        )

        service._accumulate_structural([1.0], [["root"]])
        results = service.flush_memq_updates()

        self.assertAlmostEqual(results["X"], 2 * 0.5**2)

    def test_cycle_is_bounded_by_max_depth(self):
        service = _service(
            {
                "root": ["A"],
                "A": ["root"],
            },
            decay=0.5,
            max_depth=3,
        )

        service._accumulate_structural([1.0], [["root"]])

        self.assertAlmostEqual(service._accumulated_dq["root"], 1.0 + 0.5**2)
        self.assertAlmostEqual(service._accumulated_dq["A"], 0.5 + 0.5**3)
        self.assertEqual(service._accumulated_dq_count["root"], 1)
        self.assertEqual(service._accumulated_dq_count["A"], 1)

    def test_bellman_entry_point_uses_every_path_credit(self):
        service = _service(
            {
                "parent": ["A", "B"],
                "A": ["X"],
                "B": ["X"],
            },
            decay=0.5,
        )
        service._store = _FakeStore({"parent": 0.0, "child": 0.0})

        sum_td, sum_td_sq, td_count = service.compute_bellman_td_and_accumulate(
            [
                {
                    "reward": 1.0,
                    "retrieved_ids": ["parent"],
                    "new_mem_id": "child",
                }
            ],
            service._memid_pair,
        )

        self.assertAlmostEqual(sum_td, 1.0)
        self.assertAlmostEqual(sum_td_sq, 1.0)
        self.assertEqual(td_count, 1)
        self.assertAlmostEqual(service._accumulated_dq["X"], 2 * 0.5**2)
        self.assertEqual(service._accumulated_dq_count["X"], 1)


if __name__ == "__main__":
    unittest.main()
