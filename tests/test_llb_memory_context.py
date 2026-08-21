from __future__ import annotations

import unittest

from mrl_tg.lifelongbench_eval.memory_context import format_llb_memory_context


class LLBMemoryContextTest(unittest.TestCase):
    def test_successful_trajectory_plus_q_text_view_hides_failed_trajectory(self):
        context = format_llb_memory_context(
            {
                "successful": [{
                    "memory_id": "success-1",
                    "content": "Q_TEXT:\nOUTCOME: SUCCESS\nGUIDANCE: Preserve verification.",
                    "metadata": {
                        "source_algorithm": "vpi_trajectory_q_text",
                        "vpi_source_trajectory": "assistant: configure\nuser: verified",
                    },
                }],
                "failed": [{
                    "memory_id": "failure-1",
                    "content": "Q_TEXT:\nOUTCOME: FAILURE\nGUIDANCE: Repair ownership.",
                    "metadata": {
                        "source_algorithm": "vpi_trajectory_q_text",
                        "vpi_source_trajectory": "assistant: destructive failed command",
                    },
                }],
            },
            task="os",
            actor_memory_view="successful_trajectory_plus_q_text",
        )
        self.assertIn("SUCCESSFUL TRAJECTORY:", context)
        self.assertIn("assistant: configure\nuser: verified", context)
        self.assertIn("LATEST Q_TEXT:", context)
        self.assertIn("GUIDANCE: Preserve verification.", context)
        self.assertIn("GUIDANCE: Repair ownership.", context)
        self.assertNotIn("assistant: destructive failed command", context)

    def test_q_text_only_view_hides_all_source_trajectories(self):
        context = format_llb_memory_context(
            {
                "successful": [{
                    "memory_id": "success-1",
                    "content": "Q_TEXT:\nOUTCOME: SUCCESS",
                    "metadata": {
                        "source_algorithm": "vpi_trajectory_q_text",
                        "vpi_source_trajectory": "assistant: successful trajectory",
                    },
                }],
                "failed": [{
                    "memory_id": "failure-1",
                    "content": "Q_TEXT:\nOUTCOME: FAILURE",
                    "metadata": {
                        "source_algorithm": "vpi_trajectory_q_text",
                        "vpi_source_trajectory": "assistant: failed trajectory",
                    },
                }],
            },
            task="os",
            actor_memory_view="q_text_only",
        )
        self.assertIn("OUTCOME: SUCCESS", context)
        self.assertIn("OUTCOME: FAILURE", context)
        self.assertNotIn("assistant: successful trajectory", context)
        self.assertNotIn("assistant: failed trajectory", context)

    def test_failed_memory_keeps_complete_failed_approach(self):
        failed_trajectory = "assistant: risky command\nuser: service is broken"
        content = (
            "TASK REFLECTION:\nTask: restore service\n\n"
            "What went wrong:\nThe command was destructive.\n\n"
            f"Failed approach:\n{failed_trajectory}\n"
        )
        context = format_llb_memory_context(
            {"successful": [], "failed": [{
                "memory_id": "failure-1",
                "content": content,
                "metadata": {"type": "adjustment"},
            }]},
            task="os",
        )
        self.assertIn("Failed approach:", context)
        self.assertIn(failed_trajectory, context)


if __name__ == "__main__":
    unittest.main()
