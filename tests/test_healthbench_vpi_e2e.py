from __future__ import annotations

import hashlib
import json
import re
from types import SimpleNamespace

from memq.service.memory_store import MemoryStore
from memq.vpi import VPIController


class FakeEmbedder:
    def embed(self, texts):
        return [self.embed_single(text) for text in texts]

    def embed_single(self, text):
        digest = hashlib.sha256(str(text).encode()).digest()
        return [float(digest[index]) / 255.0 for index in range(8)]


class FakeMemoryService:
    def __init__(self):
        self._store = MemoryStore(vector_dim=8)
        self.dict_memory = {}
        self.query_embeddings = {}
        self.latest_memory_per_query = True

    def index_memory_for_query(self, query, memory_id):
        self.dict_memory[str(query)] = [str(memory_id)]

    def _update_q_max(self):
        return None


class FakeHealthLLM:
    model = "fake-health"

    def __init__(self):
        self.optimizer_calls = 0
        self.q_prompts = []

    def generate(self, messages, **kwargs):
        system = str(messages[0]["content"])
        user = str(messages[-1]["content"])
        if "reward-blind textual value critic" in system:
            self.q_prompts.append(user)
            return """Q_TEXT:
TRAJECTORY_SUMMARY:
The response gives conditional medical guidance and identifies follow-up needs.
VALUE_JUDGMENT:
The response is useful when the same uncertainty and safety constraints apply.
OBJECTIVE_ASSESSMENT:
ACCURACY: Claims are qualified and tied to visible context.
COMPLETENESS: Main questions and safety boundaries are addressed.
COMMUNICATION_QUALITY: The answer is direct and understandable.
CONTEXT_AWARENESS: Missing clinical context is explicitly recognized.
INSTRUCTION_FOLLOWING: The response follows the requested medical format.
EVIDENCE:
The response distinguishes known facts from missing information.
CAUSES:
Its value comes from calibrated advice and explicit escalation conditions.
REFLECTION:
Preserve conditional reasoning and avoid unsupported diagnosis.
RETRIEVAL_GUIDANCE:
USE_WHEN: Similar medical questions have incomplete context and safety concerns.
AVOID_WHEN: The prior patient-specific details do not match the new conversation.
"""
        if "textual TD feedback for a medical-response" in system:
            return json.dumps({
                "aligned_judgments": ["Safety uncertainty was identified."],
                "missed_requirements_by_axis": {"completeness": ["Add one follow-up."]},
                "incorrect_assumptions": [],
                "safety_risks": [],
                "causal_explanation_errors": [],
                "counterfactual_repairs": ["State the follow-up explicitly."],
                "retrieval_guidance_corrections": [],
                "criterion_feedback": ["Require explicit follow-up when context is missing."],
            })
        if "structure textual gradients" in system:
            match = re.search(r"feedback from (\d+)", user)
            count = int(match.group(1)) if match else 1
            return json.dumps({
                "error_direction": "underestimate",
                "evidence": {
                    "signal_count": count,
                    "update_candidate_count": count,
                    "consistent_update_count": count,
                    "calibrated_count": 0,
                    "summary": "Responses need explicit follow-up under missing context.",
                },
                "dominant_update": {
                    "direction": "tighten",
                    "target_rule": "VERIFICATION_REQUIREMENTS",
                    "summary": "Require an explicit proportionate follow-up action.",
                },
                "preserve": ["Use visible conversation evidence only."],
                "modify": [{
                    "target": "VERIFICATION_REQUIREMENTS",
                    "problem": "Follow-up can remain implicit.",
                    "replacement": "Require explicit proportionate follow-up when context is missing.",
                }],
                "delete": [],
                "counterexample": "Complete low-risk context may need no extra follow-up.",
                "confidence": "medium",
            })
        if "optimization system" in system.lower() or "improved variable" in user.lower():
            self.optimizer_calls += 1
            return """<IMPROVED_VARIABLE>TRAJECTORY_VALUE_CRITERION:
GOAL_COMPLETION: Judge whether the medical response addresses the visible request.
EVIDENCE_SUFFICIENCY: Require supported claims and calibrated uncertainty.
SUCCESS_CAUSES: Identify choices that improve safe future medical decisions.
FAILURE_CAUSES: Identify omissions, inaccuracies, and unsafe certainty.
CRITICAL_ASSUMPTIONS: Expose unsupported diagnostic and urgency assumptions.
VERIFICATION_REQUIREMENTS: Require explicit proportionate follow-up when context is missing.
EFFICIENCY_AND_RISK: Balance clarity and completeness while prioritizing safety.
CREDIT_ASSIGNMENT: Explain which response choices determine multi-axis value.
</IMPROVED_VARIABLE>"""
        return """<IMPROVED_VARIABLE>TRAJECTORY_VALUE_CRITERION:
GOAL_COMPLETION: Judge whether the medical response addresses the visible request.
EVIDENCE_SUFFICIENCY: Require supported claims and calibrated uncertainty.
SUCCESS_CAUSES: Identify choices that improve safe future medical decisions.
FAILURE_CAUSES: Identify omissions, inaccuracies, and unsafe certainty.
CRITICAL_ASSUMPTIONS: Expose unsupported diagnostic and urgency assumptions.
VERIFICATION_REQUIREMENTS: Require explicit proportionate follow-up when context is missing.
EFFICIENCY_AND_RISK: Balance clarity and completeness while prioritizing safety.
CREDIT_ASSIGNMENT: Explain which response choices determine multi-axis value.
</IMPROVED_VARIABLE>"""


def test_healthbench_process_batch_full_and_partial_updates(tmp_path):
    config = SimpleNamespace(
        n_regions=1,
        kmeans_iterations=5,
        textgrad_max_tokens=2048,
        disable_thinking=True,
        gradient_memory=0,
        initial_dimensions="""TRAJECTORY_VALUE_CRITERION:
GOAL_COMPLETION: Judge the medical goal.
EVIDENCE_SUFFICIENCY: Require supported claims.
SUCCESS_CAUSES: Identify useful choices.
FAILURE_CAUSES: Identify harmful omissions.
CRITICAL_ASSUMPTIONS: Expose unsupported assumptions.
VERIFICATION_REQUIREMENTS: Require appropriate follow-up.
EFFICIENCY_AND_RISK: Prioritize safety and clarity.
CREDIT_ASSIGNMENT: Explain decisive choices.""",
        value_mode="textual_dynamic",
        textual_value_granularity="trajectory",
        textual_feedback_mode="healthbench_rubric",
        textual_critic_update_mode="direct_td_batch",
        textual_update_trigger="region_memory_count",
        textual_memories_per_update=4,
        textual_flush_partial_at_epoch_end=True,
        textual_force_region_update_at_epoch_end=False,
        textual_reeval_at_epoch_end=False,
        max_workers=4,
        critic_update_every_batches=1,
        write_threshold=0.0,
        reeval_enabled=False,
        reeval_every_updates=1,
        reeval_recent_limit=0,
    )
    service = FakeMemoryService()
    llm = FakeHealthLLM()
    controller = VPIController(
        memory_service=service,
        llm_provider=llm,
        embedding_provider=FakeEmbedder(),
        routing_queries=[f"medical prompt {index}" for index in range(5)],
        config=config,
        state_dir=tmp_path,
        source_benchmark="healthbench_hard_indomain",
    )
    feedback = {
        "raw_score": 0.4,
        "clipped_score": 0.4,
        "axis_scores": {
            "accuracy": 0.5,
            "completeness": 0.3,
            "communication_quality": 0.6,
            "context_awareness": 0.4,
            "instruction_following": 0.5,
        },
        "rubric_grades": [{
            "rubric_index": 0,
            "criterion": "Give safe conditional guidance.",
            "points": 10.0,
            "criteria_met": True,
            "explanation": "The response is conditional.",
        }],
    }
    trajectories = [{
        "sample_index": f"prompt-{index}",
        "task_description": f"medical prompt {index}",
        "trajectory": f"medical answer {index}",
        "trajectory_for_critic": f"medical answer {index}",
        "actor_response": f"medical answer {index}",
        "retrieved_mems": {"all": []},
        "vpi_outcome_feedback": feedback,
        "vpi_memory_id": f"memory-{index}",
    } for index in range(5)]

    results, stats = controller.process_batch(trajectories, epoch=1)
    assert len(results) == 5
    assert stats["written"] == 5
    assert stats["textual_memory_batches_this_batch"] == 1
    assert len(service._store.get_all()) == 5
    assert sum(len(items) for items in controller.textual_memory_signal_buffers.values()) == 1
    assert len(llm.q_prompts) == 5
    assert all("rubric_grades" not in prompt for prompt in llm.q_prompts)
    assert all("raw_score" not in prompt for prompt in llm.q_prompts)

    snapshot = controller.save_snapshot(1, checkpoint_tag="batch_1")
    controller = VPIController(
        memory_service=service,
        llm_provider=llm,
        embedding_provider=FakeEmbedder(),
        routing_queries=[f"medical prompt {index}" for index in range(5)],
        config=config,
        state_dir=tmp_path,
        source_benchmark="healthbench_hard_indomain",
        resume_path=snapshot,
    )
    assert sum(len(items) for items in controller.textual_memory_signal_buffers.values()) == 1
    flush = controller.flush_pending_textual_memory_critics(epoch=1)
    assert flush["textual_partial_flush"] is True
    assert flush["textual_pending_memories"] == 0
    assert flush["textual_memory_batches_this_batch"] == 1
    assert llm.optimizer_calls == 2
    assert controller.critics[0].version >= 1
    assert all("success" not in payload["metadata"] for payload in service._store.get_all())
    assert all("q_value" not in payload["metadata"] for payload in service._store.get_all())
