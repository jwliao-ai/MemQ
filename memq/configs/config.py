"""
Configuration management for the Memp system.

This module defines Pydantic models for configuration management,
supporting both YAML and JSON configuration files.
"""

import os
from typing import Optional, Dict, Any, List
from pathlib import Path
from pydantic import BaseModel, Field, field_validator, ConfigDict
import yaml
import json


class LLMConfig(BaseModel):
    """Configuration for LLM provider."""
    
    provider: str = Field(default="openai", description="LLM provider name")
    api_key: str = Field(default="sk-8", 
                        description="API key for authentication")
    base_url: Optional[str] = Field(default="https://api.openai.com/v1", description="Base URL for API")
    # Optional Azure/OpenAI-style API versioning. Some runners pass this through.
    api_version: Optional[str] = Field(default=None, description="Optional API version for some providers (e.g. Azure OpenAI)")
    model: str = Field(default="gpt-4.1-mini", description="Model name")
    temperature: float = Field(default=0.7, ge=0, le=2, description="Generation temperature")
    max_tokens: Optional[int] = Field(default=None, gt=0, description="Maximum tokens for inference")
    memory_max_tokens: Optional[int] = Field(default=None, gt=0, description="Maximum tokens for memory operations (reflection, mem2skill). Falls back to max_tokens if not set.")
    
    @field_validator('api_key')
    @classmethod
    def api_key_must_not_be_empty(cls, v):
        if not v:
            raise ValueError('API key cannot be empty')
        return v


class EmbeddingConfig(BaseModel):
    """Configuration for embedding provider."""
    
    provider: str = Field(default="openai", description="Embedding provider name")
    api_key: str = Field(default="sk-8",
                        description="API key for authentication")
    base_url: Optional[str] = Field(default="https://api.openai.com/v1", description="Base URL for API")
    api_version: Optional[str] = Field(default=None, description="Optional API version for some providers (e.g. Azure OpenAI)")
    model: str = Field(default="text-embedding-3-large", description="Embedding model name")
    max_text_len: int = Field(
        default=8196,
        ge=0,
        description="Maximum characters per query before chunked embedding (0 disables chunking)",
    )
    max_token_len: int = Field(
        default=0,
        ge=0,
        description="Maximum tokens per query; truncated via tiktoken before sending (0 disables)",
    )
    
    @field_validator('api_key')
    @classmethod
    def api_key_must_not_be_empty(cls, v):
        if not v:
            raise ValueError('API key cannot be empty')
        return v


class MemoryConfig(BaseModel):
    """Configuration for memory system."""
    
    # Strategy configuration
    build_strategy: str = Field(default="proceduralization", 
                               description="Build strategy: trajectory, script, proceduralization")
    retrieve_strategy: str = Field(default="query",
                                  description="Retrieve strategy: random, query, avefact") 
    update_strategy: str = Field(default="adjustment",
                                description="Update strategy: vanilla, validation, adjustment")
    
    # Memory parameters
    k_retrieve: int = Field(default=1, gt=-1, description="Number of memories to retrieve")
    max_keywords: int = Field(default=8, gt=0, description="Maximum keywords for AveFact")
    confidence_threshold: float = Field(default=0.0, ge=0, le=1, 
                                       description="Minimum similarity threshold")
    memory_confidence: float = Field(default=100.0, ge=0, le=100,
                                    description="Confidence score for new memories")
    add_similarity_threshold: float = Field(default=0.9,
                                    description="similarity_threshold for add memory")
    adjustment_include_failed_trajectory: bool = Field(
        default=False,
        description=(
            "Adjustment memories only: include the complete failed trajectory "
            "alongside the generated reflection. Disabled by default."
        ),
    )
    user_id: str = Field(default="memp_user", description="User ID for memory management")
    sim_norm_mean: float = Field(default=0, description="Mean for similarity normalization")
    sim_norm_std: float = Field(default=0, description="Standard deviation for similarity normalization")
    max_memory_images: int = Field(default=10, ge=0, description="Max images from retrieved memories to include in prompt (0=no limit)")

    # Optional checkpoint loading for runners that support resuming memory state.
    load_from_checkpoint: bool = Field(default=False, description="Whether to load memory state from a checkpoint snapshot")
    checkpoint_path: Optional[str] = Field(default=None, description="Path to a memory checkpoint snapshot to load (if enabled)")


class EnvironmentConfig(BaseModel):
    """Configuration for environment-specific settings."""
    pass


class AutomationBenchConfig(BaseModel):
    """AutomationBench execution, split, and public-feedback settings."""

    domains: List[str] = Field(
        default_factory=lambda: [
            "sales",
            "marketing",
            "operations",
            "support",
            "finance",
            "hr",
        ]
    )
    toolset: str = Field(default="api")
    train_ratio: float = Field(default=0.7, ge=0.0, le=1.0)
    split_manifest_path: Optional[str] = Field(default=None)
    max_concurrent: int = Field(default=50, ge=1)
    actor_requests_per_minute: int = Field(default=1200, ge=1)
    memrl_q_guide_enabled: bool = Field(
        default=False,
        description=(
            "Use the controlled MemRL-Q guide contract: raw partial credit updates "
            "numeric Q, Q affects retrieval but is never rendered to the actor, and "
            "the actor sees the standard MemRL procedure/reflection as its guide."
        ),
    )
    memrl_q_guide_candidate_k: int = Field(default=8, ge=1)
    memrl_q_guide_topk: int = Field(default=3, ge=1)
    memrl_q_guide_task_dedup: bool = Field(default=True)
    memrl_actor_positive_memory_only: bool = Field(
        default=False,
        description=(
            "Legacy ablation: admit only trajectories meeting "
            "memrl_actor_memory_score_threshold to actor memory. The formal "
            "AutomationBench MemRL-Q guide contract keeps this disabled."
        ),
    )
    memrl_actor_memory_score_threshold: float = Field(
        default=0.5, ge=0.0, le=1.0
    )
    call_max_attempts: int = Field(default=8, ge=1, le=20)
    call_timeout: float = Field(default=120.0, gt=0.0, le=1800.0)
    call_retry_max_delay: float = Field(default=30.0, ge=0.0, le=300.0)
    max_task_retries: int = Field(default=3, ge=0, le=10)
    task_retry_backoff: float = Field(default=5.0, ge=0.0, le=300.0)
    search_top_k: Optional[int] = Field(default=None, ge=1)
    strict_assertions: bool = True
    actor_api_key_env: str = "MEMQ_AUTOMATIONBENCH_API_KEY"
    max_train_tasks: int = Field(default=0, ge=0)
    max_eval_tasks: int = Field(default=0, ge=0)
    reflection_diagnostics_mode: str = Field(
        default="public",
        description=(
            "Reflection supervision: 'off', 'public', or 'verifier'. Public mode "
            "uses aggregate reward and actor-observable trajectory/tool evidence; "
            "verifier mode also includes deterministic benchmark assertion results."
        ),
    )
    actor_include_partial_credit: bool = Field(
        default=True,
        description=(
            "Whether retrieved actor memories expose historical partial credit. "
            "Disable this for learner-only partial-credit ablations so the score "
            "can supervise reflection or numeric Q without entering the actor prompt."
        ),
    )
    memrl_partial_credit_q_enabled: Optional[bool] = Field(
        default=None,
        description=(
            "Whether MemRL numeric-Q updates use raw partial credit instead of "
            "binary exact success. None preserves the legacy behavior coupled to "
            "memrl_q_guide_enabled; set explicitly for controlled ablations."
        ),
    )

    @field_validator("reflection_diagnostics_mode")
    @classmethod
    def validate_reflection_diagnostics_mode(cls, value: str) -> str:
        normalized = str(value).strip().lower()
        if normalized not in {"off", "public", "verifier"}:
            raise ValueError(
                "automationbench.reflection_diagnostics_mode must be off, public, "
                "or verifier"
            )
        return normalized


class ExperimentConfig(BaseModel):
    """Configuration for experimental settings."""

    # Experiment parameters
    experiment_name: str = Field(..., description="Name for the experiment trail")
    algorithm: str = Field(
        default="memq",
        description=(
            "Algorithm to run: memq, memrl, memrl_textgrad, "
            "memrl_textgrad_rerank, vpi, "
            "self_rag, rag, memp"
        ),
    )
    memrl_update_mode: str = Field(
        default="batch",
        description="When to apply direct Q-value updates: 'batch' (per mini-batch) or 'epoch' (deferred to epoch end)",
    )
    memq_update_mode: str = Field(
        default="epoch",
        description="When to flush eligibility-trace ΔQ: 'batch' (per mini-batch) or 'epoch' (deferred to epoch end)",
    )
    val_before_train: bool = Field(
        default=True, description="Whether to run validation before training starts"
    )
    enable_value_driven: bool = Field(default=False, description="Whether to use rl")
    random_seed: Optional[int] = Field(
        default=42, description="Random seed for reproducibility"
    )
    mode: str = Field(
        default="train", description="Control whether to only train or test"
    )

    # Optional tracing (LLB JSONL) controlled by YAML (YAML overrides env vars when set).
    trace_jsonl_path: Optional[str] = Field(
        default=None,
        description="If set, enable LLB per-task JSONL tracing and write to this path.",
    )
    trace_sample_filter: Optional[str] = Field(
        default=None,
        description="Optional task filter for tracing: digits=first N tasks; or comma-separated sample_index list.",
    )

    # Retrieval normalization toggles (used by runners that pass them to MemoryService).
    normalize_sim: bool = Field(
        default=True,
        description=(
            "Z-score normalize similarity before hybrid scoring. "
            "Set false to use raw cosine similarity."
        ),
    )
    normalize_q: bool = Field(
        default=True,
        description=(
            "Max-scale normalize Q values (q / q_max) before hybrid scoring. "
            "Set false to use raw Q values."
        ),
    )
    llb_q_floor: Optional[float] = Field(
        default=None,
        description=(
            "LLB only: if set, overrides rl_config.q_floor for LLB runs. "
            "Mimics memory_rl's q_floor to prevent Q from dropping below this value "
            "(applied during both Q update and retrieval scoring)."
        ),
    )
    llb_dedup_by_task_id: bool = Field(
        default=False,
        description=(
            "LLB only: when selecting the final top-k retrieved memories, deduplicate by task_id "
            "(fallback to sample_index/id; if still missing, treated as unique). "
            "This mimics memory_rl's task-level Phase-B behavior and reduces same-task repeats."
        ),
    )
    llb_latest_memory_per_query: bool = Field(
        default=False,
        description=(
            "LLB only: preserve all memory payloads for audit, but expose only "
            "the latest memory for each exact query through the live retrieval "
            "index and VPI re-evaluation path."
        ),
    )

    # LLB-specific parameters
    task: str = Field(default="db", description="Task type for LLB: db, os, kg")
    split_file: str = Field(default="", description="Path to LLB dataset split file")
    valid_file: Optional[str] = Field(
        default=None, description="Path to LLB validation dataset file"
    )

    num_epochs: int = Field(default=5, description="Number of epochs to train")
    start_epoch: int = Field(default=0, ge=0)
    batch_size: int = Field(default=32, description="Number of parallel environments for sampling")
    healthbench_data_path: str = Field(default="")
    healthbench_grader_api_key: Optional[str] = Field(default=None, repr=False)
    healthbench_grader_base_url: str = Field(default="http://127.0.0.1:8004/v1")
    healthbench_grader_model: str = Field(default="qwen3.5-27b")
    healthbench_grader_provider: str = Field(default="openai")
    healthbench_grader_api_version: Optional[str] = Field(default=None)
    healthbench_grader_max_tokens: int = Field(default=8192, ge=1)
    healthbench_critic_base_url: str = Field(default="http://127.0.0.1:8003/v1")
    healthbench_rag_success_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    healthbench_rag_store_all_trajectories: bool = Field(
        default=False,
        description=(
            "HealthBench RAG: write every scored response to the backing store "
            "instead of admitting only responses at the success threshold."
        ),
    )
    healthbench_rag_best_memory_per_query: bool = Field(
        default=False,
        description=(
            "HealthBench RAG: keep only the highest original clipped-score "
            "memory for each query in the live retrieval index."
        ),
    )
    healthbench_memrl_answer_only_memory: bool = Field(
        default=False,
        description=(
            "HealthBench MemRL: store every scored actor response verbatim and "
            "disable proceduralization and failure-reflection memory views."
        ),
    )
    healthbench_memrl_latest_memory_per_query: bool = Field(
        default=False,
        description=(
            "HealthBench MemRL: restrict each query's live retrieval index to its "
            "latest memory. Disabled by default so learned Q-values remain eligible "
            "for future retrieval."
        ),
    )
    healthbench_expected_count: int = Field(default=600, ge=1)
    healthbench_rag_actor_memory_mode: str = Field(
        default="raw",
        description=(
            "HealthBench RAG actor memory view: 'raw', 'scores_only', or "
            "'scores_reflection'. Retrieval and memory admission remain unchanged."
        ),
    )
    healthbench_reflection_max_inflight: int = Field(default=50, ge=1)
    healthbench_actor_max_inflight: int = Field(default=5, ge=1)
    healthbench_grader_max_inflight: int = Field(default=5, ge=1)
    healthbench_actor_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    healthbench_request_timeout_seconds: float = Field(default=180.0, gt=0.0)
    healthbench_time_gate_minutes: float = Field(default=60.0, gt=0)
    max_steps: int = Field(default=30, description="Max steps per episode during training and evaluation")
    valid_interval: int = Field(default=1, description="Run evaluation on the validation set every N epochs. Set to 0 to disable.")
    dataset_ratio: float = Field(default=0.7, description="Proportion of files randomly selected for training (rest used for validation)")
    few_shot_path: str = Field(default='', description="Path for few-shot examples")
    bon: int = Field(default=0, description="Run BoN-evaluation on the val/test for N trails")
    limit: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional hard cap on LLB training tasks for smoke runs.",
    )
    os_timeout: int = Field(
        default=20,
        ge=1,
        description="Timeout in seconds for each OS interaction command.",
    )
    strict_trajectory_count: bool = Field(
        default=False,
        description=(
            "LLB only: fail the run if a training mini-batch still has missing "
            "trajectories after configured retries. Formal experiments should "
            "enable this to avoid training on partial epochs."
        ),
    )
    trajectory_retry_attempts: int = Field(
        default=0,
        ge=0,
        description=(
            "LLB only: number of in-epoch retry passes for missing trajectories "
            "within each training mini-batch."
        ),
    )
    trajectory_retry_backoff_seconds: float = Field(
        default=3.0,
        ge=0.0,
        description="LLB only: sleep between retry passes for missing trajectories.",
    )
    vpi_resume_path: Optional[str] = Field(
        default=None,
        description="Optional VPI critic snapshot to resume.",
    )
    # GPQA-specific parameters
    gpqa_dataset: str = Field(default="diamond", description="GPQA dataset variant: diamond, main, or extended")
    gpqa_prompt_type: str = Field(default="chain_of_thought", description="GPQA prompt type: zero_shot, chain_of_thought")
    gpqa_data_path: Optional[str] = Field(default=None, description="Path to GPQA CSV data directory")
    gpqa_use_few_shot: bool = Field(default=False, description="GPQA CoT: prepend 5-shot examples from official benchmark (default False)")
    train_valid_split: float = Field(default=0.8, description="Ratio to split training and validation sets")
    baseline_mode: Optional[str] = Field(default=None, description="Baseline mode: passk or reflection")
    baseline_k: int = Field(default=10, description="Baseline rounds (k) for pass@k/reflection")
    # Output settings
    output_dir: str = Field(default="./results", description="Directory for experiment outputs")
    save_trajectories: bool = Field(default=True, description="Save detailed trajectories")
    save_memories: bool = Field(default=True, description="Save memory snapshots")

    # Transfer learning: strip detailed trajectory from success memories, keeping only the high-level script.
    strip_success_trajectory: bool = Field(
        default=False,
        description=(
            "Strip the TRAJECTORY section from successful memories before prompt injection. "
            "Keeps only the SCRIPT (high-level strategy). Useful for transfer learning "
            "where task-specific trajectories don't generalize to new test sets."
        ),
    )

    # Logging settings
    enable_logging: bool = Field(default=True, description="Enable detailed logging")
    log_level: str = Field(default="INFO", description="Logging level")
    logger: str = Field(
        default="tensorboard",
        description="Metric backend: tensorboard, swanlab, or disabled.",
    )
    swanlab_project: str = Field(default="AutomationBench-Memory")
    swanlab_workspace: Optional[str] = Field(default=None)
    swanlab_mode: str = Field(default="online")
    swanlab_run_id: Optional[str] = Field(default=None)
    swanlab_resume: str = Field(default="never")

class RLConfig(BaseModel):
    """Configuration for reinforcement learning parameters."""

    epsilon: float = Field(default=0.1, description="ε-greedy exploration probability")
    tau: float = Field(default=0.35, description="Unknown detection threshold on similarity")
    alpha: float = Field(default=0.3, description="Q-learning step size (learning rate)")
    gamma: float = Field(default=0.0, description="Discount factor (default 0 for single-step)")
    trace_lambda: float = Field(default=0.8, description="Lambda for TD(lambda) eligibility traces")
    q_init_pos: float = Field(default=0.0, description="Optimistic initialization for positive Q-values")
    q_init_neg: float = Field(default=0.0, description="Initialization for negative Q-values")
    q_floor: Optional[float] = Field(
        default=None,
        description=(
            "Minimum allowed Q value (optional). "
            "Only applied by runners that explicitly enable it (e.g., LLB via experiment.llb_q_floor)."
        ),
    )
    q_ceiling: Optional[float] = Field(
        default=None,
        description="Maximum Q value (clamp ceiling). Used by memq algorithm.",
    )
    success_reward: float = Field(default=1.0, description="Reward for successful outcome")
    failure_reward: float = Field(default=-1.0, description="Reward for failure outcome")
    # Retrieval filtering threshold used by runners when calling MemoryService.retrieve_query(...).
    # (Kept separate from `tau` to avoid conflating unknown-detection vs retrieval filtering.)
    sim_threshold: float = Field(default=0.5, description="Similarity threshold for retrieval filtering")
    topk: int = Field(default=5, description="Candidate set size for value-aware selection")
    novelty_threshold: float = Field(default=0.85, description="Similarity threshold to treat as non-novel (merge)")
    recency_boost: float = Field(default=0.0, description="Optional recency weight for prioritization")
    reward_merge_gain: float = Field(default=0.1, description="Gain for attributing success to close memories")
    q_min_threshold: float = Field(default=-0.8, description="Threshold for q min")
    weight_sim: float = Field(default=0.5, description="Weight for similarity in combined score")
    weight_q: float = Field(default=0.5, description="Weight for Q-value in combined score")
    trace_mode: str = Field(
        default="temporal",
        description="Eligibility trace decay mode: 'temporal' (γλ per mini-batch) or 'structural' (λ^depth along DAG)",
    )
    structural_max_depth: int = Field(
        default=7,
        ge=1,
        description="Maximum BFS traversal depth for structural trace decay",
    )
    normalize_dq: bool = Field(
        default=False,
        description="Normalize accumulated memq ΔQ by contribution count before flushing",
    )
    q_init_adaptive: bool = Field(
        default=False,
        description="Initialize new memory Q as mean Q of retrieved memories instead of fixed q_init",
    )
    alpha_min: float = Field(default=0.0, description="Minimum alpha at end of cosine annealing schedule")
    alpha_schedule: str = Field(default="constant", description="Alpha schedule: 'constant' or 'cosine'")

class Mem2SkillConfig(BaseModel):
    """Configuration for memory-to-skill consolidation."""

    enabled: bool = Field(default=False, description="Enable mem2skill consolidation")
    min_coretrieval: int = Field(default=5, description="Minimum co-retrieval count to form an edge")
    min_success_rate: float = Field(default=0.6, ge=0.0, le=1.0, description="Minimum conditional success rate")
    min_group_size: int = Field(default=2, ge=2, description="Minimum group size for skill consolidation")
    max_group_size: int = Field(default=5, ge=2, description="Maximum group size for skill consolidation")
    max_skills_per_epoch: int = Field(default=10, ge=1, description="Cap LLM calls per epoch")
    skill_max_select: int = Field(default=3, ge=0, description="Max skills the LLM can select per task")
    omit_constituents_in_prompt: bool = Field(
        default=False,
        description="When True, drop constituent memories from prompt when their skill is selected",
    )
    frequency: int = Field(
        default=5,
        ge=1,
        description="Consolidate skills every N epochs using co-retrieval data from those N epochs",
    )
    skill_similarity_threshold: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="Cosine similarity threshold for skill deduplication; new skills above this are absorbed into the existing similar skill (1.0 disables dedup)",
    )
    skill_dedup_mode: str = Field(
        default="skip",
        description="Dedup behavior: 'skip' absorbs constituents keeping existing text; 'polish' re-generates text from all merged constituents via LLM",
    )
    # Retrieval skill cap
    max_skill_in_retrieval: Optional[int] = Field(default=None, ge=1,
        description="Max skills allowed in final retrieval set (None = no limit)")
    # Deprecated: kept for backward compatibility with existing YAML configs.
    # No longer used — skills are now separate from the memory retrieval pool.
    constituent_score_penalty: float = Field(default=0.3, ge=0.0, le=1.0, description="(Deprecated) Retrieval score penalty for consolidated members")


class VPIConfig(BaseModel):
    """Value-aware regional TextGrad critic configuration."""

    enabled: bool = Field(default=False)
    n_regions: int = Field(default=8, ge=1)
    kmeans_iterations: int = Field(default=50, ge=1)
    routing_manifest_path: Optional[str] = Field(
        default=None,
        description=(
            "Optional region_assignments.jsonl from a reference run. When set, "
            "reconstructs the same fixed router for a controlled comparison."
        ),
    )
    healthbench_routing_manifest_allow_subset: bool = Field(
        default=False,
        description=(
            "HealthBench smoke only: permit a dataset subset whose task IDs are "
            "all present in the full routing manifest."
        ),
    )
    write_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    memory_candidate_mode: str = Field(
        default="adjustment",
        description=(
            "Candidate-memory generator. 'adjustment' reuses the configured "
            "MemoryService updater so RAG and VPI see identical candidates; "
            "'reflection' preserves the legacy VPI-specific generator."
        ),
    )
    memory_value_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    value_mode: str = Field(
        default="numeric_dynamic",
        description="VPI value mechanism: numeric_dynamic or textual_dynamic.",
    )
    textual_rerank_k: int = Field(default=3, ge=1)
    textual_rerank_candidate_k: int = Field(default=8, ge=1)
    textual_rerank_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    textual_rerank_mode: str = Field(
        default="llm_topk",
        description=(
            "Textual reranker: 'llm_topk' preserves the discrete listwise "
            "selector; 'independent_softmax' scores each memory independently "
            "and applies a real softmax before top-k selection."
        ),
    )
    textual_rerank_softmax_temperature: float = Field(default=0.3, gt=0.0)
    textual_rerank_score_workers: int = Field(default=8, ge=1)
    textual_region_constrained_retrieval: bool = Field(
        default=False,
        description=(
            "Restrict textual VPI retrieval to memories whose vpi_region_id "
            "matches the query's routed critic region."
        ),
    )
    textual_region_history_backfill: bool = Field(
        default=True,
        description=(
            "When a textual VPI region has fewer than the requested candidate "
            "count, fill from archived memories belonging to the same region. "
            "Historical memories from the current exact task remain excluded."
        ),
    )
    textual_value_granularity: str = Field(
        default="step",
        description=(
            "Textual value unit: 'step' preserves legacy per-action evaluation; "
            "'trajectory' produces one Q_TEXT from query plus completed trajectory "
            "without reward or retrieved-memory provenance. 'episode' remains a "
            "backward-compatible alias for trajectory."
        ),
    )
    textual_feedback_mode: str = Field(
        default="scalar_outcome",
        description=(
            "Textual TD supervision profile. 'scalar_outcome' preserves the "
            "existing success/failure contract; 'healthbench_rubric' uses one "
            "continuous multi-axis HealthBench outcome packet; 'healthbench_axis' "
            "uses only aggregate HealthBench scores and axis scores; 'gdpval_rubric' "
            "uses post-hoc GDPval artifact rubric evidence."
        ),
    )
    textual_actor_memory_view: str = Field(
        default="q_text_only",
        description=(
            "Actor-visible textual VPI memory: 'q_text_only' exposes only the "
            "latest Q_TEXT for successful and failed memories; "
            "'successful_trajectory_plus_q_text' additionally exposes the complete "
            "source trajectory for successful memories only."
        ),
    )
    healthbench_actor_include_q_text: bool = Field(
        default=True,
        description=(
            "HealthBench only: expose each retrieved memory's Q_TEXT to the "
            "actor. Disabling this changes only the actor memory prompt; Q_TEXT "
            "generation, reranking, TD, memory writes, and critic updates remain "
            "enabled."
        ),
    )
    healthbench_actor_memory_mode: str = Field(
        default="online",
        description=(
            "HealthBench VPI actor-memory lifecycle: 'online' preserves normal "
            "writes, while 'frozen' loads one snapshot and rejects all writes."
        ),
    )
    healthbench_actor_positive_memory_only: bool = Field(
        default=False,
        description=(
            "HealthBench only: admit only trajectories at or above the actor-memory "
            "score threshold into retrievable actor memory. This does not gate "
            "Q_TEXT generation, critic evidence, or criterion updates."
        ),
    )
    healthbench_actor_memory_score_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Inclusive clipped-score threshold used only by the HealthBench "
            "actor-positive-memory admission gate."
        ),
    )
    healthbench_frozen_refresh_q_text: bool = Field(
        default=False,
        description=(
            "When actor memory is frozen, keep persisted memory IDs and answers "
            "immutable while regenerating actor-facing Q_TEXT from the latest "
            "regional criterion, including epoch 1, so the persisted snapshot "
            "Q_TEXT cannot carry a different historical critic into the run."
        ),
    )
    healthbench_frozen_fixed_retrieval: bool = Field(
        default=False,
        description=(
            "When actor memory is frozen, select the exact memory plus dense "
            "candidates deterministically and bypass the LLM reranker. This "
            "keeps retrieved memory IDs identical across controlled arms."
        ),
    )
    healthbench_exact_memory_pinning: bool = Field(
        default=True,
        description=(
            "HealthBench VPI retrieval only: reserve one actor Top-K slot for "
            "the live exact-task memory. When false, same-task memories enter "
            "the normal dense candidate pool and compete for every slot."
        ),
    )
    healthbench_memrl_live_retrieval: bool = Field(
        default=False,
        description=(
            "HealthBench VPI retrieval only: match the MemRL candidate lifecycle "
            "by retrieving exclusively from the global live-latest query index, "
            "with at most one candidate per task and no archived-history backfill. "
            "The VPI Q_TEXT reranker still selects the final Top-K."
        ),
    )
    healthbench_frozen_q_text_start_epoch: int = Field(
        default=1,
        ge=1,
        description=(
            "First epoch that exposes dynamically refreshed Q_TEXT to the "
            "HealthBench actor. Earlier epochs use frozen answers only, so a "
            "historical snapshot cannot import its old critic through Q_TEXT."
        ),
    )
    healthbench_actor_memory_snapshot_path: Optional[str] = Field(
        default=None,
        description=(
            "Snapshot directory loaded for a fresh frozen HealthBench run. "
            "Run-local committed snapshots are used when resuming."
        ),
    )
    healthbench_critic_learning_enabled: bool = Field(
        default=True,
        description=(
            "HealthBench VPI only: disable all Q_TEXT, TD, trajectory-history, "
            "memory-write, and critic-update work for a no-learning control."
        ),
    )
    healthbench_criterion_updates_enabled: bool = Field(
        default=True,
        description=(
            "HealthBench VPI only: keep Q_TEXT generation, online memory writes, "
            "retrieval, and reranking unchanged while disabling only regional "
            "criterion optimizer updates. This is the controlled No-Learning arm."
        ),
    )
    textual_critic_update_mode: str = Field(
        default="textgrad_chain",
        description=(
            "Textual critic optimization: 'textgrad_chain' preserves the two-level "
            "TextGrad backward graph; 'direct_td_batch' sends a region batch of "
            "Q_TEXT/reward/textual-TD packets directly to one gradient call and "
            "one optimizer call."
        ),
    )
    reeval_enabled: bool = Field(default=True)
    td_threshold: float = Field(default=0.2, ge=0.0, le=1.0)
    critic_update_every_batches: int = Field(default=5, ge=1)
    textual_update_trigger: str = Field(
        default="batch_interval",
        description=(
            "Textual critic trigger: 'batch_interval' preserves the original "
            "fixed-batch window; 'region_memory_count' updates each region after "
            "it accumulates textual_memories_per_update written memories; "
            "'epoch_end' buffers every trajectory and applies Single TD only "
            "after the epoch actor/grader barrier."
        ),
    )
    textual_memories_per_update: int = Field(
        default=6,
        ge=1,
        description=(
            "Number of newly written memories required in one region before a "
            "region_memory_count textual critic update."
        ),
    )
    textual_flush_partial_at_epoch_end: bool = Field(
        default=False,
        description=(
            "When region_memory_count is active, update each non-empty region "
            "with its remaining 1..N memories at the end of an epoch."
        ),
    )
    healthbench_axis_isolated_criterion: bool = Field(
        default=False,
        description=(
            "HealthBench axis mode only: store one regional criterion as five "
            "fixed axis fields and apply TD-driven patches only to supervised axes."
        ),
    )
    healthbench_positive_learning_only: bool = Field(
        default=False,
        description=(
            "HealthBench only: learn Q_TEXT memories and critic updates solely "
            "from episodes whose clipped score is at or above the configured threshold."
        ),
    )
    healthbench_positive_score_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Inclusive HealthBench clipped-score threshold for positive learning; "
            "an episode must score at least this value."
        ),
    )
    healthbench_self_batch_enabled: bool = Field(
        default=False,
        description=(
            "HealthBench axis mode only: contrast up to the most recent versions "
            "of the same task when updating the regional criterion. Low-score "
            "versions remain critic-only and are never written to actor memory."
        ),
    )
    healthbench_self_batch_size: int = Field(default=4, ge=2, le=16)
    healthbench_self_batch_min_axis_spread: float = Field(default=1e-6, ge=0.0)
    healthbench_all_sample_contrast_learning: bool = Field(
        default=False,
        description=(
            "HealthBench self-batch only: let every scored trajectory contribute "
            "to one epoch-end regional contrast update while retaining the "
            "positive-only actor-memory gate."
        ),
    )
    healthbench_group_advantage_td: bool = Field(
        default=False,
        description=(
            "HealthBench self-batch only: replace hard per-axis anchors with "
            "continuous within-task epoch-group advantages and use axis_credit "
            "as the primary TextGrad supervision."
        ),
    )
    healthbench_unified_textgrad_update: bool = Field(
        default=False,
        description=(
            "HealthBench trajectory-Q only: apply raw query/trajectory/Q_TEXT/"
            "reward evidence directly through one TextGrad TGD step. Single and "
            "task-local Group TD then share the same update backend."
        ),
    )
    automationbench_unified_textgrad_update: bool = Field(
        default=False,
        description=(
            "AutomationBench trajectory-Q only: update the full generic regional "
            "criterion from raw query/trajectory/Q_TEXT and public diagnostics in "
            "one TextGrad TGD step. No verifier assertions or target state are used."
        ),
    )
    automationbench_task_group_textgrad: bool = Field(
        default=False,
        description=(
            "AutomationBench unified TextGrad only: at epoch end update each region "
            "from one task's own latest 2-N trajectories instead of Single updates."
        ),
    )
    automationbench_group_size: int = Field(
        default=4,
        ge=2,
        le=8,
        description="Maximum same-task trajectories in an AutomationBench group.",
    )
    automationbench_group_sampling: str = Field(
        default="latest",
        description=(
            "AutomationBench task-group sampling: latest, or "
            "current_plus_uniform_history. The latter always includes the current "
            "trajectory and samples the remaining slots uniformly from prior epochs."
        ),
    )
    automationbench_group_history_size: int = Field(
        default=4,
        ge=0,
        description=(
            "Maximum critic-only versions retained per AutomationBench task; "
            "zero keeps the full run history."
        ),
    )
    automationbench_write_qtext_memory: bool = Field(
        default=True,
        description=(
            "AutomationBench TextGrad: write Q_TEXT directly as actor memory. "
            "The formal MemRL-Q+TextGrad and pure TextGrad arms keep this enabled "
            "so no MemRL reflection/proceduralization call is made."
        ),
    )
    automationbench_actor_include_trajectory: bool = Field(
        default=False,
        description=(
            "Include the historical source trajectory next to Q_TEXT in the "
            "AutomationBench actor prompt. The formal TextGrad arms disable this "
            "to test textual guidance without answer imitation."
        ),
    )
    automationbench_actor_include_assertions: bool = Field(
        default=False,
        description=(
            "Expose verifier assertion outcomes in actor-visible memory feedback. "
            "Keep this disabled for learner-only assertion ablations."
        ),
    )
    automationbench_actor_positive_memory_only: bool = Field(
        default=False,
        description=(
            "AutomationBench TextGrad only: keep every scored trajectory in the "
            "critic history but expose only memories at or above the configured "
            "partial-credit threshold to the actor."
        ),
    )
    automationbench_actor_memory_score_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum deterministic partial credit for actor-visible memory.",
    )
    automationbench_textual_live_retrieval: bool = Field(
        default=False,
        description=(
            "Use the global live Q_TEXT document index for AutomationBench actor "
            "retrieval before textual reranking."
        ),
    )
    automationbench_textual_task_dedup: bool = Field(
        default=True,
        description="Keep only the highest-ranked dense candidate per source task.",
    )
    healthbench_group_advantage_one_task_per_update: bool = Field(
        default=False,
        description=(
            "HealthBench group-advantage only: issue one critic update for one "
            "task's own recent rollout group, serial within each shared region."
        ),
    )
    healthbench_group_advantage_block_epochs: int = Field(default=4, ge=1, le=16)
    healthbench_group_advantage_direct_patch: bool = Field(
        default=False,
        description=(
            "Deprecated compatibility flag. Group advantage always sends "
            "axis_credit through the TextGrad axis-patch optimizer."
        ),
    )
    healthbench_group_advantage_all_sample_qtext: bool = Field(
        default=False,
        description=(
            "HealthBench group-advantage only: generate reward-blind Q_TEXT for "
            "all scored trajectories for critic-private comparison while keeping "
            "the positive-only actor-memory gate unchanged."
        ),
    )
    healthbench_best_memory_per_query: bool = Field(
        default=False,
        description=(
            "HealthBench trajectory-Q only: keep the highest environment "
            "clipped-score memory as the single live exact memory for each query."
        ),
    )
    healthbench_group_advantage_marginal_spread: float = Field(default=0.05, ge=0.0)
    healthbench_group_advantage_moderate_spread: float = Field(default=0.15, ge=0.0)
    healthbench_group_advantage_strong_spread: float = Field(default=0.4, ge=0.0)
    healthbench_axis_max_field_chars: int = Field(
        default=0,
        ge=0,
        description=(
            "Maximum characters per HealthBench axis criterion field. Set to 0 "
            "to disable the limit and semantic compaction."
        ),
    )
    healthbench_axis_compaction_max_attempts: int = Field(
        default=3,
        ge=1,
        description=(
            "Maximum semantic retries for an over-length or invalid HealthBench "
            "axis-field compaction. Text is never tail-truncated."
        ),
    )
    healthbench_axis_line_budget: int = Field(default=12, ge=4, le=40)
    healthbench_axis_max_deletions: int = Field(default=2, ge=1, le=8)
    healthbench_axis_protect_base: bool = Field(default=True)
    textual_force_region_update_at_epoch_end: bool = Field(
        default=False,
        description=(
            "At epoch end, retry one update for every region that produced "
            "memories but did not successfully change its critic."
        ),
    )
    textual_reeval_at_epoch_end: bool = Field(
        default=False,
        description=(
            "After all epoch-end critic updates, re-evaluate every stale memory "
            "inside each region whose textual critic changed."
        ),
    )
    reeval_every_updates: int = Field(default=3, ge=1)
    reeval_recent_limit: int = Field(
        default=64,
        ge=0,
        description="Only re-score the most recent stale memories; 0 means all.",
    )
    credit_gamma: float = Field(
        default=0.95,
        ge=0.0,
        le=1.0,
        description="Discount terminal reward backward across LLB interaction steps.",
    )
    max_signals_per_update: int = Field(default=32, ge=1)
    max_workers: int = Field(default=8, ge=1)
    gradient_memory: int = Field(default=2, ge=0)
    textgrad_max_tokens: int = Field(default=4096, ge=256)
    disable_thinking: bool = Field(
        default=False,
        description="Pass enable_thinking=false to compatible local Qwen servers.",
    )
    disable_actor_thinking: bool = Field(
        default=False,
        description="Also disable thinking for benchmark actor calls when the runner supports it.",
    )
    initial_dimensions: str = Field(
        default=(
            "Estimate eventual task success using prerequisite correctness, "
            "certainty of evidence, sufficiency of the reasoning plan, and "
            "efficiency without irreversible mistakes. Do not reward fluent "
            "wording or benchmark-specific surface patterns."
        )
    )


class MempConfig(BaseModel):
    """Main configuration class for the Memp system."""
    
    # Component configurations
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    automationbench: AutomationBenchConfig = Field(
        default_factory=AutomationBenchConfig
    )
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    rl_config: RLConfig = Field(default_factory=RLConfig)
    mem2skill: Mem2SkillConfig = Field(default_factory=Mem2SkillConfig)
    vpi: VPIConfig = Field(default_factory=VPIConfig)
    # Global settings
    project_name: str = Field(default="memp", description="Project name")
    version: str = Field(default="0.1.0", description="Project version")
    
    model_config = ConfigDict(extra="forbid")  # Don't allow extra fields
        
    @classmethod
    def from_yaml(cls, config_path: str) -> "MempConfig":
        """
        Load configuration from YAML file.
        
        Args:
            config_path: Path to YAML configuration file
            
        Returns:
            MempConfig instance
            
        Raises:
            FileNotFoundError: If config file doesn't exist
            ValueError: If config format is invalid
        """
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                config_data = yaml.safe_load(f)
            
            if config_data is None:
                config_data = {}
                
            return cls(**config_data)
            
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML format in {config_path}: {e}")
        except Exception as e:
            raise ValueError(f"Error loading configuration from {config_path}: {e}")
    
    @classmethod
    def from_json(cls, config_path: str) -> "MempConfig":
        """
        Load configuration from JSON file.
        
        Args:
            config_path: Path to JSON configuration file
            
        Returns:
            MempConfig instance
        """
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                config_data = json.load(f)
            
            return cls(**config_data)
            
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON format in {config_path}: {e}")
        except Exception as e:
            raise ValueError(f"Error loading configuration from {config_path}: {e}")
    
    def to_yaml(self, output_path: str) -> None:
        """
        Save configuration to YAML file.
        
        Args:
            output_path: Path to save YAML configuration
        """
        config_dict = self.model_dump()
        
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)
    
    def to_json(self, output_path: str, indent: int = 2) -> None:
        """
        Save configuration to JSON file.
        
        Args:
            output_path: Path to save JSON configuration
            indent: JSON indentation level
        """
        config_dict = self.model_dump()
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=indent)
    
    def get_strategy_config(self):
        """Get strategy configuration for MemoryService."""
        from ..service.strategies import StrategyConfiguration
        
        return StrategyConfiguration.from_strings(
            build=self.memory.build_strategy,
            retrieve=self.memory.retrieve_strategy,
            update=self.memory.update_strategy
        )
    
    def validate_paths(self) -> None:
        """
        Validate that all specified paths exist.

        Raises:
            FileNotFoundError: If required paths don't exist
        """
        pass
    
    def __str__(self) -> str:
        """String representation of the configuration."""
        strategy_str = f"{self.memory.build_strategy}+{self.memory.retrieve_strategy}+{self.memory.update_strategy}"
        return f"MempConfig(strategy={strategy_str}, llm={self.llm.model}, embedding={self.embedding.model})"
