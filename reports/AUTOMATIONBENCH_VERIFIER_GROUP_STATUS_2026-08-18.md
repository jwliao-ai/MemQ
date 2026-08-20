# AutomationBench MemRL + TextGrad: Verifier Group Status

Updated: 2026-08-18 (Asia/Shanghai)

## Scope

This note records the public-safe implementation status and aggregate results for
the current AutomationBench verifier-reflection experiment. It intentionally
excludes local configs, credentials, raw trajectories, assertion parameters,
logs, and checkpoints.

Branch: `codex/automationbench-textgrad`

Remote implementation before the review fix: `1ce469a`

Current run:

`automationbench_memrl_textgrad_rerank_verifier_relaxed_group_k20_96x24_e5_seed42_20260818_v2`

## Current Contract

1. Dense Top-8 live retrieval, task-ID deduplication, LLM reranking, then Top-3.
2. No exact-task slot is pinned and same-task memories are not excluded.
3. Actor memory contains Q_TEXT, historical evaluator feedback, and the full
   historical trajectory.
4. Q_TEXT forward evaluation remains reward-blind.
5. Group TextGrad uses the current trajectory plus up to three uniformly sampled
   prior trajectories from the same task history, ordered chronologically.
6. Group evidence includes partial credit, assertion results, and public execution
   diagnostics, but excludes retrieved-memory bodies.
7. One `TGD.step()` optimizes the complete regional criterion. The optimizer has
   `gradient_memory=0`; task groups are serial within a region.
8. `automationbench_group_history_size=0` retains the full same-task history.
9. The run uses 96 train tasks, 24 held-out tasks, five epochs, and K=20.

## E0 Result

E0 committed all 96 training tasks. Group critic updates are correctly absent at
E0 because each task has only one trajectory.

| Metric | E0 |
| --- | ---: |
| Completed tasks | 96 / 96 |
| Strict success | 6 / 96 (0.0625) |
| Average partial credit | 0.347943 |
| Average steps | 30.1563 |
| Average steps on success | 27.5 |
| Success-conditioned step efficiency | 0.45 |
| Aborted tasks | 0 |
| Actor input tokens | 80,170,121 |
| Actor output tokens | 843,907 |
| Wall time | 1,509.8 s |
| Actor memories after E0 | 36 |
| Group critic attempts | 0 |

The textual reranker was invoked for all 96 tasks but selected zero memories at
E0, which is expected before the run has populated usable live memories.

## Live Run Health After E0

The process remained alive while E1 was in progress. At the review checkpoint,
the launch log contained:

| Event | Count |
| --- | ---: |
| HTTP 429 entries | 65 |
| HTTP 400 entries | 0 |
| HTTP 502 / 503 entries | 0 / 0 |
| Retry exhausted | 0 |
| Traceback | 0 |
| Reranker prompts over 1,000,000 characters | 36 |

The retry policy was recovering from the observed 429s, so no incomplete epoch
had been committed. The untruncated million-character reranker prompts are still
a material cost, latency, and provider-compatibility risk and should be treated as
an implementation issue rather than an algorithmic result.

## Earlier Random-History Smoke

The earlier 24-train / 6-held-out smoke used an older contract and is not directly
comparable to the current verifier run. It established only that the random-history
mechanism executes end to end.

| Epoch | Train success | Train partial credit | Held-out success | Held-out partial credit |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 2/24 | 0.4830 | 2/6 | 0.6329 |
| 1 | 2/24 | 0.6247 | 2/6 | 0.7596 |
| 2 | 4/24 | 0.6797 | 2/6 | 0.6611 |
| 3 | 3/24 | 0.7006 | 2/6 | 0.6391 |
| 4 | 5/24 | 0.7121 | 2/6 | 0.4562 |

The held-out sample is too small for a scientific claim.

## Independent Review Findings

Claude and Codex independently traced the implementation. The following findings
were reproduced against the live code and E0 artifact.

### 1. Verifier mode is an oracle-reflection ablation

`benchmark_assertions[*].params` contains target values such as expected fields,
recipients, labels, and state values. The current actor prompt deliberately renders
this historical feedback. Retrieval also permits a task to retrieve its own prior
memory. Consequently, later training epochs may replay same-task verifier targets.

This behavior matches the requested verifier mode, but it means:

- training curves are not public-feedback or leaderboard-comparable results;
- improvements can combine reflection, answer replay, and oracle target reuse;
- held-out performance on disjoint task IDs is the meaningful generalization test;
- a future public-only arm must omit assertion parameters or exclude same-task
  memories to isolate transferable reflection.

E0 is unaffected because no prior textual memory was selected.

### 2. A residual validator contradicted the relaxed contract

The production prompt had removed the restriction against task-specific criterion
updates, but `contains_automationbench_private_feedback()` still rejected any
updated criterion containing labels such as `partial_credit`, `task_id`, or
`benchmark_assertions`. The unified update caught that exception and reverted the
criterion, so a legitimate update could become a recorded critic failure/no-op.

The review fix removes this keyword-based hard rejection. Structural criterion
validation and optimizer failure accounting remain active. This change affects
future processes only; it does not modify the already running process.

### 3. Reviewed invariants that hold

- Full history is retained when `automationbench_group_history_size=0`.
- The current trajectory is always included in a sampled group.
- A group contains at most four trajectories from one task.
- Retrieved-memory bodies are absent from TextGrad evidence.
- The complete regional criterion is the sole optimization variable.
- Each task-group update performs one `TGD.step()`.
- Cross-task optimizer gradient memory is disabled.
- Same-region task groups are applied serially.

## Interpretation Boundary

Do not use the current E0 score to judge Group TextGrad: no group update has happened
yet. Do not use later training gains as pure evidence of transferable reflection
without separating same-task verifier replay. Report the held-out trajectory and
critic telemetry alongside training scores.

The current run remains useful as an explicitly labeled **Verifier/Oracle
Reflection** experiment. It is not the clean public-only MemRL baseline.
