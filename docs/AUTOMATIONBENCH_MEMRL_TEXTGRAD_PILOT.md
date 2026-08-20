# AutomationBench MemRL + TextGrad Pilot

## Objective

Run a small, reproducible AutomationBench experiment that combines MemRL's
reward-aware episodic memory with a regional TextGrad critic. The pilot uses all
six public domains, 96 train tasks, 24 held-out tasks, five epochs, and 20 critic
regions.

`K=20` means **20 regional TextGrad critics**. Actor memory retrieval remains
Top-3 (`memory.k_retrieve=3`). These are different hyperparameters.

## Fixed Split

The split is deterministic under seed 42:

- sales: 16 train, 4 held-out
- marketing: 16 train, 4 held-out
- operations: 16 train, 4 held-out
- support: 16 train, 4 held-out
- finance: 16 train, 4 held-out
- hr: 16 train, 4 held-out

The runner writes every selected task ID and the per-domain counts to
`split_manifest.json`. Before learning or committing an epoch, it rejects
missing, duplicated, or unexpected task outputs. Held-out evaluation is frozen:
its before/after learning-state fingerprints must match.

## State, Signals, And Memory

For task `i` at epoch `e`, the actor retrieves three memories by the existing
MemRL score:

```text
retrieval_score(m, q) = weight_sim * similarity(m, q)
                      + weight_q   * normalized_Q(m)
```

The environment returns the public outcome vector:

```text
r = (exact_success, partial_credit, success_conditioned_step_efficiency,
     public tool errors, action/mutation summaries)
```

`success_conditioned_step_efficiency = 1 - steps/max_steps` only when
`exact_success=1`; it is null on failure. This prevents a zero-action policy from
earning an efficiency reward. Hidden assertions, expected values, and target
states are never exposed to reflection, Q_TEXT, TextGrad, or actor memory.

Each training trajectory produces two complementary objects:

1. **MemRL experience**: an exact-success procedure or a failure reflection
   grounded in partial credit and public tool evidence. Retrieved-memory numeric
   Q values are updated by strict success/failure.
2. **Reward-blind Q_TEXT**: the current regional critic evaluates the public
   query and trajectory without seeing reward or verifier data.

The actor receives one combined memory rather than two competing memory rows:

```text
TEXTUAL GUIDANCE (reward-blind):
<Q_TEXT>

MEMRL EXPERIENCE:
<procedure or failure reflection>
```

The VPI controller therefore generates and caches Q_TEXT but is forbidden from
writing an additional Q_TEXT-only actor memory.

## Group TextGrad Update

The pilot uses task-local temporal groups. The history window for task `i` is:

```text
G_i,e = latest min(e + 1, 4) trajectories for the same task
```

E1 has only one trajectory and performs no Group update. E2, E3, and E4 onward
use windows of 2, 3, and 4 trajectories respectively. For every eligible task,
one TGD step receives:

```text
query once
+ 2..4 * (public trajectory, complete reward-blind Q_prev, public outcome vector)
+ current complete regional criterion
-> updated regional criterion
```

The critic sees retrieved memory IDs only in audit metadata, never memory
bodies. It compares raw public outcomes directly; there is no standalone
`axis_credit` compression call and no precomputed advantage. Zero-spread groups
may explicitly abstain but are still presented to TGD.

Tasks mapped to the same region update serially and each reads the criterion
after the prior task's accepted update. Different regions can update in
parallel. A failed critic call is an audited no-op and does not invalidate an
otherwise complete actor epoch.

## Causal Interpretation

This pilot tests whether adding a learned regional reflection criterion to
standard MemRL memory improves held-out task completion, partial progress, or
successful-step efficiency. It does not isolate Group from Single TextGrad;
that requires a matched Single arm after this integration pilot is healthy.

The temporal group is not a same-state GRPO group: memories and criteria can
change across epochs. The intended hypothesis is temporal credit assignment
over an evolving agent, not an unbiased on-policy advantage estimator. The
audit retains retrieval IDs per rollout so this confound can be measured.

## Acceptance And Reporting

For every train and held-out checkpoint report:

- exact success and partial credit overall and by domain;
- average steps, successful-only average steps, and successful-only efficiency;
- task completeness and aborted count;
- memory count, Q diagnostics, and retrieval provenance;
- Group eligible/attempted/changed/no-op/failed counts and version widths;
- actor, memory/critic, and embedding token usage;
- held-out state fingerprint.

The pilot is valid only if all train and held-out task sets are complete, the
split is exactly 16/4 per domain, held-out state does not mutate, actor memories
contain exactly one combined MemRL+TextGrad representation, and critic prompts
contain no hidden verifier state or retrieved memory bodies.

