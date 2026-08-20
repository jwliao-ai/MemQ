# VPI + TextGrad in MemQ

This integration adds `algorithm: vpi` without changing the existing `memq`,
`memrl`, `rag`, `self_rag`, or `memp` behavior.

For GPQA, the existing runner still owns dataset loading, prompts, frozen actor
calls, answer parsing, validation, and checkpoints. `VPIController` owns only:

1. fixed embedding-region routing;
2. regional value estimation;
3. `advantage = terminal_reward - V(task)`;
4. thresholded, append-only reflection memory insertion;
5. TextGrad updates of each regional natural-language criterion;
6. stale memory re-evaluation.

VPI values are stored in the existing `metadata.q_value` field so MemQ's mature
`similarity + q_value` retrieval code can be reused. Under `algorithm: vpi`, the
numeric MemRL and MemQ TD update branches are not executed. The field is a
storage/retrieval compatibility alias, not a second learning rule.

The vendored `textgrad/` package comes from the existing `mrl-textgrad` project.
`ProviderTextGradEngine` adapts MemQ's OpenAI-compatible provider, so the same
Qwen chat endpoint can perform value judgments, textual backward feedback, and
TextGrad optimizer steps.

For Qwen/SGLang, `vpi.disable_thinking` keeps JSON and TextGrad optimizer calls
structured. `vpi.disable_actor_thinking` is a separate smoke/debug option; leave
it false when the benchmark should retain the model's reasoning mode. Memory and
regional critic snapshots are restored together when a VPI checkpoint is found.

Smoke configuration:

```bash
python run/run_gpqa.py --config configs/vpi_gpqa_smoke.yaml
```

GPQA is the one-step compatibility path. LLB OS is integrated as a multi-step
path: each assistant action receives a pre-action value estimate, terminal
reward is discounted backward with `vpi.credit_gamma`, and the largest absolute
step advantage selects the single reflection written for that episode.

LLB region selection and smoke commands:

```bash
python run/analyze_vpi_regions.py \
  --config configs/vpi_llb_os_smoke.yaml \
  --output-dir results/llb/vpi_region_analysis_os_train

run/llb_with_muxi_docker.sh --config configs/vpi_llb_os_smoke.yaml
```

The OS and DB tasks require a reachable Docker daemon because every task runs
inside an isolated benchmark container. The runner fails before router fitting
when neither `/var/run/docker.sock` nor a working `DOCKER_HOST` is available.
It never runs OS benchmark commands directly in the host experiment container.
`run/llb_with_muxi_docker.sh` restores the current muxi Docker socket tunnel,
checks the daemon and `local-os/default` image, activates the isolated Python
runtime, and then launches the normal LLB entry point.

Each VPI run writes these audit artifacts under its `vpi/` directory:

- `region_report.json` and `region_assignments.jsonl`: exact runtime routing;
- `critic_prompts.jsonl`: full value, reflection, gradient, optimizer, and
  memory-score prompts and responses;
- `critic_evolution.jsonl`: criterion before/after text and unified diffs;
- `retrieval_outcomes.jsonl`: memory value versus observed downstream success.

Each memory stores the detailed `metadata.vpi_value_packet` with correctness,
transferability, applicability, risk, evidence, retrieval guidance, failure
modes, and overall score. The score remains mirrored to `metadata.q_value` for
the existing hybrid retriever. Retrieval success/failure counters and empirical
success rate are updated in place, while aggregate Brier score and Pearson
correlation are reported by the controller.
