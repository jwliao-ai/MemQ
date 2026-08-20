# HealthBench Hard VPI Implementation

## Formal contract

- Training set: 600 unique Hard prompts; held-out 400 are never loaded.
- Runtime learning: 20 epochs, task batch size 100, six batches per epoch.
- Routing: fixed K-means manifest, K=200, seed=42, all regions non-empty.
- Critic signal batch: four memories from the same region.
- Epoch end: each region's remaining one to three signals is updated directly.
- Q is reward-blind text only. Health memories do not store numeric `q_value` or
  Boolean `success` fields.
- Official PyPI `textgrad==0.1.8` is loaded from site-packages. The launcher
  changes to `/tmp` before Python starts so the repository's legacy vendored
  package cannot shadow it.

## API assignment

```text
8000 actor
8004 one-call all-rubric grader
8000 Q_TEXT, textual TD, TextGrad optimizer, reranker (shared with actor by phase)
8001 embeddings
```

Task batch size and API concurrency are separate. This run uses 100 actor
inflight requests for the actor phase and 100 grader inflight requests for the
grader phase, each against a different server.
Q_TEXT, textual TD, and cross-region update jobs also use up to 100 total
workers over the same two-server pool.

## Persistence and resume

Actor and grader results are persisted per prompt. After every 100-prompt batch,
Q_TEXT, textual TD, memory IDs, critic telemetry, the complete MemoryStore, the
regional critic state, and pending one-to-three-signal region queues are saved.
Only then is `checkpoints/epoch_N/batch_M/COMMITTED.json` written.

On restart, the runner loads the latest COMMITTED batch and starts from the next
batch. An uncommitted batch is replayed from cached actor/grader outputs. Memory
IDs are deterministic by `(epoch, prompt_id)`, and partial batches are rejected
before commit.

At epoch end, partial region queues are flushed, changed regions' live latest
Q_TEXT memories are refreshed in parallel, and the epoch COMMITTED marker is
written. If epoch 1 exceeds 60 minutes, the run stops after that committed epoch.

## Commands

```bash
ROOT=/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/memrl2
PY=/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/.venvs/healthbench-vpi/bin/python

cd /tmp
$PY $ROOT/tests/official_textgrad_smoke.py
$PY $ROOT/run/run_healthbench.py \
  --config $ROOT/configs/vpi_healthbench_hard_k200_20epoch.yaml \
  --preflight

$ROOT/run/start_healthbench_vpi_k200_20epoch.sh
$ROOT/run/start_healthbench_vpi_k200_20epoch.sh status
```

The existing LLB experiment keeps 8003 exclusively. HealthBench does not use or
restart that tunnel.
