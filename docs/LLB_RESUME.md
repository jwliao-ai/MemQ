# LLB OS Resume Protocol

## Guarantee

The resume boundary is a fully committed epoch. A forced container shutdown can
lose work from the current epoch, but it must not duplicate or partially apply
memory writes from an earlier committed epoch.

Batch-exact resume is intentionally not claimed. TextGrad's pending regional
signals contain live computation graphs that cannot be safely serialized. On
resume, the current uncommitted epoch is replayed and a warning is logged.

`batch_journal.jsonl` records durable `STARTED` and `COMMITTED` events with the
ordered task IDs and their SHA-256. An unmatched `STARTED` event identifies the
exact batch interrupted by a shutdown; it is diagnostic evidence, not a state
checkpoint.

## Checkpoint Transaction

An epoch becomes resumable only after all of these exist:

1. Memory snapshot: `snapshot/<epoch>/vectors.npy` and `payloads.json`
2. Memory caches and `snapshot_meta.json`
3. Runner metrics and cumulative compatibility counters
4. VPI critic snapshot: `vpi/vpi_critic_epoch_<epoch>.json`
5. Final atomic marker: `snapshot/<epoch>/COMMITTED.json`

The marker is written last with `os.replace`. A shutdown before that point
leaves an uncommitted checkpoint that automatic resume will skip.

## Consistency Contract

New checkpoints record a resume contract containing the dataset SHA-256,
algorithm, seed, epoch count, batch size, max steps, retrieval K, dataset ratio,
task limit, and complete VPI configuration. Resume aborts if this contract does
not match the current configuration.

Older checkpoints without the contract are accepted only after structural file
validation and emit a legacy-checkpoint warning.

## Commands

Resume one run directly:

```bash
./run/llb_with_muxi_docker.sh \
  --config configs/<config>.yaml \
  --resume-run-dir results/llb/exp_<experiment>_<timestamp>
```

Resume both Q_TEXT A/B runs from each latest matching result directory:

```bash
./run/start_llb_os_qtext_gradient_ab_20epoch.sh resume
```

Always restore `8001`, `8003`, `8004`, and TCP Docker port `23750` before
resuming. Remove only stale OS containers whose `os_pipeline_owner_pid` belongs
to a dead process.
