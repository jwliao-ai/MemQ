# SwanLab experiment tracking

New AutomationBench and BFCL experiments use SwanLab by default. The runner
initializes one SwanLab run per benchmark run, uploads a redacted configuration,
and records epoch-level train, evaluation, token-usage, and cost scalars with an
explicit epoch step.

Authenticate once on every machine that launches online runs:

```bash
swanlab login
```

Enter the API key interactively. Do not place it in a tracked YAML file, shell
script, command log, or result directory.

The relevant experiment configuration is:

```yaml
experiment:
  logger: swanlab
  swanlab_project: AutomationBench-Memory  # BFCL uses BFCL-Memory
  swanlab_workspace: null
  swanlab_mode: online
  swanlab_run_id: null
  swanlab_resume: never
```

For a disconnected smoke test, set `swanlab_mode: offline`. SwanLab stores the
run below the experiment result directory and prints the corresponding
`swanlab sync ...` command. Offline mode does not populate the cloud dashboard
until that command is run.

To resume a SwanLab run together with an experiment checkpoint, set its existing
run ID and allow or require resumption:

```yaml
  swanlab_run_id: <existing-run-id>
  swanlab_resume: allow  # or must
```

The local JSON metrics and checkpoint `COMMITTED.json` files remain the source
of truth; SwanLab is an additional tracking sink and does not change learning or
checkpoint semantics.
