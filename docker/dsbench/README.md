# DSBench runtime

Build the CPU runtime used by the DSBench data-analysis runner:

```bash
docker build --network host -t memq-dsbench:py310 docker/dsbench
```

Run the checkout and processed-data smoke test:

```bash
docker run --rm \
  --network none \
  --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=512m \
  -v /path/to/DSBench:/workspace/dsbench:ro \
  -v "$PWD/docker/dsbench/smoke_test.py:/workspace/smoke_test.py:ro" \
  memq-dsbench:py310 \
  python /workspace/smoke_test.py
```

On Docker hosts with complete cgroup support, add `--memory`, `--cpus`, and
`--pids-limit`. The nested Docker daemon on MX-MemQ does not expose the
required cgroup files, so the MemQ scheduler must limit task concurrency there.

The image contains no API keys. Pass credentials only as runtime environment
variables when an agent needs model access.
