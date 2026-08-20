FROM python:3.13-slim

ARG AUTOMATIONBENCH_REF=4a8e1061254004d9dac807054eed33fad7d1ff14

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir \
    "automation-bench @ git+https://github.com/zapier/AutomationBench.git@${AUTOMATIONBENCH_REF}"

WORKDIR /workspace/MemQ
COPY . /workspace/MemQ
RUN python -m pip install --no-cache-dir -e ".[dev]"

ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "run/run_automationbench.py"]
