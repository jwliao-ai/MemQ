# MemQ: Integrating Q-Learning into Self-Evolving Memory Agents over Provenance DAGs

[![arXiv](https://img.shields.io/badge/arXiv-2505.XXXXX-b31b1b.svg)](https://arxiv.org/abs/2505.XXXXX)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

Episodic memory allows LLM agents to accumulate and retrieve experience, but current methods treat each memory independently—evaluating retrieval quality in isolation without accounting for the dependency chains through which memories enable the creation of future memories.

**MemQ** applies TD(λ) eligibility traces to memory Q-values, propagating credit backward through a **provenance DAG** that records which memories were retrieved when each new memory was created. Credit weight decays as (γλ)^d with DAG depth d, replacing temporal distance with structural proximity.

<p align="center">
  <img src="framework_overview.png" width="90%" alt="MemQ Framework Overview">
</p>

## Key Features

- **No Weight Updates**: Frozen LLM backbone — all learning happens through Q-value updates on episodic memories
- **Provenance DAG**: Tracks memory creation dependencies for multi-step credit assignment
- **TD(λ) Eligibility Traces**: Propagates credit backward through memory chains, not just single-step updates
- **EC-MDP Formalization**: Exogenous-Context MDP that factors state into an exogenous task stream and endogenous memory store
- **Q-Integrated Retrieval**: Two-phase retrieval with locality filtering followed by Q-guided ε-greedy selection

## Algorithm

<p align="center">
  <img src="algorithm_box.png" width="75%" alt="MemQ Algorithm">
</p>

## Results

MemQ achieves the highest success rate on all six benchmarks in both generalization evaluation and runtime learning evolving.

### Generalization Evaluation on Held-out Test Tasks

<p align="center">
  <img src="evaluation_results_on_held_out_test_tasks.png" width="90%" alt="Evaluation Results">
</p>

### Runtime Learning Results

<p align="center">
  <img src="runtime_learning_results.png" width="90%" alt="Runtime Learning Results">
</p>

## Installation

```bash
pip install -e .
```

Or with development dependencies:

```bash
pip install -e ".[dev]"
```

## Quick Start

1. **Copy a template config** and fill in your API credentials:

```bash
cp configs/llb_template.yaml configs/my_experiment.local.yaml
# Edit the file: set api_key, base_url, model, etc.
```

2. **Run an experiment**:

```bash
# Lifelong Agent Bench (OS Interaction)
python run/run_llb.py --config configs/my_experiment.local.yaml

# GPQA (Graduate-level QA)
python run/run_gpqa.py --config configs/gpqa_template.yaml

# BFCL (Function Calling)
python run/run_bfcl.py --config configs/bfcl_template.yaml

# ERQA (Embodied Reasoning)
python run/run_erqa.py --config configs/erqa_template.yaml

# MMMU (Multimodal)
python run/run_mmmu.py --config configs/mmmu_template.yaml

# LiveCodeBench
python run/run_lcb.py --config configs/lcb_template.yaml
```

## Algorithm Variants

Configure via `experiment.algorithm` in YAML configs:

| Algorithm | Description |
|-----------|-------------|
| `memq` | **MemQ** — TD(λ) eligibility traces + per-task Q updates over provenance DAG |
| `memrl` | MemRL — Single-step Q-value updates per task (γ=0 baseline) |
| `self_rag` | Self-RAG — Adaptive retrieval with self-reflection |
| `rag` | RAG — Standard similarity-based retrieval |
| `memp` | MemP — Memory-only proceduralization (no RL) |

## Architecture

```
memq/
├── agent/          # LLM agent (frozen backbone)
├── configs/        # Pydantic configuration models
├── providers/      # LLM & Embedding provider interfaces
├── service/        # Core memory service
│   ├── memory_service.py   # Build → Retrieve → Update loop
│   ├── memory_store.py     # In-memory vector store with Q-values
│   ├── value_driven.py     # Q-guided ε-greedy selection
│   ├── builders.py         # Proceduralization / trajectory → memory
│   ├── retrievers.py       # Locality filtering + scoring
│   └── updater.py          # Reflection-based update strategies
├── run/            # Benchmark runners
└── *_eval/         # Benchmark-specific adapters
```

### Core Loop

1. **Retrieve**: Locality filter (cosine similarity ≥ θ) → Q-guided ε-greedy top-k selection
2. **Act**: Frozen LLM generates trajectory conditioned on retrieved memories
3. **Build**: Compress trajectory into new episodic memory (proceduralization or reflection)
4. **Update**: Compute TD error, BFS backward through provenance DAG, accumulate ΔQ with (γλ)^d decay

## Key Hyperparameters

| Parameter | Description | Typical Range |
|-----------|-------------|---------------|
| `alpha` | Q-learning rate | 0.1–0.5 |
| `gamma` | Discount factor (structural horizon) | 0.3–0.8 |
| `trace_lambda` | Eligibility trace decay | 0.5–0.9 |
| `topk` | Number of memories to retrieve | 3–10 |
| `weight_sim` | Similarity weight in hybrid scoring | 0.3–1.0 |
| `weight_q` | Q-value weight in hybrid scoring | 0.0–0.7 |
| `epsilon` | Exploration probability | 0.0–0.2 |

## Benchmarks

| Benchmark | Domain | Task Type |
|-----------|--------|-----------|
| [LLAB](https://github.com/zhangxjohn/LifelongAgentBench) | OS Interaction / Database | Multi-step interactive |
| [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html) | Function Calling | Multi-turn API calls |
| [GPQA](https://github.com/idavidrein/gpqa) | Science QA | Expert-level reasoning |
| [ERQA](https://embodied-rag.github.io/) | Embodied Reasoning | Visual + spatial |
| [MMMU](https://mmmu-benchmark.github.io/) | Multimodal Understanding | Image + text |
| [LiveCodeBench](https://livecodebench.github.io/) | Code Generation | Programming |

## Citation

```bibtex
@article{liao2025memq,
  title={MemQ: Integrating Q-Learning into Self-Evolving Memory Agents over Provenance DAGs},
  author={Liao, Junwei and Shi, Haoting and Zhou, Ruiwen and Wang, Jiaqian and Zhang, Shengtao and Zhang, Wei and Zhang, Weinan and Wen, Ying and Li, Zhiyu and Xiong, Feiyu and Tang, Bo and Wen, Muning},
  journal={arXiv preprint arXiv:2505.XXXXX},
  year={2025}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
