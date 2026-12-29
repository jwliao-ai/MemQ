# MemQ: Integrating Q-Learning into Self-Evolving Memory Agents over Provenance DAGs

> **Note:** This repository is also maintained at [SII-MemQ/MemQ](https://github.com/SII-MemQ/MemQ). If you find this work useful, please consider starring both repositories!

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027%20Accepted-4b44ce.svg)](https://iclr.cc/)
[![arXiv](https://img.shields.io/badge/arXiv-2605.08374-b31b1b.svg)](https://arxiv.org/abs/2605.08374)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

> **News:** **MemQ** has been accepted to **ICLR 2027**! All tables and algorithm descriptions below have been updated to match the ICLR 2027 camera-ready version.

Episodic memory allows LLM agents to accumulate and retrieve experience, but current methods typically evaluate each memory in isolation, overlooking the dependency chains through which memories enable the creation of future memories.

**MemQ** formalizes this setting as an **Exogenous-Context MDP (EC-MDP)** and applies TD($\lambda$) eligibility traces to memory Q-values, propagating credit backward through a **provenance DAG** that records which memories were retrieved when each new memory was created. Credit weight decays as $(\gamma\lambda)^d$ with DAG depth $d$, replacing temporal distance with structural proximity.

<p align="center">
  <img src="framework_overview.png" width="90%" alt="MemQ Framework Overview">
</p>

## Key Features

- **No Weight Updates**: Frozen LLM backbone — all learning happens through Q-value updates on episodic memories
- **EC-MDP Formalization**: Decouples exogenous task arrivals from endogenous memory evolution, with first-order per-memory value decomposition
- **Provenance DAG & Every-Path Credit Assignment**: Tracks memory-creation dependencies and propagates TD errors along every backward provenance path with $(\gamma\lambda)^d$ decay (provable fixed-DAG convergence at $\le 0.29\text{ s/epoch}$ and $0.65\text{ MiB}$ overhead)
- **Q-Integrated Retrieval**: Two-phase retrieval with locality filtering followed by Q-guided $\varepsilon$-greedy selection
- **Higher Accuracy, Lower Token & API Cost**: Transfers across unseen challenges and benchmarks, prevents early-memory retrieval lock-in, and reduces DSBench training tokens by 11.2% and API cost by 12.7% vs. MemRL

## Algorithm

<p align="center">
  <img src="algorithm_box.png" width="80%" alt="MemQ Algorithm">
</p>

## Results (ICLR 2027 Camera-Ready)

All entries below are **mean ± sample SD over 3 seeds** (success rate, %). Best results are in **bold**; second-best are <u>underlined</u>. Approximate 95% confidence intervals are reported for group averages.

### 1. Held-out Evaluation on Interaction, Code-Generation, and Agentic Benchmarks

Across five interaction, code-generation, and agentic benchmarks, **MemQ** improves average held-out success rate by **+2.53 pp** over the strongest baseline (MemP).

| Benchmark | Domain | Backbone | No Mem. | RAG | Self-RAG | Mem0 | MemP | MemRL | **MemQ** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LLAB** | OS Interaction | `GPT-4o-mini` | 66.89 ± 1.26 | 68.89 ± 0.38 | 70.45 ± 0.39 | 70.00 ± 0.67 | 71.11 ± 0.38 | <u>74.44 ± 1.02</u> | **74.67 ± 0.67** |
| **LiveCodeBench** | Coding | `Gemma-4-E4B-it` | 44.76 ± 2.29 | <u>50.48 ± 1.65</u> | 49.52 ± 1.65 | 47.62 ± 1.65 | 49.52 ± 1.65 | 45.71 ± 2.86 | **51.43 ± 2.86** |
| **BFCL** | Function Call | `Qwen3.5-35B-A3B` | 56.71 ± 1.71 | 55.45 ± 2.62 | 60.07 ± 2.49 | 54.79 ± 1.68 | <u>61.39 ± 0.99</u> | 60.07 ± 2.29 | **62.38 ± 1.71** |
| **DSBench** | Data Science | `DeepSeek-v4-flash-0731` | 43.97 ± 0.70 | 41.09 ± 1.79 | 43.97 ± 2.28 | <u>45.40 ± 0.50</u> | 44.54 ± 3.98 | 42.53 ± 0.99 | **47.70 ± 0.50** |
| **AutomationBench** | Workflow Auto. | `DeepSeek-v4-flash-0731` | 30.28 ± 1.74 | 41.25 ± 1.77 | 39.58 ± 0.59 | 33.33 ± 2.36 | 41.67 ± 2.36 | <u>43.17 ± 2.36</u> | **44.69 ± 2.36** |
| **Average** *(95% CI)* | — | — | 48.52<br><sub>[47.54, 49.51]</sub> | 51.43<br><sub>[50.33, 52.53]</sub> | 52.72<br><sub>[51.63, 53.80]</sub> | 50.23<br><sub>[49.26, 51.20]</sub> | <u>53.65</u><br><sub>[52.09, 55.20]</sub> | 53.18<br><sub>[51.93, 54.44]</sub> | **56.17**<br><sub>**[54.98, 57.37]**</sub> |

### 2. Runtime Learning Results (Final SR & Cumulative SR)

**MemQ** outperforms the strongest baseline (MemRL) by **+4.23 pp** in average Final SR and **+2.13 pp** in average Cumulative Success Rate (CSR, fraction of tasks solved at least once).

| Benchmark | Metric | Backbone | No Mem. | RAG | Self-RAG | Mem0 | MemP | MemRL | **MemQ** |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LLAB** | Final SR | `GPT-4o-mini` | 63.60 ± 0.28 | 65.20 ± 1.14 | 62.33 ± 0.62 | 62.53 ± 0.25 | 76.07 ± 0.52 | <u>77.13 ± 0.68</u> | **80.34 ± 2.22** |
| | CSR | | -- | 68.47 ± 0.84 | 75.27 ± 0.74 | 78.40 ± 0.43 | 79.27 ± 0.52 | <u>80.80 ± 0.91</u> | **82.27 ± 1.88** |
| **LiveCodeBench** | Final SR | `Gemma-4-E4B-it` | 47.14 ± 1.43 | 51.96 ± 2.11 | 45.89 ± 2.78 | 49.52 ± 1.68 | 53.04 ± 0.78 | <u>58.93 ± 0.62</u> | **64.76 ± 1.49** |
| | CSR | | -- | 57.38 ± 0.89 | 65.00 ± 2.42 | 56.19 ± 0.34 | 55.48 ± 0.89 | <u>66.19 ± 1.47</u> | **69.76 ± 2.18** |
| **BFCL** | Final SR | `Qwen3.5-35B-A3B` | 54.52 ± 1.30 | 55.28 ± 2.31 | 64.91 ± 0.78 | 57.37 ± 0.83 | 65.91 ± 1.20 | <u>71.27 ± 0.47</u> | **75.04 ± 0.31** |
| | CSR | | -- | 70.77 ± 0.31 | 80.99 ± 1.33 | 73.62 ± 1.28 | 80.15 ± 1.14 | <u>85.85 ± 1.44</u> | **86.43 ± 1.13** |
| **DSBench** | Final SR | `DeepSeek-v4-flash-0731` | 58.36 ± 1.03 | 66.38 ± 4.54 | 63.81 ± 2.33 | 66.19 ± 1.75 | 64.67 ± 1.72 | <u>68.00 ± 0.58</u> | **71.52 ± 0.44** |
| | CSR | | -- | 82.38 ± 3.06 | <u>88.29 ± 0.29</u> | 87.43 ± 0.29 | 83.43 ± 2.23 | 86.76 ± 1.15 | **88.67 ± 1.00** |
| **AutomationBench** | Final SR | `DeepSeek-v4-flash-0731` | 28.75 ± 0.42 | 46.46 ± 1.30 | 44.79 ± 1.77 | 46.56 ± 0.64 | 58.96 ± 0.59 | <u>61.01 ± 1.03</u> | **65.83 ± 1.53** |
| | CSR | | -- | 50.63 ± 0.81 | 58.02 ± 1.15 | <u>65.60 ± 1.83</u> | 63.33 ± 0.21 | 64.17 ± 0.93 | **67.29 ± 1.84** |
| **Average** *(95% CI)* | **Final SR** | — | 50.47<br><sub>[49.86, 51.09]</sub> | 57.06<br><sub>[55.30, 58.81]</sub> | 56.35<br><sub>[55.17, 57.52]</sub> | 56.43<br><sub>[55.67, 57.20]</sub> | 63.73<br><sub>[63.05, 64.41]</sub> | <u>67.27</u><br><sub>[66.84, 67.69]</sub> | **71.50**<br><sub>**[70.59, 72.40]**</sub> |
| | **CSR** | — | -- | 65.93<br><sub>[64.68, 67.17]</sub> | 73.51<br><sub>[72.57, 74.45]</sub> | 72.25<br><sub>[71.51, 72.98]</sub> | 72.33<br><sub>[71.46, 73.20]</sub> | <u>76.75</u><br><sub>[76.05, 77.46]</sub> | **78.88**<br><sub>**[77.89, 79.88]**</sub> |

### 3. Cross-Benchmark Transfer, Token/Cost Efficiency, and One-Pass Learning

#### Cross-Benchmark Transfer (`DSBench → AutomationBench`, `DeepSeek-v4-flash-0731`)
Evaluating final DSBench memory banks directly on the held-out AutomationBench split (120 tasks):

| Setting | No Mem. | RAG | Self-RAG | Mem0 | MemP | MemRL | **MemQ** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DSBench → AutomationBench** | 30.28 ± 1.74 | 33.33 ± 3.00 | 33.89 ± 4.88 | 35.00 ± 4.41 | 35.56 ± 2.10 | <u>36.67 ± 0.83</u> | **38.61 ± 1.27** |

#### Training Token Consumption & LLM API Cost (`DSBench`, 10 Epochs)
MemQ retrieves 28.6% fewer memory tokens per task than MemRL, cutting total training tokens by **11.2%** vs. MemRL (**16.2%** vs. MemP) and LLM API cost by **12.7%** vs. MemRL (**6.4%** vs. MemP):

| Metric ↓ | MemP | MemRL | **MemQ** |
| :--- | :---: | :---: | :---: |
| **Input Tokens (M)** | 340.01 ± 25.82 | 317.11 ± 28.37 | **280.68 ± 37.85** |
| **Output Tokens (M)** | 33.34 ± 1.31 | 35.27 ± 1.11 | **32.35 ± 2.73** |
| **Total Tokens (M)** | 373.35 ± 25.78 | 352.38 ± 27.65 | **313.03 ± 40.01** |
| **API Cost (USD / run)** | 80.26 ± 7.43 | 85.98 ± 7.35 | **75.09 ± 3.42** |

#### One-Pass Evaluation (`DSBench`, Epoch 1, 350 Tasks)
Under a matched single-pass task budget (same attempts as No Memory), MemQ leads in every segment of the task stream:

| Method | One-pass SR | Tasks 1–120 | Tasks 121–240 | Tasks 241–350 |
| :--- | :---: | :---: | :---: | :---: |
| No Mem. | 58.76 ± 0.87 | -- | -- | -- |
| RAG | 59.62 ± 3.44 | 60.00 ± 1.67 | 55.56 ± 6.74 | 63.64 ± 4.81 |
| Self-RAG | 61.43 ± 1.71 | 60.28 ± 5.42 | 58.33 ± 4.17 | 66.06 ± 5.48 |
| Mem0 | 60.76 ± 2.59 | 60.83 ± 3.00 | 58.89 ± 5.09 | 62.73 ± 5.53 |
| MemP | 60.76 ± 3.15 | 57.50 ± 5.46 | 58.89 ± 6.14 | 66.36 ± 8.77 |
| MemRL | <u>61.62 ± 2.22</u> | 59.44 ± 3.94 | <u>60.28 ± 5.85</u> | 65.45 ± 4.55 |
| **MemQ** | **65.81 ± 2.72** | **61.11 ± 5.55** | **65.28 ± 3.47** | **71.52 ± 3.78** |

> **Memory Dynamics & Overhead Highlights:** On DSBench, **95.17%** of MemQ's early memories (epochs 1–3) still receive Q-value updates in epoch 10 (vs. 53.16% for MemRL), while retrieval remains well-balanced across creation epochs (`45.10% / 28.61% / 26.29%` vs. MemRL's `80.30%` early-memory lock-in). Across 27 DSBench runs (up to 3,500 memories), provenance DAG maintenance takes only **0.041–0.292 s/epoch** and **0.646 MiB** of index memory.

### 4. Additional Benchmarks: Multi-Hop Search Agent & Multiple-Choice Reasoning

<details>
<summary><strong>HotpotQA FullWiki Search Agent</strong> (<code>DeepSeek-v4-flash-0731</code>) &amp; <strong>Multiple-Choice Reasoning</strong> (<code>Gemma-4-E4B-it</code>)</summary>

#### HotpotQA FullWiki Search Agent (500 Train / 150 Held-out, `DeepSeek-v4-flash-0731`)

| Metric | No Mem. | RAG | Self-RAG | MemP | MemRL | **MemQ** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Runtime SR** | 71.53 ± 0.31 | 76.13 ± 0.31 | 76.73 ± 0.31 | 80.13 ± 0.31 | <u>82.80 ± 0.40</u> | **84.07 ± 0.23** |
| **CSR** | -- | 77.27 ± 0.50 | 78.53 ± 0.31 | 82.33 ± 0.23 | <u>83.40 ± 0.20</u> | **84.53 ± 0.12** |
| **Held-out SR** | 63.33 ± 0.67 | 65.78 ± 1.54 | 64.22 ± 2.14 | 66.00 ± 1.76 | <u>67.33 ± 0.67</u> | **68.22 ± 0.77** |

#### Multiple-Choice Reasoning (`Gemma-4-E4B-it`)
Probing the boundary of MemQ's gains on self-contained single-turn questions: MemQ still achieves the highest mean on every benchmark and metric, with smaller held-out margins (< 1 pp) where multi-turn procedural reuse is limited.

| Benchmark | Metric | No Mem. | RAG | Self-RAG | Mem0 | MemP | MemRL | **MemQ** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MMMU Pro** | Eval SR | 48.46 ± 0.76 | 53.76 ± 1.04 | 53.57 ± 0.84 | 49.90 ± 1.37 | <u>54.24 ± 1.42</u> | 53.66 ± 1.01 | **54.43 ± 0.88** |
| *(Multimodal)* | Final SR | 48.92 ± 0.50 | 49.98 ± 0.79 | 49.33 ± 0.62 | 49.18 ± 0.77 | 51.37 ± 0.72 | <u>57.68 ± 0.66</u> | **57.83 ± 0.32** |
| | CSR | -- | 51.81 ± 0.68 | 62.04 ± 0.36 | 53.40 ± 0.72 | 53.47 ± 1.04 | <u>62.93 ± 0.61</u> | **63.39 ± 0.19** |
| **ERQA** | Eval SR | 41.67 ± 1.24 | 44.58 ± 1.44 | <u>50.42 ± 2.89</u> | 48.33 ± 1.91 | 45.00 ± 3.31 | 46.67 ± 1.91 | **51.25 ± 2.17** |
| *(Embodied)* | Final SR | 39.38 ± 0.00 | 39.61 ± 1.66 | 40.31 ± 1.02 | 37.81 ± 1.02 | 41.80 ± 0.95 | <u>57.11 ± 2.50</u> | **61.33 ± 1.76** |
| | CSR | -- | 50.78 ± 0.90 | 62.42 ± 1.80 | 49.17 ± 1.03 | 50.31 ± 1.55 | <u>77.08 ± 1.31</u> | **83.02 ± 1.85** |
| **GPQA Diamond** | Eval SR | 47.50 ± 3.01 | 58.33 ± 3.82 | 58.33 ± 3.82 | 58.33 ± 1.18 | 59.17 ± 1.44 | <u>60.83 ± 5.20</u> | **61.67 ± 2.89** |
| *(Science QA)* | Final SR | 52.53 ± 1.10 | 65.19 ± 3.62 | 85.02 ± 1.30 | 64.86 ± 1.31 | 93.46 ± 1.30 | <u>97.05 ± 0.52</u> | **98.52 ± 1.37** |
| | CSR | -- | 68.99 ± 3.23 | 95.99 ± 0.30 | 71.94 ± 1.66 | 95.99 ± 1.49 | <u>97.89 ± 0.30</u> | **98.95 ± 0.60** |
| **Average** | **Eval SR** | 45.88 | 52.22 | <u>54.11</u> | 52.19 | 52.80 | 53.72 | **55.78** |
| | **Final SR** | 46.94 | 51.59 | 58.22 | 50.62 | 62.21 | <u>70.61</u> | **72.56** |
| | **CSR** | -- | 57.19 | 73.48 | 58.17 | 66.59 | <u>79.30</u> | **81.79** |

</details>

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

# DSBench (Data Science)
python run/run_dsbench.py --config configs/dsbench_template.yaml

# BFCL (Function Calling)
python run/run_bfcl.py --config configs/bfcl_template.yaml

# LiveCodeBench (Code Generation)
python run/run_lcb.py --config configs/lcb_template.yaml

# GPQA (Graduate-level QA)
python run/run_gpqa.py --config configs/gpqa_template.yaml

# ERQA (Embodied Reasoning)
python run/run_erqa.py --config configs/erqa_template.yaml

# MMMU Pro (Multimodal)
python run/run_mmmu.py --config configs/mmmu_template.yaml
```

## Experiment Logging

Select one metric backend in the YAML experiment section:

```yaml
experiment:
  logger: swanlab            # tensorboard or swanlab
  swanlab_project: MemQ
  swanlab_workspace: jwliao
```

TensorBoard remains the default. For SwanLab, install the dependency and
provide the API key through the process environment so it is never written to
the config or logs:

```bash
pip install -e ".[logging]"
export SWANLAB_API_KEY="your-api-key"
python run/run_bfcl.py --config configs/my_experiment.local.yaml
```

On shared accelerators where SwanLab's hardware probe is unavailable, set
`SWANLAB_PROBE_MONITOR=false` to disable only periodic system metrics.

Both backends receive the same metric names and training steps. SwanLab also
records a credential-redacted copy of the MemQ experiment configuration.

## Algorithm Variants

Configure via `experiment.algorithm` in YAML configs:

| Algorithm | Description |
|-----------|-------------|
| `memq` | **MemQ** — TD($\lambda$) eligibility traces + every-path Q updates over provenance DAG |
| `memrl` | MemRL — Single-step Q-value updates per task ($\gamma=0$) |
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

1. **Retrieve**: Locality filter (cosine similarity $\ge \theta_{\text{sim}}$) $\to$ Q-guided $\varepsilon$-greedy top-$k$ selection
2. **Act**: Frozen LLM generates trajectory conditioned on retrieved memories
3. **Build**: Distill trajectory into a new procedural/reflection memory and inherit parent-mean initial Q-value (or $Q_0$ if no parents)
4. **Update**: Compute per-memory TD error, enumerate backward paths through the provenance DAG up to depth $D$, accumulate $\Delta Q$ with $(\gamma\lambda)^{|p|}$ decay, and flush clipped epoch-level updates

## Key Hyperparameters

| Parameter | Description | Typical Range |
|-----------|-------------|---------------|
| `alpha` | Q-learning rate | 0.1–0.5 |
| `gamma` | Discount factor (provenance horizon) | 0.3–0.9 |
| `lambd` ($\lambda$) | Eligibility trace decay | 0.3–0.99 |
| `k_retrieve` | Number of candidates within local consistency | 5–10 |
| `topk` | Number of memories forming the context | 3–10 |
| `weight_sim` | Similarity weight in hybrid scoring | 0.3–0.7 |
| `weight_q` | Q-value weight in hybrid scoring | 0.3–0.7 |
| `epsilon` | Exploration probability | 0.0–0.05 |

## Benchmarks

| Benchmark | Domain | Task Type |
|-----------|--------|-----------|
| [Lifelong Agent Bench (LLAB)](https://github.com/caixd-220529/LifelongAgentBench) | OS Interaction | Multi-step interactive |
| [LiveCodeBench (LCB)](https://livecodebench.github.io/) | Code Generation | Programming |
| [Berkeley Function Calling Leaderboard (BFCL)](https://gorilla.cs.berkeley.edu/leaderboard.html) | Function Calling | Multi-turn API calls |
| [DSBench](https://github.com/LiqiangJing/DSBench) | Data Science | Tool-mediated agentic |
| AutomationBench | Workflow Automation | Multi-step agentic |
| [HotpotQA (FullWiki)](https://hotpotqa.github.io/) | Search Agent | Multi-hop document retrieval |
| [MMMU Pro](https://arxiv.org/abs/2409.02813) | Multimodal Understanding | Multiple-choice reasoning |
| [Embodied Reasoning QA (ERQA)](https://github.com/embodiedreasoning/ERQA) | Embodied Reasoning | Multiple-choice reasoning |
| [Graduate-Level Google-Proof QA (GPQA)](https://github.com/idavidrein/gpqa) | Science QA | Multiple-choice reasoning |

## Citation

If you find MemQ useful in your research, please cite our ICLR 2027 paper:

```bibtex
@inproceedings{liao2027memq,
  title={MemQ: Integrating Q-Learning into Self-Evolving Memory Agents over Provenance DAGs},
  author={Junwei Liao and Haoting Shi and Ruiwen Zhou and Jiaqian Wang and Shengtao Zhang and Wei Zhang and Weinan Zhang and Ying Wen and Bo Tang and Muning Wen},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027},
  url={https://arxiv.org/abs/2605.08374}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
