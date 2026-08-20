# AutomationBench TextGrad v21 Flow

## Contract

```mermaid
flowchart TD
    M["Actor Memory<br/>只保存 partial_credit >= 0.5 的完整轨迹"] --> R

    Q["当前 Query"] --> R["Global live dense retrieval<br/>query-conditioned embedding，Top-8"]
    R --> D["按历史 task_id 去重"]
    D --> RR["LLM Reranker<br/>读取完整 Q_TEXT + 历史轨迹"]
    RR --> T3["选择 Top-3<br/>不强制 exact-task memory"]
    T3 --> P["Actor Prompt<br/>Query + 3 x Q_TEXT + 历史轨迹"]
    P --> A["Actor 执行当前工具轨迹"]

    A --> V["Regional Critic<br/>基于当前 Criterion 生成<br/>reward-blind Q_TEXT"]
    A --> J["AutomationBench evaluator<br/>partial credit + exact success<br/>success-conditioned steps + public diagnostics"]

    V --> H["Critic-only 轨迹历史<br/>所有 scored 样本都进入"]
    J --> H
    J --> G{"partial_credit >= 0.5?"}
    G -->|"是"| M
    G -->|"否"| N["不进入 Actor Memory<br/>但仍供 Group Critic 学习"]

    H --> W["当前轨迹必选 + 历史均匀随机采样<br/>每个 task 共 2-4 条，跨 epoch"]
    W --> E["统一 TextGrad Evidence<br/>Query 一次<br/>每条：Trajectory + Q_prev + 原始公开反馈"]
    C["该 Region 当前 Criterion"] --> E
    E --> TGD["一次 TGD.step()"]
    TGD --> C2["更新完整 regional Criterion"]
    C2 --> V

    C2 -. "不直接进入 Actor Prompt" .-> P
    C2 --> QR["Epoch-end stale Q_TEXT refresh<br/>同时更新 retrieval embedding"]
    QR --> R
```

## Information Boundaries

- Q_TEXT generation sees only the current query, public execution trajectory, and regional criterion.
- Exact success, partial credit, step counts, and public diagnostic counters are critic-only training supervision.
- Hidden assertions, expected values, and verifier target state never enter Q_TEXT or the actor prompt.
- Retrieved memory bodies never enter Group TextGrad evidence; only memory IDs are retained for audit provenance.
- The actor never reads the regional criterion directly. Criterion changes propagate through newly generated or refreshed reward-blind Q_TEXT.
- Step efficiency is defined only for exactly successful trajectories and cannot compensate for incomplete task state.

## Controlled Retrieval

`memrl_textgrad_rerank` deliberately disables scalar-Q weighting. The actor retrieval variable is:

```text
global live dense Top-8
-> preserve dense order while deduplicating source task_id
-> listwise Q_TEXT + full-trajectory reranker
-> Top-3
```

The original `memrl` and `memrl_textgrad` algorithms retain their existing behavior for baseline compatibility.
The new arm stores the complete trajectory directly (`trajectory + vanilla`); it
does not spend an additional LLM call producing an unused MemRL procedure.
