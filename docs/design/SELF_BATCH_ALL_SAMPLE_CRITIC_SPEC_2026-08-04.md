# HealthBench Self-Batch 全样本 Critic 三合一落地规格

日期：2026-08-04
代码基线：`memrl-40949:/mnt/public/haoting/memrl2`，`release/v1.0`，`dac4ce9`
范围：只设计下一次启动使用的 critic 侧改动；不修改或重启当前 PID `758062`。

## 结论

需要拆开两个门：

- actor memory 门保持 `clipped_score >= 0.5`，低分轨迹永不进入检索 memory；
- critic contrast 门改为所有有效评分轨迹均可贡献监督，不再依赖正向 memory 或正向 TD 才能触发。

但 contrast 门不能裸放。它必须与置信分层和语义合并同批落地，否则全失败题的 least-bad anchor 会污染共享 criterion，并加速规则膨胀。

## 已核实的当前耦合

### 1. 触发依赖正向 memory

`memq/vpi/controller.py::_update_ready_textual_memory_critics`（当前约 2046–2192 行）只消费 `textual_memory_signal_buffers`。该 buffer 仅在成功写入正向 memory 后增加，因此 `region_memory_count` 本质是正向门。

`flush_pending_textual_memory_critics`（约 2325–2426 行）也只 flush 上述 memory buffer，没有独立 contrast flush。

### 2. Contrast-only axis 被 admission gate 丢弃

`memq/vpi/critic.py::_update_healthbench_axis_fields`：

- 约 2014–2051 行先从正向 TD 构建 `grouped[axis]`；
- 约 2053 行 `if not grouped: return False`；
- 约 2064–2070 行只保留同时满足 `contrasts_by_axis` 和 `grouped.get(axis)` 的轴。

因此“有同题高低对比、没有正向 TD”的 axis 无法更新。

### 3. 所有轨迹只是被记录，不是都能驱动更新

`controller.py::_record_trajectory_version`（约 723–757 行）确实保存全部有效评分轨迹，包括低分轨迹。但低分轨迹在 `_evaluate_textual_trajectory_batch`（约 987–1000 行）不生成 Q_TEXT、TD 或 memory signal，只能在某个正向 signal 恰好触发更新时作为辅助 contrast 出现。

## 目标状态

```text
所有有效评分轨迹
  -> critic-only trajectory cache
  -> 同 task、同 axis 的纵向 anchor/contrast
  -> 置信层级判定
  -> region/axis 级语义合并
  -> epoch-end 每 region 至多一次 criterion 更新

仅 clipped_score >= 0.5
  -> Q_TEXT
  -> actor live latest memory
  -> actor retrieval
```

低分轨迹不生成 actor memory，不直接进入 actor prompt，也不因放开 critic contrast 门而生成可检索的失败 Q_TEXT。

## 一、独立 Contrast Trigger

### 数据结构

在 `VPIController` 增加：

```python
self.contrast_dirty_regions: set[int]
self.contrast_fingerprint_by_region_axis: dict[tuple[int, str], str]
self.positive_td_evidence_by_region: dict[int, list[TextualValueSignal]]
```

`_record_trajectory_version` 同时记录确定性的 `region_id`。每加入一个新评分版本，将该 region 标记为 dirty。

### 触发位置

在 `flush_pending_textual_memory_critics` 中，正向 memory flush 完成后、memory re-evaluation 之前，调用：

```python
_flush_healthbench_self_batch_contrasts(epoch=epoch)
```

触发条件：

1. region 本 epoch 新增过有效评分版本；
2. 至少一个 axis 存在两版非 null 分数且 spread 达阈值；
3. 本次 contrast fingerprint 未处理过。

不再要求：

- region 写入满 4 条正向 memory；
- axis 存在正向 Q_TEXT/TD；
- anchor 的 aggregate score 达到 memory threshold。

### 调用预算

Self-batch 模式下不在每个正向 memory batch 上重复改 criterion。正向 TD 先作为佐证缓存，epoch 末与 contrast 一次合并：

- 每个 region 每个 epoch最多 1 次 aggregation；
- 仍保持每次 aggregation 只有 1 次 TextGrad optimizer step；
- 不额外生成低分 Q_TEXT 或低分 TD；
- 相比当前反复按 memory batch 更新，critic optimizer 调用通常减少。

## 二、Contrast-only Axis Admission

将 `_update_healthbench_axis_fields` 拆为两层：

```python
collect_positive_td_evidence(signals) -> td_records_by_axis
update_healthbench_axis_rules(
    td_records_by_axis,
    contrasts_by_axis,
    audit_context,
) -> bool
```

新的 target axis 定义：

```python
target_axes = sorted(set(td_records_by_axis) | set(contrasts_by_axis))
```

而不是当前的交集。允许三种更新：

- `positive_td_only`：无纵向对比时只积累证据，不在 self-batch 模式立即改 forward criterion；
- `contrast_only`：全低分题也可产生 UNCERTAIN/OBSERVED 规则；
- `contrast_plus_td`：可进行 promotion 或强化已有规则。

每次 evolution metadata 必须记录：

```text
update_source
contrast_task_count
positive_td_count
anchor_floor_pass_count
rule_status_before/after
merged_rule_ids
evicted_rule_ids
```

## 三、置信分层

每个 axis 不再只保存一段不可区分来源的文本，而保存内部 rule store：

```python
axis_rule_store[axis] = {
    "base": "通用轴定义",
    "supported": [Rule, ...],
    "observed": [Rule, ...],
    "uncertain": [Rule, ...],
}
```

内部 `Rule`：

```python
{
    "rule_id": str,
    "when": str,
    "then": str,
    "evidence_ids": list[str],
    "distinct_task_count": int,
    "positive_episode_support": bool,
    "max_anchor_axis_score": float,
    "first_seen_epoch": int,
    "last_seen_epoch": int,
}
```

score、task ID、epoch 和 evidence ID 仅存内部 metadata，绝不进入 forward criterion、Q_TEXT 或 actor prompt。

### 初始分层

- anchor axis score `< 0.5`：`UNCERTAIN`；
- anchor axis score `>= 0.5`，但无正向 episode 佐证：`OBSERVED`；
- anchor axis score `>= 0.5`，且 anchor episode 的 `clipped_score >= 0.5`：可进入 `SUPPORTED`。

### Promotion

以下任一条件可升级：

- 同一 canonical rule 获得一个满足绝对 floor 的正向 episode 佐证；
- 来自至少 2 个不同 task 的独立 contrast，且它们的 anchor axis score 均达到 floor。

模型只能提出规则内容和语义合并建议，不能自行决定 promotion。状态升级由程序根据内部证据确定。

### Forward 边界

`_render_axis_criterion` 只渲染：

```text
base axis definition
SUPPORTED rules
```

`OBSERVED` 和 `UNCERTAIN` 只供后续 critic consolidation 使用，不进入 Q_TEXT forward，也不进入 actor。

## 四、语义合并与 4096 预算

当前 `_bounded_axis_field`（`critic.py` 约 195–229 行）只做规范化字符串去重，然后从头保留完整行，超出后丢弃尾部。需要替换为 rule-aware compaction。

### 合并

复用现有 self-batch aggregation LLM 调用，不新增一次“总结器”调用。新输出 contract 为结构化 canonical rules：

```json
{
  "accuracy": {
    "rules": [
      {
        "when": "visible transferable condition",
        "then": "observable response practice",
        "source_evidence_ids": ["opaque-id-1", "opaque-id-2"]
      }
    ]
  }
}
```

校验要求：

- 每条输出必须引用输入 evidence ID；
- 不允许产生没有证据来源的新规则；
- 同义条件应合并，但不能把临床上不同风险条件错误折叠；
- 输出中禁止 score、task ID、epoch、rubric、grader 文本和具体 benchmark 答案。

### 预算

4096 字符仍作为 forward `SUPPORTED` 文本的最后保险丝，但不再按前缀截断：

1. 先语义合并；
2. 按完整 `WHEN/THEN` rule pair 计算预算；
3. 优先保留 task 支持数更多、最近被再次验证的规则；
4. 超预算时整条淘汰最低支持规则，不拆断 pair；
5. 新规则不会仅因位于文本末尾而必然消失；
6. 所有淘汰记录进 audit metadata。

## 五、Prompt 改动

`HEALTHBENCH_SELF_BATCH_GRADIENT_SYSTEM` 与 `healthbench_self_batch_gradient_prompt` 需要明确：

- anchor 是相对最好，不自动等于正确；
- 低绝对 anchor 只能产生待验证观察；
- 抽象必须删除个体年龄、姓名、精确病例细节，除非它们定义了真正可迁移的风险条件；
- 合并目标是 applicability-equivalent，而不是词面相似；
- 返回结构化规则和 evidence 引用，不返回完整自由文本字段。

TextGrad optimizer 仍只接触目标 axis 的结构化 patch；其他四轴保持结构隔离。

## 六、Snapshot 与 Resume

在 critic snapshot 增加 schema version，并持久化：

```text
axis_rule_store
contrast_fingerprint_by_region_axis
contrast_dirty_regions
positive_td_evidence_by_region
```

兼容旧 snapshot：

- 旧 `axis_variables[axis]` 内容迁移为 `base + supported legacy rule text`；
- 标记 `migration_source=legacy_axis_text`；
- 不尝试从旧文本反推 task evidence 或 confidence。

checkpoint 必须在 rule store、memory snapshot 和 critic version 同时落盘后才写 `COMMITTED.json`。

## 七、测试清单

1. 全低分同题两版可触发 contrast-only 更新，但只产生 UNCERTAIN/OBSERVED。
2. 低分 trajectory 永不写 actor memory，永不进入 actor prompt。
3. 正向 episode 可将同一 canonical rule 升级为 SUPPORTED。
4. 两个不同 task 的一致证据可 promotion；同 task 重复不能伪造跨任务支持。
5. null axis 不产生 contrast、不影响该轴状态。
6. 只有 contrast、没有正向 TD 的 axis 能通过 admission。
7. forward criterion 只包含 base + SUPPORTED，不包含 score/task_id/epoch/evidence ID。
8. semantic merge 保留 evidence 覆盖，禁止无来源规则。
9. 4096 预算不拆 WHEN/THEN pair，并按支持度淘汰而非尾部截断。
10. 每 region 每 epoch 至多一次 consolidation update。
11. resume 前后 rule store、fingerprint 和 critic version 完全一致。
12. 调用计数确认没有为低分样本增加 Q_TEXT/TD 调用。

## 八、实验设计

新实验必须从空目录启动，不能 resume 当前 Self-Batch-4，因为 criterion schema 与触发语义均改变。

单变量对照：

- 当前 Self-Batch-4 positive：历史基线；
- All-sample contrast + confidence + semantic merge：新方法；
- actor memory、K=200 routing、seed=42、模型、grader、embedding、batch size 和 retrieval 设置保持一致。

先跑 1 epoch smoke，验证零泄漏、完整 600/600、snapshot/resume 和调用计数；再跑至少 8 epochs 看是否超过当前 Self-Batch 与 RAG。最终仍用 frozen held-out 与 Q_TEXT-off 判断迁移价值和推理期净贡献。
