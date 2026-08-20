# LLB OS Evaluation Contract

The VPI and RAG runs use identical 350-task training data, task order, actor,
seed, retrieval count, batch size, and interaction limits. Their memory stores,
checkpoints, and logs remain isolated.

## Primary Generalization Metrics

Evaluate every saved checkpoint with memory and critic frozen on the same 150
OS validation tasks. Evaluation must never write memory or update a critic.

1. validation success rate, with paired bootstrap 95% confidence interval;
2. VPI-only wins and RAG-only wins on the same task IDs;
3. exact McNemar test over discordant paired outcomes;
4. average interaction steps and success-per-step efficiency;
5. area under the validation learning curve across epochs.

The final claim should be based on validation, not repeated training accuracy.

## Online Adaptation Metrics

1. per-epoch success rate on the fixed 350 training tasks;
2. cumulative fraction of unique tasks solved at least once;
3. first-solve epoch and regressions from solved to failed;
4. average steps and wall-clock seconds per mini-batch;
5. total actor, critic, embedding, and TextGrad token usage.

## Memory Mechanism Metrics

1. retrieval coverage and mean memories retrieved per task;
2. downstream success conditioned on critic value bins;
3. Brier score and reliability curve for value versus downstream outcome;
4. empirical success/failure count for every retrieved memory;
5. memory count, duplication rate, age, and region distribution;
6. frozen-checkpoint no-retrieval ablation to estimate causal retrieval lift.

Calibration is correlational. The no-retrieval ablation is required before
claiming that retrieved memory caused an improvement.

## Critic Evolution Metrics

1. TextGrad update count and update count per region;
2. criterion edit magnitude and full before/after diff;
3. value prediction error before and after each criterion update;
4. prompt and response audit coverage by call type;
5. transferability, applicability, correctness, and risk score distributions.

## Required Figures

1. performance: success, cumulative solved, steps, and wall-clock cost;
2. paired comparison: both/VPI-only/RAG-only/neither and net paired wins;
3. memory value: reliability diagram and running Brier score;
4. critic evolution: call mix, regional updates, and criterion edit magnitude;
5. final validation ablation: VPI, RAG, and each method with retrieval disabled.
