# Head Budgets

Published/precomputed AM head-budget schedules copied from:

`tmp/references/compaction/head_budget_optimization/head_budgets/`

The Qwen3-4B files are byte-identical to the cloned AM/FastKV repository:

- `Qwen3-4B/optimized_agnostic.json`
- `Qwen3-4B/uniform.json`

Format: JSON mapping `L{layer}H{kv_head}` to a normalized share of the total
compact KV budget. Shares sum to 1 across all global layer/KV-head pairs.
