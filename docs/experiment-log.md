# Experiment log

Use the template in `FLAME/docs/lab-notebook.md`. Newest entries last.

### 2026-09 — smoke test: STOP collapse without exploration (CPU)
- **Config:** `configs/smoke-modular.toml` (0.21 M params, 4 modules, ≤ 3 steps, chunk routing), 150 steps.
- **Observation:** `avg_steps` = 1.00 and `use_stop` = 0.50 from very early on. Every chunk
  takes the one mandatory step (`min_steps = 1`), then STOP.
- **Cause:** once STOP is chosen, the skipped computation produces no gradient telling the
  router that continuing would have helped, while the compute penalty keeps rewarding STOP.
  The known exploration problem of hard routing.
- **Change:** added `explore` (default 0.1): random module choices during training,
  derived from the step number so resume stays exact.
- **Result (same smoke config):** avg_steps 1.11, val loss 0.905 vs 0.949. Still mostly
  stopping at this tiny scale and length.
- **Next:** in the real synthetic-task runs, watch `use_stop` and `avg_steps`. If collapse
  persists, try `compute_coef = 0`, `min_steps = 2`, `explore = 0.2`, then a PonderNet-style objective.

### 2026-09 — pipeline check
- `train → eval-tasks → trace → simulate → compare` all run end to end on CPU.
