# Time estimates (RTX 3070 Ti Laptop 8 GB, ~6 h/week)

Full method and assumptions: `FLAME/docs/hardware-and-time-estimates.md`.

| experiment | runs | per run | total GPU time | calendar |
|---|---|---|---|---|
| smoke test | 1 | ~1 min (CPU) | – | now |
| synthetic tasks | 5 × 5 000 steps × 4 096 tokens | 15–45 min | **2–4 h** | 1 weekend |
| `eval-tasks` | 5 | 1–3 min | ~10 min | – |
| TinyStories | 5 × 98 M tokens | 0.5–2 h | **3–8 h** | 1–2 weeks |
| traces + simulation | 3 | ~1 min | minutes | – |
| ablations (≈ 10 synthetic runs) | 10 | 15–45 min | 3–7 h | 1–2 weeks |

Modular runs are slower per FLOP than dense runs (routing sync + sparse dispatch): expect
1.5–3× the dense wall-clock at equal FLOPs.

The whole first research round (experiments 1–3 + ablations) is **about 4–6 weeks of evenings
and weekends**. Each run can be split across sessions with `--max-minutes`.
