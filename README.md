# flame-research — dynamically routed modular language models

> **New to the project?** The universal guide for all three repositories is in FLAME:
> [`docs/universal/01-complete-guide.md`](https://github.com/RTensorLabs/FLAME/blob/main/docs/universal/01-complete-guide.md).
> How this repo is built (diagrams): [`docs/architecture.md`](docs/architecture.md).

The research track of [FLAME](https://github.com/RTensorLabs/FLAME). **Beginners: start with [`docs/end-to-end-guide.md`](docs/end-to-end-guide.md).** It tests one hypothesis:

> **Can a small language model dynamically construct a computation path through independently
> learned modules, using a shared latent workspace, while retaining comparable quality to a
> dense model at the same parameter budget?**

It also asks the follow-up systems question: **does that structure make partial residency
(keeping only some modules in fast memory) practical?**

**Step-by-step: [`docs/end-to-end-guide.md`](docs/end-to-end-guide.md).**

## What's here

| piece | file |
|---|---|
| **Modular model**: prelude → [router → attention → routed module]×≤S with STOP → coda | `src/modular.rs` |
| token-level **and chunk-level** routing (causal, decided one chunk ahead so a runtime can prefetch) | `src/modular.rs` |
| **MoE baseline** (Switch/Mixtral-style top-k experts) | `src/moe.rs` |
| **Dense baselines**: FLAME's Transformer at equal total params and at equal active compute | `configs/*-dense-*.toml` |
| sparse dispatch (compute ∝ tokens actually routed), load-balancing loss, router z-loss, compute penalty, exploration | `src/dispatch.rs`, `src/modular.rs` |
| **Synthetic tasks with controllable difficulty** (`add`, `chain`, `brackets`) | `src/tasks.rs` |
| accuracy + routing steps per difficulty, incl. unseen harder levels | `eval-tasks` |
| **routing traces, locality metrics, memory-hierarchy simulator** | `src/trace.rs` |
| side-by-side comparison table | `compare` |

Tests (`cargo test`) check that every model is **causal**: changing future tokens never
changes past predictions. That matters most for chunk routing. They also check that the
router receives gradients, that parameter counts match the real tensors, and that tasks and
the simulator are correct.

## Setup

Clone next to FLAME (this crate depends on `../FLAME/crates/flame`):

```bash
mkdir -p ~/code && cd ~/code
git clone https://github.com/RTensorLabs/FLAME
git clone https://github.com/RTensorLabs/FLAME-Research flame-research
cd flame-research
cargo build --release --features cuda     # or without --features cuda for CPU
cargo test --release
```

The binary is `target/release/flame-research` (written `flame-research` below). CUDA setup is
in `FLAME/docs/setup.md`.

## Quick smoke test (CPU, ~1 minute)

```bash
flame-research train --config configs/smoke-modular.toml --run runs/smoke --cpu
flame-research eval-tasks --run runs/smoke --per-cell 30 --cpu
```

## Experiment 1: synthetic tasks (≈ 2–4 h GPU total, one weekend)

All five runs use the same data, tokenizer (bytes), steps and batch size. Only the model differs:

```bash
flame-research params configs/tasks-*.toml          # check the budgets match

for m in dense-total dense-active moe modular-token modular-chunk; do
  flame-research train --config configs/tasks-$m.toml --run runs/tasks-$m --max-minutes 45
done
# (each run pauses after 45 min; rerun the same loop later to resume unfinished ones)

for m in dense-total dense-active moe modular-token modular-chunk; do
  flame-research eval-tasks --run runs/tasks-$m
done
flame-research compare runs/tasks-*
```

`eval-tasks` prints accuracy **and average routing steps** for each (task, difficulty),
including 2 difficulty levels harder than anything seen in training. The key question is
whether the modular model uses more steps on harder inputs.

## Experiment 2: TinyStories language modelling (≈ 3–8 h GPU total)

Prepare the data once with FLAME (see `FLAME/README.md` §4); the configs point to
`../FLAME/data/...`. Then:

```bash
for m in dense-total dense-active moe modular-token modular-chunk; do
  flame-research train --config configs/stories-$m.toml --run runs/stories-$m --max-minutes 45
done
flame-research compare runs/stories-*
```

## Experiment 3: routing locality and residency (minutes, CPU)

```bash
flame-research trace --run runs/stories-modular-chunk --out runs/traces/chunk.jsonl
flame-research trace --run runs/stories-modular-token --out runs/traces/token.jsonl
flame-research trace --run runs/stories-moe           --out runs/traces/moe.jsonl

# pretend modules are 100× larger (≈ a 500 M-param model), stored in fp16 on an NVMe SSD (3 GB/s)
flame-research simulate --trace runs/traces/chunk.jsonl --scale 100 --bandwidth-gbs 3
flame-research simulate --trace runs/traces/token.jsonl --scale 100 --bandwidth-gbs 3
```

`simulate` prints how many distinct modules are used per 16/64/256-token window, then a sweep
over cache sizes: hit rate, share of time stalled on loads, and slowdown against keeping
everything resident. Details: [`docs/residency-simulation.md`](docs/residency-simulation.md).

## Pausing

Same as FLAME: **Ctrl+C**, `--max-minutes N`, `--steps N`, or an empty `runs/<name>/PAUSE`
file. Checkpoints are saved automatically every 10 minutes, and rerunning the same command
resumes. Resume is exact, including the router's exploration randomness, which is derived
from the step number.

## Commands

```text
flame-research train        train / resume a dense | moe | modular model
flame-research params       total params, module size, FLOPs/token of configs
flame-research eval-tasks   accuracy + routing steps per task and difficulty
flame-research trace        record routing decisions on validation data
flame-research simulate     locality metrics + cache/bandwidth simulation
flame-research compare      comparison table of runs (loss, params, steps, FLOPs, speed, accuracy)
```

## Documentation

[`docs/`](docs/README.md): a developer guide (code tour, design decisions, build log), hypothesis and protocol (pre-registered success criteria),
architecture and design decisions, related work, the residency simulator, time estimates,
and the experiment log. The first finding is already recorded: STOP collapses without exploration.
