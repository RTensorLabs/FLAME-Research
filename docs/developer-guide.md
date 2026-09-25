# flame-research developer guide

How the code is organised, how it fits on top of FLAME, why it is designed this way, the
practices it follows, how it was built, and how to add experiments. The *scientific*
design is in [modular-architecture.md](modular-architecture.md) and
[hypothesis-and-protocol.md](hypothesis-and-protocol.md); this document is about the code.

---

## 1. Repository tour

```text
flame-research/
├── Cargo.toml          depends on FLAME via path = "../FLAME/crates/flame"
├── src/
│   ├── lib.rs          AnyModel (dense | moe | modular) + build() + spec_sizes()
│   ├── config.rs       ResearchConfig: [model] kind = dense|moe|modular, [data] kind = tokens|synthetic
│   ├── modular.rs      ModularLM: router, module pool, shared attention, STOP, exploration, stats
│   ├── moe.rs          MoeLM baseline (top-k experts per layer)
│   ├── dispatch.rs     sparse dispatch, one-hot, load-balancing loss, router z-loss
│   ├── tasks.rs        synthetic tasks (add, chain, brackets) as a BatchSource
│   ├── trace.rs        routing traces, locality metrics, LRU memory-hierarchy simulator
│   └── main.rs         CLI: train, params, eval-tasks, trace, simulate, compare
├── tests/models.rs     causality (all models), router gradients, param counts
├── configs/            tasks-*.toml (synthetic), stories-*.toml (TinyStories), smoke-modular.toml
└── docs/
```

## 2. How it plugs into FLAME

flame-research **reuses FLAME's whole training stack** and only adds models, data and analysis:

| from FLAME | used for |
|---|---|
| `Trainer` | training all three model kinds: pause/resume, checkpoints, eval, metrics, ETA |
| `LanguageModel` trait | `ModularLM`, `MoeLM` and `Transformer` all implement it; `AnyModel` dispatches |
| `nn::{Block, CausalSelfAttention, SwiGlu, RmsNorm, Rope, causal_mask, linear}` | building blocks, so modular and dense models share identical components |
| `init::seeded_var_builder` | deterministic initialisation |
| `data::{BatchSource, Batch, step_rng, TokenDataset}` | text data, and the pattern for synthetic data |
| `ModelOutput::{aux_loss, stats}` | routing losses and routing statistics are trained and logged by the unchanged trainer |
| `LanguageModel::set_mode` | the trainer tells the model the step, so exploration is deterministic |

**Why share components?** A comparison is only fair if the only difference is the thing
being tested. The dense baseline *is* FLAME's Transformer, and the modular model's
prelude/coda *are* FLAME `Block`s, so a win or loss can't come from a different attention or
norm implementation.

## 3. Code-level design decisions

**One `ModelSpec` enum with `kind = …` in TOML.** The same CLI and the same `compare` table
handle every model. Configs differ only in `[model]`, which makes the "same data, same
budget" rule visible by diffing files.

**`forward_detailed` next to `forward`.** Training only needs logits + aux loss. Analysis
(eval-tasks, trace) needs per-token routing information. Keeping it in a separate method
keeps the trainer interface clean.

**Routing decisions go to the host every step** (`to_vec1` on the choices). Sparse dispatch
needs the index lists on the CPU to build `index_select` inputs. This costs a GPU→CPU sync
per routing step, a known overhead at small scale, documented rather than hidden. A
production runtime would do this with a custom kernel.

**Sparse dispatch with `index_select` → module → `index_add`** instead of running every
module on every token and masking. Masking would make "active parameters" a fiction: compute
would scale with the number of modules. With sparse dispatch, wall-clock and FLOPs follow the
tokens actually routed. Both ops have backward passes in Candle (checked in its source).

**The gate (router probability) is applied after dispatch**: `h += gate · module(x)`. This
gives the router its gradient (Switch Transformer) without putting non-differentiable
indices in the graph.

**STOP is tracked twice**: as a device tensor `alive` (used in the math) and a host
`Vec<bool>` (used to build dispatch lists and stop the loop early when every token has
stopped). Both are updated from the same choices.

**Exploration randomness = `step_rng(0x5EED ^ routing_step, step, micro)`.** Randomness
per routing unit (a token, or a whole chunk in chunk mode). Deriving it from the step keeps
FLAME's bit-exact pause/resume true for modular runs.

**Chunk routing implementation.** Pool the router input over complete previous chunks
(`narrow → reshape (B, n_chunks-1, C, D) → mean`), prepend a learned start vector, apply
the router per chunk, and broadcast each chunk's logits back to its tokens
(`unsqueeze → broadcast_as → reshape → narrow` to handle a ragged last chunk). No position
ever reads its own chunk or later ones, and a test proves it.

**Parameter/FLOP formulas live next to each model** (`count_params`,
`flops_per_token_at(avg_steps)`), and a test asserts `count_params` equals the real number
of tensor elements, so the `params` / `compare` tables can be trusted.

**Synthetic tasks are generated on the fly from `(seed, step, micro)`.** Infinite data, no
files, exact resume. The loss mask trains only answer tokens, so the prompt's randomness
doesn't dominate the loss.

**`eval-tasks` uses teacher forcing to measure exact match.** "Every answer token is the
argmax given the correct prefix" is exactly equivalent to "greedy decoding produces the
whole answer" (by induction over answer positions), and it's a single batched forward pass
instead of token-by-token generation.

**The simulator is deliberately simple** (single I/O channel, LRU, batch 1, compute times as
inputs). Every assumption is a flag or listed in `residency-simulation.md`, so results can be
stated with their limits.

## 4. Practices

- **Causality is tested for every model and routing mode.** A leak of future tokens is the
  most likely way for a routing experiment to produce impressive and wrong results.
- **Gradients are tested to reach the router, step embeddings and modules.** A router that
  receives no gradient still "routes", just randomly forever.
- **Budgets are checked before training** (`flame-research params`), results compared in
  one table (`compare`), and success criteria written *before* running
  (`hypothesis-and-protocol.md`).
- **One variable per ablation**, logged in `experiment-log.md` with a prediction first.
- Same code practices as FLAME: comments explain why, clippy-clean, deterministic, fail loudly.

Before committing:

```bash
cargo fmt && cargo clippy --all-targets && cargo test --release
flame-research train --config configs/smoke-modular.toml --run runs/smoke --cpu --fresh   # ~1 min
```

## 5. How it was built (log)

1. Wrote `config.rs` (tagged enums for model and data kinds), then `dispatch.rs`, the
   shared routing utilities, so MoE and modular use the same load-balancing and z-loss code.
2. `modular.rs`, then `moe.rs`, then `tasks.rs` (with correctness tests for the generated
   answers and the loss mask), then `trace.rs` (with tests for the locality metric and cache behaviour).
3. The CLI, then `tests/models.rs`.
4. **Smoke test**: the whole pipeline (train → eval-tasks → trace → simulate → compare) ran,
   and exposed the **STOP collapse** (avg_steps = 1.00, `use_stop` = 0.50: every chunk stops
   right after the mandatory first step). Diagnosis: a skipped step produces no gradient in
   favour of continuing. Fix: deterministic exploration, which required adding the
   `set_mode` hook to FLAME's `LanguageModel` trait. See `experiment-log.md`.
5. Budget-matched configs generated and checked with `params`: dense-total 4.89 M,
   modular 5.09 M, MoE 5.06 M, dense-active 3.28 M.
6. Split out of the FLAME repo into its own repository; the dependency became a path to the sibling checkout.
7. Clippy cleanup (`AnyModel` is a large enum; boxing it buys nothing since there is one instance).

Verification: 4 unit tests + 5 integration tests pass. The pipeline was run end to end on CPU.
Not yet run: the real experiments (they need your GPU time).

## 6. How to add things

**A new model kind** (e.g. a global Perceiver-AR workspace): add a config struct and a
`ModelSpec` variant (`config.rs`), a model implementing `LanguageModel` (new file), an
`AnyModel` arm and `build`/`spec_sizes` arms (`lib.rs`), and **add it to the causality test**.

**A new synthetic task**: add a `Task` variant and a branch in `make_example` (`tasks.rs`),
with a correctness test. Difficulty must be an integer where higher = harder.

**A new routing statistic**: push it to `stats` in `forward_detailed`; it's logged
automatically and appears in `metrics.jsonl`.

**A new cache policy** for the simulator: extend `SimConfig` and the eviction branch in
`simulate`; add a test like `everything_resident_means_no_stalls_after_warmup`.
