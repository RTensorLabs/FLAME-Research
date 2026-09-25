# flame-research end-to-end guide

> **Beginners:** read `FLAME/docs/beginners-guide.md` first (tokens, loss, epochs…), and finish
> FLAME's guide steps ①–④ (setup, build, test, sanity runs). This repo builds on FLAME and
> uses the same GPU setup.

## What we are testing, in plain words

A normal language model sends every token through **all** its layers. Our **modular** model
has a pool of small "modules" and a **router** that picks, for each token (or group of 16
tokens), which module to use next, up to 4 times, and may decide to **STOP** early. If this
works, a model could keep only the modules it currently needs in GPU memory and load others
on demand: the original motivation of the whole project.

To know whether it works, we compare it fairly against:
- a normal (**dense**) model with the same number of parameters;
- a dense model that does the same amount of computation per token;
- a standard **mixture-of-experts** (MoE) model.

We test on two kinds of data:
- **synthetic tasks** (addition, variable look-ups, bracket matching) where we *know* which
  examples are harder: does the router spend more steps on harder ones?
- **TinyStories**, simple English stories: is the language quality comparable?

Finally, a **simulator** replays which modules were used, to estimate how well a small
module cache would work on a laptop or phone.

From zero to answered research questions: build, test, run the experiments, analyse them,
and record the results. Commands are run from `flame-research/` unless stated otherwise.
Times are for an RTX 3070 Ti Laptop (8 GB). What the experiments test and the
pre-registered success criteria: [hypothesis-and-protocol.md](hypothesis-and-protocol.md).

```text
1 build → 2 test → 3 smoke run → 4 Experiment 1: synthetic tasks (1 weekend)
→ 5 Experiment 2: TinyStories (1–2 weeks) → 6 Experiment 3: routing locality / residency (minutes)
→ 7 ablations → 8 write up
```

The GPU is shared with FLAME's base-model training: run research sessions whenever FLAME isn't training.

---

## 1. Build (~3 min)

```bash
cd ~/code/flame-research      # FLAME must be at ~/code/FLAME
cargo build --release --features cuda      # CPU-only: cargo build --release
echo 'export PATH="$HOME/code/flame-research/target/release:$PATH"' >> ~/.bashrc && source ~/.bashrc
flame-research --help
```

## 2. Test (~10 s)

```bash
cargo test --release
```

Expect every `test result: ok`. The most important test is causality: no model (dense, MoE,
modular with token or chunk routing) can see future tokens. **If you change a model and this
test fails, every result from that model is invalid.**

## 3. Smoke run (1–2 min)

```bash
flame-research train --config configs/smoke-modular.toml --run runs/smoke
flame-research eval-tasks --run runs/smoke --per-cell 30
```

Checks that the GPU build and the whole pipeline work. The numbers mean nothing.

## 4. Experiment 1: synthetic tasks (≈ 2–4 GPU hours, one weekend)

Five models, same data, steps and batch size. Only the architecture differs.

```bash
flame-research params configs/tasks-*.toml      # budgets: dense-total ≈ modular ≈ MoE ≈ 5 M; dense-active ≈ 3.3 M

for m in dense-total dense-active moe modular-token modular-chunk; do
  flame-research train --config configs/tasks-$m.toml --run runs/tasks-$m --max-minutes 45
done
```

Each run stops after 45 minutes; **rerun the same loop** in later sessions and unfinished runs
resume (finished ones say "already finished" and skip). Watch the modular runs' log lines:

```text
step 1200/5000 | loss 0.41 | … avg_steps 2.35 use_m0 0.07 … use_stop 0.18 aux 0.03
```

| signal | healthy | problem → try |
|---|---|---|
| `avg_steps` | between min and max steps, changing over training | stuck at the minimum → STOP collapse: `explore = 0.2` or `compute_coef = 0` |
| `use_m*` | spread across modules | one module > 80% → raise `balance_coef` |
| `use_stop` | moderate | ~0.5+ from the start → collapse (as above) |
| `loss` | falls like the dense runs | NaN → lower `lr`, raise `z_coef` |

Then evaluate and compare:

```bash
for m in dense-total dense-active moe modular-token modular-chunk; do
  flame-research eval-tasks --run runs/tasks-$m
done
flame-research compare runs/tasks-*
```

- `eval-tasks`: accuracy **and average routing steps** per task and difficulty, including 2
  unseen harder levels. Key question (H4): do the steps go up with difficulty?
- `compare`: params, best val loss, average steps, FLOPs/token at the observed steps,
  training hours, tokens/s, and task accuracy.

## 5. Experiment 2: TinyStories language modelling (≈ 3–8 GPU hours, 1–2 weeks)

Prepare the data once in FLAME (the configs read `../FLAME/data/…`). Download size ≈ 2.2 GB;
link, licence and details: `FLAME/docs/datasets.md` (TinyStories).

```bash
cd ~/code/FLAME
curl -L -o data/raw/tinystories-train.txt --create-dirs https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
flame tokenizer train --input data/raw/tinystories-train.txt --vocab-size 4096 --out data/tokenizers/tinystories-4k.json --sample-mb 50
flame prepare --input data/raw/tinystories-train.txt --tokenizer data/tokenizers/tinystories-4k.json --out data/tinystories
cd ~/code/flame-research
```

Then the same pattern:

```bash
for m in dense-total dense-active moe modular-token modular-chunk; do
  flame-research train --config configs/stories-$m.toml --run runs/stories-$m --max-minutes 45
done
flame-research compare runs/stories-*
```

This tests H1–H3: quality at equal total params, and efficiency at equal active compute and against MoE.

## 6. Experiment 3: routing locality and residency (minutes, CPU is fine)

```bash
flame-research trace --run runs/stories-modular-chunk --out runs/traces/chunk.jsonl
flame-research trace --run runs/stories-modular-token --out runs/traces/token.jsonl
flame-research trace --run runs/stories-moe           --out runs/traces/moe.jsonl
for t in chunk token moe; do
  flame-research simulate --trace runs/traces/$t.jsonl --scale 100 --bandwidth-gbs 3
done
```

Compare distinct modules per 64-token window, and slowdown vs cache size, across the three
(H5). Knobs and limitations: [residency-simulation.md](residency-simulation.md).

## 7. Ablations (1–2 weeks, one variable at a time)

Copy a config, change **one** field, and give it a new run name:

```bash
cp configs/tasks-modular-chunk.toml configs/abl-explore-0.2.toml    # edit: explore = 0.2
flame-research train --config configs/abl-explore-0.2.toml --run runs/abl-explore-0.2
```

Suggested order: `explore` (0 / 0.05 / 0.2) → `compute_coef` (0 / 0.05) → `stop = false` →
`chunk_size` (4 / 64) → `n_modules` (4 / 32) → `shared_attention = false`. Changing
`[model]` requires a new `--run` (the trainer refuses to load weights into a different model).

## 8. Record and write up

For every run, write an entry in [experiment-log.md](experiment-log.md) using the template
in `FLAME/docs/lab-notebook.md`: the prediction *before* running, the result from `compare`
/ `eval-tasks` / `simulate`, and the conclusion. Check the results against the pre-registered
criteria in [hypothesis-and-protocol.md](hypothesis-and-protocol.md). A clear "no" is a result.

## Command reference

| task | command |
|---|---|
| build / test / lint | `cargo build --release --features cuda` · `cargo test --release` · `cargo clippy --all-targets` |
| train / resume | `flame-research train --config C --run R [--max-minutes N]` |
| pause | Ctrl+C · `touch R/PAUSE` · `--max-minutes` |
| progress | every log line shows the ETA; `R/sessions.log` lists the sessions; `tail R/metrics.jsonl` |
| budgets | `flame-research params configs/*.toml` |
| task accuracy | `flame-research eval-tasks --run R` |
| comparison table | `flame-research compare runs/…` |
| routing analysis | `flame-research trace …` → `flame-research simulate …` |
