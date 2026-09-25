# Hypothesis and protocol

## Hypothesis

**H1 (quality):** a modular model (router + pool of learned modules + shared workspace +
STOP) reaches validation loss / task accuracy comparable to a dense Transformer with the same
**total** parameters.

**H2 (efficiency):** it does so with fewer **active** FLOPs per token, and beats a dense
Transformer with the same **active** FLOPs.

**H3 (beyond MoE):** it beats or matches a standard MoE with the same total and active
parameters. Otherwise the workspace and recurrent routing add nothing over "MoE works".

**H4 (adaptivity):** on synthetic tasks, average routing steps increase with difficulty.

**H5 (residency):** chunk routing gives much better locality (fewer distinct modules per
window) than token routing, at a small quality cost, and that locality makes a small module
cache viable in simulation.

## Pre-registered success criteria (decide *before* looking at results)

| claim | passes if |
|---|---|
| H1 | best val loss ≤ dense-total × 1.02 (TinyStories); mean task accuracy ≥ dense-total − 2 pts |
| H2 | measured fwd FLOPs/token (at the observed avg steps) ≤ 0.75 × dense-total, **and** val loss < dense-active |
| H3 | val loss ≤ MoE val loss |
| H4 | Spearman correlation between difficulty and avg steps > 0.5 on ≥ 2 of 3 tasks |
| H5 | distinct modules per 64-token window (chunk) ≤ 0.5 × (token); simulated slowdown ≤ 1.3× with half the modules cached at `--scale 100 --bandwidth-gbs 3` |

A clear failure on any of these is a result. Record it and find the cause (see failure
modes below) before changing more than one thing.

## Runs (same data, tokenizer, steps, batch, LR schedule, seed)

| run | config | role |
|---|---|---|
| dense-total | `configs/*-dense-total.toml` | same total params (4.9 M vs 5.1 M modular) |
| dense-active | `configs/*-dense-active.toml` | about the same FLOPs as modular at ~3 steps |
| moe | `configs/*-moe.toml` | standard MoE, 5.1 M total, top-2 |
| modular-token | `configs/*-modular-token.toml` | hypothesis, max flexibility |
| modular-chunk | `configs/*-modular-chunk.toml` | hypothesis, residency-friendly |

Check the budgets with `flame-research params configs/tasks-*.toml`. If the modular model
settles at a very different average step count than 3, adjust `dense-active`'s `n_layers`
so its FLOPs match, and **say so in the log**.

## Metrics

From `compare`: total params, best val loss, avg routing steps, fwd FLOPs/token (at the
observed steps), training hours, tokens/s, mean task accuracy. From `eval-tasks`: accuracy
and steps per (task, difficulty), including unseen difficulties. From `trace` + `simulate`:
module usage share, distinct modules per window, and cache hit rate/stall/slowdown vs cache size.

Specialisation (qualitative): which modules fire on digits vs letters vs brackets? Group the
trace by input character to see.

## Order

1. synthetic tasks (all five) → `eval-tasks` → `compare`
2. TinyStories (all five) → `compare`
3. traces + simulation (chunk vs token vs MoE)
4. ablations, one variable at a time: `stop = false`; `explore = 0 / 0.05 / 0.2`;
   `compute_coef = 0 / 0.01 / 0.05`; `shared_attention = false`; `chunk_size = 4 / 16 / 64`;
   `n_modules = 4 / 16 / 32`
5. only then: a real streaming runtime prototype

## Candidate failure modes (from the original notes) and how to spot them

| failure mode | symptom | what to try |
|---|---|---|
| poor routing / collapse | one module or STOP gets > 80% usage | raise `explore`, `balance_coef`; lower `compute_coef` |
| no specialisation | uniform usage everywhere, modules interchangeable | expected at tiny scale; compare usage by input type |
| insufficient workspace bandwidth | modular ≪ dense even at max steps | larger `d_model`, per-step attention (`shared_attention = false`) |
| information loss between modules | loss plateaus early | more prelude/coda capacity |
| optimisation instability | loss spikes, NaN | lower LR, raise `z_coef` |
| routing overhead | tokens/s ≪ dense at equal FLOPs | expected with sparse dispatch at small batch; report it |
