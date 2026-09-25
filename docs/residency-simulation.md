# Routing traces and the residency simulator

## Why simulate

At 5 M parameters everything fits in the GPU's cache, so timing a real streaming runtime
would show nothing. What we *can* measure is **which modules each token needs, and when**.
Replaying those decisions through a model of a memory hierarchy answers "would a small cache
work?" for a model with the same routing behaviour but bigger modules.

## Trace

`flame-research trace --run <run> --out trace.jsonl` runs the validation batches and writes:

- line 1: header (`model`, `n_modules`, `module_params`, `shared_params`, `routing`, `chunk_size`)
- one line per sequence: for each token, the module ids it executed in order (STOP excluded).
  For MoE, id = `layer × n_experts + expert`, since experts are not shared across layers.

## Locality

**Distinct modules per window of W tokens** (W = 1, 16, 64, 256). If a 64-token window only
touches 3 of 16 modules, a 3–4-module cache will mostly hit.

## Simulator model

Batch-1 autoregressive decoding, one token at a time:

- an LRU cache of `--slots` modules in fast memory;
- a miss loads the module over one I/O channel: `latency_us + bytes / bandwidth`;
- compute costs `base_us` per token (always-resident parts) + `module_us` per module application;
- if a needed module isn't loaded yet, the token **stalls**;
- with chunk routing (and no `--no-prefetch`), all of a chunk's modules are requested at the chunk boundary.

Output per cache size: hit rate, % of time stalled, and slowdown against all modules resident.

## Knobs

| flag | meaning | typical values |
|---|---|---|
| `--scale` | multiply module size | 100 ≈ pretend a ~500 M model |
| `--bytes-per-param` | 2 = fp16, 1 = int8, 0.5 = int4 | 2 |
| `--bandwidth-gbs` | slow → fast memory | NVMe→RAM 2–7; RAM→VRAM (PCIe 4) ~20; phone UFS 1–4 |
| `--latency-us` | per-load fixed cost | 20–100 |
| `--module-us`, `--base-us` | compute per module / per token | measure from real runs, or keep the defaults for ratios |

## Limitations (state them when reporting)

- It assumes routing behaviour at 100× scale matches the small model's, which is unproven.
- One I/O channel, no compression, LRU only, batch 1.
- Compute times are inputs, not measurements.
