# Related work (read before claiming novelty)

| area | work | relation to this project |
|---|---|---|
| shared workspace | Goyal et al. 2019, *Recurrent Independent Mechanisms* | modules that compete to update a shared state |
| shared workspace | Goyal et al. 2021, *Coordination Among Neural Modules Through a Shared Global Workspace* | **closest to our IR idea**; read first |
| latent arrays | Jaegle et al. 2021, *Perceiver* / *Perceiver IO* | the "32 latent tokens × 128" workspace |
| causal latents | Hawthorne et al. 2022, *Perceiver AR* | how to make a latent workspace causal for LM |
| adaptive depth | Graves 2016, *Adaptive Computation Time* | the original STOP / halting |
| adaptive depth | Dehghani et al. 2018, *Universal Transformers* | weight-shared recurrent depth + ACT |
| adaptive depth | Banino et al. 2021, *PonderNet* | a better-behaved halting objective (alternative to our compute penalty) |
| adaptive depth | Raposo et al. 2024, *Mixture-of-Depths* | tokens skip layers via top-k routing |
| adaptive depth | Bae et al. 2025, *Mixture-of-Recursions* | per-token recursion depth with shared blocks, the closest recent LM work |
| routing | Rosenbaum et al. 2017, *Routing Networks*; Andreas et al. 2016, *Neural Module Networks* | learned composition of modules |
| MoE | Shazeer et al. 2017; Fedus et al. 2021 (*Switch*); Jiang et al. 2024 (*Mixtral*); Dai et al. 2024 (*DeepSeekMoE*) | our MoE baseline; load-balancing loss; fine-grained experts |
| MoE stability | Zoph et al. 2022, *ST-MoE* | router z-loss |
| MoE analysis | Mixtral paper §5 | experts specialise by syntax/token type, **not** domain; expect the same here |
| residency | Song et al. 2023, *PowerInfer* | hot/cold neurons split between GPU and CPU |
| residency | Alizadeh et al. 2023, *LLM in a Flash* | running models from flash storage |
| residency | Eliseev & Mazur 2023, *Fast Inference of MoE with Offloading*; Hwang et al. 2024, *Pre-gated MoE* | expert caching/prefetch, i.e. the systems half of H5 |
| residency | Colibri | unified VRAM/RAM/disk hierarchy for MoE |

## What might be new here

Not "modular", "routing", "adaptive depth" or "offloading" individually. The possibly-new
part is **co-design**: choosing routing granularity and module reuse *so that* the model is
residency-friendly (chunk routing decided one chunk ahead, reused modules), and measuring the
quality cost against the memory benefit at the same time.
