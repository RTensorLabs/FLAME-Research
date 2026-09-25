# The modular architecture

```text
tokens → embedding → prelude: n_prelude dense blocks  ("encoder")
       → for step s = 0 … max_steps-1:
             logits  = Router(RMSNorm(h) + step_emb[s])        → n_modules + STOP
             choice  = argmax(logits)   (random module with prob `explore` during training)
             if STOP: token/chunk frozen for all remaining steps
             h += Attention_shared(RMSNorm(h))                   (communication)
             h += p(choice) · Module_choice(RMSNorm(h))           (computation)
       → coda: n_coda dense blocks  ("tiny decoder") → RMSNorm → tied LM head
```

## Design decisions (and why)

**Workspace = per-position residual stream, not 32 global latent slots.** In a language
model, position *t* must not see tokens after *t*. A global latent array that every position
reads from and writes to leaks the future (Perceiver AR solves this with causal
cross-attention, at the cost of complexity). The per-position stream plus causal attention is
the simplest leak-free workspace. A global workspace remains a future experiment, and the
causality tests must pass for it.

**Attention shared across steps (default).** Attention is the "bus" through which positions
exchange information. Sharing it across steps (Universal-Transformer style) keeps the routed
modules the only thing that varies, so any gain can be attributed to routing.
`shared_attention = false` gives one attention per step (ablation).

**Modules are SwiGLU MLPs from one shared pool, reusable at any step.** No domains assigned.
Reuse answers the question "can the same module be used at different points in a
computation?" and is residency-friendly: a module used at steps 1 and 3 is loaded once.

**Top-1 routing with the gate = router probability (Switch Transformer).** Argmax isn't
differentiable. Multiplying the module output by its router probability gives the router a
gradient ("this module helped, raise its probability").

**STOP as an extra router output.** Choosing STOP freezes the token (or chunk) from that step
on: no attention and no module updates. `min_steps` forbids STOP in early steps.
`compute_coef` adds `coef · E[number of steps]` to the loss so that stopping is rewarded.

**Exploration (`explore`, default 0.1).** *Found in the first smoke test:* without it the
router quickly learns "always STOP after the minimum". When STOP is chosen, no gradient
tells the router that continuing would have helped. During training, a random `explore`
fraction of decisions is replaced by a random module. The randomness comes from `(step,
micro-batch, routing step)`, so pause/resume stays exact. More principled alternatives to try
later: PonderNet-style halting distributions, or straight-through estimators.

**Chunk routing.** One decision per chunk of `chunk_size` tokens, computed from the mean
workspace of the *previous* chunk (chunk 0 uses a learned vector). This is causal, and all of
chunk *c*'s module choices are known the moment chunk *c−1* finishes. A runtime can therefore
fetch the needed modules once per chunk (or earlier, with a predictor) instead of discovering
them token by token. That makes it the residency-friendly variant.

**Sparse dispatch.** Each module only processes the tokens routed to it (`index_select` →
module → `index_add`), so compute scales with active parameters. That costs a host
synchronisation per step to read the routing decisions, which is noticeable at small scale.

**Auxiliary losses.** Load balancing (Switch: `N · Σ f_j · P_j`) prevents a single module from
taking everything. Router z-loss (ST-MoE) keeps logits small and stable. Both are logged in
`aux`.

## Logged statistics

`avg_steps` (module applications per token, incl. exploration), `use_m0…` (share of
decisions per module), `use_stop`, `aux`.

## Parameter / FLOP accounting

`ModularLM::count_params` equals the real number of tensor elements (tested).
`flops_per_token_at(avg_steps)` counts prelude/coda, `avg_steps × (attention + one module)`,
the router, and the LM head. `compare` uses the observed `avg_steps`.
