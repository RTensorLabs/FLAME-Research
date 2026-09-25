//! Dynamically routed modular language model.
//!
//! ```text
//! tokens → embedding → prelude (dense blocks, "encoder")
//!        → for step s in 0..max_steps:                     ┐
//!              router(workspace, step s) → module j or STOP │ dynamic computation path
//!              workspace += attention(workspace)            │ (per token, or per chunk)
//!              workspace += gate · module_j(workspace)      ┘
//!        → coda (dense blocks, "tiny decoder") → LM head
//! ```
//!
//! * **Shared latent workspace** = the residual stream `h` (B, T, D). Modules read and write
//!   it; attention lets positions exchange information. Keeping the workspace per-position
//!   keeps the model causal (see docs/research/modular-architecture.md for why a global
//!   "32 latent tokens" workspace would leak future tokens in a language model).
//! * **Modules** are generic learned SwiGLU functions from one shared pool; the same module
//!   may be used at several steps. Nothing assigns them domains.
//! * **Router** picks top-1 among `n_modules` (+ STOP). The chosen module's output is scaled
//!   by its router probability so the router gets gradients (Switch Transformer trick).
//! * **STOP**: once chosen, the token (or chunk) is frozen for the remaining steps; a small
//!   compute penalty on the expected number of steps pushes toward stopping early.
//! * **Chunk routing**: the decision for chunk c is computed from the pooled workspace of
//!   chunk c-1, so it is causal *and* known one chunk before it is needed — the property a
//!   runtime needs to prefetch module weights (see `trace.rs`).

use crate::config::{ModularConfig, Routing};
use crate::dispatch::{balance_loss, dispatch, one_hot, z_loss, NONE};
use candle_core::{DType, IndexOp, Module, Result, Tensor, D};
use candle_nn::{Embedding, Init, Linear, VarBuilder};
use flame::model::{LanguageModel, ModelOutput};
use flame::nn::{causal_mask, linear, Block, CausalSelfAttention, RmsNorm, Rope, SwiGlu};

pub struct ModularLM {
    tok_emb: Embedding,
    prelude: Vec<Block>,
    coda: Vec<Block>,
    attn_norms: Vec<RmsNorm>,
    attns: Vec<CausalSelfAttention>,
    module_norm: RmsNorm,
    modules: Vec<SwiGlu>,
    router_norm: RmsNorm,
    router: Linear,
    step_emb: Tensor,    // (max_steps, D)
    chunk_start: Tensor, // (D)
    norm: RmsNorm,
    rope: Rope,
    /// (training, step, micro) — set by the trainer through `LanguageModel::set_mode`.
    mode: std::sync::Mutex<(bool, u64, usize)>,
    pub cfg: ModularConfig,
}

/// Per-forward routing record, used for statistics and traces.
pub struct RoutingInfo {
    /// For each step: (B, T) chosen module id, `n_modules` = STOP, `NONE` = already stopped.
    pub choices: Vec<Vec<Vec<u32>>>,
    /// (B, T) number of module applications per token.
    pub applied: Tensor,
}

impl ModularLM {
    pub fn new(cfg: &ModularConfig, vb: VarBuilder) -> Result<Self> {
        let d = cfg.d_model;
        let depth = cfg.n_prelude + cfg.n_coda + cfg.max_steps;
        let block_hidden = if cfg.block_hidden > 0 { cfg.block_hidden } else { flame::config::llama_mlp_hidden(d) };
        let std = 0.02;
        let out_std = 0.02 / (2.0 * depth as f64).sqrt();
        let emb = vb.pp("tok_emb").get_with_hints((cfg.vocab_size, d), "weight", Init::Randn { mean: 0.0, stdev: std })?;
        let mk_blocks = |prefix: &str, n: usize| -> Result<Vec<Block>> {
            (0..n).map(|i| Block::new(d, cfg.n_heads, block_hidden, cfg.norm_eps, depth, vb.pp(format!("{prefix}.{i}")))).collect()
        };
        let n_attn = if cfg.shared_attention { 1 } else { cfg.max_steps };
        let routes = cfg.n_modules + usize::from(cfg.stop);
        Ok(Self {
            tok_emb: Embedding::new(emb, d),
            prelude: mk_blocks("prelude", cfg.n_prelude)?,
            coda: mk_blocks("coda", cfg.n_coda)?,
            attn_norms: (0..n_attn).map(|i| RmsNorm::new(d, cfg.norm_eps, vb.pp(format!("step_attn_norm.{i}")))).collect::<Result<_>>()?,
            attns: (0..n_attn).map(|i| CausalSelfAttention::new(d, cfg.n_heads, std, out_std, vb.pp(format!("step_attn.{i}")))).collect::<Result<_>>()?,
            module_norm: RmsNorm::new(d, cfg.norm_eps, vb.pp("module_norm"))?,
            modules: (0..cfg.n_modules).map(|j| SwiGlu::new(d, cfg.module_hidden, std, out_std, vb.pp(format!("modules.{j}")))).collect::<Result<_>>()?,
            router_norm: RmsNorm::new(d, cfg.norm_eps, vb.pp("router_norm"))?,
            router: linear(d, routes, std, vb.pp("router"))?,
            step_emb: vb.get_with_hints((cfg.max_steps, d), "step_emb", Init::Randn { mean: 0.0, stdev: std })?,
            chunk_start: vb.get_with_hints(d, "chunk_start", Init::Randn { mean: 0.0, stdev: std })?,
            norm: RmsNorm::new(d, cfg.norm_eps, vb.pp("norm"))?,
            rope: Rope::new(d / cfg.n_heads, cfg.max_seq_len, cfg.rope_theta, vb.device())?,
            mode: std::sync::Mutex::new((false, 0, 0)),
            cfg: cfg.clone(),
        })
    }

    /// Router logits (B, T, routes) for step `s`.
    fn route_logits(&self, h: &Tensor, s: usize) -> Result<Tensor> {
        let (b, t, d) = h.dims3()?;
        let x = self.router_norm.forward(h)?.broadcast_add(&self.step_emb.i(s)?)?;
        let mut logits = match self.cfg.routing {
            Routing::Token => self.router.forward(&x)?,
            Routing::Chunk => {
                let c = self.cfg.chunk_size;
                let n_chunks = t.div_ceil(c);
                // chunk k is routed from the mean of chunk k-1; chunk 0 from a learned vector
                let start = (self.chunk_start.reshape((1, 1, d))?.broadcast_add(&self.step_emb.i(s)?)?).broadcast_as((b, 1, d))?;
                let src = if n_chunks > 1 {
                    let full = x.narrow(1, 0, (n_chunks - 1) * c)?.reshape((b, n_chunks - 1, c, d))?.mean(2)?;
                    Tensor::cat(&[&start.contiguous()?, &full], 1)?
                } else {
                    start.contiguous()?
                };
                let per_chunk = self.router.forward(&src)?; // (B, n_chunks, R)
                let r = per_chunk.dim(2)?;
                per_chunk.unsqueeze(2)?.broadcast_as((b, n_chunks, c, r))?.reshape((b, n_chunks * c, r))?.narrow(1, 0, t)?
            }
        };
        if self.cfg.stop && s < self.cfg.min_steps {
            // STOP not allowed yet
            let r = logits.dim(2)?;
            let mut bias = vec![0f32; r];
            bias[r - 1] = -1e9;
            logits = logits.broadcast_add(&Tensor::new(bias.as_slice(), h.device())?)?;
        }
        Ok(logits)
    }

    pub fn forward_detailed(&self, input: &Tensor) -> Result<(ModelOutput, RoutingInfo)> {
        let (b, t) = input.dims2()?;
        let dev = input.device();
        let n = self.cfg.n_modules;
        let routes = n + usize::from(self.cfg.stop);
        let mask = causal_mask(t, dev)?;
        let mut h = self.tok_emb.forward(input)?;
        for blk in &self.prelude {
            h = blk.forward(&h, &self.rope, &mask)?;
        }

        let mut alive = Tensor::ones((b, t, 1), DType::F32, dev)?;
        let mut alive_host = vec![true; b * t];
        let mut applied = Tensor::zeros((b, t, 1), DType::F32, dev)?;
        let mut aux = Tensor::zeros((), DType::F32, dev)?;
        let mut usage = vec![0f64; routes];
        let mut all_choices = Vec::with_capacity(self.cfg.max_steps);

        for s in 0..self.cfg.max_steps {
            let logits = self.route_logits(&h, s)?;
            let probs = candle_nn::ops::softmax(&logits, D::Minus1)?;
            let choice = logits.argmax_keepdim(D::Minus1)?.squeeze(D::Minus1)?; // (B, T)
            let mut choice_host: Vec<u32> = choice.flatten_all()?.to_vec1()?;
            let choice = if self.explore(&mut choice_host, b, t, s) { Tensor::from_vec(choice_host.clone(), (b, t), dev)? } else { choice };
            let onehot = one_hot(&choice, routes)?;

            // tokens that STOP now are frozen from this step on (they skip attention and modules)
            let (keep, p_continue) = if self.cfg.stop {
                let stop_sel = onehot.narrow(D::Minus1, n, 1)?;
                let p_stop = probs.narrow(D::Minus1, n, 1)?;
                ((&alive * (1.0 - stop_sel)?)?, (1.0 - p_stop)?)
            } else {
                (alive.clone(), Tensor::ones((b, t, 1), DType::F32, dev)?)
            };

            // auxiliary losses (only over tokens still running)
            let mod_probs = probs.narrow(D::Minus1, 0, n)?;
            let mod_onehot = onehot.narrow(D::Minus1, 0, n)?;
            aux = (aux + (balance_loss(&mod_probs, &mod_onehot, &keep, n)? * self.cfg.balance_coef)?)?;
            aux = (aux + (z_loss(&logits)? * self.cfg.z_coef)?)?;
            if self.cfg.stop && self.cfg.compute_coef > 0.0 {
                let expected = (&alive * &p_continue)?.mean_all()?;
                aux = (aux + (expected * self.cfg.compute_coef)?)?;
            }

            // host-side choice list for dispatch
            let mut step_choices = vec![NONE; b * t];
            for i in 0..b * t {
                if !alive_host[i] {
                    continue;
                }
                let c = choice_host[i];
                step_choices[i] = c;
                usage[c as usize] += 1.0;
                if c as usize == n {
                    alive_host[i] = false;
                }
            }
            let dispatch_ids: Vec<u32> = step_choices.iter().map(|&c| if (c as usize) < n { c } else { NONE }).collect();

            // workspace update: communication (attention) then computation (routed module)
            let ai = if self.cfg.shared_attention { 0 } else { s };
            let a = self.attns[ai].forward(&self.attn_norms[ai].forward(&h)?, &self.rope, &mask)?;
            h = (&h + a.broadcast_mul(&keep)?)?;
            let gate = (&probs * &onehot)?.sum_keepdim(D::Minus1)?; // (B, T, 1)
            let x = self.module_norm.forward(&h)?.reshape((b * t, self.cfg.d_model))?;
            let y = dispatch(&x, &dispatch_ids, &self.modules)?.reshape((b, t, self.cfg.d_model))?;
            h = (&h + y.broadcast_mul(&gate)?)?;

            applied = (applied + &keep)?;
            alive = keep;
            all_choices.push(step_choices.chunks(t).map(|r| r.to_vec()).collect());
            if alive_host.iter().all(|a| !a) {
                break;
            }
        }

        for blk in &self.coda {
            h = blk.forward(&h, &self.rope, &mask)?;
        }
        let h = self.norm.forward(&h)?;
        let logits = h.broadcast_matmul(&self.tok_emb.embeddings().t()?)?;

        let total: f64 = usage.iter().sum::<f64>().max(1.0);
        let mut stats = vec![("avg_steps".to_string(), applied.mean_all()?)];
        for (j, u) in usage.iter().enumerate() {
            let name = if j == n { "use_stop".to_string() } else { format!("use_m{j}") };
            stats.push((name, Tensor::new(*u / total, dev)?));
        }
        stats.push(("aux".to_string(), aux.clone()));
        let applied = applied.squeeze(D::Minus1)?;
        Ok((ModelOutput { logits, aux_loss: Some(aux), stats }, RoutingInfo { choices: all_choices, applied }))
    }

    /// Training-time exploration: replace some routing decisions by random modules.
    /// Randomness comes from (step, micro, routing step) → deterministic across pause/resume.
    fn explore(&self, choice: &mut [u32], b: usize, t: usize, s: usize) -> bool {
        let (training, step, micro) = *self.mode.lock().unwrap();
        if !training || self.cfg.explore <= 0.0 {
            return false;
        }
        use rand::Rng;
        let mut rng = flame::data::step_rng(0x5EED ^ s as u64, step, micro);
        let unit = if self.cfg.routing == Routing::Chunk { self.cfg.chunk_size } else { 1 };
        let units_per_row = t.div_ceil(unit);
        let picks: Vec<Option<u32>> = (0..b * units_per_row)
            .map(|_| rng.random_bool(self.cfg.explore).then(|| rng.random_range(0..self.cfg.n_modules as u32)))
            .collect();
        for (i, c) in choice.iter_mut().enumerate() {
            if let Some(j) = picks[(i / t) * units_per_row + (i % t) / unit] {
                *c = j;
            }
        }
        true
    }

    pub fn count_params(cfg: &ModularConfig) -> usize {
        let d = cfg.d_model;
        let bh = if cfg.block_hidden > 0 { cfg.block_hidden } else { flame::config::llama_mlp_hidden(d) };
        let n_attn = if cfg.shared_attention { 1 } else { cfg.max_steps };
        cfg.vocab_size * d
            + (cfg.n_prelude + cfg.n_coda) * Block::n_params(d, bh)
            + n_attn * (CausalSelfAttention::n_params(d) + d)
            + cfg.n_modules * SwiGlu::n_params(d, cfg.module_hidden)
            + d * (cfg.n_modules + usize::from(cfg.stop))
            + cfg.max_steps * d
            + 4 * d
    }

    /// Forward FLOPs per token given the *average number of routing steps actually taken*.
    pub fn flops_per_token_at(cfg: &ModularConfig, avg_steps: f64) -> f64 {
        let d = cfg.d_model;
        let bh = if cfg.block_hidden > 0 { cfg.block_hidden } else { flame::config::llama_mlp_hidden(d) };
        let dense = (cfg.n_prelude + cfg.n_coda) * Block::n_params(d, bh);
        let per_step = CausalSelfAttention::n_params(d) + SwiGlu::n_params(d, cfg.module_hidden);
        let router = cfg.max_steps * d * (cfg.n_modules + 1);
        2.0 * (dense as f64 + avg_steps * per_step as f64 + router as f64 + (cfg.vocab_size * d) as f64)
    }

    /// Parameters of one routed module (what a runtime would page in/out).
    pub fn module_params(cfg: &ModularConfig) -> usize {
        SwiGlu::n_params(cfg.d_model, cfg.module_hidden)
    }
}

impl LanguageModel for ModularLM {
    fn forward(&self, input: &Tensor) -> Result<ModelOutput> {
        Ok(self.forward_detailed(input)?.0)
    }
    fn max_seq_len(&self) -> usize {
        self.cfg.max_seq_len
    }
    fn n_params(&self) -> usize {
        Self::count_params(&self.cfg)
    }
    fn flops_per_token(&self) -> f64 {
        Self::flops_per_token_at(&self.cfg, self.cfg.max_steps as f64)
    }
    fn set_mode(&self, training: bool, step: u64, micro: usize) {
        *self.mode.lock().unwrap() = (training, step, micro);
    }
    fn describe(&self) -> String {
        let c = &self.cfg;
        format!(
            "ModularLM(d={}, modules={}×{}, steps≤{}, routing={:?}{}, stop={}, prelude={}, coda={}, shared_attn={})",
            c.d_model,
            c.n_modules,
            c.module_hidden,
            c.max_steps,
            c.routing,
            if c.routing == Routing::Chunk { format!("/{}", c.chunk_size) } else { String::new() },
            c.stop,
            c.n_prelude,
            c.n_coda,
            c.shared_attention
        )
    }
}
