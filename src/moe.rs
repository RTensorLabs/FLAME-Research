//! Standard mixture-of-experts Transformer — the baseline the modular model must beat to show
//! that the shared workspace + recurrent routing add something beyond "MoE works".
//!
//! Every layer = attention + an MoE feed-forward: a router picks the top-k of `n_experts`
//! SwiGLU experts per token; outputs are combined with renormalised router weights
//! (Mixtral style). Experts are *per layer* (not reused), depth is fixed.

use crate::config::MoeConfig;
use crate::dispatch::{balance_loss, dispatch, one_hot, z_loss};
use candle_core::{DType, Module, Result, Tensor, D};
use candle_nn::{Embedding, Init, Linear, VarBuilder};
use flame::model::{LanguageModel, ModelOutput};
use flame::nn::{causal_mask, linear, CausalSelfAttention, RmsNorm, Rope, SwiGlu};

struct MoeLayer {
    attn_norm: RmsNorm,
    attn: CausalSelfAttention,
    ffn_norm: RmsNorm,
    router: Linear,
    experts: Vec<SwiGlu>,
}

pub struct MoeLM {
    tok_emb: Embedding,
    layers: Vec<MoeLayer>,
    norm: RmsNorm,
    rope: Rope,
    pub cfg: MoeConfig,
}

impl MoeLM {
    pub fn new(cfg: &MoeConfig, vb: VarBuilder) -> Result<Self> {
        let d = cfg.d_model;
        let std = 0.02;
        let out_std = 0.02 / (2.0 * cfg.n_layers as f64).sqrt();
        let emb = vb.pp("tok_emb").get_with_hints((cfg.vocab_size, d), "weight", Init::Randn { mean: 0.0, stdev: std })?;
        let layers = (0..cfg.n_layers)
            .map(|i| {
                let vb = vb.pp(format!("layers.{i}"));
                Ok(MoeLayer {
                    attn_norm: RmsNorm::new(d, cfg.norm_eps, vb.pp("attn_norm"))?,
                    attn: CausalSelfAttention::new(d, cfg.n_heads, std, out_std, vb.pp("attn"))?,
                    ffn_norm: RmsNorm::new(d, cfg.norm_eps, vb.pp("ffn_norm"))?,
                    router: linear(d, cfg.n_experts, std, vb.pp("router"))?,
                    experts: (0..cfg.n_experts).map(|e| SwiGlu::new(d, cfg.expert_hidden, std, out_std, vb.pp(format!("experts.{e}")))).collect::<Result<_>>()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            tok_emb: Embedding::new(emb, d),
            layers,
            norm: RmsNorm::new(d, cfg.norm_eps, vb.pp("norm"))?,
            rope: Rope::new(d / cfg.n_heads, cfg.max_seq_len, cfg.rope_theta, vb.device())?,
            cfg: cfg.clone(),
        })
    }

    /// Returns output and, per layer, the (B·T) list of chosen experts (first choice).
    pub fn forward_detailed(&self, input: &Tensor) -> Result<(ModelOutput, Vec<Vec<u32>>)> {
        let (b, t) = input.dims2()?;
        let (d, e, k) = (self.cfg.d_model, self.cfg.n_experts, self.cfg.top_k);
        let dev = input.device();
        let mask = causal_mask(t, dev)?;
        let mut h = self.tok_emb.forward(input)?;
        let mut aux = Tensor::zeros((), DType::F32, dev)?;
        let ones = Tensor::ones((b * t, 1), DType::F32, dev)?;
        let mut trace = Vec::with_capacity(self.layers.len());
        let mut usage = vec![0f64; e];
        for layer in &self.layers {
            h = (&h + layer.attn.forward(&layer.attn_norm.forward(&h)?, &self.rope, &mask)?)?;
            let x = layer.ffn_norm.forward(&h)?.reshape((b * t, d))?;
            let logits = layer.router.forward(&x)?; // (N, E)
            let probs = candle_nn::ops::softmax(&logits, D::Minus1)?;
            let order = probs.arg_sort_last_dim(false)?; // descending
            let top = order.narrow(1, 0, k)?.contiguous()?; // (N, k)
            let top_p = probs.gather(&top, 1)?;
            let top_p = top_p.broadcast_div(&top_p.sum_keepdim(1)?)?; // renormalise over the k chosen
            let top_host: Vec<Vec<u32>> = top.to_vec2()?;
            let mut out = Tensor::zeros((b * t, d), DType::F32, dev)?;
            for slot in 0..k {
                let ids: Vec<u32> = top_host.iter().map(|r| r[slot]).collect();
                for &i in &ids {
                    usage[i as usize] += 1.0;
                }
                let y = dispatch(&x, &ids, &layer.experts)?;
                out = (out + y.broadcast_mul(&top_p.narrow(1, slot, 1)?)?)?;
            }
            h = (&h + out.reshape((b, t, d))?)?;
            let first = top.narrow(1, 0, 1)?.squeeze(1)?;
            aux = (aux + (balance_loss(&probs, &one_hot(&first, e)?, &ones, e)? * self.cfg.balance_coef)?)?;
            aux = (aux + (z_loss(&logits)? * self.cfg.z_coef)?)?;
            trace.push(top_host.iter().map(|r| r[0]).collect());
        }
        let h = self.norm.forward(&h)?;
        let logits = h.broadcast_matmul(&self.tok_emb.embeddings().t()?)?;
        let total: f64 = usage.iter().sum::<f64>().max(1.0);
        let mut stats = vec![("aux".to_string(), aux.clone())];
        for (j, u) in usage.iter().enumerate() {
            stats.push((format!("use_e{j}"), Tensor::new(*u / total, dev)?));
        }
        Ok((ModelOutput { logits, aux_loss: Some(aux), stats }, trace))
    }

    pub fn count_params(cfg: &MoeConfig) -> usize {
        let d = cfg.d_model;
        cfg.vocab_size * d
            + cfg.n_layers * (CausalSelfAttention::n_params(d) + 2 * d + d * cfg.n_experts + cfg.n_experts * SwiGlu::n_params(d, cfg.expert_hidden))
            + d
    }

    pub fn active_flops_per_token(cfg: &MoeConfig) -> f64 {
        let d = cfg.d_model;
        let per_layer = CausalSelfAttention::n_params(d) + d * cfg.n_experts + cfg.top_k * SwiGlu::n_params(d, cfg.expert_hidden);
        2.0 * (cfg.n_layers * per_layer + cfg.vocab_size * d) as f64
    }

    pub fn expert_params(cfg: &MoeConfig) -> usize {
        SwiGlu::n_params(cfg.d_model, cfg.expert_hidden)
    }
}

impl LanguageModel for MoeLM {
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
        Self::active_flops_per_token(&self.cfg)
    }
    fn describe(&self) -> String {
        let c = &self.cfg;
        format!("MoeLM(d={}, layers={}, experts={}×{}, top_k={})", c.d_model, c.n_layers, c.n_experts, c.expert_hidden, c.top_k)
    }
}
