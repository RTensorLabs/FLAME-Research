//! Sparse dispatch: run each module only on the tokens routed to it.
//!
//! This is what makes "active parameters per token" real: wall-clock and FLOPs scale with the
//! number of tokens each module actually processes, not with the number of modules.

use candle_core::{Module, Result, Tensor};

pub const NONE: u32 = u32::MAX;

/// x: (N, D) flattened tokens; `choice[i]` = module index for token i or [`NONE`].
/// Returns (N, D) with module outputs scattered back (zeros where NONE).
pub fn dispatch<M: Module>(x: &Tensor, choice: &[u32], modules: &[M]) -> Result<Tensor> {
    let (n, d) = x.dims2()?;
    let mut out = Tensor::zeros((n, d), x.dtype(), x.device())?;
    for (j, m) in modules.iter().enumerate() {
        let ids: Vec<u32> = choice.iter().enumerate().filter(|(_, &c)| c == j as u32).map(|(i, _)| i as u32).collect();
        if ids.is_empty() {
            continue;
        }
        let ids = Tensor::new(ids.as_slice(), x.device())?;
        let y = m.forward(&x.index_select(&ids, 0)?)?;
        out = out.index_add(&ids, &y, 0)?;
    }
    Ok(out)
}

/// (…, E) probabilities, choice indices (…) as u32 → one-hot (…, E) f32 (no gradient).
pub fn one_hot(choice: &Tensor, e: usize) -> Result<Tensor> {
    let classes = Tensor::arange(0u32, e as u32, choice.device())?;
    choice.unsqueeze(candle_core::D::Minus1)?.broadcast_eq(&classes)?.to_dtype(candle_core::DType::F32)
}

/// Switch-Transformer load-balancing loss: E · Σ_j f_j · P_j, where f_j is the fraction of
/// (weighted) tokens sent to j and P_j the mean router probability of j. Minimised (= 1) by
/// uniform usage. `weight` (…, 1) excludes inactive tokens.
pub fn balance_loss(probs: &Tensor, onehot: &Tensor, weight: &Tensor, e: usize) -> Result<Tensor> {
    let dims = probs.rank() - 1;
    let flat_p = probs.flatten_to(dims - 1)?; // (N, E)
    let flat_o = onehot.flatten_to(dims - 1)?;
    let w = weight.flatten_to(dims - 1)?; // (N, 1)
    let denom = w.sum_all()?.maximum(1.0)?;
    let f = flat_o.broadcast_mul(&w)?.sum(0)?.broadcast_div(&denom)?;
    let p = flat_p.broadcast_mul(&w)?.sum(0)?.broadcast_div(&denom)?;
    (f * p)?.sum_all()? * e as f64
}

/// Router z-loss (ST-MoE): mean(logsumexp(logits)²). Keeps router logits small and stable.
pub fn z_loss(logits: &Tensor) -> Result<Tensor> {
    logits.log_sum_exp(candle_core::D::Minus1)?.sqr()?.mean_all()
}
