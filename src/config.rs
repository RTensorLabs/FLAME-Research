//! Research run configuration. Same `[train]` section as FLAME; `[model]` and `[data]` gain a
//! `kind` field so dense, MoE and modular models can be trained on text or synthetic tasks.

use flame::config::{ModelConfig, TrainConfig};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ResearchConfig {
    pub model: ModelSpec,
    pub train: TrainConfig,
    pub data: DataSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelSpec {
    /// The FLAME Transformer (baseline).
    Dense(ModelConfig),
    /// Standard mixture-of-experts Transformer (baseline).
    Moe(MoeConfig),
    /// Dynamically routed modules over a shared workspace (the hypothesis under test).
    Modular(ModularConfig),
}

impl ModelSpec {
    pub fn set_vocab(&mut self, v: usize) {
        match self {
            ModelSpec::Dense(c) => c.vocab_size = v,
            ModelSpec::Moe(c) => c.vocab_size = v,
            ModelSpec::Modular(c) => c.vocab_size = v,
        }
    }
    pub fn vocab(&self) -> usize {
        match self {
            ModelSpec::Dense(c) => c.vocab_size,
            ModelSpec::Moe(c) => c.vocab_size,
            ModelSpec::Modular(c) => c.vocab_size,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MoeConfig {
    #[serde(default)]
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_experts: usize,
    pub expert_hidden: usize,
    /// Experts per token (1 = Switch Transformer, 2 = Mixtral style).
    #[serde(default = "one")]
    pub top_k: usize,
    pub max_seq_len: usize,
    #[serde(default = "theta")]
    pub rope_theta: f64,
    #[serde(default = "eps")]
    pub norm_eps: f64,
    #[serde(default = "balance")]
    pub balance_coef: f64,
    #[serde(default = "zcoef")]
    pub z_coef: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Routing {
    /// Every token picks its own module at every step.
    Token,
    /// All tokens of a chunk share one decision, made from the *previous* chunk
    /// (causal, and known one chunk ahead → prefetchable).
    Chunk,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ModularConfig {
    #[serde(default)]
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    /// Size of the pool of learned modules (no domains assigned).
    pub n_modules: usize,
    /// Hidden size of each module's SwiGLU.
    pub module_hidden: usize,
    /// Maximum number of routing steps (the computation path length).
    pub max_steps: usize,
    /// Steps before STOP is allowed.
    #[serde(default = "one")]
    pub min_steps: usize,
    /// Dense Transformer blocks before routing ("encoder").
    #[serde(default = "one")]
    pub n_prelude: usize,
    /// Dense Transformer blocks after routing ("tiny decoder").
    #[serde(default = "one")]
    pub n_coda: usize,
    /// MLP size of prelude/coda blocks (0 = LLaMA rule).
    #[serde(default)]
    pub block_hidden: usize,
    /// One attention layer reused at every step (true) or one per step (false).
    #[serde(default = "yes")]
    pub shared_attention: bool,
    pub routing: Routing,
    #[serde(default = "chunk")]
    pub chunk_size: usize,
    /// Allow the router to choose STOP (adaptive computation).
    #[serde(default = "yes")]
    pub stop: bool,
    pub max_seq_len: usize,
    #[serde(default = "theta")]
    pub rope_theta: f64,
    #[serde(default = "eps")]
    pub norm_eps: f64,
    #[serde(default = "balance")]
    pub balance_coef: f64,
    /// Penalty per expected module application (pushes toward STOP).
    #[serde(default = "compute")]
    pub compute_coef: f64,
    #[serde(default = "zcoef")]
    pub z_coef: f64,
    /// Training only: probability that a routing decision is replaced by a random module
    /// (never STOP). Without it the router can collapse to "always STOP", because a skipped
    /// step produces no gradient telling the router that continuing would have helped.
    #[serde(default = "explore")]
    pub explore: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DataSpec {
    /// Token files from `flame prepare`.
    Tokens { tokenizer: String, dataset_dir: String },
    /// On-the-fly synthetic tasks with controllable difficulty (byte tokenizer).
    Synthetic {
        tasks: Vec<crate::tasks::Task>,
        max_difficulty: usize,
    },
}

fn one() -> usize {
    1
}
fn yes() -> bool {
    true
}
fn chunk() -> usize {
    16
}
fn theta() -> f64 {
    10_000.0
}
fn eps() -> f64 {
    1e-5
}
fn balance() -> f64 {
    0.01
}
fn zcoef() -> f64 {
    1e-3
}
fn explore() -> f64 {
    0.1
}
fn compute() -> f64 {
    0.01
}
