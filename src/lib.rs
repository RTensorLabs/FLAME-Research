//! # flame-research — dynamically routed modular language models
//!
//! Hypothesis under test (see docs/research/):
//!
//! > Can a small language model dynamically construct a computation path through independently
//! > learned modules, using a shared latent workspace, while retaining comparable quality to a
//! > dense model at the same parameter budget?
//!
//! This crate provides the modular model, the baselines it must be compared against, tasks
//! with controllable difficulty, and tools to study routing locality / memory residency.

pub mod config;
pub mod dispatch;
pub mod modular;
pub mod moe;
pub mod tasks;
pub mod trace;

use anyhow::Result;
use candle_core::{Device, Result as CResult, Tensor};
use candle_nn::VarMap;
use config::ModelSpec;
use flame::model::{LanguageModel, ModelOutput, Transformer};

#[allow(clippy::large_enum_variant)] // one instance per process; boxing buys nothing
pub enum AnyModel {
    Dense(Transformer),
    Moe(moe::MoeLM),
    Modular(modular::ModularLM),
}

pub fn build(spec: &ModelSpec, device: &Device, seed: u64) -> Result<(VarMap, AnyModel)> {
    let varmap = VarMap::new();
    let vb = flame::init::seeded_var_builder(&varmap, seed, device);
    let model = match spec {
        ModelSpec::Dense(c) => AnyModel::Dense(Transformer::new(c, vb)?),
        ModelSpec::Moe(c) => AnyModel::Moe(moe::MoeLM::new(c, vb)?),
        ModelSpec::Modular(c) => AnyModel::Modular(modular::ModularLM::new(c, vb)?),
    };
    Ok((varmap, model))
}

/// (total params, forward FLOPs/token at full depth, routable module params)
pub fn spec_sizes(spec: &ModelSpec) -> (usize, f64, usize) {
    match spec {
        ModelSpec::Dense(c) => (Transformer::count_params(c), Transformer::count_flops_per_token(c), 0),
        ModelSpec::Moe(c) => (moe::MoeLM::count_params(c), moe::MoeLM::active_flops_per_token(c), moe::MoeLM::expert_params(c)),
        ModelSpec::Modular(c) => (
            modular::ModularLM::count_params(c),
            modular::ModularLM::flops_per_token_at(c, c.max_steps as f64),
            modular::ModularLM::module_params(c),
        ),
    }
}

impl LanguageModel for AnyModel {
    fn forward(&self, input: &Tensor) -> CResult<ModelOutput> {
        match self {
            AnyModel::Dense(m) => m.forward(input),
            AnyModel::Moe(m) => m.forward(input),
            AnyModel::Modular(m) => m.forward(input),
        }
    }
    fn max_seq_len(&self) -> usize {
        match self {
            AnyModel::Dense(m) => m.max_seq_len(),
            AnyModel::Moe(m) => m.max_seq_len(),
            AnyModel::Modular(m) => m.max_seq_len(),
        }
    }
    fn n_params(&self) -> usize {
        match self {
            AnyModel::Dense(m) => m.n_params(),
            AnyModel::Moe(m) => m.n_params(),
            AnyModel::Modular(m) => m.n_params(),
        }
    }
    fn flops_per_token(&self) -> f64 {
        match self {
            AnyModel::Dense(m) => m.flops_per_token(),
            AnyModel::Moe(m) => m.flops_per_token(),
            AnyModel::Modular(m) => m.flops_per_token(),
        }
    }
    fn set_mode(&self, training: bool, step: u64, micro: usize) {
        match self {
            AnyModel::Dense(m) => m.set_mode(training, step, micro),
            AnyModel::Moe(m) => m.set_mode(training, step, micro),
            AnyModel::Modular(m) => m.set_mode(training, step, micro),
        }
    }
    fn describe(&self) -> String {
        match self {
            AnyModel::Dense(m) => m.describe(),
            AnyModel::Moe(m) => m.describe(),
            AnyModel::Modular(m) => m.describe(),
        }
    }
}
