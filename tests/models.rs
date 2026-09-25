//! Correctness checks for the research models. The causality test is the most important one:
//! a leak of future tokens (easy to introduce with a "global workspace" or sequence-level
//! routing) makes validation loss look impossibly good.

use candle_core::{Device, IndexOp, Tensor};
use flame::model::LanguageModel;
use flame_research::config::{ModelSpec, ModularConfig, MoeConfig, Routing};
use flame_research::build;

fn modular(routing: Routing, stop: bool) -> ModelSpec {
    ModelSpec::Modular(ModularConfig {
        vocab_size: 258, d_model: 64, n_heads: 4, n_modules: 4, module_hidden: 96, max_steps: 3, min_steps: 1,
        n_prelude: 1, n_coda: 1, block_hidden: 0, shared_attention: true, routing, chunk_size: 4, stop,
        max_seq_len: 64, rope_theta: 10_000.0, norm_eps: 1e-5, balance_coef: 0.01, compute_coef: 0.01, z_coef: 1e-3, explore: 0.1,
    })
}

fn moe() -> ModelSpec {
    ModelSpec::Moe(MoeConfig {
        vocab_size: 258, d_model: 64, n_layers: 2, n_heads: 4, n_experts: 4, expert_hidden: 96, top_k: 2,
        max_seq_len: 64, rope_theta: 10_000.0, norm_eps: 1e-5, balance_coef: 0.01, z_coef: 1e-3,
    })
}

fn assert_causal(spec: &ModelSpec) {
    let dev = Device::Cpu;
    let (_vm, model) = build(spec, &dev, 3).unwrap();
    let a: Vec<u32> = (0..19).map(|i| (i * 13 % 250) as u32).collect();
    let mut b = a.clone();
    for x in b.iter_mut().skip(9) {
        *x = 7;
    }
    let run = |ids: &[u32]| model.forward(&Tensor::new(ids, &dev).unwrap().unsqueeze(0).unwrap()).unwrap().logits;
    let (la, lb) = (run(&a), run(&b));
    let d = (la.i((.., ..9)).unwrap() - lb.i((.., ..9)).unwrap()).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
    assert!(d < 1e-5, "{}: future leaked into the past (max diff {d})", model.describe());
}

#[test]
fn modular_token_routing_is_causal() {
    assert_causal(&modular(Routing::Token, true));
}

#[test]
fn modular_chunk_routing_is_causal() {
    assert_causal(&modular(Routing::Chunk, true));
    assert_causal(&modular(Routing::Chunk, false));
}

#[test]
fn moe_is_causal() {
    assert_causal(&moe());
}

#[test]
fn router_and_modules_receive_gradients() {
    let dev = Device::Cpu;
    let (vm, model) = build(&modular(Routing::Token, true), &dev, 1).unwrap();
    let ids = Tensor::new(&[[1u32, 5, 9, 13, 17, 21, 25, 29]], &dev).unwrap();
    let out = model.forward(&ids).unwrap();
    let loss = (flame::model::lm_loss(&out.logits, &ids, None).unwrap() + out.aux_loss.unwrap()).unwrap();
    let grads = loss.backward().unwrap();
    let data = vm.data().lock().unwrap();
    for name in ["router.weight", "step_emb", "prelude.0.attn.q_proj.weight"] {
        let g = grads.get(data[name].as_tensor()).unwrap_or_else(|| panic!("no gradient for {name}"));
        let n = g.abs().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(n > 0.0, "zero gradient for {name}");
    }
    // at least one module was used and got a gradient
    let any_module = (0..4).any(|j| grads.get(data[&format!("modules.{j}.up.weight")].as_tensor()).is_some());
    assert!(any_module);
}

#[test]
fn param_counts_match_actual_variables() {
    let dev = Device::Cpu;
    for spec in [modular(Routing::Chunk, true), moe()] {
        let (vm, model) = build(&spec, &dev, 1).unwrap();
        let actual: usize = vm.all_vars().iter().map(|v| v.elem_count()).sum();
        assert_eq!(actual, model.n_params(), "{}", model.describe());
    }
}
