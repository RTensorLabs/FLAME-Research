//! `flame-research` — train and analyse dense / MoE / modular models. See research/README.md.

use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use clap::{Parser, Subcommand};
use flame::config::save_toml;
use flame::data::{BatchSource, TokenDataset};
use flame::model::LanguageModel;
use flame::tokenizer::Tokenizer;
use flame::trainer::{TrainOptions, Trainer};
use flame_research::config::{DataSpec, ModelSpec, ResearchConfig, Routing};
use flame_research::tasks::SyntheticTasks;
use flame_research::trace::{self, SimConfig, TraceHeader, TraceSeq};
use flame_research::{build, spec_sizes, AnyModel};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(name = "flame-research", version, about = "Experiments with dynamically routed modular language models")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Train (or resume) a dense / moe / modular model. Same pause options as `flame train`.
    Train {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        run: PathBuf,
        #[arg(long)]
        max_minutes: Option<f64>,
        #[arg(long)]
        steps: Option<u64>,
        #[arg(long, default_value_t = 1.0)]
        session_hours: f64,
        #[arg(long)]
        fresh: bool,
        #[arg(long)]
        cpu: bool,
    },
    /// Parameter counts and FLOPs of one or more configs (use this to match budgets).
    Params {
        #[arg(required = true, num_args = 1..)]
        configs: Vec<PathBuf>,
    },
    /// Accuracy and computation per (task, difficulty) on synthetic tasks.
    EvalTasks {
        #[arg(long)]
        run: PathBuf,
        #[arg(long, default_value_t = 100)]
        per_cell: usize,
        /// Evaluate up to this difficulty (default: training max + 2, to test generalisation).
        #[arg(long)]
        max_difficulty: Option<usize>,
        #[arg(long)]
        cpu: bool,
    },
    /// Record routing decisions on validation data (modular / moe runs).
    Trace {
        #[arg(long)]
        run: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 8)]
        batches: usize,
        #[arg(long)]
        cpu: bool,
    },
    /// Locality metrics + memory-hierarchy simulation of a routing trace.
    Simulate {
        #[arg(long)]
        trace: PathBuf,
        /// Modules that fit in fast memory. Omit to sweep 1..=n_modules.
        #[arg(long)]
        slots: Option<usize>,
        #[arg(long, default_value_t = 3.0)]
        bandwidth_gbs: f64,
        #[arg(long, default_value_t = 50.0)]
        latency_us: f64,
        #[arg(long, default_value_t = 2.0)]
        bytes_per_param: f64,
        /// Pretend every module is this many times larger.
        #[arg(long, default_value_t = 1.0)]
        scale: f64,
        #[arg(long, default_value_t = 200.0)]
        module_us: f64,
        #[arg(long, default_value_t = 500.0)]
        base_us: f64,
        #[arg(long)]
        no_prefetch: bool,
    },
    /// Side-by-side table of finished runs (the mandatory baseline comparison).
    Compare {
        #[arg(required = true, num_args = 1..)]
        runs: Vec<PathBuf>,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Train { config, run, max_minutes, steps, session_hours, fresh, cpu } => train(&config, &run, max_minutes, steps, session_hours, fresh, cpu),
        Cmd::Params { configs } => {
            println!("| config | kind | total params | module params | fwd MFLOPs/token (max depth) |");
            println!("|---|---|---:|---:|---:|");
            for c in configs {
                let cfg = load_config(&c)?;
                let (p, f, m) = spec_sizes(&cfg.model);
                println!("| {} | {} | {:.3} M | {:.3} M | {:.2} |", c.display(), kind(&cfg.model), p as f64 / 1e6, m as f64 / 1e6, f / 1e6);
            }
            Ok(())
        }
        Cmd::EvalTasks { run, per_cell, max_difficulty, cpu } => eval_tasks(&run, per_cell, max_difficulty, cpu),
        Cmd::Trace { run, out, batches, cpu } => record_trace(&run, &out, batches, cpu),
        Cmd::Simulate { trace: path, slots, bandwidth_gbs, latency_us, bytes_per_param, scale, module_us, base_us, no_prefetch } => {
            let (h, seqs) = trace::read_trace(&path)?;
            println!("trace: {} model, {} routable modules of {:.2} M params, routing = {}{}", h.model, h.n_modules, h.module_params as f64 / 1e6, h.routing,
                if h.routing == "chunk" { format!(" (chunk {})", h.chunk_size) } else { String::new() });
            println!("\nlocality (avg distinct modules per window; lower = more cache-friendly):");
            for w in [1, 16, 64, 256] {
                println!("  window {w:>4} tokens: {:>6.2} / {}", trace::unique_per_window(&seqs, w), h.n_modules);
            }
            let hist = trace::usage_histogram(&seqs, h.n_modules);
            let shown: Vec<String> = hist.iter().take(16).map(|x| format!("{:.2}", x)).collect();
            println!("usage share per module: [{}{}]", shown.join(", "), if hist.len() > 16 { ", …" } else { "" });
            let base = SimConfig { cache_slots: 1, bytes_per_param, scale, bandwidth_gbs, latency_us, module_us, base_us, prefetch: !no_prefetch };
            let slot_list: Vec<usize> = match slots {
                Some(s) => vec![s],
                None => (1..=h.n_modules).filter(|s| *s <= 4 || s % 2 == 0 || *s == h.n_modules).collect(),
            };
            println!("\n| cache slots | cache MB | hit rate | stall % of time | slowdown vs all-resident |");
            println!("|---:|---:|---:|---:|---:|");
            for s in slot_list {
                let r = trace::simulate(&h, &seqs, &SimConfig { cache_slots: s, ..base.clone() });
                println!("| {s} | {:.1} | {:.1}% | {:.1}% | {:.2}× |", r.cache_mb, 100.0 * r.hit_rate(), 100.0 * r.stall_us / r.total_us.max(1e-9), r.slowdown());
            }
            let r = trace::simulate(&h, &seqs, &SimConfig { cache_slots: h.n_modules, ..base });
            println!("(all {} modules = {:.1} MB; module = {:.2} MB at {bytes_per_param} B/param × scale {scale})", h.n_modules, r.all_modules_mb, r.module_mb);
            Ok(())
        }
        Cmd::Compare { runs } => compare(&runs),
    }
}

fn kind(m: &ModelSpec) -> &'static str {
    match m {
        ModelSpec::Dense(_) => "dense",
        ModelSpec::Moe(_) => "moe",
        ModelSpec::Modular(_) => "modular",
    }
}

fn load_config(path: &Path) -> Result<ResearchConfig> {
    let mut cfg: ResearchConfig = flame::config::load_toml(path)?;
    if cfg.model.vocab() == 0 {
        let v = match &cfg.data {
            DataSpec::Tokens { tokenizer, .. } => Tokenizer::load(tokenizer).context("load the tokenizer named in [data]")?.vocab_size(),
            DataSpec::Synthetic { .. } => Tokenizer::Byte.vocab_size(),
        };
        cfg.model.set_vocab(v);
    }
    Ok(cfg)
}

fn make_source(cfg: &ResearchConfig) -> Result<Box<dyn BatchSource>> {
    Ok(match &cfg.data {
        DataSpec::Tokens { dataset_dir, .. } => Box::new(TokenDataset::open(dataset_dir, cfg.train.seq_len, cfg.train.micro_batch_size, cfg.train.seed)?),
        DataSpec::Synthetic { tasks, max_difficulty } => Box::new(SyntheticTasks {
            tasks: tasks.clone(),
            max_difficulty: *max_difficulty,
            seq_len: cfg.train.seq_len,
            batch_size: cfg.train.micro_batch_size,
            seed: cfg.train.seed,
        }),
    })
}

fn train(config: &Path, run: &Path, max_minutes: Option<f64>, steps: Option<u64>, session_hours: f64, fresh: bool, cpu: bool) -> Result<()> {
    if fresh && run.exists() {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
        let bak = PathBuf::from(format!("{}.bak-{now}", run.display()));
        std::fs::rename(run, &bak)?;
        println!("[research] --fresh: moved the old run to {}", bak.display());
    }
    let cfg = load_config(config)?;
    let frozen = run.join("config.toml");
    if frozen.exists() {
        let old: ResearchConfig = flame::config::load_toml(&frozen)?;
        anyhow::ensure!(
            old.model == cfg.model && old.data == cfg.data,
            "[model]/[data] differ from the run's frozen config {}; use a new --run or --fresh",
            frozen.display()
        );
    }
    std::fs::create_dir_all(run)?;
    save_toml(&cfg, &frozen)?;
    let device = flame::select_device(cpu)?;
    let (mut varmap, model) = build(&cfg.model, &device, cfg.train.seed)?;
    let mut source = make_source(&cfg)?;
    let mut trainer = Trainer {
        model: &model,
        varmap: &mut varmap,
        cfg: &cfg.train,
        run_dir: run,
        device: &device,
        opts: TrainOptions { max_minutes, session_steps: steps, session_hours, quiet: false },
        sampler: None,
    };
    trainer.run(source.as_mut())?;
    Ok(())
}

fn load_run(run: &Path, device: &Device) -> Result<(ResearchConfig, AnyModel)> {
    let cfg: ResearchConfig = flame::config::load_toml(run.join("config.toml")).context("not a research run directory")?;
    let (mut vm, model) = build(&cfg.model, device, cfg.train.seed)?;
    let p = flame::checkpoint::load_weights(run, &mut vm, true)?;
    eprintln!("[research] loaded {}", p.display());
    Ok((cfg, model))
}

fn eval_tasks(run: &Path, per_cell: usize, max_difficulty: Option<usize>, cpu: bool) -> Result<()> {
    let device = flame::select_device(cpu)?;
    let (cfg, model) = load_run(run, &device)?;
    let DataSpec::Synthetic { tasks, max_difficulty: train_max } = &cfg.data else {
        anyhow::bail!("eval-tasks needs a run trained on synthetic data");
    };
    let maxd = max_difficulty.unwrap_or(train_max + 2);
    let src = SyntheticTasks { tasks: tasks.clone(), max_difficulty: *train_max, seq_len: cfg.train.seq_len, batch_size: 64, seed: 0 };
    let examples = src.eval_set(per_cell, maxd);
    let mut rows: Vec<serde_json::Value> = vec![];
    println!("| task | difficulty | accuracy | avg routing steps (answer tokens) |");
    println!("|---|---:|---:|---:|");
    for chunk in examples.chunk_by(|a, b| a.task == b.task && a.difficulty == b.difficulty) {
        let (mut correct, mut steps_sum, mut steps_n) = (0usize, 0f64, 0f64);
        for batch_ex in chunk.chunks(64) {
            let batch = src.batch_from_examples(batch_ex, &device)?;
            // exact match under teacher forcing == greedy decoding being fully correct
            let (logits, applied) = match &model {
                AnyModel::Modular(m) => {
                    let (o, info) = m.forward_detailed(&batch.input)?;
                    (o.logits, Some(info.applied))
                }
                other => (other.forward(&batch.input)?.logits, None),
            };
            let pred = logits.argmax(candle_core::D::Minus1)?.to_vec2::<u32>()?;
            let tgt = batch.target.to_vec2::<u32>()?;
            let mask = batch.mask.as_ref().unwrap().to_vec2::<f32>()?;
            let appl = applied.map(|a| a.to_vec2::<f32>()).transpose()?;
            for i in 0..batch_ex.len() {
                let ok = (0..tgt[i].len()).all(|t| mask[i][t] == 0.0 || pred[i][t] == tgt[i][t]);
                correct += ok as usize;
                if let Some(a) = &appl {
                    for t in 0..tgt[i].len() {
                        if mask[i][t] > 0.0 {
                            steps_sum += a[i][t] as f64;
                            steps_n += 1.0;
                        }
                    }
                }
            }
        }
        let acc = correct as f64 / chunk.len() as f64;
        let steps = if steps_n > 0.0 { format!("{:.2}", steps_sum / steps_n) } else { "–".into() };
        let marker = if chunk[0].difficulty > *train_max { " (unseen)" } else { "" };
        println!("| {} | {}{} | {:.1}% | {} |", chunk[0].task.name(), chunk[0].difficulty, marker, 100.0 * acc, steps);
        rows.push(serde_json::json!({"task": chunk[0].task.name(), "difficulty": chunk[0].difficulty, "accuracy": acc,
            "avg_steps": if steps_n > 0.0 { Some(steps_sum / steps_n) } else { None }}));
    }
    std::fs::write(run.join("eval_tasks.json"), serde_json::to_string_pretty(&rows)?)?;
    println!("\nsaved {}", run.join("eval_tasks.json").display());
    Ok(())
}

fn record_trace(run: &Path, out: &Path, batches: usize, cpu: bool) -> Result<()> {
    let device = flame::select_device(cpu)?;
    let (cfg, model) = load_run(run, &device)?;
    let mut src = make_source(&cfg)?;
    let val = src.val_batches(batches, &device)?;
    let (total, _, module_params) = spec_sizes(&cfg.model);
    let mut seqs: Vec<TraceSeq> = vec![];
    let header = match &model {
        AnyModel::Modular(m) => {
            let n = m.cfg.n_modules as u32;
            for b in &val {
                let (_, info) = m.forward_detailed(&b.input)?;
                let (bs, t) = b.input.dims2()?;
                for i in 0..bs {
                    let tokens = (0..t).map(|p| info.choices.iter().map(|step| step[i][p]).filter(|&c| c < n).collect()).collect();
                    seqs.push(TraceSeq { tokens });
                }
            }
            TraceHeader {
                model: "modular".into(),
                n_modules: m.cfg.n_modules,
                module_params,
                shared_params: total - m.cfg.n_modules * module_params,
                routing: match m.cfg.routing {
                    Routing::Token => "token".into(),
                    Routing::Chunk => "chunk".into(),
                },
                chunk_size: m.cfg.chunk_size,
            }
        }
        AnyModel::Moe(m) => {
            let e = m.cfg.n_experts as u32;
            for b in &val {
                let (_, layers) = m.forward_detailed(&b.input)?;
                let (bs, t) = b.input.dims2()?;
                for i in 0..bs {
                    let tokens = (0..t).map(|p| layers.iter().enumerate().map(|(l, ch)| l as u32 * e + ch[i * t + p]).collect()).collect();
                    seqs.push(TraceSeq { tokens });
                }
            }
            TraceHeader {
                model: "moe".into(),
                n_modules: m.cfg.n_layers * m.cfg.n_experts,
                module_params,
                shared_params: total - m.cfg.n_layers * m.cfg.n_experts * module_params,
                routing: "token".into(),
                chunk_size: 1,
            }
        }
        AnyModel::Dense(_) => anyhow::bail!("dense models have no routing to trace"),
    };
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    trace::write_trace(out, &header, &seqs)?;
    println!("wrote {} sequences to {} — next: flame-research simulate --trace {}", seqs.len(), out.display(), out.display());
    let _ = Tensor::zeros((), candle_core::DType::F32, &device)?;
    Ok(())
}

fn compare(runs: &[PathBuf]) -> Result<()> {
    println!("| run | kind | params | best val loss | avg steps | fwd MFLOPs/token | train h | tokens/s | task acc |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|");
    for run in runs {
        let cfg: ResearchConfig = match flame::config::load_toml(run.join("config.toml")) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping {}: {e}", run.display());
                continue;
            }
        };
        let state: Option<flame::checkpoint::TrainState> =
            flame::checkpoint::find_latest(run).and_then(|d| std::fs::read_to_string(d.join("state.json")).ok()).and_then(|s| serde_json::from_str(&s).ok());
        // average of the last few logged avg_steps values
        let mut steps_hist = vec![];
        if let Ok(text) = std::fs::read_to_string(run.join("metrics.jsonl")) {
            for line in text.lines() {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                    if let Some(s) = v.get("stats").and_then(|s| s.get("avg_steps")).and_then(|x| x.as_f64()) {
                        steps_hist.push(s);
                    }
                }
            }
        }
        let tail = &steps_hist[steps_hist.len().saturating_sub(5)..];
        let avg_steps = (!tail.is_empty()).then(|| tail.iter().sum::<f64>() / tail.len() as f64);
        let (params, mut flops, _) = spec_sizes(&cfg.model);
        if let (ModelSpec::Modular(c), Some(s)) = (&cfg.model, avg_steps) {
            flops = flame_research::modular::ModularLM::flops_per_token_at(c, s);
        }
        let acc = std::fs::read_to_string(run.join("eval_tasks.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<Vec<serde_json::Value>>(&s).ok())
            .map(|rows| {
                let v: Vec<f64> = rows.iter().filter_map(|r| r["accuracy"].as_f64()).collect();
                format!("{:.1}%", 100.0 * v.iter().sum::<f64>() / v.len().max(1) as f64)
            })
            .unwrap_or_else(|| "–".into());
        let (best, hours, tps) = match &state {
            Some(s) => (
                s.best_val_loss.map(|b| format!("{b:.4}")).unwrap_or("–".into()),
                format!("{:.2}", s.train_seconds / 3600.0),
                format!("{:.0}", s.tokens_seen as f64 / s.train_seconds.max(1e-9)),
            ),
            None => ("–".into(), "–".into(), "–".into()),
        };
        println!(
            "| {} | {} | {:.2} M | {} | {} | {:.2} | {} | {} | {} |",
            run.display(),
            kind(&cfg.model),
            params as f64 / 1e6,
            best,
            avg_steps.map(|s| format!("{s:.2}")).unwrap_or("–".into()),
            flops / 1e6,
            hours,
            tps,
            acc
        );
    }
    Ok(())
}
