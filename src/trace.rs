//! Routing traces, locality metrics and a memory-residency simulator.
//!
//! The question "could unused modules stay out of VRAM?" can be answered long before writing a
//! streaming runtime: record which module every token used, then replay those decisions through
//! a simple model of a memory hierarchy. At 1–10 M parameters every weight fits in cache, so
//! *measuring* a real runtime would say nothing; *simulating* with realistic sizes/bandwidths
//! does (use `--scale` to pretend each module is N× larger).
//!
//! Trace format (JSONL): first line = [`TraceHeader`], then one [`TraceSeq`] per sequence.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Write};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceHeader {
    /// "modular" or "moe"
    pub model: String,
    /// Number of distinct routable modules (MoE: layers × experts).
    pub n_modules: usize,
    pub module_params: usize,
    /// Parameters that are always needed (embeddings, attention, prelude/coda, …).
    pub shared_params: usize,
    /// "token" or "chunk"
    pub routing: String,
    pub chunk_size: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceSeq {
    /// For every token: the module ids it executed, in order.
    pub tokens: Vec<Vec<u32>>,
}

pub fn write_trace(path: &Path, header: &TraceHeader, seqs: &[TraceSeq]) -> Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(f, "{}", serde_json::to_string(header)?)?;
    for s in seqs {
        writeln!(f, "{}", serde_json::to_string(s)?)?;
    }
    Ok(())
}

pub fn read_trace(path: &Path) -> Result<(TraceHeader, Vec<TraceSeq>)> {
    let f = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut lines = f.lines();
    let header: TraceHeader = serde_json::from_str(&lines.next().ok_or_else(|| anyhow::anyhow!("empty trace"))??)?;
    let seqs = lines.map(|l| Ok(serde_json::from_str(&l?)?)).collect::<Result<Vec<_>>>()?;
    Ok((header, seqs))
}

/// Average number of *distinct* modules used inside non-overlapping windows of `w` tokens.
/// Low numbers = good locality = a small cache would suffice.
pub fn unique_per_window(seqs: &[TraceSeq], w: usize) -> f64 {
    let mut total = 0.0;
    let mut n = 0.0;
    for s in seqs {
        for win in s.tokens.chunks(w) {
            if win.len() < w {
                continue;
            }
            let set: HashSet<u32> = win.iter().flatten().copied().collect();
            total += set.len() as f64;
            n += 1.0;
        }
    }
    if n > 0.0 {
        total / n
    } else {
        f64::NAN
    }
}

pub fn usage_histogram(seqs: &[TraceSeq], n_modules: usize) -> Vec<f64> {
    let mut h = vec![0f64; n_modules];
    let mut total = 0f64;
    for s in seqs {
        for t in &s.tokens {
            for &m in t {
                if (m as usize) < n_modules {
                    h[m as usize] += 1.0;
                    total += 1.0;
                }
            }
        }
    }
    h.iter().map(|x| x / total.max(1.0)).collect()
}

#[derive(Debug, Clone)]
pub struct SimConfig {
    /// How many modules fit in fast memory at once.
    pub cache_slots: usize,
    /// Bytes per parameter (2 = fp16/bf16, 1 = int8, 0.5 = int4).
    pub bytes_per_param: f64,
    /// Multiply module size (simulate the same routing on a bigger model).
    pub scale: f64,
    /// Slow → fast memory bandwidth in GB/s (NVMe ≈ 2–7, PCIe 4 x16 ≈ 20, phone UFS ≈ 1–4).
    pub bandwidth_gbs: f64,
    /// Fixed per-load latency in microseconds.
    pub latency_us: f64,
    /// Compute time of one module application in microseconds.
    pub module_us: f64,
    /// Compute time of the always-resident part per token in microseconds.
    pub base_us: f64,
    /// Issue loads as soon as a decision is known (chunk routing knows a whole chunk ahead).
    pub prefetch: bool,
}

#[derive(Debug, Clone, Default)]
pub struct SimResult {
    pub tokens: usize,
    pub module_uses: usize,
    pub misses: usize,
    pub stall_us: f64,
    pub total_us: f64,
    pub resident_us: f64,
    pub module_mb: f64,
    pub cache_mb: f64,
    pub all_modules_mb: f64,
}

impl SimResult {
    pub fn hit_rate(&self) -> f64 {
        1.0 - self.misses as f64 / self.module_uses.max(1) as f64
    }
    pub fn slowdown(&self) -> f64 {
        self.total_us / self.resident_us.max(1e-9)
    }
}

/// Replays tokens one at a time (batch-1 autoregressive decoding) through an LRU cache.
pub fn simulate(h: &TraceHeader, seqs: &[TraceSeq], c: &SimConfig) -> SimResult {
    let module_bytes = h.module_params as f64 * c.scale * c.bytes_per_param;
    let load_us = c.latency_us + module_bytes / (c.bandwidth_gbs * 1e9) * 1e6;
    let mut r = SimResult {
        module_mb: module_bytes / 1e6,
        cache_mb: module_bytes * c.cache_slots as f64 / 1e6,
        all_modules_mb: module_bytes * h.n_modules as f64 / 1e6,
        ..Default::default()
    };
    let chunked = h.routing == "chunk" && c.prefetch;

    for s in seqs {
        // cache state: module -> (ready_time, last_use)
        let mut cache: HashMap<u32, (f64, f64)> = HashMap::new();
        let mut clock = 0.0f64;
        let mut io_free = 0.0f64;
        let mut misses = 0usize;
        let request = |m: u32, now: f64, cache: &mut HashMap<u32, (f64, f64)>, io_free: &mut f64, misses: &mut usize| {
            if let Some(e) = cache.get_mut(&m) {
                e.1 = now;
                return;
            }
            if cache.len() >= c.cache_slots.max(1) {
                // evict least-recently used module that is already loaded
                if let Some((&victim, _)) = cache.iter().filter(|(_, v)| v.0 <= now).min_by(|a, b| a.1 .1.total_cmp(&b.1 .1)) {
                    cache.remove(&victim);
                } else if let Some((&victim, _)) = cache.iter().min_by(|a, b| a.1 .1.total_cmp(&b.1 .1)) {
                    cache.remove(&victim);
                }
            }
            let start = now.max(*io_free);
            let ready = start + load_us;
            *io_free = ready;
            *misses += 1;
            cache.insert(m, (ready, now));
        };
        for (t, mods) in s.tokens.iter().enumerate() {
            if chunked && t % h.chunk_size.max(1) == 0 {
                // decisions for the whole chunk are known now → prefetch them
                let mut seen = HashSet::new();
                for tok in s.tokens.iter().skip(t).take(h.chunk_size) {
                    for &m in tok {
                        if seen.insert(m) && seen.len() <= c.cache_slots {
                            request(m, clock, &mut cache, &mut io_free, &mut misses);
                        }
                    }
                }
            }
            clock += c.base_us;
            r.resident_us += c.base_us;
            for &m in mods {
                request(m, clock, &mut cache, &mut io_free, &mut misses);
                let ready = cache[&m].0;
                if ready > clock {
                    r.stall_us += ready - clock;
                    clock = ready;
                }
                clock += c.module_us;
                r.resident_us += c.module_us;
                if let Some(e) = cache.get_mut(&m) {
                    e.1 = clock;
                }
                r.module_uses += 1;
            }
            r.tokens += 1;
        }
        r.misses += misses;
        r.total_us += clock;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(routing: &str) -> TraceHeader {
        TraceHeader { model: "test".into(), n_modules: 8, module_params: 1_000_000, shared_params: 0, routing: routing.into(), chunk_size: 4 }
    }

    #[test]
    fn locality_metric() {
        let seqs = vec![TraceSeq { tokens: vec![vec![0], vec![0], vec![1], vec![1], vec![2], vec![3], vec![4], vec![5]] }];
        assert_eq!(unique_per_window(&seqs, 2), 1.5); // {0},{1},{2,3},{4,5}
        assert_eq!(unique_per_window(&seqs, 8), 6.0);
    }

    #[test]
    fn everything_resident_means_no_stalls_after_warmup() {
        let seqs = vec![TraceSeq { tokens: (0..100).map(|i| vec![(i % 2) as u32]).collect() }];
        let cfg = SimConfig { cache_slots: 8, bytes_per_param: 2.0, scale: 1.0, bandwidth_gbs: 1.0, latency_us: 0.0, module_us: 10.0, base_us: 10.0, prefetch: false };
        let r = simulate(&header("token"), &seqs, &cfg);
        assert_eq!(r.misses, 2); // only cold misses
        // thrashing with one slot: every alternate token misses
        let r1 = simulate(&header("token"), &seqs, &SimConfig { cache_slots: 1, ..cfg });
        assert_eq!(r1.misses, 100);
        assert!(r1.slowdown() > r.slowdown());
    }
}
