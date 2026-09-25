//! Synthetic tasks with a *known, controllable difficulty*.
//!
//! At 1–10 M parameters, language-modelling loss is a noisy signal for questions like "does the
//! router spend more steps on harder inputs?". These tasks make difficulty explicit so that we
//! can measure accuracy *and* computation (average routing steps) per difficulty level.
//!
//! | task       | example (difficulty 3)          | answer | difficulty means            |
//! |------------|---------------------------------|--------|-----------------------------|
//! | `add`      | `482+907=`                      | `9831` | digits per operand          |
//! | `chain`    | `q=4;x=q;k=x;m=2;?k=`           | `4`    | variable hops to resolve    |
//! | `brackets` | `(()(()))=`                     | `1`    | pairs of brackets           |
//!
//! `add` answers are written **least-significant digit first** (482+907=1389 → `9831`), the
//! standard trick that makes addition learnable left-to-right by small models.
//!
//! Examples are generated on the fly from `(seed, step, micro)` → infinite data, and
//! resumable without state, exactly like `flame::data`.

use anyhow::Result;
use candle_core::{Device, Tensor};
use flame::data::{step_rng, Batch, BatchSource};
use flame::tokenizer::{EOS_ID, PAD_ID};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    Add,
    Chain,
    Brackets,
}

impl Task {
    pub fn name(&self) -> &'static str {
        match self {
            Task::Add => "add",
            Task::Chain => "chain",
            Task::Brackets => "brackets",
        }
    }
}

pub struct Example {
    pub task: Task,
    pub difficulty: usize,
    pub prompt: String,
    pub answer: String,
}

pub fn make_example(task: Task, difficulty: usize, rng: &mut StdRng) -> Example {
    let d = difficulty.max(1);
    let (prompt, answer) = match task {
        Task::Add => {
            let num = |rng: &mut StdRng| -> u64 {
                let lo = if d == 1 { 0 } else { 10u64.pow(d as u32 - 1) };
                rng.random_range(lo..10u64.pow(d as u32))
            };
            let (a, b) = (num(rng), num(rng));
            (format!("{a}+{b}="), (a + b).to_string().chars().rev().collect())
        }
        Task::Chain => {
            let mut letters: Vec<char> = ('a'..='z').collect();
            letters.shuffle(rng);
            let value: u32 = rng.random_range(0..10);
            // v0 = value; v1 = v0; ... ; v_d = v_{d-1}; ask for v_d
            let chain: Vec<char> = letters[..=d].to_vec();
            let mut stmts = vec![format!("{}={}", chain[0], value)];
            for i in 1..=d {
                stmts.push(format!("{}={}", chain[i], chain[i - 1]));
            }
            // two distractor variables with their own values
            for &c in &letters[d + 1..d + 3] {
                stmts.push(format!("{}={}", c, rng.random_range(0..10)));
            }
            stmts.shuffle(rng);
            (format!("{};?{}=", stmts.join(";"), chain[d]), value.to_string())
        }
        Task::Brackets => {
            let balanced = rng.random_bool(0.5);
            let mut s = random_balanced(d, rng);
            if !balanced {
                // flip one bracket → always unbalanced (the count of '(' changes)
                let i = rng.random_range(0..s.len());
                s[i] = if s[i] == b'(' { b')' } else { b'(' };
            }
            (format!("{}=", String::from_utf8(s).unwrap()), if balanced { "1".into() } else { "0".into() })
        }
    };
    Example { task, difficulty: d, prompt, answer }
}

fn random_balanced(pairs: usize, rng: &mut StdRng) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 * pairs);
    let (mut open, mut close) = (pairs, pairs);
    while open + close > 0 {
        // can open if any left; can close if more opens than closes so far
        let can_close = close > open;
        if open > 0 && (!can_close || rng.random_bool(0.5)) {
            out.push(b'(');
            open -= 1;
        } else {
            out.push(b')');
            close -= 1;
        }
    }
    out
}

/// Encodes an example into (input, target, loss-mask) rows of length `seq_len`.
/// Only the answer tokens and the final EOS are trained on.
pub fn encode_example(ex: &Example, seq_len: usize) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let mut ids: Vec<u32> = ex.prompt.bytes().map(|b| b as u32).collect();
    let answer_start = ids.len();
    ids.extend(ex.answer.bytes().map(|b| b as u32));
    ids.push(EOS_ID);
    let answer_end = ids.len(); // exclusive
    ids.truncate(seq_len + 1);
    let mut input = vec![PAD_ID; seq_len];
    let mut target = vec![PAD_ID; seq_len];
    let mut mask = vec![0f32; seq_len];
    for i in 0..ids.len().saturating_sub(1) {
        input[i] = ids[i];
        target[i] = ids[i + 1];
        if i + 1 >= answer_start && i + 1 < answer_end {
            mask[i] = 1.0;
        }
    }
    (input, target, mask)
}

pub struct SyntheticTasks {
    pub tasks: Vec<Task>,
    pub max_difficulty: usize,
    pub seq_len: usize,
    pub batch_size: usize,
    pub seed: u64,
}

impl SyntheticTasks {
    pub fn batch_from_examples(&self, examples: &[Example], device: &Device) -> Result<Batch> {
        let t = self.seq_len;
        let (mut inp, mut tgt, mut msk) = (Vec::new(), Vec::new(), Vec::new());
        for ex in examples {
            let (i, g, m) = encode_example(ex, t);
            inp.extend(i);
            tgt.extend(g);
            msk.extend(m);
        }
        let b = examples.len();
        Ok(Batch {
            input: Tensor::from_vec(inp, (b, t), device)?,
            target: Tensor::from_vec(tgt, (b, t), device)?,
            mask: Some(Tensor::from_vec(msk, (b, t), device)?),
        })
    }

    pub fn sample(&self, rng: &mut StdRng, n: usize) -> Vec<Example> {
        (0..n)
            .map(|_| {
                let task = self.tasks[rng.random_range(0..self.tasks.len())];
                let d = rng.random_range(1..=self.max_difficulty);
                make_example(task, d, rng)
            })
            .collect()
    }

    /// Fixed evaluation set: `per_cell` examples for every (task, difficulty) pair.
    pub fn eval_set(&self, per_cell: usize, max_difficulty: usize) -> Vec<Example> {
        let mut rng = StdRng::seed_from_u64(0xE7A1);
        let mut out = Vec::new();
        for &task in &self.tasks {
            for d in 1..=max_difficulty {
                for _ in 0..per_cell {
                    out.push(make_example(task, d, &mut rng));
                }
            }
        }
        out
    }
}

impl BatchSource for SyntheticTasks {
    fn train_batch(&mut self, step: u64, micro: usize, device: &Device) -> Result<Batch> {
        let mut rng = step_rng(self.seed, step, micro);
        let ex = self.sample(&mut rng, self.batch_size);
        self.batch_from_examples(&ex, device)
    }

    fn val_batches(&mut self, n: usize, device: &Device) -> Result<Vec<Batch>> {
        let mut rng = StdRng::seed_from_u64(0xFEED);
        (0..n).map(|_| self.batch_from_examples(&self.sample(&mut rng, self.batch_size), device)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn examples_are_correct() {
        let mut rng = StdRng::seed_from_u64(1);
        for d in 1..6 {
            let ex = make_example(Task::Add, d, &mut rng);
            let (a, b) = ex.prompt.trim_end_matches('=').split_once('+').unwrap();
            let sum: u64 = a.parse::<u64>().unwrap() + b.parse::<u64>().unwrap();
            assert_eq!(ex.answer, sum.to_string().chars().rev().collect::<String>());
            let br = make_example(Task::Brackets, d, &mut rng);
            let s = br.prompt.trim_end_matches('=');
            let mut depth = 0i32;
            let mut ok = true;
            for c in s.chars() {
                depth += if c == '(' { 1 } else { -1 };
                ok &= depth >= 0;
            }
            assert_eq!(br.answer == "1", ok && depth == 0, "{}", br.prompt);
            let ch = make_example(Task::Chain, d, &mut rng);
            assert!(ch.prompt.ends_with('='));
        }
    }

    #[test]
    fn mask_covers_answer_only() {
        let ex = Example { task: Task::Add, difficulty: 1, prompt: "1+2=".into(), answer: "3".into() };
        let (inp, tgt, mask) = encode_example(&ex, 8);
        assert_eq!(&inp[..5], &[b'1' as u32, b'+' as u32, b'2' as u32, b'=' as u32, b'3' as u32]);
        assert_eq!(mask, vec![0., 0., 0., 1., 1., 0., 0., 0.]);
        assert_eq!(tgt[3], b'3' as u32);
        assert_eq!(tgt[4], EOS_ID);
    }
}
