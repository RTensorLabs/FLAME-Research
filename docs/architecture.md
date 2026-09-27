# flame-research architecture and data flow

How the research code is built: the models being compared, how the modular model routes
tokens, and how data flows from training to the final comparison tables. Diagrams are drawn
by GitHub automatically (Mermaid). The scientific reasoning is in
[modular-architecture.md](modular-architecture.md); the code-level decisions are in
[developer-guide.md](developer-guide.md).

---

## 1. The big picture

```mermaid
flowchart LR
    subgraph DATA["Data"]
        SYN["synthetic tasks<br/>(generated on the fly)"]
        TS["TinyStories<br/>(prepared with FLAME)"]
    end
    subgraph MODELS["Five models, same budget"]
        DT["dense-total<br/>(FLAME Transformer)"]
        DA["dense-active<br/>(smaller Transformer)"]
        MOE["MoE<br/>(experts per layer)"]
        MT["modular-token"]
        MC["modular-chunk"]
    end
    subgraph TRAIN["Training"]
        TR["FLAME Trainer<br/>(pausable)"]
    end
    subgraph ANALYSIS["Analysis"]
        EV["eval-tasks<br/>accuracy + steps per difficulty"]
        CMP["compare<br/>one table"]
        TRC["trace<br/>which module per token"]
        SIM["simulate<br/>limited GPU memory"]
    end
    SYN & TS --> TR
    DT & DA & MOE & MT & MC --> TR
    TR --> RUNS["runs/NAME/"]
    RUNS --> EV & CMP & TRC
    TRC --> SIM
```

---

## 2. Code structure

```mermaid
flowchart TD
    MAIN["main.rs<br/>CLI: train · params · eval-tasks · trace · simulate · compare"]
    LIB["lib.rs<br/>AnyModel · build() · sizes"]
    CONFIG["config.rs<br/>kind = dense | moe | modular<br/>data = tokens | synthetic"]
    MODULAR["modular.rs<br/>ModularLM"]
    MOERS["moe.rs<br/>MoeLM"]
    DISPATCH["dispatch.rs<br/>sparse dispatch · balance loss · z-loss"]
    TASKS["tasks.rs<br/>add · chain · brackets"]
    TRACE["trace.rs<br/>traces · locality · simulator"]
    FLAME["FLAME library<br/>Trainer · Transformer · Block · attention · SwiGLU · data"]
    MAIN --> LIB & CONFIG & TASKS & TRACE
    LIB --> MODULAR & MOERS & FLAME
    MODULAR --> DISPATCH & FLAME
    MOERS --> DISPATCH & FLAME
    TASKS --> FLAME
```

All models reuse FLAME's building blocks (attention, SwiGLU, RMSNorm) and FLAME's trainer, so
the comparison is fair: only the architecture differs.

---

## 3. The modular model

```mermaid
flowchart TD
    IDS["tokens"] --> EMB["Embedding"] --> PRE["Prelude<br/>(1 normal Transformer block)"]
    PRE --> WS[("Workspace h<br/>one vector per token")]
    subgraph STEP["Routing step s (repeated up to max_steps = 4)"]
        R["Router<br/>looks at h (+ step number)<br/>→ pick 1 of 16 modules or STOP"]
        A["Shared attention<br/>tokens exchange information"]
        M["Chosen module<br/>(small SwiGLU)"]
        R -->|"not STOP"| A --> M
        R -->|"STOP"| FROZEN["token frozen<br/>for remaining steps"]
    end
    WS --> R
    M -->|"h += gate × module(h)"| WS
    WS --> CODA["Coda<br/>(1 normal Transformer block)"] --> HEAD["LM head → next-token scores"]
```

In plain words:
- Every token has a **workspace** vector (its current "thoughts").
- At each step, a **router** chooses which of the 16 **modules** should update the workspace,
  or chooses **STOP** if no more work is needed.
- **Attention** lets tokens share information at every step; the chosen **module** transforms it.
- Different tokens can take different paths, e.g. `module 3 → module 7 → STOP` or `module 1 → STOP`.
- **Only the chosen module runs** for each token (sparse dispatch), so computation follows the path length.

### Token routing vs chunk routing

```mermaid
flowchart LR
    subgraph TOKEN["routing = token"]
        T1["token 1 → m3"]
        T2["token 2 → m7"]
        T3["token 3 → m1"]
    end
    subgraph CHUNK["routing = chunk (16 tokens)"]
        C0["chunk 0<br/>decided by a learned start vector"] --> C1["chunk 1<br/>decided from the average of chunk 0"] --> C2["chunk 2<br/>decided from chunk 1"]
    end
```

- **Token routing:** most flexible, but neighbouring tokens use different modules, so all
  modules stay busy (bad for memory saving).
- **Chunk routing:** 16 tokens share one decision, made from the *previous* chunk. It can't
  see the future (so it's fair), and the modules needed next are known *one chunk ahead*, so a
  runtime could load them early.

### How the router learns

| mechanism | why |
|---|---|
| gate = router probability × module output | gives the router a learning signal |
| load-balancing loss | stops one module taking all the tokens |
| z-loss | keeps router scores stable |
| compute penalty | rewards STOP (less computation) |
| exploration (10% random module during training) | prevents "always STOP" collapse (found in the first test) |

---

## 4. The baselines

```mermaid
flowchart LR
    subgraph DENSE["Dense (FLAME Transformer)"]
        D1["Block"] --> D2["Block"] --> D3["…"] --> D4["Block"]
    end
    subgraph MOEM["MoE"]
        M1["Attention"] --> MR["Router"] --> ME["top-2 of 8 experts"] --> M2["next layer…"]
    end
```

| model | total params | compute per token | question it answers |
|---|---|---|---|
| dense-total | ≈ 4.9 M | all of it | does modular lose quality at the same size? |
| dense-active | ≈ 3.3 M | ≈ modular's | does routing beat simply using a smaller model? |
| MoE | ≈ 5.1 M | top-2 experts per layer | does the workspace + reuse add anything beyond standard MoE? |
| modular-token / -chunk | ≈ 5.1 M | depends on steps taken | the hypothesis |

---

## 5. Data flow

### Synthetic tasks

```mermaid
flowchart LR
    SEED["(seed, step, micro)"] --> RNG["random generator"]
    RNG --> EX["example<br/>task + difficulty"]
    EX --> FMT["'482+907=' → answer '9831'<br/>'q=4;x=q;?x=' → '4'<br/>'(()())=' → '1'"]
    FMT --> ENC["bytes → tokens,<br/>padded to 64"]
    ENC --> MASK["loss mask:<br/>only answer tokens count"]
    MASK --> BATCH["Batch → Trainer"]
```

Generated fresh at every step (infinite data), yet reproducible, because it depends only on the step number.

### Analysis pipeline

```mermaid
flowchart LR
    RUN["trained run"] -->|"eval-tasks"| ACC["accuracy + avg steps<br/>per task × difficulty<br/>eval_tasks.json"]
    RUN -->|"trace"| TR["trace.jsonl<br/>module ids per token"]
    TR -->|"simulate"| SIMR["locality per 16/64/256 tokens<br/>+ cache hit rate, stalls, slowdown"]
    RUN & ACC -->|"compare"| TAB["comparison table<br/>loss · params · steps · FLOPs · speed · accuracy"]
```

### The simulator

```mermaid
flowchart TD
    TOK["next token in trace"] --> NEED["modules it needs"]
    NEED --> HIT{"in cache?"}
    HIT -->|yes| RUNM["compute"]
    HIT -->|no| LOAD["load from slow memory<br/>(size ÷ bandwidth)"] --> STALL["wait if not ready"] --> RUNM
    RUNM --> TOK
    CHUNKP["chunk routing:<br/>prefetch the next chunk's modules"] -.-> LOAD
```

It answers: "if only N modules fit in GPU memory, how much slower would the model be?"

---

## 6. Run folder (same as FLAME)

```text
runs/tasks-modular-chunk/
├── config.toml          frozen research config (model kind + data kind)
├── checkpoints/latest/  weights + optimizer + state
├── best/                best validation weights
├── metrics.jsonl        logs incl. avg_steps, use_m0…, use_stop, aux
├── sessions.log
└── eval_tasks.json      after eval-tasks
```
