<h1 align="center">agentic-fiscal-rag</h1>

<p align="center">
  <i>An agentic RAG system over fiscal/tax legislation: BGE-M3 hybrid retrieval,
  a deterministic test-covered compute layer, and a reinforcement-learning policy
  that learns <b>when</b> to retrieve, compute, answer — or escalate to a human.</i>
</p>

<p align="center">
  <a href="https://github.com/Abdirayimov/agentic-fiscal-rag/actions/workflows/ci.yml"><img src="https://github.com/Abdirayimov/agentic-fiscal-rag/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/retrieval-BGE--M3%20hybrid-5C3EE8" alt="BGE-M3">
  <img src="https://img.shields.io/badge/RL-tabular%20Q--learning-EE4C2C" alt="RL">
  <img src="https://img.shields.io/badge/storage-DB--less-2496ED" alt="DB-less">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey.svg" alt="License">
  <img src="https://img.shields.io/badge/status-reference%20implementation-orange.svg" alt="Status">
</p>

> **Reference implementation.** This is a clean-room reference architecture for a
> B2B fiscal assistant. The law corpus is **synthetic** — invented article
> numbers, wording and rates that *imitate the structure* of a consolidated tax
> code but reproduce no real legislative text. It is not legal or accounting
> advice, and the numbers are not the actual tax code of any jurisdiction. The
> code is original; the algorithms (BGE-M3, RRF, Q-learning) are the published
> originals. Drop in real documents and the same pipeline runs unchanged.

---

## The idea

Two responsibilities are kept **strictly separate**:

* **Knowledge** — hybrid retrieval over an article-level index, plus a
  deterministic, unit-tested compute layer. This is where facts and arithmetic
  live.
* **Decision** — an RL policy that chooses *which* rule to apply and *when*. The
  policy **never invents a number**; it only sequences tool calls.

Every answer is **reproducible** and carries an **audit trail** (which article,
which version, which function, which inputs → which value). The whole system is
**disk-based — no database server.**

The one principle that makes the RL honest: the policy's state is built
**strictly from signals an online system can observe** (retrieval confidence,
how many articles cleared the cutoff, tool-readiness, ambiguity). "Was the
correct article actually found" is *never* in the state — it lives only in the
training reward as hidden ground truth, surfaced through noisy signals.
Otherwise the policy learns to lean on information it can't see at inference
time, and looks great in simulation while failing in production.

## Demo

Build the index and ask the same question as of two different dates — the
effective-date filter returns two **different article versions**, and a
computation comes back with a full audit trail.

Real output from the **BGE-M3** backend (`fiscal-rag --config configs/bge_m3.yaml query ...`):

```jsonc
// "QQS stavkasi necha foiz"  --as-of 2024-01-01
{ "steps": ["RETRIEVE", "ANSWER"],
  "retrieved": [{ "modda": "258", "version": "v2023", "confidence": 0.4624,
                  "table_params": { "stavka_foiz": 12.0 } }, ...],
  "escalated": false,
  "answer": "258-modda (v2023) bo'yicha stavka: 12%." }

// SAME question  --as-of 2021-01-01  → the effective-date filter returns the prior redaction
{ "steps": ["RETRIEVE", "ANSWER"],
  "retrieved": [{ "modda": "258", "version": "v2019", "confidence": 0.4711,
                  "table_params": { "stavka_foiz": 15.0 } }, ...],
  "answer": "258-modda (v2019) bo'yicha stavka: 15%." }
```

A computation comes back with a complete, reconstructable **audit record**:

```jsonc
// "daromad solig'i stavkasini hisobla"  --as-of 2024-01-01  --base 5000000  --formula soliq_summasi
{ "steps": ["RETRIEVE", "CALCULATE", "ANSWER"],
  "calculation": {
    "function": "soliq_summasi", "applied_modda": "381", "version": "v2019",
    "source": "ish_haqi.docx",
    "inputs": { "baza_som": 5000000.0, "stavka_foiz": 12.0 },
    "value": 600000.0
  },
  "answer": "Natija: 600000. Qo'llangan: 381-modda (v2019), funksiya `soliq_summasi`, inputlar {...}." }
```

The rate (`12.0`) was lifted from the article's table at ingestion; the base
(`5000000`) came from the user; the policy only sequenced the calls. Nothing was
invented — and the answer states exactly which article, version and inputs
produced it.

## Architecture

```
.docx law documents
   │  article-level parse · table extraction · valid_from/valid_to · quality gate
   ▼
BGE-M3 (dense + sparse)  ── indexed once
   ▼
Storage (DB-less):   dense .npy   +   sparse dict (.json)   +   metadata .parquet
   │
   │  hybrid (RRF) → over-fetch top-20 → effective-date post-filter
   ▼
Retrieval signals: { confidence, n_relevant, ambiguous }   ← observable only
   │
   ▼
┌──────────────────────────────────────────────────────────────┐
│  RL POLICY  (tabular Q-learning, trained on a calibrated sim)  │
│    RETRIEVE ─┐                                                 │
│    CALCULATE ┼─► deterministic formula (version→article) ─┐    │
│    ANSWER ───┘                                            │    │
│    ESCALATE ─► HITL gate (learned behaviour + hard gate)  │    │
└───────────────────────────────────────────────────────────┼───┘
              ▲                                               ▼
              │ sim-to-real calibration            Audit log: article + version
              │ (real BGE-M3 distributions)        + function + args + value
              │                                               ▼
   labelled (question → article) pairs            Answer to the user + basis

   Transfer (planned):  train on QQS (VAT) → warm-start the Q-table →
              low-exploration fine-tune on payroll → diff the cells that
              changed. Expected: they cluster in the `ambiguous` states.
              This experiment has not been run yet — see Status.
```

## The layers

| Layer | What it does | Key files |
|-------|--------------|-----------|
| **Ingestion** | `.docx` → one chunk per article. Multi-stage heading detection (heading style → `^<n>-modda` regex → bold+blank heuristic). Rate tables lifted **structurally** to `key→value`, never embedded as prose. Effective-date / version joined from a curated sidecar. A **quality gate** scores parsing against a golden annotation and refuses to publish below threshold. | [chunker.py](src/fiscal_rag/ingestion/chunker.py), [tables.py](src/fiscal_rag/ingestion/tables.py), [quality_gate.py](src/fiscal_rag/ingestion/quality_gate.py) |
| **Storage** | BGE-M3 indexes once → `dense.npy` + `sparse.json` + `meta.parquet` + a manifest. No DB. A dependency-free **hashing embedder** stands in for tests/CI, so the package runs end-to-end without a 2 GB download. | [embedder.py](src/fiscal_rag/storage/embedder.py), [index.py](src/fiscal_rag/storage/index.py) |
| **Retrieval** | Dense + sparse fused with **Reciprocal Rank Fusion**; over-fetch then **effective-date post-filter**; emit only the three observable signals. Thresholds are **grid-searched** on a small validation set. | [hybrid.py](src/fiscal_rag/retrieval/hybrid.py), [filters.py](src/fiscal_rag/retrieval/filters.py), [signals.py](src/fiscal_rag/retrieval/signals.py), [tune.py](src/fiscal_rag/retrieval/tune.py) |
| **Compute** | Each formula is a separate, **test-covered** function in a registry. `CALCULATE` dispatches by name; the policy only fills arguments (rate from the article, base from the user). Every result is an `AuditRecord` bound to the article + version it used. | [registry.py](src/fiscal_rag/compute/registry.py), [audit.py](src/fiscal_rag/audit.py) |
| **Orchestration** | Observable-only state, four actions, **asymmetric reward** (a wrong answer hurts ~10× an escalation; needless escalation still costs, so the policy can't collapse onto "always escalate"). Tabular Q-learning — inspectable and diffable. Ships a heuristic policy so the agent answers today; `train --save table.json` persists a learned table and `query --qtable table.json` runs the agent with it instead. | [state.py](src/fiscal_rag/orchestration/state.py), [reward.py](src/fiscal_rag/orchestration/reward.py), [policy.py](src/fiscal_rag/orchestration/policy.py), [simulator.py](src/fiscal_rag/orchestration/simulator.py), [agent.py](src/fiscal_rag/orchestration/agent.py) |
| **Answering** | There is **no LLM anywhere in this repo — by design**. Answers are assembled from the retrieved article text and the audited compute result by a template; formulas are statically registered, typed Python functions (no `eval()`, no expression parser). The system cannot hallucinate a rate or a law: everything in an answer is traceable to an article version or a registered function. | [agent.py](src/fiscal_rag/orchestration/agent.py), [registry.py](src/fiscal_rag/compute/registry.py) |
| **Audit + HITL** | Every answer carries a full, reconstructable trace. Two-layer human-in-the-loop: the policy *learns* to escalate (baked into the reward), and on top, production applies a **hard gate** — very low confidence or flagged ambiguity forces a human regardless of what the policy wants. | [audit.py](src/fiscal_rag/audit.py), [agent.py](src/fiscal_rag/orchestration/agent.py) |

### The policy, trained on the simulator

`fiscal-rag train` runs tabular Q-learning on the calibrated simulator. Greedy
evaluation return rises from **−1.8** (untrained — just retrieves until the step
budget runs out) to **+3.9**, well above the "always escalate" (~−0.8) baseline.
The learned policy is inspectable cell by cell:

```text
confidence  tool_ready  ambiguous  ->  action
HIGH        1           0          ->  CALCULATE   # confident + computable: run the formula
HIGH        0           1          ->  ESCALATE    # confident but conflicting articles: hand off
MED         1           1          ->  ESCALATE    # ambiguity dominates
LOW         *           *          ->  RETRIEVE    # too little signal, budget remains: gather more
```

Notably the policy won't blind-answer when it can't tell an informational
question from a computational one with missing inputs — a direct consequence of
the asymmetric reward, not a hand-coded rule.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"           # core + dev tooling (no 2 GB model)

# 1. generate the synthetic corpus, gate it, and build the index
python corpus/generate_corpus.py
fiscal-rag --config configs/default.yaml quality
fiscal-rag --config configs/default.yaml index

# 2. ask questions (same question, two dates -> two article versions).
#    NOTE: with configs/default.yaml these two answer with an escalation -
#    the dependency-free hashing embedder scores retrieval confidence low,
#    and the policy correctly refuses to answer on low confidence. The two
#    article versions are still visible in the `retrieved` block. For the
#    full demo answers shown above, use configs/bge_m3.yaml (2 GB model).
fiscal-rag --config configs/default.yaml query "QQS stavkasi necha foiz" --as-of 2024-01-01
fiscal-rag --config configs/default.yaml query "QQS stavkasi necha foiz" --as-of 2021-01-01

# 3. a computation, with audit trail
fiscal-rag --config configs/default.yaml query "daromad solig'i stavkasini hisobla" \
    --as-of 2024-01-01 --base 5000000 --formula soliq_summasi

# 4. tune retrieval thresholds / train the policy on the simulator
fiscal-rag --config configs/default.yaml tune
fiscal-rag --config configs/default.yaml train --episodes 40000

pytest        # 27 tests, runs in about a second (hashing embedder)
```

**Production retrieval (BGE-M3):**

```bash
pip install -e ".[embed]"         # adds FlagEmbedding + torch
fiscal-rag --config configs/bge_m3.yaml index --embedder bge-m3
fiscal-rag --config configs/bge_m3.yaml query "QQS stavkasi necha foiz" --as-of 2024-01-01
```

## Why RL, and not a threshold rule?

A fixed "if confidence < X, escalate" rule would cover the easy case. RL earns
its place on the two things a static rule cannot do:

1. **Transfer.** Train the policy on a crisp domain (VAT), warm-start the
   Q-table, and **low-exploration fine-tune** on a fuzzier one (payroll). Diff
   the table: the expectation is that the changed cells cluster in the
   `ambiguous` states — the system *re-calibrating its escalation threshold
   per domain*, visibly. A hand-tuned constant can't show that. This is the
   next-milestone experiment (see Status), not a result the repo already
   demonstrates.
2. **Calibrated risk under asymmetry.** The reward encodes that a wrong fiscal
   answer is far more costly than a human review. The policy learns a
   *risk-calibrated* stopping rule, not a magic-number cutoff — and it provably
   beats the "always escalate" and "always answer" baselines on the simulator.

## Where the effort actually goes

Storage and retrieval are nearly trivial on a narrow corpus (cosine is one
matmul). The real work — and the honest cost centres of a production build —
are:

1. **`.docx` → clean article + table parsing** (~30–40% of the work). This is
   why the quality gate is a first-class, metric-driven layer.
2. **The calibrated simulator + the labelled question/answer corpus.** Skip the
   sim-to-real calibration and every accuracy and transfer number reflects the
   simulator, not the system. The calibration hook is explicit in
   [simulator.py](src/fiscal_rag/orchestration/simulator.py).

## Status: what's here vs what's next

**Implemented and runnable now**

- ✅ Full `.docx` ingestion with the multi-stage chunker, structural table
  extraction, effective-date versioning, and a passing quality gate.
- ✅ DB-less BGE-M3 hybrid index + RRF retrieval + effective-date post-filter +
  the three observable signals + threshold grid-search.
- ✅ Deterministic, test-covered compute registry with version→article binding
  and audit records.
- ✅ RL skeleton end-to-end: observable-only state, asymmetric reward, a
  calibrated simulator, a tabular Q-learner that **beats the baselines**, and a
  runtime agent (heuristic policy) that answers with a full audit trail and a
  hard HITL gate.

**Next milestone**

- ⏳ **Sim-to-real calibration** on 30–50 labelled (question → article) pairs run
  through the real BGE-M3, fitting the simulator's signal distributions.
- ⏳ **QQS → payroll transfer**: warm-start + low-exploration fine-tune, then the
  Q-table diff.
- ⏳ Distinguishing *informational* from *computational* questions as an
  observable, so the policy can confidently answer rate look-ups.
- ⏳ Automatic table extraction for tables-as-images (OCR) and a real lex.uz
  ingestion adapter.

## Project structure

```
.
├── corpus/
│   ├── generate_corpus.py      synthetic clean-room .docx + sidecar + golden
│   ├── docx/                   generated documents (tracked)
│   └── golden/                 gold-standard annotations for the quality gate
├── configs/
│   ├── default.yaml            hashing embedder (no deps)
│   └── bge_m3.yaml             production BGE-M3 backend
├── src/fiscal_rag/
│   ├── schema.py · config.py · audit.py
│   ├── ingestion/              chunker, tables, quality_gate
│   ├── storage/                embedder (BGE-M3 + hashing), index
│   ├── retrieval/              hybrid (RRF), filters, signals, tune, retriever
│   ├── compute/                formula registry + dispatch
│   ├── orchestration/          state, actions, reward, policy, simulator, agent
│   └── cli.py                  fiscal-rag {index,quality,query,tune,train}
├── tests/                      27 tests (deterministic, no model download)
└── scripts/                    build_index.sh, demo.sh
```

## License

MIT — see [LICENSE](LICENSE).

## About

Reference implementation of patterns for an agentic, auditable fiscal assistant:
hybrid retrieval, deterministic compute, and risk-calibrated RL orchestration
with a human-in-the-loop gate. Algorithms are the published originals; the code
is written from scratch and uses a synthetic corpus.

Open to contract work on similar systems —
[email](mailto:khusanabdirayimov@gmail.com) ·
[GitHub](https://github.com/Abdirayimov)
