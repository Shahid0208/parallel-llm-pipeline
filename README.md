# Parallel LLM Inference with a Fault-Tolerant Pipeline

GPT-2 small split across two worker processes (blocks 1–6 / blocks 7–12), driven by a
coordinator that handles concurrency, backpressure and crash recovery.
See `Project_overview.pdf` for the full proposal.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
```

## Phase 1: model split (done)

```bash
.venv/bin/python -m scripts.reference   # test 1: ground truth -> data/reference.json
.venv/bin/pytest -q                     # split + replay must match it token for token
```

| File | Role |
|---|---|
| `pipeline/model_split.py` | `Stage(1)` = embeddings + blocks 0–5, `Stage(2)` = blocks 6–11 + ln_f + LM head. Each loads only its own weights. |
| `pipeline/kv_cache.py` | `LayerCache` (one request) and `CacheStore` (`kv_cache[request_id]`, idle eviction). All cache logic is here. |
| `pipeline/local.py` | Both stages in one process; `replay_at=k` simulates crash + prompt replay. |
| `pipeline/prompts.py` | The 20 test prompts, 50 new tokens each. |
| `scripts/reference.py` | Unmodified Hugging Face GPT-2, greedy, saves token IDs and top-2 logit gaps. |

Design note: the forward pass and KV cache are implemented directly on GPT-2's weights
rather than through `transformers`' cache API, which changes between versions
(proposal risk #1). `transformers` is used only to produce the reference.

## Status

- [x] Phase 0 – environment, layout, pinned versions
- [x] Phase 1 – split + replay match reference (20 prompts × 50 tokens)
- [ ] Phase 2 – gRPC workers + coordinator, one request at a time
- [ ] Phase 3 – concurrency, step/epoch rules
- [ ] Phase 4 – heartbeats, restart, replay
- [ ] Phase 5 – bounded queues, backpressure
- [ ] Phase 6 – benchmarks E1–E6
- [ ] Phase 7 – micro-batching (stretch)
- [ ] Phase 8 – report, demo
