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

## Phase 2: gRPC pipeline (done)

```bash
# terminal 1: coordinator, spawning Worker A and Worker B as subprocesses
.venv/bin/python -m pipeline.coordinator --spawn --port 50050
# terminal 2
.venv/bin/python -m pipeline.client "When the network partition healed, the servers" -n 40
```

Two machines: start a worker on each (`python -m pipeline.worker --stage 1 --port 50051`,
`--stage 2 --port 50052`), then `python -m pipeline.coordinator --a hostA:50051 --b hostB:50052`.

| File | Role |
|---|---|
| `pipeline/rpc/pipeline.proto` | Messages (`request_id`, `step`, `epoch`, `kind`, payload) and services. Regenerate with `scripts/gen_proto.sh`. |
| `pipeline/worker.py` | gRPC server for one stage: per-request caches, step/epoch rules, bounded queue (BUSY), heartbeats outside the queue. |
| `pipeline/coordinator.py` | Step loop (coordinator → A → coordinator → B), BUSY backoff, reply checks, byte/latency metrics, client-facing `Generate` stream. |
| `pipeline/supervisor.py` | Start / SIGKILL / restart worker processes (restart = epoch + 1). |
| `pipeline/client.py` | CLI client that streams tokens. |

Step numbering: step 0 = PREFILL (prompt → first token); step s ≥ 1 = DECODE of token s−1.
`REPLAY` at step s rebuilds the cache with prompt + tokens 0..s−2, so DECODE s runs next exactly as
it would have without a crash.

## Status

- [x] Phase 0 – environment, layout, pinned versions
- [x] Phase 1 – split + replay match reference (20 prompts × 50 tokens)
- [x] Phase 2 – gRPC workers + coordinator, one request at a time (worker step/epoch rules already tested)
- [ ] Phase 3 – concurrency, step/epoch rules
- [ ] Phase 4 – heartbeats, restart, replay
- [ ] Phase 5 – bounded queues, backpressure
- [ ] Phase 6 – benchmarks E1–E6
- [ ] Phase 7 – micro-batching (stretch)
- [ ] Phase 8 – report, demo
