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

## Phases 3–5: concurrency, fault tolerance, backpressure (done)

```bash
.venv/bin/python -m scripts.demo_crash                    # kill Worker B after token 20, watch it recover
.venv/bin/python -m scripts.demo_crash --stage 1 --at 35  # kill Worker A instead
```

- **Concurrency.** One thread per request in the coordinator; each request has its own caches on
  both workers. Each worker runs the model on one dedicated compute thread fed by its input queue
  (calling PyTorch from many gRPC threads made every step about twice as slow).
- **Failure detection.** Heartbeat every 500 ms per worker; 3 misses = failed. An RPC that cannot
  reach a worker triggers the same check at once.
- **Recovery.** The failed worker is SIGKILLed and restarted with epoch + 1 (one restart per
  failure, however many requests notice it). Every affected request replays itself on both stages
  and continues; tokens already delivered are never sent again.
- **Backpressure.** Worker queue (default 8) answers BUSY when full; the coordinator backs off
  10 ms, 20 ms, 40 ms, … (max 160 ms). The coordinator admits at most `--max-inflight` requests
  (default 8) and rejects more with `RESOURCE_EXHAUSTED`.

Measured on one 16-core laptop (CPU, 4 torch threads per worker):

| | Result |
|---|---|
| 1 request | ~45 tok/s |
| 8 concurrent requests | ~59 tok/s total; Worker B 99 % busy (bottleneck: LM head) |
| Worker crash | detected in ~0.02 s during a request (~1.5 s idle via heartbeats); restart ~2.0 s; replay < 0.1 s |

## Phase 6: benchmarks (done)

```bash
.venv/bin/python -m bench.run all     # E1–E6, 5 runs each (~20 min)
.venv/bin/python -m bench.plot        # figures -> report/figures/, tables -> bench/results/summary.md
# two machines for E1: start a worker on each, then
.venv/bin/python -m bench.run e1 --a hostA:50051 --b hostB:50052
```

Raw rows are in `bench/results/*.csv`; the full tables are in
[bench/results/summary.md](bench/results/summary.md). Headline numbers (one 16-core laptop, CPU):

| Experiment | Result |
|---|---|
| E1 baseline vs pipeline | 17.9 ms/token single process → 24.6 ms/token over gRPC (+37 %); TTFT 24 → 42 ms |
| E2 concurrency | 41 tok/s at 1 request → 56 tok/s at 2+; Worker B saturates (99 % busy), so latency grows linearly after that |
| E3 micro-batching | at 8 requests: 60 → 119 tok/s and p95 142 → 83 ms with batching on (mean batch 3 at Worker B) |
| E4 communication | 3,072 B of activations per decode step, 6,281 B on the wire (activations cross twice via the coordinator) |
| E5 recovery | ~2.1 s client stall, almost all of it restarting the process; detection 12–24 ms, replay 55–82 ms |
| E6 overload | 6 req/s offered vs ~3 req/s capacity: 39–50 % rejected in ~0.03 ms; bigger queue = fewer rejections but 4× the p95 latency; memory flat |

## Phase 7: micro-batching (done)

```bash
.venv/bin/python -m pipeline.coordinator --spawn --max-batch 4
```

With `--max-batch N > 1`, a worker that takes a DECODE step from its queue also takes the other
requests' DECODE steps already waiting there (up to N) and runs them as one forward pass. The
linear layers and the LM head run once for the whole batch; attention runs per request against its
own cache, so caches of different lengths need no padding. No protocol change: each request still
sends its own messages, so batching saves compute, not per-message overhead. Batched decoding
gives exactly the reference tokens (tested at batch 4, 8 and 20), and crash recovery is unchanged.

## Phase 8: report and demo (done)

The final report is [report/report.pdf](report/report.pdf). It covers the design, correctness
tests 1–7, experiments E1–E6 with figures and analysis, and differences from the proposal.
Its source is [report/report.md](report/report.md).

```bash
.venv/bin/python report/build.py                                   # report.md -> report.pdf
.venv/bin/python -m scripts.demo_crash --concurrent 5 --max-batch 4  # live demo
```

The demo streams one request while 5 others run alongside it. It kills Worker B after token 20
(`--stage 1` kills Worker A) and prints the detection, restart and replay times. It then checks
every output against the single-process reference.

## Status

- [x] Phase 0 – environment, layout, pinned versions
- [x] Phase 1 – split + replay match reference (20 prompts × 50 tokens)
- [x] Phase 2 – gRPC workers + coordinator, one request at a time (worker step/epoch rules already tested)
- [x] Phase 3 – concurrency, step/epoch rules
- [x] Phase 4 – heartbeats, restart, replay (tests 4, 5, 6)
- [x] Phase 5 – bounded queues, backpressure (test 7)
- [x] Phase 6 – benchmarks E1–E6
- [x] Phase 7 – micro-batching (stretch goal)
- [x] Phase 8 – report, demo
