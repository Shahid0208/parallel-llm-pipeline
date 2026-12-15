---
title: "Parallel LLM Inference with a Fault-Tolerant Pipeline"
subtitle: "Final report · Course project, Topic 38"
author: "Mohd Ahmad"
date: "December 2026"
---

## Abstract

GPT-2 small (124M parameters, 12 transformer layers) is split across two worker processes that
exchange activations over gRPC: Worker A runs the embeddings and blocks 1–6, Worker B runs blocks
7–12 and the LM head. A coordinator runs the generation loop for many concurrent requests, keeps
every request's KV cache separate, applies backpressure with bounded queues, detects crashed
workers with heartbeats and RPC failures, restarts them with a new epoch and rebuilds lost state by
replaying the prompt. Request IDs, step numbers and epochs make late, duplicated and pre-crash
messages harmless.

The system produces **exactly the same tokens as single-process GPT-2** for all 20 test prompts
× 50 tokens: one at a time, 20 at once, with micro-batching on, and when either worker is killed
with SIGKILL at any step. All 7 correctness tests from the proposal pass (49 automated tests in
total). On one 16-core laptop the pipeline costs 37 % more per token than a single process
(24.6 vs 17.9 ms). Concurrency raises throughput from 41 to 56 tokens/s, until Worker B saturates.
Worker-side micro-batching then doubles it to 118 tokens/s. A worker crash stalls a client for
about 2.1 s. Almost all of that is restarting the Python process: detection takes 12–24 ms and the
replay 55–82 ms.

## 1. Goals

The proposal set seven objectives. All seven were met:

| # | Objective | Status | Where |
|---|---|---|---|
| 1 | Two stages in separate processes, activations over RPC | Done | §3.1, §3.2 |
| 2 | Concurrent requests with isolated KV caches and token order | Done | §3.3, test 3 |
| 3 | Bounded queues, timeouts, backpressure; no unbounded memory growth | Done | §3.6, test 7, E6 |
| 4 | Heartbeat and timeout failure detection, restart, replay | Done | §3.7–3.8, tests 4–5, E5 |
| 5 | Discard stale and duplicate messages (request ID, step, epoch) | Done | §3.4, test 6 |
| 6 | Micro-batching (stretch goal) | Done | §3.9, E3 |
| 7 | Token-for-token equality; latency, throughput, bytes, recovery time | Done | §4, §5 |

## 2. Architecture

![Components and the four RPCs of one generation step (①–④), each carrying request_id, step and epoch. Only the workers hold model weights; all control logic is in the coordinator.](figures/architecture.svg)

There are four kinds of process: clients, one coordinator and two workers. The coordinator owns
every decision about ordering, failure and recovery. Each worker follows a small set of rules, so a
worker can be killed and replaced at any time without coordinating with anything else.

One decode step for one request makes four messages. The coordinator sends the previous token to
Worker A, gets back a 768-value hidden state, forwards it to Worker B and gets back the next token,
which it streams to the client. Every message carries `request_id`, `step` and `epoch`.

The coordinator also exposes a gRPC `Generate` service that streams tokens. The included CLI client
uses it, and so does any other gRPC client. A supervisor module starts, kills and restarts the
worker processes. Workers can also run on other machines: the coordinator then connects to given
addresses and waits for an external restart.

## 3. Design

### 3.1 Model split

| Stage | Worker | Contains | Output |
|---|---|---|---|
| 1 | A | token + position embeddings, blocks 1–6 | hidden states, 768 float32 values per token |
| 2 | B | blocks 7–12, final layer norm, LM head (tied to the token embedding) | logits → greedy next token |

Each worker loads only its own tensors from the `safetensors` checkpoint. The only weight both
stages hold is the token embedding: A uses it as the input lookup and B uses it as the LM head.

The forward pass and KV cache are written directly on the GPT-2 weights, about 180 lines of
PyTorch, instead of going through the Hugging Face cache API. The proposal listed changes to that
API as risk #1, and in the pinned `transformers` 5.27 the `past_key_values` interface is indeed
deprecated. Hugging Face is used only to produce the reference outputs, so the comparison is against
an independent implementation.

**Step numbering.** Step 0 is the PREFILL: the whole prompt goes in and the first token comes out.
Step *s* ≥ 1 is a DECODE: token *s*−1 goes in and token *s* comes out.

### 3.2 Message format

`pipeline.proto` defines one `Step` RPC for all work, and a `Heartbeat` RPC that bypasses the work
queue:

| Field | Meaning |
|---|---|
| `request_id` | UUID of the client request |
| `step` | 0 = prefill, *s* = decode of token *s*−1, or the step a replay prepares for |
| `epoch` | incarnation of the receiving worker; rises by 1 on every restart |
| `kind` | `PREFILL`, `DECODE`, `REPLAY`, `RELEASE` |
| payload | token IDs (to A) or a tensor as raw float32 bytes + shape (to B) |

Replies carry a status: `OK`, `BUSY`, `OUT_OF_ORDER`, `STALE_EPOCH`, `DUPLICATE`, `CACHE_MISS`
or `ERROR`. A heartbeat reply reports the epoch, queue length, number of cached requests, cache
bytes, busy time, steps done and batches done. These figures are the source of the utilisation and
memory numbers in §5.

### 3.3 Per-request KV cache

Each worker keeps `kv_cache[request_id]` with keys and values for its own six layers. An entry is
created by PREFILL or REPLAY, grows by one position on each DECODE, and is deleted on RELEASE.
Requests abandoned without a RELEASE are deleted after an idle timeout (120 s by default). The
coordinator sends RELEASE when a request finishes, fails or is cancelled. Test 2 and the overload
tests check that both workers report zero cached requests and zero cache bytes afterwards.

### 3.4 Ordering, duplicates and epoch fencing

Each worker tracks the next expected step for each request and applies these rules:

| Incoming message | Worker action |
|---|---|
| `epoch` ≠ current epoch | reject `STALE_EPOCH` (a message from before a restart) |
| `step` = expected | compute, store the reply, expected += 1 |
| `step` = expected − 1 | a retry: return the stored reply, compute nothing |
| `step` < expected − 1 | discard, `DUPLICATE` |
| `step` > expected | `OUT_OF_ORDER` |
| DECODE for an unknown request | `CACHE_MISS` (for example a fresh worker after a restart) |
| `REPLAY` at step *s* | rebuild the cache from scratch, expected = *s* |

The coordinator checks every reply's step and epoch in the same way. A request yields token *s*
only when its own counter equals *s*, so each token reaches the client exactly once, however many
retries or replays happen underneath.

### 3.5 Concurrency inside a worker

gRPC serves each call on a thread from a pool, but every worker runs the model on **one dedicated
compute thread** fed by its job queue. The first version called PyTorch directly from the gRPC
threads, and each step became about twice as slow under load, because every calling thread brings
its own OpenMP thread team and they compete for the same cores. Funnelling compute through one
thread raised throughput at 8 concurrent requests from 22 to 59 tokens/s. The single thread also
makes the cache and step bookkeeping race-free without fine-grained locks.

### 3.6 Bounded queues and backpressure

Backpressure works at two levels:

1. **Worker queue** (default 8 jobs). When it is full, `Step` answers `BUSY` at once, before any
   work is queued. RELEASE is never refused, so cleanup always gets through.
2. **Coordinator admission** (default 8 requests in flight). A new request over the limit fails
   immediately with `RESOURCE_EXHAUSTED` ("Overloaded") instead of waiting in an unbounded queue.

On `BUSY` the coordinator retries with exponential backoff: 10, 20, 40, 80 ms, then 160 ms per
retry. It gives up after 30 s. An earlier version doubled up to 640 ms. Under load requests then
sat idle much longer than the queue needed to drain, which is why the cap is 160 ms.

### 3.7 Failure detection

- **Heartbeats.** One thread per worker calls `Heartbeat` every 500 ms. Three misses in a row mean
  the worker has failed. This is the only detector when no request is running, and it takes about
  1.5 s.
- **RPC failures.** Each `Step` has a deadline: 2 s for decode, 30 s for prefill and replay. A
  call that fails with `UNAVAILABLE` or times out triggers the same recovery at once. While
  requests are running, this detects a crash in 12–24 ms (E5).

### 3.8 Recovery by replay

1. The first request or heartbeat thread to notice the failure takes the stage's recovery lock.
   Others wait, then see that the epoch has already moved on and do not restart the worker again.
   A kill seen by 6 requests at once leads to exactly one restart, and a test checks this.
2. The supervisor SIGKILLs whatever remains of the old process and starts a new one with
   `epoch + 1`. The new process loads its half of the weights, and the coordinator reconnects on a
   fresh channel.
3. Every request that saw an error sends `REPLAY` at its current step *s* to both stages. The
   replay carries the prompt plus tokens 0…*s*−2, and both caches are rebuilt in one prefill pass.
   The request then sends DECODE *s* with token *s*−1, exactly as if nothing had happened. A
   request that had not finished its prefill just releases and redoes it.
4. Messages still in flight to the old process fail. A message that reaches the new worker with
   the old epoch gets `STALE_EPOCH`. Tokens already delivered are never produced again for the
   client.

As the proposal planned, both stages replay even when only one failed. The surviving worker's cache
is valid but would only save about half of a 55–82 ms replay. That is small next to the 2 s
restart.

### 3.9 Micro-batching

With `--max-batch N > 1`, when the compute thread takes a DECODE job it also takes any other
requests' DECODE jobs already waiting in the queue, up to N. It runs them as one forward pass. The
QKV, projection, MLP and LM-head matrix multiplications run once on a (B, 768) matrix. Attention
runs separately for each request against its own cache, so caches of different lengths need no
padding or masks. PREFILL, REPLAY and RELEASE jobs are never batched and keep their place in the
queue. The step and epoch rules are applied to each job separately, so one bad message in a batch
does not affect the others.

## 4. Correctness

The proposal defines correctness as identical token IDs to single-process GPT-2 with greedy decoding.
The reference comes from the unmodified Hugging Face `GPT2LMHeadModel`: 20 prompts × 50 tokens,
float32, saved with the top-2 logit margin at every position. The smallest margin is 0.0037, at
token 16 of one prompt. Any numerical error larger than that would flip a token and fail the test.
The pipeline and batched code paths stay inside it.

| # | Proposal test | Automated tests | Result |
|---|---|---|---|
| 1 | Reference: 20 prompts × 50 tokens | `scripts/reference.py` → `data/reference.json` | saved |
| 2 | Pipeline, one at a time | split in one process; over gRPC; via the client service | identical, 20/20 |
| 3 | 10 prompts concurrently | 10 at once; all 20 at once through the gRPC service; heartbeats confirm that both workers hold several caches at the same time | identical, no cache mixing |
| 4 | Kill Worker B at a random step | early, middle and late (steps 0, 24, 48); 4 random steps; mid-step while 6 requests run | identical, no token twice, one restart |
| 5 | Kill Worker A at a random step | same as test 4 | identical, no token twice, one restart |
| 6 | Duplicate and old-epoch messages | worker rules: retry → cached reply, older → DUPLICATE, gap → OUT_OF_ORDER, wrong epoch → STALE_EPOCH; old-epoch call after a real restart is rejected | all discarded, output unchanged |
| 7 | Flood beyond queue capacity | 60 clients against a limit of 4; full worker queue → BUSY; small queues with backoff | only `RESOURCE_EXHAUSTED` or correct output; no crash; caches empty; RSS growth < 200 MiB |

Extra tests cover the weight split (each stage holds only its own tensors), replay in one process at
steps 1, 25 and 49 for all 20 prompts, interleaved requests, idle cache eviction, the 1024-token
context limit, batched decoding at batch sizes 4, 8 and 20, a crash with batching on, and heartbeat
detection with no traffic. **All 49 tests pass** (`pytest -q`, about 4.5 minutes). The Phase 4
crash suite was run 4 times in a row with no failure, to look for races in the recovery path.

## 5. Experiments

Setup: one laptop with an Intel i7-13620H (16 logical cores) and 14 GB RAM, CPU only. Python 3.12,
PyTorch 2.15 (CPU), 4 PyTorch threads per worker. Each configuration ran 5 times. The tables give
means across runs, and p95 values are over all per-token gaps. Every one of the requests generated
in E1–E6 matched the reference. Raw rows are in `bench/results/*.csv`, and
`python -m bench.run all && python -m bench.plot` regenerates every number and figure.

### E1 – Baseline vs pipeline

![E1. Per-token latency and time to first token, single prompts, 50 tokens.](figures/e1_baseline_vs_pipeline.png)

| Configuration | TTFT (ms) | Token latency mean (ms) | p95 (ms) |
|---|---|---|---|
| Hugging Face, one process | 24.2 | 17.9 | 18.3 |
| Own split code, one process | 21.9 | 16.6 | 16.9 |
| Pipeline, two processes, gRPC | 42.4 | 24.6 | 24.8 |

The split implementation alone is slightly faster than Hugging Face (16.6 vs 17.9 ms), so the
whole pipeline overhead is distribution. Distribution adds 8 ms per token: two gRPC round trips
through the coordinator, four protobuf encodes and decodes, and the hand-offs between the gRPC
threads and each worker's compute thread. The model computation is unchanged. TTFT nearly
doubles because the prefill activations (3 KB per prompt token) also cross the wire twice. As the
proposal expected, splitting a model this small makes a single request slower. The split pays off
only when the model does not fit on one device, or when the stages overlap work (E2, E3).

The two-machine configuration needs two hosts. The script supports it
(`bench.run e1 --a hostA:50051 --b hostB:50052`), but it was not measured for this report.

### E2 – Concurrency scaling

![E2. Throughput and p95 token latency vs concurrent requests (16 requests × 50 tokens per run).](figures/e2_concurrency.png)

| Concurrent | Throughput (tok/s) | Mean latency (ms) | p95 (ms) | Worker A busy | Worker B busy |
|---|---|---|---|---|---|
| 1 | 40.6 | 24.2 | 25.3 | 34 % | 55 % |
| 2 | 55.8 | 35.1 | 36.8 | 74 % | 98 % |
| 4 | 55.5 | 70.8 | 79.3 | 76 % | 99 % |
| 8 | 55.9 | 142.0 | 149.5 | 75 % | 99 % |

Two concurrent requests are enough to fill the pipeline: while A works on one request, B works on
the other. Worker B then becomes the bottleneck (99 % busy) because it does about twice A's
arithmetic per token. Its six blocks match A's, and the LM head adds another 768 × 50,257
multiply-add matrix, about as much as the six blocks together. Beyond 2 requests, throughput stays
at B's capacity and latency grows linearly with the number of requests. The numbers follow Little's
law: 8 requests ÷ 56 tok/s = 143 ms, against 142 ms measured. Worker B's time per step also rises
from 13.5 ms (55 % busy at 40.6 tok/s) to about 17.7 ms at saturation, because both workers share
the cores and memory bandwidth of one machine.

### E3 – Micro-batching

![E3. Throughput, p95 latency and mean batch size at Worker B, with micro-batching off and on.](figures/e3_microbatching.png)

| Batching | Concurrent | Throughput (tok/s) | p95 (ms) | A idle | B idle | Mean batch at B |
|---|---|---|---|---|---|---|
| off | 4 | 57.6 | 72.1 | 24 % | 1 % | 1.00 |
| off | 8 | 60.0 | 141.8 | 21 % | 1 % | 1.00 |
| up to 4 | 4 | 74.7 | 63.5 | 22 % | 2 % | 1.74 |
| up to 4 | 8 | **118.2** | **83.4** | 15 % | 1 % | 3.05 |
| up to 8 | 4 | 75.1 | 62.5 | 22 % | 2 % | 1.75 |
| up to 8 | 8 | 118.7 | 84.3 | 13 % | 2 % | 2.75 |

Batching attacks the bottleneck found in E2. A batch of 3 costs Worker B about 25 ms instead of
3 × 17.7 ms, because the large matrix multiplications read the weights once for the whole batch.
At 8 requests, throughput doubles and p95 latency falls by 41 %. B is still the bottleneck
(1–2 % idle), but each token costs it half as much. A limit of 8 brings nothing over 4. With 8
requests in flight, the others are at Worker A or in transit at any moment, so only about 3 are
ever waiting at B together.

### E4 – Communication cost

![E4. Bytes per prefill grow linearly with prompt length; a decode step is a constant 6 KB.](figures/e4_communication.png)

| Prompt length | Prefill activations (B) | Prefill on the wire (B) | Decode activations per step (B) | Decode on the wire per step (B) | Prefill time (ms) |
|---|---|---|---|---|---|
| 16 | 49,152 | 98,546 | 3,072 | 6,281 | 49.5 |
| 64 | 196,608 | 393,550 | 3,072 | 6,281 | 71.0 |
| 256 | 786,432 | 1,573,579 | 3,072 | 6,281 | 184.9 |

The activation volume is exactly 768 × 4 bytes per token. The wire carries twice that plus about
140 bytes of protobuf framing per step, because the hidden state goes A → coordinator → B. On a
1 Gbit/s LAN, a decode step's 6 KB takes about 50 µs, so the network costs latency per round
trip, not bandwidth. Even a 256-token prefill (1.5 MB on the wire, about 13 ms at 1 Gbit/s) is
small next to its 185 ms of compute. Sending activations straight from A to B would halve the
bytes and remove one hop, at the cost of moving control logic into the workers (§7).

### E5 – Failure recovery

![E5. Breakdown of the client-visible stall after a SIGKILL, by killed worker and crash point.](figures/e5_recovery.png)

| Killed | Detection (s) | Restart (s) | Replay (s) | Positions recomputed | Client stall (s) |
|---|---|---|---|---|---|
| Worker A, early | 0.012 | 1.96 | 0.056 | 13 | 2.06 |
| Worker A, middle | 0.012 | 2.02 | 0.063 | 33 | 2.13 |
| Worker A, late | 0.012 | 2.03 | 0.082 | 53 | 2.15 |
| Worker B, early | 0.023 | 2.01 | 0.055 | 13 | 2.12 |
| Worker B, middle | 0.023 | 2.01 | 0.056 | 33 | 2.12 |
| Worker B, late | 0.024 | 2.03 | 0.065 | 53 | 2.15 |

Detection during generation is almost instant, because the next RPC to the dead process fails
straight away with a refused connection. Killing B is noticed about 11 ms later than killing A only
because A's step for that token runs first. **Restart is 95 % of the stall**: starting Python,
importing PyTorch and gRPC, and loading the weights take about 2 s. The duplicate work, prompt plus
generated tokens, grows with the crash point, but replaying even 53 positions takes only 82 ms. A
single prefill pass is cheap next to 53 separate decode steps. Keeping a warm standby worker would
cut the stall to about 0.1 s.

### E6 – Overload

![E6. Open-loop Poisson arrivals at 6 requests/s (about twice capacity) for 15 s, 20 tokens each. The worker queue size and the coordinator in-flight limit are both set to the queue size.](figures/e6_overload.png)

| Queue size | Offered | Accepted | Rejected | Latency mean (s) | p95 (s) | Time to reject (ms) | Peak RSS A / B (MiB) |
|---|---|---|---|---|---|---|---|
| 4 | 82 | 40 | 41 (50 %) | 1.18 | 1.40 | 0.03 | 637 / 719 |
| 8 | 82 | 45 | 36 (44 %) | 2.35 | 2.79 | 0.03 | 640 / 722 |
| 16 | 82 | 49 | 32 (39 %) | 4.93 | 5.63 | 0.03 | 648 / 728 |

Under twice the load it can serve, the system never crashed, never produced a wrong token and kept
memory flat. Peak RSS rose by about 10 MiB from a queue of 4 to a queue of 16, because the KV cache
of a 20-token request is small. Rejected clients found out within 0.03 ms, instead of waiting in a
queue. The queue size sets a trade-off: quadrupling it accepts 23 % more requests (40 → 49) but
quadruples the latency of each one (p95 1.4 → 5.6 s), since admitted requests share the same fixed
capacity (Little's law again). For interactive use a small queue is the better choice.

## 6. Live demo

`scripts/demo_crash.py` runs the demo from the proposal in one command:

```
python -m scripts.demo_crash --concurrent 5 --max-batch 4   # kill Worker B after token 20
python -m scripts.demo_crash --stage 1 --at 35              # kill Worker A instead
```

The script streams one request's tokens to the terminal while 5 other requests run alongside it.
It SIGKILLs a worker partway through and prints the detection, restart and replay times. At the
end it checks every request against the single-process reference and that every token arrived once.
The gRPC service can also be shown with two terminals: `python -m pipeline.coordinator --spawn` and
`python -m pipeline.client "<prompt>"`.

## 7. Differences from the proposal

| Proposal | Implementation | Reason |
|---|---|---|
| Python 3.11 | Python 3.12 | the Python available on the development machine; no functional effect |
| KV cache through Hugging Face `past_key_values` | own forward pass and cache on the GPT-2 weights | that API is deprecated in current `transformers` (proposal risk #1); HF is kept as an independent reference |
| Coordinator groups decode steps into one message | worker batches the DECODE jobs that are already queued | no protocol change and no change to recovery; saves compute but not per-message overhead |
| `HEARTBEAT` as a message kind | a separate `Heartbeat` RPC | heartbeats skip the work queue, so a busy worker is not mistaken for a dead one |
| E1 on two machines | script ready; not measured | needs a second host (§5, E1) |

## 8. Limitations and future work

- **The coordinator is a single point of failure**, as the proposal's failure assumptions accept. Its
  per-request state (prompt and tokens so far) is small enough to replicate or log, so a backup
  coordinator could take over and replay.
- **Activations travel through the coordinator.** Direct A → B transfer would halve the bytes and
  remove a hop (E4) but would make the workers depend on each other.
- **Restart dominates recovery.** A warm standby process per stage would cut the stall from about
  2 s to about 0.1 s.
- **Both stages always replay.** Replaying only the failed stage would save about half of an already
  small replay.
- **The pipeline is unbalanced.** Worker B does about twice A's work, so moving one or two blocks
  to A would raise the throughput ceiling.
- Only crash-stop failures were injected. Network partitions, slow-but-alive workers and lost
  replies are handled by the same deadlines and step rules, but were not tested separately.

## 9. Conclusion

The two-stage pipeline gives exactly the same output as single-process GPT-2 under concurrency,
under overload and across worker crashes at any step. Small worker rules (expected step, stored
last reply, epoch check) plus one coordinator that owns all recovery decisions were enough to make
retries and replays safe. On a model this small, distribution costs latency (+37 % per token)
rather than bandwidth (6 KB per step). Concurrency and micro-batching recover that cost and more:
118 tokens/s against 56 tokens/s for the plain pipeline and about 60 for a single process. The
remaining weak points are the length of a process restart and the single coordinator. Both have
straightforward fixes, listed in §8.

## References

1. A. Radford et al. *Language Models are Unsupervised Multitask Learners* (GPT-2). OpenAI, 2019.
2. Y. Huang et al. *GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism.* NeurIPS 2019.
3. D. Narayanan et al. *PipeDream: Generalized Pipeline Parallelism for DNN Training.* SOSP 2019.
4. W. Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023.
5. A. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017.
6. G. Yu et al. *Orca: A Distributed Serving System for Transformer-Based Generative Models.* OSDI 2022.
7. gRPC documentation: deadlines, status codes and the Python API. <https://grpc.io/docs/>

## Appendix A – Code layout

| Path | Lines | Role |
|---|---|---|
| `pipeline/model_split.py` | 183 | the two stages, single and batched forward pass |
| `pipeline/kv_cache.py` | 86 | per-request, per-layer KV cache store with idle eviction |
| `pipeline/worker.py` | 316 | gRPC worker: queue, compute thread, step/epoch rules, batching |
| `pipeline/coordinator.py` | 485 | generation loop, heartbeats, recovery, backoff, metrics, `Generate` service |
| `pipeline/supervisor.py` | 121 | start, SIGKILL and restart worker processes |
| `pipeline/rpc/pipeline.proto` | 86 | messages and services |
| `pipeline/client.py` | 49 | streaming CLI client |
| `tests/` | 763 | 49 tests: correctness, worker rules, concurrency, crash, overload, batching |
| `bench/` | 708 | E1–E6 runner and plotting |

## Appendix B – Reproducing

```
python3.12 -m venv .venv
.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m scripts.reference    # reference outputs (test 1)
.venv/bin/pytest -q                      # tests 2-7 and the extra tests
.venv/bin/python -m bench.run all        # E1-E6, about 20 minutes
.venv/bin/python -m bench.plot           # figures and tables
.venv/bin/python report/build.py         # this report -> report/report.pdf
```
