"""Benchmarks for the experiments in proposal §10. Raw rows go to bench/results/*.csv.

    python -m bench.run all            # E1-E6 (about 20 minutes)
    python -m bench.run e2 --reps 3    # one experiment
    python -m bench.run e1 --a hostA:50051 --b hostB:50052   # add the two-machine config to E1

"""

from __future__ import annotations

import argparse
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import psutil
import torch

from bench.common import (Writer, cluster, heartbeat, load_reference, mean, p95, save_environment, timed)
from pipeline.coordinator import Coordinator, Overloaded
from pipeline.model_split import Stage, greedy

N_TOKENS = 50


# ---- E1: baseline vs pipeline ----------------------------------------------


def _hf_iter(model, ids, n):
    with torch.inference_mode():
        res = model(torch.tensor([ids]), use_cache=True)
        for i in range(n):
            tok = int(torch.argmax(res.logits[0, -1]))
            yield tok
            if i < n - 1:
                res = model(torch.tensor([[tok]]), past_key_values=res.past_key_values, use_cache=True)


def _split_iter(s1, s2, ids, n):
    c1, c2 = s1.new_cache(), s2.new_cache()
    tok = greedy(s2.forward(s1.forward(torch.tensor([ids]), c1), c2))
    yield tok
    for _ in range(n - 1):
        tok = greedy(s2.forward(s1.forward(torch.tensor([[tok]]), c1), c2))
        yield tok


def e1(reps: int, prompts: int = 10, a: str | None = None, b: str | None = None) -> None:
    from transformers import GPT2LMHeadModel

    torch.set_num_threads(4)
    recs = load_reference()[:prompts]
    out = Writer("e1_baseline_vs_pipeline")

    def measure(config, make_iter):
        for _ in timed(make_iter(recs[0]), time.perf_counter())[0]:  # warm-up, not recorded
            pass
        for rep in range(reps):
            for i, rec in enumerate(recs):
                t0 = time.perf_counter()
                toks, ttft, gaps = timed(make_iter(rec), t0)
                out.row(config=config, rep=rep, prompt=i, prompt_len=len(rec["prompt_ids"]),
                        ttft_ms=ttft * 1e3, tok_latency_mean_ms=mean(gaps) * 1e3,
                        tok_latency_p95_ms=p95(gaps) * 1e3, correct=toks == rec["output_ids"])
        print(f"  E1 {config} done")

    model = GPT2LMHeadModel.from_pretrained("gpt2", dtype=torch.float32).eval()
    measure("single process (HF)", lambda r: _hf_iter(model, r["prompt_ids"], N_TOKENS))
    del model
    s1, s2 = Stage(1), Stage(2)
    measure("split, one process", lambda r: _split_iter(s1, s2, r["prompt_ids"], N_TOKENS))
    del s1, s2
    with cluster() as (coord, _):
        measure("pipeline, one machine", lambda r: (t for _, _, t in coord.generate(r["prompt_ids"], N_TOKENS)))
    if a and b:
        coord = Coordinator(a, b, heartbeat_interval=0)
        try:
            measure("pipeline, two machines",
                    lambda r: (t for _, _, t in coord.generate(r["prompt_ids"], N_TOKENS)))
        finally:
            coord.close()
    out.close()


# ---- E2: concurrency scaling -------------------------------------------------


def e2(reps: int, levels=(1, 2, 4, 8), total_requests: int = 16) -> None:
    recs = load_reference()
    out = Writer("e2_concurrency")
    with cluster(max_inflight=max(levels)) as (coord, ws):
        for n in levels:
            for rep in range(reps):
                hb0 = [heartbeat(ws[s].address) for s in (1, 2)]
                coord.metrics.reset()
                batch = [recs[(rep * total_requests + i) % len(recs)] for i in range(total_requests)]
                t0 = time.perf_counter()
                with ThreadPoolExecutor(n) as pool:
                    toks = list(pool.map(lambda r: coord.generate_all(r["prompt_ids"], N_TOKENS), batch))
                wall = time.perf_counter() - t0
                hb1 = [heartbeat(ws[s].address) for s in (1, 2)]
                stats = list(coord.metrics.requests.values())
                gaps = [g for s in stats for g in s.inter_token]
                busy = [(y.busy_seconds - x.busy_seconds) / wall for x, y in zip(hb0, hb1)]
                out.row(concurrency=n, rep=rep, requests=total_requests, tokens=total_requests * N_TOKENS,
                        wall_s=wall, throughput_tok_s=total_requests * N_TOKENS / wall,
                        tok_latency_mean_ms=mean(gaps) * 1e3, tok_latency_p95_ms=p95(gaps) * 1e3,
                        ttft_mean_ms=mean([s.ttft for s in stats]) * 1e3,
                        busy_frac_A=busy[0], busy_frac_B=busy[1], busy_retries=coord.metrics.busy_retries,
                        correct=all(t == r["output_ids"] for t, r in zip(toks, batch)))
            print(f"  E2 concurrency {n} done")
    out.close()


# ---- E3: micro-batching -----------------------------------------------------------


def e3(reps: int, levels=(4, 8), batch_sizes=(1, 4, 8), total_requests: int = 16) -> None:
    """Same load as E2, with workers batching up to `max_batch` queued decode steps (1 = off)."""
    recs = load_reference()
    out = Writer("e3_microbatching")
    for mb in batch_sizes:
        with cluster(max_inflight=max(levels), max_batch=mb) as (coord, ws):
            for n in levels:
                for rep in range(reps):
                    hb0 = [heartbeat(ws[s].address) for s in (1, 2)]
                    coord.metrics.reset()
                    batch = [recs[(rep * total_requests + i) % len(recs)] for i in range(total_requests)]
                    t0 = time.perf_counter()
                    with ThreadPoolExecutor(n) as pool:
                        toks = list(pool.map(lambda r: coord.generate_all(r["prompt_ids"], N_TOKENS), batch))
                    wall = time.perf_counter() - t0
                    hb1 = [heartbeat(ws[s].address) for s in (1, 2)]
                    gaps = [g for st in coord.metrics.requests.values() for g in st.inter_token]
                    busy = [(y.busy_seconds - x.busy_seconds) / wall for x, y in zip(hb0, hb1)]
                    size = [(y.steps_done - x.steps_done) / max(1, y.batches_done - x.batches_done)
                            for x, y in zip(hb0, hb1)]
                    out.row(max_batch=mb, concurrency=n, rep=rep, wall_s=wall,
                            throughput_tok_s=total_requests * N_TOKENS / wall,
                            tok_latency_mean_ms=mean(gaps) * 1e3, tok_latency_p95_ms=p95(gaps) * 1e3,
                            idle_frac_A=1 - busy[0], idle_frac_B=1 - busy[1],
                            mean_batch_A=size[0], mean_batch_B=size[1],
                            correct=all(t == r["output_ids"] for t, r in zip(toks, batch)))
                print(f"  E3 max_batch {mb}, concurrency {n} done")
    out.close()


# ---- E4: communication cost ----------------------------------------------------


def _prompt_of_length(n: int) -> list[int]:
    ids: list[int] = []
    for rec in load_reference():
        ids += rec["prompt_ids"] + rec["output_ids"]
    return ids[:n]


def e4(reps: int, lengths=(16, 64, 256), decode_steps: int = 20) -> None:
    out = Writer("e4_communication")
    with cluster() as (coord, _):
        for n in lengths:
            ids = _prompt_of_length(n)
            for rep in range(reps):
                coord.metrics.reset()
                t0 = time.perf_counter()
                coord.generate_all(ids, 1)  # prefill only
                prefill_ms = (time.perf_counter() - t0) * 1e3
                m = coord.metrics
                pre_act, pre_wire = m.activation_bytes["prefill"], m.wire_bytes
                coord.metrics.reset()
                coord.generate_all(ids, 1 + decode_steps)
                m = coord.metrics
                dec_act = m.activation_bytes["decode"] / decode_steps
                dec_wire = (m.wire_bytes - pre_wire) / decode_steps
                out.row(prompt_len=n, rep=rep, prefill_activation_bytes=pre_act, prefill_wire_bytes=pre_wire,
                        decode_activation_bytes_per_step=dec_act, decode_wire_bytes_per_step=dec_wire,
                        prefill_ms=prefill_ms)
            print(f"  E4 prompt length {n} done")
    out.close()


# ---- E5: failure recovery --------------------------------------------------------


def e5(reps: int, kill_points=(("early", 5), ("middle", 25), ("late", 45))) -> None:
    recs = load_reference()
    out = Writer("e5_recovery")
    with cluster() as (coord, ws):
        for stage, name in ((1, "A"), (2, "B")):
            for label, k in kill_points:
                for rep in range(reps):
                    rec = recs[(rep * 7 + k) % len(recs)]
                    coord.metrics.reset()
                    t_kill = None
                    toks, steps, times = [], [], []
                    for _, step, tok in coord.generate(rec["prompt_ids"], N_TOKENS):
                        toks.append(tok)
                        steps.append(step)
                        times.append(time.perf_counter())
                        if step == k:
                            t_kill = time.perf_counter()
                            ws[stage].kill()
                    [r] = coord.metrics.recoveries
                    [rp] = coord.metrics.replays
                    out.row(worker=name, kill_point=label, kill_after_token=k, rep=rep,
                            detection_s=r.t_detected - t_kill, restart_s=r.restart_s, replay_s=rp.seconds,
                            replay_tokens=rp.tokens, client_stall_s=times[k + 1] - times[k],
                            correct=toks == rec["output_ids"], exactly_once=steps == list(range(N_TOKENS)))
                print(f"  E5 kill Worker {name} {label} done")
    out.close()


# ---- E6: overload ---------------------------------------------------------------------


def e6(reps: int, queues=(4, 8, 16), rate: float = 6.0, duration: float = 15.0, n_tokens: int = 20) -> None:
    """Open-loop Poisson arrivals at `rate` req/s, well above capacity (about 3 req/s of 20 tokens)."""
    recs = load_reference()
    out = Writer("e6_overload")
    for q in queues:
        for rep in range(reps):
            with cluster(queue=q, max_inflight=q) as (coord, ws):
                procs = [psutil.Process(ws[s].pid) for s in (1, 2)]
                rss0 = [p.memory_info().rss for p in procs]
                peak = list(rss0)
                done = threading.Event()

                def sample():
                    while not done.wait(0.1):
                        for i, p in enumerate(procs):
                            peak[i] = max(peak[i], p.memory_info().rss)

                sampler = threading.Thread(target=sample)
                sampler.start()
                results, lock = [], threading.Lock()

                def one(rec):
                    t0 = time.perf_counter()
                    try:
                        toks = coord.generate_all(rec["prompt_ids"], n_tokens)
                        r = ("ok", time.perf_counter() - t0, toks == rec["output_ids"][:n_tokens])
                    except Overloaded:
                        r = ("rejected", time.perf_counter() - t0, True)
                    with lock:
                        results.append(r)

                rng = random.Random(rep)
                threads = []
                t_start = time.perf_counter()
                t_next = t_start
                i = 0
                while t_next < t_start + duration:
                    time.sleep(max(0.0, t_next - time.perf_counter()))
                    t = threading.Thread(target=one, args=(recs[i % len(recs)],))
                    t.start()
                    threads.append(t)
                    i += 1
                    t_next += rng.expovariate(rate)
                for t in threads:
                    t.join()
                done.set()
                sampler.join()

                ok = [r for r in results if r[0] == "ok"]
                lat = [r[1] for r in ok]
                out.row(queue_size=q, rep=rep, offered=len(results), accepted=len(ok),
                        rejected=len(results) - len(ok), rejected_frac=(len(results) - len(ok)) / len(results),
                        latency_mean_s=mean(lat), latency_p95_s=p95(lat),
                        reject_time_ms=mean([r[1] for r in results if r[0] == "rejected"]) * 1e3,
                        peak_rss_A_MiB=peak[0] / 2**20, peak_rss_B_MiB=peak[1] / 2**20,
                        rss_growth_A_MiB=(peak[0] - rss0[0]) / 2**20, rss_growth_B_MiB=(peak[1] - rss0[1]) / 2**20,
                        busy_retries=coord.metrics.busy_retries, all_correct=all(r[2] for r in results))
        print(f"  E6 queue {q} done")
    out.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["all", "e1", "e2", "e3", "e4", "e5", "e6"])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--a", help="Worker A address on another machine (E1 two-machine config)")
    ap.add_argument("--b", help="Worker B address on another machine")
    args = ap.parse_args()
    save_environment()
    todo = ["e1", "e2", "e3", "e4", "e5", "e6"] if args.experiment == "all" else [args.experiment]
    for name in todo:
        t0 = time.perf_counter()
        print(f"{name.upper()} ...", flush=True)
        if name == "e1":
            e1(args.reps, a=args.a, b=args.b)
        else:
            globals()[name](args.reps)
        print(f"{name.upper()} finished in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
