"""Live demo: stream a generation, SIGKILL a worker partway, show it recover.

    python -m scripts.demo_crash                     # kill Worker B after token 20
    python -m scripts.demo_crash --stage 1 --at 10   # kill Worker A after token 10
    python -m scripts.demo_crash --prompt 4          # use reference prompt #4
    python -m scripts.demo_crash --concurrent 5      # 5 more requests run alongside, through the crash
    python -m scripts.demo_crash --concurrent 5 --max-batch 4

Every output is checked against the single-process reference at the end.
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time

from transformers import GPT2TokenizerFast

from pipeline.coordinator import Coordinator
from pipeline.supervisor import ROOT, WorkerProcess


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], default=2, help="worker to kill (1=A, 2=B)")
    ap.add_argument("--at", type=int, default=20, help="kill right after this token is delivered")
    ap.add_argument("--prompt", type=int, default=12, help="index into data/reference.json")
    ap.add_argument("--delay", type=float, default=0.05, help="seconds between printed tokens, for watching")
    ap.add_argument("--concurrent", type=int, default=0, help="extra requests running at the same time")
    ap.add_argument("--max-batch", type=int, default=1, help="worker micro-batch limit (1 = off)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="    [coordinator] %(message)s")

    records = json.loads((ROOT / "data" / "reference.json").read_text())["records"]
    rec = records[args.prompt]
    others = [records[(args.prompt + 1 + i) % len(records)] for i in range(args.concurrent)]
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    workers = {s: WorkerProcess(s, log_dir=ROOT / "logs", max_batch=args.max_batch).start() for s in (1, 2)}
    coord = Coordinator(workers[1].address, workers[2].address, supervisors=workers,
                        max_inflight=max(8, args.concurrent + 1))
    background = {}

    def run_other(i, r):
        steps, toks = [], []
        try:
            for _, step, t in coord.generate(r["prompt_ids"], len(r["output_ids"])):
                steps.append(step)
                toks.append(t)
        except Exception as e:  # shown as NO in the summary
            print(f"\n    [request {i}] failed: {e!r}")
        background[i] = (r, steps, toks)

    threads = [threading.Thread(target=run_other, args=(i, r)) for i, r in enumerate(others)]
    name = {1: "Worker A", 2: "Worker B"}[args.stage]
    try:
        print(f"Worker A pid {workers[1].pid}, Worker B pid {workers[2].pid}")
        if others:
            print(f"{len(others)} other requests running at the same time"
                  + (f", micro-batching up to {args.max_batch}" if args.max_batch > 1 else ""))
        print()
        for t in threads:
            t.start()
        print(rec["prompt"], end="", flush=True)
        out, steps = [], []
        t_kill = rid = None
        for rid, step, t in coord.generate(rec["prompt_ids"], len(rec["output_ids"])):
            out.append(t)
            steps.append(step)
            print(tok.decode([t]), end="", flush=True)
            time.sleep(args.delay)
            if step == args.at:
                print(f"\n\n>>> SIGKILL {name} (pid {workers[args.stage].pid}) after token {step}\n", flush=True)
                t_kill = time.perf_counter()
                workers[args.stage].kill()
        print("\n")
        for t in threads:
            t.join()

        r = coord.metrics.recoveries[0]
        rp = next(x for x in coord.metrics.replays if x.request_id == rid)
        print(f"Recovery of {name}: epoch {r.old_epoch} -> {r.new_epoch}, new pid {workers[args.stage].pid}")
        print(f"  detected after   {r.t_detected - t_kill:6.3f} s  ({r.reason})")
        print(f"  restart          {r.restart_s:6.3f} s  (kill + start process + load weights)")
        print(f"  replay           {rp.seconds:6.3f} s  ({rp.tokens} positions recomputed on both stages)")
        same = out == rec["output_ids"]
        once = steps == list(range(len(rec["output_ids"])))
        print(f"\nMatches single-process reference: {'YES' if same else 'NO'}")
        print(f"Every token delivered exactly once: {'YES' if once else 'NO'}")
        if background:
            print(f"\nOther requests ({len(coord.metrics.replays) - 1} of them replayed after the crash):")
            for i in sorted(background):
                r_, st_, tk_ = background[i]
                ok = tk_ == r_["output_ids"] and st_ == list(range(len(r_["output_ids"])))
                print(f"  {r_['prompt'][:48]!r:52} {'YES' if ok else 'NO'}")
    finally:
        coord.close()
        for w in workers.values():
            w.stop()


if __name__ == "__main__":
    main()
