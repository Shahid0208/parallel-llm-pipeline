"""Live demo: stream a generation, SIGKILL a worker partway, show it recover.

    python -m scripts.demo_crash                     # kill Worker B after token 20
    python -m scripts.demo_crash --stage 1 --at 10   # kill Worker A after token 10
    python -m scripts.demo_crash --prompt 4          # use reference prompt #4

The output is checked against the single-process reference at the end.
"""

from __future__ import annotations

import argparse
import json
import logging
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
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="    [coordinator] %(message)s")

    rec = json.loads((ROOT / "data" / "reference.json").read_text())["records"][args.prompt]
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    workers = {s: WorkerProcess(s, log_dir=ROOT / "logs").start() for s in (1, 2)}
    coord = Coordinator(workers[1].address, workers[2].address, supervisors=workers)
    name = {1: "Worker A", 2: "Worker B"}[args.stage]
    try:
        print(f"Worker A pid {workers[1].pid}, Worker B pid {workers[2].pid}\n")
        print(rec["prompt"], end="", flush=True)
        out, steps = [], []
        t_kill = None
        for _, step, t in coord.generate(rec["prompt_ids"], len(rec["output_ids"])):
            out.append(t)
            steps.append(step)
            print(tok.decode([t]), end="", flush=True)
            time.sleep(args.delay)
            if step == args.at:
                print(f"\n\n>>> SIGKILL {name} (pid {workers[args.stage].pid}) after token {step}\n", flush=True)
                t_kill = time.perf_counter()
                workers[args.stage].kill()
        print("\n")

        r = coord.metrics.recoveries[0]
        rp = coord.metrics.replays[0]
        print(f"Recovery of {name}: epoch {r.old_epoch} -> {r.new_epoch}, new pid {workers[args.stage].pid}")
        print(f"  detected after   {r.t_detected - t_kill:6.3f} s  ({r.reason})")
        print(f"  restart          {r.restart_s:6.3f} s  (kill + start process + load weights)")
        print(f"  replay           {rp.seconds:6.3f} s  ({rp.tokens} positions recomputed on both stages)")
        same = out == rec["output_ids"]
        once = steps == list(range(len(rec["output_ids"])))
        print(f"\nMatches single-process reference: {'YES' if same else 'NO'}")
        print(f"Every token delivered exactly once: {'YES' if once else 'NO'}")
    finally:
        coord.close()
        for w in workers.values():
            w.stop()


if __name__ == "__main__":
    main()
