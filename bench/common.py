"""Shared helpers for the benchmark scripts."""

from __future__ import annotations

import contextlib
import csv
import json
import os
import platform
import statistics
import time
from pathlib import Path

import grpc
import torch

from pipeline.coordinator import Coordinator
from pipeline.rpc import pipeline_pb2 as pb
from pipeline.rpc import pipeline_pb2_grpc as pb_grpc
from pipeline.supervisor import ROOT, WorkerProcess

RESULTS = ROOT / "bench" / "results"
REFERENCE = ROOT / "data" / "reference.json"


def load_reference() -> list[dict]:
    return json.loads(REFERENCE.read_text())["records"]


def p95(xs: list[float]) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]


def mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else float("nan")


@contextlib.contextmanager
def cluster(queue: int = 8, threads: int = 4, max_inflight: int = 8, max_batch: int = 1, **coord_kw):
    """Two local worker processes plus a coordinator that can restart them."""
    ws = {s: WorkerProcess(s, queue=queue, threads=threads, max_batch=max_batch, log_dir=ROOT / "logs").start(wait=False) for s in (1, 2)}
    coord = None
    try:
        for w in ws.values():
            w.wait_ready()
        coord = Coordinator(ws[1].address, ws[2].address, supervisors=ws, max_inflight=max_inflight, **coord_kw)
        warm_up(coord.generate_all)
        coord.metrics.reset()
        yield coord, ws
    finally:
        if coord:
            coord.close()
        for w in ws.values():
            w.stop()


def warm_up(generate_all) -> None:
    """One untimed request with prompt lengths seen later, so first-call costs are not measured."""
    ids = load_reference()[0]["prompt_ids"]
    for n in (16, 64, 256):
        generate_all((ids * 300)[:n], 3)


def heartbeat(address: str) -> pb.HeartbeatReply:
    with grpc.insecure_channel(address) as ch:
        return pb_grpc.WorkerStub(ch).Heartbeat(pb.HeartbeatRequest(), timeout=5)


def timed(it, t_arrival: float) -> tuple[list[int], float, list[float]]:
    """Consume a token iterator; return tokens, time to first token, inter-token gaps (seconds)."""
    toks, times = [], []
    for tok in it:
        toks.append(tok)
        times.append(time.perf_counter())
    gaps = [b - a for a, b in zip(times, times[1:])]
    return toks, times[0] - t_arrival, gaps


class Writer:
    """Append rows to bench/results/<name>.csv, writing a header the first time."""

    def __init__(self, name: str):
        RESULTS.mkdir(parents=True, exist_ok=True)
        self.path = RESULTS / f"{name}.csv"
        self._f = open(self.path, "w", newline="")
        self._w = None

    def row(self, **kw) -> None:
        if self._w is None:
            self._w = csv.DictWriter(self._f, fieldnames=list(kw))
            self._w.writeheader()
        self._w.writerow(kw)
        self._f.flush()

    def close(self) -> None:
        self._f.close()


def save_environment() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    info = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_threads_per_worker": 4,
    }
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    (RESULTS / "environment.json").write_text(json.dumps(info, indent=1))
