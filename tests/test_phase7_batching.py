"""Phase 7: micro-batching. Decode steps of several requests run as one batch;
the output of every request must still equal the single-process reference.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import grpc
import pytest
import torch

from pipeline.coordinator import Coordinator
from pipeline.model_split import Stage, greedy
from pipeline.rpc import pipeline_pb2 as pb
from pipeline.rpc import pipeline_pb2_grpc as pb_grpc
from pipeline.supervisor import ROOT, WorkerProcess
from tests.conftest import explain_mismatch


@pytest.fixture(scope="module")
def stages():
    return Stage(1), Stage(2)


@pytest.mark.parametrize("batch", [4, 8, 20])
def test_batched_decode_matches_reference_in_process(stages, reference, batch):
    """Prefill each request alone, then decode `batch` requests per forward pass."""
    s1, s2 = stages
    n_new = len(reference[0]["output_ids"])
    for start in range(0, len(reference), batch):
        recs = reference[start : start + batch]
        c1 = [s1.new_cache() for _ in recs]
        c2 = [s2.new_cache() for _ in recs]
        outs = [[greedy(s2.forward(s1.forward(torch.tensor([r["prompt_ids"]]), a), b))]
                for r, a, b in zip(recs, c1, c2)]
        for _ in range(n_new - 1):
            hs = s1.forward_batch([o[-1] for o in outs], c1)
            for o, logits in zip(outs, s2.forward_batch(hs, c2)):
                o.append(greedy(logits))
        for rec, got in zip(recs, outs):
            assert got == rec["output_ids"], explain_mismatch(rec, got)


def test_forward_batch_rejects_bad_input(stages):
    s1, s2 = stages
    with pytest.raises(ValueError):
        s1.forward_batch([1, 2], [s1.new_cache()])
    with pytest.raises(ValueError):
        s2.forward_batch([torch.zeros(1, 2, 768)], [s2.new_cache()])


# ---- through the workers ----------------------------------------------------------


@pytest.fixture(scope="module")
def batching_workers():
    ws = {s: WorkerProcess(s, max_batch=4, log_dir=ROOT / "logs").start(wait=False) for s in (1, 2)}
    try:
        for w in ws.values():
            w.wait_ready()
        yield ws
    finally:
        for w in ws.values():
            w.stop()


def _hb(address):
    with grpc.insecure_channel(address) as ch:
        return pb_grpc.WorkerStub(ch).Heartbeat(pb.HeartbeatRequest(), timeout=2)


def test_concurrent_requests_are_batched_and_correct(batching_workers, reference):
    ws = batching_workers
    c = Coordinator(ws[1].address, ws[2].address, supervisors=ws, max_inflight=8)
    before = {s: _hb(w.address) for s, w in ws.items()}
    try:
        recs = reference[:8]
        with ThreadPoolExecutor(len(recs)) as pool:
            outs = list(pool.map(lambda r: c.generate_all(r["prompt_ids"], len(r["output_ids"])), recs))
    finally:
        c.close()
    for rec, got in zip(recs, outs):
        assert got == rec["output_ids"], explain_mismatch(rec, got)
    for s, w in ws.items():
        hb = _hb(w.address)
        steps = hb.steps_done - before[s].steps_done
        batches = hb.batches_done - before[s].batches_done
        assert batches < steps, f"stage {s}: no batching happened ({steps} steps in {batches} batches)"
        assert steps / batches <= 4


def test_crash_with_batching_on(batching_workers, reference):
    ws = batching_workers
    c = Coordinator(ws[1].address, ws[2].address, supervisors=ws, max_inflight=8)
    epoch = ws[2].epoch
    recs = reference[10:16]
    try:
        killer = threading.Timer(1.0, ws[2].kill)
        killer.start()
        with ThreadPoolExecutor(len(recs)) as pool:
            outs = list(pool.map(lambda r: c.generate_all(r["prompt_ids"], len(r["output_ids"])), recs))
        killer.join()
    finally:
        c.close()
    assert ws[2].epoch == epoch + 1
    for rec, got in zip(recs, outs):
        assert got == rec["output_ids"], explain_mismatch(rec, got)
