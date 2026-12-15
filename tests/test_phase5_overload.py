"""Phase 5: overload. Proposal test 7: flood the system beyond queue capacity;
clients get BUSY or rejection errors, nothing crashes, memory stays bounded.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import grpc
import psutil
import pytest

from pipeline import client
from pipeline.coordinator import Coordinator, serve
from pipeline.rpc import pipeline_pb2 as pb
from pipeline.rpc import pipeline_pb2_grpc as pb_grpc
from pipeline.supervisor import ROOT, WorkerProcess
from tests.conftest import explain_mismatch


@pytest.fixture(scope="module")
def small_queue_workers():
    """Workers with an input queue of only 2, so BUSY happens easily."""
    ws = [WorkerProcess(s, queue=2, log_dir=ROOT / "logs").start(wait=False) for s in (1, 2)]
    try:
        for w in ws:
            w.wait_ready()
        yield ws
    finally:
        for w in ws:
            w.stop()


def _hb(address):
    with grpc.insecure_channel(address) as ch:
        return pb_grpc.WorkerStub(ch).Heartbeat(pb.HeartbeatRequest(), timeout=2)


def test_busy_workers_backpressure_without_errors(small_queue_workers, reference):
    """12 requests at workers that queue 2: they answer BUSY, the coordinator backs off, all finish correctly."""
    a, b = small_queue_workers
    c = Coordinator(a.address, b.address, max_inflight=12)
    recs = reference[:12]
    try:
        with ThreadPoolExecutor(len(recs)) as pool:
            outs = list(pool.map(lambda r: c.generate_all(r["prompt_ids"], 20), recs))
        assert c.metrics.busy_retries > 0, "workers never pushed back"
        for rec, got in zip(recs, outs):
            assert got == rec["output_ids"][:20], explain_mismatch(rec, got)
    finally:
        c.close()


def test_flood_gets_clear_rejections_and_memory_stays_bounded(small_queue_workers, reference):
    """60 clients at a coordinator that admits 4: the rest get RESOURCE_EXHAUSTED right away."""
    a, b = small_queue_workers
    c = Coordinator(a.address, b.address, max_inflight=4)
    server, port = serve(c, 0)
    addr = f"127.0.0.1:{port}"
    procs = [psutil.Process(w.pid) for w in (a, b)]
    rss_before = [p.memory_info().rss for p in procs]

    def run(i):
        rec = reference[i % len(reference)]
        try:
            toks = [e.token_id for e in client.stream(addr, rec["prompt_ids"], 10, timeout=120)]
            return "ok", rec, toks
        except grpc.RpcError as e:
            return e.code(), rec, None

    try:
        with ThreadPoolExecutor(60) as pool:
            results = list(pool.map(run, range(60)))
    finally:
        server.stop(0)
        c.close()

    codes = [r[0] for r in results]
    assert codes.count("ok") >= 4
    assert codes.count(grpc.StatusCode.RESOURCE_EXHAUSTED) > 0
    assert set(codes) <= {"ok", grpc.StatusCode.RESOURCE_EXHAUSTED}, f"unexpected errors: {set(codes)}"
    for status, rec, toks in results:
        if status == "ok":
            assert toks == rec["output_ids"][:10]

    for w in (a, b):
        assert w.alive(), "a worker crashed under load"
        hb = _hb(w.address)
        assert hb.num_requests == 0 and hb.cache_bytes == 0 and hb.queue_len == 0
    for p, before in zip(procs, rss_before):
        grew = p.memory_info().rss - before
        assert grew < 200 * 1024 * 1024, f"worker memory grew {grew / 2**20:.0f} MiB"


def test_worker_rejects_when_queue_full(small_queue_workers):
    """Straight at Worker B: more simultaneous steps than its queue holds -> some BUSY replies."""
    _, b = small_queue_workers
    big = pb.Tensor(data=bytes(4 * 768 * 300), shape=[1, 300, 768], dtype="float32")  # a slow 300-token prefill
    with grpc.insecure_channel(b.address) as ch:
        stub = pb_grpc.WorkerStub(ch)

        def send(i):
            return stub.Step(pb.StepRequest(request_id=f"flood-{i}", step=0, epoch=b.epoch, kind=pb.PREFILL,
                                            activations=big), timeout=60).status

        with ThreadPoolExecutor(10) as pool:
            statuses = list(pool.map(send, range(10)))
        for i in range(10):
            stub.Step(pb.StepRequest(request_id=f"flood-{i}", epoch=b.epoch, kind=pb.RELEASE), timeout=5)
    assert statuses.count(pb.BUSY) > 0
    assert statuses.count(pb.OK) >= 2
