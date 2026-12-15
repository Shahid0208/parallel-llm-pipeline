"""Phase 3: concurrent requests keep their KV caches and token order separate.

Test 3 of the proposal: 10 prompts sent concurrently, each output identical to its own reference.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import grpc
import pytest

from pipeline import client
from pipeline.coordinator import Coordinator, Overloaded, serve
from pipeline.rpc import pipeline_pb2 as pb
from pipeline.rpc import pipeline_pb2_grpc as pb_grpc
from tests.conftest import explain_mismatch


@pytest.fixture(scope="module")
def coord(workers):
    a, b = workers
    c = Coordinator(a.address, b.address, max_inflight=16)
    yield c
    c.close()


def _hb(address):
    with grpc.insecure_channel(address) as ch:
        return pb_grpc.WorkerStub(ch).Heartbeat(pb.HeartbeatRequest(), timeout=2)


def test_ten_concurrent_requests_match_reference(coord, reference):
    recs = reference[:10]
    with ThreadPoolExecutor(len(recs)) as pool:
        outs = list(pool.map(lambda r: coord.generate_all(r["prompt_ids"], len(r["output_ids"])), recs))
    for rec, got in zip(recs, outs):
        assert got == rec["output_ids"], explain_mismatch(rec, got)


def test_requests_really_overlap(coord, reference, workers):
    """While requests run, both workers hold several caches at once (the work interleaves)."""
    seen = {1: 0, 2: 0}
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            for stage, w in zip((1, 2), workers):
                seen[stage] = max(seen[stage], _hb(w.address).num_requests)

    t = threading.Thread(target=watch)
    t.start()
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda r: coord.generate_all(r["prompt_ids"], 30), reference[:6]))
    stop.set()
    t.join()
    assert seen[1] >= 2 and seen[2] >= 2


def test_all_twenty_concurrently_through_grpc_service(workers, reference):
    a, b = workers
    coord = Coordinator(a.address, b.address, max_inflight=len(reference))
    server, port = serve(coord, 0)
    addr = f"127.0.0.1:{port}"

    def run(rec):
        events = list(client.stream(addr, rec["prompt_ids"], len(rec["output_ids"]), timeout=300))
        return events

    try:
        with ThreadPoolExecutor(len(reference)) as pool:
            all_events = list(pool.map(run, reference))
    finally:
        server.stop(0)
        coord.close()
    for rec, events in zip(reference, all_events):
        assert [e.step for e in events] == list(range(len(rec["output_ids"])))
        assert len({e.request_id for e in events}) == 1
        got = [e.token_id for e in events]
        assert got == rec["output_ids"], explain_mismatch(rec, got)
    assert len({ev[0].request_id for ev in all_events}) == len(reference)  # distinct request IDs


def test_caches_empty_after_concurrent_load(coord, workers, reference):
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda r: coord.generate_all(r["prompt_ids"], 5), reference[:8]))
    for w in workers:
        hb = _hb(w.address)
        assert hb.num_requests == 0 and hb.cache_bytes == 0


def test_inflight_limit_rejects_instead_of_queueing(workers, reference):
    a, b = workers
    c = Coordinator(a.address, b.address, max_inflight=2, heartbeat_interval=0)
    try:
        gens = [c.generate(reference[i]["prompt_ids"], 5) for i in range(3)]
        next(gens[0])
        next(gens[1])  # two requests now in flight
        with pytest.raises(Overloaded):
            next(gens[2])
        assert c.metrics.rejected == 1
        for g in gens[:2]:
            list(g)
        # capacity is returned when requests finish
        assert len(c.generate_all(reference[0]["prompt_ids"], 3)) == 3
    finally:
        c.close()
