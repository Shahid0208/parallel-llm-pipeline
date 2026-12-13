"""Phase 2: two worker processes over gRPC, one request at a time.

Run:  .venv/bin/pytest -q tests/test_phase2_grpc.py
"""

from __future__ import annotations

import grpc
import pytest

from pipeline import client
from pipeline.coordinator import Coordinator, serve
from pipeline.rpc import pipeline_pb2 as pb
from pipeline.rpc import pipeline_pb2_grpc as pb_grpc
from tests.conftest import explain_mismatch


@pytest.fixture(scope="module")
def coord(workers):
    a, b = workers
    c = Coordinator(a.address, b.address)
    yield c
    c.close()


def test_pipeline_matches_reference(reference, coord):
    """Test 2: same prompts through the two-stage pipeline, one at a time -> identical tokens."""
    for rec in reference:
        got = coord.generate_all(rec["prompt_ids"], len(rec["output_ids"]))
        assert got == rec["output_ids"], explain_mismatch(rec, got)


def test_caches_released_after_requests(workers, coord, reference):
    rec = reference[0]
    coord.generate_all(rec["prompt_ids"], 5)
    for w in workers:
        with grpc.insecure_channel(w.address) as ch:
            hb = pb_grpc.WorkerStub(ch).Heartbeat(pb.HeartbeatRequest(), timeout=2)
        assert hb.num_requests == 0 and hb.cache_bytes == 0


def test_activation_bytes(coord, reference):
    """Each decode step sends exactly 768 float32 values (3072 bytes) from A to B."""
    rec = reference[0]
    coord.metrics.reset()
    coord.generate_all(rec["prompt_ids"], 10)
    m = coord.metrics
    assert m.activation_bytes["prefill"] == len(rec["prompt_ids"]) * 768 * 4
    assert m.activation_bytes["decode"] == 9 * 768 * 4
    assert m.wire_bytes > sum(m.activation_bytes.values())  # protobuf overhead is counted too


def test_client_streams_through_coordinator_service(coord, reference):
    rec = reference[1]
    server, port = serve(coord, 0)
    try:
        events = list(client.stream(f"127.0.0.1:{port}", rec["prompt_ids"], 20, timeout=60))
    finally:
        server.stop(0)
    assert [e.step for e in events] == list(range(20))  # every step exactly once, in order
    assert len({e.request_id for e in events}) == 1
    assert [e.token_id for e in events] == rec["output_ids"][:20]


def test_empty_prompt_rejected(coord):
    with pytest.raises(ValueError):
        coord.generate_all([], 5)
