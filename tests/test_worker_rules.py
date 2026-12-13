"""Worker ordering, duplicate and epoch rules (§6.4), sent straight to Worker A.

Covers the worker side of test 6 (duplicate and old-epoch messages are discarded).
"""

from __future__ import annotations

import uuid

import grpc
import pytest

from pipeline.rpc import pipeline_pb2 as pb
from pipeline.rpc import pipeline_pb2_grpc as pb_grpc


@pytest.fixture(scope="module")
def stub_a(workers):
    a, _ = workers
    ch = grpc.insecure_channel(a.address)
    yield pb_grpc.WorkerStub(ch), a.epoch
    ch.close()


def _step(stub, epoch, rid, step, kind, tokens=(464,)):
    return stub.Step(pb.StepRequest(request_id=rid, step=step, epoch=epoch, kind=kind, token_ids=list(tokens)),
                     timeout=10)


def test_in_order_steps(stub_a):
    stub, e = stub_a
    rid = str(uuid.uuid4())
    assert _step(stub, e, rid, 0, pb.PREFILL, [464, 2068]).status == pb.OK
    assert _step(stub, e, rid, 1, pb.DECODE).status == pb.OK
    assert _step(stub, e, rid, 2, pb.DECODE).status == pb.OK
    _step(stub, e, rid, 0, pb.RELEASE)


def test_duplicate_returns_cached_result(stub_a):
    stub, e = stub_a
    rid = str(uuid.uuid4())
    _step(stub, e, rid, 0, pb.PREFILL)
    first = _step(stub, e, rid, 1, pb.DECODE, [11])
    again = _step(stub, e, rid, 1, pb.DECODE, [11])  # a retry of a step that already succeeded
    assert again.status == pb.OK and again.activations.data == first.activations.data
    # ... and it did not extend the cache: step 2 is still the next one accepted.
    assert _step(stub, e, rid, 2, pb.DECODE).status == pb.OK
    _step(stub, e, rid, 0, pb.RELEASE)


def test_old_duplicate_without_cached_result_is_discarded(stub_a):
    stub, e = stub_a
    rid = str(uuid.uuid4())
    _step(stub, e, rid, 0, pb.PREFILL)
    _step(stub, e, rid, 1, pb.DECODE)
    _step(stub, e, rid, 2, pb.DECODE)
    r = _step(stub, e, rid, 1, pb.DECODE)
    assert r.status == pb.DUPLICATE and r.expected_step == 3
    _step(stub, e, rid, 0, pb.RELEASE)


def test_gap_is_out_of_order(stub_a):
    stub, e = stub_a
    rid = str(uuid.uuid4())
    _step(stub, e, rid, 0, pb.PREFILL)
    r = _step(stub, e, rid, 3, pb.DECODE)
    assert r.status == pb.OUT_OF_ORDER and r.expected_step == 1
    _step(stub, e, rid, 0, pb.RELEASE)


def test_old_epoch_is_rejected(stub_a):
    stub, e = stub_a
    r = _step(stub, e - 1, str(uuid.uuid4()), 0, pb.PREFILL)
    assert r.status == pb.STALE_EPOCH and r.epoch == e


def test_decode_for_unknown_request_is_cache_miss(stub_a):
    stub, e = stub_a
    assert _step(stub, e, str(uuid.uuid4()), 4, pb.DECODE).status == pb.CACHE_MISS


def test_replay_replaces_cache_and_sets_next_step(stub_a):
    stub, e = stub_a
    rid = str(uuid.uuid4())
    _step(stub, e, rid, 0, pb.PREFILL, [464, 2068])
    _step(stub, e, rid, 1, pb.DECODE)
    r = _step(stub, e, rid, 5, pb.REPLAY, [464, 2068, 1, 2, 3, 4])
    assert r.status == pb.OK and list(r.activations.shape) == [1, 6, 768]
    assert _step(stub, e, rid, 5, pb.DECODE).status == pb.OK
    _step(stub, e, rid, 0, pb.RELEASE)


def test_release_frees_cache(stub_a):
    stub, e = stub_a
    rid = str(uuid.uuid4())
    _step(stub, e, rid, 0, pb.PREFILL)
    assert _step(stub, e, rid, 0, pb.RELEASE).status == pb.OK
    assert _step(stub, e, rid, 1, pb.DECODE).status == pb.CACHE_MISS
