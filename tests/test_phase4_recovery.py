"""Phase 4: crash a worker with SIGKILL during generation; the output must not change.

Proposal tests 4 and 5 (kill Worker B / Worker A at a random step, recover:
final output identical, no token delivered twice), plus heartbeat detection
and epoch fencing after a restart (test 6).
"""

from __future__ import annotations

import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import grpc
import pytest

from pipeline.coordinator import Coordinator
from pipeline.rpc import pipeline_pb2 as pb
from pipeline.rpc import pipeline_pb2_grpc as pb_grpc
from tests.conftest import explain_mismatch


@pytest.fixture(scope="module")
def setup(workers):
    a, b = workers
    c = Coordinator(a.address, b.address, supervisors={1: a, 2: b})
    yield c, {1: a, 2: b}
    c.close()


def _run_with_kill(coord, rec, worker, kill_after_step):
    """Generate, SIGKILL `worker` right after token `kill_after_step` is delivered."""
    steps, toks = [], []
    for _, step, tok in coord.generate(rec["prompt_ids"], len(rec["output_ids"])):
        steps.append(step)
        toks.append(tok)
        if step == kill_after_step:
            worker.kill()
    return steps, toks


def _check(rec, steps, toks):
    assert steps == list(range(len(rec["output_ids"]))), "a step was skipped or delivered twice"
    assert toks == rec["output_ids"], explain_mismatch(rec, toks)


@pytest.mark.parametrize("stage", [2, 1], ids=["kill_B", "kill_A"])
@pytest.mark.parametrize("kill_after_step", [0, 24, 48], ids=["early", "middle", "late"])
def test_kill_between_steps(setup, reference, stage, kill_after_step):
    coord, workers = setup
    rec = reference[kill_after_step % len(reference)]
    epoch_before = workers[stage].epoch
    n_rec = len(coord.metrics.recoveries)

    steps, toks = _run_with_kill(coord, rec, workers[stage], kill_after_step)

    _check(rec, steps, toks)
    assert workers[stage].epoch == epoch_before + 1, "exactly one restart"
    assert coord.links[stage].epoch == workers[stage].epoch
    new = coord.metrics.recoveries[n_rec:]
    assert [r.stage for r in new] == [stage]


@pytest.mark.parametrize("stage", [2, 1], ids=["kill_B", "kill_A"])
def test_kill_at_random_steps(setup, reference, stage):
    coord, workers = setup
    rng = random.Random(1234 + stage)
    for rec in rng.sample(reference, 4):
        k = rng.randrange(len(rec["output_ids"]) - 1)
        steps, toks = _run_with_kill(coord, rec, workers[stage], k)
        _check(rec, steps, toks)


@pytest.mark.parametrize("stage", [2, 1], ids=["kill_B", "kill_A"])
def test_kill_during_concurrent_requests(setup, reference, stage):
    """SIGKILL at an arbitrary moment (usually mid-step) while 6 requests are running."""
    coord, workers = setup
    recs = reference[4:10]
    epoch_before = workers[stage].epoch

    def run(rec):
        steps, toks = [], []
        for _, step, tok in coord.generate(rec["prompt_ids"], len(rec["output_ids"])):
            steps.append(step)
            toks.append(tok)
        return steps, toks

    killer = threading.Timer(1.5, workers[stage].kill)
    killer.start()
    with ThreadPoolExecutor(len(recs)) as pool:
        results = list(pool.map(run, recs))
    killer.join()

    for rec, (steps, toks) in zip(recs, results):
        _check(rec, steps, toks)
    assert workers[stage].epoch == epoch_before + 1, "many requests saw the failure, one restart"


def test_heartbeat_detects_idle_failure(setup):
    """No request running: only heartbeats can notice. 3 misses x 500 ms -> restart."""
    coord, workers = setup
    w = workers[1]
    epoch_before = w.epoch
    n_rec = len(coord.metrics.recoveries)
    t_kill = time.perf_counter()
    w.kill()
    deadline = time.monotonic() + 30
    while coord.links[1].epoch == epoch_before and time.monotonic() < deadline:
        time.sleep(0.05)
    assert coord.links[1].epoch == epoch_before + 1
    rec = coord.metrics.recoveries[n_rec]
    assert rec.reason == "heartbeat"
    detection = rec.t_detected - t_kill
    assert 1.0 <= detection <= 3.0, f"detection took {detection:.2f}s"


def test_old_epoch_rejected_after_restart(setup, reference):
    coord, workers = setup
    w = workers[2]
    old_epoch = w.epoch
    _run_with_kill(coord, reference[0], w, 5)
    assert w.epoch == old_epoch + 1
    with grpc.insecure_channel(w.address) as ch:
        r = pb_grpc.WorkerStub(ch).Step(
            pb.StepRequest(request_id="late", step=0, epoch=old_epoch, kind=pb.PREFILL), timeout=5)
    assert r.status == pb.STALE_EPOCH and r.epoch == old_epoch + 1


def test_replay_metrics_recorded(setup, reference):
    coord, workers = setup
    coord.metrics.reset()
    rec = reference[3]
    _run_with_kill(coord, rec, workers[2], 30)
    [rp] = coord.metrics.replays
    assert rp.step == 31
    assert rp.tokens == len(rec["prompt_ids"]) + 30  # duplicate work: prompt + 30 tokens recomputed
    [r] = coord.metrics.recoveries
    assert r.restart_s > 0
