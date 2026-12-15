"""Coordinator: runs the step-by-step generation loop over the two workers.

Each step goes coordinator -> Worker A -> coordinator -> Worker B -> coordinator.
Routing activations through the coordinator costs one extra hop, but every RPC
then has a single owner for deadlines, retries and epochs, which keeps recovery
logic in one place (proposal §5).

Concurrency (§6.3): each request runs in its own thread with its own
request_id, so its KV cache on each worker is separate. While Worker A computes
a step for one request, Worker B can compute a step for another.

Failure handling (§6.6, §6.7):
  * a heartbeat thread per worker; 3 missed heartbeats in a row = failed;
  * an RPC that cannot reach a worker, or misses its deadline while heartbeats
    also fail, = failed;
  * a failed worker is SIGKILLed and restarted with epoch + 1 (one restart per
    failure, however many requests notice it);
  * every request that hits a problem (worker gone, CACHE_MISS, wrong epoch,
    unexpected step) replays itself on both stages and continues. Tokens already
    delivered to the client are never sent again.

    # spawn both workers locally and serve clients on port 50050
    python -m pipeline.coordinator --spawn --port 50050
    # or use workers that are already running (e.g. on another machine)
    python -m pipeline.coordinator --a hostA:50051 --b hostB:50052 --port 50050
"""

from __future__ import annotations

import argparse
import logging
import signal
import threading
import time
import uuid
from concurrent import futures
from dataclasses import dataclass, field
from typing import Iterator

import grpc

from pipeline.rpc import pipeline_pb2 as pb
from pipeline.rpc import pipeline_pb2_grpc as pb_grpc
from pipeline.worker import GRPC_OPTIONS

log = logging.getLogger("coordinator")

STATUS_NAME = {v.number: v.name for v in pb.Status.DESCRIPTOR.values}

# Worker answers that mean "your view of this request's state is wrong": fix by replaying.
REPLAYABLE = {pb.CACHE_MISS, pb.STALE_EPOCH, pb.OUT_OF_ORDER, pb.DUPLICATE}


class StepFailed(Exception):
    """A worker answered with a non-OK status."""

    def __init__(self, stage: int, status: int, detail: str = "", epoch: int = -1):
        super().__init__(f"stage {stage}: {STATUS_NAME.get(status, status)} {detail}".strip())
        self.stage, self.status, self.epoch = stage, status, epoch


class WorkerUnavailable(Exception):
    """The RPC itself failed: connection refused/reset or deadline exceeded."""

    def __init__(self, stage: int, err: grpc.RpcError, epoch: int):
        super().__init__(f"stage {stage} (epoch {epoch}): {err.code().name}")
        self.stage, self.code, self.epoch = stage, err.code(), epoch


class Overloaded(Exception):
    """Too many requests in flight: the new one is rejected, not queued (§6.5)."""


class RecoveryFailed(Exception):
    pass


class WorkerLink:
    def __init__(self, stage: int, address: str):
        self.stage = stage
        self.epoch = -1
        self.connect(address)

    def connect(self, address: str, epoch: int | None = None) -> None:
        self.address = address
        self.channel = grpc.insecure_channel(address, options=GRPC_OPTIONS)
        self.stub = pb_grpc.WorkerStub(self.channel)
        if epoch is None:
            epoch = self.stub.Heartbeat(pb.HeartbeatRequest(), timeout=10.0, wait_for_ready=True).epoch
        self.epoch = epoch

    def close(self) -> None:
        self.channel.close()


@dataclass
class RequestStats:
    request_id: str
    prompt_len: int
    t_arrival: float
    token_times: list[float] = field(default_factory=list)
    replays: int = 0

    @property
    def ttft(self) -> float | None:
        return self.token_times[0] - self.t_arrival if self.token_times else None

    @property
    def inter_token(self) -> list[float]:
        t = self.token_times
        return [b - a for a, b in zip(t, t[1:])]


@dataclass
class Recovery:
    stage: int
    reason: str
    old_epoch: int
    new_epoch: int
    t_detected: float  # perf_counter when the coordinator declared the worker failed
    restart_s: float  # kill + start + load weights + first heartbeat


@dataclass
class Replay:
    request_id: str
    step: int
    tokens: int  # positions recomputed (duplicate work, §10)
    seconds: float


class Metrics:
    """Counters for the evaluation (§10). Thread-safe."""

    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.activation_bytes = {"prefill": 0, "decode": 0, "replay": 0}  # raw tensor bytes A -> B
            self.wire_bytes = 0  # all serialized Step messages, both directions, both workers
            self.steps = 0
            self.busy_retries = 0
            self.rejected = 0
            self.requests: dict[str, RequestStats] = {}
            self.recoveries: list[Recovery] = []
            self.replays: list[Replay] = []

    def add(self, **kw) -> None:
        with self._lock:
            for k, v in kw.items():
                if k == "activation_bytes":
                    kind, n = v
                    self.activation_bytes[kind] += n
                else:
                    setattr(self, k, getattr(self, k) + v)

    def record(self, name: str, item) -> None:
        with self._lock:
            getattr(self, name).append(item)


@dataclass
class RequestState:
    request_id: str
    prompt_ids: list[int]
    max_new_tokens: int
    out: list[int] = field(default_factory=list)  # tokens generated so far; out[s] came from step s


KIND_LABEL = {pb.PREFILL: "prefill", pb.DECODE: "decode", pb.REPLAY: "replay"}


class Coordinator:
    def __init__(self, addr_a: str, addr_b: str, *, supervisors: dict | None = None,
                 decode_timeout: float = 2.0, prefill_timeout: float = 30.0,
                 heartbeat_interval: float = 0.5, heartbeat_misses: int = 3,
                 max_inflight: int = 8, max_replays_per_request: int = 10,
                 busy_backoff_max: float = 0.16, busy_give_up_s: float = 30.0,
                 remote_restart_wait_s: float = 120.0):
        """supervisors: {1: WorkerProcess, 2: WorkerProcess} to restart local workers.
        Without them, a failed worker must be restarted by hand with a higher --epoch."""
        self.links = {1: WorkerLink(1, addr_a), 2: WorkerLink(2, addr_b)}
        self.supervisors = supervisors or {}
        self.decode_timeout = decode_timeout
        self.prefill_timeout = prefill_timeout
        self.heartbeat_interval = heartbeat_interval
        self.heartbeat_misses = heartbeat_misses
        self.max_inflight = max_inflight
        self.max_replays_per_request = max_replays_per_request
        self.busy_backoff_max = busy_backoff_max
        self.busy_give_up_s = busy_give_up_s
        self.remote_restart_wait_s = remote_restart_wait_s
        self.metrics = Metrics()

        self._inflight = 0
        self._inflight_lock = threading.Lock()
        self._recovery_lock = {1: threading.Lock(), 2: threading.Lock()}
        self._closed = threading.Event()
        self._hb_threads = []
        if heartbeat_interval > 0:
            for stage in (1, 2):
                t = threading.Thread(target=self._heartbeat_loop, args=(stage,), daemon=True, name=f"hb{stage}")
                t.start()
                self._hb_threads.append(t)

    # ---- one RPC ---------------------------------------------------------

    def _call(self, stage: int, req: pb.StepRequest, timeout: float) -> pb.StepReply:
        """Send one Step, retrying BUSY with exponential backoff (10 ms, 20 ms, 40 ms, ...)."""
        delay, waited = 0.01, 0.0
        while True:
            link = self.links[stage]
            epoch = link.epoch
            req.epoch = epoch
            try:
                reply = link.stub.Step(req, timeout=timeout)
            except grpc.RpcError as e:
                raise WorkerUnavailable(stage, e, epoch) from e
            self.metrics.add(wire_bytes=req.ByteSize() + reply.ByteSize())
            if reply.status == pb.BUSY:
                if waited >= self.busy_give_up_s:
                    raise StepFailed(stage, pb.BUSY, f"still busy after {waited:.1f}s", reply.epoch)
                self.metrics.add(busy_retries=1)
                time.sleep(delay)
                waited += delay
                delay = min(delay * 2, self.busy_backoff_max)
                continue
            if reply.status != pb.OK:
                raise StepFailed(stage, reply.status, reply.detail, reply.epoch)
            # Same rule as the workers, applied to results: only accept the reply
            # for exactly this (request, step) from the epoch we addressed.
            if reply.step != req.step or reply.epoch != epoch:
                raise StepFailed(stage, pb.STALE_EPOCH, f"reply for step {reply.step} epoch {reply.epoch}",
                                 reply.epoch)
            return reply

    def _pipeline_step(self, rid: str, step: int, kind: int, token_ids: list[int]) -> int:
        """Run one step through A then B; return B's greedy token."""
        timeout = self.decode_timeout if kind == pb.DECODE else self.prefill_timeout
        ra = self._call(1, pb.StepRequest(request_id=rid, step=step, kind=kind, token_ids=token_ids), timeout)
        self.metrics.add(activation_bytes=(KIND_LABEL[kind], len(ra.activations.data)))
        rb = self._call(2, pb.StepRequest(request_id=rid, step=step, kind=kind, activations=ra.activations), timeout)
        self.metrics.add(steps=1)
        return rb.next_token

    def _release(self, rid: str) -> None:
        for stage in (1, 2):
            try:
                self._call(stage, pb.StepRequest(request_id=rid, step=0, kind=pb.RELEASE), 1.0)
            except (StepFailed, WorkerUnavailable) as e:
                log.warning("release %s: %s (cache will be evicted on idle timeout)", rid, e)

    # ---- failure detection and worker restart ----------------------------

    def _heartbeat_ok(self, link: WorkerLink, timeout: float) -> pb.HeartbeatReply | None:
        try:
            return link.stub.Heartbeat(pb.HeartbeatRequest(), timeout=timeout)
        except grpc.RpcError:
            return None

    def _heartbeat_loop(self, stage: int) -> None:
        misses = 0
        while not self._closed.wait(self.heartbeat_interval):
            link = self.links[stage]
            epoch = link.epoch
            hb = self._heartbeat_ok(link, timeout=self.heartbeat_interval)
            if hb is not None:
                misses = 0
                if hb.epoch > epoch:  # restarted by someone else (remote mode)
                    self._recover_stage(stage, epoch, "epoch changed")
                continue
            misses += 1
            if misses >= self.heartbeat_misses and not self._closed.is_set():
                log.info("stage %d: %d heartbeats missed", stage, misses)
                try:
                    self._recover_stage(stage, epoch, "heartbeat")
                except RecoveryFailed as e:
                    log.error("%s", e)
                misses = 0

    def _recover_stage(self, stage: int, seen_epoch: int, reason: str) -> None:
        """Make sure `stage` is running an incarnation newer than `seen_epoch`.

        Many requests may call this for the same failure; the epoch check means
        only the first one restarts the worker, the rest just wait for it.
        """
        with self._recovery_lock[stage]:
            link = self.links[stage]
            if link.epoch != seen_epoch:
                return  # already recovered
            t_detected = time.perf_counter()
            hb = self._heartbeat_ok(link, timeout=self.heartbeat_interval)
            if hb is not None and hb.epoch == seen_epoch and reason == "rpc":
                return  # alive and same incarnation: the RPC was just slow; the caller replays
            log.warning("stage %d (epoch %d) declared failed: %s", stage, seen_epoch, reason)

            sup = self.supervisors.get(stage)
            if sup is not None:
                sup.restart(wait=True)  # SIGKILL old process, start epoch + 1, wait for heartbeat
                address, new_epoch = sup.address, sup.epoch
            elif hb is not None and hb.epoch > seen_epoch:
                address, new_epoch = link.address, hb.epoch
            else:
                address, new_epoch = link.address, self._wait_for_remote_restart(link, seen_epoch)

            old = link.channel
            link.connect(address, new_epoch)  # fresh channel: no reconnect backoff from the old one
            old.close()  # in-flight calls on it fail now and replay against the new epoch
            rec = Recovery(stage, reason, seen_epoch, new_epoch, t_detected, time.perf_counter() - t_detected)
            self.metrics.record("recoveries", rec)
            log.warning("stage %d recovered: epoch %d -> %d in %.2fs", stage, seen_epoch, new_epoch, rec.restart_s)

    def _wait_for_remote_restart(self, link: WorkerLink, seen_epoch: int) -> int:
        deadline = time.monotonic() + self.remote_restart_wait_s
        while time.monotonic() < deadline and not self._closed.is_set():
            hb = self._heartbeat_ok(link, timeout=1.0)
            if hb is not None and hb.epoch > seen_epoch:
                return hb.epoch
            time.sleep(0.5)
        raise RecoveryFailed(f"stage {link.stage} at {link.address} not restarted with epoch > {seen_epoch}")

    def _replay(self, st: RequestState) -> None:
        """Rebuild this request's caches on both stages (§6.7)."""
        t0 = time.perf_counter()
        s = len(st.out)
        if s == 0:
            # Nothing generated yet: forget any half-done prefill, the loop redoes it.
            self._release(st.request_id)
            return
        # Caches must hold every position before step s: the prompt plus tokens 0..s-2.
        # Token s-1 is then fed by DECODE s, exactly as without a crash.
        ids = st.prompt_ids + st.out[: s - 1]
        ra = self._call(1, pb.StepRequest(request_id=st.request_id, step=s, kind=pb.REPLAY, token_ids=ids),
                        self.prefill_timeout)
        self.metrics.add(activation_bytes=("replay", len(ra.activations.data)))
        self._call(2, pb.StepRequest(request_id=st.request_id, step=s, kind=pb.REPLAY, activations=ra.activations),
                   self.prefill_timeout)
        self.metrics.record("replays", Replay(st.request_id, s, len(ids), time.perf_counter() - t0))

    # ---- generation ------------------------------------------------------

    def generate(self, prompt_ids: list[int], max_new_tokens: int) -> Iterator[tuple[str, int, int]]:
        """Yield (request_id, step, token_id) for each new token, each step exactly once."""
        if not prompt_ids:
            raise ValueError("empty prompt")
        with self._inflight_lock:
            if self._inflight >= self.max_inflight:
                self.metrics.add(rejected=1)
                raise Overloaded(f"{self._inflight} requests in flight (limit {self.max_inflight})")
            self._inflight += 1
        st = RequestState(str(uuid.uuid4()), list(prompt_ids), max_new_tokens)
        stats = RequestStats(st.request_id, len(prompt_ids), time.perf_counter())
        with self.metrics._lock:
            self.metrics.requests[st.request_id] = stats
        try:
            need_replay = False
            while len(st.out) < st.max_new_tokens:
                if self._closed.is_set():
                    raise RecoveryFailed("coordinator closed")
                step = len(st.out)
                try:
                    if need_replay:
                        self._replay(st)
                        need_replay = False
                    if step == 0:
                        tok = self._pipeline_step(st.request_id, 0, pb.PREFILL, st.prompt_ids)
                    else:
                        tok = self._pipeline_step(st.request_id, step, pb.DECODE, [st.out[-1]])
                except WorkerUnavailable as e:
                    log.info("%s step %d: %s", st.request_id[:8], step, e)
                    self._recover_stage(e.stage, e.epoch, "rpc")
                    need_replay = True
                except StepFailed as e:
                    if e.status not in REPLAYABLE:
                        raise
                    log.info("%s step %d: %s", st.request_id[:8], step, e)
                    if e.status == pb.STALE_EPOCH and e.epoch > self.links[e.stage].epoch:
                        self._recover_stage(e.stage, self.links[e.stage].epoch, "epoch changed")
                    need_replay = True
                if need_replay:
                    stats.replays += 1
                    if stats.replays > self.max_replays_per_request:
                        raise RecoveryFailed(f"request {st.request_id} replayed {stats.replays - 1} times")
                    continue
                # Exactly once: a step's token is appended and yielded only here,
                # and only after both stages returned OK for it.
                st.out.append(tok)
                stats.token_times.append(time.perf_counter())
                yield st.request_id, step, tok
        finally:
            self._release(st.request_id)
            with self._inflight_lock:
                self._inflight -= 1

    def generate_all(self, prompt_ids: list[int], max_new_tokens: int) -> list[int]:
        return [tok for _, _, tok in self.generate(prompt_ids, max_new_tokens)]

    def close(self) -> None:
        self._closed.set()
        for t in self._hb_threads:
            t.join(timeout=2)
        for link in self.links.values():
            link.close()


# ---- client-facing gRPC service -----------------------------------------


class CoordinatorServicer(pb_grpc.CoordinatorServicer):
    def __init__(self, coord: Coordinator):
        self.coord = coord

    def Generate(self, request, context):
        if request.max_new_tokens <= 0:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "max_new_tokens must be > 0")
        try:
            for rid, step, tok in self.coord.generate(list(request.prompt_ids), request.max_new_tokens):
                if not context.is_active():
                    return
                yield pb.GenerateEvent(request_id=rid, step=step, token_id=tok)
        except ValueError as e:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
        except Overloaded as e:
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(e))
        except (StepFailed, WorkerUnavailable, RecoveryFailed) as e:
            context.abort(grpc.StatusCode.UNAVAILABLE, str(e))


def serve(coord: Coordinator, port: int):
    # Enough threads that requests over the in-flight limit get a fast
    # RESOURCE_EXHAUSTED instead of waiting for a free thread.
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=coord.max_inflight + 8), options=GRPC_OPTIONS)
    pb_grpc.add_CoordinatorServicer_to_server(CoordinatorServicer(coord), server)
    bound = server.add_insecure_port(f"0.0.0.0:{port}")
    server.start()
    return server, bound


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=50050)
    ap.add_argument("--spawn", action="store_true", help="start both workers as local subprocesses")
    ap.add_argument("--a", help="address of Worker A (stage 1)")
    ap.add_argument("--b", help="address of Worker B (stage 2)")
    ap.add_argument("--threads", type=int, default=4, help="torch threads per spawned worker")
    ap.add_argument("--queue", type=int, default=8, help="input queue capacity of spawned workers")
    ap.add_argument("--max-batch", type=int, default=1, help="micro-batching in spawned workers (1 = off)")
    ap.add_argument("--max-inflight", type=int, default=8, help="requests in flight before new ones are rejected")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s coord %(message)s")

    supervisors = {}
    if args.spawn:
        from pipeline.supervisor import ROOT, WorkerProcess

        supervisors = {s: WorkerProcess(s, threads=args.threads, queue=args.queue, log_dir=ROOT / "logs",
                                       max_batch=args.max_batch).start()
                       for s in (1, 2)}
        addr_a, addr_b = supervisors[1].address, supervisors[2].address
    elif args.a and args.b:
        addr_a, addr_b = args.a, args.b
    else:
        ap.error("give --spawn, or both --a and --b")

    coord = Coordinator(addr_a, addr_b, supervisors=supervisors, max_inflight=args.max_inflight)
    server, port = serve(coord, args.port)
    for s, w in supervisors.items():
        log.info("worker %d pid=%d", s, w.pid)
    log.info("READY port=%d  A=%s (epoch %d)  B=%s (epoch %d)", port, addr_a, coord.links[1].epoch,
             addr_b, coord.links[2].epoch)

    done = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    signal.signal(signal.SIGINT, lambda *_: done.set())
    done.wait()
    server.stop(grace=1.0).wait()
    coord.close()
    for w in supervisors.values():
        w.stop()


if __name__ == "__main__":
    main()
