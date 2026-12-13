"""Coordinator: runs the step-by-step generation loop over the two workers.

Each step goes coordinator -> Worker A -> coordinator -> Worker B -> coordinator.
Routing activations through the coordinator costs one extra hop, but every RPC
then has a single owner for deadlines, retries and epochs, which keeps recovery
logic in one place (proposal §5).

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


class StepFailed(Exception):
    """A worker answered with a status the caller must handle (e.g. CACHE_MISS)."""

    def __init__(self, stage: int, status: int, detail: str = ""):
        super().__init__(f"stage {stage}: {STATUS_NAME.get(status, status)} {detail}".strip())
        self.stage, self.status = stage, status


class WorkerUnavailable(Exception):
    """The RPC itself failed: deadline exceeded or connection refused."""

    def __init__(self, stage: int, err: grpc.RpcError):
        super().__init__(f"stage {stage}: {err.code().name}")
        self.stage, self.code = stage, err.code()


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

    @property
    def ttft(self) -> float | None:
        return self.token_times[0] - self.t_arrival if self.token_times else None

    @property
    def inter_token(self) -> list[float]:
        t = self.token_times
        return [b - a for a, b in zip(t, t[1:])]


class Metrics:
    """Counters for the evaluation (§10). Thread-safe."""

    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with getattr(self, "_lock", threading.Lock()):
            self.activation_bytes = {"prefill": 0, "decode": 0, "replay": 0}  # raw tensor bytes A -> B
            self.wire_bytes = 0  # all serialized Step messages, both directions, both workers
            self.steps = 0
            self.busy_retries = 0
            self.requests: dict[str, RequestStats] = {}

    def add(self, **kw) -> None:
        with self._lock:
            for k, v in kw.items():
                if k == "activation_bytes":
                    kind, n = v
                    self.activation_bytes[kind] += n
                else:
                    setattr(self, k, getattr(self, k) + v)


@dataclass
class RequestState:
    request_id: str
    prompt_ids: list[int]
    max_new_tokens: int
    out: list[int] = field(default_factory=list)  # tokens generated so far; out[s] came from step s


KIND_LABEL = {pb.PREFILL: "prefill", pb.DECODE: "decode", pb.REPLAY: "replay"}


class Coordinator:
    def __init__(self, addr_a: str, addr_b: str, decode_timeout: float = 2.0, prefill_timeout: float = 30.0,
                 busy_backoff_max: float = 0.64, busy_give_up_s: float = 30.0):
        self.links = {1: WorkerLink(1, addr_a), 2: WorkerLink(2, addr_b)}
        self.decode_timeout = decode_timeout
        self.prefill_timeout = prefill_timeout
        self.busy_backoff_max = busy_backoff_max
        self.busy_give_up_s = busy_give_up_s
        self.metrics = Metrics()

    # ---- one RPC ---------------------------------------------------------

    def _call(self, stage: int, req: pb.StepRequest, timeout: float) -> pb.StepReply:
        """Send one Step, retrying BUSY with exponential backoff (10 ms, 20 ms, 40 ms, ...)."""
        link = self.links[stage]
        req.epoch = link.epoch
        delay, waited = 0.01, 0.0
        while True:
            try:
                reply = link.stub.Step(req, timeout=timeout)
            except grpc.RpcError as e:
                raise WorkerUnavailable(stage, e) from e
            self.metrics.add(wire_bytes=req.ByteSize() + reply.ByteSize())
            if reply.status == pb.BUSY:
                if waited >= self.busy_give_up_s:
                    raise StepFailed(stage, pb.BUSY, f"still busy after {waited:.1f}s")
                self.metrics.add(busy_retries=1)
                time.sleep(delay)
                waited += delay
                delay = min(delay * 2, self.busy_backoff_max)
                continue
            if reply.status != pb.OK:
                raise StepFailed(stage, reply.status, reply.detail)
            # Same rule as the workers, applied to results: only accept the reply
            # for exactly this (request, step) from the current epoch.
            if reply.step != req.step or reply.epoch != link.epoch:
                raise StepFailed(stage, pb.STALE_EPOCH, f"reply for step {reply.step} epoch {reply.epoch}")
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

    # ---- generation ------------------------------------------------------

    def generate(self, prompt_ids: list[int], max_new_tokens: int) -> Iterator[tuple[str, int, int]]:
        """Yield (request_id, step, token_id) for each new token, each step exactly once."""
        if not prompt_ids:
            raise ValueError("empty prompt")
        st = RequestState(str(uuid.uuid4()), list(prompt_ids), max_new_tokens)
        stats = RequestStats(st.request_id, len(prompt_ids), time.perf_counter())
        self.metrics.requests[st.request_id] = stats
        try:
            while len(st.out) < st.max_new_tokens:
                step = len(st.out)
                if step == 0:
                    tok = self._pipeline_step(st.request_id, 0, pb.PREFILL, st.prompt_ids)
                else:
                    tok = self._pipeline_step(st.request_id, step, pb.DECODE, [st.out[-1]])
                st.out.append(tok)
                stats.token_times.append(time.perf_counter())
                yield st.request_id, step, tok
        finally:
            self._release(st.request_id)

    def generate_all(self, prompt_ids: list[int], max_new_tokens: int) -> list[int]:
        return [tok for _, _, tok in self.generate(prompt_ids, max_new_tokens)]

    def close(self) -> None:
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
        except (StepFailed, WorkerUnavailable) as e:
            context.abort(grpc.StatusCode.UNAVAILABLE, str(e))


def serve(coord: Coordinator, port: int, max_clients: int = 32):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_clients), options=GRPC_OPTIONS)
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
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s coord %(message)s")

    workers = []
    if args.spawn:
        from pipeline.supervisor import ROOT, WorkerProcess

        workers = [WorkerProcess(s, threads=args.threads, log_dir=ROOT / "logs").start() for s in (1, 2)]
        addr_a, addr_b = workers[0].address, workers[1].address
    elif args.a and args.b:
        addr_a, addr_b = args.a, args.b
    else:
        ap.error("give --spawn, or both --a and --b")

    coord = Coordinator(addr_a, addr_b)
    server, port = serve(coord, args.port)
    log.info("READY port=%d  A=%s (epoch %d)  B=%s (epoch %d)", port, addr_a, coord.links[1].epoch,
             addr_b, coord.links[2].epoch)

    done = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    signal.signal(signal.SIGINT, lambda *_: done.set())
    done.wait()
    server.stop(grace=1.0).wait()
    coord.close()
    for w in workers:
        w.stop()


if __name__ == "__main__":
    main()
