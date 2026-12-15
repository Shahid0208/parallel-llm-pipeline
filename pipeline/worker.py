"""Pipeline worker: a gRPC server running one stage of GPT-2.

    python -m pipeline.worker --stage 1 --port 50051 --epoch 0

Each worker:
  * keeps kv_cache[request_id] for its own six layers (§6.3);
  * tracks expected_step[request_id] and applies the ordering rules (§6.4);
  * rejects messages addressed to another epoch (fencing, §6.4 / §6.7);
  * runs one model computation at a time; steps waiting for the model form its
    input queue, bounded at --queue items, beyond which it answers BUSY (§6.5);
  * answers heartbeats outside that queue, so a long prefill cannot make a
    healthy worker look dead (§6.6).
"""

from __future__ import annotations

import argparse
import logging
import queue
import signal
import threading
import time
from concurrent import futures

import grpc
import torch

from pipeline.kv_cache import CacheStore
from pipeline.model_split import Stage, greedy
from pipeline.rpc import pipeline_pb2 as pb
from pipeline.rpc import pipeline_pb2_grpc as pb_grpc

log = logging.getLogger("worker")

MAX_MSG = 64 * 1024 * 1024
GRPC_OPTIONS = [("grpc.max_send_message_length", MAX_MSG), ("grpc.max_receive_message_length", MAX_MSG)]


def tensor_to_pb(t: torch.Tensor) -> pb.Tensor:
    t = t.detach().contiguous().to(torch.float32)
    return pb.Tensor(data=t.numpy().tobytes(), shape=list(t.shape), dtype="float32")


def pb_to_tensor(msg: pb.Tensor) -> torch.Tensor:
    if msg.dtype != "float32":
        raise ValueError(f"unsupported dtype {msg.dtype!r}")
    return torch.frombuffer(bytearray(msg.data), dtype=torch.float32).view(*msg.shape)


class WorkerServicer(pb_grpc.WorkerServicer):
    def __init__(self, stage: int, epoch: int, queue_cap: int = 8, idle_timeout_s: float = 120.0):
        self.stage_no = stage
        self.epoch = epoch
        self.queue_cap = queue_cap
        self.model = Stage(stage)
        self.caches = CacheStore(len(self.model.layers), idle_timeout_s)
        self.expected_step: dict[str, int] = {}
        self.last_reply: dict[str, pb.StepReply] = {}

        # The input queue. One compute thread takes jobs from it in order and is
        # the only thread that touches the model, the caches and the dicts above.
        # A single calling thread also lets PyTorch reuse one set of intra-op
        # threads; calling it from many gRPC threads made every step ~2x slower.
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._pending = 0  # counted jobs queued or running
        self._pending_lock = threading.Lock()

        self.busy_seconds = 0.0  # time inside the model (for worker idle time, E3)
        self.steps_done = 0
        self.t_start = time.perf_counter()

        self._stop = threading.Event()
        threading.Thread(target=self._compute_loop, daemon=True, name="compute").start()
        threading.Thread(target=self._evict_loop, daemon=True, name="evict").start()

    # ---- RPCs ------------------------------------------------------------

    def Heartbeat(self, request, context):
        return pb.HeartbeatReply(
            epoch=self.epoch,
            stage=self.stage_no,
            queue_len=self._pending,
            num_requests=len(self.caches),
            cache_bytes=self.caches.total_bytes(),
            busy_seconds=self.busy_seconds,
            steps_done=self.steps_done,
            uptime_seconds=time.perf_counter() - self.t_start,
        )

    def Step(self, req: pb.StepRequest, context) -> pb.StepReply:
        if req.epoch != self.epoch:
            return self._reply(req, pb.STALE_EPOCH, detail=f"message for epoch {req.epoch}")

        counted = req.kind != pb.RELEASE  # RELEASE is cheap and frees memory: never refuse it
        if counted:
            with self._pending_lock:
                if self._pending >= self.queue_cap:
                    return self._reply(req, pb.BUSY)
                self._pending += 1
        fut: futures.Future = futures.Future()
        self._jobs.put((self._handle, req, fut, counted))
        return fut.result()

    def _compute_loop(self) -> None:
        while True:
            fn, arg, fut, counted = self._jobs.get()
            if fn is None:
                return
            try:
                fut.set_result(fn(arg))
            except Exception as e:  # never let one bad request kill the worker
                log.exception("job failed")
                fut.set_result(self._reply(arg, pb.ERROR, detail=repr(e)) if arg is not None else None)
            finally:
                if counted:
                    with self._pending_lock:
                        self._pending -= 1

    # ---- step logic (runs on the compute thread only) --------------------

    def _handle(self, req: pb.StepRequest) -> pb.StepReply:
        rid, step = req.request_id, req.step

        if req.kind == pb.RELEASE:
            self._forget(rid)
            return self._reply(req, pb.OK)

        if req.kind == pb.REPLAY:
            # Rebuild from scratch, replacing whatever was there. Afterwards the
            # cache holds every position before `step`, so DECODE `step` is next.
            reply = self._run(req, self.caches.create(rid))
            self.expected_step[rid] = step
            self.last_reply.pop(rid, None)
            return reply

        expected = self.expected_step.get(rid)

        if req.kind == pb.PREFILL:
            if step != 0:
                return self._reply(req, pb.ERROR, detail="PREFILL must be step 0")
            if expected is None:
                reply = self._run(req, self.caches.create(rid))
                self.expected_step[rid] = 1
                self.last_reply[rid] = reply
                return reply
            return self._duplicate(req, expected)

        if req.kind == pb.DECODE:
            cache = self.caches.get(rid) if expected is not None else None
            if cache is None:
                self._forget(rid)
                return self._reply(req, pb.CACHE_MISS)
            if step == expected:
                reply = self._run(req, cache)
                self.expected_step[rid] = step + 1
                self.last_reply[rid] = reply
                return reply
            if step < expected:
                return self._duplicate(req, expected)
            return self._reply(req, pb.OUT_OF_ORDER, expected_step=expected)

        return self._reply(req, pb.ERROR, detail=f"unknown kind {req.kind}")

    def _duplicate(self, req: pb.StepRequest, expected: int) -> pb.StepReply:
        """step < expected: a retry of work already done. Return the stored result if we have it."""
        last = self.last_reply.get(req.request_id)
        if last is not None and last.step == req.step:
            return last
        return self._reply(req, pb.DUPLICATE, expected_step=expected)

    def _run(self, req: pb.StepRequest, cache) -> pb.StepReply:
        t0 = time.perf_counter()
        try:
            return self._compute_step(req, cache)
        finally:
            self.busy_seconds += time.perf_counter() - t0
            self.steps_done += 1

    def _compute_step(self, req: pb.StepRequest, cache) -> pb.StepReply:
        if self.stage_no == 1:
            if not req.token_ids:
                raise ValueError("stage 1 needs token_ids")
            h = self.model.forward(torch.tensor([list(req.token_ids)], dtype=torch.long), cache)
            return self._reply(req, pb.OK, activations=tensor_to_pb(h))
        if not req.activations.data:
            raise ValueError("stage 2 needs activations")
        logits = self.model.forward(pb_to_tensor(req.activations), cache)
        return self._reply(req, pb.OK, next_token=greedy(logits))

    # ---- helpers ---------------------------------------------------------

    def _reply(self, req: pb.StepRequest, status: int, **kw) -> pb.StepReply:
        return pb.StepReply(status=status, epoch=self.epoch, step=req.step, **kw)

    def _forget(self, rid: str) -> None:
        self.caches.release(rid)
        self.expected_step.pop(rid, None)
        self.last_reply.pop(rid, None)

    def _evict_loop(self) -> None:
        while not self._stop.wait(5.0):
            self._jobs.put((self._evict_idle, None, futures.Future(), False))

    def _evict_idle(self, _) -> None:
        for rid in self.caches.evict_idle():
            self.expected_step.pop(rid, None)
            self.last_reply.pop(rid, None)
            log.info("evicted idle request %s", rid)

    def stop(self) -> None:
        self._stop.set()
        self._jobs.put((None, None, None, False))


def serve(stage: int, port: int, epoch: int, queue_cap: int, idle_timeout_s: float, host: str = "0.0.0.0"):
    servicer = WorkerServicer(stage, epoch, queue_cap, idle_timeout_s)
    # Handler threads: up to queue_cap wait on queued steps; the extra threads keep
    # heartbeats and BUSY replies flowing while the queue is full.
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=queue_cap + 8), options=GRPC_OPTIONS)
    pb_grpc.add_WorkerServicer_to_server(servicer, server)
    bound = server.add_insecure_port(f"{host}:{port}")
    if bound == 0:
        raise RuntimeError(f"could not bind port {port}")
    server.start()
    return server, servicer, bound


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--epoch", type=int, default=0)
    ap.add_argument("--queue", type=int, default=8, help="input queue capacity (BUSY beyond this)")
    ap.add_argument("--threads", type=int, default=4, help="torch intra-op threads")
    ap.add_argument("--idle-timeout", type=float, default=120.0, help="seconds before an unused cache is evicted")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s stage{args.stage} e{args.epoch} %(message)s")
    torch.set_num_threads(args.threads)

    t0 = time.perf_counter()
    server, servicer, port = serve(args.stage, args.port, args.epoch, args.queue, args.idle_timeout, args.host)
    log.info("READY stage=%d port=%d epoch=%d (startup %.2fs)", args.stage, port, args.epoch, time.perf_counter() - t0)

    done = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    signal.signal(signal.SIGINT, lambda *_: done.set())
    done.wait()
    servicer.stop()
    server.stop(grace=1.0).wait()


if __name__ == "__main__":
    main()
