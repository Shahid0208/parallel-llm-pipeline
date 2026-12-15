"""Start, kill and restart worker processes (proposal §8: process control).

The coordinator uses this to restart a failed worker with epoch + 1 (§6.7).
Workers on a remote machine are reached by address instead and are not
restarted by this module.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import grpc

from pipeline.rpc import pipeline_pb2 as pb
from pipeline.rpc import pipeline_pb2_grpc as pb_grpc

ROOT = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_ready(address: str, timeout_s: float = 60.0) -> pb.HeartbeatReply:
    """Poll Heartbeat until the worker answers. Returns its first reply."""
    deadline = time.monotonic() + timeout_s
    with grpc.insecure_channel(address) as ch:
        stub = pb_grpc.WorkerStub(ch)
        while True:
            try:
                return stub.Heartbeat(pb.HeartbeatRequest(), timeout=1.0)
            except grpc.RpcError:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"worker at {address} not ready after {timeout_s}s")
                time.sleep(0.1)


class WorkerProcess:
    """One local worker process. `restart()` kills it and starts a new one with epoch + 1."""

    def __init__(self, stage: int, port: int | None = None, epoch: int = 0, queue: int = 8,
                 threads: int = 4, idle_timeout: float = 120.0, log_dir: Path | None = None,
                 max_batch: int = 1):
        self.stage = stage
        self.port = port or free_port()
        self.epoch = epoch
        self.queue = queue
        self.threads = threads
        self.idle_timeout = idle_timeout
        self.log_dir = log_dir
        self.max_batch = max_batch
        self.proc: subprocess.Popen | None = None

    @property
    def address(self) -> str:
        return f"127.0.0.1:{self.port}"

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    def start(self, wait: bool = True) -> "WorkerProcess":
        cmd = [sys.executable, "-m", "pipeline.worker", "--stage", str(self.stage), "--port", str(self.port),
               "--host", "127.0.0.1", "--epoch", str(self.epoch), "--queue", str(self.queue),
               "--threads", str(self.threads), "--idle-timeout", str(self.idle_timeout),
               "--max-batch", str(self.max_batch)]
        out = subprocess.DEVNULL
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            out = open(self.log_dir / f"worker{self.stage}_e{self.epoch}.log", "w")
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
        if wait:
            self.wait_ready()
        return self

    def wait_ready(self, timeout_s: float = 60.0) -> None:
        deadline = time.monotonic() + timeout_s
        while True:
            if self.proc and self.proc.poll() is not None:
                raise RuntimeError(f"worker {self.stage} exited with code {self.proc.returncode}")
            try:
                hb = wait_ready(self.address, timeout_s=1.0)
            except TimeoutError:
                if time.monotonic() > deadline:
                    raise
                continue
            if hb.epoch != self.epoch:
                raise RuntimeError(f"port {self.port} answered with epoch {hb.epoch}, expected {self.epoch}")
            return

    def kill(self) -> None:
        """Crash-stop: SIGKILL, no cleanup (what the failure tests do)."""
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGKILL)
            self.proc.wait()

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.kill()

    def restart(self, wait: bool = True) -> "WorkerProcess":
        """Kill the old process first (so it cannot keep the port or answer), then start epoch + 1."""
        self.kill()
        self.epoch += 1
        return self.start(wait=wait)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None
