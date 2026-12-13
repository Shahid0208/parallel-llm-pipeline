"""Command-line client: sends a prompt, prints tokens as they arrive.

    python -m pipeline.client "The history of distributed computing began" -n 50
"""

from __future__ import annotations

import argparse
import sys
import time

import grpc
from transformers import GPT2TokenizerFast

from pipeline.rpc import pipeline_pb2 as pb
from pipeline.rpc import pipeline_pb2_grpc as pb_grpc


def stream(address: str, prompt_ids: list[int], n: int, timeout: float | None = None):
    with grpc.insecure_channel(address) as ch:
        stub = pb_grpc.CoordinatorStub(ch)
        yield from stub.Generate(pb.GenerateRequest(prompt_ids=prompt_ids, max_new_tokens=n), timeout=timeout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("-n", "--max-new-tokens", type=int, default=50)
    ap.add_argument("--coordinator", default="127.0.0.1:50050")
    args = ap.parse_args()

    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    ids = tok.encode(args.prompt)
    print(args.prompt, end="", flush=True)
    t0 = time.perf_counter()
    out = []
    try:
        for ev in stream(args.coordinator, ids, args.max_new_tokens):
            out.append(ev.token_id)
            print(tok.decode([ev.token_id]), end="", flush=True)
    except grpc.RpcError as e:
        print(f"\n[error] {e.code().name}: {e.details()}", file=sys.stderr)
        sys.exit(1)
    dt = time.perf_counter() - t0
    print(f"\n\n[{len(out)} tokens in {dt:.2f}s, {len(out) / dt:.1f} tok/s]", file=sys.stderr)


if __name__ == "__main__":
    main()
