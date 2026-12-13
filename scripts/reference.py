"""Test 1: single-process ground truth.

Runs unmodified Hugging Face GPT-2 with greedy decoding and its own KV cache,
and saves the token IDs to data/reference.json. Also records the gap between
the top-2 logits at each step: a small gap is a near-tie, where tiny
floating-point differences could legitimately change the greedy choice.

Usage:  .venv/bin/python -m scripts.reference
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import transformers
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from pipeline.prompts import NUM_NEW_TOKENS, PROMPTS

OUT = Path(__file__).resolve().parent.parent / "data" / "reference.json"


@torch.inference_mode()
def generate_reference(model, ids: list[int], n_new: int) -> tuple[list[int], list[float]]:
    out, margins = [], []
    res = model(torch.tensor([ids]), use_cache=True)
    past = res.past_key_values
    for _ in range(n_new):
        logits = res.logits[0, -1]
        top2 = torch.topk(logits, 2).values
        margins.append(float(top2[0] - top2[1]))
        tok = int(torch.argmax(logits))
        out.append(tok)
        res = model(torch.tensor([[tok]]), past_key_values=past, use_cache=True)
        past = res.past_key_values
    return out, margins


def main() -> None:
    torch.manual_seed(0)
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2", dtype=torch.float32).eval()

    records = []
    t0 = time.perf_counter()
    for p in PROMPTS:
        ids = tok.encode(p)
        out, margins = generate_reference(model, ids, NUM_NEW_TOKENS)
        records.append({"prompt": p, "prompt_ids": ids, "output_ids": out, "top2_margins": margins})
        print(f"{p!r} -> {tok.decode(out)[:70]!r}")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "model": "gpt2",
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "num_new_tokens": NUM_NEW_TOKENS,
                "records": records,
            },
            indent=1,
        )
    )
    print(f"\nSaved {len(records)} references to {OUT} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
