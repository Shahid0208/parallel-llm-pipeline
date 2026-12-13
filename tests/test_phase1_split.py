"""Phase 1: the model split is correct before any networking is added.

Run:  .venv/bin/pytest -q tests/test_phase1_split.py
Needs data/reference.json (run `python -m scripts.reference` first).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from pipeline.kv_cache import CacheStore
from pipeline.local import LocalPipeline
from pipeline.model_split import Stage, greedy, load_weights

REF_PATH = Path(__file__).resolve().parent.parent / "data" / "reference.json"


@pytest.fixture(scope="session")
def reference():
    if not REF_PATH.exists():
        pytest.skip("data/reference.json missing: run `python -m scripts.reference`")
    return json.loads(REF_PATH.read_text())["records"]


@pytest.fixture(scope="session")
def pipe():
    return LocalPipeline()


def _explain_mismatch(rec, got):
    i = next(i for i, (a, b) in enumerate(zip(rec["output_ids"], got)) if a != b)
    return (
        f"prompt {rec['prompt']!r}: first mismatch at token {i} "
        f"(expected {rec['output_ids'][i]}, got {got[i]}); "
        f"reference top-2 logit gap there = {rec['top2_margins'][i]:.4g}"
    )


def test_stage_weights_are_split():
    w1, w2 = load_weights(1), load_weights(2)
    blocks1 = {int(k.split(".")[1]) for k in w1 if k.startswith("h.")}
    blocks2 = {int(k.split(".")[1]) for k in w2 if k.startswith("h.")}
    assert blocks1 == set(range(0, 6))
    assert blocks2 == set(range(6, 12))
    assert "wpe.weight" in w1 and "wpe.weight" not in w2
    assert "ln_f.weight" in w2 and "ln_f.weight" not in w1


def test_split_matches_reference(reference, pipe):
    """Test 2 (in-process): two stages give exactly the reference tokens."""
    for rec in reference:
        got = pipe.generate(rec["prompt_ids"], len(rec["output_ids"]))
        assert got == rec["output_ids"], _explain_mismatch(rec, got)


@pytest.mark.parametrize("replay_at", [1, 25, 49])
def test_replay_matches_reference(reference, pipe, replay_at):
    """Recovery by replay (§6.7): drop both caches after k tokens, rebuild by prefill, continue."""
    for rec in reference:
        got = pipe.generate(rec["prompt_ids"], len(rec["output_ids"]), replay_at=replay_at)
        assert got == rec["output_ids"], _explain_mismatch(rec, got)


def test_interleaved_requests_do_not_mix(reference, pipe):
    """Several requests stepped round-robin on the same stages, each with its own cache."""
    recs = reference[:5]
    store1, store2 = CacheStore(6), CacheStore(6)
    outs = {}
    for r, rec in enumerate(recs):
        rid = f"req-{r}"
        logits = pipe.s2.forward(
            pipe.s1.forward(torch.tensor([rec["prompt_ids"]]), store1.create(rid)), store2.create(rid)
        )
        outs[rid] = [greedy(logits)]
    n_new = len(recs[0]["output_ids"])
    for _ in range(n_new - 1):
        for r in range(len(recs)):
            rid = f"req-{r}"
            h = pipe.s1.forward(torch.tensor([[outs[rid][-1]]]), store1.get(rid))
            outs[rid].append(greedy(pipe.s2.forward(h, store2.get(rid))))
    for r, rec in enumerate(recs):
        assert outs[f"req-{r}"] == rec["output_ids"], _explain_mismatch(rec, outs[f"req-{r}"])
    for r in range(len(recs)):
        assert store1.release(f"req-{r}") and store2.release(f"req-{r}")
    assert len(store1) == 0 and len(store2) == 0


def test_activation_size():
    """Stage 1 sends 768 float32 values per token: 3072 bytes per decode step."""
    s1 = Stage(1)
    h = s1.forward(torch.tensor([[464, 2068, 7586]]), s1.new_cache())
    assert h.shape == (1, 3, 768) and h.dtype == torch.float32
    assert len(h.numpy().tobytes()) == 3 * 768 * 4


def test_cache_store_idle_eviction():
    store = CacheStore(6, idle_timeout_s=0.0)
    store.create("a")
    assert store.evict_idle() == ["a"]
    assert store.get("a") is None


def test_context_limit():
    s1 = Stage(1)
    with pytest.raises(ValueError):
        s1.forward(torch.zeros((1, 1025), dtype=torch.long), s1.new_cache())
