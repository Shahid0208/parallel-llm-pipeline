from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline.supervisor import WorkerProcess

ROOT = Path(__file__).resolve().parent.parent
REF_PATH = ROOT / "data" / "reference.json"


@pytest.fixture(scope="session")
def reference():
    if not REF_PATH.exists():
        pytest.skip("data/reference.json missing: run `python -m scripts.reference`")
    return json.loads(REF_PATH.read_text())["records"]


@pytest.fixture(scope="module")
def workers():
    """Worker A and Worker B as real OS processes on free local ports."""
    a = WorkerProcess(1, log_dir=ROOT / "logs").start(wait=False)
    b = WorkerProcess(2, log_dir=ROOT / "logs").start(wait=False)
    try:
        a.wait_ready()
        b.wait_ready()
        yield a, b
    finally:
        a.stop()
        b.stop()


def explain_mismatch(rec, got):
    i = next((i for i, (x, y) in enumerate(zip(rec["output_ids"], got)) if x != y), min(len(got), len(rec["output_ids"])))
    exp = rec["output_ids"][i] if i < len(rec["output_ids"]) else None
    act = got[i] if i < len(got) else None
    margin = rec["top2_margins"][i] if i < len(rec["top2_margins"]) else float("nan")
    return (f"prompt {rec['prompt']!r}: first mismatch at token {i} (expected {exp}, got {act}); "
            f"reference top-2 logit gap there = {margin:.4g}")
