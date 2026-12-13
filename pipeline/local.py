"""Run both stages in one process: the pipeline with no network in between.

Used to check the model split before gRPC is added (plan, Phase 1), and as the
building block the workers will call.
"""

from __future__ import annotations

import torch

from pipeline.model_split import Stage, greedy


class LocalPipeline:
    def __init__(self, s1: Stage | None = None, s2: Stage | None = None):
        self.s1 = s1 or Stage(1)
        self.s2 = s2 or Stage(2)

    def generate(self, prompt_ids: list[int], n_new: int, replay_at: int | None = None) -> list[int]:
        """Greedy generation of n_new tokens.

        replay_at=k simulates a crash after k generated tokens: both caches are
        thrown away and rebuilt by one prefill over prompt + the k tokens
        (proposal §6.7), then generation continues.
        """
        c1, c2 = self.s1.new_cache(), self.s2.new_cache()
        out: list[int] = []

        logits = self.s2.forward(self.s1.forward(torch.tensor([prompt_ids]), c1), c2)
        out.append(greedy(logits))

        while len(out) < n_new:
            if replay_at is not None and len(out) == replay_at:
                c1, c2 = self.s1.new_cache(), self.s2.new_cache()
                # Replay everything except the newest token, then feed that token as
                # a normal decode step, so the step we resume at looks the same as
                # without a crash. (Proposal: the REPLAY prefill covers prompt +
                # generated tokens; the next DECODE then continues.)
                replay_ids = prompt_ids + out[:-1]
                self.s2.forward(self.s1.forward(torch.tensor([replay_ids]), c1), c2)
            logits = self.s2.forward(self.s1.forward(torch.tensor([[out[-1]]]), c1), c2)
            out.append(greedy(logits))
        return out
