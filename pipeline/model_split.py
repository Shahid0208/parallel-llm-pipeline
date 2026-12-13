"""GPT-2 small split into two pipeline stages.

Stage 1 (Worker A): token + position embeddings, transformer blocks 0-5.
                    Output: hidden states, shape (1, T, 768), float32.
Stage 2 (Worker B): transformer blocks 6-11, final layer norm, LM head.
                    Output: logits for the last position, shape (vocab,).

The weights come from Hugging Face's GPT-2 checkpoint, but the forward pass and
the KV cache are implemented here. That keeps us independent of the
`transformers` cache API (risk #1 in the proposal) and lets each stage load only
its own half of the weights.

A stage is stateless with respect to requests: the caller passes in a request's
LayerCache and gets it back extended. Per-request bookkeeping lives in
kv_cache.py.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from pipeline.kv_cache import LayerCache

MODEL_ID = "gpt2"
N_LAYER = 12
N_HEAD = 12
D_MODEL = 768
N_CTX = 1024
LN_EPS = 1e-5
SPLIT_AT = 6  # blocks [0, SPLIT_AT) on stage 1, [SPLIT_AT, 12) on stage 2

STAGE_LAYERS = {1: range(0, SPLIT_AT), 2: range(SPLIT_AT, N_LAYER)}


def _gelu_new(x: torch.Tensor) -> torch.Tensor:
    # GPT-2's tanh approximation of GELU (same formula as transformers' gelu_new).
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


def load_weights(stage: int) -> dict[str, torch.Tensor]:
    """Load only the tensors this stage needs from the safetensors checkpoint."""
    path = hf_hub_download(MODEL_ID, "model.safetensors")
    layers = STAGE_LAYERS[stage]
    wanted_prefixes = tuple(f"h.{i}." for i in layers)
    # Stage 1 needs the embeddings; stage 2 needs ln_f and wte (the LM head is
    # tied to the token embedding matrix in GPT-2).
    extra = {"wte.weight", "wpe.weight"} if stage == 1 else {"wte.weight", "ln_f.weight", "ln_f.bias"}
    out = {}
    with safe_open(path, framework="pt") as f:
        for key in f.keys():
            if key.endswith(".attn.bias"):  # causal-mask buffer, not a weight
                continue
            if key.startswith(wanted_prefixes) or key in extra:
                out[key] = f.get_tensor(key).to(torch.float32)
    return out


class Stage:
    """One pipeline stage. Call `forward` once per PREFILL / DECODE / REPLAY."""

    def __init__(self, stage: int, weights: dict[str, torch.Tensor] | None = None):
        if stage not in STAGE_LAYERS:
            raise ValueError(f"stage must be 1 or 2, got {stage}")
        self.stage = stage
        self.layers = list(STAGE_LAYERS[stage])
        self.w = weights if weights is not None else load_weights(stage)

    # ---- building blocks -------------------------------------------------

    def _ln(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        return F.layer_norm(x, (D_MODEL,), self.w[f"{prefix}.weight"], self.w[f"{prefix}.bias"], LN_EPS)

    def _linear(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        # GPT-2 uses Conv1D: weight is (in, out), so y = x @ W + b.
        return torch.addmm(self.w[f"{prefix}.bias"], x.view(-1, x.size(-1)), self.w[f"{prefix}.weight"]).view(
            *x.shape[:-1], -1
        )

    def _block(self, i: int, x: torch.Tensor, cache: LayerCache, local_idx: int) -> torch.Tensor:
        p = f"h.{i}"
        b, t, _ = x.shape
        hd = D_MODEL // N_HEAD

        # --- attention ---
        h = self._ln(x, f"{p}.ln_1")
        qkv = self._linear(h, f"{p}.attn.c_attn")
        q, k, v = qkv.split(D_MODEL, dim=-1)
        q = q.view(b, t, N_HEAD, hd).transpose(1, 2)
        k = k.view(b, t, N_HEAD, hd).transpose(1, 2)
        v = v.view(b, t, N_HEAD, hd).transpose(1, 2)
        k, v = cache.append(local_idx, k, v)
        # Prefill/replay (t > 1 on an empty cache): causal mask over the new tokens.
        # Decode (t == 1): the single query may attend to every cached position.
        past_len = k.size(2) - t
        if t > 1 and past_len > 0:
            raise ValueError("multi-token input on a non-empty cache is not supported")
        a = F.scaled_dot_product_attention(q, k, v, is_causal=(t > 1))
        a = a.transpose(1, 2).contiguous().view(b, t, D_MODEL)
        x = x + self._linear(a, f"{p}.attn.c_proj")

        # --- MLP ---
        h = self._ln(x, f"{p}.ln_2")
        h = _gelu_new(self._linear(h, f"{p}.mlp.c_fc"))
        x = x + self._linear(h, f"{p}.mlp.c_proj")
        return x

    # ---- public API ------------------------------------------------------

    @torch.inference_mode()
    def forward(self, inp: torch.Tensor, cache: LayerCache) -> torch.Tensor:
        """Run this stage.

        Stage 1: `inp` is token IDs, shape (1, T), int64. Returns hidden states (1, T, 768).
        Stage 2: `inp` is hidden states (1, T, 768). Returns last-position logits (vocab,).

        `cache` is extended in place by T positions.
        """
        if self.stage == 1:
            start = cache.length
            t = inp.size(1)
            if start + t > N_CTX:
                raise ValueError(f"sequence length {start + t} exceeds context {N_CTX}")
            pos = torch.arange(start, start + t, dtype=torch.long).unsqueeze(0)
            x = F.embedding(inp, self.w["wte.weight"]) + F.embedding(pos, self.w["wpe.weight"])
        else:
            x = inp

        for local_idx, i in enumerate(self.layers):
            x = self._block(i, x, cache, local_idx)

        if self.stage == 1:
            return x
        x = self._ln(x[:, -1:, :], "ln_f")
        return (x @ self.w["wte.weight"].T)[0, -1]

    def new_cache(self) -> LayerCache:
        return LayerCache(len(self.layers))


def greedy(logits: torch.Tensor) -> int:
    return int(torch.argmax(logits).item())
