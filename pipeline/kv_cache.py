"""KV-cache handling. All cache logic lives in this one module (proposal §6.3, risk #1).

LayerCache  - keys/values for ONE request across this stage's layers.
CacheStore  - kv_cache[request_id] -> LayerCache, plus idle-timeout eviction.
"""

from __future__ import annotations

import threading
import time

import torch


class LayerCache:
    """Cached keys and values for one request, for each layer of one stage.

    Tensors have shape (1, n_head, seq_len, head_dim).
    """

    def __init__(self, n_layers: int):
        self.k: list[torch.Tensor | None] = [None] * n_layers
        self.v: list[torch.Tensor | None] = [None] * n_layers

    @property
    def length(self) -> int:
        return 0 if self.k[0] is None else self.k[0].size(2)

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.k[layer] is not None:
            k = torch.cat([self.k[layer], k], dim=2)
            v = torch.cat([self.v[layer], v], dim=2)
        self.k[layer], self.v[layer] = k, v
        return k, v

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v if t is not None)


class CacheStore:
    """Per-request caches for one worker. Thread-safe. Two requests never share an entry."""

    def __init__(self, n_layers: int, idle_timeout_s: float = 60.0):
        self.n_layers = n_layers
        self.idle_timeout_s = idle_timeout_s
        self._entries: dict[str, LayerCache] = {}
        self._last_used: dict[str, float] = {}
        self._lock = threading.Lock()

    def create(self, request_id: str) -> LayerCache:
        """New empty cache for request_id. Replaces any existing entry (used by PREFILL and REPLAY)."""
        with self._lock:
            c = LayerCache(self.n_layers)
            self._entries[request_id] = c
            self._last_used[request_id] = time.monotonic()
            return c

    def get(self, request_id: str) -> LayerCache | None:
        with self._lock:
            c = self._entries.get(request_id)
            if c is not None:
                self._last_used[request_id] = time.monotonic()
            return c

    def release(self, request_id: str) -> bool:
        with self._lock:
            self._last_used.pop(request_id, None)
            return self._entries.pop(request_id, None) is not None

    def evict_idle(self) -> list[str]:
        """Drop entries unused for longer than idle_timeout_s. Returns the evicted IDs."""
        now = time.monotonic()
        with self._lock:
            dead = [rid for rid, t in self._last_used.items() if now - t > self.idle_timeout_s]
            for rid in dead:
                self._entries.pop(rid, None)
                self._last_used.pop(rid, None)
            return dead

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def total_bytes(self) -> int:
        with self._lock:
            return sum(c.nbytes() for c in self._entries.values())
