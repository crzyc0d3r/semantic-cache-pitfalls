"""A minimal embedding-similarity ("semantic") response cache.

The cache keeps one L2-normalised embedding per stored prompt in a NumPy
matrix. A lookup embeds the incoming prompt (**one embedding round trip, hit
or miss**), computes cosine similarity against every stored prompt with a
single matrix-vector product, and serves the most similar stored response if
its similarity clears ``threshold`` and no :mod:`semcache.guards` guard vetoes
it. Entries are evicted least-recently-used once ``max_size`` is reached.
"""

from __future__ import annotations

import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Hashable, Iterator, Mapping, Sequence

import numpy as np

from .embedders import Embedder
from .guards import Guard, Verdict, run_guards


@dataclass
class CacheEntry:
    """One stored prompt/response pair."""

    prompt: str
    response: str
    embedding: np.ndarray
    meta: dict[str, Any]
    stored_at: float


@dataclass
class LookupResult:
    """Result of :meth:`SemanticCache.lookup`.

    Supports tuple unpacking: ``hit, response, similarity = cache.lookup(p)``.

    Attributes:
        hit: Whether a stored response was served.
        response: The served response (``None`` on a miss).
        similarity: Cosine similarity of the best candidate (0.0 if cache empty).
        matched_prompt: Stored prompt that was served (or the nearest neighbour
            on a miss, for diagnostics).
        embedding: Embedding of the query. Pass it to :meth:`SemanticCache.store`
            to avoid paying a second embedding round trip.
        rejected: Guard verdicts that vetoed candidates above the threshold.
    """

    hit: bool
    response: str | None
    similarity: float
    matched_prompt: str | None
    embedding: np.ndarray
    rejected: list[Verdict] = field(default_factory=list)

    def __iter__(self) -> Iterator[Any]:
        yield self.hit
        yield self.response
        yield self.similarity


@dataclass
class CacheStats:
    """Per-cache accounting. ``embedding_calls`` is the number the bill is based on."""

    lookups: int = 0
    hits: int = 0
    misses: int = 0
    stores: int = 0
    evictions: int = 0
    embedding_calls: int = 0
    guard_rejections: Counter = field(default_factory=Counter)

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups else 0.0


class SemanticCache:
    """Nearest-neighbour response cache over prompt embeddings.

    Args:
        embedder: Anything with ``embed(list[str]) -> np.ndarray`` (see
            :mod:`semcache.embedders`). Vectors must be L2-normalised.
        threshold: Minimum cosine similarity for a hit. Published systems use
            anything from 0.75 to 0.97; there is no universally right value.
        max_size: LRU capacity.
        guards: Guards run on every candidate above the threshold.
        top_k: How many neighbours above the threshold to try before giving up
            (a guard may veto the nearest one while the second-nearest is fine).
        clock: Time source (injectable for TTL tests).
    """

    def __init__(
        self,
        embedder: Embedder,
        threshold: float = 0.9,
        max_size: int = 1000,
        guards: Sequence[Guard] = (),
        top_k: int = 5,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be within [0, 1]")
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        self.embedder = embedder
        self.threshold = threshold
        self.max_size = max_size
        self.guards = list(guards)
        self.top_k = top_k
        self.clock = clock
        self.stats = CacheStats()
        self._entries: "OrderedDict[Hashable, CacheEntry]" = OrderedDict()
        self._keys: list[Hashable] = []
        self._matrix: np.ndarray | None = None
        self._dirty = False

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        """Drop every entry (statistics are kept)."""
        self._entries.clear()
        self._keys = []
        self._matrix = None
        self._dirty = False

    def embed_one(self, prompt: str) -> np.ndarray:
        """Embed a single prompt, counting one embedding round trip."""
        self.stats.embedding_calls += 1
        return np.asarray(self.embedder.embed([prompt])[0], dtype=np.float32)

    def lookup(self, prompt: str, meta: Mapping[str, Any] | None = None) -> LookupResult:
        """Look ``prompt`` up. Always pays exactly one embedding round trip."""
        query_meta = dict(meta or {})
        query_meta.setdefault("now", self.clock())
        embedding = self.embed_one(prompt)
        self.stats.lookups += 1

        if not self._entries:
            self.stats.misses += 1
            return LookupResult(False, None, 0.0, None, embedding)

        sims = self._similarities(embedding)
        order = np.argsort(-sims)
        best_sim = float(sims[order[0]])
        best_prompt = self._entries[self._keys[order[0]]].prompt
        rejected: list[Verdict] = []

        for idx in order[: self.top_k]:
            sim = float(sims[idx])
            if sim < self.threshold:
                break
            key = self._keys[idx]
            entry = self._entries[key]
            stored_meta = {**entry.meta, "stored_at": entry.stored_at}
            verdict = run_guards(self.guards, prompt, entry.prompt, query_meta, stored_meta)
            if verdict is not None:
                rejected.append(verdict)
                self.stats.guard_rejections[verdict.guard] += 1
                continue
            self._entries.move_to_end(key)  # LRU touch
            self.stats.hits += 1
            return LookupResult(True, entry.response, sim, entry.prompt, embedding, rejected)

        self.stats.misses += 1
        return LookupResult(False, None, best_sim, best_prompt, embedding, rejected)

    def store(
        self,
        prompt: str,
        response: str,
        meta: Mapping[str, Any] | None = None,
        embedding: np.ndarray | None = None,
    ) -> None:
        """Store ``response`` for ``prompt``.

        Pass the ``embedding`` returned by :meth:`lookup` to reuse it; otherwise
        one more embedding round trip is paid here.
        """
        vector = embedding if embedding is not None else self.embed_one(prompt)
        entry_meta = dict(meta or {})
        key = self._key(prompt, entry_meta)
        if key in self._entries:
            del self._entries[key]
        self._entries[key] = CacheEntry(prompt, response, np.asarray(vector, dtype=np.float32), entry_meta, self.clock())
        self.stats.stores += 1
        while len(self._entries) > self.max_size:
            self._entries.popitem(last=False)
            self.stats.evictions += 1
        self._dirty = True

    def entries(self) -> list[CacheEntry]:
        """Stored entries, least-recently-used first."""
        return list(self._entries.values())

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    @staticmethod
    def _key(prompt: str, meta: Mapping[str, Any]) -> Hashable:
        return (meta.get("scope"), prompt)

    def _similarities(self, query: np.ndarray) -> np.ndarray:
        if self._dirty or self._matrix is None:
            self._keys = list(self._entries.keys())
            self._matrix = np.vstack([self._entries[k].embedding for k in self._keys])
            self._dirty = False
        return self._matrix @ query
