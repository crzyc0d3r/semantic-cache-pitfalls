"""Cache semantics: hits, misses, LRU, accounting, guards integration."""

from __future__ import annotations

import numpy as np
import pytest

from semcache.cache import SemanticCache
from semcache.embedders import HashingEmbedder
from semcache.guards import NumberGuard, ScopeGuard, TTLGuard


@pytest.fixture()
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


def test_exact_repeat_hits_with_similarity_one(embedder: HashingEmbedder) -> None:
    cache = SemanticCache(embedder, threshold=0.9)
    cache.store("How do I center a div in CSS?", "Use flexbox.")
    hit, response, similarity = cache.lookup("How do I center a div in CSS?")
    assert hit is True
    assert response == "Use flexbox."
    assert similarity == pytest.approx(1.0, abs=1e-5)


def test_unrelated_prompt_misses(embedder: HashingEmbedder) -> None:
    cache = SemanticCache(embedder, threshold=0.9)
    cache.store("How do I center a div in CSS?", "Use flexbox.")
    result = cache.lookup("What is the boiling point of water?")
    assert result.hit is False
    assert result.response is None
    assert result.similarity < 0.9
    assert result.matched_prompt == "How do I center a div in CSS?"  # nearest neighbour is still reported


def test_empty_cache_misses_but_still_pays_an_embedding_call(embedder: HashingEmbedder) -> None:
    cache = SemanticCache(embedder, threshold=0.9)
    result = cache.lookup("anything")
    assert result.hit is False
    assert result.similarity == 0.0
    assert cache.stats.embedding_calls == 1
    assert cache.stats.lookups == 1 and cache.stats.misses == 1


def test_every_lookup_pays_one_embedding_round_trip(embedder: HashingEmbedder) -> None:
    cache = SemanticCache(embedder, threshold=0.9)
    cache.store("p1", "r1")  # 1 call
    cache.lookup("p1")  # hit  -> 1 call
    cache.lookup("zzz")  # miss -> 1 call
    cache.lookup("p1")  # hit  -> 1 call
    assert cache.stats.embedding_calls == 4
    assert cache.stats.hits == 2 and cache.stats.misses == 1


def test_store_with_precomputed_embedding_does_not_pay_again(embedder: HashingEmbedder) -> None:
    cache = SemanticCache(embedder, threshold=0.9)
    result = cache.lookup("new prompt")
    cache.store("new prompt", "answer", embedding=result.embedding)
    assert cache.stats.embedding_calls == 1
    assert cache.lookup("new prompt").hit is True


def test_threshold_controls_hits(embedder: HashingEmbedder) -> None:
    loose = SemanticCache(embedder, threshold=0.5)
    strict = SemanticCache(embedder, threshold=0.99)
    for cache in (loose, strict):
        cache.store("Is it safe to take ibuprofen with alcohol?", "stored")
    assert loose.lookup("Is it unsafe to take ibuprofen with alcohol?").hit is True
    assert strict.lookup("Is it unsafe to take ibuprofen with alcohol?").hit is False


def test_lru_eviction_drops_least_recently_used(embedder: HashingEmbedder) -> None:
    cache = SemanticCache(embedder, threshold=0.99, max_size=2)
    cache.store("alpha prompt", "a")
    cache.store("beta prompt", "b")
    assert cache.lookup("alpha prompt").hit  # touch alpha -> beta is now LRU
    cache.store("gamma prompt", "c")
    assert len(cache) == 2
    assert cache.stats.evictions == 1
    assert cache.lookup("beta prompt").hit is False
    assert cache.lookup("alpha prompt").hit is True
    assert cache.lookup("gamma prompt").hit is True


def test_restoring_same_prompt_overwrites(embedder: HashingEmbedder) -> None:
    cache = SemanticCache(embedder, threshold=0.99)
    cache.store("p", "old")
    cache.store("p", "new")
    assert len(cache) == 1
    assert cache.lookup("p").response == "new"


def test_scope_guard_partitions_tenants(embedder: HashingEmbedder) -> None:
    cache = SemanticCache(embedder, threshold=0.99, guards=[ScopeGuard()])
    cache.store("Show me my last five orders.", "acme orders", meta={"scope": "tenant:acme"})
    other = cache.lookup("Show me my last five orders.", meta={"scope": "tenant:globex"})
    assert other.hit is False
    assert other.rejected and other.rejected[0].guard == "scope"
    assert cache.stats.guard_rejections["scope"] == 1
    same = cache.lookup("Show me my last five orders.", meta={"scope": "tenant:acme"})
    assert same.hit is True and same.response == "acme orders"


def test_ttl_guard_expires_entries(embedder: HashingEmbedder) -> None:
    now = [1000.0]
    cache = SemanticCache(embedder, threshold=0.99, guards=[TTLGuard(60)], clock=lambda: now[0])
    cache.store("What is the price of Bitcoin?", "$1")
    now[0] += 30
    assert cache.lookup("What is the price of Bitcoin?").hit is True
    now[0] += 60
    stale = cache.lookup("What is the price of Bitcoin?")
    assert stale.hit is False
    assert stale.rejected[0].guard == "ttl"


def test_guard_veto_falls_through_to_next_candidate(embedder: HashingEmbedder) -> None:
    cache = SemanticCache(embedder, threshold=0.5, guards=[NumberGuard()])
    cache.store("Transfer $100 to account 12", "moved 100")
    cache.store("Transfer $1000 to account 12", "moved 1000")
    result = cache.lookup("Transfer $1000 to account 12")
    assert result.hit is True
    assert result.response == "moved 1000"


def test_rejects_invalid_configuration(embedder: HashingEmbedder) -> None:
    with pytest.raises(ValueError):
        SemanticCache(embedder, threshold=1.5)
    with pytest.raises(ValueError):
        SemanticCache(embedder, max_size=0)


def test_lookup_result_unpacks_to_three_values(embedder: HashingEmbedder) -> None:
    cache = SemanticCache(embedder, threshold=0.9)
    cache.store("p", "r")
    hit, response, similarity = cache.lookup("p")
    assert (hit, response) == (True, "r")
    assert isinstance(similarity, float)


def test_clear_keeps_stats(embedder: HashingEmbedder) -> None:
    cache = SemanticCache(embedder, threshold=0.9)
    cache.store("p", "r")
    cache.lookup("p")
    cache.clear()
    assert len(cache) == 0
    assert cache.stats.hits == 1
    assert cache.lookup("p").hit is False


def test_embeddings_are_unit_vectors(embedder: HashingEmbedder) -> None:
    vectors = embedder.embed(["hello world", "another prompt"])
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
