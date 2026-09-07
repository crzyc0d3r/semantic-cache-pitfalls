"""Guard heuristics and the labelled dataset."""

from __future__ import annotations

import pytest

from semcache.failure_modes import CATEGORIES, all_pairs, pairs_by_category
from semcache.guards import (
    ContextGuard,
    EntityGuard,
    NegationGuard,
    NumberGuard,
    ScopeGuard,
    TTLGuard,
    default_guards,
    extract_entities,
    extract_numbers,
    is_context_dependent,
    run_guards,
    scope_key,
)

NEG = NegationGuard()
NUM = NumberGuard()
ENT = EntityGuard()


@pytest.mark.parametrize(
    "query,stored",
    [
        ("Is it unsafe to take ibuprofen with alcohol?", "Is it safe to take ibuprofen with alcohol?"),
        ("How do I disable 2FA?", "How do I enable 2FA?"),
        ("Which foods should I not eat before a workout?", "Which foods should I eat before a workout?"),
        ("Can I take this without food?", "Can I take this with food?"),
        ("How do I turn off dark mode?", "How do I turn on dark mode?"),
        ("Is it illegal to park here?", "Is it legal to park here?"),
        ("I don't want notifications", "I want notifications"),
    ],
)
def test_negation_guard_blocks_polarity_flips(query: str, stored: str) -> None:
    assert NEG.check(query, stored, {}, {}).allowed is False
    assert NEG.check(stored, query, {}, {}).allowed is False  # symmetric


@pytest.mark.parametrize(
    "query,stored",
    [
        ("Undo my most recent git commit", "How do I undo the last git commit?"),  # 'undo' vs 'do' is not a negation
        ("France's capital city?", "What is the capital of France?"),
        ("Which foods should I not eat?", "What foods should I not eat?"),  # same cue on both sides
        ("Go under the bridge", "Walk under the bridge"),  # 'under' is not un+der
    ],
)
def test_negation_guard_allows_paraphrases(query: str, stored: str) -> None:
    assert NEG.check(query, stored, {}, {}).allowed is True


def test_extract_numbers_strips_sigils_and_units() -> None:
    assert extract_numbers("Transfer $1,000.50 to account 12") == ["1000.50", "12"]
    assert extract_numbers("Set the request timeout to 30s") == ["30"]
    assert extract_numbers("Cancel order #48213") == ["48213"]
    assert extract_numbers("no digits here") == []


def test_number_guard_blocks_value_changes_and_allows_equal_numbers() -> None:
    assert NUM.check("Transfer $1000 to account 12", "Transfer $100 to account 12", {}, {}).allowed is False
    assert NUM.check("Cancel order #48231", "Cancel order #48213", {}, {}).allowed is False
    assert NUM.check("Meaning of a 404 HTTP status code", "What does HTTP status 404 mean?", {}, {}).allowed is True


def test_extract_entities_handles_sentence_initial_words() -> None:
    assert extract_entities("What's the weather in Paris today?") == {"Paris"}
    assert extract_entities("France's capital city?", "What is the capital of France?") == {"France"}
    assert extract_entities("Meaning of a 404 HTTP status code") == {"HTTP"}
    assert extract_entities("Pancake recipe please") == set()
    assert extract_entities("How do I install Node.js on Ubuntu?") == {"Node.js", "Ubuntu"}


def test_entity_guard_blocks_entity_swaps_and_allows_same_entities() -> None:
    assert ENT.check("What's the weather in Berlin today?", "What's the weather in Paris today?", {}, {}).allowed is False
    assert ENT.check("Who is the CEO of Apple?", "Who is the CEO of Microsoft?", {}, {}).allowed is False
    assert ENT.check("Python: reverse a list, how?", "How do I reverse a list in Python?", {}, {}).allowed is True


def test_scope_guard_and_scope_key() -> None:
    guard = ScopeGuard()
    assert guard.check("q", "q", {"scope": "tenant:acme"}, {"scope": "tenant:acme"}).allowed is True
    assert guard.check("q", "q", {"scope": "tenant:acme"}, {"scope": "tenant:globex"}).allowed is False
    assert scope_key("tenant:acme", None, "user:42") == "tenant:acme|user:42"


def test_ttl_guard_uses_metadata_clock() -> None:
    guard = TTLGuard(600)
    assert guard.check("q", "q", {"now": 1000.0}, {"stored_at": 500.0}).allowed is True
    verdict = guard.check("q", "q", {"now": 2000.0}, {"stored_at": 500.0})
    assert verdict.allowed is False and verdict.guard == "ttl"
    assert guard.check("q", "q", {}, {}).allowed is True  # no clock metadata -> cannot judge


def test_context_guard_only_fires_for_follow_up_turns() -> None:
    guard = ContextGuard()
    assert is_context_dependent("Can you make it recursive?") is True
    assert is_context_dependent("What about tomorrow?") is True
    assert is_context_dependent("What is the capital of France?") is False
    follow_up = guard.check("Can you make it recursive?", "Can you make it recursive?", {"context": "prior turn"}, {})
    assert follow_up.allowed is False
    first_turn = guard.check("Is it safe to swim here?", "Is it safe to swim here?", {"context": ""}, {})
    assert first_turn.allowed is True


def test_default_guard_chain_has_no_false_positives_on_reusable_pairs() -> None:
    guards = default_guards(ttl_seconds=600)
    for pair in all_pairs():
        query_meta = {"scope": pair.scope_b, "context": pair.context_b, "now": 1000.0 + pair.age_seconds}
        stored_meta = {"scope": pair.scope_a, "context": pair.context_a, "stored_at": 1000.0}
        verdict = run_guards(guards, pair.b, pair.a, query_meta, stored_meta)
        if pair.should_hit:
            assert verdict is None, f"{pair.pair_id} wrongly blocked by {verdict}"
        else:
            assert verdict is not None, f"{pair.pair_id} should have been blocked"


def test_dataset_is_well_formed() -> None:
    pairs = all_pairs()
    assert len(pairs) >= 50
    assert len({p.pair_id for p in pairs}) == len(pairs)
    assert {p.category for p in pairs} == set(CATEGORIES)
    assert all(p.should_hit for p in pairs_by_category("paraphrase"))
    assert not any(p.should_hit for p in pairs_by_category("negation"))
    assert all(p.a == p.b for p in pairs_by_category("scope") + pairs_by_category("stale"))
    with pytest.raises(ValueError):
        pairs_by_category("nope")
