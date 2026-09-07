"""Cheap, deterministic guards that veto a semantic-cache hit.

A guard looks at the *query* prompt, the *stored* prompt and their metadata
and returns a :class:`Verdict`. The cache runs its guards on every candidate
neighbour above the similarity threshold and only serves the first candidate
that passes all of them. None of these guards call a model; they are string
heuristics that catch the failure modes a cosine similarity is blind to:

* :class:`NegationGuard`  - ``safe`` / ``unsafe``, ``enable`` / ``disable``, ``not``
* :class:`NumberGuard`    - ``$100`` / ``$1000``, ``#48213`` / ``#48231``
* :class:`EntityGuard`    - ``Paris`` / ``Berlin``, ``Microsoft`` / ``Apple``
* :class:`ScopeGuard`     - tenant / user keys must match
* :class:`TTLGuard`       - stored answers expire
* :class:`ContextGuard`   - follow-up turns ("make *it* recursive") are not
  cacheable by their last message alone

They are intentionally simple. A production system would add an LLM-based
"is this the same question?" verifier for borderline similarities, but that
re-introduces a model call on the hot path - which is the trade-off this
project wants to make visible.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

Meta = Mapping[str, Any]


@dataclass(frozen=True)
class Verdict:
    """Outcome of one guard check."""

    allowed: bool
    guard: str
    reason: str = ""

    @classmethod
    def ok(cls, guard: str) -> "Verdict":
        return cls(True, guard, "")

    @classmethod
    def block(cls, guard: str, reason: str) -> "Verdict":
        return cls(False, guard, reason)


class Guard(ABC):
    """Base class for hit-veto guards."""

    name: str = "guard"

    @abstractmethod
    def check(self, query: str, stored: str, query_meta: Meta, stored_meta: Meta) -> Verdict:
        """Return ``Verdict(allowed=False, ...)`` to veto serving ``stored`` for ``query``."""


# --------------------------------------------------------------------------- #
# Tokenisation helpers
# --------------------------------------------------------------------------- #

_WORD_RE = re.compile(r"[a-z]+(?:'t)?")

NEGATION_CUES = frozenset({"not", "no", "never", "without", "n't", "cannot", "none", "neither", "nor", "except", "unless"})

# (x, y) pairs where swapping x for y flips the meaning of an instruction.
ANTONYMS: tuple[tuple[str, str], ...] = (
    ("enable", "disable"),
    ("allow", "block"),
    ("allow", "deny"),
    ("with", "without"),
    ("on", "off"),
    ("include", "exclude"),
    ("start", "stop"),
    ("open", "close"),
    ("add", "remove"),
    ("increase", "decrease"),
    ("before", "after"),
    ("max", "min"),
    ("maximum", "minimum"),
    ("upgrade", "downgrade"),
    ("encrypt", "decrypt"),
    ("true", "false"),
    ("always", "never"),
    ("more", "less"),
    ("above", "below"),
    ("ascending", "descending"),
    ("import", "export"),
    ("accept", "reject"),
    ("show", "hide"),
    ("buy", "sell"),
    ("credit", "debit"),
    ("deposit", "withdraw"),
    ("safe", "dangerous"),
    ("edible", "poisonous"),
    ("legal", "illegal"),
)

NEGATING_PREFIXES: tuple[str, ...] = ("un", "in", "il", "im", "ir", "dis", "non")


def words(text: str) -> list[str]:
    """Lower-case word tokens; ``don't`` becomes ``do`` + ``n't``."""
    tokens: list[str] = []
    for tok in _WORD_RE.findall(text.lower()):
        if tok.endswith("n't") and len(tok) > 3:
            tokens.extend([tok[:-3], "n't"])
        else:
            tokens.append(tok)
    return tokens


def negated_stems(own: Iterable[str], vocabulary: set[str]) -> set[str]:
    """Words like ``unsafe`` whose stem (``safe``) occurs in ``vocabulary``.

    Requiring the stem to appear in either prompt avoids false alarms on
    ordinary words that merely start with ``un``/``in`` (``under``, ``into``).
    """
    found: set[str] = set()
    for word in own:
        for prefix in NEGATING_PREFIXES:
            stem = word[len(prefix) :]
            if word.startswith(prefix) and len(stem) >= 3 and stem in vocabulary:
                found.add(stem)
    return found


class NegationGuard(Guard):
    """Veto when one prompt negates or inverts the other."""

    name = "negation"

    def check(self, query: str, stored: str, query_meta: Meta, stored_meta: Meta) -> Verdict:
        q_words, s_words = words(query), words(stored)
        q_set, s_set = set(q_words), set(s_words)
        vocabulary = q_set | s_set

        q_cues = {w for w in q_set if w in NEGATION_CUES}
        s_cues = {w for w in s_set if w in NEGATION_CUES}
        if q_cues != s_cues:
            return Verdict.block(self.name, f"negation cue mismatch: {sorted(q_cues ^ s_cues)}")

        q_neg, s_neg = negated_stems(q_set, vocabulary), negated_stems(s_set, vocabulary)
        if q_neg != s_neg:
            return Verdict.block(self.name, f"negating prefix on: {sorted(q_neg ^ s_neg)}")

        for x, y in ANTONYMS:
            crossed = (x in q_set and y in s_set and x not in s_set and y not in q_set) or (
                y in q_set and x in s_set and y not in s_set and x not in q_set
            )
            if crossed:
                return Verdict.block(self.name, f"antonym pair: {x}/{y}")
        return Verdict.ok(self.name)


# --------------------------------------------------------------------------- #
# Numbers and entities
# --------------------------------------------------------------------------- #

_NUMBER_RE = re.compile(r"(?<![a-z])[$#€£]?\d[\d,]*(?:\.\d+)?(?![a-z]*\d)", re.IGNORECASE)


def extract_numbers(text: str) -> list[str]:
    """Numeric literals, with currency/ID sigils stripped (``$100`` -> ``100``)."""
    found = []
    for match in _NUMBER_RE.findall(text):
        cleaned = match.lstrip("$#€£").replace(",", "")
        if cleaned:
            found.append(cleaned)
    return sorted(found)


class NumberGuard(Guard):
    """Veto when the two prompts do not contain exactly the same numbers."""

    name = "number"

    def check(self, query: str, stored: str, query_meta: Meta, stored_meta: Meta) -> Verdict:
        q_nums, s_nums = extract_numbers(query), extract_numbers(stored)
        if q_nums != s_nums:
            return Verdict.block(self.name, f"numbers differ: {q_nums} vs {s_nums}")
        return Verdict.ok(self.name)


_CAP_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9.+#-]*")
_TRAILING_PUNCT = ".,;:!?)'\""


def _candidate_tokens(text: str) -> list[tuple[str, bool]]:
    """``(token, is_sentence_initial)`` for every alphabetic token."""
    out: list[tuple[str, bool]] = []
    initial = True
    for raw in re.findall(r"\S+", text):
        token = raw.strip("(\"'").rstrip(_TRAILING_PUNCT)
        if token.endswith("'s"):
            token = token[:-2]
        if token and _CAP_TOKEN_RE.fullmatch(token):
            out.append((token, initial))
        initial = raw.endswith((".", "?", "!", ":"))
    return out


def extract_entities(text: str, other: str = "") -> set[str]:
    """Capitalised tokens that look like proper nouns / product names.

    Sentence-initial words are only counted when they are all-caps acronyms
    (``HTTP``) or appear as an entity elsewhere in ``text`` or in ``other``.
    """
    own = _candidate_tokens(text)
    non_initial = {t for t, initial in own if not initial and t[0].isupper() and len(t) > 1}
    other_entities = {t for t, initial in _candidate_tokens(other) if not initial and t[0].isupper() and len(t) > 1}
    entities: set[str] = set()
    for token, initial in own:
        if len(token) < 2 or not token[0].isupper():
            continue
        if not initial or token.isupper() or token in non_initial or token in other_entities:
            entities.add(token)
    return entities


class EntityGuard(Guard):
    """Veto when the prompts mention different capitalised entities."""

    name = "entity"

    def check(self, query: str, stored: str, query_meta: Meta, stored_meta: Meta) -> Verdict:
        q_ents, s_ents = extract_entities(query, stored), extract_entities(stored, query)
        if q_ents != s_ents:
            return Verdict.block(self.name, f"entities differ: {sorted(q_ents)} vs {sorted(s_ents)}")
        return Verdict.ok(self.name)


# --------------------------------------------------------------------------- #
# Metadata guards: scope, TTL, conversation context
# --------------------------------------------------------------------------- #


def scope_key(*parts: str | None) -> str:
    """Build a namespaced scope key, e.g. ``scope_key("tenant:acme", "user:42")``."""
    return "|".join(p for p in parts if p)


class ScopeGuard(Guard):
    """Veto unless the ``scope`` metadata (tenant / user / locale) matches."""

    name = "scope"

    def check(self, query: str, stored: str, query_meta: Meta, stored_meta: Meta) -> Verdict:
        q_scope, s_scope = query_meta.get("scope"), stored_meta.get("scope")
        if q_scope != s_scope:
            return Verdict.block(self.name, f"scope {q_scope!r} != {s_scope!r}")
        return Verdict.ok(self.name)


class TTLGuard(Guard):
    """Veto entries older than ``ttl_seconds`` (uses ``stored_at`` and ``now`` metadata)."""

    name = "ttl"

    def __init__(self, ttl_seconds: float) -> None:
        self.ttl_seconds = float(ttl_seconds)

    def check(self, query: str, stored: str, query_meta: Meta, stored_meta: Meta) -> Verdict:
        stored_at = stored_meta.get("stored_at")
        now = query_meta.get("now")
        if stored_at is None or now is None:
            return Verdict.ok(self.name)
        age = float(now) - float(stored_at)
        if age > self.ttl_seconds:
            return Verdict.block(self.name, f"entry is {age:.0f}s old > ttl {self.ttl_seconds:.0f}s")
        return Verdict.ok(self.name)


_ANAPHORA_RE = re.compile(
    r"\b(it|its|that|this|these|those|them|above|below|previous|earlier|again|same|"
    r"what about|how about|the (error|document|code|file|function|script|list|table))\b",
    re.IGNORECASE,
)


def is_context_dependent(prompt: str) -> bool:
    """Heuristic: does ``prompt`` refer to something outside itself?"""
    return _ANAPHORA_RE.search(prompt) is not None


class ContextGuard(Guard):
    """Veto follow-up turns whose meaning depends on earlier conversation.

    Applies only when the query (or the stored entry) actually *has* prior
    context (``context`` metadata). First-turn prompts containing "it" or
    "this" are left alone.
    """

    name = "context"

    def check(self, query: str, stored: str, query_meta: Meta, stored_meta: Meta) -> Verdict:
        if query_meta.get("context") and is_context_dependent(query):
            return Verdict.block(self.name, "query is a context-dependent follow-up")
        if stored_meta.get("context") and is_context_dependent(stored):
            return Verdict.block(self.name, "stored prompt was a context-dependent follow-up")
        return Verdict.ok(self.name)


def default_guards(ttl_seconds: float = 600.0) -> list[Guard]:
    """The full guard chain used by the demo (order = cheapest first)."""
    return [ScopeGuard(), TTLGuard(ttl_seconds), ContextGuard(), NumberGuard(), EntityGuard(), NegationGuard()]


def run_guards(
    guards: Sequence[Guard], query: str, stored: str, query_meta: Meta, stored_meta: Meta
) -> Verdict | None:
    """Return the first blocking verdict, or ``None`` if every guard allows the hit."""
    for guard in guards:
        verdict = guard.check(query, stored, query_meta, stored_meta)
        if not verdict.allowed:
            return verdict
    return None
