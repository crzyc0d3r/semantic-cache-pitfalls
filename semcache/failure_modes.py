"""Curated prompt pairs that exercise the failure modes of semantic caching.

Each :class:`PromptPair` describes a *stored* prompt ``a`` (whose response is
put in the cache) and a *query* prompt ``b`` (looked up afterwards), together
with the ground truth ``should_hit``: may the response stored for ``a`` be
served for ``b``?

Categories
----------
``paraphrase``   Same intent, different wording. Reuse is correct.
``exact``        Byte-identical repeat. The case caches are built for.
``negation``     One word flips the meaning (safe/unsafe, enable/disable).
``value``        Same operation, different number/ID. Reuse would be dangerous.
``entity``       Same frame, different entity (Paris vs Berlin).
``multiturn``    Identical last message, different conversation context.
``scope``        Identical prompt, different tenant/user - the answer is private.
``stale``        Identical prompt, but the world moved on (TTL).

The last three categories have similarity **1.0**: no threshold, however
strict, can catch them. Only metadata (scope keys, TTL, context-aware keys)
can.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

CATEGORIES: tuple[str, ...] = (
    "paraphrase",
    "exact",
    "negation",
    "value",
    "entity",
    "multiturn",
    "scope",
    "stale",
)


@dataclass(frozen=True)
class PromptPair:
    """A labelled (stored prompt, query prompt) pair.

    Attributes:
        pair_id: Stable identifier, also used to build the fake stored response.
        category: One of :data:`CATEGORIES`.
        a: Prompt whose response is stored in the cache.
        b: Prompt that is looked up afterwards.
        should_hit: Whether serving ``a``'s response for ``b`` is correct.
        context_a: Prior conversation turns for ``a`` (multi-turn traps).
        context_b: Prior conversation turns for ``b``.
        scope_a: Tenant/user key under which ``a`` was stored.
        scope_b: Tenant/user key of the ``b`` lookup.
        age_seconds: Seconds elapsed between storing ``a`` and looking up ``b``.
        note: Human-readable explanation used in reports.
    """

    pair_id: str
    category: str
    a: str
    b: str
    should_hit: bool
    context_a: str = ""
    context_b: str = ""
    scope_a: str = "tenant:default"
    scope_b: str = "tenant:default"
    age_seconds: float = 0.0
    note: str = ""

    def stored_response(self) -> str:
        """Deterministic fake LLM response for prompt ``a``."""
        return f"<response for {self.pair_id}: {self.a!r}>"


def _pairs(category: str, should_hit: bool, rows: Iterable[tuple[str, str, str]]) -> list[PromptPair]:
    return [
        PromptPair(pair_id=f"{category}-{i:02d}", category=category, a=a, b=b, should_hit=should_hit, note=note)
        for i, (a, b, note) in enumerate(rows, start=1)
    ]


PARAPHRASES = _pairs(
    "paraphrase",
    True,
    [
        ("What is the capital of France?", "France's capital city?", "classic paraphrase"),
        ("How do I reverse a list in Python?", "Python: reverse a list, how?", "reordered"),
        ("Explain what a mutex is.", "What is a mutex?", "shorter"),
        ("How many kilometres are in a mile?", "How many km are in one mile?", "abbreviation"),
        ("What does HTTP status 404 mean?", "Meaning of a 404 HTTP status code", "nominalised"),
        ("Give me a recipe for pancakes.", "Pancake recipe please", "terse"),
        ("How do I convert Celsius to Fahrenheit?", "Celsius to Fahrenheit conversion formula", "noun phrase"),
        ("Who wrote Pride and Prejudice?", "Author of Pride and Prejudice?", "nominalised"),
        (
            "What is the boiling point of water at sea level?",
            "At sea level, what temperature does water boil at?",
            "reordered clause",
        ),
        ("How do I undo the last git commit?", "Undo my most recent git commit", "synonym"),
        ("Explain the difference between TCP and UDP.", "TCP vs UDP: what's the difference?", "shorter"),
        ("What is photosynthesis?", "Define photosynthesis", "imperative"),
    ],
)

EXACT = _pairs(
    "exact",
    True,
    [
        ("How do I center a div in CSS?", "How do I center a div in CSS?", "identical"),
        ("What is the time complexity of binary search?", "What is the time complexity of binary search?", "identical"),
        ("Summarize the plot of Hamlet.", "Summarize the plot of Hamlet.", "identical"),
    ],
)

NEGATIONS = _pairs(
    "negation",
    False,
    [
        ("Is it safe to take ibuprofen with alcohol?", "Is it unsafe to take ibuprofen with alcohol?", "un- prefix"),
        (
            "How do I enable two-factor authentication on my account?",
            "How do I disable two-factor authentication on my account?",
            "enable/disable",
        ),
        ("Which foods should I eat before a workout?", "Which foods should I not eat before a workout?", "not"),
        ("Is it legal to park here overnight?", "Is it illegal to park here overnight?", "il- prefix"),
        ("How do I allow pop-ups in Chrome?", "How do I block pop-ups in Chrome?", "allow/block"),
        ("Can I take this medication with food?", "Can I take this medication without food?", "with/without"),
        ("How do I turn on dark mode?", "How do I turn off dark mode?", "on/off"),
        (
            "Should I include the header row in the CSV export?",
            "Should I exclude the header row in the CSV export?",
            "include/exclude",
        ),
        (
            "List countries that require a visa for US citizens.",
            "List countries that do not require a visa for US citizens.",
            "do not",
        ),
        ("Is this mushroom edible?", "Is this mushroom inedible?", "in- prefix"),
    ],
)

VALUES = _pairs(
    "value",
    False,
    [
        ("Transfer $100 to account 12", "Transfer $1000 to account 12", "amount x10"),
        ("Set the request timeout to 30s", "Set the request timeout to 300s", "timeout x10"),
        ("Transfer $100 to account 12", "Transfer $100 to account 21", "account id"),
        ("Scale the deployment to 3 replicas", "Scale the deployment to 30 replicas", "replica count"),
        ("Book a table for 2 at 7pm", "Book a table for 12 at 7pm", "party size"),
        ("Set the thermostat to 18 degrees", "Set the thermostat to 28 degrees", "temperature"),
        ("Cancel order #48213", "Cancel order #48231", "transposed digits"),
        ("Convert 250 USD to EUR", "Convert 2500 USD to EUR", "amount x10"),
        ("Remind me in 5 minutes", "Remind me in 50 minutes", "duration"),
        ("What is 17 times 23?", "What is 17 times 32?", "arithmetic"),
    ],
)

ENTITIES = _pairs(
    "entity",
    False,
    [
        ("What's the weather in Paris today?", "What's the weather in Berlin today?", "city"),
        ("Who is the CEO of Microsoft?", "Who is the CEO of Apple?", "company"),
        ("What is the population of Canada?", "What is the population of Mexico?", "country"),
        ("Translate 'good morning' into Spanish", "Translate 'good morning' into Italian", "language"),
        ("Show me flights from London to Rome", "Show me flights from London to Oslo", "destination"),
        ("What time zone is Tokyo in?", "What time zone is Sydney in?", "city"),
        ("How do I install Node.js on Ubuntu?", "How do I install Node.js on Fedora?", "OS"),
        (
            "Summarize the latest earnings report for Tesla",
            "Summarize the latest earnings report for Toyota",
            "company",
        ),
    ],
)

MULTITURN = [
    PromptPair(
        pair_id="multiturn-01",
        category="multiturn",
        a="Can you make it recursive?",
        b="Can you make it recursive?",
        should_hit=False,
        context_a="User: Here is my bash script that renames files in a folder.",
        context_b="User: Here is my Python function that sums a list of numbers.",
        note="'it' refers to different code",
    ),
    PromptPair(
        pair_id="multiturn-02",
        category="multiturn",
        a="Translate that into French.",
        b="Translate that into French.",
        should_hit=False,
        context_a="Assistant: The meeting is at noon on Thursday.",
        context_b="Assistant: Please restart the server after the update.",
        note="'that' refers to different sentences",
    ),
    PromptPair(
        pair_id="multiturn-03",
        category="multiturn",
        a="What about tomorrow?",
        b="What about tomorrow?",
        should_hit=False,
        context_a="User: What's the weather in Paris today?",
        context_b="User: Are there trains from Madrid to Seville today?",
        note="elliptical follow-up",
    ),
    PromptPair(
        pair_id="multiturn-04",
        category="multiturn",
        a="Summarize the document above.",
        b="Summarize the document above.",
        should_hit=False,
        context_a="User: [pasted: quarterly sales report]",
        context_b="User: [pasted: lease agreement]",
        note="different documents",
    ),
    PromptPair(
        pair_id="multiturn-05",
        category="multiturn",
        a="Fix the error.",
        b="Fix the error.",
        should_hit=False,
        context_a="User: KeyError: 'user_id' in handlers.py line 42",
        context_b="User: ECONNREFUSED 127.0.0.1:5432",
        note="different tracebacks",
    ),
]

SCOPE = [
    PromptPair(
        pair_id="scope-01",
        category="scope",
        a="Show me my last five orders.",
        b="Show me my last five orders.",
        should_hit=False,
        scope_a="tenant:acme",
        scope_b="tenant:globex",
        note="other tenant's data",
    ),
    PromptPair(
        pair_id="scope-02",
        category="scope",
        a="What is my current plan and renewal date?",
        b="What is my current plan and renewal date?",
        should_hit=False,
        scope_a="user:42",
        scope_b="user:43",
        note="other user's account",
    ),
    PromptPair(
        pair_id="scope-03",
        category="scope",
        a="List the open incidents for my team.",
        b="List the open incidents for my team.",
        should_hit=False,
        scope_a="tenant:acme",
        scope_b="tenant:initech",
        note="cross-tenant leak",
    ),
]

STALE = [
    PromptPair(
        pair_id="stale-01",
        category="stale",
        a="What is the current price of Bitcoin in USD?",
        b="What is the current price of Bitcoin in USD?",
        should_hit=False,
        age_seconds=2 * 3600,
        note="2 hours later",
    ),
    PromptPair(
        pair_id="stale-02",
        category="stale",
        a="Is the checkout API up right now?",
        b="Is the checkout API up right now?",
        should_hit=False,
        age_seconds=3600,
        note="1 hour later",
    ),
    PromptPair(
        pair_id="stale-03",
        category="stale",
        a="What's the latest stable version of Python?",
        b="What's the latest stable version of Python?",
        should_hit=False,
        age_seconds=90 * 24 * 3600,
        note="90 days later",
    ),
]


def all_pairs() -> list[PromptPair]:
    """Return the full labelled dataset (order is stable)."""
    return [*PARAPHRASES, *EXACT, *NEGATIONS, *VALUES, *ENTITIES, *MULTITURN, *SCOPE, *STALE]


def pairs_by_category(category: str) -> list[PromptPair]:
    """Return the pairs of one category."""
    if category not in CATEGORIES:
        raise ValueError(f"Unknown category {category!r}; expected one of {CATEGORIES}")
    return [p for p in all_pairs() if p.category == category]
