"""Evaluation harness: threshold sweep, wrong-answer rate and cost model.

Protocol
--------
1. *Cold phase*: every pair's stored prompt ``a`` is looked up (miss) and its
   response stored, reusing the lookup embedding. This is what populating a
   cache costs in production: one embedding round trip per request.
2. *Warm phase*: every pair's query prompt ``b`` is looked up under its own
   scope/context/age. Each warm lookup pays one embedding round trip too.

For each warm lookup we record whether the cache hit, whether the hit was
*correct* (the stored response applies to the query) and whether it was a
**wrong answer served with a 200** (hit, but the response does not apply).
Hit rate alone cannot distinguish the last two.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Iterable, Sequence

from .cache import SemanticCache
from .embedders import Embedder
from .failure_modes import CATEGORIES, PromptPair, all_pairs
from .guards import Guard, default_guards

DEFAULT_THRESHOLDS: tuple[float, ...] = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.97, 0.99)


@dataclass(frozen=True)
class CostModel:
    """Placeholder prices used to turn counts into dollars.

    All numbers are configurable from the CLI; the defaults are in the range
    of public list prices for a mid-size chat model and a small embedding
    model as of 2025, but they are *illustrative only*.
    """

    llm_input_tokens: int = 400
    llm_output_tokens: int = 300
    llm_input_price_per_m: float = 2.50
    llm_output_price_per_m: float = 10.00
    embed_tokens: int = 25
    embed_price_per_m: float = 0.02
    embed_latency_ms: float = 40.0
    wrong_answer_cost: float = 1.00

    @property
    def llm_call_cost(self) -> float:
        return (
            self.llm_input_tokens * self.llm_input_price_per_m + self.llm_output_tokens * self.llm_output_price_per_m
        ) / 1e6

    @property
    def embed_call_cost(self) -> float:
        return self.embed_tokens * self.embed_price_per_m / 1e6


class FakeClock:
    """Deterministic clock so TTL behaviour is reproducible."""

    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


@dataclass
class PairOutcome:
    """What happened when a pair's query prompt was looked up."""

    pair_id: str
    category: str
    should_hit: bool
    hit: bool
    correct: bool
    wrong_answer: bool
    missed_reuse: bool
    similarity: float
    matched_prompt: str | None
    rejected_by: list[str]


@dataclass
class CategoryStat:
    pairs: int = 0
    hits: int = 0
    correct: int = 0
    wrong: int = 0
    missed: int = 0


@dataclass
class SweepRow:
    """Aggregated metrics for one threshold."""

    threshold: float
    guards_on: bool
    warm_lookups: int
    hits: int
    correct_hits: int
    wrong_answers: int
    missed_reuse: int
    embedding_calls: int
    llm_calls_saved: int
    llm_dollars_saved: float
    embed_dollars: float
    net_dollars: float
    risk_adjusted_dollars: float
    embed_latency_s: float
    by_category: dict[str, CategoryStat] = field(default_factory=dict)

    @property
    def hit_rate(self) -> float:
        return self.hits / self.warm_lookups if self.warm_lookups else 0.0

    @property
    def precision(self) -> float:
        return self.correct_hits / self.hits if self.hits else 0.0

    @property
    def wrong_rate(self) -> float:
        return self.wrong_answers / self.warm_lookups if self.warm_lookups else 0.0

    @property
    def missed_rate(self) -> float:
        return self.missed_reuse / self.warm_lookups if self.warm_lookups else 0.0


# --------------------------------------------------------------------------- #
# Running the protocol
# --------------------------------------------------------------------------- #


def run_pairs(
    pairs: Sequence[PromptPair],
    embedder: Embedder,
    threshold: float,
    guards: Sequence[Guard] = (),
) -> tuple[list[PairOutcome], SemanticCache]:
    """Run the cold/warm protocol once and return per-pair outcomes and the cache."""
    clock = FakeClock()
    cache = SemanticCache(embedder, threshold=threshold, max_size=10_000, guards=guards, clock=clock)
    t0 = clock.now

    for pair in pairs:  # cold phase: every request misses and pays an embedding call
        clock.now = t0
        meta = {"scope": pair.scope_a, "context": pair.context_a}
        result = cache.lookup(pair.a, meta)
        cache.store(pair.a, pair.stored_response(), meta, embedding=result.embedding)

    outcomes: list[PairOutcome] = []
    for pair in pairs:  # warm phase
        clock.now = t0 + pair.age_seconds
        meta = {"scope": pair.scope_b, "context": pair.context_b}
        result = cache.lookup(pair.b, meta)
        correct = bool(result.hit and pair.should_hit and result.matched_prompt == pair.a)
        outcomes.append(
            PairOutcome(
                pair_id=pair.pair_id,
                category=pair.category,
                should_hit=pair.should_hit,
                hit=result.hit,
                correct=correct,
                wrong_answer=bool(result.hit and not correct),
                missed_reuse=bool(pair.should_hit and not result.hit),
                similarity=round(result.similarity, 4),
                matched_prompt=result.matched_prompt,
                rejected_by=[v.guard for v in result.rejected],
            )
        )
    return outcomes, cache


def summarise(outcomes: Iterable[PairOutcome], cache: SemanticCache, threshold: float, guards_on: bool, cost: CostModel) -> SweepRow:
    """Aggregate outcomes into a :class:`SweepRow`."""
    outcomes = list(outcomes)
    by_category = {c: CategoryStat() for c in CATEGORIES}
    for o in outcomes:
        stat = by_category[o.category]
        stat.pairs += 1
        stat.hits += o.hit
        stat.correct += o.correct
        stat.wrong += o.wrong_answer
        stat.missed += o.missed_reuse
    hits = sum(o.hit for o in outcomes)
    correct = sum(o.correct for o in outcomes)
    wrong = sum(o.wrong_answer for o in outcomes)
    missed = sum(o.missed_reuse for o in outcomes)
    embed_calls = cache.stats.embedding_calls
    llm_saved = hits * cost.llm_call_cost
    embed_cost = embed_calls * cost.embed_call_cost
    net = llm_saved - embed_cost
    return SweepRow(
        threshold=threshold,
        guards_on=guards_on,
        warm_lookups=len(outcomes),
        hits=hits,
        correct_hits=correct,
        wrong_answers=wrong,
        missed_reuse=missed,
        embedding_calls=embed_calls,
        llm_calls_saved=hits,
        llm_dollars_saved=llm_saved,
        embed_dollars=embed_cost,
        net_dollars=net,
        risk_adjusted_dollars=net - wrong * cost.wrong_answer_cost,
        embed_latency_s=embed_calls * cost.embed_latency_ms / 1000.0,
        by_category={c: s for c, s in by_category.items() if s.pairs},
    )


def sweep(
    embedder: Embedder,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    guards_on: bool = False,
    pairs: Sequence[PromptPair] | None = None,
    cost: CostModel | None = None,
    ttl_seconds: float = 600.0,
) -> list[SweepRow]:
    """Evaluate every threshold with guards on or off."""
    pairs = list(pairs) if pairs is not None else all_pairs()
    cost = cost or CostModel()
    guards = default_guards(ttl_seconds) if guards_on else []
    rows = []
    for threshold in thresholds:
        outcomes, cache = run_pairs(pairs, embedder, threshold, guards)
        rows.append(summarise(outcomes, cache, threshold, guards_on, cost))
    return rows


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def _fmt_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    widths = [len(h) for h in headers]
    text_rows = [[str(c) for c in r] for r in rows]
    for r in text_rows:
        widths = [max(w, len(c)) for w, c in zip(widths, r)]
    line = "  ".join(h.rjust(w) for h, w in zip(headers, widths))
    sep = "  ".join("-" * w for w in widths)
    body = "\n".join("  ".join(c.rjust(w) for c, w in zip(r, widths)) for r in text_rows)
    return f"{line}\n{sep}\n{body}"


def format_sweep(rows: Sequence[SweepRow]) -> str:
    """Render a sweep as a fixed-width table."""
    headers = ["thr", "hits", "hit%", "prec%", "WRONG%", "missed%", "emb calls", "$LLM saved", "$embed", "$net", "$risk-adj"]
    body = [
        [
            f"{r.threshold:.2f}",
            f"{r.hits}/{r.warm_lookups}",
            f"{100 * r.hit_rate:5.1f}",
            f"{100 * r.precision:5.1f}",
            f"{100 * r.wrong_rate:5.1f}",
            f"{100 * r.missed_rate:5.1f}",
            str(r.embedding_calls),
            f"{r.llm_dollars_saved:.4f}",
            f"{r.embed_dollars:.6f}",
            f"{r.net_dollars:.4f}",
            f"{r.risk_adjusted_dollars:+.2f}",
        ]
        for r in rows
    ]
    return _fmt_table(headers, body)


def format_categories(row_off: SweepRow, row_on: SweepRow) -> str:
    """Per-category hits / wrong answers, guards off vs on, at one threshold."""
    headers = ["category", "pairs", "should hit", "hits (off)", "wrong (off)", "hits (on)", "wrong (on)"]
    body = []
    for cat in CATEGORIES:
        off, on = row_off.by_category.get(cat), row_on.by_category.get(cat)
        if not off or not on:
            continue
        should = "yes" if cat in ("paraphrase", "exact") else "no"
        body.append([cat, off.pairs, should, off.hits, off.wrong, on.hits, on.wrong])
    return _fmt_table(headers, body)


def similarity_ladder(embedder: Embedder, pairs: Sequence[PromptPair] | None = None) -> str:
    """List pairs sorted by similarity to show that no threshold separates the labels."""
    pairs = list(pairs) if pairs is not None else all_pairs()
    va = embedder.embed([p.a for p in pairs])
    vb = embedder.embed([p.b for p in pairs])
    sims = (va * vb).sum(axis=1)
    lines = []
    for sim, pair in sorted(zip(sims, pairs), key=lambda x: -x[0]):
        marker = "ok to reuse " if pair.should_hit else "WRONG if hit"
        lines.append(f"{sim:.3f}  {marker}  {pair.category:10s}  {pair.a[:38]!r:41s} -> {pair.b[:38]!r}")
    return "\n".join(lines)


def recommend(rows_off: Sequence[SweepRow], rows_on: Sequence[SweepRow], max_wrong_rate: float = 0.0) -> str:
    """Explain why the hit-rate-maximising threshold is the wrong pick."""
    best_hit = max(rows_off, key=lambda r: (r.hit_rate, -r.threshold))
    strictest = max(rows_off, key=lambda r: r.threshold)
    lines = [
        f"* Max hit rate (guards off) is {100 * best_hit.hit_rate:.1f}% at threshold {best_hit.threshold:.2f} - "
        f"but {best_hit.wrong_answers} of its {best_hit.hits} hits are wrong answers served with a 200 "
        f"(precision {100 * best_hit.precision:.1f}%).",
        f"* Even at {strictest.threshold:.2f} the guard-less cache serves {strictest.wrong_answers} wrong answers: "
        "scope, staleness and multi-turn traps have similarity 1.0, so no threshold can catch them.",
    ]
    safe_off = [r for r in rows_off if r.wrong_rate <= max_wrong_rate]
    safe_on = [r for r in rows_on if r.wrong_rate <= max_wrong_rate]
    if safe_off:
        pick = max(safe_off, key=lambda r: r.net_dollars)
        lines.append(f"* Without guards, threshold {pick.threshold:.2f} meets the wrong-answer budget.")
    else:
        lines.append(f"* No threshold in the sweep meets a wrong-answer budget of {100 * max_wrong_rate:.0f}% without guards.")
    if safe_on:
        pick = max(safe_on, key=lambda r: (r.net_dollars, -r.threshold))
        lines.append(
            f"* With guards on, threshold {pick.threshold:.2f} meets the budget with hit rate "
            f"{100 * pick.hit_rate:.1f}% and precision {100 * pick.precision:.1f}%. Recommend: guards + {pick.threshold:.2f}, "
            "and track precision / wrong-answer rate, not hit rate."
        )
    else:
        lines.append("* Guards reduce but do not eliminate wrong answers here; add an LLM verifier for borderline hits.")
    first = rows_off[0]
    lines.append(
        f"* Every request paid an embedding round trip: {first.embedding_calls} embedding calls for "
        f"{first.warm_lookups} warm lookups (plus the cold fills) at every threshold - "
        f"about {first.embed_latency_s:.1f}s of added latency in total, hit or miss."
    )
    return "\n".join(lines)


def rows_to_json(rows: Sequence[SweepRow]) -> str:
    """Serialise sweep rows (including derived rates) to JSON."""
    payload = []
    for r in rows:
        d = asdict(r)
        d.update(hit_rate=r.hit_rate, precision=r.precision, wrong_rate=r.wrong_rate, missed_rate=r.missed_rate)
        payload.append(d)
    return json.dumps(payload, indent=2)
