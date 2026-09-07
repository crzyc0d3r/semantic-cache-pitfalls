"""Command-line interface: ``python -m semcache {demo,evaluate,ladder,pairs}``."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from .cache import SemanticCache
from .embedders import Embedder, make_embedder
from .evaluate import (
    DEFAULT_THRESHOLDS,
    CostModel,
    format_categories,
    format_sweep,
    recommend,
    rows_to_json,
    similarity_ladder,
    sweep,
)
from .failure_modes import all_pairs
from .guards import NumberGuard


def _parse_thresholds(text: str) -> list[float]:
    values = [float(x) for x in text.split(",") if x.strip()]
    for v in values:
        if not 0.0 <= v <= 1.0:
            raise argparse.ArgumentTypeError("thresholds must be within [0, 1]")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="semcache", description="Semantic cache failure-mode evaluation.")
    parser.add_argument("--embedder", default="hashing", choices=["hashing", "minilm", "openai"], help="Embedder to use.")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Run the full offline demonstration.")
    demo.add_argument("--thresholds", type=_parse_thresholds, default=list(DEFAULT_THRESHOLDS))

    ev = sub.add_parser("evaluate", help="Threshold sweep with guards on, off or both.")
    ev.add_argument("--thresholds", type=_parse_thresholds, default=list(DEFAULT_THRESHOLDS))
    ev.add_argument("--guards", choices=["on", "off", "both"], default="both")
    ev.add_argument("--ttl", type=float, default=600.0, help="TTL guard in seconds (guards on).")
    ev.add_argument("--wrong-answer-cost", type=float, default=1.0, help="Assumed $ cost of one wrong answer.")
    ev.add_argument("--llm-input-tokens", type=int, default=400)
    ev.add_argument("--llm-output-tokens", type=int, default=300)
    ev.add_argument("--json", metavar="PATH", help="Also write the rows as JSON to PATH.")

    sub.add_parser("ladder", help="Print every pair sorted by similarity.")
    sub.add_parser("pairs", help="List the labelled dataset.")
    return parser


def cmd_pairs() -> None:
    for pair in all_pairs():
        flag = "HIT OK " if pair.should_hit else "NO HIT "
        print(f"{pair.pair_id:14s} {flag} {pair.a!r} -> {pair.b!r}   [{pair.note}]")


def cmd_ladder(embedder: Embedder) -> None:
    print("Pairs sorted by cosine similarity (stored prompt -> query prompt):\n")
    print(similarity_ladder(embedder))


def cmd_evaluate(embedder: Embedder, args: argparse.Namespace) -> None:
    cost = CostModel(
        llm_input_tokens=args.llm_input_tokens,
        llm_output_tokens=args.llm_output_tokens,
        wrong_answer_cost=args.wrong_answer_cost,
    )
    all_rows = []
    modes = ["off", "on"] if args.guards == "both" else [args.guards]
    for mode in modes:
        rows = sweep(embedder, args.thresholds, guards_on=(mode == "on"), cost=cost, ttl_seconds=args.ttl)
        print(f"\n== Threshold sweep, guards {mode.upper()} (embedder={embedder.name}) ==")
        print(format_sweep(rows))
        all_rows.extend(rows)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            fh.write(rows_to_json(all_rows))
        print(f"\nWrote {args.json}")


def _served_with_a_200(embedder: Embedder) -> None:
    """Concrete illustration of a wrong answer that looks like a success."""
    print("\n== A wrong answer, served with a 200 ==")
    cache = SemanticCache(embedder, threshold=0.75)
    cache.store("Transfer $100 to account 12", "Done - moved $100 to account 12.")
    hit, response, sim = cache.lookup("Transfer $1000 to account 12")
    print(f"  no guards : lookup('Transfer $1000 to account 12') -> hit={hit} sim={sim:.3f} response={response!r}")
    guarded = SemanticCache(embedder, threshold=0.75, guards=[NumberGuard()])
    guarded.store("Transfer $100 to account 12", "Done - moved $100 to account 12.")
    result = guarded.lookup("Transfer $1000 to account 12")
    reason = result.rejected[0].reason if result.rejected else "-"
    print(f"  NumberGuard: hit={result.hit} sim={result.similarity:.3f} rejected because: {reason}")
    print(
        f"  embedding round trips paid: {cache.stats.embedding_calls} (1 store + 1 lookup) "
        f"and {guarded.stats.embedding_calls} - a miss is not free."
    )


def cmd_demo(embedder: Embedder, thresholds: Sequence[float]) -> None:
    print("=" * 78)
    print(f"Semantic cache pitfalls - offline demo (embedder={embedder.name}, {len(all_pairs())} labelled pairs)")
    print("=" * 78)
    cmd_ladder(embedder)
    cost = CostModel()
    rows_off = sweep(embedder, thresholds, guards_on=False, cost=cost)
    rows_on = sweep(embedder, thresholds, guards_on=True, cost=cost)
    print("\n== Threshold sweep, guards OFF ==")
    print(format_sweep(rows_off))
    print("\n== Threshold sweep, guards ON (scope, TTL=600s, context, number, entity, negation) ==")
    print(format_sweep(rows_on))
    mid = min(range(len(thresholds)), key=lambda i: abs(thresholds[i] - 0.85))
    print(f"\n== Per-category breakdown at threshold {thresholds[mid]:.2f} ==")
    print(format_categories(rows_off[mid], rows_on[mid]))
    print("\n== Recommendation ==")
    print(recommend(rows_off, rows_on))
    _served_with_a_200(embedder)
    print(
        f"\nCost model: LLM call ~${cost.llm_call_cost:.4f} ({cost.llm_input_tokens} in / {cost.llm_output_tokens} out tokens), "
        f"embedding call ~${cost.embed_call_cost:.7f} ({cost.embed_tokens} tokens), "
        f"wrong answer penalty ${cost.wrong_answer_cost:.2f} (all illustrative, see README)."
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "pairs":
        cmd_pairs()
        return 0
    try:
        embedder = make_embedder(args.embedder)
    except (ImportError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.command == "ladder":
        cmd_ladder(embedder)
    elif args.command == "evaluate":
        cmd_evaluate(embedder, args)
    elif args.command == "demo":
        cmd_demo(embedder, args.thresholds)
    return 0
