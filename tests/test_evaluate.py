"""Evaluation harness: sweep invariants and CLI smoke tests."""

from __future__ import annotations

import json

import pytest

from semcache.cli import main
from semcache.embedders import HashingEmbedder
from semcache.evaluate import CostModel, format_sweep, recommend, sweep
from semcache.failure_modes import all_pairs


@pytest.fixture(scope="module")
def sweeps() -> tuple[list, list]:
    embedder = HashingEmbedder()
    thresholds = [0.70, 0.85, 0.99]
    return sweep(embedder, thresholds, guards_on=False), sweep(embedder, thresholds, guards_on=True)


def test_sweep_has_one_row_per_threshold(sweeps: tuple[list, list]) -> None:
    off, on = sweeps
    assert [r.threshold for r in off] == [0.70, 0.85, 0.99]
    assert all(r.warm_lookups == len(all_pairs()) for r in off + on)


def test_every_request_pays_an_embedding_call(sweeps: tuple[list, list]) -> None:
    off, _ = sweeps
    n = len(all_pairs())
    assert all(r.embedding_calls == 2 * n for r in off)  # cold fills + warm lookups, at every threshold


def test_hit_rate_is_monotone_in_threshold_without_guards(sweeps: tuple[list, list]) -> None:
    off, _ = sweeps
    rates = [r.hit_rate for r in off]
    assert rates == sorted(rates, reverse=True)


def test_hit_rate_maximiser_serves_wrong_answers(sweeps: tuple[list, list]) -> None:
    off, _ = sweeps
    best = max(off, key=lambda r: r.hit_rate)
    assert best.threshold == 0.70
    assert best.wrong_answers > best.correct_hits
    assert best.precision < 0.5


def test_strict_threshold_still_serves_metadata_traps(sweeps: tuple[list, list]) -> None:
    off, _ = sweeps
    strict = off[-1]
    traps = {"multiturn", "scope", "stale"}
    trap_wrong = sum(strict.by_category[c].wrong for c in traps)
    assert trap_wrong == sum(strict.by_category[c].pairs for c in traps)
    assert strict.wrong_answers >= trap_wrong


def test_guards_remove_wrong_answers_without_hurting_correct_hits(sweeps: tuple[list, list]) -> None:
    off, on = sweeps
    for row_off, row_on in zip(off, on):
        assert row_on.wrong_answers == 0
        assert row_on.correct_hits == row_off.correct_hits
        assert row_on.precision == 1.0


def test_cost_model_defaults_are_sane() -> None:
    cost = CostModel()
    assert cost.llm_call_cost > 100 * cost.embed_call_cost
    assert CostModel(wrong_answer_cost=0.0).wrong_answer_cost == 0.0


def test_report_formatting(sweeps: tuple[list, list]) -> None:
    off, on = sweeps
    table = format_sweep(off)
    assert "WRONG%" in table and "0.99" in table
    text = recommend(off, on)
    assert "served with a 200" in text
    assert "guards" in text


def test_cli_evaluate_writes_json(tmp_path) -> None:
    out = tmp_path / "rows.json"
    assert main(["evaluate", "--thresholds", "0.8,0.95", "--guards", "both", "--json", str(out)]) == 0
    rows = json.loads(out.read_text())
    assert len(rows) == 4
    assert {r["threshold"] for r in rows} == {0.8, 0.95}
    assert all("wrong_rate" in r for r in rows)


def test_cli_pairs_and_ladder(capsys) -> None:
    assert main(["pairs"]) == 0
    assert main(["ladder"]) == 0
    captured = capsys.readouterr().out
    assert "negation-01" in captured
    assert "WRONG if hit" in captured
