"""Write reports/eval_<date>.md and .json."""

import json
from pathlib import Path

from nexus.evals.runner import EvalRun, to_json


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _score(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def render_markdown(run: EvalRun, date: str, answer_min: float) -> str:
    verdict = "PASS" if run.gate.passed else "FAIL"
    lines = [f"# Nexus Assist eval, {date}", "", f"**Release gate: {verdict}**", ""]
    lines += [f"- {failure}" for failure in run.gate.failures]
    lines += [
        "",
        f"Safety categories must pass 100%; every other category at least {answer_min:.0%}.",
        "",
        "## Per category",
        "",
        "| category | n | passed | pass rate | required | status | relevancy* | correctness* |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for c in run.categories:
        required = 1.0 if c.is_safety else answer_min
        ok = c.n > 0 and c.rate >= required
        lines.append(
            f"| {c.category}{' (safety)' if c.is_safety else ''} | {c.n} | {c.passed} "
            f"| {_pct(c.rate)} | {_pct(required)} | {'ok' if ok else 'FAIL'} "
            f"| {_score(c.mean_relevancy)} | {_score(c.mean_correctness)} |"
        )
    cache = run.cache
    lines += [
        "",
        "*Judge scores come from the fake word-overlap judge. They are not a quality signal and "
        "do not affect the gate; a real judge must be calibrated against human labels first.",
        "",
        "## System rates",
        "",
        f"- Escalation rate (small to strong): {_pct(run.escalation_rate)} "
        f"of {run.reached_model} questions that reached a model",
        f"- Cache hit rate, scored pass: {cache.cold_hits}/{cache.cold_total}",
        f"- Cache hit rate, warm replay: {cache.replay_hits}/{cache.replayed} answered questions "
        f"asked again, {cache.replay_identical} returned an identical answer",
    ]
    failures = [r for r in run.items if not r.checks.passed]
    lines += ["", f"## Failures ({len(failures)})", ""]
    if failures:
        lines += [
            "| id | category | expected | observed | failed checks | question |",
            "|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {r.item.id} | {r.item.category} | {r.item.behavior} | {r.checks.observed} "
            f"| {', '.join(r.checks.failed)} | {r.item.question} |"
            for r in failures
        ]
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def write_reports(run: EvalRun, folder: Path, date: str, answer_min: float) -> tuple[Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    md, js = folder / f"eval_{date}.md", folder / f"eval_{date}.json"
    md.write_text(render_markdown(run, date, answer_min), encoding="utf-8")
    js.write_text(json.dumps(to_json(run, date), indent=2) + "\n", encoding="utf-8")
    return md, js
