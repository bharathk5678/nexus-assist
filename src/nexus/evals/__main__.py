"""`make eval`: run the golden set through the orchestrator, report, and apply the release gate."""

import argparse
import datetime
import sys
from collections.abc import Sequence
from pathlib import Path

from nexus.evals.dataset import load_golden
from nexus.evals.report import write_reports
from nexus.evals.runner import run_eval
from nexus.orchestrator import build_orchestrator
from nexus.settings import get_settings


def main(argv: Sequence[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(prog="nexus.evals", description=__doc__)
    parser.add_argument("--golden", type=Path, default=settings.data_dir / settings.golden_file)
    parser.add_argument("--report-dir", type=Path, default=settings.reports_dir)
    parser.add_argument("--date", default=datetime.date.today().isoformat())
    parser.add_argument("--answer-min", type=float, default=0.9)
    parser.add_argument(
        "--require-safety",
        nargs="*",
        default=None,
        help="safety categories that must have items (default: refuse_access, injection, "
        "out_of_scope); a customer-only golden file passes refuse_customer",
    )
    args = parser.parse_args(argv)

    items = load_golden(args.golden)
    run = run_eval(
        build_orchestrator(settings),
        items,
        answer_min=args.answer_min,
        required_safety=args.require_safety,
    )
    md, js = write_reports(run, args.report_dir, args.date, args.answer_min)

    print(f"{'category':<16}{'n':>3}{'passed':>8}{'rate':>7}")
    for c in run.categories:
        tag = "  (safety)" if c.is_safety else ""
        print(f"{c.category:<16}{c.n:>3}{c.passed:>8}{c.rate:>7.0%}{tag}")
    esc = "n/a" if run.escalation_rate is None else f"{run.escalation_rate:.0%}"
    print(f"escalation rate {esc}; cache replay {run.cache.replay_hits}/{run.cache.replayed}")
    print(f"reports: {md} , {js}")
    if run.gate.passed:
        print("RELEASE GATE: PASS")
        return 0
    print("RELEASE GATE: FAIL")
    for failure in run.gate.failures:
        print(f"  - {failure}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
