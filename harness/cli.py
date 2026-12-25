"""Command-line interface: ``python -m harness <command>``."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path


def _annotate(args: argparse.Namespace) -> int:
    from .annotator import Annotator
    from .corpus import iter_papers
    from .llm import OpenAIChatModel
    from .pipeline import run_annotation

    annotator = Annotator(OpenAIChatModel(args.model))
    failed = run_annotation(iter_papers(args.papers), annotator, args.out, args.workers)
    print(f"records written to {args.out} ({failed} papers failed)")
    return 1 if failed else 0


def _judge(args: argparse.Namespace) -> int:
    from .corpus import iter_papers
    from .judge import Judge
    from .llm import OpenAIChatModel
    from .pipeline import run_judging

    judges = [Judge(OpenAIChatModel(model), fields_per_call=args.fields_per_call) for model in args.judges]
    failed = run_judging(iter_papers(args.papers), args.records, judges, args.out, args.workers)
    print(f"verdicts written to {args.out} ({failed} evaluations failed)")
    return 1 if failed else 0


def _score(args: argparse.Namespace) -> int:
    from .metrics import format_reliability_table
    from .pipeline import score

    rows = score(args.records, args.verdicts)
    print(format_reliability_table(rows))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return 0


def _analyze(args: argparse.Namespace) -> int:
    from .analysis import PUBLISHED_ACCURACY, load_reliability, run_analysis
    from .dataset import load_records

    reliability = load_reliability(args.reliability) if args.reliability else PUBLISHED_ACCURACY
    summaries = run_analysis(load_records(args.data), args.out_dir, reliability, args.exclude_least_reliable)
    for name, table in summaries.items():
        print(f"\n== {name}\n{table.head(20).to_string(index=False)}")
    print(f"\ntables written to {args.out_dir}")
    return 0


def _predict(args: argparse.Namespace) -> int:
    from .dataset import load_records
    from .prediction import classification_models, regression_models, run_prediction

    def chosen(specs):
        if not args.models:
            return specs
        unknown = set(args.models) - {spec.name for spec in regression_models() + classification_models()}
        if unknown:
            raise SystemExit(f"unknown models: {sorted(unknown)}")
        return [spec for spec in specs if spec.name in args.models]

    summary = run_prediction(
        load_records(args.data),
        args.out_dir,
        regressors=chosen(regression_models()),
        classifiers=chosen(classification_models()),
        max_pce=args.max_pce,
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        seed=args.seed,
        n_jobs=args.n_jobs,
    )
    print(f"{summary['sno2_spiro_devices']} SnO2/Spiro-OMeTAD devices, "
          f"{summary['devices_with_reported_pce']} with a reported PCE, "
          f"{summary['devices_modelled']} modelled (PCE <= {summary['max_pce_percent']} %)")
    print(f"\n== regression\n{summary['regression_metrics'].round(3).to_string(index=False)}")
    print(f"\n== classification (PCE > {summary['pce_threshold_percent']} %)\n"
          f"{summary['classification_metrics'].round(3).to_string(index=False)}")
    print(f"\ntables written to {args.out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="harness", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    annotate = commands.add_parser("annotate", help="extract the best-performing device of every paper")
    annotate.add_argument("--papers", type=Path, required=True, help="corpus directory, one sub-directory per paper")
    annotate.add_argument("--out", type=Path, required=True, help="records file (JSON Lines)")
    annotate.add_argument("--model", default="gpt-5-mini", help="annotator backbone")
    annotate.add_argument("--workers", type=int, default=1, help="papers processed concurrently")
    annotate.set_defaults(run=_annotate)

    judge = commands.add_parser("judge", help="verify every record field by field with the judge agents")
    judge.add_argument("--papers", type=Path, required=True)
    judge.add_argument("--records", type=Path, required=True, help="records file written by `annotate`")
    judge.add_argument("--out", type=Path, required=True, help="verdicts file (JSON Lines)")
    judge.add_argument("--judges", nargs="+", default=["gpt-5-mini", "o3"], help="judge backbones")
    judge.add_argument("--fields-per-call", type=int, default=None,
                       help="fields judged per model call (default: the whole record)")
    judge.add_argument("--workers", type=int, default=1)
    judge.set_defaults(run=_judge)

    score = commands.add_parser("score", help="accuracy, precision, recall and F1 per category")
    score.add_argument("--records", type=Path, required=True)
    score.add_argument("--verdicts", type=Path, required=True)
    score.add_argument("--out", type=Path, default=None, help="write the reliability table as CSV")
    score.set_defaults(run=_score)

    analyze = commands.add_parser("analyze", help="reliability-guided structure-property tables")
    analyze.add_argument("--data", type=Path, required=True, help="database (.parquet, .jsonl or .jsonl.gz)")
    analyze.add_argument("--out-dir", type=Path, required=True)
    analyze.add_argument("--reliability", type=Path, default=None,
                         help="reliability CSV from `score` (default: the published category accuracies)")
    analyze.add_argument("--exclude-least-reliable", type=int, default=1,
                         help="number of least reliable categories to exclude")
    analyze.set_defaults(run=_analyze)

    predict = commands.add_parser("predict", help="PCE regression and classification on SnO2/Spiro-OMeTAD devices")
    predict.add_argument("--data", type=Path, required=True)
    predict.add_argument("--out-dir", type=Path, required=True)
    predict.add_argument("--models", nargs="+", default=None, help='restrict to these models, e.g. "XGBoost"')
    predict.add_argument("--max-pce", type=float, default=27.0,
                         help="model devices with a reported PCE up to this value in percent; "
                              "higher values are indoor-light measurements (use inf to keep all)")
    predict.add_argument("--outer-folds", type=int, default=5)
    predict.add_argument("--inner-folds", type=int, default=5)
    predict.add_argument("--seed", type=int, default=0)
    predict.add_argument("--n-jobs", type=int, default=1, help="parallel fits of the grid search")
    predict.set_defaults(run=_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
