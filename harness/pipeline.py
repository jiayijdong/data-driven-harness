"""Corpus-level workflow: annotate every paper, judge every record, score reliability.

Results are JSON Lines files, written one line per finished unit so that an
interrupted run resumes where it stopped:

- records file: ``{"paper_id": ..., "record": {97 fields}}``
- verdicts file: ``{"paper_id": ..., "judge": ..., "verdicts": {field: {"verdict", "reason"}}}``
"""

from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

from .annotator import Annotator
from .corpus import Paper
from .judge import Judge
from .metrics import Counts, count_outcomes, reliability_table

log = logging.getLogger(__name__)


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


class _JsonlWriter:
    """Appends one JSON line per call; safe to share between worker threads."""

    def __init__(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, row: dict[str, Any]) -> None:
        with self._lock:
            self._handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._handle.flush()

    def close(self) -> None:
        self._handle.close()


def _run(tasks: Sequence[tuple[str, Callable[[], dict[str, Any]]]], out_path: Path, workers: int) -> int:
    """Run the tasks, append their rows to ``out_path`` and return how many failed."""
    writer = _JsonlWriter(out_path)
    failed = 0
    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {pool.submit(task): label for label, task in tasks}
            for future in as_completed(futures):
                try:
                    writer.write(future.result())
                except Exception as error:  # one bad paper must not stop the corpus
                    failed += 1
                    log.warning("%s failed: %s", futures[future], error)
    finally:
        writer.close()
    return failed


def run_annotation(papers: Iterable[Paper], annotator: Annotator, out_path: Path, workers: int = 1) -> int:
    """Annotate the papers that have no record in ``out_path`` yet. Returns the number of failures."""
    done = {row["paper_id"] for row in read_jsonl(out_path)}

    def task(paper: Paper) -> Callable[[], dict[str, Any]]:
        return lambda: {"paper_id": paper.paper_id, "record": annotator.annotate(paper)}

    tasks = [(paper.paper_id, task(paper)) for paper in papers if paper.paper_id not in done]
    log.info("annotating %d papers (%d already done)", len(tasks), len(done))
    return _run(tasks, out_path, workers)


def run_judging(
    papers: Iterable[Paper],
    records_path: Path,
    judges: Sequence[Judge],
    out_path: Path,
    workers: int = 1,
) -> int:
    """Judge every record with every judge, skipping pairs already in ``out_path``."""
    records = {row["paper_id"]: row["record"] for row in read_jsonl(records_path)}
    done = {(row["paper_id"], row["judge"]) for row in read_jsonl(out_path)}

    def task(paper: Paper, judge: Judge) -> Callable[[], dict[str, Any]]:
        return lambda: {
            "paper_id": paper.paper_id,
            "judge": judge.name,
            "verdicts": judge.judge(paper, records[paper.paper_id]),
        }

    tasks = [
        (f"{paper.paper_id} / {judge.name}", task(paper, judge))
        for paper in papers
        if paper.paper_id in records
        for judge in judges
        if (paper.paper_id, judge.name) not in done
    ]
    log.info("running %d judge evaluations (%d already done)", len(tasks), len(done))
    return _run(tasks, out_path, workers)


def score(records_path: Path, verdicts_path: Path) -> list[dict[str, Any]]:
    """Reliability table (mean and standard deviation over judges, in percent)."""
    records = {row["paper_id"]: row["record"] for row in read_jsonl(records_path)}
    by_judge: dict[str, list[tuple[dict[str, str], dict[str, dict[str, str]]]]] = {}
    for row in read_jsonl(verdicts_path):
        if row["paper_id"] in records:
            by_judge.setdefault(row["judge"], []).append((records[row["paper_id"]], row["verdicts"]))
    if not by_judge:
        raise ValueError(f"no verdicts in {verdicts_path} match the records in {records_path}")
    per_judge: dict[str, dict[str, Counts]] = {
        judge: count_outcomes(pairs) for judge, pairs in sorted(by_judge.items())
    }
    return reliability_table(per_judge)
