"""Papers as the harness reads them: main text plus supporting information.

A corpus is a directory with one sub-directory per paper. Inside it, every
``.txt`` or ``.md`` file is part of the paper; files whose name starts with
``si`` or ``supp`` are the supporting information, the others the main text.
A plain ``<paper_id>.txt`` file directly in the corpus directory is a paper
without supporting information.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

TEXT_SUFFIXES = {".txt", ".md"}
_SUPPORTING_PREFIXES = ("si", "supp")


@dataclass(frozen=True)
class Paper:
    paper_id: str
    main_text: str
    supporting_text: str = ""

    def render(self) -> str:
        """The paper as one prompt block."""
        parts = [f"<main_text>\n{self.main_text.strip()}\n</main_text>"]
        if self.supporting_text.strip():
            parts.append(
                f"<supporting_information>\n{self.supporting_text.strip()}\n</supporting_information>"
            )
        return "\n\n".join(parts)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def load_paper(path: Path) -> Paper:
    """Load one paper from a directory or from a single text file."""
    path = Path(path)
    if path.is_file():
        return Paper(paper_id=path.stem, main_text=_read(path))
    main: list[str] = []
    supporting: list[str] = []
    for file in sorted(path.iterdir()):
        if not file.is_file() or file.suffix.lower() not in TEXT_SUFFIXES:
            continue
        target = supporting if file.stem.lower().startswith(_SUPPORTING_PREFIXES) else main
        target.append(_read(file))
    if not main:
        raise ValueError(f"no main-text file (.txt or .md) in {path}")
    return Paper(paper_id=path.name, main_text="\n\n".join(main), supporting_text="\n\n".join(supporting))


def iter_papers(corpus_dir: Path) -> Iterator[Paper]:
    """Yield the papers of a corpus directory in name order."""
    corpus_dir = Path(corpus_dir)
    for entry in sorted(corpus_dir.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.is_dir() or entry.suffix.lower() in TEXT_SUFFIXES:
            yield load_paper(entry)
