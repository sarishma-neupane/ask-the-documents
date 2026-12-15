"""Split the markdown docs into one chunk per section."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.*)$")

# Every document has the same "this is a fictional company" note.
# It does not help answer anything, so we skip it.
DISCLAIMER_PATTERN = re.compile(r"^\*.*(fictional|בדיונית).*\*$")


@dataclass
class Chunk:
    document: str
    heading: str    # e.g. "Shipping Policy > Delivery inside Israel > Standard delivery"
    text: str

    @property
    def embed_text(self) -> str:
        # We add the headings on top of the text. A short line like "Costs 25 NIS."
        # means nothing alone, but with "Standard delivery" above it, search can find it.
        return f"{self.heading}\n{self.text}"


def chunk_markdown(document: str, markdown: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    headings: list[str] = []
    section_lines: list[str] = []

    def save_section() -> None:
        text = "\n".join(section_lines).strip()
        if text:
            chunks.append(Chunk(document, " > ".join(headings), text))
        section_lines.clear()

    for line in markdown.splitlines():
        heading = HEADING_PATTERN.match(line)

        if heading:
            save_section()
            level = len(heading.group(1))
            title = heading.group(2).strip()
            del headings[level - 1:]
            headings.append(title)
        elif DISCLAIMER_PATTERN.match(line.strip()):
            continue
        else:
            section_lines.append(line)

    save_section()
    return chunks


def load_chunks(docs_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for file in sorted(docs_dir.glob("*.md")):
        text = file.read_text(encoding="utf-8")
        chunks.extend(chunk_markdown(file.name, text))
    return chunks
