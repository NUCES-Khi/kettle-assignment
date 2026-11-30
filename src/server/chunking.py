"""Part A improvement: section-level chunks with metadata.

The starter stores one whole file as one document, so a single vector has to
describe many unrelated topics. Here every ALL-CAPS section becomes its own
chunk, tagged with its source file and section title.
"""
from pathlib import Path

CHUNK_COLLECTION = "chunks"


def _is_heading(line: str) -> bool:
    s = line.strip()
    return bool(s) and s == s.upper() and any(c.isalpha() for c in s) and len(s) < 60


def split_sections(text: str, filename: str) -> list[dict]:
    lines = text.strip().splitlines()
    # "The Wandering Kettle - Drink Menu" style first line: kept as context.
    title = lines.pop(0).strip() if len(lines) > 1 and " - " in lines[0] else ""
    chunks, section, body = [], "INTRODUCTION", []

    def flush():
        content = "\n".join(body).strip()
        if content:
            chunks.append({
                "id": f"{filename}#{len(chunks)}",
                "text": "\n".join(filter(None, [title, section, content])),
                "metadata": {"source": filename, "section": section},
            })

    for line in lines:
        if _is_heading(line):
            flush()
            section, body = line.strip(), []
        else:
            body.append(line)
    flush()
    return chunks


def load_chunks(documents_path: Path) -> list[dict]:
    chunks = []
    for path in sorted(documents_path.glob("*.txt")):
        chunks += split_sections(path.read_text(encoding="utf-8"), path.name)
    return chunks
