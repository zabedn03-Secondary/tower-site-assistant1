"""Load the three reference files and chunk them one section per chunk.

Every chunk keeps: section_id, title, source (relative path), chunk_id, revision,
primary_model / title_codes (from the section heading) and mentioned_codes (from the body).
"""
from __future__ import annotations

import re
from functools import lru_cache

from langchain_core.documents import Document

from . import config

SECTION_HEADER = re.compile(r"^((?:EM|TG|SOP)-\d{2}) \| (.+)$", re.M)
REVISION = re.compile(r"Revision ([\d.]+)")
MODEL_RE = re.compile(r"\b(NS-200|NS-220|GL-100)\b")
CODE_RE = re.compile(r"\b([AHP]-\d{2})\b")


def _parse_file(filename: str) -> list[Document]:
    path = config.KNOWLEDGE_DIR / filename
    text = path.read_text(encoding="utf-8")
    revision = REVISION.search(text).group(1) if REVISION.search(text) else "unknown"
    headers = list(SECTION_HEADER.finditer(text))

    docs = []
    for i, h in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        section_id, title = h.group(1), h.group(2).strip()
        body = text[h.end():end].strip()
        title_models = MODEL_RE.findall(title)
        docs.append(Document(
            # The heading is part of the content: exact identifiers in titles are strong search terms
            page_content=f"{section_id} | {title}\n{body}",
            metadata={
                "section_id": section_id,
                "title": title,
                "source": f"knowledge_base/{filename}",
                "chunk_id": f"{section_id}#c1",
                "revision": revision,
                # Model-specific sections name their model in the heading; general sections have none
                "primary_model": title_models[0] if title_models else None,
                "title_codes": sorted(set(CODE_RE.findall(title))),
                "mentioned_codes": sorted(set(CODE_RE.findall(body))),
            },
        ))
    return docs


@lru_cache(maxsize=1)
def load_chunks() -> tuple[Document, ...]:
    """All 27 section chunks (cached). Returned as a tuple so the cache can't be mutated."""
    chunks = []
    for f in config.KNOWLEDGE_FILES:
        chunks.extend(_parse_file(f))
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)), "chunk IDs must be unique"
    return tuple(chunks)


def get_chunk(chunk_id: str) -> Document | None:
    return next((c for c in load_chunks() if c.metadata["chunk_id"] == chunk_id), None)
