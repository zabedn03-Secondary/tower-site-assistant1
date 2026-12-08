"""Artifact catalogue search and safe file access.

Only files inside the supplied images folder (or the app's upload folder) can ever be opened.
Artifact IDs and paths are validated before any file access.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from . import config

ARTIFACT_ID_RE = re.compile(r"^(DIAG|PANEL)-\d{3}$")
TOKEN_RE = re.compile(r"[a-z]{1,3}-\d{2,3}|[a-z0-9]+")


class ArtifactAccessError(ValueError):
    """Raised for unknown IDs or paths outside the allowed artifact folders."""


@lru_cache(maxsize=1)
def load_catalogue() -> tuple[dict, ...]:
    return tuple(json.loads(config.ARTIFACT_CATALOGUE.read_text(encoding="utf-8")))


def get_artifact(artifact_id: str) -> dict:
    artifact_id = (artifact_id or "").strip().upper()
    if not ARTIFACT_ID_RE.match(artifact_id):
        raise ArtifactAccessError(f"Invalid artifact ID format: {artifact_id!r} (expected e.g. DIAG-001 or PANEL-001).")
    for a in load_catalogue():
        if a["artifact_id"] == artifact_id:
            return a
    raise ArtifactAccessError(f"Unknown artifact ID: {artifact_id}.")


def safe_image_path(path_like: str | Path) -> Path:
    """Resolve a path and refuse anything outside the allowed image roots or with a non-image suffix.
    Relative paths are resolved against the dataset folder (catalogue style 'images/panels/panel_001.png')."""
    p = Path(path_like)
    if not p.is_absolute():
        p = config.DATA_DIR / p
    p = p.resolve()
    if p.suffix.lower() not in config.ALLOWED_IMAGE_SUFFIXES:
        raise ArtifactAccessError(f"Not an allowed image type: {p.name}")
    if not any(p.is_relative_to(root.resolve()) for root in config.ALLOWED_IMAGE_ROOTS):
        raise ArtifactAccessError("Access denied: file is outside the supplied artifact folders.")
    if not p.is_file():
        raise ArtifactAccessError(f"File not found: {p.name}")
    return p


def artifact_path(artifact_id: str) -> Path:
    return safe_image_path(get_artifact(artifact_id)["file_path"])


def artifact_for_path(path: Path) -> dict | None:
    """Catalogue entry for a supplied file, or None for uploads."""
    for a in load_catalogue():
        if safe_image_path(a["file_path"]) == path.resolve():
            return a
    return None


def search_artifacts(query: str = "", category: str | None = None, equipment_model: str | None = None,
                     site_id: str | None = None, limit: int = 5) -> list[dict]:
    """Structured filter (category / model / site) then keyword overlap with description + tags.
    Note: by design the catalogue does NOT contain a panel's warning or reading; analyse the image for those."""
    q_tokens = set(TOKEN_RE.findall(query.lower()))
    results = []
    for a in load_catalogue():
        if category and a["category"] != category:
            continue
        if equipment_model and a["equipment_model"] != equipment_model.upper():
            continue
        if site_id and (a["site_id"] or "") != site_id.upper():
            continue
        text = " ".join([a["artifact_id"], a["category"], a["equipment_model"], a["description"], *a["tags"]])
        a_tokens = set(TOKEN_RE.findall(text.lower()))
        score = len(q_tokens & a_tokens)
        results.append({**a, "match_score": score})
    results.sort(key=lambda r: (-r["match_score"], r["artifact_id"]))
    return results[:limit]
