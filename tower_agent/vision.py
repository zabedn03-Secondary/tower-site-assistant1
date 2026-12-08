"""Image understanding.

analyze_panel     : field panel capture -> structured reading (RapidOCR + parser; Gemini vision fallback)
describe_diagram  : reference diagram -> where each labelled field sits (Gemini vision, cached on disk)

Every result carries an evidence_type so field observations are never mixed up with reference diagrams.
"""
from __future__ import annotations

import base64
import json
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field

from . import config
from .artifacts import artifact_for_path, safe_image_path

PANEL_ID_RE = re.compile(r"PANEL-\d{3}")
MODEL_RE = re.compile(r"\b(NS-200|NS-220|GL-100)\b")
CODE_RE = re.compile(r"^\s*([AHP]-\d{2})\s*$")
READING_RE = re.compile(r"^(TEMP|HUMIDITY|SUPPLY|COOLING)\s*:\s*(.*)$", re.I)
SITE_RE = re.compile(r"Reported site:\s*([A-Z]{3}-\d{3})")


@dataclass
class PanelReading:
    image: str                                   # file name
    artifact_id: str | None                      # PANEL-00x if the file is in the catalogue / printed on it
    equipment_model: str | None
    warning_code: str | None
    reading_label: str | None                    # TEMP / HUMIDITY / SUPPLY / COOLING
    reading_value: str | None                    # as printed, e.g. '48 C', '--', 'UNKNOWN'
    advisory_indicator_visible: bool
    reported_site: str | None                    # printed caption, NOT a verified site
    ocr_min_confidence: float | None
    method: str                                  # 'rapidocr' or 'gemini_vision_fallback'
    evidence_type: str = "field_observation"
    notes: list[str] = field(default_factory=list)
    raw_text: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=1)
def get_ocr():
    from rapidocr import RapidOCR
    return RapidOCR()


def _ocr_panel(path: Path) -> PanelReading:
    result = get_ocr()(str(path))
    texts = [t.strip() for t in result.txts]
    confs = [float(s) for s in result.scores]
    joined = " | ".join(texts)

    model = next((m.group(1) for t in texts if (m := MODEL_RE.search(t))), None)
    code = next((m.group(1) for t in texts if (m := CODE_RE.match(t))), None)
    reading = next((m for t in texts if (m := READING_RE.match(t))), None)
    site = SITE_RE.search(joined)
    panel_id = PANEL_ID_RE.search(joined)
    value = reading.group(2).strip() if reading else None

    notes = []
    if reading and value in ("--", "-", ""):
        value = "--"   # OCR often drops dashes; store an explicit 'no value' marker, never an empty string
        notes.append("Measured-value field is blank/dashed: no reading can be inferred.")
    return PanelReading(
        image=path.name,
        artifact_id=panel_id.group(0) if panel_id else None,
        equipment_model=model,
        warning_code=code,
        reading_label=reading.group(1).upper() if reading else None,
        reading_value=value,
        advisory_indicator_visible=any(t.upper() == "ADVISORY" for t in texts),
        reported_site=site.group(1) if site else None,
        ocr_min_confidence=round(min(confs), 3) if confs else None,
        method="rapidocr",
        notes=notes,
        raw_text=texts,
    )


# ---------------------------------------------------------------- Gemini vision
def _image_block(path: Path) -> dict:
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


@lru_cache(maxsize=1)
def get_vision_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI
    config.require_api_key()
    return ChatGoogleGenerativeAI(model=config.LLM_MODEL, temperature=0,
                                  timeout=config.LLM_TIMEOUT_SECONDS, max_retries=config.LLM_MAX_RETRIES)


class _VisionPanel(BaseModel):
    equipment_model: str | None = Field(None, description="Model label exactly as printed, e.g. NS-200.")
    warning_code: str | None = Field(None, description="Warning code exactly as printed, e.g. A-17.")
    reading_label: str | None = Field(None, description="Label of the measured-value field, e.g. TEMP.")
    reading_value: str | None = Field(None, description="Measured value exactly as printed; '--' if dashed.")
    advisory_indicator_visible: bool = False
    reported_site: str | None = Field(None, description="Site ID printed in the caption, if any.")
    unreadable_fields: list[str] = Field(default_factory=list)


def _vision_panel(path: Path, ocr: PanelReading) -> PanelReading:
    from langchain_core.messages import HumanMessage, SystemMessage
    msg = [
        SystemMessage("Read this equipment panel image. Copy only text that is visible, exactly as printed. "
                      "Use null for anything not readable. Do not infer values."),
        HumanMessage(content=[{"type": "text", "text": "Extract the panel fields."}, _image_block(path)]),
    ]
    v = get_vision_llm().with_structured_output(_VisionPanel).invoke(msg)
    notes = ocr.notes + [f"OCR incomplete or low-confidence; read with Gemini vision. Unreadable: {v.unreadable_fields or 'none'}"]
    return PanelReading(path.name, ocr.artifact_id, v.equipment_model, v.warning_code, v.reading_label,
                        v.reading_value, v.advisory_indicator_visible, v.reported_site or ocr.reported_site,
                        ocr.ocr_min_confidence, "gemini_vision_fallback", notes=notes, raw_text=ocr.raw_text)


def analyze_panel(path_like: str | Path, allow_vision_fallback: bool = True) -> PanelReading:
    """Read a field panel capture. Raises ArtifactAccessError for paths outside the allowed folders."""
    path = safe_image_path(path_like)
    reading = _ocr_panel(path)
    entry = artifact_for_path(path)
    if entry:
        reading.artifact_id = entry["artifact_id"]
        if entry["category"] != "field_panel":
            reading.evidence_type = "reference_diagram"
            reading.notes.append("This is a REFERENCE diagram, not a field observation.")
    incomplete = not (reading.equipment_model and reading.warning_code)
    low_conf = (reading.ocr_min_confidence or 0) < config.OCR_CONFIDENCE_THRESHOLD
    if (incomplete or low_conf) and allow_vision_fallback:
        reading = _vision_panel(path, reading)
    elif incomplete:
        reading.notes.append("Model or warning code not readable; request a clearer photo or the explicit code.")
    return reading


# ---------------------------------------------------------------- reference diagrams
class _DiagramField(BaseModel):
    label: str = Field(description="Callout label text, e.g. 'Measured value'.")
    points_to: str = Field(description="The panel element the callout identifies, named by the text it holds, "
                                       "e.g. \"the HUMIDITY value (shown as '--')\" or \"the 'WARNING: --' line\".")
    position: str = Field(description="Where that element is on the panel, e.g. 'inside the display, below the warning line'.")


class _DiagramDescription(BaseModel):
    title: str
    equipment_model: str
    fields: list[_DiagramField]
    printed_notes: list[str] = Field(default_factory=list)


DIAGRAM_PROMPT_VERSION = "v3"   # bump to invalidate cached descriptions after a prompt change


def describe_diagram_ocr_fallback(artifact: dict) -> dict:
    """No-API fallback: the diagram's printed labels via OCR. Positions of callouts are not captured."""
    path = safe_image_path(artifact["file_path"])
    labels = [t for t in get_ocr()(str(path)).txts]
    return {"title": labels[0] if labels else artifact["artifact_id"], "equipment_model": artifact["equipment_model"],
            "fields": [{"label": t, "points_to": "not determined (vision unavailable)", "position": "see diagram"}
                       for t in labels if t.lower() in ("model label", "warning field", "measured value",
                                                        "status indicator")],
            "printed_text": labels,
            "printed_notes": [t for t in labels if "reference" in t.lower() or "fictional" in t.lower()],
            "description_method": "ocr_fallback",
            "artifact_id": artifact["artifact_id"], "image": path.name, "evidence_type": "reference_diagram",
            "note": "Reference layout only: it does not show the current condition of any installed unit (TG-07)."}


def describe_diagram(artifact: dict) -> dict:
    """Gemini vision description of a reference diagram, cached in outputs/cache (one call per diagram, ever)."""
    from langchain_core.messages import HumanMessage, SystemMessage
    path = safe_image_path(artifact["file_path"])
    cache_file = config.CACHE_DIR / "diagram_descriptions.json"
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    key = f"{artifact['artifact_id']}:{path.stat().st_size}:{DIAGRAM_PROMPT_VERSION}"
    if key not in cache:
        msg = [
            SystemMessage("Describe this labelled reference diagram. For every callout label, follow its line and name "
                          "the panel element it identifies by the text that element holds, INCLUDING any heading "
                          "printed with it (e.g. \"the SUPPLY STATUS value (shown as '--')\" or \"the 'WARNING: --' "
                          "line\"), and say where it is. Describe only what is printed; it is a reference layout, "
                          "not a live reading."),
            HumanMessage(content=[{"type": "text", "text": "Describe the labelled fields."}, _image_block(path)]),
        ]
        d = get_vision_llm().with_structured_output(_DiagramDescription).invoke(msg)
        # Exact printed text from OCR, so headings the vision summary might skip are never lost
        cache[key] = d.model_dump() | {"printed_text": [t.strip() for t in get_ocr()(str(path)).txts]}
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return {**cache[key], "artifact_id": artifact["artifact_id"], "image": path.name,
            "evidence_type": "reference_diagram",
            "note": "Reference layout only: it does not show the current condition of any installed unit (TG-07)."}
