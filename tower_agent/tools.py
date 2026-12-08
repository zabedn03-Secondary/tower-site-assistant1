"""The six read-only LangChain tools.

All tools validate their inputs, never write anything, and return JSON-serialisable dicts with:
  evidence_type  reference / field_observation / reference_diagram / historical_record / site_register_record
  explicit IDs   section_id + chunk_id, incident_id + date, artifact_id   (what answers may cite)
  limitation     what the evidence does NOT establish
Errors are returned as {"error": ...} instead of raising, so a bad ID never crashes the workflow.
"""
from __future__ import annotations

from functools import wraps
from typing import Literal, Optional

from langchain_core.tools import tool

from . import artifacts as art
from . import sites
from .config import TOP_K
from .retrieval import advanced_search
from .vision import analyze_panel, describe_diagram, describe_diagram_ocr_fallback


def _safe(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (art.ArtifactAccessError, sites.LookupError_) as e:
            return {"error": str(e)}
        except Exception as e:  # service/network failures: report, never crash the workflow
            return {"error": f"Tool unavailable ({type(e).__name__}): {str(e)[:200]}"}
    return wrapper


@tool
@_safe
def knowledge_search(query: str, model_hint: Optional[str] = None) -> dict:
    """Search the equipment manual (EM), troubleshooting guide (TG) and safety SOP for reference guidance.
    Include the exact model and warning code in the query when known. model_hint (NS-200, NS-220, GL-100)
    is used only if the query names no model."""
    r = advanced_search(query, k=TOP_K, model_hint=model_hint)
    return {
        "evidence_type": "reference",
        "query": query,
        "model_filter": r.trace["model_filter"],
        "model_source": r.trace["model_source"],
        "results": [{
            "section_id": c.section_id, "chunk_id": c.chunk_id, "title": c.doc.metadata["title"],
            "source": c.doc.metadata["source"], "revision": c.doc.metadata["revision"],
            "score": round(c.score, 3), "text": c.doc.page_content,
        } for c in r.chunks],
        "limitation": "Reference text from a fictional training revision; not a live reading or diagnosis (EM-09).",
    }


@tool
@_safe
def analyze_panel_image(image_path: str) -> dict:
    """Read a submitted field panel photo (model label, warning code, measured value, advisory indicator).
    image_path must be a supplied panel (e.g. images/panels/panel_001.png) or an uploaded image."""
    reading = analyze_panel(image_path).to_dict()
    reading["limitation"] = ("Shows only what is visible in this capture at one point in time; it does not establish "
                             "live conditions or internal state (EM-08, SOP-02).")
    return reading


@tool
@_safe
def search_artifacts(query: str = "", category: Optional[Literal["reference_diagram", "field_panel"]] = None,
                     equipment_model: Optional[str] = None, site_id: Optional[str] = None) -> dict:
    """Search the artifact catalogue (reference diagrams and field panel captures) by text, category, model or site.
    The catalogue does not contain a panel's warning or reading: analyse the image for those."""
    hits = art.search_artifacts(query, category, equipment_model, site_id)
    return {"evidence_type": "catalogue_metadata",
            "results": [{k: h[k] for k in ("artifact_id", "category", "equipment_model", "description",
                                           "site_id", "file_path", "match_score")} for h in hits]}


@tool
@_safe
def get_reference_diagram(artifact_id: str) -> dict:
    """Fetch an original reference diagram (DIAG-001 NS-200, DIAG-002 NS-220, DIAG-003 GL-100) and describe
    where each labelled field appears. Reference only, never evidence of current site conditions."""
    a = art.get_artifact(artifact_id)
    if a["category"] != "reference_diagram":
        return {"error": f"{a['artifact_id']} is a field panel, not a reference diagram. Use analyze_panel_image."}
    try:
        desc = describe_diagram(a)
    except Exception as e:  # vision unavailable -> OCR labels only (not cached)
        desc = describe_diagram_ocr_fallback(a)
        desc["vision_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    return {**desc, "file_path": a["file_path"]}


@tool
@_safe
def lookup_site(site_id: str, observed_model: Optional[str] = None) -> dict:
    """Look up a site in the register. Pass observed_model (from a panel photo) to check for a model conflict."""
    return sites.lookup_site(site_id, observed_model)


@tool
@_safe
def lookup_incidents(site_id: str, warning_code: Optional[str] = None,
                     equipment_model: Optional[str] = None) -> dict:
    """Historical incidents at ONE exact site, filtered by warning code and model when given.
    Records at other sites are never recurrences at this site (TG-06)."""
    return sites.lookup_incidents(site_id, warning_code, equipment_model)


ALL_TOOLS = [knowledge_search, analyze_panel_image, search_artifacts, get_reference_diagram,
             lookup_site, lookup_incidents]
