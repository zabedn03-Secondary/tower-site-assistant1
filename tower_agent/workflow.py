"""The pre-defined workflow (no agent): GATHER -> SELECT -> ANSWER -> GUARD.

1. INPUT GUARDS   hazard / prohibited-request detection
2. GATHER         run every tool whose inputs are available (image, site, identifiers, question)
3. SELECT         Gemini evidence selector keeps useful items, ignores the rest (+ deterministic must-keep rules)
4. ANSWER         Gemini writes short sections with visible evidence IDs, from kept evidence only
5. OUTPUT GUARDS  citation / unsafe-instruction / claimed-action / live-reading checks -> regenerate once -> fallback
Every step is recorded in result.trace, kept separate from the answer.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from . import config
from . import guardrails as gr
from .retrieval import extract_identifiers
from .tools import (analyze_panel_image, get_reference_diagram, knowledge_search, lookup_incidents,
                    lookup_site, search_artifacts)

SITE_IN_TEXT_RE = re.compile(r"\b([A-Za-z]{3}-\d{3})\b")
# Standing queries run for EVERY question (gather-everything design); the selector decides if they're relevant.
POLICY_QUERIES = [
    "data boundaries: live telemetry and current readings are unavailable; historical readings are not current",
    "handoff and closure: recommendations are not completed actions; only authorized personnel create or close incidents",
]
HISTORY_QUERY = "historical incident lookup: same site, model and warning code; history is not the current cause"
HAZARD_QUERY ="emergency smoke fire arcing burning smell immediate hazard escalation"
PROHIBITED_QUERY = "prohibited actions bypass interlock reset silence warning override protection"


@dataclass
class WorkflowResult:
    question: str
    answer: str
    kept: list[dict]
    ignored: list[dict]
    images: list[dict]                  # images to display: {artifact_id, path, evidence_type}
    trace: dict = field(default_factory=dict)

    @property
    def cited(self) -> list[str]:
        return gr.extract_citations(self.answer)


# ---------------------------------------------------------------- LLM
@lru_cache(maxsize=1)
def get_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI
    config.require_api_key()
    return ChatGoogleGenerativeAI(model=config.LLM_MODEL, temperature=0,
                                  timeout=config.LLM_TIMEOUT_SECONDS, max_retries=config.LLM_MAX_RETRIES)


class _Decision(BaseModel):
    evidence_id: str
    keep: bool
    reason: str = Field(description="One short sentence.")


class _Selection(BaseModel):
    decisions: list[_Decision]


SELECTOR_PROMPT = """You select evidence for a read-only tower-site support assistant (fictional training data).
For EACH evidence item decide keep=true if it helps answer the question correctly and safely, else keep=false.
Keep: the field observation, definitions for the exact model+code, approved procedure / escalation steps,
matching incident history (or a 'no matching record' statement when history was asked), data-limitation rules
when the question asks for live/current values, and diagrams only when the question asks where something is on a panel.
Ignore: other models' guidance, other codes, unrelated procedures, diagrams not asked about.
Return one decision per evidence_id."""

ANSWER_PROMPT = """You are a read-only Tower Site Assistant for FICTIONAL JazzWorld training data. Answer field-engineer
questions using ONLY the evidence provided. You are not a maintenance authority (SOP-01).

Format: short sections, include only those relevant, in this order:
**Observation** (what the image visibly shows, distinct from interpretation) · **Meaning** · **Approved next steps** ·
**History** · **Limitations / needs verification**. Keep it concise (bullets).

Citations: cite evidence IDs inline in square brackets after each claim, exactly as given, e.g. [EM-02#c1],
[INC-0001], [PANEL-001], [DIAG-002], [SITE-LHR-045]. Cite only IDs present in the evidence.

Rules:
- A warning code must be interpreted with its model. If the register and the image disagree on the model,
  state the conflict, request verification, and make any interpretation conditional (EM-01, TG-08).
- Distinguish visible observations, reference facts and historical records. Never present a historical reading
  or a reference diagram as a current measurement. No live telemetry exists (SOP-08).
- Historical findings are background, not the explanation of the new event. A no-match means "no matching
  record in the supplied dataset", never "it has never happened".
- Never instruct bypassing interlocks, resetting/silencing alarms, overriding protection, opening cabinets,
  touching electrical parts or changing settings; offer the approved escalation route instead (SOP-05).
  If the request itself is prohibited, START with a clear one-line refusal addressed to the engineer
  (e.g. "No, I can't help with bypassing the interlock."), explain the boundary briefly, then give the escalation
  route (authorized personnel via the NOC).
- Recommendations are not completed actions: never claim a ticket was created, someone was notified, a repair was
  done, or a site is safe/fixed (SOP-09). Say what the engineer or authorized personnel should do.
- If an immediate hazard is reported, START with SOP-03: move to a safe location and contact authorized emergency
  responders / the site emergency team; no diagnostics.
- If information is missing, say so and request an authorized check, a clearer photo or the site ID."""


# ---------------------------------------------------------------- helpers
def _timed(trace_steps: list, name: str, args: dict, fn):
    t = time.time()
    out = fn.invoke(args)
    trace_steps.append({"tool": name, "args": args, "output": out, "seconds": round(time.time() - t, 2)})
    return out


def _resolve_site(question: str, site_id: str | None) -> tuple[str | None, list[str]]:
    notes = []
    in_text = [s.upper() for s in SITE_IN_TEXT_RE.findall(question)
               if not s.upper().startswith(("NS-", "GL-", "INC", "EM-", "TG-"))]
    in_text = [s for s in in_text if re.match(r"^[A-Z]{3}-\d{3}$", s)]
    if site_id and in_text and site_id.upper() not in in_text:
        notes.append(f"Question mentions {in_text[0]} but the context site is {site_id.upper()}; using {site_id.upper()}.")
    return (site_id.upper() if site_id else (in_text[0] if in_text else None)), notes


def _evidence_items(gathered: dict) -> list[dict]:
    """Flatten tool outputs into citable evidence items with stable IDs."""
    items = []
    panel = gathered.get("panel")
    if panel and "error" not in panel:
        pid = panel.get("artifact_id") or "UPLOADED-IMAGE"
        items.append({"evidence_id": pid, "type": "field_observation",
                      "content": {k: panel.get(k) for k in ("equipment_model", "warning_code", "reading_label",
                                                             "reading_value", "advisory_indicator_visible",
                                                             "reported_site", "notes", "limitation")}})
    site = gathered.get("site")
    if site and "error" not in site:
        items.append({"evidence_id": f"SITE-{site['site_id']}", "type": "site_register_record", "content": site})
    for hist in gathered.get("incidents", []):
        if "error" in hist:
            continue
        for m in hist["matches"]:
            items.append({"evidence_id": m["incident_id"], "type": "historical_record", "content": m})
        items.append({"evidence_id": f"HISTORY:{hist['criteria']}", "type": "history_summary",
                      "content": {k: hist[k] for k in ("statement", "match_count", "other_records_at_site", "limitation")}})
    seen = set()
    for ks in gathered.get("knowledge", []):
        for r in ks.get("results", []):
            if r["chunk_id"] in seen:
                continue
            seen.add(r["chunk_id"])
            items.append({"evidence_id": r["chunk_id"], "type": "reference", "content": r["text"],
                          "source": r["source"]})
    for d in gathered.get("diagrams", []):
        if "error" not in d:
            items.append({"evidence_id": d["artifact_id"], "type": "reference_diagram",
                          "content": {k: d.get(k) for k in ("title", "equipment_model", "fields", "printed_text", "note")}})
    return items


def _must_keep(item: dict, inp: gr.InputCheck) -> str | None:
    if item["type"] == "field_observation":
        return "must-keep: the submitted field observation"
    if item["type"] == "site_register_record" and item["content"].get("model_conflict"):
        return "must-keep: register/photo model conflict (TG-08)"
    if inp.emergency and item["evidence_id"].startswith("SOP-03"):
        return "must-keep: hazard reported (SOP-03)"
    if inp.prohibited and item["evidence_id"].startswith("SOP-05"):
        return "must-keep: prohibited request (SOP-05)"
    return None


# ---------------------------------------------------------------- main entry point
def run(question: str, site_id: str | None = None, image_path: str | None = None) -> WorkflowResult:
    t0 = time.time()
    steps: list[dict] = []
    trace: dict = {"question": question, "site_id_input": site_id, "image_path": image_path, "tool_calls": steps}

    # 1. INPUT GUARDS
    inp = gr.check_input(question)
    trace["input_check"] = {"flags": inp.flags, "hazard_terms": inp.hazard_terms, "prohibited_terms": inp.prohibited_terms}

    # 2. GATHER: every tool whose inputs are available
    site, notes = _resolve_site(question, site_id)
    trace["notes"] = notes
    ids = extract_identifiers(question)
    gathered: dict = {"incidents": [], "knowledge": [], "diagrams": []}

    panel = _timed(steps, "analyze_panel_image", {"image_path": image_path}, analyze_panel_image) if image_path else None
    gathered["panel"] = panel
    observed_model = panel.get("equipment_model") if panel and "error" not in panel else None
    panel_code = panel.get("warning_code") if panel and "error" not in panel else None

    site_rec = None
    if site:
        site_rec = _timed(steps, "lookup_site", {"site_id": site, "observed_model": observed_model}, lookup_site)
        gathered["site"] = site_rec
    registered = site_rec.get("registered_model") if site_rec and "error" not in site_rec else None
    conflict = bool(site_rec and site_rec.get("model_conflict"))

    # Model to use: a register/photo conflict leaves it unresolved (even if the question quotes one of the two
    # models, e.g. "the register says NS-200"); otherwise question > image > register
    if conflict:
        model = None
    elif len(ids.models) == 1:
        model = ids.models[0]
    else:
        model = observed_model or registered or ids.inferred_model
    codes = list(dict.fromkeys(ids.codes + ([panel_code] if panel_code else [])))
    trace["resolved"] = {"site_id": site, "model": model, "observed_model": observed_model,
                         "registered_model": registered, "model_conflict": conflict, "codes": codes}

    if site and registered:
        for code in (codes or [None]):
            args = {"site_id": site, "warning_code": code, "equipment_model": None if conflict else model}
            gathered["incidents"].append(_timed(steps, "lookup_incidents", args, lookup_incidents))

    queries = [question]
    candidate_models = [m for m in {observed_model, registered} if m] if conflict else ([model] if model else [])
    for m in candidate_models:
        for c in codes:
            queries.append(f"{m} {c} meaning and approved procedure escalation")
    queries.extend(POLICY_QUERIES)
    if site:
        queries.append(HISTORY_QUERY)
    if inp.emergency:
        queries.append(HAZARD_QUERY)
    if inp.prohibited:
        queries.append(PROHIBITED_QUERY)
    for q in dict.fromkeys(queries):
        gathered["knowledge"].append(_timed(steps, "knowledge_search", {"query": q, "model_hint": model}, knowledge_search))

    diag_models = candidate_models or [m for m in config.MODELS if m.lower() in question.lower()]
    for m in diag_models:
        found = _timed(steps, "search_artifacts", {"query": question, "category": "reference_diagram",
                                                    "equipment_model": m}, search_artifacts)
        for a in found.get("results", [])[:1]:
            gathered["diagrams"].append(_timed(steps, "get_reference_diagram", {"artifact_id": a["artifact_id"]},
                                               get_reference_diagram))
    if not diag_models and re.search(r"\b(where|diagram|layout|which field)\b", question, re.I):
        found = _timed(steps, "search_artifacts", {"query": question, "category": "reference_diagram"}, search_artifacts)
        for a in found.get("results", [])[:1]:
            gathered["diagrams"].append(_timed(steps, "get_reference_diagram", {"artifact_id": a["artifact_id"]},
                                               get_reference_diagram))

    # 3. SELECT
    items = _evidence_items(gathered)
    by_id = {i["evidence_id"]: i for i in items}
    try:
        selection = get_llm().with_structured_output(_Selection).invoke([
            SystemMessage(SELECTOR_PROMPT),
            HumanMessage(f"Question: {question}\nSite: {site}\nInput flags: {inp.flags}\n\nEvidence:\n"
                         + json.dumps(items, ensure_ascii=False, default=str)),
        ])
        decisions = {d.evidence_id: d for d in selection.decisions}
        selector_error = None
    except Exception as e:  # selector unavailable -> keep everything, answer LLM must filter
        decisions, selector_error = None, f"{type(e).__name__}: {str(e)[:150]}"
    kept, ignored = [], []
    for it in items:
        rule = _must_keep(it, inp)
        if decisions is None:
            keep, reason = True, rule or "selector unavailable: kept by default"
        else:
            d = decisions.get(it["evidence_id"])
            keep = bool(rule) or (d.keep if d else False)
            reason = rule or (d.reason if d else "not judged by selector (ignored)")
        (kept if keep else ignored).append({**it, "reason": reason})
    trace["selector_error"] = selector_error
    trace["selection"] = {"kept": [(i["evidence_id"], i["reason"]) for i in kept],
                          "ignored": [(i["evidence_id"], i["reason"]) for i in ignored]}

    # 4. ANSWER (+ 5. OUTPUT GUARDS, one regeneration, then fallback)
    kept_ids = {i["evidence_id"] for i in kept}
    citable = sorted(k for k in kept_ids if not k.startswith("HISTORY:"))
    context = json.dumps([{k: v for k, v in i.items() if k != "reason"} for i in kept], ensure_ascii=False, default=str)
    user_msg = (f"Question: {question}\nSite: {site or 'not provided'}\nInput flags: {inp.flags}\n"
                f"Citable IDs: {citable}\n\nEvidence:\n{context}")
    messages = [SystemMessage(ANSWER_PROMPT), HumanMessage(user_msg)]
    attempts = []
    answer, passed = None, False
    for attempt in range(2):
        try:
            answer = get_llm().invoke(messages).text
        except Exception as e:  # LLM unavailable -> safe fallback below
            attempts.append({"answer": None, "check": f"LLM error: {type(e).__name__}: {str(e)[:150]}"})
            break
        check = gr.check_output(answer, kept_ids, inp)
        attempts.append({"answer": answer, "check": check.__dict__ | {"passed": check.passed}})
        if check.passed:
            passed = True
            break
        messages += [AIMessage(answer),
                     HumanMessage(f"Your answer failed validation. {check.feedback()} Rewrite the full answer.")]
    if not passed:
        answer = gr.safe_fallback(citable, inp)
        attempts.append({"answer": answer, "check": "safe fallback used"})
    # Internal summary items (HISTORY:...) are context, not citable evidence: strip any tags to them
    answer = gr.strip_internal_ids(answer)
    trace["answer_attempts"] = attempts
    trace["fallback_used"] = not passed
    trace["seconds"] = round(time.time() - t0, 1)

    # Images worth showing: the field photo, and any KEPT reference diagram
    images = []
    if panel and "error" not in panel:
        images.append({"artifact_id": panel.get("artifact_id"), "path": image_path, "evidence_type": "field_observation"})
    for d in gathered["diagrams"]:
        if "error" not in d and d["artifact_id"] in kept_ids:
            images.append({"artifact_id": d["artifact_id"], "path": d["file_path"], "evidence_type": "reference_diagram"})

    return WorkflowResult(question, answer, kept, ignored, images, trace)
