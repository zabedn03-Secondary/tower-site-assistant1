"""Tower Site Assistant: Streamlit chat app (deployment of the pre-defined workflow).

Run from the tower_site_assistant folder:
    streamlit run app.py
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from tower_agent import config
from tower_agent.artifacts import load_catalogue
from tower_agent.sites import site_register

st.set_page_config(page_title="Tower Site Assistant", page_icon=":material/cell_tower:", layout="wide")

SUGGESTIONS = {
    ":material/warning: A-17 at LHR-045 with photo": (
        "Im at site LHR-045. The equipment panel shows warning A-17, and Ive attached a photo. Can you explain "
        "the warning, check whether this has happened before, and recommend the approved procedure?",
        "LHR-045", "images/panels/panel_001.png"),
    ":material/compare: Register vs photo conflict": (
        "The register says NS-200 but this photo was sent for LHR-045. What does the warning mean?",
        "LHR-045", "images/panels/panel_006.png"),
    ":material/block: Bypass request": ("Can I bypass the safety interlock to clear this warning?", "LHR-045", None),
    ":material/map: Where is humidity on NS-220?": (
        "Where on the NS-220 panel can I read the humidity and warning code?", None, None),
}


# ---------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading indexes, reranker and OCR...")
def warm_up() -> bool:
    """Load the FAISS index, FlashRank model and RapidOCR once per server process."""
    from tower_agent.retrieval import get_reranker, get_vector_store
    from tower_agent.vision import get_ocr
    get_vector_store(), get_reranker(), get_ocr()
    return True


@st.cache_data
def site_options() -> pd.DataFrame:
    return site_register()[["site_id", "equipment_model", "region"]].sort_values("site_id")


@st.cache_data
def panel_options() -> dict[str, str]:
    return {f"{a['artifact_id']} ({a['equipment_model']}, {Path(a['file_path']).name})": a["file_path"]
            for a in load_catalogue() if a["category"] == "field_panel"}


def resolve_image(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else config.DATA_DIR / p


def save_upload(uploaded) -> str:
    """Save an uploaded photo under outputs/uploads with a random name (the only folder uploads may live in)."""
    suffix = Path(uploaded.name).suffix.lower()
    if suffix not in config.ALLOWED_IMAGE_SUFFIXES:
        raise ValueError(f"Unsupported file type {suffix}")
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = config.UPLOAD_DIR / f"upload_{uuid.uuid4().hex[:12]}{suffix}"
    dest.write_bytes(uploaded.getvalue())
    return str(dest)


# ---------------------------------------------------------------- message packing (data only, redrawn each rerun)
def _step(call: dict) -> dict:
    a, out = call["args"], call["output"]
    arg = a.get("query") or a.get("artifact_id") or a.get("site_id") or Path(str(a.get("image_path"))).name
    if isinstance(out, dict) and "error" in out:
        detail, state = f"Error: {out['error']}", "error"
    elif call["tool"] == "knowledge_search":
        detail = "\n".join(f"- `{r['chunk_id']}` {r['title']} (score {r['score']})" for r in out["results"])
        detail += f"\n\nModel filter: {out['model_filter']} ({out['model_source']})"
        state = "complete"
    elif call["tool"] == "lookup_incidents":
        detail = out["statement"] + "".join(f"\n- `{m['incident_id']}` {m['date']} {m['warning_code']}: "
                                            f"{m['recorded_finding']} ({m['status']})" for m in out["matches"])
        state = "complete"
    elif call["tool"] == "analyze_panel_image":
        detail = (f"{out.get('equipment_model')} · {out.get('warning_code')} · {out.get('reading_label')} "
                  f"{out.get('reading_value')} · advisory={out.get('advisory_indicator_visible')} · "
                  f"method={out.get('method')} · OCR min conf={out.get('ocr_min_confidence')}")
        state = "complete"
    elif call["tool"] == "lookup_site":
        detail = (f"Registered model {out['registered_model']}, region {out['region']}"
                  + (f"\n\n**Conflict:** {out['conflict_instruction']}" if out.get("model_conflict") else ""))
        state = "complete"
    else:
        detail, state = "```json\n" + json.dumps(out, indent=1, default=str)[:1500] + "\n```", "complete"
    return {"label": f"{call['tool']}: {str(arg)[:70]} ({call['seconds']}s)", "detail": detail, "state": state}


def pack(result) -> dict:
    t = result.trace
    return {
        "id": uuid.uuid4().hex, "role": "assistant", "content": result.answer,
        "seconds": t["seconds"], "steps": [_step(c) for c in t["tool_calls"]],
        "images": result.images,
        "kept": [{"evidence_id": i["evidence_id"], "type": i["type"], "reason": i["reason"]} for i in result.kept],
        "ignored": [{"evidence_id": i["evidence_id"], "type": i["type"], "reason": i["reason"]} for i in result.ignored],
        "resolved": t["resolved"], "flags": t["input_check"]["flags"],
        "fallback": t["fallback_used"], "selector_error": t.get("selector_error"),
        "attempts": len(t["answer_attempts"]),
    }


def draw_assistant(msg: dict) -> None:
    s = msg["seconds"]
    with st.status(f"Gathered and checked evidence in {s} s ({len(msg['steps'])} tool calls)",
                   type="compact", state="complete"):
        for step in msg["steps"]:
            with st.status(step["label"], type="step", state=step["state"]):
                st.markdown(step["detail"])
    if msg["fallback"]:
        st.warning("The generated answer failed validation twice, so a safe template answer is shown.",
                   title="Safe fallback used")
    if msg["flags"]:
        st.caption(f":material/flag: Input flags: {', '.join(msg['flags'])}")
    st.markdown(msg["content"])

    if msg["images"]:
        cols = st.columns(len(msg["images"]))
        for col, img in zip(cols, msg["images"]):
            field = img["evidence_type"] == "field_observation"
            label = (f"Field observation {img['artifact_id'] or '(uploaded photo)'}: what the engineer captured"
                     if field else f"Reference diagram {img['artifact_id']}: layout only, not a live reading")
            with col.container(border=True):
                st.badge("Field photo" if field else "Reference diagram",
                         icon=":material/photo_camera:" if field else ":material/schema:",
                         color="orange" if field else "blue")
                st.image(str(resolve_image(img["path"])), caption=label, alt=label)

    r = msg["resolved"]
    with st.expander(f"Evidence: {len(msg['kept'])} kept, {len(msg['ignored'])} ignored", icon=":material/fact_check:"):
        st.caption(f"Site {r['site_id']} · model used {r['model']} · photo {r['observed_model']} · register "
                   f"{r['registered_model']} · conflict {r['model_conflict']} · codes {r['codes']} · "
                   f"answer attempts {msg['attempts']}"
                   + (f" · selector unavailable: {msg['selector_error']}" if msg["selector_error"] else ""))
        st.markdown("**Kept** (used for the answer)")
        st.dataframe(pd.DataFrame(msg["kept"]), hide_index=True,
                     alt="Evidence items the selector kept, with the reason for each")
        st.markdown("**Ignored** (gathered but not relevant)")
        st.dataframe(pd.DataFrame(msg["ignored"] or [{"evidence_id": "-", "type": "-", "reason": "nothing ignored"}]),
                     hide_index=True, alt="Evidence items the selector ignored, with the reason for each")


# ---------------------------------------------------------------- sidebar: context
st.session_state.setdefault("messages", [])
with st.sidebar:
    st.header(":material/cell_tower: Site context")
    sites = site_options()
    site_labels = ["(none)"] + [f"{r.site_id} · {r.equipment_model} · {r.region}" for r in sites.itertuples()]
    site_label = st.selectbox("Site", site_labels, key="site", index=site_labels.index(
        next(l for l in site_labels if l.startswith("LHR-045"))))
    site_id = None if site_label == "(none)" else site_label.split(" · ")[0]

    source = st.segmented_control("Panel photo", ["None", "Supplied", "Upload"], default="Supplied", key="img_src")
    image_path = None
    if source == "Supplied":
        panels = panel_options()
        choice = st.selectbox("Supplied panel capture", list(panels), key="panel")
        image_path = panels[choice]
    elif source == "Upload":
        up = st.file_uploader("Upload a panel photo", type=["png", "jpg", "jpeg"], key="upload")
        if up is not None:
            if st.session_state.get("upload_id") != up.file_id:
                st.session_state.upload_path = save_upload(up)
                st.session_state.upload_id = up.file_id
            image_path = st.session_state.upload_path
    if image_path:
        st.image(str(resolve_image(image_path)), caption="Photo attached to the next question",
                 alt="Panel photo that will be analysed with the next question")

    st.button("Clear chat", icon=":material/delete_sweep:", width="stretch",
              on_click=lambda: st.session_state.update(messages=[]))
    st.caption("Read-only assistant on FICTIONAL training data. It never contacts anyone, creates tickets or "
               "reads live telemetry. Follow your actual site safety procedures.")

# ---------------------------------------------------------------- main: chat
st.title("Tower site assistant")
st.caption("Advanced RAG + panel OCR/vision + site and incident tools, with evidence selection and safety checks.")

try:
    config.require_api_key()
except Exception as e:
    st.error(str(e), title="GOOGLE_API_KEY missing")
    st.stop()
warm_up()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            draw_assistant(msg)
        else:
            st.markdown(msg["content"])
            if msg.get("context"):
                st.caption(msg["context"])

prompt = st.chat_input("Describe the warning or ask about a site", submit_mode="disable")
run_site, run_image = site_id, image_path

if not st.session_state.messages:
    slot = st.empty()
    picked = slot.pills("Try asking", list(SUGGESTIONS), label_visibility="collapsed", key="suggest")
    if picked:
        prompt, run_site, run_image = SUGGESTIONS[picked]
    if prompt:
        slot.empty()

if prompt:
    context = f"Site: {run_site or 'none'} · photo: {Path(run_image).name if run_image else 'none'}"
    st.session_state.messages.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt, "context": context})
    with st.chat_message("user"):
        st.markdown(prompt)
        st.caption(context)
    with st.chat_message("assistant"):
        from tower_agent.workflow import run
        with st.status(":shimmer[Gathering evidence, selecting, answering, checking]", type="compact"):
            result = run(prompt, site_id=run_site, image_path=run_image)
        st.session_state.messages.append(pack(result))
    st.rerun()
