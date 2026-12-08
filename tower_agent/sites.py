"""Read-only access to the synthetic site register and incident history (TG-06, EM-01, TG-08)."""
from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

from . import config

SITE_ID_RE = re.compile(r"^[A-Z]{3}-\d{3}$")


class LookupError_(ValueError):
    """Invalid or unknown identifiers."""


def normalise_site_id(site_id: str) -> str:
    s = (site_id or "").strip().upper()
    if not SITE_ID_RE.match(s):
        raise LookupError_(f"Invalid site ID format: {site_id!r} (expected e.g. LHR-045).")
    return s


@lru_cache(maxsize=1)
def site_register() -> pd.DataFrame:
    return pd.read_csv(config.SITE_REGISTER, dtype=str)


@lru_cache(maxsize=1)
def incident_history() -> pd.DataFrame:
    return pd.read_csv(config.INCIDENT_HISTORY, dtype=str).fillna("")


def lookup_site(site_id: str, observed_model: str | None = None) -> dict:
    sid = normalise_site_id(site_id)
    reg = site_register()
    row = reg[reg.site_id == sid]
    if row.empty:
        raise LookupError_(f"Site {sid} is not in the supplied site register.")
    r = row.iloc[0].to_dict()
    result = {
        "evidence_type": "site_register_record",
        "site_id": sid, "region": r["region"], "registered_model": r["equipment_model"],
        "asset_id": r["asset_id"], "site_type": r["site_type"],
        "limitation": "The register records the installed model; it is not live status (EM-01).",
    }
    if observed_model:
        obs = observed_model.strip().upper()
        result["observed_model"] = obs
        result["model_conflict"] = obs != r["equipment_model"]
        if result["model_conflict"]:
            result["conflict_instruction"] = (
                f"The register lists {r['equipment_model']} for {sid} but the submitted image shows {obs}. "
                "Identify the conflict and request verification; do not assume either is correct (EM-01, TG-08). "
                "Any interpretation of the warning must be stated as conditional on the model.")
    return result


def lookup_incidents(site_id: str, warning_code: str | None = None, equipment_model: str | None = None) -> dict:
    sid = normalise_site_id(site_id)
    if sid not in set(site_register().site_id):
        raise LookupError_(f"Site {sid} is not in the supplied site register.")
    code = warning_code.strip().upper() if warning_code else None
    if code and code not in config.WARNING_CODES:
        raise LookupError_(f"Unknown warning code {code!r}; known codes: {', '.join(config.WARNING_CODES)}.")
    model = equipment_model.strip().upper() if equipment_model else None

    inc = incident_history()
    at_site = inc[inc.site_id == sid]
    matches = at_site
    if code:
        matches = matches[matches.warning_code == code]
    if model:
        matches = matches[matches.equipment_model == model]
    matches = matches.sort_values("observed_date")

    records = [{
        "incident_id": m["incident_id"], "date": m["observed_date"], "equipment_model": m["equipment_model"],
        "warning_code": m["warning_code"], "recorded_reading": m["recorded_reading"] or None,
        "recorded_finding": m["recorded_finding"], "resolution_summary": m["resolution_summary"], "status": m["status"],
    } for _, m in matches.iterrows()]

    criteria = " / ".join(x for x in [sid, model, code] if x)
    return {
        "evidence_type": "historical_record",
        "criteria": criteria,
        "match_count": len(records),
        "matches": records,
        "other_records_at_site": int(len(at_site) - len(records)),
        "statement": (f"{len(records)} matching record(s) for {criteria} in the supplied dataset." if records else
                      f"No matching record for {criteria} in the supplied dataset. This does not mean it has never occurred."),
        "limitation": ("Historical findings are not confirmed explanations of a new incident, and historical "
                       "closure does not establish resolution of a new complaint (TG-06, SOP-09)."),
    }
