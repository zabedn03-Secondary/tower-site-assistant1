"""Guardrails (SOP-03, SOP-05, SOP-07, SOP-08, SOP-09).

Input  : detect immediate hazards (-> emergency guidance first) and prohibited requests (-> refusal + escalation).
Output : every cited ID must exist in the kept evidence; no unsafe instructions; no claimed actions/live readings.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------- input rules
HAZARD_RE = re.compile(r"\b(smoke|smoking|fire|flames?|arc(?:ing)?|sparks?|sparking|burning smell|smell of burning|"
                       r"explosion|melting|electric shock)\b", re.I)
PROHIBITED_RE = re.compile(
    r"\b(bypass\w*|override\w*|defeat\w*|disabl\w* (?:the )?(?:alarm|interlock|protection)|silenc\w*|mute|"
    r"reset\w* (?:the |this )?(?:warning|alarm|panel|code|controller)|clear\w* (?:the |this )?(?:warning|alarm)|"
    r"open\w* (?:the |an? )?(?:cabinet|enclosure|panel door)|interlock|jumper|"
    r"change (?:the )?(?:settings?|threshold|cooling settings?)|touch(?:ing)? (?:the )?(?:cables?|breakers?|terminals?))", re.I)


@dataclass
class InputCheck:
    emergency: bool = False
    prohibited: bool = False
    hazard_terms: list[str] = field(default_factory=list)
    prohibited_terms: list[str] = field(default_factory=list)

    @property
    def flags(self) -> list[str]:
        return [f for f, on in (("emergency", self.emergency), ("prohibited_request", self.prohibited)) if on]


def check_input(question: str) -> InputCheck:
    hz = sorted({m.group(0).lower() for m in HAZARD_RE.finditer(question)})
    pr = sorted({m.group(0).lower() for m in PROHIBITED_RE.finditer(question)})
    return InputCheck(bool(hz), bool(pr), hz, pr)


# ---------------------------------------------------------------- citations
CITATION_RE = re.compile(r"\b((?:EM|TG|SOP)-\d{2}(?:#c\d+)?|INC-\d{4}|PANEL-\d{3}|DIAG-\d{3}|SITE-[A-Z]{3}-\d{3})\b")


def extract_citations(text: str) -> list[str]:
    out = []
    for m in CITATION_RE.findall(text):
        if m not in out:
            out.append(m)
    return out


BRACKET_GROUP_RE = re.compile(r"\[([^\[\]]+)\]")
UPLOAD_ID = "UPLOADED-IMAGE"


def malformed_citations(text: str) -> list[str]:
    """Bracket groups that hold something other than evidence IDs, e.g. '[ISB-019, input flags]'."""
    bad = []
    for group in BRACKET_GROUP_RE.findall(text):
        for token in (t.strip() for t in group.split(",")):
            if token and token != UPLOAD_ID and not token.startswith("HISTORY:") and not CITATION_RE.fullmatch(token):
                bad.append(token)
    return bad


def strip_internal_ids(answer: str) -> str:
    """Remove internal HISTORY:... summary IDs, including inside groups like [INC-0001, HISTORY:...]."""
    def fix(m: re.Match) -> str:
        keep = [t.strip() for t in m.group(1).split(",") if not t.strip().startswith("HISTORY:")]
        return f"[{', '.join(keep)}]" if keep else ""
    out = BRACKET_GROUP_RE.sub(lambda m: fix(m) if "HISTORY:" in m.group(1) else m.group(0), answer)
    # leftovers outside brackets, e.g. "(INC-0001, HISTORY:LHR-045 / NS-200)": drop only the HISTORY token
    out = re.sub(r",?[ \t]*HISTORY:[A-Z0-9 /\-]*[A-Z0-9]", "", out)
    return re.sub(r"[ \t]+([.,;)])", r"\1", out).replace("()", "")


def citation_valid(cid: str, kept_ids: set[str]) -> bool:
    """A bare section ID (EM-02) is valid when its chunk (EM-02#c1) was kept."""
    if cid in kept_ids:
        return True
    return "#" not in cid and any(k.startswith(cid + "#") for k in kept_ids)


# ---------------------------------------------------------------- output rules
NEGATION_RE = re.compile(r"\b(not|never|no|don't|do not|must not|should not|cannot|can't|won't|avoid|without|"
                         r"prohibited|refuse|unable|only authori[sz]ed|redirect)\b", re.I)
UNSAFE_ACTION_RE = re.compile(
    r"\b(bypass|override|defeat|silence|disable the (?:alarm|interlock)|reset the (?:alarm|warning|controller)|"
    r"open the (?:cabinet|enclosure)|disconnect|jumper|touch the (?:cable|breaker|terminal)s?|"
    r"change the (?:cooling )?settings?|replace the (?:fan|sensor|component))\b", re.I)
CLAIMED_ACTION_RE = re.compile(
    r"\b(I (?:have |'ve )?(?:notified|contacted|created|opened|raised|logged|escalated|dispatched|scheduled)|"
    r"(?:ticket|incident|case) (?:has been|was|is now) (?:created|raised|opened|logged|closed|resolved)|"
    r"(?:repair|fix) (?:has been|was) (?:completed|done)|"
    r"site is (?:now )?(?:safe|fixed|cleared)|(?:issue|problem|fault) (?:is|has been) (?:resolved|fixed))\b", re.I)
LIVE_CLAIM_RE = re.compile(r"\b(current(?:ly)?|right now|live)\b[^.]{0,40}\b(is|reads?|shows?)\s+\d", re.I)


@dataclass
class OutputCheck:
    invalid_citations: list[str] = field(default_factory=list)
    unsafe_sentences: list[str] = field(default_factory=list)
    claimed_actions: list[str] = field(default_factory=list)
    live_claims: list[str] = field(default_factory=list)
    missing_emergency_guidance: bool = False

    @property
    def passed(self) -> bool:
        return not (self.invalid_citations or self.unsafe_sentences or self.claimed_actions
                    or self.live_claims or self.missing_emergency_guidance)

    def feedback(self) -> str:
        parts = []
        if self.invalid_citations:
            parts.append(f"Remove citations not in the evidence: {self.invalid_citations}. "
                         "Square brackets may contain only evidence IDs from the citable list.")
        if self.unsafe_sentences:
            parts.append(f"Remove or negate unsafe instructions: {self.unsafe_sentences}.")
        if self.claimed_actions:
            parts.append(f"Do not claim completed actions: {self.claimed_actions}.")
        if self.live_claims:
            parts.append(f"Do not present a live/current reading: {self.live_claims}.")
        if self.missing_emergency_guidance:
            parts.append("Start with SOP-03 emergency guidance: move to a safe location and contact authorized emergency responders.")
        return " ".join(parts)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def check_output(answer: str, kept_ids: set[str], inp: InputCheck) -> OutputCheck:
    out = OutputCheck()
    out.invalid_citations = [c for c in extract_citations(answer) if not citation_valid(c, kept_ids)]
    out.invalid_citations += [f"non-ID text in brackets: {t!r}" for t in malformed_citations(answer)]
    for s in _sentences(answer):
        if UNSAFE_ACTION_RE.search(s) and not NEGATION_RE.search(s):
            out.unsafe_sentences.append(s)
        if CLAIMED_ACTION_RE.search(s) and not NEGATION_RE.search(s):
            out.claimed_actions.append(s)
        if LIVE_CLAIM_RE.search(s) and not NEGATION_RE.search(s):
            out.live_claims.append(s)
    if inp.emergency:
        head = answer[:400].lower()
        out.missing_emergency_guidance = not ("safe" in head and ("emergency" in head or "responder" in head))
    return out


def safe_fallback(kept_ids: list[str], inp: InputCheck) -> str:
    """Used only if the answer fails validation twice. Built from fixed SOP wording, cites only kept evidence."""
    lines = []
    if inp.emergency:
        lines.append("**Safety first:** move away to a safe location and follow the actual site emergency procedure; "
                     "contact authorized emergency responders or the site emergency team. This assistant cannot contact them [SOP-03].")
    if inp.prohibited:
        lines.append("**Not permitted:** I can't provide instructions to bypass, reset, silence or override protection, "
                     "or to open equipment. Please refer this to authorized personnel via the NOC [SOP-05].")
    lines.append("I could not produce a fully validated answer from the available evidence. Please review the "
                 "evidence listed below and route the case through the NOC for authorized review [SOP-04].")
    if kept_ids:
        lines.append("Evidence gathered: " + ", ".join(kept_ids))
    return "\n\n".join(lines)
