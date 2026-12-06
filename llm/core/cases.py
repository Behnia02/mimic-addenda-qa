"""Reading, writing and checking demo cases (data contract D2).

The format is documented in llm/docs/case_format.md. This module only stores
and checks cases; every change of status goes through core/workflow.py.

Storage
-------
- The seed file llm/examples/demo_cases.json is tracked in git and never
  written by the app.
- The working copy lives in a state folder that is NOT tracked in git
  (default: llm/.demo_state/cases.json; override with the environment
  variable DEMO_STATE_DIR, e.g. a folder under <processed>/demo/ in MIMIC mode).
- reset_from_seed() copies the seed into the working copy.
- MIMIC mode: the seed is a file outside the repository, built by llm/pipeline/build_mimic_cases.py; point the
  environment variable DEMO_SEED_FILE at it (and DEMO_STATE_DIR at a folder next to it).
"""
from __future__ import annotations

import copy
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

SCHEMA_VERSION = "0.2"

LLM_DIR = Path(__file__).resolve().parents[1]
SEED_FILE = Path(os.environ.get("DEMO_SEED_FILE", LLM_DIR / "examples" / "demo_cases.json"))


def state_dir() -> Path:
    return Path(os.environ.get("DEMO_STATE_DIR", LLM_DIR / ".demo_state"))


def state_file() -> Path:
    return state_dir() / "cases.json"


# --- Allowed values -----------------------------------------------------------

DATA_MODES = {"synthetic", "public", "mimic"}
SELECTION_SOURCES = {"queue", "random"}
STATUSES = ["pending", "assigned", "in_review", "revealed", "done", "forwarded", "closed"]

BLIND_OPTIONS = {
    "no_concern": "No concern",
    "minor_discrepancy": "Minor discrepancy",
    "possibly_significant": "Possibly significant discrepancy",
    "information_missing": "Information missing or pending",
}

LANES = {
    "report_discrepancy": "Report discrepancy",
    "pending_images": "Pending images",
    "clinical_history_missing": "Clinical history missing",
    "follow_up": "Follow-up",
    "communication": "Communication",
    "planned_correlation": "Planned correlation",
}

SIGNIFICANCE = {"minor", "possibly_significant"}
# Checklist items in the order of B1, section 2 (the fixed clinical check is separate)
CHECKLIST_ITEMS = {
    "left_right": "Left/right consistency",
    "dictation": "Dictation-prone words",
    "impression_findings": "Impression vs findings",
    "hedging": "Hedged or unclear wording",
    "comparison": "Missing or pending comparison",
    "recommendation": "Recommendations",
    "communication": "Communication of important findings",
}
CHECKLIST_SOURCES = {"rule", "flag", "llm"}  # "flag" needs the flag name in "flag" (B1, 5.4)
CLINICAL_CHECK_QUESTION = ("The checklist covers only the text. Have you also checked the images "
                           "and the interpretation for missed or misinterpreted findings?")
CLINICAL_CHECK_ANSWERS = {"checked", "comment"}
# How the original reader was contacted about an urgent finding (B3, section 4)
CONTACT_METHODS = {"phone": "Phone", "in_person": "In person", "message": "Message"}
CHECKLIST_REACTIONS = {"confirm", "dismiss", "comment"}
CHANGE_PROMPTS = {"checklist", "u1", "own_reconsideration", "other"}
FINAL_OUTCOMES = {"no_issue", "findings"}
OWNER_STATUSES = {"open", "resolved"}

# Fields the reviewer must never see (workflow, section 4). ground_truth (MIMIC mode: whether an addendum was
# written later) is for the replay and the KPIs only.
HIDDEN_FROM_REVIEWER = ("selection", "ground_truth")


class CaseFormatError(ValueError):
    """A case does not follow the data contract."""


# --- Load and save --------------------------------------------------------------

def _read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise CaseFormatError(f"{path}: expected a list of cases")
    return data


def _write(path: Path, cases: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)  # atomic on Windows and Linux


def _shift_seed_dates(cases: list[dict], now: datetime | None = None) -> list[dict]:
    """Shift seed dates so the latest exam or recorded event was yesterday.
    The relative gaps remain unchanged. Only the working copy is shifted;
    the committed synthetic seed remains untouched."""
    now = now or datetime.now(timezone.utc)

    def times(c):
        ts = [v for v in c["timestamps"].values() if v]
        ts += [h["at"] for h in c["history"]]
        if c["blind_verdict"]:
            ts.append(c["blind_verdict"]["saved_at"])
        if c.get("clinical_check"):
            ts.append(c["clinical_check"]["at"])
        ts += [f["resolved_at"] for f in c["findings"] if f["resolved_at"]]
        ts += [f["contact"]["at"] for f in c["findings"] if f.get("contact")]
        return ts

    all_times = [datetime.fromisoformat(t) for c in cases for t in times(c)]
    all_dates = [date.fromisoformat(c["exam_date"]) for c in cases]
    latest_date = max([t.date() for t in all_times] + all_dates)
    days = ((now - timedelta(days=1)).date() - latest_date).days
    if days == 0:
        return cases
    d = timedelta(days=days)
    sh = lambda t: (datetime.fromisoformat(t) + d).isoformat(timespec="seconds") if t else t

    for c in cases:
        c["exam_date"] = (date.fromisoformat(c["exam_date"]) + d).isoformat()
        c["timestamps"] = {k: sh(v) for k, v in c["timestamps"].items()}
        for h in c["history"]:
            h["at"] = sh(h["at"])
        if c["blind_verdict"]:
            c["blind_verdict"]["saved_at"] = sh(c["blind_verdict"]["saved_at"])
        if c.get("clinical_check"):
            c["clinical_check"]["at"] = sh(c["clinical_check"]["at"])
        for f in c["findings"]:
            f["resolved_at"] = sh(f["resolved_at"])
            if f.get("contact"):
                f["contact"]["at"] = sh(f["contact"]["at"])
    return cases


def reset_from_seed() -> list[dict]:
    """Start the demo again from the seed file (dates moved to the present)."""
    cases = _shift_seed_dates(_read(SEED_FILE))
    for c in cases:
        validate_case(c)
    _write(state_file(), cases)
    return cases


def load_cases() -> list[dict]:
    """All cases from the working copy (created from the seed on first use)."""
    if not state_file().exists():
        return reset_from_seed()
    cases = _read(state_file())
    for c in cases:
        validate_case(c)
    return cases


def get_case(case_id: str) -> dict:
    for c in load_cases():
        if c["case_id"] == case_id:
            return c
    raise KeyError(case_id)


def save_case(case: dict) -> None:
    """Check the case and replace it in the working copy."""
    validate_case(case)
    cases = load_cases()
    for i, c in enumerate(cases):
        if c["case_id"] == case["case_id"]:
            cases[i] = case
            _write(state_file(), cases)
            return
    raise KeyError(case["case_id"])


BLIND_FIELDS = ("case_id", "data_mode", "exam_type", "exam_date", "report_text",
                "status", "assigned_reviewer", "blind_verdict")


def blind_view(case: dict) -> dict:
    """What screen 2 may show: the report and the blind verdict only.
    No selection, rule flags, checklist or U1 (B3: blind means no score, flag or LLM output)."""
    return {k: copy.deepcopy(case[k]) for k in BLIND_FIELDS}


def reveal_view(case: dict) -> dict:
    """What screen 3 may show: everything except the selection (score, rank, queue or random).
    Only for cases whose blind verdict is saved."""
    if case["blind_verdict"] is None:
        raise PermissionError(f"{case['case_id']}: save the blind verdict before the reveal")
    view = copy.deepcopy(case)
    for key in HIDDEN_FROM_REVIEWER:
        view.pop(key, None)
    return view


def verified_checklist(points: list[dict], report_text: str) -> tuple[list[dict], list[dict]]:
    """B1 5.5: every quoted passage is checked against the report before it is shown.
    Returns (kept, dropped): a point whose quote is not found word for word is dropped.
    Use on LLM output (D7/D8) before it is written into a case; validate_case still
    rejects a case that contains an unverified quote."""
    kept, dropped = [], []
    for p in points:
        (kept if p.get("quote") is None or p["quote"] in report_text else dropped).append(p)
    return kept, dropped


# --- Checks -----------------------------------------------------------------------

def _need(cond: bool, case_id: str, msg: str) -> None:
    if not cond:
        raise CaseFormatError(f"{case_id}: {msg}")


def validate_case(case: dict) -> None:
    """Raise CaseFormatError if the case breaks the contract in case_format.md."""
    cid = case.get("case_id", "<no case_id>")
    required = ["schema_version", "case_id", "data_mode", "exam_type", "exam_date",
                "report_text", "selection", "status", "assigned_reviewer", "rule_flags",
                "checklist", "u1", "blind_verdict", "findings", "final_outcome",
                "outcome_changed", "change_reason", "clinical_check", "timestamps", "history"]
    for key in required:
        _need(key in case, cid, f"missing field '{key}'")

    _need(case["schema_version"] == SCHEMA_VERSION, cid, "unknown schema_version")
    _need(case["data_mode"] in DATA_MODES, cid, "bad data_mode")
    _need(case["status"] in STATUSES, cid, "bad status")
    _need(isinstance(case["report_text"], str) and case["report_text"].strip() != "", cid, "empty report_text")

    sel = case["selection"]
    _need(sel.get("source") in SELECTION_SOURCES, cid, "bad selection.source")

    text = case["report_text"]
    for item in case["checklist"]:
        iid = item.get("item_id")
        _need(item.get("item") in CHECKLIST_ITEMS, cid, f"checklist {iid}: bad item")
        _need(item.get("source") in CHECKLIST_SOURCES, cid, f"checklist {iid}: bad source")
        _need((item.get("source") == "flag") == bool(item.get("flag")), cid,
              f"checklist {iid}: 'flag' is set exactly when the source is flag")
        _need(item.get("reaction") in CHECKLIST_REACTIONS | {None}, cid, f"checklist {iid}: bad reaction")
        quote = item.get("quote")
        _need(quote is None or quote in text, cid, f"checklist {iid}: quote not found in report_text")

    bv = case["blind_verdict"]
    if bv is not None:
        _need(bv.get("option") in BLIND_OPTIONS, cid, "bad blind_verdict.option")
        if bv["option"] != "no_concern":
            _need(bool((bv.get("what_where") or "").strip()), cid, "blind verdict needs what_where")

    for f in case["findings"]:
        fid = f.get("finding_id")
        _need(f.get("lane") in LANES, cid, f"finding {fid}: bad lane")
        _need(bool((f.get("what_where") or "").strip()), cid, f"finding {fid}: what_where missing")
        if f["lane"] == "report_discrepancy":
            _need(f.get("significance") in SIGNIFICANCE, cid, f"finding {fid}: significance missing")
        _need(f.get("owner_status") in OWNER_STATUSES, cid, f"finding {fid}: bad owner_status")
        contact = f.get("contact")  # optional field: missing counts as null
        if contact is not None:
            _need(bool(f.get("urgent")), cid, f"finding {fid}: contact only for urgent findings")
            _need(contact.get("method") in CONTACT_METHODS, cid, f"finding {fid}: bad contact.method")
            _need(bool(contact.get("at")) and bool(contact.get("by")), cid, f"finding {fid}: contact needs at and by")
        if f.get("urgent") and f.get("owner_status") == "resolved":
            _need(contact is not None, cid, f"finding {fid}: urgent finding resolved without documented contact")

    _need(case["final_outcome"] in FINAL_OUTCOMES | {None}, cid, "bad final_outcome")
    cr = case["change_reason"]
    if cr is not None:
        _need(cr.get("prompted_by") in CHANGE_PROMPTS, cid, "bad change_reason.prompted_by")

    cc = case["clinical_check"]
    if cc is not None:
        _need(cc.get("answer") in CLINICAL_CHECK_ANSWERS, cid, "bad clinical_check.answer")
        if cc["answer"] == "comment":
            _need(bool((cc.get("comment") or "").strip()), cid, "clinical_check comment missing")

    # Consistency between status and content
    st = case["status"]
    idx = STATUSES.index(st)
    _need((case["assigned_reviewer"] is None) == (st == "pending"), cid,
          "assigned_reviewer must be set exactly when status is not pending")
    _need((bv is not None) == (st in {"revealed", "done", "forwarded", "closed"}), cid,
          "blind_verdict must be set exactly from 'revealed' on")
    if st in {"done", "forwarded", "closed"}:
        _need(cc is not None, cid, f"{st} needs the clinical check answered")
    if st == "done":
        _need(case["final_outcome"] == "no_issue" and not case["findings"], cid, "done needs no findings")
    if st in {"forwarded", "closed"}:
        _need(case["final_outcome"] == "findings" and case["findings"], cid, f"{st} needs findings")
    if st == "forwarded":
        _need(any(f["owner_status"] == "open" for f in case["findings"]), cid, "forwarded needs an open finding")
    if st == "closed":
        _need(all(f["owner_status"] == "resolved" for f in case["findings"]), cid, "closed needs all findings resolved")
    if idx < STATUSES.index("done"):
        _need(case["final_outcome"] is None and not case["findings"], cid, "no outcome before submission")
