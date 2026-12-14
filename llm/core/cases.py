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

SCHEMA_VERSION = "0.2"            # base format: synthetic seed and the MIMIC case builder write this
ENRICHED_SCHEMA_VERSION = "0.3"   # base format plus the fields of the local LLM step (scripts/23_llm_enrich.py)
SUPPORTED_VERSIONS = {SCHEMA_VERSION, ENRICHED_SCHEMA_VERSION}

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
# Owner decisions per finding type, from "Closed when" in B2 and the B3 example decisions.
# Screen 4 records them, screen 1 counts them: both import these, so the texts cannot drift apart.
ADDENDUM_WRITTEN = "Addendum written"
NO_ADDENDUM = "No addendum needed"
OWNER_DECISIONS = {
    "report_discrepancy": [ADDENDUM_WRITTEN, NO_ADDENDUM],
    "pending_images": [ADDENDUM_WRITTEN, NO_ADDENDUM],
    "clinical_history_missing": [ADDENDUM_WRITTEN, NO_ADDENDUM],
    "follow_up": ["Examination has taken place", "Examination deliberately cancelled"],
    "communication": ["Communication documented"],
    "planned_correlation": ["Correlation documented"],
}
# Finding types where screen 4 asks "Is an addendum needed?" (B4 steps 1 to 3)
ADDENDUM_LANES = {"report_discrepancy", "pending_images", "clinical_history_missing"}

# Screen 4, original reader (B4): "no addendum" reasons and the catalogue categories, in the B4 order
# (the nine main types first, "Other" last). Screen 4 shows this order in its help table and the
# categories alphabetically (with "Other" last) in the dropdowns.
NO_ADDENDUM_REASONS = {
    "correct_as_signed": "Report correct as signed",
    "disagree": "Disagree with the finding",
    "already_addressed": "Already addressed",
    "other": "Other",
}
ADDENDUM_CATEGORIES = [
    "Pathology correlation", "Laterality", "Dictation", "Correction", "Comparison with prior study",
    "Clinical information", "Added finding", "Recommendation", "Communication", "Attending agreement",
    "Technique or protocol", "Exam or patient data", "Administrative", "Images reprocessed", "Other",
]
YES_NO_UNSURE = {"yes", "no", "unsure"}
CHANGE_PROMPTS = {"checklist", "u1", "own_reconsideration", "other"}
FINAL_OUTCOMES = {"no_issue", "findings"}
OWNER_STATUSES = {"open", "resolved"}

# Fields the reviewer must never see (workflow, section 4). ground_truth (MIMIC mode: whether an addendum was
# written later) is for the replay and the KPIs only. checklist_dropped and llm_run are internal records of the
# LLM step (points that failed a check, run settings).
HIDDEN_FROM_REVIEWER = ("selection", "ground_truth", "checklist_dropped", "llm_run")

# --- Fields of the LLM step (format 0.3, see docs/case_format.md) ------------------------------------
# A 0.3 case has all of them; a 0.2 case has none. Screens 1, 2 and 4 do not use them.
LLM_FIELDS = ("text_source", "checklist_status", "checklist_dropped", "report_data", "llm_run")
# Text the LLM read, by data mode. MIMIC mode must use the cleaned text (rule R1): the raw text can contain
# inline addenda, which were not available at signing. The case builder refuses any other text.
TEXT_SOURCE_BY_MODE = {"synthetic": "synthetic", "public": "public_original", "mimic": "text_clean_R1"}
# Status of one checklist item in one case. "not_applicable": no rule trigger, the item was not asked;
# "no_concern": asked, nothing found; "error": asked, but no valid answer. An error is shown as
# "check not available", never as "no concern".
ITEM_STATUSES = {"points", "no_concern", "not_applicable", "error"}
WORDING = {"template", "llm", "template_fallback"}
REPORT_DATA_SOURCES = {"llm", "flag", "rule", "system", "not_recorded"}
REVIEWER_ACTIONS = {"correct", "change"}
CHECKABLE_SOURCES = {"llm", "flag"}   # report data the reviewer can confirm or correct (B6, section 3)
# Report data panel (B6, sections 3 and 5): allowed values, or the type of the value.
REPORT_DATA_VARIABLES = {
    "clinical_history": {"absent", "brief", "sufficient"},
    "comparison_status": {"done", "none", "pending", "requested", "not_stated"},
    "contrast_stated": {"with", "without", "not_stated"},
    "announced_addendum": bool,
    "side_mentions": int,
    "time_block": str,
    "earlier_exams": int,
    # not in MIMIC: source "not_recorded" there (the data a hospital would add, B6)
    "reporting_radiologist": str,
    "trainee_involved": bool,
    "workload": int,
    "subspecialty": str,
    "speech_recognition": bool,
    "contrast_given": bool,
    "outside_images_arrival": str,
}
LLM_RUN_KEYS = ("run_id", "model", "digest", "at", "prompt_versions", "purpose")
LLM_PURPOSES = {"demo", "analysis"}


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


def _check_point_extras(item: dict, text: str, cid: str, iid) -> None:
    """Optional fields of a checklist point written by the LLM step (format 0.3)."""
    span = item.get("span")
    if span is not None:
        ok = (isinstance(span, list) and len(span) == 2 and all(isinstance(x, int) for x in span)
              and 0 <= span[0] < span[1] <= len(text) and text[span[0]:span[1]] == item.get("quote"))
        _need(ok, cid, f"checklist {iid}: span does not match the quote")
    _need(item.get("wording") in WORDING | {None}, cid, f"checklist {iid}: bad wording")
    occ = item.get("occurrences")
    _need(occ is None or (isinstance(occ, int) and occ >= 1), cid, f"checklist {iid}: bad occurrences")
    _need(item.get("slots") is None or isinstance(item.get("slots"), dict), cid, f"checklist {iid}: bad slots")
    trig = item.get("triggers")
    _need(trig is None or (isinstance(trig, list) and all(isinstance(t, str) for t in trig)), cid,
          f"checklist {iid}: bad triggers")


def _check_llm_fields(case: dict, cid: str, text: str) -> None:
    """Fields of format 0.3: present in a 0.3 case, absent in a 0.2 case."""
    if case["schema_version"] == SCHEMA_VERSION:
        extra = [k for k in LLM_FIELDS if k in case]
        _need(not extra, cid, f"{', '.join(extra)}: only in format {ENRICHED_SCHEMA_VERSION}")
        return
    for key in LLM_FIELDS:
        _need(key in case, cid, f"missing field '{key}' (format {ENRICHED_SCHEMA_VERSION})")

    mode = case["data_mode"]
    _need(case["text_source"] == TEXT_SOURCE_BY_MODE.get(mode), cid,
          f"text_source must be '{TEXT_SOURCE_BY_MODE.get(mode)}' in {mode} mode")
    if mode == "mimic":
        note = case["selection"].get("note_id")
        _need(isinstance(note, str) and bool(note.strip()), cid, "mimic cases need selection.note_id")

    status = case["checklist_status"]
    _need(isinstance(status, dict) and set(status) == set(CHECKLIST_ITEMS), cid,
          "checklist_status needs exactly the seven checklist items")
    counts = {k: 0 for k in CHECKLIST_ITEMS}
    for p in case["checklist"]:
        counts[p["item"]] += 1
    for item, st in status.items():
        _need(isinstance(st, dict) and st.get("status") in ITEM_STATUSES, cid, f"checklist_status {item}: bad")
        _need((st["status"] == "points") == (counts[item] > 0), cid,
              f"checklist_status {item}: '{st['status']}' does not match {counts[item]} point(s)")
        if st["status"] == "error":
            _need(bool(st.get("reason")), cid, f"checklist_status {item}: error needs a reason")

    dropped = case["checklist_dropped"]
    _need(isinstance(dropped, list), cid, "checklist_dropped must be a list")
    for d in dropped:
        _need(isinstance(d, dict) and d.get("item") in CHECKLIST_ITEMS and bool(d.get("reason")), cid,
              "checklist_dropped: item and reason")

    rd = case["report_data"]
    _need(isinstance(rd, dict), cid, "report_data must be an object")
    for var, v in rd.items():
        spec = REPORT_DATA_VARIABLES.get(var)
        _need(spec is not None, cid, f"report_data: unknown variable '{var}'")
        _need(isinstance(v, dict) and v.get("source") in REPORT_DATA_SOURCES, cid, f"report_data {var}: bad source")
        value = v.get("value")
        if v["source"] == "not_recorded":
            _need(value is None, cid, f"report_data {var}: not_recorded has no value")
        elif isinstance(spec, set):
            _need(value in spec, cid, f"report_data {var}: value not allowed")
        else:
            _need(isinstance(value, spec) and not (spec is int and isinstance(value, bool)), cid,
                  f"report_data {var}: value must be {spec.__name__}")
        quote = v.get("quote")
        _need(quote is None or quote in text, cid, f"report_data {var}: quote not found in report_text")
        act = v.get("reviewer_action")
        _need(act is None or (isinstance(act, dict) and act.get("action") in REVIEWER_ACTIONS), cid,
              f"report_data {var}: bad reviewer_action")
        if act is not None:
            _need(v["source"] in CHECKABLE_SOURCES, cid, f"report_data {var}: only LLM and flag values are checked")
        if act is not None and act["action"] == "change":
            new = act.get("value")
            ok = new in spec if isinstance(spec, set) else (isinstance(new, spec)
                                                            and not (spec is int and isinstance(new, bool)))
            _need(ok, cid, f"report_data {var}: changed value not allowed")

    run = case["llm_run"]
    _need(isinstance(run, dict) and all(k in run for k in LLM_RUN_KEYS), cid,
          f"llm_run needs {', '.join(LLM_RUN_KEYS)}")
    _need(run["purpose"] in LLM_PURPOSES, cid, "llm_run.purpose must be demo or analysis")

    u1 = case["u1"]
    if u1 is not None:
        _need(isinstance(u1, dict) and isinstance(u1.get("text"), str) and u1.get("wording") in WORDING, cid,
              "u1 needs text and wording")


def _check_owner_review(rev, f: dict, cid: str, fid) -> None:
    """Optional record of the original reader's steps on screen 4 (B4 section 7, B5 section 6)."""
    if rev is None:
        return
    _need(isinstance(rev, dict) and isinstance(rev.get("addendum_needed"), bool), cid,
          f"finding {fid}: owner_review needs addendum_needed")
    _need(f.get("owner_status") == "resolved", cid, f"finding {fid}: owner_review only on a resolved finding")
    _need(rev.get("route") in SELECTION_SOURCES | {None}, cid, f"finding {fid}: bad owner_review.route")
    if not rev["addendum_needed"]:
        _need(rev.get("no_reason") in NO_ADDENDUM_REASONS, cid, f"finding {fid}: bad owner_review.no_reason")
        if rev["no_reason"] == "other":
            _need(bool((rev.get("no_reason_text") or "").strip()), cid, f"finding {fid}: no_reason_text missing")
        _need(rev.get("catalogue") is None and rev.get("draft") is None, cid,
              f"finding {fid}: no catalogue or draft after 'no addendum'")
        return
    cat = rev.get("catalogue")
    _need(isinstance(cat, dict) and cat.get("main_reason") in ADDENDUM_CATEGORIES, cid,
          f"finding {fid}: catalogue needs a main_reason")
    _need(cat.get("second_reason") in set(ADDENDUM_CATEGORIES) | {None}, cid, f"finding {fid}: bad second_reason")
    if cat["main_reason"] == "Other":
        _need(bool((cat.get("own_label") or "").strip()), cid, f"finding {fid}: own_label missing")
    _need(cat.get("available_at_signing") in {True, False, None}, cid, f"finding {fid}: bad available_at_signing")
    _need(isinstance(cat.get("announced"), bool), cid, f"finding {fid}: catalogue needs announced")
    _need(cat.get("changes_management") in YES_NO_UNSURE | {None}, cid, f"finding {fid}: bad changes_management")
    _need(isinstance(rev.get("draft"), dict), cid, f"finding {fid}: owner_review needs the draft record")


def validate_case(case: dict) -> None:
    """Raise CaseFormatError if the case breaks the contract in case_format.md."""
    cid = case.get("case_id", "<no case_id>")
    required = ["schema_version", "case_id", "data_mode", "exam_type", "exam_date",
                "report_text", "selection", "status", "assigned_reviewer", "rule_flags",
                "checklist", "u1", "blind_verdict", "findings", "final_outcome",
                "outcome_changed", "change_reason", "clinical_check", "timestamps", "history"]
    for key in required:
        _need(key in case, cid, f"missing field '{key}'")

    _need(case["schema_version"] in SUPPORTED_VERSIONS, cid, "unknown schema_version")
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
        _check_point_extras(item, text, cid, iid)

    _check_llm_fields(case, cid, text)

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
        _check_owner_review(f.get("owner_review"), f, cid, fid)  # optional field: missing counts as null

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