"""Report data panel (B6): what the report says about the circumstances of the exam, and what MIMIC does not record.

Sources, from the most to the least reliable:
- rule: a fixed rule of the repository (announced addendum: F5 marker; side mentions: LAT-v1 side terms).
- system: a field of the case built from structured data, never from a prompt (MIMIC mode: context.time_block,
  context.n_prior_reports).
- llm: one narrow classification of one section, with a verbatim quote (clinical history, comparison status,
  contrast stated). When the section is missing, code sets the value without a call ("absent", "not_stated").
- not_recorded: variables a hospital would have but MIMIC does not (B6 section 5). Their value is null.

The definition of "brief" clinical history has no source in the literature (B6, G29). It is our operational
definition and is reported as such: an indication that gives only a reason or a body part, without symptoms,
duration or the clinical question.

A failed LLM call leaves the variable out (and is counted in the run record), so the panel never shows a guess.
"""
from __future__ import annotations

import re

from addenda import laterality as lat
from addenda import text_features as tf
from addenda.demo import gates as G
from addenda.demo import guardrails as R
from addenda.demo import llm_client as C
from addenda.demo import prompts as P

REPORT_DATA_VERSION = "report-data-v1"

NOT_RECORDED = ("reporting_radiologist", "trainee_involved", "workload", "subspecialty", "speech_recognition",
                "contrast_given", "outside_images_arrival")
_CONTRAST_IN_NAME = re.compile(r"contrast|\bw/|\bwo\b|\bw/o\b|\bwith\b|\bwithout\b|\bc\+|\bc-", re.IGNORECASE)

SCHEMAS = {
    "clinical_history": {"type": "object", "additionalProperties": False, "required": ["value", "quote"],
                         "properties": {"value": {"type": "string", "enum": ["brief", "sufficient"]},
                                        "quote": {"type": "string", "maxLength": 400}}},
    "comparison_status": {"type": "object", "additionalProperties": False, "required": ["value", "quote"],
                          "properties": {"value": {"type": "string",
                                                   "enum": ["done", "none", "pending", "requested", "not_stated"]},
                                         "quote": {"type": "string", "maxLength": 400}}},
    "contrast_stated": {"type": "object", "additionalProperties": False, "required": ["value", "quote"],
                        "properties": {"value": {"type": "string", "enum": ["with", "without", "not_stated"]},
                                       "quote": {"type": "string", "maxLength": 400}}},
}
SECTION_OF = {"clinical_history": "indication_history", "comparison_status": "comparison",
              "contrast_stated": "technique"}


def _entry(value, source: str, quote: str | None = None) -> dict:
    return {"value": value, "source": source, "quote": quote, "reviewer_action": None}


def rule_and_system(case: dict, report: str) -> dict:
    """Variables that need no LLM."""
    out = {"announced_addendum": _entry(bool(tf.addendum_announced(report)), "rule"),
           "side_mentions": _entry(len(lat._LEFT.findall(report)) + len(lat._RIGHT.findall(report)), "rule")}
    ctx = case.get("context") or {}
    if isinstance(ctx.get("time_block"), str) and ctx["time_block"]:
        out["time_block"] = _entry(ctx["time_block"], "system")
    if isinstance(ctx.get("n_prior_reports"), int) and not isinstance(ctx["n_prior_reports"], bool):
        out["earlier_exams"] = _entry(ctx["n_prior_reports"], "system")
    for var in NOT_RECORDED:
        out[var] = _entry(None, "not_recorded")
    return out


def _messages(var: str, section_text: str, exam: str) -> list[dict]:
    user = (f"Exam: {exam or 'not given'}\n\nPassage:\n{section_text or '(no passage)'}\n\n"
            f"Task: {P.REPORT_DATA_INSTRUCTIONS[var]}")
    return [{"role": "system", "content": P.SYSTEM}, {"role": "user", "content": user}]


def llm_variables(inputs: dict, model: str, chat=C.chat_json, **chat_kw) -> tuple[dict, list[dict], dict]:
    """The three LLM variables. Returns (entries, log of calls, failures by variable)."""
    report, exam = inputs["report_text"], inputs["exam_type"]
    spans = G.section_spans(report)
    entries, calls, failed = {}, [], {}
    for var, section in SECTION_OF.items():
        ranges = spans.get(section, [])
        if not ranges:
            if var == "clinical_history":
                entries[var] = _entry("absent", "rule")
                continue
            if var == "comparison_status" or not _CONTRAST_IN_NAME.search(exam or ""):
                entries[var] = _entry("not_stated", "rule")
                continue
        text = "\n".join(report[s:e] for s, e in ranges)
        msgs = _messages(var, text, exam)
        log = {"variable": var, "prompt_hash": P.prompt_hash(P.SYSTEM, P.REPORT_DATA_INSTRUCTIONS[var]),
               "messages": msgs}
        try:
            out = chat(model, msgs, SCHEMAS[var], **chat_kw)
        except C.LLMError as e:
            failed[var] = e.reason
            calls.append({**log, "error": str(e), "reason": e.reason})
            continue
        calls.append({**log, "raw": out.raw, "attempts": out.attempts, "prompt_eval_count": out.prompt_eval_count,
                      "eval_count": out.eval_count})
        value, quote = out.content["value"], (out.content.get("quote") or "").strip()
        exact = None
        if quote:
            check = R.verify_quote(report, quote, within=ranges, min_words=1)
            if not check.ok:
                failed[var] = f"quote_{check.reason}"
                continue
            exact = check.exact
        elif value != "not_stated" and var != "contrast_stated":
            failed[var] = "quote_missing"
            continue
        entries[var] = _entry(value, "llm", exact)
    return entries, calls, failed
