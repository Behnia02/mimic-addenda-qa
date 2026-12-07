"""The seven checklist items: prompts and schemas of the five LLM items, and the points of all seven.

Flow for one report (rules locate, the LLM judges, templates word):
1. gates.all_gates decides per item whether it is asked and on which passages.
2. Rule and flag items (left_right, comparison): points come from the rule; the question is the template.
3. LLM items: one call per item with the passages; the answer holds verbatim quotes and short slots only.
4. Every quote is verified against the report and must lie inside the passages the item was given (or, for
   impression vs findings, in the named section). Failed quotes are dropped and kept apart with the reason.
5. Code fills the checklist question template. Item status: points / no_concern / not_applicable / error.

Only the report text and the exam name are used (guardrails.allowed_inputs). No score, label or context.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from addenda.demo import gates as G
from addenda.demo import guardrails as R
from addenda.demo import llm_client as C
from addenda.demo import prompts as P
from addenda.demo import templates as T

ITEMS_VERSION = "items-v1"


def _points_schema(props: dict, required: list[str]) -> dict:
    return {"type": "object", "additionalProperties": False, "required": ["points"],
            "properties": {"points": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": required, "properties": props}}}}


QUOTE = {"type": "string", "minLength": 1, "maxLength": 400}
SCHEMAS = {
    "dictation": _points_schema({"quote": QUOTE, "word": {"type": "string", "enum": ["one", "none"]}},
                                ["quote", "word"]),
    "impression_findings": _points_schema(
        {"kind": {"type": "string", "enum": ["missing_in_impression", "unsupported_in_impression"]},
         "quote": QUOTE}, ["kind", "quote"]),
    "hedging": _points_schema({"quote": QUOTE}, ["quote"]),
    "recommendation": _points_schema({"quote": QUOTE}, ["quote"]),
    "communication": _points_schema({"quote": QUOTE}, ["quote"]),
}


@dataclass
class ItemResult:
    item: str
    status: str                              # points / no_concern / not_applicable / error
    points: list[dict] = field(default_factory=list)
    dropped: list[dict] = field(default_factory=list)
    reason: str | None = None
    triggers: list[str] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)   # for the log: prompt, raw answer, counts


def _point(item: str, n: int, question: str, report: str, span: tuple[int, int], source: str, flag: str | None,
           triggers: list[str], slots: dict | None = None, occurrences: int = 1) -> dict:
    return {"item_id": f"{item}-{n}", "item": item, "question": question, "quote": report[span[0]:span[1]],
            "source": source, "flag": flag, "reaction": None, "comment": None, "span": [span[0], span[1]],
            "wording": "template", "occurrences": occurrences, "slots": slots, "triggers": triggers}


def messages_for(item: str, gate: G.Gate, inputs: dict) -> list[dict]:
    """Prompt of one LLM item: exam name, numbered passages, the instruction. Nothing else from the case."""
    passages = "\n".join(f"[{i}] ({p.section or 'text'}) {p.text}" for i, p in enumerate(gate.passages, 1))
    user = (f"Exam: {inputs['exam_type'] or 'not given'}\n\nPassages from the report:\n{passages}\n\n"
            f"Task: {P.ITEM_INSTRUCTIONS[item]}")
    return [{"role": "system", "content": P.SYSTEM}, {"role": "user", "content": user}]


# --- rule and flag items ---------------------------------------------------------------------------------------

def rule_item(gate: G.Gate, report: str) -> ItemResult:
    """left_right and comparison: points from the rule, question from the template (no LLM judgment)."""
    res = ItemResult(gate.item, "not_applicable", triggers=list(gate.triggers))
    if not gate.fires:
        return res
    n = 0
    if gate.item == "left_right":
        for tier in gate.triggers:
            if tier == "S1":
                m = gate.meta["S1"]
                fin = [p for p in gate.passages if p.section == "findings"]
                imp = [p for p in gate.passages if p.section == "impression"]
                if not (fin and imp):
                    continue
                q = T.left_right_fallback(m["findings_side"], m["impression_side"], fin[0].text, imp[0].text)
                for p in (fin[0], imp[0]):
                    n += 1
                    res.points.append(_point("left_right", n, q, report, (p.start, p.end), "rule", None, ["S1"]))
            elif tier == "X1":
                m = gate.meta["X1"]
                imp = [p for p in gate.passages if p.section == "impression"]
                if imp:
                    n += 1
                    q = T.left_right_exam_fallback(m["exam_side"], imp[0].text)
                    res.points.append(_point("left_right", n, q, report, (imp[0].start, imp[0].end), "rule", None,
                                             ["X1"]))
    else:  # comparison: one point per passage, flagged with the marker that fired
        for p in gate.passages:
            n += 1
            flag = next((t for t in gate.triggers if _marker_matches(t, p.text)), gate.triggers[0])
            res.points.append(_point("comparison", n, T.comparison_fallback(p.text), report, (p.start, p.end),
                                     "flag", flag, list(gate.triggers)))
    res.status = "points" if res.points else "no_concern"
    return res


def _marker_matches(trigger: str, text: str) -> bool:
    from addenda import text_features as tf
    return {"comparison_pending": lambda t: tf.comparison_category(t) == "pending",
            "prior_retrieval": tf.prior_film_retrieval,
            "birads_0": tf.birads0_or_incomplete}.get(trigger, lambda t: False)(text)


# --- LLM items -------------------------------------------------------------------------------------------------

def _allowed_spans(item: str, gate: G.Gate, sec_spans: dict, kind: str | None) -> list[tuple[int, int]]:
    if item == "impression_findings":
        return sec_spans.get("findings" if kind == "missing_in_impression" else "impression", [])
    return [(p.start, p.end) for p in gate.passages]


def _question(item: str, point: dict, exact: str) -> str:
    if item == "dictation":
        return T.dictation(point["word"], exact)
    if item == "impression_findings":
        return (T.impression_missing(exact) if point["kind"] == "missing_in_impression"
                else T.impression_unsupported(exact))
    return {"hedging": T.hedging, "recommendation": T.recommendation, "communication": T.communication}[item](exact)


def verify_points(item: str, answer: dict, gate: G.Gate, report: str, sec_spans: dict) -> tuple[list, list]:
    """Turn an LLM answer into checklist points; quotes that fail a check are dropped with the reason."""
    kept, dropped, seen = [], [], set()
    for raw in answer.get("points", []):
        kind = raw.get("kind")
        check = R.verify_quote(report, raw.get("quote", ""), within=_allowed_spans(item, gate, sec_spans, kind))
        reason = check.reason
        if check.ok and item == "dictation" and not re.search(rf"\b{raw['word']}\b", check.exact, re.IGNORECASE):
            reason = "word_not_in_quote"
        if check.ok and reason is None and check.span in seen:
            reason = "duplicate"
        if reason:
            dropped.append({"item": item, "reason": reason, "quote": raw.get("quote"),
                            "slots": {k: v for k, v in raw.items() if k != "quote"} or None})
            continue
        seen.add(check.span)
        slots = {k: v for k, v in raw.items() if k != "quote"} or None
        kept.append(_point(item, len(kept) + 1, _question(item, raw, check.exact), report, check.span, "llm", None,
                           list(gate.triggers), slots, check.occurrences))
    return kept, dropped


def llm_item(gate: G.Gate, inputs: dict, sec_spans: dict, model: str, chat=C.chat_json, **chat_kw) -> ItemResult:
    """One LLM item for one report. Any failure gives status 'error' with the reason, never 'no_concern'."""
    item = gate.item
    res = ItemResult(item, "not_applicable", triggers=list(gate.triggers))
    if not gate.fires:
        return res
    msgs = messages_for(item, gate, inputs)
    log = {"item": item, "prompt_hash": P.prompt_hash(P.SYSTEM, P.ITEM_INSTRUCTIONS[item]), "messages": msgs}
    try:
        out = chat(model, msgs, SCHEMAS[item], **chat_kw)
    except C.LLMError as e:
        res.status, res.reason = "error", e.reason
        res.calls.append({**log, "error": str(e), "reason": e.reason})
        return res
    res.calls.append({**log, "raw": out.raw, "attempts": out.attempts, "prompt_eval_count": out.prompt_eval_count,
                      "eval_count": out.eval_count, "total_duration_ns": out.total_duration_ns})
    res.points, res.dropped = verify_points(item, out.content, gate, inputs["report_text"], sec_spans)
    if res.points:
        res.status = "points"
    elif res.dropped:
        res.status, res.reason = "error", "all_points_dropped"   # the model saw something; never show "no concern"
    else:
        res.status = "no_concern"
    return res


def run_items(inputs: dict, model: str, chat=C.chat_json, items: tuple[str, ...] = G.ITEMS, **chat_kw
              ) -> dict[str, ItemResult]:
    """All checklist items for one report. Items not in ``items`` are left out of the result."""
    report = inputs["report_text"]
    gates = G.all_gates(report, inputs["exam_type"])
    sec_spans = G.section_spans(report)
    out = {}
    for name in G.ITEMS:
        if name not in items:
            continue
        gate = gates[name]
        out[name] = (rule_item(gate, report) if name in G.RULE_ITEMS
                     else llm_item(gate, inputs, sec_spans, model, chat, **chat_kw))
    return out
