"""Enrichment: run the LLM step on a file of cases and write the cases in format 0.3 to a new file.

What it guarantees
------------------
- Preflight before any call: local host, local downloaded model, digest recorded (llm_client.preflight).
- Only report_text and exam_type reach a prompt (guardrails.allowed_inputs); selection, ground_truth and context
  never do. context is read by code only, for two report-data variables of source "system".
- MIMIC mode: input, output and logs must be outside the repository; every case needs selection.note_id; the
  report text must equal the cleaned R1 text of that note in text_clean.parquet (checked, not assumed); purpose
  "analysis" refuses any test report (thesis analyses with the LLM run on validation only; the demo may show test
  reports, which are the final model's out-of-sample queue, but nothing from them is used as a thesis result).
- The input file is never changed. Every case is checked with core/cases.validate_case before writing.
- One log line per call (prompt, raw answer, counts) in <out folder>/llm_logs/<run_id>.jsonl. In MIMIC mode the
  log holds MIMIC text and stays on the machine.
- Every case gets the same run record (llm_run): model, digest, prompt hashes, rule versions, git commit, purpose.
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from addenda.config import REPO_ROOT, _is_inside_repo
from addenda.demo import gates as G
from addenda.demo import guardrails as R
from addenda.demo import items as I
from addenda.demo import llm_client as C
from addenda.demo import prompts as P
from addenda.demo import report_data as D
from addenda.demo import templates as T

ENRICH_VERSION = "enrich-v1"
PURPOSES = ("demo", "analysis")


class EnrichError(RuntimeError):
    """A rule of the LLM step would be broken: nothing is written."""


def _cases_module():
    """The case contract of the app (single source of truth: llm/core/cases.py)."""
    llm_dir = str(REPO_ROOT / "llm")
    if llm_dir not in sys.path:
        sys.path.insert(0, llm_dir)
    from core import cases  # noqa: E402
    return cases


def _git_state() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    return {"commit": run("rev-parse", "--short", "HEAD"), "clean": run("status", "--porcelain") == ""}


# --- MIMIC checks ----------------------------------------------------------------------------------------------

def subject_of(note_id: str) -> str:
    """MIMIC note ids start with the subject id (e.g. <subject>-RR-<n>)."""
    return str(note_id).split("-")[0]


def check_mimic(cases: list[dict], processed: Path, purpose: str) -> dict:
    """Split and text checks for MIMIC cases. Returns counts per split (no identifiers)."""
    import pyarrow.parquet as pq

    notes = [c["selection"].get("note_id") for c in cases]
    if not all(isinstance(n, str) and n for n in notes):
        raise EnrichError("every MIMIC case needs selection.note_id")
    split = pq.read_table(processed / "subject_split.parquet", columns=["subject_id", "split"]).to_pandas()
    split_of = dict(zip(split["subject_id"].astype(str), split["split"].astype(str)))
    splits = [split_of.get(subject_of(n)) for n in notes]
    if any(s is None for s in splits):
        raise EnrichError("some cases have no split in subject_split.parquet")
    counts = {s: splits.count(s) for s in sorted(set(splits))}
    if purpose == "analysis" and counts.get("test"):
        raise EnrichError("purpose 'analysis' refuses test reports: LLM analyses run on validation only")

    clean = pq.read_table(processed / "text_clean.parquet", columns=["note_id", "text_clean", "cleaning_rule"],
                          filters=[("note_id", "in", notes)]).to_pandas()
    clean["note_id"] = clean["note_id"].astype(str)
    if set(clean["cleaning_rule"].astype(str)) != {"R1"}:
        raise EnrichError("text_clean.parquet is not the R1 text")
    text_of = dict(zip(clean["note_id"], clean["text_clean"].astype(str)))
    mismatch = sum(text_of.get(n) != c["report_text"] for n, c in zip(notes, cases))
    if mismatch:
        raise EnrichError(f"{mismatch} case(s): report_text is not the cleaned R1 text of its note")
    return counts


# --- one case ----------------------------------------------------------------------------------------------------

def enrich_case(case: dict, model: str, run_record: dict, chat=C.chat_json, log=None, **chat_kw) -> dict:
    """One case in format 0.3. The input case is not changed."""
    cases = _cases_module()
    inputs = R.allowed_inputs(case)
    out = copy.deepcopy(case)
    results = I.run_items(inputs, model, chat, **chat_kw)
    out["checklist"] = [p for name in G.ITEMS for p in results[name].points]
    out["checklist_status"] = {name: {"status": r.status, "reason": r.reason, "triggers": r.triggers}
                               for name, r in results.items()}
    out["checklist_dropped"] = [d for r in results.values() for d in r.dropped]
    rd_llm, rd_calls, rd_failed = D.llm_variables(inputs, model, chat, **chat_kw)
    out["report_data"] = {**D.rule_and_system(case, inputs["report_text"]), **rd_llm}
    out["text_source"] = cases.TEXT_SOURCE_BY_MODE[case["data_mode"]]
    out["schema_version"] = cases.ENRICHED_SCHEMA_VERSION
    out["llm_run"] = {**run_record, "report_data_failed": rd_failed}
    if log is not None:
        for r in results.values():
            for call in r.calls:
                log(case["case_id"], call)
        for call in rd_calls:
            log(case["case_id"], call)
    cases.validate_case(out)
    return out


def dry_run(cases: list[dict]) -> dict:
    """Gates only, no LLM: how many items fire, and how many calls a run would make."""
    fired = {name: 0 for name in G.ITEMS}
    calls = 0
    for case in cases:
        inputs = R.allowed_inputs(case)
        gates = G.all_gates(inputs["report_text"], inputs["exam_type"])
        for name, g in gates.items():
            fired[name] += g.fires
            calls += g.fires and name in G.LLM_ITEMS
        spans = G.section_spans(inputs["report_text"])
        calls += bool(spans.get("indication_history")) + bool(spans.get("comparison"))
        calls += bool(spans.get("technique")) or bool(D._CONTRAST_IN_NAME.search(inputs["exam_type"] or ""))
    return {"cases": len(cases), "items_fired": fired, "llm_calls": int(calls)}


# --- a file ------------------------------------------------------------------------------------------------------

def run(cases_path: Path, out_path: Path, model: str, purpose: str, host: str = C.DEFAULT_HOST,
        think: bool | None = None, processed: Path | None = None, limit: int | None = None,
        chat=C.chat_json, preflight=C.preflight, echo=print) -> dict:
    """Enrich every case of ``cases_path`` into ``out_path``. Prints counts only, never text."""
    cases_mod = _cases_module()
    if purpose not in PURPOSES:
        raise EnrichError(f"purpose must be one of {PURPOSES}")
    cases_path, out_path = Path(cases_path), Path(out_path)
    if cases_path.resolve() == out_path.resolve():
        raise EnrichError("write to a new file: the input file is never changed")
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise EnrichError("the input file holds no cases")
    if limit:
        cases = cases[:limit]
    for c in cases:
        cases_mod.validate_case(c)
        if c["schema_version"] != cases_mod.SCHEMA_VERSION:
            raise EnrichError("the input must be base cases (format 0.2); enrich the original file again")
    modes = {c["data_mode"] for c in cases}
    if len(modes) != 1:
        raise EnrichError("all cases of one file must have the same data_mode")
    mode = modes.pop()

    # Outputs and call logs never go into the repository (in MIMIC mode they hold MIMIC text; in the other modes
    # they are run products, not code). MIMIC input files must be outside it as well.
    if _is_inside_repo(out_path):
        raise EnrichError("write the output outside the repository (MIMIC: <processed>/demo/)")
    split_counts = None
    if mode == "mimic":
        if _is_inside_repo(cases_path):
            raise EnrichError("MIMIC cases stay outside the repository (<processed>/demo/)")
        if processed is None:
            raise EnrichError("MIMIC mode needs the processed folder (split and text checks)")
        split_counts = check_mimic(cases, Path(processed), purpose)
        echo(f"MIMIC checks passed: {len(cases)} cases, splits {split_counts}, report text equals the R1 text")

    info = preflight(model, host)
    started = datetime.now(timezone.utc)
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "-" + hashlib.sha256(
        f"{model}{cases_path}{started}".encode()).hexdigest()[:6]
    run_record = {
        "run_id": run_id, "model": model, "digest": info["digest"], "at": started.isoformat(timespec="seconds"),
        "prompt_versions": P.prompt_versions(), "purpose": purpose, "ollama_version": info["ollama_version"],
        "options": {**C.DEFAULT_OPTIONS, "think": think}, "client": C.CLIENT_VERSION,
        "versions": {**G.RULE_VERSIONS, "items": I.ITEMS_VERSION, "templates": T.TEMPLATES_VERSION,
                     "guardrails": R.GUARDRAILS_VERSION, "report_data": D.REPORT_DATA_VERSION,
                     "enrich": ENRICH_VERSION},
        "git": _git_state(), "split_counts": split_counts,
    }

    log_dir = out_path.parent / "llm_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{run_id}.jsonl"
    with open(log_file, "w", encoding="utf-8") as fh:
        def log(case_id, call):
            fh.write(json.dumps({"case_id": case_id, **call}, ensure_ascii=False) + "\n")

        out, t0 = [], time.time()
        for n, case in enumerate(cases, 1):
            out.append(enrich_case(case, model, run_record, chat, log, host=host, think=think))
            if n % 10 == 0 or n == len(cases):
                echo(f"{n}/{len(cases)} cases ({time.time() - t0:.0f} s)")

    summary = summarise(out)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out_path)
    (log_dir / f"{run_id}_summary.json").write_text(json.dumps({"run": run_record, "summary": summary}, indent=2),
                                                     encoding="utf-8")
    echo(f"written: {len(out)} cases (format 0.3), run {run_id}")
    echo(json.dumps(summary, indent=2))
    return summary


def summarise(cases: list[dict]) -> dict:
    """Counts per item and status, dropped quotes by reason, report-data failures. No text."""
    status = {name: {} for name in G.ITEMS}
    dropped, rd_failed = {}, {}
    for c in cases:
        for name, st in c["checklist_status"].items():
            key = st["status"] if st["status"] != "error" else f"error:{st['reason']}"
            status[name][key] = status[name].get(key, 0) + 1
        for d in c["checklist_dropped"]:
            k = f"{d['item']}:{d['reason']}"
            dropped[k] = dropped.get(k, 0) + 1
        for var, reason in c["llm_run"].get("report_data_failed", {}).items():
            k = f"{var}:{reason}"
            rd_failed[k] = rd_failed.get(k, 0) + 1
    points = sum(len(c["checklist"]) for c in cases)
    return {"cases": len(cases), "points": points, "status": status, "dropped": dropped,
            "report_data_failed": rd_failed}
