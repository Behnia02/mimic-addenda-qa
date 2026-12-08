#!/usr/bin/env python3
"""Side-by-side reading page of two enriched case files (format 0.3), for prompt development (WP6).

For every case: the report with the verified quotes highlighted, and per checklist item the status, the questions
and the dropped quotes (with the reason) of model A and model B, plus the LLM report-data variables.

Blind mode (--blind, model choice WP7): per case the two models are put on the sides X and Y in a seeded random
order, model names are hidden, every question shown to a reviewer gets a number (X1, X2, Y1 ...), and dropped quotes,
report data and the rule items (left/right, comparison) are left out, because only the questions a reviewer would
see are judged. The side key is written to a separate file (--key) that the reader opens only after the reading,
and a seeded third of the cases is listed for the second reader (--second-reader-file).

Run from the repository root with the repository environment (Windows PowerShell):
  $env:PYTHONPATH = "src"
  .\\.venv\\Scripts\\python.exe scripts\\25_llm_compare_view.py <file A> <file B> --out <file.html>

Privacy: with MIMIC cases the page holds MIMIC text. It must be written outside the repository (for example under
<processed>/demo/), is opened only in a local browser (it loads nothing from the internet) and is never shared,
screenshotted for anyone or pasted into an online service. The script prints only the output path and counts.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import random

REPO_ROOT = Path(__file__).resolve().parents[1]
BLIND_SEED = 20261209
RULE_ITEMS = ("left_right", "comparison")
ITEMS = ("left_right", "dictation", "impression_findings", "hedging", "comparison", "recommendation",
         "communication")
LLM_VARIABLES = ("clinical_history", "comparison_status", "contrast_stated")
COLOURS = {"A": "#fde68a", "B": "#bfdbfe", "AB": "#bbf7d0"}

CSS = """
body{font-family:Segoe UI,Arial,sans-serif;margin:24px;color:#1f2937;max-width:1400px}
h1{font-size:20px} h2{font-size:16px;margin:0 0 6px}
.case{border:1px solid #d1d5db;border-radius:8px;padding:14px;margin:18px 0}
.meta{color:#6b7280;font-size:13px;margin-bottom:8px}
pre{white-space:pre-wrap;font-family:Consolas,monospace;font-size:13px;background:#f9fafb;padding:10px;
    border-radius:6px;line-height:1.45}
table{border-collapse:collapse;width:100%;font-size:13px;margin-top:8px}
th,td{border:1px solid #e5e7eb;padding:6px;vertical-align:top;text-align:left}
th{background:#f3f4f6} td.item{width:150px;font-weight:600}
.st{font-weight:600} .points{color:#b45309} .no_concern{color:#047857} .not_applicable{color:#9ca3af}
.error{color:#b91c1c} .drop{color:#9ca3af;font-size:12px}
.diff{background:#fff7ed}
.legend span{padding:1px 6px;border-radius:4px;margin-right:8px}
"""


def outside_repo(path: Path) -> bool:
    try:
        path.resolve().relative_to(REPO_ROOT.resolve())
        return False
    except ValueError:
        return True


def load(path: Path) -> dict[str, dict]:
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cases, list) or any(c.get("schema_version") != "0.3" for c in cases):
        raise SystemExit(f"{Path(path).name}: expected a list of enriched cases (format 0.3)")
    return {c["case_id"]: c for c in cases}


def highlighted(text: str, spans: dict[str, list[list[int]]]) -> str:
    """The report text, HTML-escaped, with the spans of A, B or both marked."""
    marks = [None] * len(text)
    for who, ranges in spans.items():
        for s, e in ranges:
            for k in range(max(0, s), min(len(text), e)):
                marks[k] = "AB" if marks[k] not in (None, who) else who
    out, k = [], 0
    while k < len(text):
        who, j = marks[k], k
        while j < len(text) and marks[j] == who:
            j += 1
        piece = html.escape(text[k:j])
        out.append(piece if who is None else f'<mark style="background:{COLOURS[who]}">{piece}</mark>')
        k = j
    return "".join(out)


def cell(case: dict, item: str) -> str:
    st = case["checklist_status"][item]
    status = st["status"] + (f" ({st['reason']})" if st.get("reason") else "")
    parts = [f'<span class="st {html.escape(st["status"])}">{html.escape(status)}</span>']
    for p in case["checklist"]:
        if p["item"] == item:
            slots = f" <span class='drop'>{html.escape(json.dumps(p['slots']))}</span>" if p.get("slots") else ""
            parts.append(f"&bull; {html.escape(p['question'])}{slots}")
    for d in case["checklist_dropped"]:
        if d["item"] == item:
            parts.append(f"<span class='drop'>dropped ({html.escape(d['reason'])}): "
                         f"{html.escape(str(d.get('quote')))}</span>")
    return "<br>".join(parts)


def variable(case: dict, name: str) -> str:
    v = case["report_data"].get(name)
    if v is None:
        failed = case["llm_run"].get("report_data_failed", {}).get(name)
        return f'<span class="error">failed ({html.escape(str(failed))})</span>' if failed else "-"
    quote = f"<br><span class='drop'>{html.escape(v['quote'])}</span>" if v.get("quote") else ""
    return f"{html.escape(str(v['value']))} <span class='drop'>[{html.escape(v['source'])}]</span>{quote}"


def page(a: dict[str, dict], b: dict[str, dict], label_a: str, label_b: str) -> tuple[str, int]:
    rows, differing = [], 0
    for cid in a:
        ca, cb = a[cid], b[cid]
        spans = {"A": [p["span"] for p in ca["checklist"] if p.get("span")],
                 "B": [p["span"] for p in cb["checklist"] if p.get("span")]}
        lines = []
        for item in ITEMS:
            sa, sb = ca["checklist_status"][item]["status"], cb["checklist_status"][item]["status"]
            if sa == sb == "not_applicable":
                continue
            qa = [p["question"] for p in ca["checklist"] if p["item"] == item]
            qb = [p["question"] for p in cb["checklist"] if p["item"] == item]
            diff = sa != sb or qa != qb
            lines.append(f'<tr class="{"diff" if diff else ""}"><td class="item">{item}</td>'
                         f"<td>{cell(ca, item)}</td><td>{cell(cb, item)}</td></tr>")
        for name in LLM_VARIABLES:
            va, vb = variable(ca, name), variable(cb, name)
            lines.append(f'<tr class="{"diff" if va != vb else ""}"><td class="item">{name}</td>'
                         f"<td>{va}</td><td>{vb}</td></tr>")
        differing += any('class="diff"' in line for line in lines)
        rows.append(
            f'<div class="case"><h2>{html.escape(cid)} &middot; {html.escape(ca["exam_type"])}</h2>'
            f'<div class="meta">{html.escape(ca["selection"].get("training_set", ""))}</div>'
            f"<pre>{highlighted(ca['report_text'], spans)}</pre>"
            f"<table><tr><th>Item</th><th>A: {html.escape(label_a)}</th><th>B: {html.escape(label_b)}</th></tr>"
            + "".join(lines) + "</table></div>")
    legend = (f'<p class="legend"><span style="background:{COLOURS["A"]}">quoted by A</span>'
              f'<span style="background:{COLOURS["B"]}">quoted by B</span>'
              f'<span style="background:{COLOURS["AB"]}">quoted by both</span>'
              '<span class="diff">row where A and B differ</span></p>')
    body = (f"<h1>LLM comparison: {html.escape(label_a)} vs {html.escape(label_b)} ({len(a)} cases)</h1>"
            "<p>Local page with report text: do not share, screenshot for anyone or paste anywhere.</p>"
            + legend + "".join(rows))
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>LLM comparison</title>"
            f"<style>{CSS}</style></head><body>{body}</body></html>", differing)


def blind_cell(case: dict, item: str, side: str, start: int) -> tuple[str, int]:
    """Status and numbered questions of one side; returns the html and the next number."""
    st = case["checklist_status"][item]["status"]
    shown = {"points": "points", "no_concern": "no concern", "not_applicable": "not applicable",
             "error": "check not available"}[st]
    parts, n = [f'<span class="st {html.escape(st)}">{html.escape(shown)}</span>'], start
    for p in case["checklist"]:
        if p["item"] == item:
            parts.append(f"<b>{side}{n}</b> {html.escape(p['question'])}")
            n += 1
    return "<br>".join(parts), n


def blind_page(a: dict[str, dict], b: dict[str, dict], seed: int) -> tuple[str, dict, int]:
    """Blind reading page. Returns the html, the side key and the number of questions."""
    key, rows, questions = {}, [], 0
    for cid in a:
        swap = random.Random(f"{seed}-{cid}").random() < 0.5
        cx, cy = (b[cid], a[cid]) if swap else (a[cid], b[cid])
        key[cid] = {"X": cx["llm_run"]["model"], "Y": cy["llm_run"]["model"]}
        spans = {"A": [p["span"] for p in cx["checklist"] if p.get("span") and p["item"] not in RULE_ITEMS],
                 "B": [p["span"] for p in cy["checklist"] if p.get("span") and p["item"] not in RULE_ITEMS]}
        lines, nx, ny = [], 1, 1
        for item in ITEMS:
            if item in RULE_ITEMS:
                continue
            if cx["checklist_status"][item]["status"] == cy["checklist_status"][item]["status"] == "not_applicable":
                continue
            hx, nx = blind_cell(cx, item, "X", nx)
            hy, ny = blind_cell(cy, item, "Y", ny)
            lines.append(f'<tr><td class="item">{item}</td><td>{hx}</td><td>{hy}</td></tr>')
        questions += (nx - 1) + (ny - 1)
        rows.append(f'<div class="case"><h2>{html.escape(cid)} &middot; {html.escape(cx["exam_type"])}</h2>'
                    f"<pre>{highlighted(cx['report_text'], spans)}</pre>"
                    "<table><tr><th>Item</th><th>X</th><th>Y</th></tr>" + "".join(lines) + "</table></div>")
    legend = (f'<p class="legend"><span style="background:{COLOURS["A"]}">quoted by X</span>'
              f'<span style="background:{COLOURS["B"]}">quoted by Y</span>'
              f'<span style="background:{COLOURS["AB"]}">quoted by both</span></p>')
    body = (f"<h1>Blind reading ({len(a)} cases, {questions} questions)</h1>"
            "<p>Local page with report text: do not share, screenshot for anyone or paste anywhere. "
            "X and Y are the two models in a random order per case.</p>" + legend + "".join(rows))
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Blind reading</title>"
            f"<style>{CSS}</style></head><body>{body}</body></html>", key, questions)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Side-by-side page of two enriched case files (local only).")
    parser.add_argument("file_a", type=Path)
    parser.add_argument("file_b", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="an .html file OUTSIDE the repository")
    parser.add_argument("--blind", action="store_true", help="blind reading page for the model choice (WP7)")
    parser.add_argument("--key", type=Path, default=None, help="blind mode: side key file (default <out>_key.json)")
    parser.add_argument("--second-reader-file", type=Path, default=None,
                        help="blind mode: cases for the second reader (default <out>_second_reader.txt)")
    parser.add_argument("--seed", type=int, default=BLIND_SEED)
    args = parser.parse_args(argv)
    key_file = args.key or args.out.with_name(args.out.stem + "_key.json")
    second_file = args.second_reader_file or args.out.with_name(args.out.stem + "_second_reader.txt")
    outputs = [args.out] + ([key_file, second_file] if args.blind else [])
    if not all(outside_repo(p) for p in outputs):
        print("STOPPED, nothing written: write the page outside the repository (e.g. <processed>/demo/)")
        return 2
    a, b = load(args.file_a), load(args.file_b)
    if list(a) != list(b):
        print("STOPPED, nothing written: the two files do not hold the same cases in the same order")
        return 2
    if args.blind:
        if key_file.exists():
            print(f"STOPPED, nothing written: {key_file.name} exists; the blind order is drawn once")
            return 2
        text, key, questions = blind_page(a, b, args.seed)
        cases = list(a)
        second = sorted(random.Random(args.seed).sample(cases, max(1, round(len(cases) / 3))))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        key_file.write_text(json.dumps({"seed": args.seed, "sides": key}, indent=2), encoding="utf-8")
        second_file.write_text("\n".join(second) + "\n", encoding="utf-8")
        print(f"written: {args.out.name} ({len(a)} cases, {questions} questions to judge), "
              f"{second_file.name} ({len(second)} cases) and {key_file.name} (open only after the reading)")
        return 0
    run_a, run_b = next(iter(a.values()))["llm_run"], next(iter(b.values()))["llm_run"]
    text, differing = page(a, b, run_a["model"], run_b["model"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"written: {args.out} ({len(a)} cases, {differing} with a difference between the models)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
