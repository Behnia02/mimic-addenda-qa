#!/usr/bin/env python3
"""Manual validation of the C3 section extraction: draw a sample, review it locally, analyse the ratings.

Why: the section parser (``addenda.sections``, decision C3) uses a fixed header list. Before the section
features F2 and F3 and the section-based text input are accepted, people read a sample of reports and say
whether the parser found the sections correctly. Nothing here changes the parser.

Two steps (both run on your own machine; the report text never leaves it)

1. ``draw``     picks the reports and writes, to <processed>/c3_validation/:
                    c3_review_reader1.html   (and _reader2.html with --readers 2): the review pages
                    c3_validation_key.json   which review id is which report (note_id) and stratum
   Open the HTML page in a browser, answer the four questions for each report, click "Download CSV".
   The page keeps your answers in the browser while you work. The pages show the report text and what the
   parser extracted, but not the sampling stratum.
2. ``analyse``  reads the downloaded CSV file(s) and writes results/c3_validation.json (aggregates only).

Sample (train split only, addendum-only reports excluded, cleaned text of rule R1)
    random      --n-random reports drawn uniformly at random (primary estimate)
    targeted    --n-per-stratum reports from each of five strata where a parser error is more likely
                (impression text ends at an unmapped header; impression header without text; one section
                with several headers; weakly structured; no header at all). The targeted strata are
                enriched on purpose: they show failure modes, not the error rate of all reports.
The draw is a function of the seed and the note_ids only (not of the file order or the batch size).

Questions per report (answers: yes / no / not applicable)
    headers_ok     every real section header is marked and nothing that is not a header is marked
    impression_ok  the extracted IMPRESSION is complete and holds only the impression (n/a: none in report)
    findings_ok    the extracted FINDINGS is complete and holds only the findings (n/a: none in report)
    comparison_ok  the comparison category shown (pending, outside, none, prior referenced, empty
                   section, no section) is right for the COMPARISON section of the report

Acceptance rule (fixed on 2026-10-18, before the sample was drawn and before any rating was read):
the lower end of the 95 % Wilson interval of the random sample is at least 0.90 for headers_ok and
impression_ok (reader 1; not-applicable answers are left out of the denominator). It is reported as
true / false and is an input to the decision record C3 (section 8), not the decision.

Results rules (small-cell rule): a count between 1 and 9 is never shown and never derivable. The yes, no and
not-applicable counts of a question are shown together or not at all: when one of them is between 1 and 9
all counts and the percentage are hidden and only the true / false statement about the acceptance rule is
given. The exact numbers go to a local file in the processed
folder (not in the repository) for the thesis text; the printed output and the results file are safe to
share.

Usage (inside the activated .venv, repository root)
    python tools/c3_validation_sample.py draw --readers 2
    python tools/c3_validation_sample.py analyse --reader1 ~/Downloads/c3_review_reader1_<id>.csv \\
                                                 [--reader2 ~/Downloads/c3_review_reader2_<id>.csv]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import sys
from pathlib import Path

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from addenda import sections as SEC  # noqa: E402
from addenda import text_features as TF  # noqa: E402
from addenda.small_cells import SUPPRESSED, flag_count, is_small, suppress, wilson_interval  # noqa: E402
from addenda.text import RULES_VERSION  # noqa: E402

TOOL_VERSION = "0.1.1"
DEFAULT_SEED = 20261018
DEFAULT_N_RANDOM = 150
DEFAULT_N_PER_STRATUM = 20
TARGETED_STRATA = (
    "impression_stops_at_other_header",
    "impression_empty",
    "several_headers_same_section",
    "weak_struct",
    "no_header",
)
QUESTIONS: dict[str, tuple[str, ...]] = {
    "headers_ok": ("yes", "no"),
    "impression_ok": ("yes", "no", "na"),
    "findings_ok": ("yes", "no", "na"),
    "comparison_ok": ("yes", "no"),
}
QUESTION_TEXT = {
    "headers_ok": "Every real section header is marked, and nothing that is not a header is marked.",
    "impression_ok": "The extracted IMPRESSION is complete and holds only the impression "
                     "(not applicable: the report has no impression).",
    "findings_ok": "The extracted FINDINGS is complete and holds only the findings "
                   "(not applicable: the report has no findings).",
    "comparison_ok": "The comparison category shown is right for the COMPARISON section of the report.",
}
ACCEPTANCE_THRESHOLD = 0.90
THRESHOLD_QUESTIONS = ("headers_ok", "impression_ok")
CSV_COLUMNS = ["draw_id", "reader", "review_id", *QUESTIONS, "notes"]
VIEW_DIR = "c3_validation"
KEY_FILE = "c3_validation_key.json"
SIDECAR_COLUMNS = ["note_id", "text_clean", "addendum_only_report", "rules_version", "cleaning_rule"]


class ToolError(RuntimeError):
    """A problem the user has to fix (missing file, wrong answers, ...); nothing is written."""


# ---------------------------------------------------------------------------------------------------
# the draw
# ---------------------------------------------------------------------------------------------------


def sample_key(seed: int, pool: str, note_id: str) -> int:
    """Pseudo-random 64-bit number of a report in a pool: the same for any file order or batch size."""
    digest = hashlib.sha256(f"{seed}|{pool}|{note_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def stratum_flags(text: str) -> list[str]:
    """Targeted strata a text belongs to (a report can belong to several)."""
    profile = SEC.profile_sections(text)
    flags = []
    if profile.impression_stops_at_other_header:
        flags.append("impression_stops_at_other_header")
    if profile.impression_empty:
        flags.append("impression_empty")
    if profile.repeated_sections > 0:
        flags.append("several_headers_same_section")
    if profile.weak_struct:
        flags.append("weak_struct")
    if profile.n_headers == 0:
        flags.append("no_header")
    return flags


def train_note_ids(processed: Path) -> set[str]:
    dataset = pq.read_table(processed / "dataset.parquet", columns=["note_id", "subject_id"]).to_pandas()
    split = pq.read_table(processed / "subject_split.parquet", columns=["subject_id", "split"]).to_pandas()
    dataset["subject_id"] = dataset["subject_id"].astype(str)
    split["subject_id"] = split["subject_id"].astype(str)
    merged = dataset.merge(split, on="subject_id", how="left", validate="many_to_one")
    if merged["split"].isna().any():
        raise ToolError("Some reports have no split assignment.")
    return set(merged.loc[merged["split"] == "train", "note_id"])


def smallest(candidates: list[tuple], k: int) -> list[tuple]:
    return sorted(candidates)[:k]


def draw_sample(processed: Path, seed: int, n_random: int, n_per_stratum: int, batch_size: int = 50_000,
                rule: str = "R1", log=print) -> tuple[list[dict], dict]:
    """Pick the reports. Returns the items (with text, local only) and the design / size information."""
    sidecar = processed / ("text_clean.parquet" if rule == "R1" else "text_clean_R2.parquet")
    if not sidecar.is_file():
        raise ToolError(f"{sidecar.name} not found in {processed}. Run 03_clean_text.py first.")
    train = train_note_ids(processed)
    source = pq.ParquetFile(sidecar)
    missing = [c for c in SIDECAR_COLUMNS if c not in source.schema_arrow.names]
    if missing:
        raise ToolError(f"{sidecar.name} lacks columns {missing}")

    # each pool keeps the smallest keys seen so far; a targeted pool keeps extra candidates because reports
    # that are already in the random sample or in an earlier targeted stratum are skipped
    buffer = n_random + n_per_stratum * len(TARGETED_STRATA)       # reports of other groups can be skipped
    keep = {"random": n_random, **{name: buffer for name in TARGETED_STRATA}}
    pools: dict[str, list[tuple]] = {name: [] for name in keep}
    n_eligible = 0
    for number, batch in enumerate(source.iter_batches(batch_size=batch_size, columns=SIDECAR_COLUMNS), start=1):
        frame = batch.to_pandas()
        if (frame["rules_version"] != RULES_VERSION).any() or (frame["cleaning_rule"] != rule).any():
            raise ToolError(f"{sidecar.name} was not made with rules version {RULES_VERSION} and rule {rule}.")
        if frame["text_clean"].isna().any():
            raise ToolError("Null cleaned text in the sidecar.")
        eligible = frame[frame["note_id"].isin(train) & (frame["addendum_only_report"] == 0)]
        n_eligible += len(eligible)
        batch_pools: dict[str, list[tuple]] = {name: [] for name in keep}
        for note_id, text in zip(eligible["note_id"], eligible["text_clean"]):
            batch_pools["random"].append((sample_key(seed, "random", note_id), note_id, text))
            for name in stratum_flags(text):
                batch_pools[name].append((sample_key(seed, name, note_id), note_id, text))
        for name, entries in batch_pools.items():
            pools[name] = smallest(pools[name] + smallest(entries, keep[name]), keep[name])
        if number % 5 == 0:
            log(f"  {number * batch_size:,} reports read ...")
    if n_eligible == 0:
        raise ToolError("No eligible train reports.")

    chosen: dict[str, dict] = {}
    for note_id_key in pools["random"]:
        _, note_id, text = note_id_key
        chosen[note_id] = {"note_id": note_id, "text": text, "stratum": "random"}
    shortfall = []
    for name in TARGETED_STRATA:
        taken = 0
        for _, note_id, text in pools[name]:
            if taken == n_per_stratum:
                break
            if note_id in chosen:
                continue
            chosen[note_id] = {"note_id": note_id, "text": text, "stratum": name}
            taken += 1
        if taken < n_per_stratum:
            shortfall.append(name)
    items = sorted(chosen.values(), key=lambda item: sample_key(seed, "order", item["note_id"]))
    for number, item in enumerate(items, start=1):
        item["review_id"] = f"V{number:03d}"
    design = {
        "n_random_requested": n_random,
        "n_per_targeted_stratum_requested": n_per_stratum,
        "targeted_strata": list(TARGETED_STRATA),
        "strata_with_fewer_reports_than_requested": shortfall,
        "sampling": "random: uniform without replacement from the eligible train reports (smallest sha256 keys); "
                    "targeted: smallest keys within the stratum, reports already in the random sample skipped",
    }
    return items, design


# ---------------------------------------------------------------------------------------------------
# the review page
# ---------------------------------------------------------------------------------------------------

PAGE_STYLE = """
body{font-family:system-ui,sans-serif;max-width:1100px;margin:1rem auto;padding:0 1rem;line-height:1.4}
.card{border:1px solid #bbb;border-radius:6px;margin:1rem 0;padding:.8rem}
.card.done{border-color:#2a7}
pre{white-space:pre-wrap;background:#f6f6f6;padding:.6rem;border-radius:4px;overflow-x:auto}
mark{background:#bde0ff;padding:0 2px} mark.unmapped{background:#ffe3a3}
.tag{font-size:.75rem;color:#036;background:#e8f1ff;border-radius:3px;padding:0 4px;margin-left:2px}
.parser{background:#fafaf0;border:1px solid #e3e3c0;padding:.4rem .6rem;margin:.4rem 0}
.q{margin:.4rem 0} .q label{margin-right:.8rem}
.bar{position:sticky;top:0;background:#fff;border-bottom:1px solid #bbb;padding:.4rem 0;z-index:5}
textarea{width:100%} .small{font-size:.85rem;color:#555}
"""

PAGE_SCRIPT = """
(function () {
  var META = __META__;
  var KEY = "c3_review_" + META.reader + "_" + META.draw_id;
  function load() { try { return JSON.parse(window.localStorage.getItem(KEY) || "{}"); } catch (e) { return {}; } }
  function save(state) { try { window.localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) { /* works without */ } }
  var state = load();
  function ids() { return Array.prototype.map.call(document.querySelectorAll(".card"), function (c) { return c.getAttribute("data-id"); }); }
  function answered(id) { return META.questions.every(function (q) { return state[id] && state[id][q]; }); }
  function refresh() {
    var all = ids(), done = 0;
    all.forEach(function (id) {
      var ok = answered(id); if (ok) { done += 1; }
      document.querySelector('.card[data-id="' + id + '"]').className = ok ? "card done" : "card";
    });
    document.getElementById("status").textContent = done + " of " + all.length + " reports complete";
  }
  function entry(id) { if (!state[id]) { state[id] = {}; } return state[id]; }
  Array.prototype.forEach.call(document.querySelectorAll("input[type=radio]"), function (input) {
    var id = input.getAttribute("data-id"), q = input.getAttribute("data-q");
    if (state[id] && state[id][q] === input.value) { input.checked = true; }
    input.addEventListener("change", function () { entry(id)[q] = input.value; save(state); refresh(); });
  });
  Array.prototype.forEach.call(document.querySelectorAll("textarea"), function (area) {
    var id = area.getAttribute("data-id");
    if (state[id] && state[id].notes) { area.value = state[id].notes; }
    area.addEventListener("input", function () { entry(id).notes = area.value; save(state); });
  });
  function csvCell(value) { return '"' + String(value === undefined ? "" : value).replace(/"/g, '""') + '"'; }
  document.getElementById("download").addEventListener("click", function () {
    var all = ids(), missing = all.filter(function (id) { return !answered(id); });
    if (missing.length && !window.confirm(missing.length + " reports are not complete yet. Download anyway?")) { return; }
    var rows = [META.columns.map(csvCell).join(",")];
    all.forEach(function (id) {
      var s = state[id] || {};
      var row = [META.draw_id, META.reader, id].concat(META.questions.map(function (q) { return s[q] || ""; }), [s.notes || ""]);
      rows.push(row.map(csvCell).join(","));
    });
    var blob = new Blob(["\\ufeff" + rows.join("\\r\\n") + "\\r\\n"], { type: "text/csv;charset=utf-8" });
    var link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "c3_review_" + META.reader + "_" + META.draw_id + ".csv";
    document.body.appendChild(link); link.click(); document.body.removeChild(link);
  });
  refresh();
})();
"""


def annotated_html(text: str) -> str:
    """The report text, HTML-escaped, with the headers that the parser found marked."""
    pieces, position = [], 0
    for header in SEC.find_headers(text):
        pieces.append(html.escape(text[position:header.start]))
        label = html.escape(text[header.start:header.end])
        if header.section is None:
            pieces.append(f'<mark class="unmapped">{label}</mark><span class="tag">not in the list</span>')
        else:
            pieces.append(f'<mark>{label}</mark><span class="tag">{html.escape(header.section)}</span>')
        position = header.end
    pieces.append(html.escape(text[position:]))
    return "".join(pieces)


def parser_view(text: str) -> dict:
    """What the parser extracted from a text (shown to the reviewer; recomputed, not stored)."""
    extracted = SEC.extract_sections(text)
    input_text, source = SEC.section_input(text)
    comparison = SEC.comparison_section_text(text)
    return {
        "impression": extracted.get("impression"),
        "findings": extracted.get("findings"),
        "comparison_text": comparison,
        "comparison_category": TF.comparison_category(comparison),
        "input_source": source,
        "n_core_sections": SEC.count_core_sections(text),
    }


def shown(value) -> str:
    return "<em>(none)</em>" if value is None else (f"<pre>{html.escape(value)}</pre>" if value else "<em>(empty)</em>")


def render_card(item: dict) -> str:
    view = parser_view(item["text"])
    questions = []
    for question, answers in QUESTIONS.items():
        labels = {"yes": "yes", "no": "no", "na": "not applicable"}
        radios = "".join(
            f'<label><input type="radio" name="{item["review_id"]}_{question}" value="{answer}" '
            f'data-id="{item["review_id"]}" data-q="{question}"> {labels[answer]}</label>'
            for answer in answers
        )
        questions.append(f'<div class="q"><div>{html.escape(QUESTION_TEXT[question])}</div>{radios}</div>')
    return (
        f'<div class="card" data-id="{item["review_id"]}">'
        f'<h3>{item["review_id"]}</h3>'
        f'<pre>{annotated_html(item["text"])}</pre>'
        f'<div class="parser"><strong>Parser output.</strong> Core sections found: {view["n_core_sections"]} of 5. '
        f'Model input comes from: {html.escape(view["input_source"])}. '
        f'Comparison category: <strong>{html.escape(view["comparison_category"])}</strong>.'
        f'<div>Extracted impression:</div>{shown(view["impression"])}'
        f'<div>Extracted findings:</div>{shown(view["findings"])}'
        f'<div>Comparison section (first 300 characters):</div>{shown(view["comparison_text"])}</div>'
        f'{"".join(questions)}'
        f'<div class="small">Notes (stay on this computer):</div>'
        f'<textarea rows="2" data-id="{item["review_id"]}"></textarea>'
        f'</div>'
    )


def render_page(items: list[dict], reader: str, draw_id: str) -> str:
    meta = {"reader": reader, "draw_id": draw_id, "questions": list(QUESTIONS), "columns": CSV_COLUMNS}
    script = PAGE_SCRIPT.replace("__META__", json.dumps(meta).replace("</", "<\\/"))
    cards = "".join(render_card(item) for item in items)
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<title>C3 review {html.escape(reader)}</title><style>{PAGE_STYLE}</style></head><body>"
        f"<div class=\"bar\"><strong>C3 section extraction: review ({html.escape(reader)})</strong> "
        "<span id=\"status\"></span> <button id=\"download\" type=\"button\">Download CSV</button>"
        "<div class=\"small\">Blue = header found by the parser (the small tag is the section it was mapped to). "
        "Orange = looks like a header but is not in the fixed list. Your answers are kept in this browser "
        "while you work; download the CSV when you are done. This page contains report text: keep it on this "
        "computer.</div></div>"
        f"{cards}<script>{script}</script></body></html>"
    )


def draw_id_of(items: list[dict], seed: int) -> str:
    joined = "|".join(sorted(item["note_id"] for item in items))
    return hashlib.sha256(f"{seed}|{joined}".encode()).hexdigest()[:10]


def write_text_atomic(path: Path, content: str) -> None:
    partial = path.with_name(path.name + ".partial")
    try:
        partial.write_text(content, encoding="utf-8")
        partial.replace(path)
    finally:
        if partial.exists():
            partial.unlink()


def run_draw(processed: Path, seed: int = DEFAULT_SEED, n_random: int = DEFAULT_N_RANDOM,
             n_per_stratum: int = DEFAULT_N_PER_STRATUM, readers: int = 1, overwrite: bool = False,
             batch_size: int = 50_000, log=print) -> dict:
    if n_random < 10 or n_per_stratum < 1 or readers not in (1, 2) or batch_size <= 0:
        raise ValueError("n_random >= 10, n_per_stratum >= 1, readers 1 or 2, batch_size > 0")
    folder = processed / VIEW_DIR
    key_path = folder / KEY_FILE
    if key_path.exists() and not overwrite:
        raise ToolError(f"{key_path} already exists: a new draw would make finished reviews useless. "
                        "Use --overwrite only if you really want a new sample.")
    log(f"Drawing the sample (seed {seed}) ...")
    items, design = draw_sample(processed, seed, n_random, n_per_stratum, batch_size, log=log)
    draw_id = draw_id_of(items, seed)
    folder.mkdir(parents=True, exist_ok=True)
    key = {
        "tool_version": TOOL_VERSION, "draw_id": draw_id, "seed": seed, "text_rule": "R1",
        "rules_version": RULES_VERSION, "sections_version": SEC.SECTIONS_VERSION,
        "text_features_version": TF.TEXT_FEATURES_VERSION, "design": design,
        "items": {item["review_id"]: {"note_id": item["note_id"], "stratum": item["stratum"]} for item in items},
    }
    for number in range(1, readers + 1):
        reader = f"reader{number}"
        order = items if number == 1 else sorted(items, key=lambda i: sample_key(seed, reader, i["note_id"]))
        write_text_atomic(folder / f"c3_review_{reader}.html", render_page(order, reader, draw_id))
    write_text_atomic(key_path, json.dumps(key, indent=1, sort_keys=True) + "\n")
    sizes = {}
    for item in items:
        sizes[item["stratum"]] = sizes.get(item["stratum"], 0) + 1
    log(f"Draw {draw_id}: {len(items)} reports; review pages in {folder}")
    log("Reports per group: " + ", ".join(f"{name} {suppress(count)}" for name, count in sorted(sizes.items())))
    if design["strata_with_fewer_reports_than_requested"]:
        log("Strata with fewer reports than requested (all were taken): "
            + ", ".join(design["strata_with_fewer_reports_than_requested"]))
    return {"draw_id": draw_id, "n_items": len(items), "folder": str(folder)}


# ---------------------------------------------------------------------------------------------------
# the analysis
# ---------------------------------------------------------------------------------------------------


def read_ratings(path: Path, key: dict, reader: str, allow_incomplete: bool = False) -> dict[str, dict[str, str]]:
    """Ratings of one reader as {review_id: {question: answer}}; refuses anything unclear."""
    if not path.is_file():
        raise ToolError(f"{path} not found.")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ToolError(f"{path.name} has no rows.")
    missing = [c for c in CSV_COLUMNS if c not in rows[0]]
    if missing:
        raise ToolError(f"{path.name} lacks columns {missing}")
    ratings: dict[str, dict[str, str]] = {}
    readers = set()
    for row in rows:
        if row["draw_id"] != key["draw_id"]:
            raise ToolError(f"{path.name} belongs to another draw ({row['draw_id']}), not {key['draw_id']}.")
        review_id = row["review_id"]
        if review_id not in key["items"]:
            raise ToolError(f"{path.name}: unknown review id {review_id}.")
        if review_id in ratings:
            raise ToolError(f"{path.name}: review id {review_id} appears twice.")
        readers.add(row["reader"])
        answers = {}
        for question, allowed in QUESTIONS.items():
            value = (row.get(question) or "").strip().lower()
            if value == "":
                if not allow_incomplete:
                    raise ToolError(f"{path.name}: {review_id} has no answer for {question}.")
                continue
            if value not in allowed:
                raise ToolError(f"{path.name}: {review_id}, {question}: '{value}' is not one of {list(allowed)}.")
            answers[question] = value
        ratings[review_id] = answers
    if readers != {reader}:
        raise ToolError(f"{path.name} was made by {sorted(readers)}, expected {reader}.")
    if set(ratings) != set(key["items"]) and not allow_incomplete:
        raise ToolError(f"{path.name} does not cover all reviewed reports.")
    return ratings


def question_summary(answers: list[str], hide: bool = True, threshold: bool = False) -> dict:
    """Counts of one question. The total of the group is public, so the yes / no / not-applicable cells
    are shown together or not at all: if any of them is between 1 and 9, none is shown (otherwise the
    small cell could be calculated from the others)."""
    yes, no, na = (sum(a == value for a in answers) for value in ("yes", "no", "na"))
    n = yes + no
    out: dict = {}
    if hide and any(is_small(cell) for cell in (yes, no, na)):
        out["counts_shown"] = False
        out["reason"] = "a yes / no / not-applicable cell is between 1 and 9"
    else:
        out["counts_shown"] = True
        out.update({"yes": yes, "no": no, "not_applicable": na})
        if n:
            low, high = wilson_interval(yes, n)
            out.update({"yes_pct_of_rated": round(100 * yes / n, 1),
                        "ci95_pct": [round(100 * low, 1), round(100 * high, 1)]})
    if threshold and n:
        out["lower_bound_at_least_0.90"] = bool(wilson_interval(yes, n)[0] >= ACCEPTANCE_THRESHOLD)
    return out


def cohen_kappa(a: int, b: int, c: int, d: int) -> float | None:
    """Kappa of a 2 x 2 table (a = both yes, d = both no); None if it is not defined."""
    n = a + b + c + d
    if n == 0:
        return None
    observed = (a + d) / n
    expected = ((a + b) * (a + c) + (c + d) * (b + d)) / (n * n)
    if math.isclose(expected, 1.0):
        return None
    return round((observed - expected) / (1 - expected), 3)


def agreement_summary(first: dict, second: dict, hide: bool = True) -> dict:
    out: dict = {}
    for question in QUESTIONS:
        pairs = [(first[i].get(question), second[i].get(question)) for i in first if i in second]
        both = [(x, y) for x, y in pairs if x in ("yes", "no") and y in ("yes", "no")]
        one_only = [1 for x, y in pairs if (x in ("yes", "no")) != (y in ("yes", "no"))]
        n = len(both)
        a = sum(x == "yes" and y == "yes" for x, y in both)
        b = sum(x == "yes" and y == "no" for x, y in both)
        c = sum(x == "no" and y == "yes" for x, y in both)
        d = n - a - b - c
        entry: dict = {"n_both_rated": suppress(n) if hide else n,
                       "rated_applicable_by_one_reader_only": suppress(len(one_only)) if hide else len(one_only)}
        if n:
            agree = a + d
            safe = flag_count(agree, n) != SUPPRESSED
            if safe or not hide:
                entry["agreement_count"] = agree
                entry["agreement_pct"] = round(100 * agree / n, 1)
            else:
                entry["agreement_count"] = entry["agreement_pct"] = SUPPRESSED
            cells_safe = not any(is_small(x) for x in (a, b, c, d))
            if cells_safe or not hide:
                entry["cohen_kappa"] = cohen_kappa(a, b, c, d)
            else:
                entry["cohen_kappa"] = "not_published_small_cells"
        out[question] = entry
    return out


def group_members(key: dict) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {"random": [], "targeted_all": []}
    for review_id, info in key["items"].items():
        if info["stratum"] == "random":
            groups["random"].append(review_id)
        else:
            groups["targeted_all"].append(review_id)
            groups.setdefault(f"targeted:{info['stratum']}", []).append(review_id)
    return groups


def analyse_ratings(key: dict, first: dict, second: dict | None, hide: bool = True) -> dict:
    groups = group_members(key)
    result_groups = {}
    for name, members in sorted(groups.items()):
        entry: dict = {"n_reports": suppress(len(members)) if hide else len(members)}
        for question in QUESTIONS:
            answers = [first[i][question] for i in members if i in first and question in first[i]]
            entry[question] = question_summary(
                answers, hide, threshold=(name == "random" and question in THRESHOLD_QUESTIONS))
        result_groups[name] = entry
    result = {
        "tool_version": TOOL_VERSION,
        "draw_id": key["draw_id"],
        "text_rule": key["text_rule"],
        "rules_version": key["rules_version"],
        "sections_version": key["sections_version"],
        "text_features_version": key["text_features_version"],
        "provisional": True,
        "design": key["design"],
        "scope": "train split, addendum-only reports excluded; manual review of cleaned text (rule R1)",
        "acceptance_rule": {
            "status": "fixed on 2026-10-18, before the sample was drawn and before any rating was read",
            "questions": list(THRESHOLD_QUESTIONS),
            "group": "random",
            "reader": "reader1",
            "lower_end_of_95pct_wilson_interval_at_least": ACCEPTANCE_THRESHOLD,
        },
        "interpretation": "The random group estimates the share of train reports for which the parser is right. "
                          "The targeted groups are enriched on purpose and do not estimate it.",
        "groups": result_groups,
    }
    if second is not None:
        result["reader_agreement"] = agreement_summary(first, second, hide)
    return result


def write_json_atomic(data: dict, path: Path, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise ToolError(f"{path} already exists. Use --overwrite after checking it.")
    write_text_atomic(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


def run_analyse(processed: Path, results_dir: Path, reader1: Path, reader2: Path | None = None,
                overwrite: bool = False, allow_incomplete: bool = False, log=print) -> dict:
    key_path = processed / VIEW_DIR / KEY_FILE
    if not key_path.is_file():
        raise ToolError(f"{key_path} not found. Run the draw step first.")
    key = json.loads(key_path.read_text(encoding="utf-8"))
    first = read_ratings(reader1, key, "reader1", allow_incomplete)
    second = read_ratings(reader2, key, "reader2", allow_incomplete) if reader2 is not None else None
    safe = analyse_ratings(key, first, second, hide=True)
    exact = analyse_ratings(key, first, second, hide=False)
    exact["note"] = "EXACT numbers for the thesis text. Local file: do not commit, do not paste into chats."
    out_path = results_dir / "c3_validation.json"
    local_path = processed / VIEW_DIR / "c3_validation_exact_local.json"
    for path in (out_path, local_path):
        if path.exists() and not overwrite:
            raise ToolError(f"{path} already exists. Use --overwrite after checking it.")
    write_json_atomic(safe, out_path, overwrite)
    write_json_atomic(exact, local_path, overwrite)
    log(f"Wrote {out_path} (safe to share) and the exact numbers to {local_path} (local only).")
    random_group = safe["groups"].get("random", {})
    for question in THRESHOLD_QUESTIONS:
        flag = random_group.get(question, {}).get("lower_bound_at_least_0.90")
        log(f"Random sample, {question}: lower end of the 95 % interval at least 0.90? {flag}")
    return safe


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    draw = commands.add_parser("draw", help="draw the sample and write the review pages")
    draw.add_argument("--seed", type=int, default=DEFAULT_SEED)
    draw.add_argument("--n-random", type=int, default=DEFAULT_N_RANDOM)
    draw.add_argument("--n-per-stratum", type=int, default=DEFAULT_N_PER_STRATUM)
    draw.add_argument("--readers", type=int, choices=(1, 2), default=1)
    draw.add_argument("--overwrite", action="store_true")
    analyse = commands.add_parser("analyse", help="analyse the downloaded CSV files")
    analyse.add_argument("--reader1", type=Path, required=True)
    analyse.add_argument("--reader2", type=Path)
    analyse.add_argument("--allow-incomplete", action="store_true")
    analyse.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    from addenda.config import load_config      # local settings; imported here so the module imports without them

    processed = Path(load_config().processed)
    try:
        if args.command == "draw":
            run_draw(processed, args.seed, args.n_random, args.n_per_stratum, args.readers, args.overwrite)
        else:
            run_analyse(processed, REPO_ROOT / "results", args.reader1.expanduser(),
                        args.reader2.expanduser() if args.reader2 else None, args.overwrite, args.allow_incomplete)
    except (ToolError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
