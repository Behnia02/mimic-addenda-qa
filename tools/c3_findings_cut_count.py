#!/usr/bin/env python3
"""Local count: how often do the findings end at a header that is not a canonical section? (C3, after the manual validation)

Background. The manual validation of the section extraction (decision record C3, section 10) found that the extracted
findings are wrong in 22 of 120 rated reports, and the reader's notes name a sub-heading inside the findings as the
cause in 19 of them (section 10.3). By the rule of C3 (section 4) every header ends a section, so a sub-heading ends the
findings. This tool measures, on ALL train reports, how often that happens. It does not change the parser.

What it counts (train reports, addendum-only ones excluded, one text rule; reports whose findings section has text):
  not_cut        the findings end at the end of the text or at a canonical header (impression, comparison, ...)
  cut_inside     the findings end at a header that is not a canonical section, and a canonical header follows later
                 (typical for a sub-heading between the findings and the next section)
  cut_trailing   the findings end at a header that is not a canonical section, and no canonical header follows
                 (typical for a signature or a closing line)
  A report with several findings sections is put in the first of cut_inside, cut_trailing, not_cut that applies.
  The same counts are given for the reports whose model input is the findings (impression missing or empty),
  the 6.5 % group of the first full run, which is where a cut matters for the model.
  For cut_inside: the labels of the headers that end the findings (labels seen in at least --min-label-reports reports),
  and the share of the text between the findings header and the next canonical header that lies after the cut
  (median and quartiles).

What it does not measure. A cut is an indicator and not an error rate: some headers that end the findings do so
rightly. The error rate is the reader's (decision record C3, 10.2 and 10.3). With --reader1 the tool crosses the
indicator with the reader's answer on the findings question for the random sample, so that the two can be compared.

Privacy. Terminal output: aggregates only. A count of 1 to 9 is shown as "<10"; a hidden cell is also not derivable
from a shown total (cells of a breakdown with a public total are pooled, as in addenda.small_cells). Labels are shown
only above a threshold. No report text, note_id, subject_id or review id is printed. The exact numbers, all labels and the
review ids of disagreements go to a local file in the processed folder (never commit or paste it).

Usage (activated .venv, repository root; a few minutes):
    python tools/c3_findings_cut_count.py [--text-rule R1] [--reader1 CSV] [--min-label-reports 100] [--top 25]
                                          [--max-batches N] [--overwrite]
"""

import argparse
import importlib.util
import json
import sys
from array import array
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

TOOL_VERSION = "0.1.0"
TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(TOOLS_DIR))

import c3_validation_sample as V  # noqa: E402
from addenda import sections as SEC  # noqa: E402
from addenda.small_cells import MIN_CELL, SUPPRESSED, is_small, pool_small_cells  # noqa: E402

SCRIPT = REPO_ROOT / "scripts" / "08_text_features.py"
CATEGORIES = ("cut_inside", "cut_trailing", "not_cut")
NO_FINDINGS = "no_findings"
CROSS_ROWS = (*CATEGORIES, NO_FINDINGS)
ANSWERS = ("yes", "no", "na")
OTHER_LABELS = "all other labels"
HIDDEN_COMPLEMENT = "hidden"
DEFAULT_MIN_LABEL_REPORTS = 100
DEFAULT_TOP = 25


# ---------------------------------------------------------------------------------------------------
# one report
# ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FindingsCut:
    """How the findings of one report end. Holds no text."""

    category: str                 # one of CATEGORIES
    label: str | None             # label of the header that ends the findings (cut categories only)
    lost_share: float | None      # cut_inside only: share of the characters after the cut (see classify_findings)
    findings_are_the_input: bool  # the section-based model input of this report is the findings


def classify_findings(text: str) -> FindingsCut | None:
    """How the findings of a text end; None if no findings section has text.

    A findings section with text is *cut* when the header after it is not a canonical section. It is cut_inside when a
    canonical header follows later, cut_trailing when none does. ``lost_share`` is, for the first cut_inside section,
    (characters from the start of the cutting header to the start of the next canonical header) divided by (characters
    from the end of the findings header to the start of that canonical header): the part of the findings-to-next-section
    text that the extraction leaves out. Several findings sections: the first cut_inside one decides, else the first
    cut_trailing one, else the report is not_cut.
    """
    parts = SEC.split_sections(text)
    inside = trailing = None
    has_findings = False
    for i, part in enumerate(parts):
        if part.header.section != "findings" or not part.body.strip():
            continue
        has_findings = True
        if i + 1 >= len(parts) or parts[i + 1].header.section is not None:
            continue
        later = next((k for k in range(i + 1, len(parts)) if parts[k].header.section is not None), None)
        if later is not None and inside is None:
            inside = (i, later)
        elif later is None and trailing is None:
            trailing = i
    if not has_findings:
        return None
    fallback = SEC.profile_sections(text).input_source == "findings"
    if inside is not None:
        i, later = inside
        cut = parts[i + 1].header
        kept = cut.start - parts[i].header.end
        lost = parts[later].header.start - cut.start
        return FindingsCut("cut_inside", cut.label, lost / (kept + lost), fallback)
    if trailing is not None:
        return FindingsCut("cut_trailing", parts[trailing + 1].header.label, None, fallback)
    return FindingsCut("not_cut", None, None, fallback)


# ---------------------------------------------------------------------------------------------------
# the tally
# ---------------------------------------------------------------------------------------------------


@dataclass
class Group:
    """Counts of one group of reports (all with findings, or those whose model input is the findings)."""

    categories: Counter = field(default_factory=Counter)
    labels_inside: Counter = field(default_factory=Counter)
    labels_trailing: Counter = field(default_factory=Counter)
    lost_shares: array = field(default_factory=lambda: array("d"))

    @property
    def reports(self) -> int:
        return sum(self.categories.values())

    def add(self, cut: FindingsCut) -> None:
        self.categories[cut.category] += 1
        if cut.category == "cut_inside":
            self.labels_inside[cut.label] += 1
            self.lost_shares.append(cut.lost_share)
        elif cut.category == "cut_trailing":
            self.labels_trailing[cut.label] += 1


@dataclass
class Tally:
    """Counts only; nothing of the texts is kept."""

    scope_reports: int = 0
    with_findings: Group = field(default_factory=Group)
    findings_input: Group = field(default_factory=Group)
    sample_ids: frozenset = frozenset()
    sample_category: dict = field(default_factory=dict)       # note_id -> category (only reports of the random sample)

    def add(self, note_id: str, text: str) -> None:
        self.scope_reports += 1
        cut = classify_findings(text)
        if note_id in self.sample_ids:
            self.sample_category[note_id] = cut.category if cut else NO_FINDINGS
        if cut is None:
            return
        self.with_findings.add(cut)
        if cut.findings_are_the_input:
            self.findings_input.add(cut)


# ---------------------------------------------------------------------------------------------------
# what may be printed
# ---------------------------------------------------------------------------------------------------


def partition(counts: dict) -> dict:
    """A breakdown whose total is shown: small cells are pooled so that none can be calculated (addenda.small_cells)."""
    published, _ = pool_small_cells(counts)
    return published


def hide_with_complement(cells: dict) -> dict:
    """A column of a table whose total is public: cells of 1 to 9 are hidden; if exactly one is hidden the smallest
    other non-zero cell is hidden too, so that no hidden cell is the total minus the shown ones."""
    out = {name: (SUPPRESSED if is_small(n) else n) for name, n in cells.items()}
    hidden = [name for name, n in cells.items() if is_small(n)]
    if len(hidden) == 1:
        others = sorted((n, name) for name, n in cells.items() if name not in hidden and n > 0)
        if others:
            out[others[0][1]] = HIDDEN_COMPLEMENT
    return out


def label_table(counter: Counter, min_reports: int, top: int) -> list:
    """[label, reports] for the labels seen in at least ``min_reports`` reports (at most ``top``), then the rest.

    The total of the table is public, so a rest of 1 to 9 reports is hidden together with the smallest listed label."""
    min_reports = max(int(min_reports), MIN_CELL)
    total = sum(counter.values())
    shown = {label: n for label, n in counter.most_common(top) if n >= min_reports}
    rest = total - sum(shown.values())
    table = dict(shown)
    if rest > 0:
        table[OTHER_LABELS] = rest
    cells = hide_with_complement(table)
    order = sorted(table, key=lambda label: (label == OTHER_LABELS, -table[label], label))
    return [[label, cells[label]] for label in order]


def quartiles(values: array) -> dict | None:
    """25th, 50th and 75th percentile of the lost shares; None when there are fewer than 10 values."""
    if len(values) < MIN_CELL:
        return None
    q25, q50, q75 = np.percentile(np.frombuffer(values, dtype=float), [25, 50, 75])
    return {"p25": round(float(q25), 3), "median": round(float(q50), 3), "p75": round(float(q75), 3)}


def group_summary(group: Group, min_label_reports: int, top: int) -> dict:
    counts = {name: group.categories.get(name, 0) for name in CATEGORIES}
    return {
        "reports": group.reports,
        "how_the_findings_end": partition(counts),
        "labels_that_end_the_findings_cut_inside": dict(label_table(group.labels_inside, min_label_reports, top)),
        "labels_that_end_the_findings_cut_trailing": dict(label_table(group.labels_trailing, min_label_reports, top)),
        "share_of_the_text_after_the_cut_cut_inside": quartiles(group.lost_shares),
    }


def shareable(tally: Tally, rule: str, min_label_reports: int = DEFAULT_MIN_LABEL_REPORTS, top: int = DEFAULT_TOP,
              cross: dict | None = None) -> dict:
    """What may be printed or pasted."""
    findings = tally.with_findings.reports
    fallback = tally.findings_input.reports
    result = {
        "tool_version": TOOL_VERSION,
        "sections_version": SEC.SECTIONS_VERSION,
        "text_rule": rule,
        "scope": "train reports, addendum-only reports excluded",
        "counts_note": "a count of 1 to 9 is shown as '<10'; cells of a breakdown with a shown total are pooled when one is small",
        "reports_in_scope": tally.scope_reports,
        "reports_with_findings_text": findings,
        "reports_whose_model_input_is_the_findings": fallback,
        "share_of_scope_whose_model_input_is_the_findings": round(fallback / tally.scope_reports, 4) if tally.scope_reports else None,
        "all_reports_with_findings_text": group_summary(tally.with_findings, min_label_reports, top),
        "reports_whose_model_input_is_the_findings_detail": group_summary(tally.findings_input, min_label_reports, top),
        "minimum_reports_per_label_shown": max(int(min_label_reports), MIN_CELL),
    }
    if cross is not None:
        result["random_sample_indicator_against_the_reader"] = cross["shareable"]
    return result


# ---------------------------------------------------------------------------------------------------
# the indicator against the reader (optional)
# ---------------------------------------------------------------------------------------------------


def cross_with_reader(key: dict, ratings: dict, sample_category: dict, require_all: bool = True) -> dict:
    """Cross-tab of the indicator (rows) with the reader's answer on the findings question (columns), random sample."""
    random_ids = sorted(r for r, info in key["items"].items() if info["stratum"] == "random")
    exact = {row: {answer: 0 for answer in ANSWERS} for row in CROSS_ROWS}
    review_ids = {"indicator_cut_inside_reader_yes": [], "reader_no_indicator_not_cut_inside": [],
                  "indicator_no_findings_reader_not_na": [], "reader_na_indicator_has_findings": []}
    missing = 0
    for review_id in random_ids:
        note_id = key["items"][review_id]["note_id"]
        category = sample_category.get(note_id)
        if category is None:
            missing += 1
            continue
        answer = ratings[review_id]["findings_ok"]
        exact[category][answer] += 1
        if category == "cut_inside" and answer == "yes":
            review_ids["indicator_cut_inside_reader_yes"].append(review_id)
        if answer == "no" and category != "cut_inside":
            review_ids["reader_no_indicator_not_cut_inside"].append(review_id)
        if category == NO_FINDINGS and answer != "na":
            review_ids["indicator_no_findings_reader_not_na"].append(review_id)
        if answer == "na" and category != NO_FINDINGS:
            review_ids["reader_na_indicator_has_findings"].append(review_id)
    if missing and require_all:
        raise V.ToolError(f"{missing} reports of the random sample were not found among the train reports analysed "
                          "(wrong text rule, or the sample does not belong to this data).")
    shown = {answer: hide_with_complement({row: exact[row][answer] for row in CROSS_ROWS}) for answer in ANSWERS}
    return {
        "exact": exact,
        "review_ids": review_ids,
        "shareable": {
            "note": "random sample of the manual validation (reader 1); columns are the reader's answer on the findings "
                    "question, rows the indicator of this tool; the totals of the columns are public (decision record C3, 10.2), "
                    "so when one cell of a column is hidden another one is hidden too; exact numbers and review ids are in the local file",
            "columns": shown,
        },
    }


# ---------------------------------------------------------------------------------------------------
# reading the data
# ---------------------------------------------------------------------------------------------------


def load_script():
    """The text-feature script, so that the scope and the metadata come from exactly the same code."""
    spec = importlib.util.spec_from_file_location("text_features_script_for_findings_cut_count", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scan(processed: Path, rule: str = "R1", batch_size: int = 50_000, max_batches: int = 0,
         sample_ids=frozenset(), log=print) -> Tally:
    """Train reports (addendum-only ones excluded) of the cleaned-text sidecar of one rule."""
    script = load_script()
    sidecar = processed / ("text_clean.parquet" if rule == "R1" else "text_clean_R2.parquet")
    if not sidecar.is_file():
        raise SystemExit(f"{sidecar.name} not found in {processed}")
    ids = pq.read_table(sidecar, columns=["note_id", "addendum_only_report"]).to_pandas()
    if max_batches:
        ids = ids.iloc[: max_batches * batch_size].reset_index(drop=True)
    info = script.read_metadata(processed, ids["note_id"], complete=max_batches == 0)
    in_scope = (info["split"].to_numpy() == "train") & (ids["addendum_only_report"].to_numpy() == 0)
    note_ids = ids["note_id"].to_numpy()
    log(f"Reports in scope (train, addendum-only excluded): {int(in_scope.sum()):,} of {len(ids):,}")
    tally = Tally(sample_ids=frozenset(sample_ids))
    offset = 0
    for number, batch in enumerate(pq.ParquetFile(sidecar).iter_batches(batch_size=batch_size, columns=["note_id", "text_clean"]), 1):
        if max_batches and number > max_batches:
            break
        frame = batch.to_pandas()
        size = len(frame)
        if not (frame["note_id"].to_numpy() == note_ids[offset: offset + size]).all():
            raise SystemExit("The order of the reports changed between the two readings of the file.")
        for note_id, text, wanted in zip(frame["note_id"], frame["text_clean"], in_scope[offset: offset + size]):
            if wanted:
                tally.add(note_id, text)
        offset += size
        if number % 5 == 0:
            log(f"  {offset:,} reports read ...")
    if offset != len(ids):
        raise SystemExit("Not all reports of the file were read.")
    if tally.scope_reports != int(in_scope.sum()):
        raise SystemExit("The number of reports analysed is not the number in scope.")
    return tally


def exact_record(tally: Tally, rule: str, cross: dict | None) -> dict:
    def group(g: Group) -> dict:
        return {
            "reports": g.reports,
            "categories": {name: g.categories.get(name, 0) for name in CATEGORIES},
            "labels_cut_inside": dict(g.labels_inside.most_common()),
            "labels_cut_trailing": dict(g.labels_trailing.most_common()),
            "lost_share_quartiles_exact": (dict(zip(("p25", "median", "p75"), (float(x) for x in np.percentile(
                np.frombuffer(g.lost_shares, dtype=float), [25, 50, 75])))) if len(g.lost_shares) else None),
        }
    record = {
        "note": "EXACT numbers, all labels and review ids. Local file: do not commit, do not paste into chats.",
        "tool_version": TOOL_VERSION, "sections_version": SEC.SECTIONS_VERSION, "text_rule": rule,
        "reports_in_scope": tally.scope_reports,
        "all_reports_with_findings_text": group(tally.with_findings),
        "reports_whose_model_input_is_the_findings": group(tally.findings_input),
    }
    if cross is not None:
        record["random_sample_indicator_against_the_reader"] = {"exact": cross["exact"], "review_ids": cross["review_ids"]}
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--text-rule", default="R1", choices=["R1", "R2"])
    parser.add_argument("--reader1", type=Path, help="complete CSV of reader 1 (manual validation): adds the comparison with the reader")
    parser.add_argument("--min-label-reports", type=int, default=DEFAULT_MIN_LABEL_REPORTS)
    parser.add_argument("--top", type=int, default=DEFAULT_TOP)
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--max-batches", type=int, default=0, help="smoke test: read only this many batches")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    from addenda.config import load_config      # local settings; imported here so the module imports without them

    try:
        processed = Path(load_config().processed)
        name = (f"c3_findings_cut_{SEC.SECTIONS_VERSION}_{args.text_rule}{'_smoke' if args.max_batches else ''}"
                "_exact_local_only.json")
        local = processed / name
        if local.exists() and not args.overwrite:
            raise V.ToolError(f"{local} already exists. Use --overwrite after checking it.")
        key = ratings = None
        sample_ids = frozenset()
        if args.reader1:
            key_path = processed / V.VIEW_DIR / V.KEY_FILE
            if not key_path.is_file():
                raise V.ToolError(f"{key_path} not found.")
            key = json.loads(key_path.read_text(encoding="utf-8"))
            if key.get("text_rule") != args.text_rule:
                raise V.ToolError(f"The sample was drawn on text rule {key.get('text_rule')}, not {args.text_rule}.")
            ratings = V.read_ratings(args.reader1.expanduser(), key, "reader1")
            sample_ids = frozenset(info["note_id"] for info in key["items"].values() if info["stratum"] == "random")
        tally = scan(processed, args.text_rule, args.batch_size, args.max_batches, sample_ids)
        cross = cross_with_reader(key, ratings, tally.sample_category, require_all=not args.max_batches) if key else None
        shared = shareable(tally, args.text_rule, args.min_label_reports, args.top, cross)
        V.write_json_atomic(exact_record(tally, args.text_rule, cross), local, args.overwrite)
    except (V.ToolError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print("\n########## COLA ISTO NO CHAT (so agregados) ##########")
    print(json.dumps(shared, indent=1))
    print("########## FIM ##########")
    print(f"\n(os numeros exatos, todos os rotulos e os ids de revisao ficam so no teu computador: {local}; nao partilhes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
