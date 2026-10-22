#!/usr/bin/env python3
"""Local count: how do the findings of a report come out of the section extraction? (C3, after the manual validation)

Background. The manual validation of the section extraction (decision record C3, section 10) found that the extracted
findings are wrong in 22 of 120 rated reports, and the reader's notes name a sub-heading inside the findings as the
cause in 19 of them (section 10.3). By the rule of C3 (section 4) every header ends a section, so a sub-heading ends the
findings; and a findings header that is directly followed by a sub-heading has an empty section. This tool measures,
on ALL train reports, how often each of these happens. It does not change the parser.

Every train report (addendum-only ones excluded, one text rule) is put in one of three groups:
  none           no findings header
  empty          a findings header, but no findings section has text (typically the header is directly followed by a
                 sub-heading); the model input of such a report is the impression, or else the full text
  text           a findings section has text; then, how it ends:
    not_cut        at the end of the text or at a canonical header (impression, comparison, ...)
    cut_inside     at a header that is not a canonical section, and a canonical header follows later
                   (typical for a sub-heading between the findings and the next section)
    cut_trailing   at a header that is not a canonical section, and no canonical header follows
                   (typical for a signature or a closing line)
  A report with several findings sections is put in the first of cut_inside, cut_trailing, not_cut that applies; its
  findings are empty only if every findings section is empty.
For the reports in "empty": what follows the (first) findings header (a header that is not a canonical section, a canonical
header, or the end of the text), the labels of those headers, and the model input. For the reports in "text": the labels
of the headers that end the findings (labels seen in at least --min-label-reports reports) and the share of the text
between the findings header and the next canonical header that lies after the cut (median and quartiles). The cut
counts are also given for the reports whose model input is the findings (impression missing or empty), the 6.5 % group of
the first full run, which is where a cut matters for the model.

What it does not measure. A cut is an indicator and not an error rate: some headers that end the findings do so
rightly. The error rate is the reader's (decision record C3, 10.2 and 10.3). With --reader1 the tool crosses the
groups with the reader's answer on the findings question for the random sample, so that the two can be compared.

Privacy. Terminal output: aggregates only. A count of 1 to 9 is shown as "<10"; a hidden cell is also not derivable
from a shown total (cells of a breakdown with a public total are pooled or hidden together with another cell, as in
addenda.small_cells). Labels are shown only above a threshold. No report text, note_id, subject_id or review id is
printed. The exact numbers, all labels and the review ids of disagreements go to a local file in the processed folder
(never commit or paste it).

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

TOOL_VERSION = "0.2.0"
TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(TOOLS_DIR))

import c3_validation_sample as V  # noqa: E402
from addenda import sections as SEC  # noqa: E402
from addenda.small_cells import MIN_CELL, SUPPRESSED, is_small, pool_small_cells, suppress  # noqa: E402

SCRIPT = REPO_ROOT / "scripts" / "08_text_features.py"
CATEGORIES = ("cut_inside", "cut_trailing", "not_cut")                    # findings with text: how they end
FOLLOWS = ("unmapped_header", "canonical_header", "end_of_text")           # empty findings: what follows the header
ROW_EMPTY = "findings_empty"
ROW_NONE = "no_findings_header"
CROSS_ROWS = (*CATEGORIES, ROW_EMPTY, ROW_NONE)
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
    """How the findings of one report come out of the extraction. Holds no text."""

    status: str                   # "text", "empty" or "none"
    category: str | None          # status text: one of CATEGORIES
    label: str | None             # text and cut: label of the header that ends the findings; empty: label of the
                                  # non-canonical header that follows the findings header
    lost_share: float | None      # cut_inside only: share of the characters after the cut (see classify_findings)
    input_source: str | None      # section-based model input of the report (impression, findings, full); None if status none
    follows: str | None           # status empty: one of FOLLOWS

    @property
    def findings_are_the_input(self) -> bool:
        return self.input_source == "findings"


def classify_findings(text: str) -> FindingsCut:
    """How the findings of a text come out of the extraction.

    status "none": no findings header. Status "empty": a findings header but no findings section has text; ``follows``
    says what comes after the first findings header. Status "text": at least one findings section has text. Such a
    section is *cut* when the header after it is not a canonical section; it is cut_inside when a canonical header
    follows later, cut_trailing when none does. ``lost_share`` is, for the first cut_inside section, (characters from the
    start of the cutting header to the start of the next canonical header) divided by (characters from the end of the
    findings header to the start of that canonical header): the part of the findings-to-next-section text that the
    extraction leaves out. Several findings sections: the first cut_inside one decides, else the cut_trailing one (only the
    last findings section can be one, because a later findings header is itself a canonical header), else not_cut.
    """
    parts = SEC.split_sections(text)
    findings = [i for i, part in enumerate(parts) if part.header.section == "findings"]
    if not findings:
        return FindingsCut("none", None, None, None, None, None)
    source = SEC.profile_sections(text).input_source
    with_text = [i for i in findings if parts[i].body.strip()]
    if not with_text:
        i = findings[0]
        if i + 1 >= len(parts):
            return FindingsCut("empty", None, None, None, source, "end_of_text")
        if parts[i + 1].header.section is None:
            return FindingsCut("empty", None, parts[i + 1].header.label, None, source, "unmapped_header")
        return FindingsCut("empty", None, None, None, source, "canonical_header")
    inside = trailing = None
    for i in with_text:
        if i + 1 >= len(parts) or parts[i + 1].header.section is not None:
            continue
        later = next((k for k in range(i + 1, len(parts)) if parts[k].header.section is not None), None)
        if later is not None and inside is None:
            inside = (i, later)
        elif later is None:
            trailing = i
    if inside is not None:
        i, later = inside
        cut = parts[i + 1].header
        kept = cut.start - parts[i].header.end
        lost = parts[later].header.start - cut.start
        return FindingsCut("text", "cut_inside", cut.label, lost / (kept + lost), source, None)
    if trailing is not None:
        return FindingsCut("text", "cut_trailing", parts[trailing + 1].header.label, None, source, None)
    return FindingsCut("text", "not_cut", None, None, source, None)


# ---------------------------------------------------------------------------------------------------
# the tally
# ---------------------------------------------------------------------------------------------------


@dataclass
class Group:
    """Counts of reports whose findings have text (all of them, or those whose model input is the findings)."""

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
class EmptyGroup:
    """Counts of reports with a findings header and no findings text."""

    follows: Counter = field(default_factory=Counter)
    labels: Counter = field(default_factory=Counter)
    model_input: Counter = field(default_factory=Counter)

    @property
    def reports(self) -> int:
        return sum(self.follows.values())

    def add(self, cut: FindingsCut) -> None:
        self.follows[cut.follows] += 1
        self.model_input[cut.input_source] += 1
        if cut.label is not None:
            self.labels[cut.label] += 1


@dataclass
class Tally:
    """Counts only; nothing of the texts is kept."""

    scope_reports: int = 0
    with_findings: Group = field(default_factory=Group)          # findings with text
    findings_input: Group = field(default_factory=Group)         # findings with text and the findings are the model input
    empty: EmptyGroup = field(default_factory=EmptyGroup)
    sample_ids: frozenset = frozenset()
    sample_category: dict = field(default_factory=dict)          # note_id -> row of the cross table (random sample only)

    def add(self, note_id: str, text: str) -> None:
        self.scope_reports += 1
        cut = classify_findings(text)
        if note_id in self.sample_ids:
            self.sample_category[note_id] = ROW_NONE if cut.status == "none" else ROW_EMPTY if cut.status == "empty" else cut.category
        if cut.status == "empty":
            self.empty.add(cut)
        elif cut.status == "text":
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
    """A column of a table whose total is public: cells of 1 to 9 are hidden. The hidden cells together are the total
    minus the shown ones; when that sum is itself below 10 (one small cell, or a few that add up to less than 10) the
    smallest other non-zero cell is hidden too, so that no small cell can be calculated or pinned down."""
    out = {name: (SUPPRESSED if is_small(n) else n) for name, n in cells.items()}
    hidden = [name for name, n in cells.items() if is_small(n)]
    if hidden and sum(cells[name] for name in hidden) < MIN_CELL:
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
        "reports": suppress(group.reports),
        "how_the_findings_end": partition(counts),
        "labels_that_end_the_findings_cut_inside": dict(label_table(group.labels_inside, min_label_reports, top)),
        "labels_that_end_the_findings_cut_trailing": dict(label_table(group.labels_trailing, min_label_reports, top)),
        "share_of_the_text_after_the_cut_cut_inside": quartiles(group.lost_shares),
    }


def empty_summary(empty: EmptyGroup, min_label_reports: int, top: int) -> dict:
    return {
        "reports": suppress(empty.reports),
        "what_follows_the_findings_header": partition({name: empty.follows.get(name, 0) for name in FOLLOWS}),
        "labels_of_the_header_that_follows_not_a_canonical_section": dict(label_table(empty.labels, min_label_reports, top)),
        "model_input_of_these_reports": partition({name: empty.model_input.get(name, 0) for name in ("impression", "findings", "full")}),
    }


def shareable(tally: Tally, rule: str, min_label_reports: int = DEFAULT_MIN_LABEL_REPORTS, top: int = DEFAULT_TOP,
              cross: dict | None = None) -> dict:
    """What may be printed or pasted."""
    with_text = tally.with_findings.reports
    empty = tally.empty.reports
    none = tally.scope_reports - with_text - empty
    fallback = tally.findings_input.reports
    result = {
        "tool_version": TOOL_VERSION,
        "sections_version": SEC.SECTIONS_VERSION,
        "text_rule": rule,
        "scope": "train reports, addendum-only reports excluded",
        "counts_note": "a count of 1 to 9 is shown as '<10'; cells of a breakdown with a shown total are pooled when one is small",
        "reports_in_scope": tally.scope_reports,
        "reports_by_findings_group": partition({ROW_NONE: none, ROW_EMPTY: empty, "findings_text": with_text}),
        "findings_header_without_text": empty_summary(tally.empty, min_label_reports, top),
        "reports_with_findings_text": suppress(with_text),
        "reports_whose_model_input_is_the_findings": suppress(fallback),
        "share_of_scope_whose_model_input_is_the_findings": (
            None if is_small(fallback) or not tally.scope_reports else round(fallback / tally.scope_reports, 4)),
        "all_reports_with_findings_text": group_summary(tally.with_findings, min_label_reports, top),
        "reports_whose_model_input_is_the_findings_detail": group_summary(tally.findings_input, min_label_reports, top),
        "minimum_reports_per_label_shown": max(int(min_label_reports), MIN_CELL),
    }
    if cross is not None:
        result["random_sample_groups_against_the_reader"] = cross["shareable"]
    return result


# ---------------------------------------------------------------------------------------------------
# the groups against the reader (optional)
# ---------------------------------------------------------------------------------------------------


def cross_with_reader(key: dict, ratings: dict, sample_category: dict, require_all: bool = True) -> dict:
    """Cross-tab of the groups (rows) with the reader's answer on the findings question (columns), random sample."""
    random_ids = sorted(r for r, info in key["items"].items() if info["stratum"] == "random")
    exact = {row: {answer: 0 for answer in ANSWERS} for row in CROSS_ROWS}
    review_ids = {"cut_but_reader_yes": [], "reader_no_but_not_cut": [], "empty_but_reader_yes": [],
                  "no_header_but_reader_not_na": [], "reader_na_but_findings_header": []}
    missing = 0
    for review_id in random_ids:
        note_id = key["items"][review_id]["note_id"]
        category = sample_category.get(note_id)
        if category is None:
            missing += 1
            continue
        answer = ratings[review_id]["findings_ok"]
        exact[category][answer] += 1
        if category in ("cut_inside", "cut_trailing") and answer == "yes":
            review_ids["cut_but_reader_yes"].append(review_id)
        if category == "not_cut" and answer == "no":
            review_ids["reader_no_but_not_cut"].append(review_id)
        if category == ROW_EMPTY and answer == "yes":
            review_ids["empty_but_reader_yes"].append(review_id)
        if category == ROW_NONE and answer != "na":
            review_ids["no_header_but_reader_not_na"].append(review_id)
        if answer == "na" and category != ROW_NONE:
            review_ids["reader_na_but_findings_header"].append(review_id)
    if missing and require_all:
        raise V.ToolError(f"{missing} reports of the random sample were not found among the train reports analysed "
                          "(wrong text rule, or the sample does not belong to this data).")
    shown = {answer: hide_with_complement({row: exact[row][answer] for row in CROSS_ROWS}) for answer in ANSWERS}
    return {
        "exact": exact,
        "review_ids": review_ids,
        "shareable": {
            "note": "random sample of the manual validation (reader 1); columns are the reader's answer on the findings "
                    "question, rows the group of this tool; the totals of the columns are public (decision record C3, 10.2), "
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
    def percentiles(values: array):
        if not len(values):
            return None
        return dict(zip(("p25", "median", "p75"), (float(x) for x in np.percentile(np.frombuffer(values, dtype=float), [25, 50, 75]))))

    def group(g: Group) -> dict:
        return {
            "reports": g.reports,
            "categories": {name: g.categories.get(name, 0) for name in CATEGORIES},
            "labels_cut_inside": dict(g.labels_inside.most_common()),
            "labels_cut_trailing": dict(g.labels_trailing.most_common()),
            "lost_share_quartiles_exact": percentiles(g.lost_shares),
        }
    record = {
        "note": "EXACT numbers, all labels and review ids. Local file: do not commit, do not paste into chats.",
        "tool_version": TOOL_VERSION, "sections_version": SEC.SECTIONS_VERSION, "text_rule": rule,
        "reports_in_scope": tally.scope_reports,
        "reports_by_findings_group": {ROW_NONE: tally.scope_reports - tally.with_findings.reports - tally.empty.reports,
                                      ROW_EMPTY: tally.empty.reports, "findings_text": tally.with_findings.reports},
        "findings_header_without_text": {
            "reports": tally.empty.reports,
            "what_follows": {name: tally.empty.follows.get(name, 0) for name in FOLLOWS},
            "labels_of_the_unmapped_header_that_follows": dict(tally.empty.labels.most_common()),
            "model_input": dict(tally.empty.model_input),
        },
        "all_reports_with_findings_text": group(tally.with_findings),
        "reports_whose_model_input_is_the_findings": group(tally.findings_input),
    }
    if cross is not None:
        record["random_sample_groups_against_the_reader"] = {"exact": cross["exact"], "review_ids": cross["review_ids"]}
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
        name = (f"c3_findings_cut_{SEC.SECTIONS_VERSION}_tool{TOOL_VERSION}_{args.text_rule}{'_smoke' if args.max_batches else ''}"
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
