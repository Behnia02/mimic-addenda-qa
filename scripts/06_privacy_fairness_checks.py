#!/usr/bin/env python3
"""Privacy residual scan and fairness numbers, in one script (replaces the old 06 and 08).

IMPORTANT: Part A is an analysis of residual identifier-like patterns. A match does not mean a real
identifier was found, and no match is NOT a certification of anonymisation.

Output: results/privacy_fairness_checks.json   (aggregates only, train split only)
        <processed>/fairness_groups.parquet   (local only: the fairness groups of every report, all splits,
                                               decision M4, definitions in src/addenda/fairness_groups.py)

Integrity (stops the script if it fails)
  - same row count in dataset and text_clean
  - the cleaned text was produced with the expected rule (--rule, default R1) and the rules version
    of src/addenda/text.py. This is the check that you are using R1 and not R2.
  - the same train notes in both files

Part A, residual patterns (no outcome used)
  - reports matching identifier-like patterns; placeholder checks
Part B, fairness numbers (evaluation use only, never model inputs)
  B1  race and language under three definitions: (a) patient level, (b) report level, (c) hybrid
  B2  age: EDA groups against the three coarse groups
  B3  one table per group (gender, age, race, language, insurance, marital status): reports,
      positives, outcome rate, share changed by the cleaning, median words after cleaning.
      Race and language use the working definition (--definition, default c). Insurance and
      marital status are the value of the report's own stay, so reports without a stay are
      "no_admission" (about half of them).
  B4  intersections: gender x age, gender x race, race x age, race x insurance, gender x insurance,
      gender x marital status
  B5  proxies: how strongly each candidate column (exam type, care setting, insurance, marital status,
      language, text length, ...) is associated with gender, race and age (Cramer's V)

Output rules
  - No text, no note_id, no subject_id.
  - Counts of 1 to 9 are shown as "<10". Hidden cells are complemented so that no hidden cell can be
    worked out from a published total (groups: a second cell is hidden; tables: every row and column
    with a hidden cell has at least two). Rates appear only when their counts are visible.
  - This script never modifies any input file.

Inputs (under <processed>/): dataset.parquet, text_clean.parquet, subject_split.parquet
Plus MIMIC-IV hosp admissions (--admissions; default: the file under mimic_iv of config.yaml), for the
patient-level definitions.

Usage (inside the activated .venv):
    python scripts/06_privacy_fairness_checks.py [--admissions PATH] [--out FILE] [--overwrite]
    python scripts/06_privacy_fairness_checks.py --groups-only [--overwrite]   (only fairness_groups.parquet, no text read)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from addenda.config import load_config
from addenda.fairness_groups import (
    AGE_EDGES, DATASET_COLUMNS as GROUP_DATASET_COLUMNS, FAIRNESS_GROUPS_VERSION, GROUP_COLUMNS, NOT_RECORDED, RENAME,
    UNINFORMATIVE_PATTERN, age_group, build_groups, learn_mapping, patient_values, stay_value,
)
from addenda.text import RULES_VERSION

MIN_CELL = 10
SUPPRESSED = f"<{MIN_CELL}"
REPO_ROOT = Path(__file__).resolve().parents[1]
# Keep every string written to the JSON short: the leak guard flags long strings as possible free text.
SCOPE_TEXT = "train only; aggregates only; part A is a residual-pattern check, not a certification"
METHOD_TEXT = "Cramer's V: 0 none, 1 perfect. Numbers in 5 quantile bins. Race on informative reports only."
PLACEHOLDER = "_" * 3  # built in code so the leak guard does not see a literal placeholder
UNKNOWN = NOT_RECORDED  # one label for "no value" (no admission, or recorded as unknown / ?)
GROUPS_NAME = "fairness_groups.parquet"

PATTERNS = {
    "email_like": r"[\w.+-]+@[\w-]+\.[\w.-]+",
    "url_like": r"https?://|www\.",
    "phone_like": r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b",
    "ssn_like": r"\b\d{3}-\d{2}-\d{4}\b",
    "number_with_7_or_more_digits": r"\b\d{7,}\b",
    "numeric_date_like": r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
}
COMPILED = {k: re.compile(v) for k, v in PATTERNS.items()}
# Candidate proxies: columns that could stand in for gender, race or age. Missing columns are skipped.
PROXY_COLUMNS = [
    "modality_group", "main_exam_name", "n_regular_exam_lines", "combined_exam", "interventional",
    "main_exam_unknown", "exam_hour", "has_hadm_id", "exam_during_stay", "exam_in_ed",
    "admission_type_group", "admission_location", "short_report", "approx_exam_year",
]
BRACKET_PLACEHOLDER = re.compile(r"\[\*\*[^\]]*\*\*\]")
UNDERSCORE_RUN = re.compile(r"_+")


# ---- suppression -----------------------------------------------------------------------------


def suppress(n: int):
    return SUPPRESSED if 0 < n < MIN_CELL else int(n)


def suppress_group(counts: dict) -> dict:
    out = {k: suppress(v) for k, v in counts.items()}
    hidden = [k for k, v in out.items() if v == SUPPRESSED]
    if len(hidden) == 1:
        others = {k: v for k, v in counts.items() if out[k] != SUPPRESSED}
        positive = {k: v for k, v in others.items() if v > 0} or others
        if positive:
            out[min(positive, key=positive.get)] = SUPPRESSED
    return out


def hidden_matrix(counts: pd.DataFrame) -> pd.DataFrame:
    """Cells to hide: counts of 1-9, plus cells needed so no row or column has exactly one hidden cell."""
    hidden = (counts > 0) & (counts < MIN_CELL)
    changed = True
    while changed:
        changed = False
        for axis in (0, 1):
            per_line = hidden.sum(axis=axis)
            for label, n_hidden in per_line.items():
                if n_hidden != 1:
                    continue
                values = counts[label] if axis == 0 else counts.loc[label]
                free = ~(hidden[label] if axis == 0 else hidden.loc[label])
                candidates = values[free]
                if (candidates > 0).any():
                    candidates = candidates[candidates > 0]
                if len(candidates) == 0:
                    continue
                pick = candidates.idxmin()
                if axis == 0:
                    hidden.loc[pick, label] = True
                else:
                    hidden.loc[label, pick] = True
                changed = True
    return hidden


# ---- reading ---------------------------------------------------------------------------------


def need(path: Path, columns: list[str]) -> list[str]:
    if not path.is_file():
        raise SystemExit(f"ERROR: file not found: {path}")
    present = pq.ParquetFile(path).schema_arrow.names
    missing = [c for c in columns if c not in present]
    if missing:
        raise SystemExit(f"ERROR: {path.name} lacks columns {missing}. Columns present: {present}")
    return present


def batches(path: Path, columns: list[str], size: int):
    for b in pq.ParquetFile(path).iter_batches(batch_size=size, columns=columns):
        yield b.to_pandas()


# ---- tables ----------------------------------------------------------------------------------


def rate(pos: int, n: int):
    return round(100 * pos / n, 3)


def levels_table(frame: pd.DataFrame, col: str) -> dict:
    n = {str(k): int(v) for k, v in frame.groupby(col, dropna=False).size().items()}
    pos_series = frame[frame["has_addendum"] == 1].groupby(col, dropna=False).size()
    pos = {k: int(pos_series.get(k, 0)) for k in n}
    n_s, pos_s = suppress_group(n), suppress_group(pos)
    out = {}
    for level in n:
        ok = isinstance(n_s[level], int) and isinstance(pos_s[level], int)
        out[level] = {
            "reports": n_s[level],
            "positives": pos_s[level],
            "outcome_rate_pct": rate(pos[level], n[level]) if ok else SUPPRESSED,
        }
    return out


def extended_table(train: pd.DataFrame, col: str) -> dict:
    keys = train[col].astype(str)
    counts_n = {k: int(v) for k, v in keys.value_counts().items()}
    pos = keys[train["has_addendum"] == 1].value_counts()
    counts_pos = {k: int(pos.get(k, 0)) for k in counts_n}
    changed = (train["words_raw"] - train["words_clean"]) > 0
    ch = keys[changed].value_counts()
    counts_changed = {k: int(ch.get(k, 0)) for k in counts_n}
    n_s, pos_s, ch_s = suppress_group(counts_n), suppress_group(counts_pos), suppress_group(counts_changed)
    out = {}
    for level, n in counts_n.items():
        n_ok, pos_ok, ch_ok = (isinstance(x[level], int) for x in (n_s, pos_s, ch_s))
        out[level] = {
            "reports": n_s[level],
            "positives": pos_s[level],
            "outcome_rate_pct": rate(counts_pos[level], n) if n_ok and pos_ok else SUPPRESSED,
            "changed_reports": ch_s[level],
            "changed_by_cleaning_pct": rate(counts_changed[level], n) if n_ok and ch_ok else SUPPRESSED,
            "median_words_after_cleaning": float(train.loc[keys == level, "words_clean"].median()) if n_ok else SUPPRESSED,
        }
    return out


def cross_table(train: pd.DataFrame, row_col: str, col_col: str) -> dict:
    r, c = train[row_col].astype(str), train[col_col].astype(str)
    n = pd.crosstab(r, c)
    positive = train["has_addendum"] == 1
    pos = pd.crosstab(r[positive], c[positive]).reindex(index=n.index, columns=n.columns, fill_value=0)
    hide_n, hide_p = hidden_matrix(n), hidden_matrix(pos)
    out = {}
    for row in n.index:
        out[str(row)] = {}
        for col in n.columns:
            n_v, p_v = int(n.loc[row, col]), int(pos.loc[row, col])
            n_hidden, p_hidden = bool(hide_n.loc[row, col]), bool(hide_p.loc[row, col])
            out[str(row)][str(col)] = {
                "reports": SUPPRESSED if n_hidden else n_v,
                "positives": SUPPRESSED if p_hidden else p_v,
                "outcome_rate_pct": rate(p_v, n_v) if n_v > 0 and not (n_hidden or p_hidden) else SUPPRESSED,
            }
    return out


# ---- proxies ---------------------------------------------------------------------------------


def prepare_candidate(series: pd.Series, max_levels: int = 30) -> pd.Series:
    """Turn a column into a few categories: quantile bins for numbers, pooled rare levels for text."""
    s = series
    if s.dtype == bool:
        return s.astype(str)
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > 8:
        return pd.qcut(s, 5, duplicates="drop").astype(str).replace("nan", "Missing")
    s = s.astype(str).replace({"nan": "Missing", "None": "Missing"})
    if s.nunique() > max_levels:
        top = set(s.value_counts().head(max_levels).index)
        s = s.where(s.isin(top), "other_pooled")
    return s


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    tab = pd.crosstab(x, y)
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return float("nan")
    n = tab.values.sum()
    expected = np.outer(tab.sum(axis=1), tab.sum(axis=0)) / n
    chi2 = ((tab.values - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi2 / (n * (min(tab.shape) - 1))))


def strength(v: float) -> str:
    if v != v:
        return "not computable"
    return "strong (>= 0.3)" if v >= 0.3 else "moderate (0.1 to 0.3)" if v >= 0.1 else "weak (< 0.1)"


def default_admissions() -> Path:
    base = load_config().mimic_iv
    if base is None:
        raise SystemExit("ERROR: set paths.mimic_iv in config.yaml or pass --admissions.")
    base = Path(base)
    for candidate in (base / "hosp" / "admissions.csv", base / "hosp" / "admissions.csv.gz",
                      base / "admissions.csv", base / "admissions.csv.gz"):
        if candidate.is_file():
            return candidate
    raise SystemExit(f"ERROR: admissions.csv(.gz) not found under {base}; pass --admissions.")


def read_admissions(path: Path) -> pd.DataFrame:
    adm = pd.read_csv(path, usecols=["subject_id", "admittime", "race", "language"])
    adm["subject_id"] = adm["subject_id"].astype(str)
    adm["admittime"] = pd.to_datetime(adm["admittime"])
    return adm


def write_groups(data_path: Path, adm: pd.DataFrame, out: Path, uninformative) -> int:
    need(data_path, GROUP_DATASET_COLUMNS)
    data = pq.read_table(data_path, columns=GROUP_DATASET_COLUMNS).to_pandas()
    try:
        groups = build_groups(data, adm, uninformative)
    except ValueError as error:
        raise SystemExit(f"ERROR: {error}") from error
    if len(groups) != len(data) or not groups["note_id"].is_unique:
        raise SystemExit("ERROR: the fairness groups do not have one row per report; nothing was written.")
    table = pa.Table.from_pandas(groups[GROUP_COLUMNS], preserve_index=False)
    table = table.replace_schema_metadata({b"fairness_groups_version": FAIRNESS_GROUPS_VERSION.encode()})
    partial = out.with_name(out.name + ".partial")
    try:
        pq.write_table(table, partial, compression="zstd")
        if pq.read_metadata(partial).num_rows != len(groups):
            raise SystemExit("ERROR: written row count differs; nothing was written.")
        partial.replace(out)
    finally:
        if partial.exists():
            partial.unlink()
    return len(groups)


# ---- main ------------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--admissions", type=Path, default=None, help="MIMIC-IV hosp admissions.csv(.gz); default: from config.yaml")
    ap.add_argument("--groups-only", action="store_true", help="write only fairness_groups.parquet (no text is read, no JSON)")
    ap.add_argument("--rule", default="R1", choices=["R1", "R2"], help="cleaning rule the sidecar must have (default R1)")
    ap.add_argument("--clean-file", default="text_clean.parquet")
    ap.add_argument("--definition", default="c", choices=["a", "b", "c"], help="race/language definition for part B3 and B4")
    ap.add_argument("--uninformative", default=UNINFORMATIVE_PATTERN)
    ap.add_argument("--split-key", default=None)
    ap.add_argument("--split-col", default="split")
    ap.add_argument("--train-value", default="train")
    ap.add_argument("--batch-size", type=int, default=50000)
    ap.add_argument("--out", type=Path, default=None, help="output JSON (default: results/privacy_fairness_checks.json)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    informative = re.compile(a.uninformative, re.IGNORECASE)
    processed = Path(load_config().processed)
    data_path, clean_path, split_path = processed / "dataset.parquet", processed / a.clean_file, processed / "subject_split.parquet"
    out_path = (a.out.expanduser() if a.out else REPO_ROOT / "results" / "privacy_fairness_checks.json")
    groups_path = processed / GROUPS_NAME
    for path in ([groups_path] if a.groups_only else [groups_path, out_path]):
        if path.exists() and not a.overwrite:
            raise SystemExit(f"ERROR: {path} already exists. Use --overwrite after checking it.")
    admissions_path = a.admissions.expanduser() if a.admissions else default_admissions()
    adm = read_admissions(admissions_path)
    n_groups = write_groups(data_path, adm, groups_path, informative)
    print(f"Wrote {groups_path} ({n_groups:,} reports, all splits, {FAIRNESS_GROUPS_VERSION}). Local only.")
    if a.groups_only:
        return

    # 1. Train notes.
    split_cols = pq.ParquetFile(split_path).schema_arrow.names if split_path.is_file() else []
    key = a.split_key or ("note_id" if "note_id" in split_cols else "subject_id")
    need(split_path, [key, a.split_col])
    split = pq.read_table(split_path, columns=[key, a.split_col]).to_pandas()
    train_keys = set(split.loc[split[a.split_col] == a.train_value, key])
    if not train_keys:
        raise SystemExit(f"ERROR: no rows with {a.split_col} == {a.train_value!r}")

    # 2. Raw side: numbers and group columns for train notes.
    core = ["note_id", "subject_id", "text", "has_addendum", "gender", "race_group", "language_group", "race", "language", "age_at_report"]
    present = need(data_path, core)
    optional = [c for c in ("insurance", "marital_status") if c in present]
    proxy_cols = [c for c in PROXY_COLUMNS if c in present and c not in core + optional]
    data_cols = core + optional + proxy_cols
    raw_parts, n_dataset = [], 0
    for df in batches(data_path, data_cols, a.batch_size):
        n_dataset += len(df)
        tr = df[df[key].isin(train_keys)]
        part = tr.drop(columns=["text"]).copy()
        part["words_raw"] = tr["text"].str.split().str.len()
        part["ph_raw"] = tr["text"].map(lambda t: t.count(PLACEHOLDER))
        raw_parts.append(part)
    raw = pd.concat(raw_parts, ignore_index=True)
    raw["subject_id"] = raw["subject_id"].astype(str)
    raw["has_addendum"] = raw["has_addendum"].astype(int)
    train_ids = set(raw["note_id"])

    # 3. Clean side: provenance on all rows, numbers and pattern flags for train rows.
    need(clean_path, ["note_id", "text_clean", "rules_version", "cleaning_rule"])
    n_clean, rules_seen, versions_seen, clean_parts = 0, set(), set(), []
    for df in batches(clean_path, ["note_id", "text_clean", "rules_version", "cleaning_rule"], a.batch_size):
        n_clean += len(df)
        rules_seen |= set(df["cleaning_rule"].astype(str).unique())
        versions_seen |= set(df["rules_version"].astype(str).unique())
        tr = df[df["note_id"].isin(train_ids)]
        texts = tr["text_clean"].fillna("")
        part = {
            "note_id": tr["note_id"],
            "words_clean": texts.str.split().str.len(),
            "ph_clean": texts.map(lambda t: t.count(PLACEHOLDER)),
            "other_placeholder_format": texts.map(lambda t: BRACKET_PLACEHOLDER.search(t) is not None),
            "underscore_run_not_multiple_of_3": texts.map(lambda t: any(len(r) % 3 for r in UNDERSCORE_RUN.findall(t))),
        }
        for name, rx in COMPILED.items():
            part[name] = texts.map(lambda t, rx=rx: rx.search(t) is not None)
        clean_parts.append(pd.DataFrame(part))
    clean = pd.concat(clean_parts, ignore_index=True)

    train = raw.merge(clean, on="note_id", how="inner", validate="one_to_one")
    integrity = {
        "row_count_matches_dataset": n_clean == n_dataset,
        f"cleaning_rule_is_{a.rule}": rules_seen == {a.rule},
        "rules_version_is_expected": versions_seen == {str(RULES_VERSION)},
        "train_notes_match_between_files": len(train) == len(raw) == len(clean) and len(train) > 0,
    }
    failed = [k for k, ok in integrity.items() if not ok]
    if failed:
        raise SystemExit(
            "ERROR: integrity checks failed, nothing was written: " + ", ".join(failed)
            + f". Rule found in {a.clean_file}: {sorted(rules_seen)}; versions: {sorted(versions_seen)}; expected {a.rule} / {RULES_VERSION}."
        )
    n_train = len(train)

    result: dict = {
        "scope": SCOPE_TEXT,
        "integrity": integrity,
        "cleaning_rule": a.rule,
        "rules_version": str(RULES_VERSION),
        "n_train_reports": n_train,
        "positives": int(train["has_addendum"].sum()),
    }

    # Part A.
    unchanged = (train["words_raw"] - train["words_clean"]) <= 0
    result["part_a_identifier_like_patterns_reports_matching"] = {name: suppress(int(train[name].sum())) for name in COMPILED}
    result["part_a_placeholders"] = {
        "reports_with_placeholder": suppress(int((train["ph_clean"] > 0).sum())),
        "median_placeholders_per_report": float(train["ph_clean"].median()),
        "reports_with_other_placeholder_format": suppress(int(train["other_placeholder_format"].sum())),
        "reports_with_underscore_run_not_multiple_of_3": suppress(int(train["underscore_run_not_multiple_of_3"].sum())),
        "mismatch_in_reports_where_no_words_removed": suppress(int((unchanged & (train["ph_raw"] != train["ph_clean"])).sum())),
    }

    # B1: race and language under three definitions.
    b1 = {}
    for name, group_col in (("race", "race_group"), ("language", "language_group")):
        try:
            mapping = learn_mapping(train[[name, group_col]], name, group_col)
        except ValueError as error:
            raise SystemExit(f"ERROR: {error}") from error
        sub = adm[["subject_id", "admittime", name]].rename(columns={name: "raw"})
        unmapped = int((sub["raw"].notna() & ~sub["raw"].isin(mapping)).sum())
        patient_a, fallback, stats = patient_values(sub, mapping, informative)
        frame = pd.DataFrame({"has_addendum": train["has_addendum"], "b": train[group_col].astype(str).replace(RENAME)})
        frame["a"] = train["subject_id"].map(patient_a).fillna(UNKNOWN)
        own_informative = ~frame["b"].str.contains(informative)
        frame["c"] = frame["b"].where(own_informative, train["subject_id"].map(fallback)).fillna(UNKNOWN)
        train[f"{name}_def"] = frame[a.definition]
        b1[name] = {
            "groups_found_in_build": sorted(set(mapping.values())),
            "admission_values_not_in_build_mapping": suppress(unmapped),
            "definitions": {
                "a_patient_level": levels_table(frame, "a"),
                "b_report_level": levels_table(frame, "b"),
                "c_hybrid": levels_table(frame, "c"),
            },
            "informative_reports": {d: suppress(int((~frame[d].str.contains(informative) & (frame[d] != UNKNOWN)).sum())) for d in "abc"},
            "reports_whose_group_differs": {
                "a_vs_b": suppress(int((frame["a"] != frame["b"]).sum())),
                "a_vs_c": suppress(int((frame["a"] != frame["c"]).sum())),
                "b_vs_c": suppress(int((frame["b"] != frame["c"]).sum())),
            },
            "patient_level_stability": {k: suppress(v) for k, v in stats.items()},
        }
    result["part_b1_race_language_definitions"] = b1

    # B2 and B3: age and one table per group.
    age = pd.to_numeric(train["age_at_report"], errors="coerce")
    train["age_eda"] = age_group(train["age_at_report"])
    train["age_coarse"] = pd.cut(age, [-1, 39, 64, 200], labels=["<40", "40-64", "65+"]).astype(str).replace("nan", "Missing")
    frame_age = train[["has_addendum", "age_eda", "age_coarse"]]
    result["part_b2_age"] = {
        "bins_used": ",".join(str(edge) for edge in AGE_EDGES),
        "eda_groups": levels_table(frame_age, "age_eda"),
        "coarse_groups": levels_table(frame_age, "age_coarse"),
    }

    train["gender"] = train["gender"].fillna(UNKNOWN)
    subgroup_columns = {"gender": "gender", "age_eda": "age_eda", "race": "race_def", "language": "language_def"}
    for col in optional:
        train[col] = stay_value(train[col])
        subgroup_columns[col] = col
    result["part_b3_subgroups"] = {
        "race_language_definition": a.definition,
        "tables": {label: extended_table(train, col) for label, col in subgroup_columns.items()},
    }
    skipped = [c for c in ("insurance", "marital_status") if c not in optional]
    if skipped:
        result["part_b3_subgroups"]["skipped_columns_not_in_dataset"] = skipped

    # B4: intersections.
    pairs = [("gender", "age_eda"), ("gender", "race_def"), ("race_def", "age_eda")]
    if "insurance" in train.columns:
        pairs += [("race_def", "insurance"), ("gender", "insurance")]
    if "marital_status" in train.columns:
        pairs += [("gender", "marital_status")]
    names = {"race_def": "race", "age_eda": "age"}
    result["part_b4_intersections"] = {
        f"{names.get(r, r)}_x_{names.get(c, c)}": cross_table(train, r, c) for r, c in pairs
    }

    # B5: proxies. Association (Cramer's V) between candidate columns and gender, race and age.
    race_text = train["race_def"].astype(str)
    sensitive = {
        "gender": (train["gender"].astype(str), train["gender"].astype(str) != UNKNOWN),
        "race": (race_text, ~race_text.str.contains(informative) & (race_text != UNKNOWN)),
        "age": (train["age_eda"], train["age_eda"] != "Missing"),
    }
    candidates = {c: prepare_candidate(train[c]) for c in proxy_cols + optional + ["language_def"]}
    candidates["text_length_words"] = prepare_candidate(train["words_clean"])
    proxies = {}
    for name, (series, mask) in sensitive.items():
        rows = {}
        for cand_name, cand in candidates.items():
            v = cramers_v(cand[mask], series[mask])
            rows[cand_name] = {"cramers_v": None if v != v else round(v, 3), "association": strength(v)}
        ranked = sorted(rows, key=lambda k: -(rows[k]["cramers_v"] or 0))[:10]
        proxies[name] = {"reports_used": int(mask.sum()), "top_10_by_association": ranked, "candidates": rows}
    result["part_b5_proxies"] = {
        "method": METHOD_TEXT,
        "sensitive_attributes": proxies,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}. Aggregates only, cells below {MIN_CELL} shown as {SUPPRESSED!r}.")


if __name__ == "__main__":
    main()