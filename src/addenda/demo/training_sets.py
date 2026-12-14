"""Three disjoint sets of training reports for the LLM step (WP6 and WP7, plan O12), drawn once before prompt work.

Why
---
Prompts are developed on one set (development), the model is chosen on a second (choice) and the LLM wording of the
rule cards is checked on a third (wording). Nothing tuned on one set is evaluated on it. All three come from the
training split only: validation is kept for the thesis analyses (O18) and test is not used (rules R6 and R7).

How (no label, no score and no outcome is read)
-----------------------------------------------
1. Eligible pool: training-split reports with a known exam name that are not very short (as the demo builder).
2. A seeded sample of candidates with at most one report per patient, so no two sets share a patient.
3. The checklist gates (addenda.demo.gates) on every candidate: which items would fire.
4. Per set, rarest item first: seeded reports that fire the item until it fires the minimum number of times; then
   seeded random reports up to the set size, so ordinary reports (where most items do not fire) are in the sets
   too. At most ``max_per_exam`` reports of one exam name per set.
5. Each set is written as a file of base cases (format 0.2) under <processed>/demo/training_sets/, with a manifest of
   counts and hashes (no text, no identifiers) for the decision log.

Drawn once: the run refuses an output folder that already holds a set. A new draw is a decision-log entry.
Privacy: the files hold MIMIC text and stay under <processed>/demo/. The run prints counts and hashes only.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from addenda.config import _is_inside_repo
from addenda.demo import gates as G
from addenda.demo.enrich import _cases_module, _git_state, subject_of

SETS_VERSION = "training-sets-v1"
SEED = 20261207
N_CANDIDATES = 30000
MAX_PER_EXAM = 4
# (set name, case-id code, size, minimum number of reports on which each listed item fires)
SPECS = (
    ("development", "DEV", 40, {item: 8 for item in G.ITEMS}),
    ("choice", "CHO", 40, {item: 8 for item in G.ITEMS}),
    ("wording", "WRD", 40, {"left_right": 20, "comparison": 20}),
)
CASE_DATE = "2026-03-02"            # placeholder date of the format; MIMIC dates are shifted and not used
EMPTY_TIMESTAMPS = {"assigned_at": None, "opened_at": None, "blind_saved_at": None, "submitted_at": None,
                    "closed_at": None}


class SetsError(RuntimeError):
    """The sets cannot be drawn as specified: nothing is written."""


@dataclass(frozen=True)
class Candidate:
    note_id: str
    exam: str
    fired: frozenset                 # names of the checklist items whose gate fires on this report


# --- pure parts (tested on made-up values) ----------------------------------------------------------------------

def flag(value) -> bool:
    """A 0/1 or boolean flag; missing (None, NaN) counts as not set."""
    if value is None or value != value:
        return False
    return bool(value)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def one_per_subject(note_ids: list[str], rng) -> list[str]:
    """The note ids in a seeded random order, keeping the first report of each patient only."""
    seen, out = set(), []
    for i in rng.permutation(len(note_ids)):
        note = note_ids[int(i)]
        subject = subject_of(note)
        if subject not in seen:
            seen.add(subject)
            out.append(note)
    return out


def draw_sets(pool: list[Candidate], specs=SPECS, seed: int = SEED, max_per_exam: int = MAX_PER_EXAM
              ) -> dict[str, list[int]]:
    """Indices into ``pool`` for every set. Sets are disjoint, seeded and meet their minimums, or SetsError."""
    rng = np.random.default_rng(seed)
    order = [int(i) for i in rng.permutation(len(pool))]
    position = {i: k for k, i in enumerate(order)}
    frequency: dict[str, int] = {}
    for c in pool:
        for item in c.fired:
            frequency[item] = frequency.get(item, 0) + 1

    used: set[int] = set()
    out: dict[str, list[int]] = {}
    for name, _code, size, minimums in specs:
        chosen: list[int] = []
        per_exam: dict[str, int] = {}
        counts = {item: 0 for item in minimums}

        def free(i: int) -> bool:
            return i not in used and (not max_per_exam or per_exam.get(pool[i].exam, 0) < max_per_exam)

        def take(i: int) -> None:
            used.add(i)
            chosen.append(i)
            per_exam[pool[i].exam] = per_exam.get(pool[i].exam, 0) + 1
            for item in pool[i].fired:
                if item in counts:
                    counts[item] += 1

        for item in sorted(minimums, key=lambda k: (frequency.get(k, 0), k)):        # rarest item first
            for i in order:
                if counts[item] >= minimums[item]:
                    break
                if item in pool[i].fired and free(i):
                    take(i)
            if counts[item] < minimums[item]:
                raise SetsError(f"set '{name}': only {counts[item]} of {minimums[item]} reports firing '{item}' "
                                "are available; draw more candidates")
        if len(chosen) > size:
            raise SetsError(f"set '{name}': the minimums need {len(chosen)} reports, more than the size {size}")
        for i in order:                                                              # fill with random reports
            if len(chosen) >= size:
                break
            if free(i):
                take(i)
        if len(chosen) < size:
            raise SetsError(f"set '{name}': only {len(chosen)} of {size} reports available; draw more candidates")
        out[name] = sorted(chosen, key=position.__getitem__)
    return out


def build_case(code: str, number: int, note_id: str, exam: str, text: str, set_name: str) -> dict:
    """A base case (format 0.2) for the LLM step. No label, score, context or outcome is attached."""
    return {
        "schema_version": "0.2",
        "case_id": f"{code}-{number:03d}",
        "data_mode": "mimic",
        "exam_type": exam,
        "exam_date": CASE_DATE,
        "report_text": text,
        "selection": {"source": "random", "note_id": note_id, "training_set": set_name, "sets_version": SETS_VERSION},
        "status": "pending",
        "assigned_reviewer": None,
        "rule_flags": [],
        "checklist": [],
        "u1": None,
        "blind_verdict": None,
        "findings": [],
        "final_outcome": None,
        "outcome_changed": None,
        "change_reason": None,
        "clinical_check": None,
        "timestamps": dict(EMPTY_TIMESTAMPS),
        "history": [],
    }


# --- data steps --------------------------------------------------------------------------------------------------

def run(processed: Path, out_dir: Path, seed: int = SEED, n_candidates: int = N_CANDIDATES, specs=SPECS,
        max_per_exam: int = MAX_PER_EXAM, echo=print) -> dict:
    """Draw and write the sets. Returns the manifest (counts and hashes only)."""
    import pyarrow.parquet as pq

    processed, out_dir = Path(processed), Path(out_dir)
    if _is_inside_repo(out_dir):
        raise SetsError("the sets hold MIMIC text: write them outside the repository (<processed>/demo/)")
    files = {name: out_dir / f"{name}_cases.json" for name, *_ in specs}
    manifest_file = out_dir / "manifest.json"
    if manifest_file.exists() or any(p.exists() for p in files.values()):
        raise SetsError(f"the sets are drawn once and {out_dir.name}/ already holds one; a new draw is a "
                        "decision-log entry (move the old folder away first)")
    cases_mod = _cases_module()

    split = pq.read_table(processed / "subject_split.parquet", columns=["subject_id", "split"]).to_pandas()
    train = set(split.loc[split["split"].astype(str) == "train", "subject_id"].astype(str))
    ds = pq.read_table(processed / "dataset.parquet",
                       columns=["note_id", "main_exam_unknown", "short_report", "main_exam_name"]).to_pandas()
    ds["note_id"] = ds["note_id"].astype(str)
    in_train = ds["note_id"].map(subject_of).isin(train)
    unknown = ds["main_exam_unknown"].map(flag).astype(bool)
    short = ds["short_report"].map(flag).astype(bool)
    pool_ds = ds.loc[in_train & ~unknown & ~short, ["note_id", "main_exam_name"]]
    echo(f"eligible training reports: {len(pool_ds):,} (training split, known exam name, not very short)")

    rng = np.random.default_rng(seed)
    ids = one_per_subject(pool_ds["note_id"].tolist(), rng)[:n_candidates]
    exam_of = dict(zip(pool_ds["note_id"], pool_ds["main_exam_name"].astype(str)))
    clean = pq.read_table(processed / "text_clean.parquet", columns=["note_id", "text_clean", "cleaning_rule"],
                          filters=[("note_id", "in", ids)]).to_pandas()
    clean["note_id"] = clean["note_id"].astype(str)
    if set(clean["cleaning_rule"].astype(str)) != {"R1"}:
        raise SetsError("text_clean.parquet is not the R1 text")
    text_of = dict(zip(clean["note_id"], clean["text_clean"]))

    pool: list[Candidate] = []
    for k, note in enumerate(ids, 1):
        text = text_of.get(note)
        if isinstance(text, str) and text.strip():
            gates = G.all_gates(text, exam_of[note])
            pool.append(Candidate(note, exam_of[note], frozenset(n for n, g in gates.items() if g.fires)))
        if k % 5000 == 0:
            echo(f"gates: {k:,}/{len(ids):,} candidates")
    fired_pool = {item: sum(item in c.fired for c in pool) for item in G.ITEMS}
    echo(f"candidates: {len(pool):,} (seeded, one report per patient); items firing: {fired_pool}")

    picked = draw_sets(pool, specs, seed + 1, max_per_exam)
    subjects = [subject_of(pool[i].note_id) for idx in picked.values() for i in idx]
    if len(subjects) != len(set(subjects)):
        raise SetsError("internal check failed: two sets share a patient")

    manifest = {"version": SETS_VERSION, "rule_versions": G.RULE_VERSIONS, "git": _git_state(), "seed": seed,
                "eligible": int(len(pool_ds)), "candidates": len(pool), "max_per_exam": max_per_exam, "sets": {}}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, code, size, minimums in specs:
        idx = picked[name]
        cases = [build_case(code, k, pool[i].note_id, pool[i].exam, text_of[pool[i].note_id], name)
                 for k, i in enumerate(idx, 1)]
        for case in cases:
            cases_mod.validate_case(case)
        data = json.dumps(cases, indent=2, ensure_ascii=False)
        tmp = files[name].with_suffix(".tmp")
        tmp.write_text(data, encoding="utf-8")
        tmp.replace(files[name])
        manifest["sets"][name] = {
            "file": files[name].name, "cases": len(cases), "minimums": dict(minimums),
            "items_fired": {item: sum(item in pool[i].fired for i in idx) for item in G.ITEMS},
            "exam_names": len({pool[i].exam for i in idx}),
            "file_sha256": sha256_text(data),
            "notes_sha256": sha256_text("\n".join(sorted(pool[i].note_id for i in idx))),
        }
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    echo(json.dumps(manifest, indent=2))
    echo(f"written: {', '.join(p.name for p in files.values())} and manifest.json; no text or identifier printed")
    return manifest
