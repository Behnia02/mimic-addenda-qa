"""Test scoring: the locked pipeline, run once after the validation is closed (protocol §6u, §6aa).

Scores the test split with the SAVED final models of the round-2 candidates (scripts/20 CANDIDATES); nothing is
refitted, no label of the test split is read, and the scores are written next to the validation files with the same
names and `_test` instead of `_validation`, as scripts/21 (--split test) and tools/s5_temporal.py expect:

  B3        model_runs/b3final_*_<order>_<key>_full/b3_final_model.joblib       (scoring code of scripts/17)
  GBM+text  model_runs/gbmtextfinal_*_<order>_<key>_full/gbm_text_final_model.joblib (scoring code of scripts/18;
            its B3 input is the B3 test score written just before)
  encoder   dev_checkpoints/encfinal_<order>_<key>_full/fold5_model.pt            (scoring code of scripts/16; GPU)
  Stacking  weights refitted on the train out-of-fold scores (deterministic) and checked against the saved
            stacking_weights.json of its final fit, applied with ranks taken within the test split (scripts/19)

Modes
  --rehearsal   validation only, before the test: scores a seeded 2 % sample of the validation split through exactly
                the same code (B3, GBM+text, encoder) and the whole validation split for the stacking, and checks that
                every score equals the committed-run validation file. Writes nothing.
  (default)     the test. Refused unless results/validation/validation_closed.json is committed, the protocol has
                §6aa, and this script and the scripts it uses are committed and unchanged. A model whose test file
                already exists and passes the checks is skipped (resume after an interruption).

Nothing about individual reports is printed; the score files stay on this machine (never committed).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

SCRIPT_VERSION = "0.1.0"
REHEARSAL_FRAC = 0.02
GUARDED = ("scripts/22_test_scoring.py", "scripts/16_encoder_final.py", "scripts/17_b3_final.py",
           "scripts/18_gbm_text_final.py", "scripts/19_stacking_final.py", "scripts/20_validation_evaluation.py",
           "scripts/14_encoder_finetune.py", "tools/fusion_stacking.py", "tools/encoder_diagnostics.py",
           "tools/bootstrap_components.py", "src/addenda")
TOLERANCE = {"B3": 1e-6, "GBM+text": 1e-6, "encoder": 2e-3, "Stacking": 1e-9}   # encoder: GPU arithmetic


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


V20 = load_module("validation_evaluation_t", REPO_ROOT / "scripts" / "20_validation_evaluation.py")


# ---------------------------------------------------------------------------------------------------- names and gates

def parse_file(name: str) -> dict:
    """'<prefix>_<order hash>_<key>_full_validation.parquet' -> prefix, order hash, key."""
    stem = name[:-len("_full_validation.parquet")] if name.endswith("_full_validation.parquet") else None
    if stem is None:
        raise ValueError(f"{name}: not a full validation scores file")
    prefix, order, key = stem.rsplit("_", 2)
    return {"prefix": prefix, "order": order, "key": key}


def split_file(name: str, split: str) -> str:
    return name.replace("_validation.parquet", f"_{split}.parquet")


def candidates() -> dict:
    """Role -> candidate entry of scripts/20 (B3, GBM+text, encoder, Stacking), with the parsed file name."""
    by_family = {c["family"]: c for c in V20.CANDIDATES}
    roles = {"B3": by_family["B3"], "GBM+text": by_family["GBM"], "encoder": by_family["ENC"], "Stacking": by_family["FUS"]}
    return {role: {**c, **parse_file(c["file"])} for role, c in roles.items()}


def git(*args: str, root: Path = REPO_ROOT) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)


def committed_and_unchanged(paths, root: Path = REPO_ROOT) -> bool:
    tracked = all(git("ls-files", "--error-unmatch", p, root=root).returncode == 0 for p in paths)
    status = git("status", "--porcelain", "--", *paths, root=root)
    return tracked and status.returncode == 0 and status.stdout.strip() == ""


def test_gate(root: Path = REPO_ROOT) -> dict:
    """Stop unless the validation is closed (committed record), the protocol has §6aa and the code is committed."""
    closure = V20.closure_path(root)
    rel = closure.relative_to(root).as_posix()
    if not closure.is_file():
        sys.exit("The validation is not closed (scripts/20 --close-validation): the test is scored only after closure.")
    if not committed_and_unchanged([rel], root):
        sys.exit(f"Commit {rel} before the test run.")
    protocol = git("show", "HEAD:docs/modelling_protocol.md", root=root).stdout
    if "## 6aa." not in protocol:
        sys.exit("The committed protocol has no §6aa (amendment 1.9h).")
    if not committed_and_unchanged(list(GUARDED), root):
        sys.exit("Commit scripts/22 and the scripts and tools it uses (unchanged) before the test run.")
    record = json.loads(closure.read_text(encoding="utf-8"))
    names = [c["name"] for c in V20.CANDIDATES]
    if [c["name"] for c in record["candidates"]] != names:
        sys.exit("The candidates of the closed round differ from those of scripts/20.")
    return record


# ---------------------------------------------------------------------------------------------------- helpers

def table_of(ids, split: str, scores: np.ndarray):
    import pandas as pd

    return pd.DataFrame({"note_id": np.asarray(ids).astype(str), "split": split,
                         **{col: scores[:, j] for j, col in enumerate(V20.SCORE_COLUMNS)}})


def write_table(table, path: Path) -> None:
    partial = path.with_name(path.name + ".partial")
    table.to_parquet(partial, index=False)
    partial.replace(path)


def read_existing(path: Path, split: str):
    import pandas as pd

    table = pd.read_parquet(path)
    ok = (list(table.columns) == ["note_id", "split"] + V20.SCORE_COLUMNS and table["note_id"].is_unique
          and set(table["split"].astype(str)) == {split} and np.isfinite(table[V20.SCORE_COLUMNS].to_numpy()).all())
    if not ok:
        sys.exit(f"{path.name} exists but fails the checks: move it away and run again.")
    return table


def compare(role: str, got, reference_path: Path) -> float:
    """Largest absolute difference between rehearsal scores and the committed-run validation file (same reports)."""
    import pandas as pd

    ref = pd.read_parquet(reference_path).set_index("note_id")
    ids = got["note_id"].astype(str).to_numpy()
    if not pd.Index(ids).isin(ref.index).all():
        sys.exit(f"{role}: rehearsal reports are missing in {reference_path.name}")
    diff = np.abs(got[V20.SCORE_COLUMNS].to_numpy() - ref.loc[ids, V20.SCORE_COLUMNS].to_numpy()).max()
    if diff > TOLERANCE[role]:
        sys.exit(f"{role}: rehearsal scores differ from {reference_path.name} by {diff:.2e} (> {TOLERANCE[role]:.0e})")
    return float(diff)


def one_folder(base: Path, pattern: str) -> Path:
    found = sorted(base.glob(pattern))
    if len(found) != 1:
        sys.exit(f"expected exactly one {pattern} in {base}, found {len(found)}")
    return found[0]


# ---------------------------------------------------------------------------------------------------- scorers

def score_b3(processed: Path, c: dict, split: str, keep_ids=None, log=print):
    import joblib

    b3f = load_module("b3_final_t", REPO_ROOT / "scripts" / "17_b3_final.py")
    b3f.SPLITS = ("validation", "test")                     # this module only; scripts/17 itself still refuses test
    train, versions, fhash, ohash = b3f.C.prepare(processed, None, log)
    if ohash[:12] != c["order"]:
        sys.exit("B3: the train order hash differs from the one of the final fit")
    selected = b3f.C.load_selected(REPO_ROOT / "results", fhash)
    target, target_versions = b3f.load_split_features(processed, split)     # no outcome column
    if target_versions != versions:
        sys.exit("B3: the data versions of the split differ from those of train")
    if keep_ids is not None:
        target = target[target["note_id"].astype(str).isin(set(keep_ids))].reset_index(drop=True)
    folder = one_folder(processed / "model_runs", f"b3final_*_{c['order']}_{c['key']}_full")
    bundle = joblib.load(folder / "b3_final_model.joblib")
    b3f.check_bundle(bundle, selected, versions, fhash, ohash)
    df, _, mask = b3f.build_frame(train, target)
    reader = b3f.D.TextReader(b3f.D.files(processed)["clean"], df["note_id"], b3f.S.B3_TEXT_COLUMN, b3f.S.B3_BATCH)
    scores = b3f.score_reports(bundle, df, reader, selected, mask, f"B3 {split}", log)
    values = np.column_stack([scores[o] for o in b3f.S.OUTCOMES])
    return table_of(target["note_id"].to_numpy(), split, values)


def score_gbm(processed: Path, c: dict, split: str, b3_table, keep_ids=None, log=print):
    import joblib
    import pandas as pd

    g = load_module("gbm_final_t", REPO_ROOT / "scripts" / "18_gbm_text_final.py")
    b3f = load_module("b3_final_t2", REPO_ROOT / "scripts" / "17_b3_final.py")
    b3f.SPLITS = ("validation", "test")
    train, _, versions, fhash, ohash = g.train_cohort(processed, None, log)
    if ohash[:12] != c["order"]:
        sys.exit("GBM+text: the train order hash differs from the one of the final fit")
    selected = g.C.load_selected(REPO_ROOT / "results", fhash)
    rule = g.frozen_rule(REPO_ROOT / "results" / "models" / g.RULE_FILE, fhash, selected)
    target, target_versions = b3f.load_split_features(processed, split)
    if target_versions != versions:
        sys.exit("GBM+text: the data versions of the split differ from those of train")
    if keep_ids is not None:
        target = target[target["note_id"].astype(str).isin(set(keep_ids))].reset_index(drop=True)
    ids = target["note_id"].astype(str).to_numpy()
    b3 = b3_table.set_index("note_id")
    if not pd.Index(ids).isin(b3.index).all():
        sys.exit("GBM+text: the B3 scores lack some reports of the split")
    b3 = b3.loc[ids]
    b3_logit = {o: g.DS.logit(b3[f"score_{label}"].to_numpy()) for o, label in g.S.OUTCOMES.items()}
    context = {"rule_a": g.jsonable(rule), "selected_b2": g.jsonable(selected), "data_versions": g.jsonable(versions),
               "fold_hash": fhash, "train_order_hash": ohash, "lightgbm_version": g.lgb.__version__}
    folder = one_folder(processed / "model_runs", f"gbmtextfinal_*_{c['order']}_{c['key']}_full")
    bundle = joblib.load(folder / "gbm_text_final_model.joblib")
    g.check_bundle(bundle, context)
    columns = []
    for outcome in g.S.OUTCOMES:
        _, rate = g.DS.exam_rate_nested(train, target, outcome)
        X = g.make_matrix(target, selected[outcome]["use_f5"], bundle["levels"], b3_logit[outcome], rate)
        columns.append(bundle["models"][outcome].predict_proba(X)[:, 1])
    log(f"GBM+text {split}: {len(ids):,} reports scored")
    return table_of(ids, split, np.column_stack(columns))


def encoder_setup(processed: Path, c: dict):
    """scripts/14 configured exactly as for the encoder final fit; stops unless the settings key is reproduced."""
    e = load_module("encoder_final_t", REPO_ROOT / "scripts" / "16_encoder_final.py")
    ft = e.load_ft()
    run_dir = processed / "dev_checkpoints" / f"encfinal_{c['order']}_{c['key']}_full"
    meta = json.loads((run_dir / "final_meta.json").read_text(encoding="utf-8"))
    saved = meta["settings"]
    settings = {**e.configure(ft, saved.get("pos_repeat", 1), saved["micro_batch"],
                              saved.get("base_model", "bioclinicalbert")), "debug_frac": None}
    if ft.sha(json.dumps(settings, sort_keys=True))[:12] != c["key"]:
        sys.exit(f"encoder: the settings of {run_dir.name} do not reproduce its key {c['key']}")
    if not (run_dir / f"fold{e.FINAL_FOLD}_model.pt").is_file():
        sys.exit(f"encoder: the final weights are missing in {run_dir.name}")
    return e, ft, run_dir


def score_encoder(processed: Path, c: dict, split: str, device: str, frac=None, label=None, log=print):
    e, ft, run_dir = encoder_setup(processed, c)
    target = e.split_cohort(processed, split, ft)
    env = ft.Env(device, False)
    rows, logits = e.score_split(ft, env, processed, run_dir, target, label or split, frac)
    for name in (f"{label or split}_scores_partial.npy", f"{label or split}_scores_progress.json"):
        (run_dir / name).unlink(missing_ok=True)
    log(f"encoder {split}: {len(rows):,} reports scored")
    return table_of(target.note_id[rows], split, logits.astype(np.float64))


def score_stacking(processed: Path, c: dict, split: str, b3_table, enc_table, log=print):
    s19 = load_module("stacking_final_t", REPO_ROOT / "scripts" / "19_stacking_final.py")
    fs = s19.load_fs()
    diag = fs.load_diag()
    bc, ft = diag.load_tools()
    ft.apply_options(base_model=V20.ENCODER_BASE_MODEL)                 # tokenizer of the encoder for the flag
    cohort = ft.Cohort(processed, debug=False)
    b3_oof, enc_oof, truncated_train, _ = s19.train_inputs(processed, cohort, diag, bc, ft, V20.TRAIN_ENC_KEY, log)
    weights = s19.fit_weights(fs, b3_oof, enc_oof, truncated_train, cohort.fold, cohort.y, ft.N_FOLDS)
    folder = one_folder(processed / "model_runs", f"stackingfinal_*_{c['order']}_{c['key']}_full")
    saved = json.loads((folder / "stacking_weights.json").read_text(encoding="utf-8"))["weights"]
    if s19.weights_table(fs, weights) != saved:
        sys.exit("Stacking: the refitted weights differ from the saved weights of the final fit")
    ids = enc_table["note_id"].astype(str).to_numpy()
    b3 = b3_table.set_index("note_id").loc[ids, V20.SCORE_COLUMNS].to_numpy(dtype=np.float64)
    enc = enc_table[V20.SCORE_COLUMNS].to_numpy(dtype=np.float64)
    truncated = s19.validation_truncated(diag, processed, ft, ids, processed / "diagnostics")
    scores = s19.apply_weights(fs, weights, b3, enc, truncated)
    if not np.isfinite(scores).all():
        sys.exit("Stacking: some scores are not finite")
    log(f"Stacking {split}: {len(ids):,} reports scored ({100 * truncated.mean():.2f} % truncated)")
    return table_of(ids, split, scores)


# ---------------------------------------------------------------------------------------------------- modes

def rehearsal(processed: Path, device: str) -> int:
    import pandas as pd

    c = candidates()
    files = {role: processed / "scores" / x["file"] for role, x in c.items()}
    ids = pd.read_parquet(files["encoder"], columns=["note_id"])["note_id"].astype(str).to_numpy()
    rng = np.random.default_rng(V20.S.SEED + 22)
    keep = set(ids[rng.choice(len(ids), size=max(1, round(REHEARSAL_FRAC * len(ids))), replace=False)])
    print(f"rehearsal on validation: {len(keep):,} sampled reports (B3, GBM+text, encoder); all reports (stacking)")
    b3 = score_b3(processed, c["B3"], "validation", keep)
    print(f"check: B3 max |difference| {compare('B3', b3, files['B3']):.1e}")
    b3_full = pd.read_parquet(files["B3"])
    gbm = score_gbm(processed, c["GBM+text"], "validation", b3_full, keep)
    print(f"check: GBM+text max |difference| {compare('GBM+text', gbm, files['GBM+text']):.1e}")
    e, ft, _ = encoder_setup(processed, c["encoder"])
    target = e.split_cohort(processed, "validation", ft)
    frac = len(keep) / target.n
    enc = score_encoder(processed, c["encoder"], "validation", device, frac=frac, label="rehearsal")
    print(f"check: encoder max |difference| {compare('encoder', enc, files['encoder']):.1e}")
    stack = score_stacking(processed, c["Stacking"], "validation", b3_full, pd.read_parquet(files["encoder"]))
    print(f"check: Stacking max |difference| {compare('Stacking', stack, files['Stacking']):.1e}")
    print("Rehearsal passed: the test path reproduces the validation scores of the final models. Nothing was written.")
    print("Nothing about individual reports was printed.")
    return 0


def test_run(processed: Path, device: str) -> int:
    record = test_gate()
    c = candidates()
    print(f"validation closed after round {record['closed_after_round']}; final model {record['final_decision']['final']}")
    out = {role: processed / "scores" / split_file(x["file"], "test") for role, x in c.items()}
    t0, tables = time.time(), {}

    def done_or(role, make):
        if out[role].is_file():
            tables[role] = read_existing(out[role], "test")
            print(f"{out[role].name} exists and passes the checks: skipped")
        else:
            tables[role] = make()
            write_table(tables[role], out[role])
            print(f"written (local, not committed): {out[role].name}")

    done_or("B3", lambda: score_b3(processed, c["B3"], "test"))
    done_or("GBM+text", lambda: score_gbm(processed, c["GBM+text"], "test", tables["B3"]))
    done_or("encoder", lambda: score_encoder(processed, c["encoder"], "test", device))
    done_or("Stacking", lambda: score_stacking(processed, c["Stacking"], "test", tables["B3"], tables["encoder"]))
    reference = tables["encoder"]["note_id"].astype(str).to_numpy()
    for role, table in tables.items():
        if not np.array_equal(table["note_id"].astype(str).to_numpy(), reference):
            sys.exit(f"{role}: the test reports or their order differ from the encoder file")
    meta = {"script_version": SCRIPT_VERSION, "code_commit": git("rev-parse", "HEAD").stdout.strip(),
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "closed_after_round": record["closed_after_round"], "files": {r: p.name for r, p in out.items()},
            "test_reports": int(len(reference)), "minutes": round((time.time() - t0) / 60, 1),
            "local_only": "never commit; the test scores stay on this machine"}
    (processed / "diagnostics").mkdir(parents=True, exist_ok=True)
    (processed / "diagnostics" / "test_scoring_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"test: {len(reference):,} reports scored by the four final models in {meta['minutes']} min")
    print("Next: scripts/21_validation_analyses.py --split test. Nothing about individual reports was printed.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rehearsal", action="store_true", help="validation only: reproduce the validation scores")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = ap.parse_args(argv)
    from addenda.config import load_config

    processed = Path(load_config().processed)
    return rehearsal(processed, args.device) if args.rehearsal else test_run(processed, args.device)


if __name__ == "__main__":
    sys.exit(main())
