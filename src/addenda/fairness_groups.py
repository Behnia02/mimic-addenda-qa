from __future__ import annotations

import re

import pandas as pd

FAIRNESS_GROUPS_VERSION = "M4-v1"
NOT_RECORDED = "not_recorded"
NO_ADMISSION = "no_admission"
RENAME = {"unknown": NOT_RECORDED}
UNINFORMATIVE_PATTERN = r"unknown|not_recorded|unable|declin|no_admission|^\?$|^$"
AGE_EDGES = (17, 30, 45, 60, 70, 80)
AGE_LABELS = tuple([f"{lo}-{hi - 1}" for lo, hi in zip(AGE_EDGES, AGE_EDGES[1:])] + [f"{AGE_EDGES[-1]}+"])
MISSING_AGE = "Missing"


def uninformative_regex(pattern: str = UNINFORMATIVE_PATTERN) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


def learn_mapping(pairs: pd.DataFrame, raw: str, group: str) -> dict:
    pairs = pairs[[raw, group]].dropna(subset=[raw]).drop_duplicates()
    if (pairs.groupby(raw)[group].nunique() > 1).any():
        raise ValueError(f"some {raw} values map to more than one {group}; cannot learn a mapping.")
    return {k: RENAME.get(v, v) for k, v in zip(pairs[raw], pairs[group])}


def patient_values(admissions: pd.DataFrame, mapping: dict, uninformative: re.Pattern):
    a = admissions.dropna(subset=["raw"]).copy()
    counts = a.groupby(["subject_id", "raw"]).size().reset_index(name="n")
    counts = counts.sort_values(["subject_id", "n", "raw"], ascending=[True, False, True])
    patient_level = counts.drop_duplicates("subject_id").set_index("subject_id")["raw"].map(mapping).fillna(NOT_RECORDED)

    a["group"] = a["raw"].map(mapping)
    a = a[a["group"].notna() & ~a["group"].astype(str).str.contains(uninformative)]
    g = a.groupby(["subject_id", "group"]).agg(n=("raw", "size"), last=("admittime", "max")).reset_index()
    g = g.sort_values(["subject_id", "n", "last"], ascending=[True, False, False])
    fallback = g.drop_duplicates("subject_id").set_index("subject_id")["group"]
    per_patient = g.groupby("subject_id")["n"].agg(["size", lambda s: int((s == s.max()).sum())])
    per_patient.columns = ["distinct", "n_top"]
    stats = {
        "patients_with_informative_values": int(len(per_patient)),
        "patients_with_more_than_one_informative_value": int((per_patient["distinct"] > 1).sum()),
        "patients_with_a_tie_for_most_frequent_informative_value": int((per_patient["n_top"] > 1).sum()),
    }
    return patient_level, fallback, stats


def report_level(group_column: pd.Series) -> pd.Series:
    return group_column.astype(str).replace(RENAME)


def hybrid(own: pd.Series, subject_id: pd.Series, fallback: pd.Series, uninformative: re.Pattern) -> pd.Series:
    informative = ~own.str.contains(uninformative)
    return own.where(informative, subject_id.map(fallback)).fillna(NOT_RECORDED)


def age_group(age: pd.Series) -> pd.Series:
    years = pd.to_numeric(age, errors="coerce")
    cut = pd.cut(years, list(AGE_EDGES) + [200], right=False, labels=list(AGE_LABELS))
    return cut.astype("object").where(cut.notna(), MISSING_AGE).astype(str)


def stay_value(column: pd.Series) -> pd.Series:
    return column.astype(str).replace({"nan": "Missing", "None": "Missing"}).replace(RENAME)


def build_groups(data: pd.DataFrame, admissions: pd.DataFrame, uninformative: re.Pattern | None = None) -> pd.DataFrame:
    uninformative = uninformative or uninformative_regex()
    subject = data["subject_id"].astype(str)
    adm = admissions.copy()
    adm["subject_id"] = adm["subject_id"].astype(str)
    adm["admittime"] = pd.to_datetime(adm["admittime"])
    out = pd.DataFrame({"note_id": data["note_id"].astype(str).to_numpy(), "fairness_groups_version": FAIRNESS_GROUPS_VERSION})
    for name, group_column in (("race", "race_group"), ("language", "language_group")):
        mapping = learn_mapping(data, name, group_column)
        _, fallback, _ = patient_values(adm[["subject_id", "admittime", name]].rename(columns={name: "raw"}), mapping,
                                        uninformative)
        own = report_level(data[group_column])
        out[f"{name}_group_def"] = hybrid(own, subject, fallback, uninformative).to_numpy()
    out["age_group"] = age_group(data["age_at_report"]).to_numpy()
    out["gender"] = data["gender"].fillna(NOT_RECORDED).astype(str).to_numpy()
    for column in ("insurance", "marital_status"):
        out[column] = stay_value(data[column]).to_numpy()
    out["has_linked_stay"] = data["has_hadm_id"].astype("int8").to_numpy()
    return out


GROUP_COLUMNS = ["note_id", "fairness_groups_version", "race_group_def", "language_group_def", "age_group", "gender",
                 "insurance", "marital_status", "has_linked_stay"]
DATASET_COLUMNS = ["note_id", "subject_id", "race", "race_group", "language", "language_group", "age_at_report",
                   "gender", "insurance", "marital_status", "has_hadm_id"]
