"""
Shared data loading for the prospective-cohort experiments.

Two prospective cohorts live in ``Data/raw`` as Excel files:

    prospective_199_mutual_rows_with_pao_9_columns (2).xlsx   ->  199 subjects, 7 risk factors
    prospective_226_mutual_rows_with_pao_8_columns (2).xlsx   ->  226 subjects, 6 risk factors

Each row has an id (``dioptra_id``) and an integer label (``dioptra_group_diagnosis``)
mapped to the four colorectal-progression classes::

    1 -> Healthy
    2 -> NAA   (non-advanced adenoma)
    3 -> AA    (advanced adenoma)
    4 -> CRC   (colorectal cancer)

Two feature configurations are supported per cohort:

    "risk"     -> only the risk factors that ship in the cohort's own file
    "matched"  -> those risk factors joined by id with the 39 protein biomarkers
                  from ``Data/processed/data.csv``

The label always comes from the prospective file (the cohort under study). One id
(CP16-00049) disagrees with the protein table's ``Group`` column; the prospective
label is kept and the disagreement is reported by ``check_label_consistency``.
"""

import os
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

COHORTS = {
    "199": "Data/raw/prospective_199_mutual_rows_with_pao_9_columns (2).xlsx",
    "226": "Data/raw/prospective_226_mutual_rows_with_pao_8_columns (2).xlsx",
}

ID_COL = "dioptra_id"
LABEL_COL = "dioptra_group_diagnosis"

# Fixed integer -> class-name mapping (progression order)
LABEL_MAP = {1: "Healthy", 2: "NAA", 3: "AA", 4: "CRC"}
CLASS_ORDER = ["Healthy", "NAA", "AA", "CRC"]

PROTEIN_SOURCE = "Data/processed/data.csv"
# Columns in data.csv that are NOT protein biomarkers
_NON_PROTEIN = {"DIOPTRAID", "Group", "class", "enrollment_age", "sex", "smoking_years"}


def _protein_columns(df):
    return [c for c in df.columns if c not in _NON_PROTEIN]


def load_cohort_raw(cohort):
    """Return the raw prospective dataframe for a cohort ('199' or '226')."""
    if cohort not in COHORTS:
        raise ValueError(f"Unknown cohort {cohort!r}; expected one of {list(COHORTS)}")
    return pd.read_excel(COHORTS[cohort])


def risk_columns(cohort):
    """Risk-factor feature columns shipped in the cohort's own file."""
    df = load_cohort_raw(cohort)
    return [c for c in df.columns if c not in (ID_COL, LABEL_COL)]


def check_label_consistency(cohort, protein_source=PROTEIN_SOURCE):
    """
    Compare each prospective label against the protein table's Group column.
    Returns a dataframe of mismatched rows (empty if all agree).
    """
    df = load_cohort_raw(cohort)[[ID_COL, LABEL_COL]].copy()
    df["mapped"] = df[LABEL_COL].map(LABEL_MAP)
    prot = pd.read_csv(protein_source)[["DIOPTRAID", "Group"]]
    m = df.merge(prot, left_on=ID_COL, right_on="DIOPTRAID", how="left")
    mism = m[m["mapped"] != m["Group"]]
    return mism[[ID_COL, LABEL_COL, "mapped", "Group"]].reset_index(drop=True)


def load_dataset(cohort, variables="risk", classes=4, protein_source=PROTEIN_SOURCE):
    """
    Build (X, y, class_names) for a given cohort / feature set / target.

    Parameters
    ----------
    cohort     : '199' or '226'
    variables  : 'risk'    -> the cohort's own risk factors only
                 'matched' -> risk factors + 39 protein biomarkers (joined by id)
    classes    : 4 -> multiclass (Healthy/NAA/AA/CRC)
                 2 -> binary     (Healthy vs Not Healthy)

    Returns
    -------
    X : DataFrame of features (index reset)
    y : integer-encoded target aligned to X
    class_names : list of class names in encoded order
    """
    df = load_cohort_raw(cohort).copy()

    # id + label integrity on the prospective file itself
    if df[ID_COL].duplicated().any():
        raise ValueError(f"Duplicate {ID_COL} values in cohort {cohort}")
    if df[LABEL_COL].isna().any():
        raise ValueError(f"Missing labels in cohort {cohort}")

    df["Group"] = df[LABEL_COL].map(LABEL_MAP)
    if df["Group"].isna().any():
        bad = sorted(df.loc[df["Group"].isna(), LABEL_COL].unique())
        raise ValueError(f"Unmapped label codes {bad} in cohort {cohort}")

    risk_cols = [c for c in df.columns if c not in (ID_COL, LABEL_COL, "Group")]

    if variables == "risk":
        feat = df[[ID_COL] + risk_cols].copy()
    elif variables == "matched":
        prot = pd.read_csv(protein_source)
        protein_cols = _protein_columns(prot)
        prot = prot[["DIOPTRAID"] + protein_cols]
        feat = df[[ID_COL] + risk_cols].merge(
            prot, left_on=ID_COL, right_on="DIOPTRAID", how="inner"
        )
        # matched join must preserve every prospective row
        if len(feat) != len(df):
            missing = set(df[ID_COL]) - set(feat[ID_COL])
            raise ValueError(
                f"{len(missing)} cohort-{cohort} ids missing from {protein_source}: "
                f"{sorted(missing)[:5]}"
            )
        feat = feat.drop(columns=["DIOPTRAID"])
        feature_cols = risk_cols + protein_cols
    else:
        raise ValueError(f"Unknown variables {variables!r}; expected 'risk' or 'matched'")

    if variables == "risk":
        feature_cols = risk_cols

    # align target to feat via id (inner join above preserves order/rows)
    id_to_group = dict(zip(df[ID_COL], df["Group"]))
    groups = feat[ID_COL].map(id_to_group)

    if classes == 2:
        groups = groups.apply(lambda g: "Healthy" if g == "Healthy" else "Not Healthy")
        class_names = ["Healthy", "Not Healthy"]
    elif classes == 4:
        class_names = [c for c in CLASS_ORDER if c in set(groups)]
    else:
        raise ValueError("classes must be 2 or 4")

    name_to_int = {name: i for i, name in enumerate(class_names)}
    y = groups.map(name_to_int).to_numpy()

    X = feat[feature_cols].reset_index(drop=True)
    return X, y, class_names
