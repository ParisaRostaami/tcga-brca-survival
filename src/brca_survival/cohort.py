"""Build the analysis cohort from the raw cBioPortal tables.

Inclusion (applied in this order, counts recorded for a flow table):
  1. female patients
  2. AJCC pathologic stage I-III (stage IV, stage X and missing stage excluded)
  3. no neoadjuvant therapy before resection
  4. overall-survival time > 0

Outcomes are in months: ``os_time``/``os_event`` (overall survival) and
``pfs_time``/``pfs_event`` (progression-free survival; TCGA-CDR PFI).
Expression is log2(RSEM + 1) for the 50 PAM50 genes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

STAGE_GROUP = {
    "STAGE I": "I", "STAGE IA": "I", "STAGE IB": "I",
    "STAGE II": "II", "STAGE IIA": "II", "STAGE IIB": "II",
    "STAGE III": "III", "STAGE IIIA": "III", "STAGE IIIB": "III", "STAGE IIIC": "III",
    "STAGE IV": "IV",
}  # fmt: skip

SUBTYPE = {
    "BRCA_LumA": "LumA",
    "BRCA_LumB": "LumB",
    "BRCA_Her2": "Her2",
    "BRCA_Basal": "Basal",
    "BRCA_Normal": "Normal-like",
}
SUBTYPE_ORDER = ["LumA", "LumB", "Her2", "Basal", "Normal-like"]


def _status(series: pd.Series) -> pd.Series:
    """cBioPortal codes status as '1:DECEASED' / '0:LIVING'; keep the leading digit."""
    return pd.to_numeric(series.astype("string").str.split(":").str[0], errors="coerce")


def build(raw_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (cohort, flow). ``cohort`` has one row per included patient."""
    raw = Path(raw_dir)
    pat = pd.read_csv(raw / "clinical_patient.csv")
    smp = pd.read_csv(raw / "clinical_sample.csv")
    expr = pd.read_csv(raw / "expression_pam50.csv")

    df = pd.DataFrame(
        {
            "patient_id": pat["patientId"],
            "age": pd.to_numeric(pat["AGE"], errors="coerce"),
            "sex": pat["SEX"],
            "stage_raw": pat["AJCC_PATHOLOGIC_TUMOR_STAGE"],
            "stage": pat["AJCC_PATHOLOGIC_TUMOR_STAGE"].map(STAGE_GROUP),
            "subtype": pat["SUBTYPE"].map(SUBTYPE),
            "neoadjuvant": pat["HISTORY_NEOADJUVANT_TRTYN"],
            "race": pat["RACE"],
            "os_time": pd.to_numeric(pat["OS_MONTHS"], errors="coerce"),
            "os_event": _status(pat["OS_STATUS"]),
            "pfs_time": pd.to_numeric(pat["PFS_MONTHS"], errors="coerce"),
            "pfs_event": _status(pat["PFS_STATUS"]),
        }
    )
    hist = smp.drop_duplicates("patientId").set_index("patientId")["CANCER_TYPE_DETAILED"]
    df["histology"] = df["patient_id"].map(hist)

    flow = [("TCGA-BRCA PanCancer Atlas patients", len(df))]
    steps = [
        ("female", df["sex"].eq("Female")),
        ("stage I-III", df["stage"].isin(["I", "II", "III"])),
        ("no neoadjuvant therapy", df["neoadjuvant"].eq("No")),
        ("overall-survival time > 0", df["os_time"].gt(0) & df["os_event"].notna()),
    ]
    keep = pd.Series(True, index=df.index)
    for label, mask in steps:
        keep &= mask
        flow.append((label, int(keep.sum())))
    df = df[keep].copy()

    df["stage"] = pd.Categorical(df["stage"], ["I", "II", "III"])
    df["subtype"] = pd.Categorical(df["subtype"], SUBTYPE_ORDER)
    df["os_event"] = df["os_event"].astype(int)

    genes = [c for c in expr.columns if c not in ("sampleId", "patientId")]
    log_expr = np.log2(expr.set_index("patientId")[genes].astype(float) + 1)
    log_expr.columns = [f"g_{g}" for g in genes]
    df = df.join(log_expr, on="patient_id")
    df = df.drop(columns=["sex", "neoadjuvant"]).reset_index(drop=True)

    flow_df = pd.DataFrame(flow, columns=["step", "patients"])
    flow_df["excluded"] = (-flow_df["patients"].diff()).fillna(0).astype(int)
    return df, flow_df


def gene_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("g_")]


def table_one(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive table by PAM50 subtype (patients with a subtype call)."""
    d = df.dropna(subset=["subtype"])
    groups = {"All": d, **{str(s): g for s, g in d.groupby("subtype", observed=True)}}
    rows: dict[str, dict[str, str]] = {}

    def add(name, fn):
        rows[name] = {k: fn(g) for k, g in groups.items()}

    add("Patients, n", lambda g: f"{len(g)}")
    add("Age, median (IQR)", lambda g: _median_iqr(g["age"]))
    for st in ["I", "II", "III"]:
        add(f"Stage {st}, n (%)", lambda g, st=st: _n_pct(g["stage"].eq(st)))
    add("Deaths, n (%)", lambda g: _n_pct(g["os_event"].eq(1)))
    add("Progression events, n (%)", lambda g: _n_pct(g["pfs_event"].eq(1)))
    add("Observed time, months, median (IQR)", lambda g: _median_iqr(g["os_time"]))
    return pd.DataFrame(rows).T


def _median_iqr(x: pd.Series) -> str:
    q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
    return f"{med:.1f} ({q1:.1f}-{q3:.1f})"


def _n_pct(mask: pd.Series) -> str:
    return f"{int(mask.sum())} ({100 * mask.mean():.1f}%)"


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Build the cohort and write flow and Table 1")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="results/tables")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df, flow = build(args.raw)
    flow.to_csv(out / "cohort_flow.csv", index=False)
    t1 = table_one(df)
    t1.to_csv(out / "table1.csv")
    (out / "table1.md").write_text(t1.to_markdown())
    print(flow.to_string(index=False))
    print(t1.to_string())


if __name__ == "__main__":
    main()
