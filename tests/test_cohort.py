import pandas as pd

from brca_survival import cohort


def test_inclusion_criteria_and_flow(raw_dir):
    df, flow = cohort.build(raw_dir)
    # P3 male, P4 stage IV, P5 stage X, P6 neoadjuvant, P7 zero follow-up are excluded
    assert sorted(df["patient_id"]) == ["P1", "P2", "P8"]
    assert flow["patients"].tolist() == [8, 7, 5, 4, 3]
    assert flow["excluded"].tolist() == [0, 1, 2, 1, 1]


def test_recoding(raw_dir):
    df, _ = cohort.build(raw_dir)
    row = df.set_index("patient_id")
    assert row.loc["P2", "stage"] == "III"
    assert row.loc["P2", "subtype"] == "Basal"
    assert row.loc["P2", "os_event"] == 1 and row.loc["P1", "os_event"] == 0
    assert row.loc["P2", "pfs_event"] == 1
    assert pd.isna(row.loc["P8", "subtype"])


def test_expression_is_log2_rsem_plus_one(raw_dir):
    df, _ = cohort.build(raw_dir)
    row = df.set_index("patient_id")
    assert row.loc["P1", "g_ESR1"] == 10.0  # log2(1023 + 1)
    assert row.loc["P2", "g_ESR1"] == 0.0
    assert cohort.gene_columns(df) == ["g_ESR1"]


def test_table_one_counts(raw_dir):
    df, _ = cohort.build(raw_dir)
    t1 = cohort.table_one(df)
    assert t1.loc["Patients, n", "All"] == "2"  # P8 has no subtype
    assert t1.loc["Deaths, n (%)", "Basal"] == "1 (100.0%)"
