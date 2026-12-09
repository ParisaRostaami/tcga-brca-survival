"""Tiny synthetic raw tables in the same layout as the cBioPortal download."""

import pandas as pd
import pytest

PATIENTS = [
    # id, sex, stage, neoadjuvant, os_months, os_status, subtype
    ("P1", "Female", "STAGE IIA", "No", "30.0", "0:LIVING", "BRCA_LumA"),
    ("P2", "Female", "STAGE IIIC", "No", "12.5", "1:DECEASED", "BRCA_Basal"),
    ("P3", "Male", "STAGE I", "No", "50.0", "0:LIVING", "BRCA_LumA"),
    ("P4", "Female", "STAGE IV", "No", "8.0", "1:DECEASED", "BRCA_Her2"),
    ("P5", "Female", "STAGE X", "No", "20.0", "0:LIVING", "BRCA_LumB"),
    ("P6", "Female", "STAGE IA", "Yes", "40.0", "0:LIVING", "BRCA_LumA"),
    ("P7", "Female", "STAGE IB", "No", "0.0", "0:LIVING", "BRCA_LumA"),
    ("P8", "Female", "STAGE IIB", "No", "70.0", "1:DECEASED", ""),
]


@pytest.fixture
def raw_dir(tmp_path):
    pat = pd.DataFrame(
        [
            {
                "patientId": pid,
                "AGE": 50 + i,
                "SEX": sex,
                "AJCC_PATHOLOGIC_TUMOR_STAGE": stage,
                "HISTORY_NEOADJUVANT_TRTYN": neo,
                "OS_MONTHS": os_m,
                "OS_STATUS": os_s,
                "PFS_MONTHS": os_m,
                "PFS_STATUS": "1:PROGRESSION" if os_s.startswith("1") else "0:CENSORED",
                "SUBTYPE": sub or None,
                "RACE": "White",
            }
            for i, (pid, sex, stage, neo, os_m, os_s, sub) in enumerate(PATIENTS)
        ]
    )
    pat.to_csv(tmp_path / "clinical_patient.csv", index=False)
    smp = pd.DataFrame(
        {
            "sampleId": [p[0] + "-01" for p in PATIENTS],
            "patientId": [p[0] for p in PATIENTS],
            "CANCER_TYPE_DETAILED": "Breast Invasive Ductal Carcinoma",
        }
    )
    smp.to_csv(tmp_path / "clinical_sample.csv", index=False)
    expr = pd.DataFrame(
        {
            "sampleId": [p[0] + "-01" for p in PATIENTS],
            "patientId": [p[0] for p in PATIENTS],
            "ESR1": [1023.0, 0.0, 7.0, 15.0, 31.0, 63.0, 127.0, 255.0],
        }
    )
    expr.to_csv(tmp_path / "expression_pam50.csv", index=False)
    return tmp_path
