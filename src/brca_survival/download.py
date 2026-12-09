"""Download TCGA-BRCA (PanCancer Atlas) clinical data and PAM50 gene expression
from the public cBioPortal REST API. Standard library only.

    python -m brca_survival.download --out data/raw

Writes:
    clinical_patient.csv   one row per patient, one column per clinical attribute
    clinical_sample.csv    one row per sample
    expression_pam50.csv   samples x PAM50 genes, RSEM (batch-normalised, from cBioPortal)
    manifest.json          when and from where the files were fetched, with checksums
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import urllib.request
from collections import defaultdict
from pathlib import Path

API = "https://www.cbioportal.org/api"
STUDY = "brca_tcga_pan_can_atlas_2018"
EXPRESSION_PROFILE = f"{STUDY}_rna_seq_v2_mrna"
SAMPLE_LIST = f"{STUDY}_all"

# Parker et al., J Clin Oncol 2009; current HGNC symbols
# (ORC6L -> ORC6, KNTC2 -> NDC80, CDCA1 -> NUF2)
PAM50 = [
    "ACTR3B",
    "ANLN",
    "BAG1",
    "BCL2",
    "BIRC5",
    "BLVRA",
    "CCNB1",
    "CCNE1",
    "CDC20",
    "CDC6",
    "CDH3",
    "CENPF",
    "CEP55",
    "CXXC5",
    "EGFR",
    "ERBB2",
    "ESR1",
    "EXO1",
    "FGFR4",
    "FOXA1",
    "FOXC1",
    "GPR160",
    "GRB7",
    "KIF2C",
    "KRT14",
    "KRT17",
    "KRT5",
    "MAPT",
    "MDM2",
    "MELK",
    "MIA",
    "MKI67",
    "MLPH",
    "MMP11",
    "MYBL2",
    "MYC",
    "NAT1",
    "NDC80",
    "NUF2",
    "ORC6",
    "PGR",
    "PHGDH",
    "PTTG1",
    "RRM2",
    "SFRP1",
    "SLC39A6",
    "TMEM45B",
    "TYMS",
    "UBE2C",
    "UBE2T",
]


def _request(path: str, body=None, timeout: float = 120):
    url = API + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST" if body is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _wide(records: list[dict], id_field: str) -> tuple[list[str], dict[str, dict]]:
    rows: dict[str, dict] = defaultdict(dict)
    cols: set[str] = set()
    for r in records:
        rows[r[id_field]][r["clinicalAttributeId"]] = r["value"]
        cols.add(r["clinicalAttributeId"])
    return sorted(cols), rows


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def clinical(kind: str, out: Path) -> int:
    id_field = "patientId" if kind == "PATIENT" else "sampleId"
    recs = _request(
        f"/studies/{STUDY}/clinical-data?clinicalDataType={kind}&projection=SUMMARY"
        "&pageSize=10000000"
    )
    cols, rows = _wide(recs, id_field)
    extra = ["patientId"] if kind == "SAMPLE" else []
    if kind == "SAMPLE":
        patient_of = {r["sampleId"]: r["patientId"] for r in recs}
    table = []
    for rid in sorted(rows):
        lead = [rid] + ([patient_of[rid]] if kind == "SAMPLE" else [])
        table.append(lead + [rows[rid].get(c, "") for c in cols])
    _write_csv(out, [id_field, *extra, *cols], table)
    return len(table)


def expression(out: Path) -> tuple[int, list[str]]:
    genes = _request("/genes/fetch?geneIdType=HUGO_GENE_SYMBOL", PAM50)
    symbol = {g["entrezGeneId"]: g["hugoGeneSymbol"] for g in genes}
    missing = sorted(set(PAM50) - set(symbol.values()))
    recs = _request(
        f"/molecular-profiles/{EXPRESSION_PROFILE}/molecular-data/fetch?projection=SUMMARY",
        {"entrezGeneIds": sorted(symbol), "sampleListId": SAMPLE_LIST},
    )
    matrix: dict[str, dict[str, float]] = defaultdict(dict)
    patient_of = {}
    for r in recs:
        matrix[r["sampleId"]][symbol[r["entrezGeneId"]]] = r["value"]
        patient_of[r["sampleId"]] = r["patientId"]
    present = [g for g in PAM50 if g in symbol.values()]
    rows = [[s, patient_of[s]] + [matrix[s].get(g, "") for g in present] for s in sorted(matrix)]
    _write_csv(out, ["sampleId", "patientId", *present], rows)
    return len(rows), missing


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data/raw", type=Path)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    n_pat = clinical("PATIENT", args.out / "clinical_patient.csv")
    n_smp = clinical("SAMPLE", args.out / "clinical_sample.csv")
    n_expr, missing = expression(args.out / "expression_pam50.csv")

    files = ["clinical_patient.csv", "clinical_sample.csv", "expression_pam50.csv"]
    manifest = {
        "source": API,
        "study": STUDY,
        "expression_profile": EXPRESSION_PROFILE,
        "downloaded_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "counts": {"patients": n_pat, "samples": n_smp, "expression_samples": n_expr},
        "pam50_genes_missing": missing,
        "md5": {f: _md5(args.out / f) for f in files},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest["counts"]), "missing genes:", missing or "none")


if __name__ == "__main__":
    main()
