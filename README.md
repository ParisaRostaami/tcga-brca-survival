# TCGA-BRCA survival analysis

[![tests](https://github.com/ParisaRostaami/tcga-brca-survival/actions/workflows/tests.yml/badge.svg)](https://github.com/ParisaRostaami/tcga-brca-survival/actions/workflows/tests.yml)

Survival analysis of 1,016 breast cancer patients from TCGA (PanCancer Atlas), from
Kaplan-Meier curves to cross-validated machine-learning models. The main question:

> **Does continuous PAM50 gene expression predict survival better than age, stage and
> the PAM50 subtype label already do?**

In this cohort it does not. Every number below comes from the scripts in this repo
(`make results`) and is saved under [`results/`](results/).

## Data

Public TCGA-BRCA PanCancer Atlas data (`brca_tcga_pan_can_atlas_2018`) from the
[cBioPortal](https://www.cbioportal.org) REST API: patient/sample clinical tables and
RSEM expression for the 50 PAM50 genes (Parker et al., *J Clin Oncol* 2009), analysed
as log2(RSEM + 1). The download date and file checksums are in
[`results/data_manifest.json`](results/data_manifest.json). Data files are not
committed; `make data` fetches them.

Endpoints: overall survival (OS) and progression-free interval (PFS), in months.

### Cohort

| Step | Patients | Excluded |
|---|---:|---:|
| TCGA-BRCA PanCancer Atlas | 1,084 | |
| female | 1,072 | 12 |
| AJCC pathologic stage I-III | 1,035 | 37 |
| no neoadjuvant therapy | 1,029 | 6 |
| overall-survival time > 0 | **1,016** | 13 |

927 patients have a PAM50 subtype call and are used for every subtype-adjusted model.
Median follow-up (reverse Kaplan-Meier) is **31 months**, which is short for breast
cancer. Keep that in mind for everything below.

| | All | LumA | LumB | Her2 | Basal | Normal-like |
|---|---|---|---|---|---|---|
| Patients | 927 | 475 | 185 | 70 | 163 | 34 |
| Age, median (IQR) | 58 (48-67) | 60 (49-69) | 58 (49-67) | 56 (50-64) | 54 (48-64) | 53 (46-63) |
| Stage III | 22.4% | 22.1% | 30.3% | 25.7% | 12.3% | 26.5% |
| Deaths | 110 (11.9%) | 47 (9.9%) | 25 (13.5%) | 12 (17.1%) | 20 (12.3%) | 6 (17.6%) |

Full table: [`results/tables/table1.md`](results/tables/table1.md).

## Results

### 1. Kaplan-Meier

<img src="results/figures/km_os_stage.png" width="49%"> <img src="results/figures/km_os_subtype.png" width="49%">

Stage separates overall survival clearly (log-rank p = 7.8e-05). Five-year OS is 0.91
(95% CI 0.82-0.96) for stage I, 0.85 (0.80-0.89) for stage II and 0.73 (0.64-0.81) for
stage III. Subtype differences are visible but not significant without adjustment
(p = 0.088 for OS, p = 0.37 for PFS).

### 2. Multivariable Cox model

<img src="results/figures/cox_forest.png" width="100%">

Overall survival, n = 927, 110 deaths:

| | HR (95% CI) | p |
|---|---|---|
| Age, per 10 years | 1.51 (1.30-1.75) | 4.9e-08 |
| Stage II vs I | 1.47 (0.83-2.61) | 0.18 |
| Stage III vs I | 3.26 (1.79-5.93) | 0.00011 |
| LumB vs LumA | 1.63 (1.00-2.67) | 0.052 |
| Her2 vs LumA | 2.36 (1.23-4.51) | 0.0095 |
| Basal vs LumA | 1.57 (0.92-2.69) | 0.099 |
| Normal-like vs LumA | 1.82 (0.77-4.29) | 0.17 |

**The proportional-hazards assumption fails for Basal vs LumA** (p = 0.004 for both
endpoints), so that single hazard ratio averages over an effect that changes with time.
Letting the Basal effect differ before and after 36 months:

| | months 0-36 | after 36 months |
|---|---|---|
| OS, Basal vs LumA | HR 3.25 (1.63-6.48), 13 deaths | HR 0.80 (0.35-1.80), 7 deaths |
| PFS, Basal vs LumA | HR 2.46 (1.36-4.42), 18 events | HR 0.77 (0.32-1.87), 6 events |

Basal-like tumours carry their excess risk early, which matches the usual clinical
picture of early relapse in basal-like/triple-negative disease. The late estimates rest
on few events.

### 3. Does gene expression add anything?

Six models, 5×5-fold stratified cross-validation (25 held-out folds). Scaling and the
elastic-net penalty are chosen inside the training folds only. In the elastic-net
models only the gene coefficients are penalised, so "clinical + genes" can fall back to
the clinical model.

<img src="results/figures/ml_cv_comparison.png" width="100%">

Overall survival, mean over 25 folds:

| Model | Harrell's C | Uno's C (τ = 60) | AUC 36 mo | AUC 60 mo | IBS 12-60 mo ↓ |
|---|---|---|---|---|---|
| Kaplan-Meier, no covariates | 0.500 | 0.500 | 0.500 | 0.500 | 0.067 |
| Cox: age + stage | 0.713 | 0.660 | 0.725 | 0.678 | 0.062 |
| **Cox: age + stage + subtype** | **0.718** | **0.675** | **0.738** | **0.686** | **0.062** |
| Elastic-net Cox: 50 genes | 0.594 | 0.584 | 0.600 | 0.590 | 0.067 |
| Elastic-net Cox: clinical + 50 genes | 0.715 | 0.672 | 0.736 | 0.683 | 0.062 |
| Random survival forest: clinical + 50 genes | 0.673 | 0.622 | 0.679 | 0.629 | 0.065 |

Fold-to-fold SD is about 0.05-0.10 for the C-indices
([`ml_cv_summary.csv`](results/tables/ml_cv_summary.csv)). PFS shows the same ordering
at lower values (best Harrell's C 0.656).

- The plain Cox model with age, stage and subtype is as good as anything here.
- The 50 genes alone carry some signal (C ≈ 0.59) but much less than the clinical
  variables.
- Refitted on all the data, the clinical + genes elastic net shrinks **every** gene
  coefficient to zero ([`elastic_net_selected_terms.csv`](results/tables/elastic_net_selected_terms.csv)).
- The random survival forest is worse than the linear models, as is common with about
  100 events and 60 features.

## Limitations

- **Short follow-up and few events** (110 deaths). Late effects and small effects are
  out of reach; the confidence intervals above are wide.
- The **subtype label is computed from the same 50 genes**, so "genes beyond subtype" is
  a hard test by design.
- **No external validation.** Cross-validation estimates performance on new patients
  from the same cohort, not on another hospital or era.
- TCGA is not a trial cohort: treatment is not recorded consistently, and patients were
  not sampled to represent any one population.

## Reproduce

```bash
pip install -r requirements.txt -e .
make data       # ~1 MB from cBioPortal
make results    # tables and figures in results/ (the ML step takes ~4 minutes on 2 CPUs)
make test
```

| Module | What it does |
|---|---|
| `download.py` | cBioPortal API → `data/raw/*.csv` + manifest |
| `cohort.py` | inclusion criteria, recoding, flow table, Table 1 |
| `km.py` | Kaplan-Meier curves, log-rank tests, 5-year survival, reverse-KM follow-up |
| `cox.py` | multivariable Cox, PH tests, time-varying Basal effect, forest plot |
| `ml.py` | Cox / elastic-net Cox / random survival forest, repeated CV, Uno's C, AUC(t), IBS |

Tests use synthetic data only, including recovery of a known hazard ratio.

## License

MIT for the code. The TCGA data themselves are subject to the NCI Genomic Data Commons
data use policies.
