"""Compare clinical and gene-expression survival models with repeated cross-validation.

Question: does continuous PAM50 gene expression add prognostic information beyond
age, stage and the categorical PAM50 subtype?

    python -m brca_survival.ml               # both endpoints, 5x5-fold CV
    python -m brca_survival.ml --repeats 1   # quicker

Every preprocessing step (scaling, penalty selection) is fitted inside the training
folds only. Metrics on each held-out fold:
  * Harrell's C
  * Uno's C (IPCW, truncated at 60 months)
  * time-dependent AUC at 36 and 60 months (cumulative/dynamic)
  * integrated Brier score over 12-60 months (lower is better)

In the elastic-net models only the gene coefficients are penalised, so the
clinical + genes model can fall back to the clinical model when genes don't help.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, KFold, RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.functions import StepFunction
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis
from sksurv.metrics import (
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
    integrated_brier_score,
)
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.util import Surv

from . import cohort

TAU = 60.0
AUC_TIMES = [36.0, 60.0]
IBS_TIMES = np.arange(12.0, 61.0, 6.0)
SEED = 20261209


def features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """Return X plus the names of the age/stage, subtype and gene columns."""
    genes = cohort.gene_columns(df)
    clin = pd.DataFrame({"age": df["age"]}, index=df.index)
    clin = clin.join(
        pd.get_dummies(df["stage"], prefix="stage", dtype=float).drop(columns="stage_I")
    )
    sub = pd.get_dummies(df["subtype"], prefix="subtype", dtype=float).drop(columns="subtype_LumA")
    x = clin.join(sub).join(df[genes])
    return x, list(clin.columns), list(sub.columns), genes


def _scaler(cols_to_scale: list[str], all_cols: list[str]) -> ColumnTransformer:
    rest = [c for c in all_cols if c not in cols_to_scale]
    return ColumnTransformer(
        [("scale", StandardScaler(), cols_to_scale), ("keep", "passthrough", rest)]
    )


class KaplanMeierBaseline(BaseEstimator):
    """Same Kaplan-Meier curve for everyone: the reference a useful model must beat."""

    def fit(self, x, y):
        t, s = kaplan_meier_estimator(y["event"], y["time"])
        self.fn_ = StepFunction(np.r_[0.0, t], np.r_[1.0, s])
        return self

    def predict(self, x):
        return np.zeros(len(x))

    def predict_survival_function(self, x):
        return [self.fn_] * len(x)


class CoxnetCV(BaseEstimator):
    """Elastic-net Cox whose penalty is chosen by an inner 3-fold CV on Harrell's C."""

    def __init__(self, l1_ratio: float = 0.5, n_alphas: int = 12, penalty_factor=None):
        self.l1_ratio = l1_ratio
        self.n_alphas = n_alphas
        self.penalty_factor = penalty_factor

    def fit(self, x, y):
        alphas = np.logspace(-2.5, -0.5, self.n_alphas)
        base = CoxnetSurvivalAnalysis(
            l1_ratio=self.l1_ratio,
            penalty_factor=self.penalty_factor,
            fit_baseline_model=True,
            max_iter=200_000,
        )
        search = GridSearchCV(
            base,
            {"alphas": [[a] for a in alphas]},
            cv=KFold(3, shuffle=True, random_state=SEED),
            error_score=0.5,
        ).fit(x, y)
        self.alpha_ = float(search.best_params_["alphas"][0])
        self.model_ = search.best_estimator_
        self.coef_ = self.model_.coef_.ravel()
        return self

    def predict(self, x):
        return self.model_.predict(x)

    def predict_survival_function(self, x):
        return self.model_.predict_survival_function(x)


def model_specs(clin: list[str], sub: list[str], genes: list[str]) -> dict:
    """name -> (columns used, factory returning an unfitted estimator)."""
    age_stage = clin
    clinical = clin + sub
    full = clinical + genes

    def cox(cols):
        return lambda: make_pipeline(
            _scaler(["age"], cols), CoxPHSurvivalAnalysis(alpha=1e-4, ties="efron")
        )

    def coxnet(cols):
        # clinical terms are left unpenalised; only gene coefficients are shrunk
        scale = [c for c in cols if c == "age" or c.startswith("g_")]
        order = scale + [c for c in cols if c not in scale]
        pf = np.array([1.0 if c.startswith("g_") else 0.0 for c in order])
        return lambda: make_pipeline(_scaler(scale, cols), CoxnetCV(penalty_factor=pf))

    def rsf(cols):
        return lambda: RandomSurvivalForest(
            n_estimators=300,
            min_samples_leaf=15,
            max_features="sqrt",
            n_jobs=-1,
            random_state=SEED,
        )

    return {
        "Kaplan-Meier (no covariates)": (age_stage, KaplanMeierBaseline),
        "Cox: age + stage": (age_stage, cox(age_stage)),
        "Cox: age + stage + subtype": (clinical, cox(clinical)),
        "Elastic-net Cox: PAM50 genes": (genes, coxnet(genes)),
        "Elastic-net Cox: clinical + PAM50 genes": (full, coxnet(full)),
        "Random survival forest: clinical + PAM50 genes": (full, rsf(full)),
    }


def evaluate_fold(est, x_tr, y_tr, x_te, y_te) -> dict:
    est.fit(x_tr, y_tr)
    risk = est.predict(x_te)
    event, time = y_te["event"], y_te["time"]
    out = {"harrell_c": concordance_index_censored(event, time, risk)[0]}
    tau = min(TAU, y_tr["time"].max() - 1e-6, time.max() - 1e-6)
    out["uno_c"] = concordance_index_ipcw(y_tr, y_te, risk, tau=tau)[0]
    lo, hi = time.min(), min(time.max(), y_tr["time"].max())
    auc_t = [t for t in AUC_TIMES if lo < t < hi]
    if auc_t:
        aucs, _ = cumulative_dynamic_auc(y_tr, y_te, risk, auc_t)
        for t, a in zip(auc_t, aucs, strict=True):
            out[f"auc_{int(t)}m"] = a
    ibs_t = IBS_TIMES[(IBS_TIMES > lo) & (IBS_TIMES < hi)]
    surv_fns = est.predict_survival_function(x_te)
    preds = np.asarray([[fn(t) for t in ibs_t] for fn in surv_fns])
    out["ibs"] = integrated_brier_score(y_tr, y_te, preds, ibs_t)
    return out


def cross_validate(df: pd.DataFrame, endpoint: str, repeats: int, folds: int = 5) -> pd.DataFrame:
    d = df.dropna(subset=["subtype", f"{endpoint}_time", f"{endpoint}_event"])
    d = d.dropna(subset=cohort.gene_columns(d))
    x, clin, sub, genes = features(d)
    y = Surv.from_arrays(d[f"{endpoint}_event"].astype(bool), d[f"{endpoint}_time"])
    specs = model_specs(clin, sub, genes)
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=SEED)
    rows = []
    for fold, (tr, te) in enumerate(cv.split(x, y["event"])):
        for name, (cols, make) in specs.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = evaluate_fold(make(), x.iloc[tr][cols], y[tr], x.iloc[te][cols], y[te])
            rows.append({"endpoint": endpoint, "model": name, "fold": fold, **m})
        print(f"  {endpoint} fold {fold + 1}/{folds * repeats} done", flush=True)
    return pd.DataFrame(rows)


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    metrics = [c for c in scores.columns if c not in ("endpoint", "model", "fold")]
    g = scores.groupby(["endpoint", "model"], sort=False)[metrics]
    mean, sd = g.mean(), g.std()
    out = mean.round(3).astype(str) + " ± " + sd.round(3).astype(str)
    return out.reset_index()


def selected_genes(df: pd.DataFrame, endpoint: str) -> pd.DataFrame:
    """Refit the clinical + PAM50 elastic-net Cox on all data and list non-zero terms."""
    d = df.dropna(subset=["subtype", f"{endpoint}_time", f"{endpoint}_event"])
    d = d.dropna(subset=cohort.gene_columns(d))
    x, clin, sub, genes = features(d)
    y = Surv.from_arrays(d[f"{endpoint}_event"].astype(bool), d[f"{endpoint}_time"])
    cols, make = model_specs(clin, sub, genes)["Elastic-net Cox: clinical + PAM50 genes"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe = make().fit(x[cols], y)
    net = pipe[-1]
    coef = net.coef_
    names = list(pipe[0].get_feature_names_out())
    names = [n.split("__", 1)[1] for n in names]
    t = pd.DataFrame({"term": names, "coef": coef})
    t = t[t["coef"] != 0].copy()
    t["exp_coef"] = np.exp(t["coef"]).round(3)  # per SD for age and genes; vs reference for dummies
    t["term"] = t["term"].str.replace("g_", "", regex=False)
    t.insert(0, "endpoint", endpoint)
    t.insert(1, "alpha", round(net.alpha_, 5))
    return t.sort_values("coef", key=np.abs, ascending=False).round({"coef": 4})


def plot(scores: pd.DataFrame, path: Path) -> None:
    eps = list(scores["endpoint"].unique())
    fig, axes = plt.subplots(len(eps), 2, figsize=(12, 3.2 * len(eps)), squeeze=False)
    models = list(scores["model"].unique())
    for r, ep in enumerate(eps):
        s = scores[scores["endpoint"] == ep]
        for c, (metric, label) in enumerate(
            [
                ("uno_c", "Uno's C (higher is better)"),
                ("ibs", "Integrated Brier score (lower is better)"),
            ]
        ):
            ax = axes[r, c]
            data = [s.loc[s["model"] == m, metric].values for m in models]
            ax.boxplot(data, vert=False, widths=0.5, showfliers=False)
            for i, d in enumerate(data, start=1):
                ax.scatter(
                    d,
                    np.full_like(d, i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(d)),
                    s=10,
                    color="#1b9e77",
                    alpha=0.7,
                    zorder=3,
                )
            ax.set_yticks(range(1, len(models) + 1), models if c == 0 else [""] * len(models))
            ax.set_title(
                f"{'Overall survival' if ep == 'os' else 'Progression-free interval'}: {label}",
                fontsize=10,
            )
            if metric == "uno_c":
                ax.axvline(0.5, color="#c33", ls="--", lw=1)
            ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="results")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--endpoints", nargs="+", default=["os", "pfs"])
    args = ap.parse_args(argv)
    figs, tabs = Path(args.out) / "figures", Path(args.out) / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)

    df, _ = cohort.build(args.raw)
    scores = pd.concat([cross_validate(df, ep, args.repeats) for ep in args.endpoints])
    scores.round(4).to_csv(tabs / "ml_cv_scores.csv", index=False)
    summary = summarise(scores)
    summary.to_csv(tabs / "ml_cv_summary.csv", index=False)
    plot(scores, figs / "ml_cv_comparison.png")
    genes = pd.concat([selected_genes(df, ep) for ep in args.endpoints])
    genes.to_csv(tabs / "elastic_net_selected_terms.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))
    print(genes.to_string(index=False))


if __name__ == "__main__":
    main()
