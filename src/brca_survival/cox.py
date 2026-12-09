"""Multivariable Cox models (age, stage, PAM50 subtype) with proportional-hazards checks.

python -m brca_survival.cox
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, CoxTimeVaryingFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import to_episodic_format

from . import cohort

LABELS = {
    "age_10y": "Age (per 10 years)",
    "stage_II": "Stage II vs I",
    "stage_III": "Stage III vs I",
    "subtype_LumB": "LumB vs LumA",
    "subtype_Her2": "Her2 vs LumA",
    "subtype_Basal": "Basal vs LumA",
    "subtype_Normal-like": "Normal-like vs LumA",
}


def design(df: pd.DataFrame, endpoint: str) -> pd.DataFrame:
    """Covariate matrix with LumA and stage I as reference levels."""
    d = df.dropna(subset=["subtype", f"{endpoint}_time", f"{endpoint}_event"])
    x = pd.DataFrame({"age_10y": d["age"] / 10}, index=d.index)
    x = x.join(pd.get_dummies(d["stage"], prefix="stage", dtype=float).drop(columns="stage_I"))
    x = x.join(
        pd.get_dummies(d["subtype"], prefix="subtype", dtype=float).drop(columns="subtype_LumA")
    )
    x["T"] = d[f"{endpoint}_time"]
    x["E"] = d[f"{endpoint}_event"].astype(int)
    return x


def fit(x: pd.DataFrame) -> CoxPHFitter:
    return CoxPHFitter().fit(x, duration_col="T", event_col="E")


def hazard_table(cph: CoxPHFitter, endpoint: str) -> pd.DataFrame:
    s = cph.summary
    out = pd.DataFrame(
        {
            "endpoint": endpoint,
            "term": [LABELS.get(i, i) for i in s.index],
            "HR": s["exp(coef)"].round(2),
            "CI_low": s["exp(coef) lower 95%"].round(2),
            "CI_high": s["exp(coef) upper 95%"].round(2),
            "p": s["p"].map(lambda p: f"{p:.2g}"),
        }
    )
    return out.reset_index(drop=True)


def ph_table(cph: CoxPHFitter, x: pd.DataFrame, endpoint: str) -> pd.DataFrame:
    res = proportional_hazard_test(cph, x, time_transform="rank")
    s = res.summary
    return pd.DataFrame(
        {
            "endpoint": endpoint,
            "term": [LABELS.get(i, i) for i in s.index],
            "test_statistic": s["test_statistic"].round(2),
            "p": s["p"].map(lambda p: f"{p:.2g}"),
        }
    ).reset_index(drop=True)


def time_varying_basal(x: pd.DataFrame, endpoint: str, cut: float = 36.0) -> pd.DataFrame:
    """Refit with the Basal-vs-LumA effect allowed to differ before and after ``cut`` months.

    Follow-up is split at ``cut`` into two episodes per patient; all other covariates
    keep a single, constant effect.
    """
    d = x.reset_index(drop=True).copy()
    d["id"] = d.index
    long = to_episodic_format(d, duration_col="T", event_col="E", id_col="id", time_gaps=cut)
    early = long["stop"] <= cut
    long["Basal_early"] = long["subtype_Basal"] * early
    long["Basal_late"] = long["subtype_Basal"] * ~early
    long = long.drop(columns=["subtype_Basal"])
    ctv = CoxTimeVaryingFitter().fit(
        long, id_col="id", event_col="E", start_col="start", stop_col="stop"
    )
    s = ctv.summary.loc[["Basal_early", "Basal_late"]]
    basal = x["subtype_Basal"] == 1
    events = [
        int((x["E"].eq(1) & basal & (x["T"] <= cut)).sum()),
        int((x["E"].eq(1) & basal & (x["T"] > cut)).sum()),
    ]
    return pd.DataFrame(
        {
            "endpoint": endpoint,
            "term": [f"Basal vs LumA, months 0-{cut:g}", f"Basal vs LumA, after {cut:g} months"],
            "basal_events": events,
            "HR": s["exp(coef)"].round(2).values,
            "CI_low": s["exp(coef) lower 95%"].round(2).values,
            "CI_high": s["exp(coef) upper 95%"].round(2).values,
            "p": s["p"].map(lambda p: f"{p:.2g}").values,
        }
    )


def forest(tables: dict[str, pd.DataFrame], path: Path) -> None:
    fig, axes = plt.subplots(1, len(tables), figsize=(5.2 * len(tables), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (title, t) in zip(axes, tables.items(), strict=True):
        y = np.arange(len(t))[::-1]
        ax.errorbar(
            t["HR"],
            y,
            xerr=[t["HR"] - t["CI_low"], t["CI_high"] - t["HR"]],
            fmt="o",
            color="#333",
            ecolor="#777",
            capsize=3,
        )
        ax.axvline(1, color="#c33", lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_xlim(0.4, 8)
        ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
        ax.minorticks_off()
        ax.set_yticks(y, t["term"])
        ax.set_xlabel("Hazard ratio (95% CI, log scale)")
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    figs, tabs = Path(args.out) / "figures", Path(args.out) / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)

    df, _ = cohort.build(args.raw)
    hr, ph, shown, meta, tv = [], [], {}, [], []
    for ep, title in {"os": "Overall survival", "pfs": "Progression-free interval"}.items():
        x = design(df, ep)
        cph = fit(x)
        t = hazard_table(cph, ep)
        hr.append(t)
        ph.append(ph_table(cph, x, ep))
        tv.append(time_varying_basal(x, ep))
        shown[f"{title} (n={len(x)}, events={int(x['E'].sum())})"] = t
        meta.append(
            {
                "endpoint": ep,
                "n": len(x),
                "events": int(x["E"].sum()),
                "concordance_apparent": round(cph.concordance_index_, 3),
            }
        )
    pd.concat(hr).to_csv(tabs / "cox_hazard_ratios.csv", index=False)
    pd.concat(ph).to_csv(tabs / "cox_ph_tests.csv", index=False)
    pd.DataFrame(meta).to_csv(tabs / "cox_models.csv", index=False)
    pd.concat(tv).to_csv(tabs / "cox_basal_time_varying.csv", index=False)
    forest(shown, figs / "cox_forest.png")
    print(pd.DataFrame(meta).to_string(index=False))
    print(pd.concat(hr).to_string(index=False))
    print(pd.concat(ph).to_string(index=False))
    print(pd.concat(tv).to_string(index=False))


if __name__ == "__main__":
    main()
