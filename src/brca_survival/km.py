"""Kaplan-Meier curves, log-rank tests and 5-year survival by PAM50 subtype and stage.

python -m brca_survival.km
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import multivariate_logrank_test

from . import cohort

ENDPOINTS = {"os": "Overall survival", "pfs": "Progression-free interval"}
HORIZON = 60  # months
PLOT_MAX = 120
COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]


def median_followup(df: pd.DataFrame, endpoint: str = "os") -> float:
    """Reverse Kaplan-Meier: censoring is the 'event'."""
    kmf = KaplanMeierFitter()
    kmf.fit(df[f"{endpoint}_time"], 1 - df[f"{endpoint}_event"])
    return float(kmf.median_survival_time_)


def survival_at(df: pd.DataFrame, endpoint: str, group: str, t: float) -> pd.DataFrame:
    rows = []
    for level, g in df.groupby(group, observed=True):
        kmf = KaplanMeierFitter().fit(g[f"{endpoint}_time"], g[f"{endpoint}_event"])
        ci = kmf.confidence_interval_survival_function_
        s = float(kmf.survival_function_at_times(t).iloc[0])
        idx = ci.index[ci.index <= t].max()
        lo, hi = ci.loc[idx].values
        rows.append(
            {
                "endpoint": endpoint,
                "grouping": group,
                "group": str(level),
                "n": len(g),
                "events": int(g[f"{endpoint}_event"].sum()),
                f"surv_{int(t)}m": round(s, 3),
                "ci_low": round(float(lo), 3),
                "ci_high": round(float(hi), 3),
            }
        )
    return pd.DataFrame(rows)


def logrank(df: pd.DataFrame, endpoint: str, group: str) -> float:
    res = multivariate_logrank_test(df[f"{endpoint}_time"], df[group], df[f"{endpoint}_event"])
    return float(res.p_value)


def plot(df: pd.DataFrame, endpoint: str, group: str, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.2))
    fitters = []
    for color, (level, g) in zip(COLORS, df.groupby(group, observed=True), strict=False):
        kmf = KaplanMeierFitter(label=f"{level} (n={len(g)})")
        kmf.fit(g[f"{endpoint}_time"], g[f"{endpoint}_event"])
        kmf.plot_survival_function(ax=ax, ci_show=True, color=color, ci_alpha=0.12, lw=1.8)
        fitters.append(kmf)
    p = logrank(df, endpoint, group)
    ax.set_xlim(0, PLOT_MAX)
    ax.set_xticks(range(0, PLOT_MAX + 1, 24))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Months since diagnosis")
    ax.set_ylabel(ENDPOINTS[endpoint])
    ax.set_title(f"{title}\nlog-rank p = {p:.2g}", fontsize=11)
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    add_at_risk_counts(*fitters, ax=ax, rows_to_show=["At risk"], xticks=range(0, 121, 24))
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
    by_subtype = df.dropna(subset=["subtype"])
    tables, tests = [], []
    for ep, label in ENDPOINTS.items():
        d = df.dropna(subset=[f"{ep}_time", f"{ep}_event"])
        ds = by_subtype.dropna(subset=[f"{ep}_time", f"{ep}_event"])
        plot(ds, ep, "subtype", f"{label} by PAM50 subtype", figs / f"km_{ep}_subtype.png")
        plot(d, ep, "stage", f"{label} by AJCC stage", figs / f"km_{ep}_stage.png")
        tables += [survival_at(ds, ep, "subtype", HORIZON), survival_at(d, ep, "stage", HORIZON)]
        tests += [
            {"endpoint": ep, "grouping": "subtype", "n": len(ds), "p": logrank(ds, ep, "subtype")},
            {"endpoint": ep, "grouping": "stage", "n": len(d), "p": logrank(d, ep, "stage")},
        ]
    surv = pd.concat(tables, ignore_index=True)
    surv.to_csv(tabs / "km_5yr_survival.csv", index=False)
    lr = pd.DataFrame(tests)
    lr["p"] = lr["p"].map(lambda p: f"{p:.2g}")
    lr.to_csv(tabs / "logrank_tests.csv", index=False)
    fu = pd.DataFrame(
        [
            {
                "endpoint": ep,
                "median_followup_months": round(
                    median_followup(df.dropna(subset=[f"{ep}_time", f"{ep}_event"]), ep), 1
                ),
            }
            for ep in ENDPOINTS
        ]
    )
    fu.to_csv(tabs / "median_followup.csv", index=False)
    print(fu.to_string(index=False))
    print(lr.to_string(index=False))
    print(surv.to_string(index=False))


if __name__ == "__main__":
    main()
