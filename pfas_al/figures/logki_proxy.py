"""Validation of the fast log Ki proxy against the full 3D-volume calculation.

Acquisition scored candidates with a MolMR-based approximation to the molar
volume; the figures use a conformer-generated MMFF volume. 
Outputs
-------
P1  per-molecule comparison: both log Ki values, difference, cycle, hit flags
P2  agreement summary: bias, MAE, RMSE, R^2, Pearson, Spearman
P3  decision agreement at the log Ki cutoff -- the 2x2 the filter actually made
F1  parity plot with the cutoff lines and the disagreeing quadrants marked
F2  proxy error against molecular size, to show whether it is size-dependent
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

DEFAULTS = {
    "AL_RESULTS_CSV": None,
    "SOURCE_COLLECTIONS_DIR": "data/ablation_studies/source_collections",
    "AL_RESULTS_GLOB": "**/all_al_results*.csv",
    "OUTPUT_DIR": "data/ablation_studies/logki_proxy",
    # fast = MolMR proxy used at acquisition; full = 3D MMFF volume used in figures
    "FAST_COL": "log_Ki",
    "FULL_COL": "log_Ki_plot",
    "SIZE_COL": None,          # None -> first of nCF / n_cf_bonds present
    "CYCLE_COL": "cycle",
    "ID_COL": "molecule",
    # hit definition, applied post hoc on the 3-D value
    "LOGKI_CUTOFF": -3.0,
    # acquisition window actually applied to the fast proxy
    # (AcquisitionConfig.min_log_ki / max_log_ki)
    "LOGKI_WINDOW": (-4.0, -1.5),
    "fs": 15,
    "FIGSIZE": (5.4, 4.6),
    "DPI": 400,
    "SAVE": True,
    "SHOW": True,
}

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.linewidth": 0.8,
    "savefig.bbox": "tight",
}

AGREE_COLOR = "#4a4a4a"
DISAGREE_COLOR = "#d62728"


def _apply_style(fs):
    plt.rcParams.update(STYLE)
    plt.rcParams.update({
        "font.size": fs, "axes.labelsize": fs, "axes.titlesize": fs,
        "xtick.labelsize": fs - 2, "ytick.labelsize": fs - 2,
        "legend.fontsize": fs - 2,
    })


def _save(fig, name, cfg, out_dir):
    if cfg["SAVE"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"{name}.{ext}", dpi=cfg["DPI"])
        print(f"saved {name}")
    plt.show() if cfg["SHOW"] else plt.close(fig)


def find_al_results_csv(cfg):
    if cfg.get("AL_RESULTS_CSV"):
        return Path(cfg["AL_RESULTS_CSV"])
    root = Path(cfg["SOURCE_COLLECTIONS_DIR"])
    hits = sorted(root.glob(cfg["AL_RESULTS_GLOB"])) if root.exists() else []
    if not hits:
        raise FileNotFoundError(
            f"no {cfg['AL_RESULTS_GLOB']} under {root}; set AL_RESULTS_CSV."
        )
    return max(hits, key=lambda p: p.stat().st_mtime)


# --------------------------------------------------------------------------- #
# comparison
# --------------------------------------------------------------------------- #


def compare(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    fast, full = cfg["FAST_COL"], cfg["FULL_COL"]
    for col in (fast, full):
        if col not in df.columns:
            raise KeyError(f"{col!r} not in the results table; columns: {list(df.columns)}")

    size_col = cfg["SIZE_COL"] or next(
        (c for c in ("nCF", "n_cf_bonds", "n_cf") if c in df.columns), None
    )

    keep = [c for c in (cfg["ID_COL"], cfg["CYCLE_COL"], size_col,
                        "is_dual_objective_hit", "dft_bde") if c and c in df.columns]
    out = df[keep + [fast, full]].copy()
    out = out.rename(columns={fast: "logki_fast", full: "logki_full"})

    n_all = len(out)
    out = out.dropna(subset=["logki_fast", "logki_full"])
    print(f"{len(out)} of {n_all} rows have both log Ki values "
          f"({n_all - len(out)} missing the acquisition-time proxy)")
    if size_col:
        out = out.rename(columns={size_col: "size"})
    out["difference"] = out["logki_fast"] - out["logki_full"]
    return out


def agreement(p1: pd.DataFrame) -> pd.DataFrame:
    d = p1["difference"].to_numpy()
    fast, full = p1["logki_fast"].to_numpy(), p1["logki_full"].to_numpy()
    ss_res = float(((full - fast) ** 2).sum())
    ss_tot = float(((full - full.mean()) ** 2).sum())
    rows = [
        {"metric": "n", "value": len(p1)},
        {"metric": "bias (fast - full)", "value": float(d.mean())},
        {"metric": "sd of difference", "value": float(d.std(ddof=1))},
        {"metric": "MAE", "value": float(np.abs(d).mean())},
        {"metric": "RMSE", "value": float(np.sqrt((d ** 2).mean()))},
        {"metric": "max |difference|", "value": float(np.abs(d).max())},
        {"metric": "R^2 (fast as predictor of full)",
         "value": 1 - ss_res / ss_tot if ss_tot else np.nan},
        {"metric": "Pearson r", "value": float(stats.pearsonr(fast, full).statistic)},
        {"metric": "Spearman rho", "value": float(stats.spearmanr(fast, full).statistic)},
    ]
    return pd.DataFrame(rows)


def decision_agreement(p1: pd.DataFrame, cfg: dict, mode: str = "window") -> pd.DataFrame:
    """Where the two log Ki versions would disagree on a decision.

    mode "window" uses the acquisition band that the fast proxy was actually
    filtered on; mode "cutoff" uses the one-sided hit definition, which is only
    ever applied to the 3-D value and is included for completeness.
    """
    if mode == "window":
        lo, hi = cfg["LOGKI_WINDOW"]
        fast_pass = (p1["logki_fast"] > lo) & (p1["logki_fast"] < hi)
        full_pass = (p1["logki_full"] > lo) & (p1["logki_full"] < hi)
        label = f"{lo:g} < log Ki < {hi:g} (acquisition window)"
    else:
        cut = cfg["LOGKI_CUTOFF"]
        fast_pass = p1["logki_fast"] > cut
        full_pass = p1["logki_full"] > cut
        label = f"log Ki > {cut:g} (hit definition)"
    rows = [
        {"fast_proxy": "pass", "full_volume": "pass",
         "n": int((fast_pass & full_pass).sum())},
        {"fast_proxy": "pass", "full_volume": "fail",
         "n": int((fast_pass & ~full_pass).sum())},
        {"fast_proxy": "fail", "full_volume": "pass",
         "n": int((~fast_pass & full_pass).sum())},
        {"fast_proxy": "fail", "full_volume": "fail",
         "n": int((~fast_pass & ~full_pass).sum())},
    ]
    table = pd.DataFrame(rows)
    total = int(table["n"].sum())
    agree = int(table.loc[table.fast_proxy == table.full_volume, "n"].sum())
    table["criterion"] = label
    table["fraction"] = table["n"] / total
    print(f"\ndecision agreement, {label}: {agree}/{total} "
          f"({100 * agree / total:.1f}%)")
    print(table[["fast_proxy", "full_volume", "n"]].to_string(index=False))
    return table


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #


def figure_parity(p1, cfg, out_dir):
    fs = cfg["fs"]
    lo, hi = cfg["LOGKI_WINDOW"]
    fast, full = p1["logki_fast"], p1["logki_full"]
    in_fast = (fast > lo) & (fast < hi)
    in_full = (full > lo) & (full < hi)
    disagree = in_fast != in_full

    fig, ax = plt.subplots(figsize=cfg["FIGSIZE"])
    lo = float(min(fast.min(), full.min())) - 0.2
    hi = float(max(fast.max(), full.max())) + 0.2
    ax.plot([lo, hi], [lo, hi], color="#999999", lw=1.0, ls="--", zorder=1)
    for v in (lo, hi):
        ax.axvline(v, color="#bbbbbb", lw=0.9, ls=":", zorder=0)
        ax.axhline(v, color="#bbbbbb", lw=0.9, ls=":", zorder=0)
    ax.axvline(cfg["LOGKI_CUTOFF"], color="#d62728", lw=0.9, ls="--",
               alpha=0.5, zorder=0)

    ax.scatter(full[~disagree], fast[~disagree], s=16, color=AGREE_COLOR,
               alpha=0.55, linewidths=0, label="same window decision", zorder=2)
    ax.scatter(full[disagree], fast[disagree], s=26, color=DISAGREE_COLOR,
               alpha=0.9, linewidths=0.4, edgecolor="white",
               label="window decision differs", zorder=3)

    bias = float((fast - full).mean())
    mae = float((fast - full).abs().mean())
    ax.text(0.03, 0.97,
            f"n = {len(p1)}\nbias = {bias:+.2f}\nMAE = {mae:.2f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=fs - 3)

    ax.set_xlabel(r"log $K_i$, full 3D MMFF volume")
    ax.set_ylabel(r"log $K_i$, fast MolMR proxy")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    _save(fig, "F1_logki_proxy_parity", cfg, out_dir)


def figure_size_bias(p1, cfg, out_dir):
    if "size" not in p1.columns:
        warnings.warn("no size column found; size-dependence figure skipped.")
        return
    fs = cfg["fs"]
    fig, ax = plt.subplots(figsize=cfg["FIGSIZE"])
    ax.axhline(0, color="#999999", lw=1.0, ls="--")
    ax.scatter(p1["size"], p1["difference"], s=16, color=AGREE_COLOR,
               alpha=0.55, linewidths=0)

    grouped = p1.groupby("size")["difference"].median()
    ax.plot(grouped.index, grouped.values, color=DISAGREE_COLOR, lw=1.5,
            marker="o", ms=4, label="median per $n_{\\mathrm{CF}}$")

    rho = stats.spearmanr(p1["size"], p1["difference"])
    ax.text(0.1, 0.97,
            rf"Spearman $\rho$ = {rho.statistic:.3f} (p = {rho.pvalue:.3g})",
            transform=ax.transAxes, va="top", ha="left", fontsize=fs - 3)

    ax.set_xlabel(r"$n_{\mathrm{CF}}$")
    ax.set_ylabel(r"log $K_i$: proxy $-$ full volume")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    _save(fig, "F2_logki_proxy_size_bias", cfg, out_dir)


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #


def run(*, all_al_results=None, settings=None):
    cfg = dict(DEFAULTS)
    cfg.update(settings or {})
    _apply_style(cfg["fs"])
    out_dir = Path(cfg["OUTPUT_DIR"])

    if all_al_results is None:
        path = find_al_results_csv(cfg)
        print(f"AL results table: {path}")
        all_al_results = pd.read_csv(path)

    p1 = compare(all_al_results, cfg)
    if p1.empty:
        raise ValueError("no rows carry both log Ki values; nothing to compare")

    p2 = agreement(p1)
    print("\nagreement:")
    print(p2.round(4).to_string(index=False))

    p3 = pd.concat(
        [decision_agreement(p1, cfg, mode="window"),
         decision_agreement(p1, cfg, mode="cutoff")],
        ignore_index=True,
    )

    figure_parity(p1, cfg, out_dir)
    figure_size_bias(p1, cfg, out_dir)

    if cfg["SAVE"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        p1.to_csv(out_dir / "P1_logki_per_molecule.csv", index=False)
        p2.to_csv(out_dir / "P2_agreement_summary.csv", index=False)
        p3.to_csv(out_dir / "P3_decision_agreement.csv", index=False)
        print(f"\ntables written to {out_dir}")

    return {"per_molecule": p1, "agreement": p2, "decision": p3}