"""Ensemble size on the external test set (SI).

Outputs
-------
E1  one row per (cycle, k, subset): MAE, RMSE, and the sigma-error Spearman
E2  per (cycle, k): mean / sd / min / max across subsets
F1  test MAE against AL cycle, one line per ensemble size, band across subsets
F2  sigma-error rank correlation against ensemble size (k > 1 only)
"""

from __future__ import annotations

import warnings
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DEFAULTS = {
    "OUTPUT_DIR": "data/ablation_studies/ensemble_size",
    "ENSEMBLE_SIZES": (1, 3, 5),
    "TRUTH_COLUMN": "bde",
    "MOLECULE_COLUMN": "molecule",
    # ddof for the across-member sigma; test_ablation.py uses 1
    "SIGMA_DDOF": 1,
    "fs": 15,
    "FIGSIZE": (5.6, 4.2),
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

BDE_UNIT = r"kcal mol$^{-1}$"
SIZE_COLORS = {1: "#b2182b", 3: "#e6853a", 5: "#2171b5"}


def _apply_style(fs):
    plt.rcParams.update(STYLE)
    plt.rcParams.update({
        "font.size": fs, "axes.labelsize": fs, "axes.titlesize": fs,
        "xtick.labelsize": fs - 2, "ytick.labelsize": fs - 2,
        "legend.fontsize": fs - 2,
    })


def _color(k):
    return SIZE_COLORS.get(k, "#666666")


# --------------------------------------------------------------------------- #
# extraction
# --------------------------------------------------------------------------- #


def member_matrix(entry, n_expected: int) -> np.ndarray:
    """(n_members, n_rows) predictions for one cycle, whichever way it was stored."""
    if isinstance(entry, dict):
        key = next((k for k in entry if "member" in k.lower()
                    and "pred" in k.lower()), None)
        if key is None:
            raise KeyError(
                f"no member-prediction key in {list(entry)}; "
                "pass MEMBER_KEY in settings"
            )
        arr = np.asarray(entry[key], dtype=float)
    else:
        arr = np.asarray(entry, dtype=float)

    if arr.ndim != 2:
        raise ValueError(f"member predictions must be 2-D, got shape {arr.shape}")
    # rows are members when one axis matches the number of test rows
    if arr.shape[1] == n_expected:
        return arr
    if arr.shape[0] == n_expected:
        return arr.T
    raise ValueError(
        f"neither axis of {arr.shape} matches the {n_expected} test rows"
    )


def truth_vector(bond_results: pd.DataFrame, cfg: dict) -> np.ndarray:
    col = cfg["TRUTH_COLUMN"]
    if col not in bond_results.columns:
        raise KeyError(
            f"{col!r} not in bond_results; columns are {list(bond_results.columns)}"
        )
    return bond_results[col].to_numpy(dtype=float)


# --------------------------------------------------------------------------- #
# sweep
# --------------------------------------------------------------------------- #


def molecule_level(mean, sigma, y_true, molecules, cfg):
    """Replicate test_ablation.py's molecule-level aggregation.

    Per molecule, take the bond the ensemble ranks lowest (smallest mu), keep
    its mu and sigma, and score it against the true minimum BDE over all of
    that molecule's bonds. The error therefore includes picking the wrong bond,
    which is the quantity acquisition actually cares about -- not the
    bond-level calibration error.
    """
    frame = pd.DataFrame({"molecule": molecules, "mu": mean,
                          "sigma": sigma, "bde": y_true})
    selected = (frame.sort_values(["molecule", "mu"])
                .groupby("molecule", as_index=False).first())
    true_min = (frame.groupby("molecule", as_index=False)["bde"]
                .min().rename(columns={"bde": "true_min_bde"}))
    table = selected.merge(true_min, on="molecule", how="inner")
    err = (table["mu"] - table["true_min_bde"]).abs()
    rho = (float(spearmanr(table["sigma"], err).statistic)
           if np.ptp(table["sigma"]) > 0 else np.nan)
    return float(err.mean()), rho, len(table)


def sweep(all_cycle_results: dict, y_true: np.ndarray, cfg: dict,
          molecules=None) -> pd.DataFrame:
    rows = []
    for cycle in sorted(all_cycle_results):
        preds = member_matrix(all_cycle_results[cycle], len(y_true))
        n_members = preds.shape[0]
        for k in cfg["ENSEMBLE_SIZES"]:
            if k > n_members:
                warnings.warn(
                    f"cycle {cycle}: ensemble size {k} requested but only "
                    f"{n_members} members stored; skipped."
                )
                continue
            for subset in combinations(range(n_members), k):
                sub = preds[list(subset)]
                mean = sub.mean(axis=0)
                err = np.abs(mean - y_true)
                # population sd across members, as the AL loop computes sigma
                sigma = (sub.std(axis=0, ddof=cfg["SIGMA_DDOF"])
                         if k > cfg["SIGMA_DDOF"] else None)
                rho = (float(spearmanr(sigma, err).statistic)
                       if sigma is not None and np.ptp(sigma) > 0 else np.nan)
                row = {
                    "cycle": cycle,
                    "ensemble_size": k,
                    "members": "+".join(str(m + 1) for m in subset),
                    "mae": float(err.mean()),
                    "rmse": float(np.sqrt(((mean - y_true) ** 2).mean())),
                    "mean_sigma": float(sigma.mean()) if sigma is not None else np.nan,
                    "sigma_error_spearman_bond": rho,
                    "n_test_rows": int(len(y_true)),
                }
                if molecules is not None and sigma is not None:
                    mol_mae, mol_rho, n_mol = molecule_level(
                        mean, sigma, y_true, molecules, cfg
                    )
                    row.update({
                        "molecule_min_bde_mae": mol_mae,
                        "sigma_error_spearman_molecule": mol_rho,
                        "n_molecules": n_mol,
                    })
                rows.append(row)
    return pd.DataFrame(rows)


def summarise(e1: pd.DataFrame) -> pd.DataFrame:
    agg = (e1.groupby(["cycle", "ensemble_size"])
           .agg(n_subsets=("mae", "size"),
                mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
                mae_min=("mae", "min"), mae_max=("mae", "max"),
                rmse_mean=("rmse", "mean"),
                mean_sigma=("mean_sigma", "mean"),
                sigma_error_spearman_bond=("sigma_error_spearman_bond", "mean"))
           .reset_index())
    for col in ("sigma_error_spearman_molecule", "molecule_min_bde_mae"):
        if col in e1:
            agg = agg.merge(
                e1.groupby(["cycle", "ensemble_size"])[col].mean().reset_index(),
                on=["cycle", "ensemble_size"], how="left",
            )
    return agg


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #


def figure_mae(e2: pd.DataFrame, cfg, out_dir):
    fs = cfg["fs"]
    fig, ax = plt.subplots(figsize=cfg["FIGSIZE"])
    for k, sub in e2.groupby("ensemble_size"):
        sub = sub.sort_values("cycle")
        ax.fill_between(sub["cycle"], sub["mae_min"], sub["mae_max"],
                        color=_color(k), alpha=0.15, lw=0)
        ax.plot(sub["cycle"], sub["mae_mean"], marker="o", ms=4, lw=1.5,
                color=_color(k), label=f"{k} member" + ("s" if k > 1 else ""))
    ax.set_xlabel("AL cycle")
    ax.set_ylabel(f"external test MAE ({BDE_UNIT})")
    ax.set_xticks(sorted(e2["cycle"].unique()))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="ensemble size", title_fontsize=fs - 2, frameon=False,
              ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    _save(fig, "F1_mae_vs_ensemble_size", cfg, out_dir)


LEVEL_TITLES = {
    "bond": "Bond level\n" + r"$\sigma$ vs $|$error$|$ on the same bond",
    "molecule": "Molecule level\n"
                + r"$\sigma$ vs $|\mu_{\min} -$ true min C-F BDE$|$",
}


def figure_sigma(e2: pd.DataFrame, cfg, out_dir):
    """Both levels side by side: they are different quantities, not a conflict."""
    sub = e2[e2["ensemble_size"] > 1]
    if sub.empty:
        return
    levels = [("bond", "sigma_error_spearman_bond")]
    if "sigma_error_spearman_molecule" in sub:
        levels.append(("molecule", "sigma_error_spearman_molecule"))

    fs = cfg["fs"]
    w, h = cfg["FIGSIZE"]
    fig, axes = plt.subplots(1, len(levels), figsize=(w * len(levels), h),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (level, col) in zip(axes, levels):
        for k, part in sub.groupby("ensemble_size"):
            part = part.sort_values("cycle")
            ax.plot(part["cycle"], part[col], marker="o", ms=4, lw=1.5,
                    color=_color(k), label=f"{k} members")
        ax.axhline(0, color="#999999", lw=1.0, ls="--")
        ax.set_xlabel("AL cycle")
        ax.set_xticks(sorted(sub["cycle"].unique()))
        ax.set_title(LEVEL_TITLES[level], fontsize=fs - 1, pad=6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"Spearman $\rho$")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="ensemble size", title_fontsize=fs - 2,
               frameon=False, ncol=len(labels), loc="lower center",
               bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(wspace=0.08)
    _save(fig, "F2_sigma_error_vs_ensemble_size", cfg, out_dir)


def _save(fig, name, cfg, out_dir):
    if cfg["SAVE"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"{name}.{ext}", dpi=cfg["DPI"])
        print(f"saved {name}")
    plt.show() if cfg["SHOW"] else plt.close(fig)


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #


def run(*, all_cycle_results, bond_results, settings=None):
    cfg = dict(DEFAULTS)
    cfg.update(settings or {})
    _apply_style(cfg["fs"])
    out_dir = Path(cfg["OUTPUT_DIR"])

    y_true = truth_vector(bond_results, cfg)
    mol_col = cfg["MOLECULE_COLUMN"]
    molecules = (bond_results[mol_col].to_numpy()
                 if mol_col in bond_results.columns else None)
    if molecules is None:
        warnings.warn(
            f"{mol_col!r} not in bond_results; molecule-level sigma-error "
            "correlation skipped."
        )
    print(f"test rows: {len(y_true)}; cycles: {sorted(all_cycle_results)}")

    e1 = sweep(all_cycle_results, y_true, cfg, molecules=molecules)
    e2 = summarise(e1)

    final = e2[e2["cycle"] == e2["cycle"].max()]
    print(f"\nat cycle {int(e2['cycle'].max())}:")
    cols = ["ensemble_size", "n_subsets", "mae_mean", "mae_sd",
            "mae_min", "mae_max", "sigma_error_spearman_bond"]
    cols += [c for c in ("sigma_error_spearman_molecule",
                         "molecule_min_bde_mae") if c in final]
    print(final[cols].round(3).to_string(index=False))

    figure_mae(e2, cfg, out_dir)
    figure_sigma(e2, cfg, out_dir)

    if cfg["SAVE"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        e1.to_csv(out_dir / "E1_ensemble_subsets.csv", index=False)
        e2.to_csv(out_dir / "E2_ensemble_size_summary.csv", index=False)
        print(f"\ntables written to {out_dir}")

    return {"subsets": e1, "summary": e2}