"""Lcb vs dft (Active_learning_after_1_cycles_(LCB)_for_PFAS_substitution.ipynb, cell 32)."""


def run(*, OUTPUT_DIR, all_al_results, settings=None):
    settings = {} if settings is None else dict(settings)
    from IPython.display import display
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
    from matplotlib.lines import Line2D

    fs = settings.get("fs", 16)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": fs,
            "axes.labelsize": fs,
            "xtick.labelsize": fs,
            "ytick.labelsize": fs,
            "legend.fontsize": fs,
            "axes.linewidth": 1.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
        }
    )
    KAPPA = settings.get("KAPPA", 2.0)
    BDE_HIT_THRESHOLD = settings.get("BDE_HIT_THRESHOLD", 106.5)
    COLOR_PHASE_1 = settings.get("COLOR_PHASE_1", "#4C8DBB")
    COLOR_PHASE_2 = settings.get("COLOR_PHASE_2", "#D78B4B")
    COLOR_TREND = settings.get("COLOR_TREND", "#252525")
    COLOR_THRESHOLD = settings.get("COLOR_THRESHOLD", "#D9544D")
    COLOR_TARGET = settings.get("COLOR_TARGET", "#DDF2E7")
    lcb_plot_df = all_al_results.copy()
    lcb_plot_df["dft_bde_plot"] = pd.to_numeric(lcb_plot_df["dft_bde"], errors="coerce")
    if "lcb" in lcb_plot_df.columns:
        lcb_plot_df["lcb_plot"] = pd.to_numeric(lcb_plot_df["lcb"], errors="coerce")
    else:
        lcb_plot_df["lcb_plot"] = np.nan
    required_lcb_columns = {"min_bde_mean", "weakest_bond_std"}
    if required_lcb_columns.issubset(lcb_plot_df.columns):
        lcb_plot_df["min_bde_mean"] = pd.to_numeric(lcb_plot_df["min_bde_mean"], errors="coerce")
        lcb_plot_df["weakest_bond_std"] = pd.to_numeric(
            lcb_plot_df["weakest_bond_std"], errors="coerce"
        )
        missing_lcb_mask = (
            lcb_plot_df["lcb_plot"].isna()
            & lcb_plot_df["min_bde_mean"].notna()
            & lcb_plot_df["weakest_bond_std"].notna()
        )
        lcb_plot_df.loc[missing_lcb_mask, "lcb_plot"] = (
            lcb_plot_df.loc[missing_lcb_mask, "min_bde_mean"]
            - KAPPA * lcb_plot_df.loc[missing_lcb_mask, "weakest_bond_std"]
        )
    lcb_plot_df = lcb_plot_df.dropna(subset=["cycle", "lcb_plot", "dft_bde_plot"]).copy()
    finite_mask = np.isfinite(lcb_plot_df["lcb_plot"]) & np.isfinite(lcb_plot_df["dft_bde_plot"])
    lcb_plot_df = lcb_plot_df[finite_mask].reset_index(drop=True)
    print(f"Prospective LCB–DFT comparisons: {len(lcb_plot_df):,}")
    overall_rho, overall_p = spearmanr(lcb_plot_df["lcb_plot"], lcb_plot_df["dft_bde_plot"])
    phase_1_df = lcb_plot_df[lcb_plot_df["cycle"] <= 3]
    phase_2_df = lcb_plot_df[lcb_plot_df["cycle"] >= 4]
    phase_1_rho, phase_1_p = spearmanr(phase_1_df["lcb_plot"], phase_1_df["dft_bde_plot"])
    phase_2_rho, phase_2_p = spearmanr(phase_2_df["lcb_plot"], phase_2_df["dft_bde_plot"])
    print("\nSpearman correlations:")
    print(f"All cycles : rho = {overall_rho:.3f}, p = {overall_p:.3g}")
    print(f"Cycles 1–3: rho = {phase_1_rho:.3f}, p = {phase_1_p:.3g}")
    print(f"Cycles 4–9: rho = {phase_2_rho:.3f}, p = {phase_2_p:.3g}")
    target_points_per_bin = 40
    n_bins = int(np.clip(len(lcb_plot_df) // target_points_per_bin, 5, 10))
    print(f"\nUsing {n_bins} equal-frequency LCB bins.")
    lcb_plot_df["lcb_bin"] = pd.qcut(lcb_plot_df["lcb_plot"], q=n_bins, duplicates="drop")
    lcb_bin_summary = (
        lcb_plot_df.groupby("lcb_bin", observed=True)
        .agg(
            mean_lcb=("lcb_plot", "mean"),
            median_dft_bde=("dft_bde_plot", "median"),
            q1_dft_bde=("dft_bde_plot", lambda values: np.percentile(values, 25)),
            q3_dft_bde=("dft_bde_plot", lambda values: np.percentile(values, 75)),
            count=("dft_bde_plot", "size"),
        )
        .reset_index()
    )
    lcb_bin_summary["lower_error"] = (
        lcb_bin_summary["median_dft_bde"] - lcb_bin_summary["q1_dft_bde"]
    )
    lcb_bin_summary["upper_error"] = (
        lcb_bin_summary["q3_dft_bde"] - lcb_bin_summary["median_dft_bde"]
    )
    lcb_yerr = np.vstack([lcb_bin_summary["lower_error"], lcb_bin_summary["upper_error"]])
    display(lcb_bin_summary)
    fig, ax = plt.subplots(figsize=(6.8, 5.01), dpi=300)
    x_min = lcb_plot_df["lcb_plot"].min()
    x_max = lcb_plot_df["lcb_plot"].max()
    x_range = x_max - x_min
    if x_range == 0:
        x_range = 1.0
    x_padding = 0.04 * x_range
    y_min = lcb_plot_df["dft_bde_plot"].min()
    y_max = lcb_plot_df["dft_bde_plot"].max()
    y_range = y_max - y_min
    if y_range == 0:
        y_range = 1.0
    y_padding = 0.07 * y_range
    ax.axhspan(
        y_min - y_padding, BDE_HIT_THRESHOLD, color=COLOR_TARGET, alpha=0.45, linewidth=0, zorder=0
    )
    ax.scatter(
        phase_1_df["lcb_plot"],
        phase_1_df["dft_bde_plot"],
        s=26,
        facecolor="none",
        edgecolor=COLOR_PHASE_1,
        linewidth=0.75,
        alpha=0.65,
        label="Cycles 1–3",
        zorder=2,
    )
    ax.scatter(
        phase_2_df["lcb_plot"],
        phase_2_df["dft_bde_plot"],
        s=26,
        color=COLOR_PHASE_2,
        edgecolor="none",
        alpha=0.42,
        label="Cycles 4–9",
        zorder=2,
    )
    ax.errorbar(
        lcb_bin_summary["mean_lcb"],
        lcb_bin_summary["median_dft_bde"],
        yerr=lcb_yerr,
        color=COLOR_TREND,
        marker="o",
        markersize=5.5,
        markerfacecolor=COLOR_TREND,
        markeredgecolor="white",
        markeredgewidth=0.5,
        linewidth=2.0,
        elinewidth=1.2,
        capsize=3,
        label="Binned median ± IQR",
        zorder=4,
    )
    ax.axhline(BDE_HIT_THRESHOLD, color=COLOR_THRESHOLD, linestyle="--", linewidth=1.4, zorder=1)
    correlation_text = f"Spearman $\\rho$ = {overall_rho:.2f}\nn = {len(lcb_plot_df):,}"
    ax.text(0.04, 0.96, correlation_text, transform=ax.transAxes, ha="left", va="top")
    ax.set_xlim(x_min - x_padding, x_max + x_padding)
    ax.set_ylim(y_min - y_padding, y_max + y_padding)
    ax.set_xlabel("LCB score, $\\mu_{\\mathrm{BDE}}-2\\sigma_{\\mathrm{BDE}}$ (kcal mol$^{-1}$)")
    ax.set_ylabel("DFT C–F BDE (kcal mol$^{-1}$)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="none",
            markeredgecolor=COLOR_PHASE_1,
            markersize=6,
            label="AL cycles 1–3",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=COLOR_PHASE_2,
            markeredgecolor=COLOR_PHASE_2,
            alpha=0.55,
            markersize=6,
            label="AL cycles 4–10",
        ),
        Line2D(
            [0],
            [0],
            color=COLOR_TREND,
            marker="o",
            linewidth=2,
            markersize=5,
            label="Binned median ± IQR",
        ),
        Line2D(
            [0],
            [0],
            color=COLOR_THRESHOLD,
            linestyle="--",
            linewidth=1.4,
            label=f"BDE = {BDE_HIT_THRESHOLD} $\\mathrm{{kcal\\ mol^{{-1}}}}$",
        ),
    ]
    ax.legend(
        handles=[legend_handles[0], legend_handles[2], legend_handles[1], legend_handles[3]],
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        columnspacing=1.0,
        handlelength=1.6,
        handletextpad=0.45,
        labelspacing=0.35,
        borderaxespad=0,
    )
    fig.tight_layout()
    for extension in ["png", "pdf", "svg"]:
        output_path = os.path.join(
            OUTPUT_DIR, f"Figure_3D_LCB_vs_DFT_BDE_cycles_1_to_9.{extension}"
        )
        if extension == "png":
            fig.savefig(output_path, dpi=600, bbox_inches="tight")
        else:
            fig.savefig(output_path, bbox_inches="tight")
    plt.show()
    return {"fig": fig, "lcb_bin_summary": lcb_bin_summary}
