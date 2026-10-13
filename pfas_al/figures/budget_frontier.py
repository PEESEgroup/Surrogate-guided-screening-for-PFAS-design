"""Budget frontier (Active_learning_after_1_cycles_(LCB)_for_PFAS_substitution.ipynb, cell 31)."""


def run(*, OUTPUT_DIR, all_al_results, settings=None):
    settings = {} if settings is None else dict(settings)
    from IPython.display import display
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fs = settings.get("fs", 12)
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
    MAX_COMPLETED_CYCLE = settings.get("MAX_COMPLETED_CYCLE", 9)
    BDE_HIT_THRESHOLD = settings.get("BDE_HIT_THRESHOLD", 106.5)
    COLOR_MEDIAN = settings.get("COLOR_MEDIAN", "#4C8DBB")
    COLOR_BEST = settings.get("COLOR_BEST", "#252525")
    COLOR_THRESHOLD = settings.get("COLOR_THRESHOLD", "#D9544D")
    COLOR_PHASE_1 = settings.get("COLOR_PHASE_1", "#E6F0F8")
    COLOR_PHASE_2 = settings.get("COLOR_PHASE_2", "#FAEDE1")
    COLOR_DIVIDER = settings.get("COLOR_DIVIDER", "#666666")
    frontier_df = all_al_results[["cycle", "dft_bde"]].copy()
    frontier_df["dft_bde"] = pd.to_numeric(frontier_df["dft_bde"], errors="coerce")
    frontier_df = frontier_df.dropna(subset=["cycle", "dft_bde"]).reset_index(drop=True)
    cycles = np.arange(1, MAX_COMPLETED_CYCLE + 1)
    frontier_summary_rows = []
    for cycle in cycles:
        cycle_values = frontier_df.loc[frontier_df["cycle"] == cycle, "dft_bde"].to_numpy()
        if len(cycle_values) == 0:
            frontier_summary_rows.append(
                {
                    "cycle": cycle,
                    "successful_dft": 0,
                    "batch_min": np.nan,
                    "batch_q1": np.nan,
                    "batch_median": np.nan,
                    "batch_q3": np.nan,
                }
            )
            continue
        frontier_summary_rows.append(
            {
                "cycle": cycle,
                "successful_dft": len(cycle_values),
                "batch_min": np.min(cycle_values),
                "batch_q1": np.percentile(cycle_values, 25),
                "batch_median": np.median(cycle_values),
                "batch_q3": np.percentile(cycle_values, 75),
            }
        )
    frontier_summary = pd.DataFrame(frontier_summary_rows)
    frontier_summary["cumulative_dft"] = frontier_summary["successful_dft"].cumsum()
    frontier_summary["best_bde_so_far"] = frontier_summary["batch_min"].cummin()
    frontier_summary["median_lower_error"] = (
        frontier_summary["batch_median"] - frontier_summary["batch_q1"]
    )
    frontier_summary["median_upper_error"] = (
        frontier_summary["batch_q3"] - frontier_summary["batch_median"]
    )
    display(frontier_summary)
    x_budget = frontier_summary["cumulative_dft"].to_numpy()
    batch_median = frontier_summary["batch_median"].to_numpy()
    batch_q1 = frontier_summary["batch_q1"].to_numpy()
    batch_q3 = frontier_summary["batch_q3"].to_numpy()
    best_so_far = frontier_summary["best_bde_so_far"].to_numpy()
    median_yerr = np.vstack(
        [
            frontier_summary["median_lower_error"].to_numpy(),
            frontier_summary["median_upper_error"].to_numpy(),
        ]
    )
    phase_boundary_budget = frontier_summary.loc[
        frontier_summary["cycle"] == 3, "cumulative_dft"
    ].iloc[0]
    maximum_budget = x_budget.max()
    fig, ax = plt.subplots(figsize=(7.0, 4.8), dpi=300)
    ax.axvspan(0, phase_boundary_budget, color=COLOR_PHASE_1, alpha=0.6, linewidth=0, zorder=0)
    ax.axvspan(
        phase_boundary_budget,
        maximum_budget,
        color=COLOR_PHASE_2,
        alpha=0.55,
        linewidth=0,
        zorder=0,
    )
    ax.axvline(phase_boundary_budget, color=COLOR_DIVIDER, linestyle=":", linewidth=1.2, zorder=1)
    ax.errorbar(
        x_budget,
        batch_median,
        yerr=median_yerr,
        color=COLOR_MEDIAN,
        marker="o",
        markersize=6,
        markerfacecolor=COLOR_MEDIAN,
        markeredgecolor="white",
        markeredgewidth=0.6,
        linewidth=2,
        elinewidth=1.3,
        capsize=3.5,
        label="Batch median ± IQR",
        zorder=3,
    )
    ax.step(
        x_budget,
        best_so_far,
        where="post",
        color=COLOR_BEST,
        linewidth=2.5,
        label="Best BDE discovered",
        zorder=4,
    )
    ax.scatter(
        x_budget, best_so_far, s=38, color=COLOR_BEST, edgecolor="white", linewidth=0.5, zorder=5
    )
    ax.axhline(BDE_HIT_THRESHOLD, color=COLOR_THRESHOLD, linestyle="--", linewidth=1.4, zorder=2)
    for cycle, x_value, median_value in zip(cycles, x_budget, batch_median):
        ax.annotate(
            f"AL{cycle}",
            xy=(x_value, median_value),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
        )
    x_padding = max(10, 0.025 * maximum_budget)
    ax.set_xlim(0, maximum_budget + x_padding)
    all_y_values = np.concatenate(
        [
            batch_q1[np.isfinite(batch_q1)],
            batch_q3[np.isfinite(batch_q3)],
            best_so_far[np.isfinite(best_so_far)],
            np.array([BDE_HIT_THRESHOLD]),
        ]
    )
    y_min = all_y_values.min()
    y_max = all_y_values.max()
    y_range = y_max - y_min
    if y_range == 0:
        y_range = 1.0
    ax.set_ylim(y_min - 0.08 * y_range, y_max + 0.2 * y_range)
    ax.set_xlabel("Cumulative successful DFT calculations")
    ax.set_ylabel("DFT C–F BDE (kcal mol$^{-1}$)")
    phase_label_y = ax.get_ylim()[1] - 0.025 * (ax.get_ylim()[1] - ax.get_ylim()[0])
    ax.text(
        phase_boundary_budget / 2, phase_label_y, "", ha="center", va="top", color=COLOR_DIVIDER
    )
    ax.text(
        (phase_boundary_budget + maximum_budget) / 2,
        phase_label_y,
        "",
        ha="center",
        va="top",
        color=COLOR_DIVIDER,
    )
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=COLOR_BEST,
            linewidth=2.5,
            marker="o",
            markersize=5,
            label="Best BDE discovered",
        ),
        Line2D(
            [0],
            [0],
            color=COLOR_MEDIAN,
            linewidth=2,
            marker="o",
            markersize=5,
            label="Batch median ± IQR",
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
        handles=legend_handles,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        borderaxespad=0,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    for extension in ["png", "pdf", "svg"]:
        output_path = os.path.join(OUTPUT_DIR, f"Figure_3C_BDE_frontier_vs_DFT_budget.{extension}")
        if extension == "png":
            fig.savefig(output_path, dpi=600, bbox_inches="tight")
        else:
            fig.savefig(output_path, bbox_inches="tight")
    plt.show()
    return {"fig": fig, "frontier_summary": frontier_summary}
