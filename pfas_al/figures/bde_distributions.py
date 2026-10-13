"""Bde distributions (Active_learning_after_1_cycles_(LCB)_for_PFAS_substitution.ipynb, cell 30)."""


def run(*, OUTPUT_DIR, all_al_results, settings=None):
    settings = {} if settings is None else dict(settings)
    from IPython.display import display
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    fs = settings.get("fs", 18)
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
    MAX_COMPLETED_CYCLE = settings.get("MAX_COMPLETED_CYCLE", 10)
    BDE_HIT_THRESHOLD = settings.get("BDE_HIT_THRESHOLD", 106.5)
    COLOR_PHASE_1 = settings.get("COLOR_PHASE_1", "#5B8DB8")
    COLOR_PHASE_2 = settings.get("COLOR_PHASE_2", "#D78B4B")
    COLOR_PHASE_1_BACKGROUND = settings.get("COLOR_PHASE_1_BACKGROUND", "#E6F0F8")
    COLOR_PHASE_2_BACKGROUND = settings.get("COLOR_PHASE_2_BACKGROUND", "#FAEDE1")
    COLOR_THRESHOLD = settings.get("COLOR_THRESHOLD", "#D9544D")
    COLOR_CONNECTING_LINE = settings.get("COLOR_CONNECTING_LINE", "#252525")
    COLOR_BEST = settings.get("COLOR_BEST", "#252525")
    COLOR_BOX = settings.get("COLOR_BOX", "#FFFFFF")
    COLOR_DIVIDER = settings.get("COLOR_DIVIDER", "#666666")
    bde_cycle_df = all_al_results[["cycle", "dft_bde"]].copy()
    bde_cycle_df["cycle"] = pd.to_numeric(bde_cycle_df["cycle"], errors="coerce")
    bde_cycle_df["dft_bde"] = pd.to_numeric(bde_cycle_df["dft_bde"], errors="coerce")
    bde_cycle_df = bde_cycle_df.dropna(subset=["cycle", "dft_bde"]).copy()
    bde_cycle_df["cycle"] = bde_cycle_df["cycle"].astype(int)
    bde_cycle_df = bde_cycle_df[bde_cycle_df["cycle"].between(1, MAX_COMPLETED_CYCLE)].reset_index(
        drop=True
    )
    cycles = np.arange(1, MAX_COMPLETED_CYCLE + 1)
    bde_by_cycle = [
        bde_cycle_df.loc[bde_cycle_df["cycle"] == cycle, "dft_bde"].to_numpy() for cycle in cycles
    ]
    sample_counts = np.array([len(values) for values in bde_by_cycle])
    cycle_medians = np.array(
        [np.median(values) if len(values) > 0 else np.nan for values in bde_by_cycle]
    )
    cycle_q1 = np.array(
        [np.percentile(values, 25) if len(values) > 0 else np.nan for values in bde_by_cycle]
    )
    cycle_q3 = np.array(
        [np.percentile(values, 75) if len(values) > 0 else np.nan for values in bde_by_cycle]
    )
    cycle_minima = np.array(
        [np.min(values) if len(values) > 0 else np.nan for values in bde_by_cycle]
    )
    cumulative_dft = np.cumsum(sample_counts)
    best_bde_so_far = []
    current_best = np.inf
    for cycle_minimum in cycle_minima:
        if np.isfinite(cycle_minimum):
            current_best = min(current_best, cycle_minimum)
        best_bde_so_far.append(current_best if np.isfinite(current_best) else np.nan)
    best_bde_so_far = np.asarray(best_bde_so_far, dtype=float)
    summary_df = pd.DataFrame(
        {
            "cycle": cycles,
            "successful_dft": sample_counts,
            "cumulative_dft": cumulative_dft,
            "minimum_bde": cycle_minima,
            "best_bde_so_far": best_bde_so_far,
            "q1_bde": cycle_q1,
            "median_bde": cycle_medians,
            "q3_bde": cycle_q3,
        }
    )
    print("DFT BDE summary by cycle:")
    display(summary_df)
    fig, ax = plt.subplots(figsize=(10, 7.85), dpi=300)
    fig.subplots_adjust(left=0.14, right=0.985, bottom=0.16, top=0.78)
    ax.axvspan(0.5, 3.5, color=COLOR_PHASE_1_BACKGROUND, alpha=0.65, linewidth=0, zorder=0)
    ax.axvspan(
        3.5,
        MAX_COMPLETED_CYCLE + 0.5,
        color=COLOR_PHASE_2_BACKGROUND,
        alpha=0.6,
        linewidth=0,
        zorder=0,
    )
    ax.axvline(3.5, color=COLOR_DIVIDER, linestyle=":", linewidth=1.2, zorder=1)
    for cycle, values in zip(cycles, bde_by_cycle):
        if len(values) < 2:
            continue
        violin = ax.violinplot(
            dataset=[values],
            positions=[cycle],
            widths=0.72,
            showmeans=False,
            showmedians=False,
            showextrema=False,
            bw_method="scott",
        )
        violin_color = COLOR_PHASE_1 if cycle <= 3 else COLOR_PHASE_2
        for body in violin["bodies"]:
            body.set_facecolor(violin_color)
            body.set_edgecolor(violin_color)
            body.set_alpha(0.28)
            body.set_linewidth(0.8)
    nonempty_positions = []
    nonempty_distributions = []
    for cycle, values in zip(cycles, bde_by_cycle):
        if len(values) == 0:
            continue
        nonempty_positions.append(cycle)
        nonempty_distributions.append(values)
    if nonempty_distributions:
        ax.boxplot(
            nonempty_distributions,
            positions=nonempty_positions,
            widths=0.25,
            patch_artist=True,
            showfliers=False,
            whis=(5, 95),
            medianprops={"color": "#252525", "linewidth": 1.5},
            boxprops={"facecolor": COLOR_BOX, "edgecolor": "#252525", "linewidth": 1.0},
            whiskerprops={"color": "#252525", "linewidth": 0.9},
            capprops={"color": "#252525", "linewidth": 0.9},
        )
    random_generator = np.random.default_rng(42)
    for cycle, values in zip(cycles, bde_by_cycle):
        if len(values) == 0:
            continue
        jitter = random_generator.uniform(-0.13, 0.13, size=len(values))
        point_color = COLOR_PHASE_1 if cycle <= 3 else COLOR_PHASE_2
        ax.scatter(
            cycle + jitter, values, s=16, color=point_color, alpha=0.48, edgecolor="none", zorder=3
        )
    finite_median_mask = np.isfinite(cycle_medians)
    ax.plot(
        cycles[finite_median_mask],
        cycle_medians[finite_median_mask],
        color=COLOR_CONNECTING_LINE,
        linewidth=1.8,
        zorder=6,
    )
    phase_1_median_mask = finite_median_mask & (cycles <= 3)
    phase_2_median_mask = finite_median_mask & (cycles >= 4)
    ax.scatter(
        cycles[phase_1_median_mask],
        cycle_medians[phase_1_median_mask],
        marker="D",
        s=48,
        color=COLOR_PHASE_1,
        edgecolor="white",
        linewidth=0.8,
        zorder=7,
    )
    ax.scatter(
        cycles[phase_2_median_mask],
        cycle_medians[phase_2_median_mask],
        marker="D",
        s=48,
        color=COLOR_PHASE_2,
        edgecolor="white",
        linewidth=0.8,
        zorder=7,
    )
    finite_best_mask = np.isfinite(best_bde_so_far)
    best_cycles = cycles[finite_best_mask]
    best_values = best_bde_so_far[finite_best_mask]
    if len(best_cycles) > 0:
        ax.step(best_cycles, best_values, where="pre", color=COLOR_BEST, linewidth=2.5, zorder=8)
        ax.plot(
            [0.5, best_cycles[0]],
            [best_values[0], best_values[0]],
            color=COLOR_BEST,
            linewidth=2.5,
            zorder=8,
        )
        ax.plot(
            [best_cycles[-1], MAX_COMPLETED_CYCLE + 0.5],
            [best_values[-1], best_values[-1]],
            color=COLOR_BEST,
            linewidth=2.5,
            zorder=8,
        )
        ax.scatter(
            best_cycles,
            best_values,
            s=44,
            color=COLOR_BEST,
            edgecolor="white",
            linewidth=0.7,
            zorder=9,
        )
    ax.axhline(BDE_HIT_THRESHOLD, color=COLOR_THRESHOLD, linestyle="--", linewidth=1.5, zorder=2)
    all_bde_values = bde_cycle_df["dft_bde"].to_numpy()
    data_min = np.min(all_bde_values)
    data_max = np.max(all_bde_values)
    data_range = data_max - data_min
    if data_range == 0:
        data_range = 1.0
    lower_limit = data_min - 0.08 * data_range
    upper_limit = data_max + 0.25 * data_range
    ax.set_xlim(0.5, MAX_COMPLETED_CYCLE + 0.5)
    ax.set_ylim(lower_limit, upper_limit)
    sample_label_y = upper_limit - 0.025 * (upper_limit - lower_limit)
    for cycle, count in zip(cycles, sample_counts):
        ax.text(
            cycle,
            sample_label_y,
            f"AL{cycle}\nn={count}",
            ha="center",
            va="top",
            color="#303030",
            fontsize=fs,
            linespacing=1.05,
        )
    ax.set_xticks(cycles)
    ax.set_xticklabels([f"{count}" for count in cumulative_dft], fontsize=fs)
    ax.set_xlabel("Cumulative successful DFT calculations", fontsize=fs, labelpad=5)
    ax.set_ylabel("DFT C–F BDE (kcal mol$^{-1}$)", fontsize=fs, labelpad=5)
    ax.tick_params(axis="both", labelsize=fs, pad=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    legend_handles = [
        Patch(facecolor=COLOR_PHASE_1, edgecolor=COLOR_PHASE_1, alpha=0.45, label="AL cycles 1–3"),
        Patch(facecolor=COLOR_PHASE_2, edgecolor=COLOR_PHASE_2, alpha=0.45, label="AL cycles 4–10"),
        Line2D(
            [0],
            [0],
            color=COLOR_CONNECTING_LINE,
            linewidth=1.8,
            marker="D",
            markerfacecolor="#FFFFFF",
            markeredgecolor=COLOR_CONNECTING_LINE,
            markersize=6,
            label="AL cycle median",
        ),
        Line2D(
            [0],
            [0],
            color=COLOR_BEST,
            linewidth=2.5,
            marker="o",
            markerfacecolor=COLOR_BEST,
            markeredgecolor="white",
            markersize=6,
            label="Best BDE",
        ),
        Line2D(
            [0],
            [0],
            color=COLOR_THRESHOLD,
            linestyle="--",
            linewidth=1.5,
            label=f"BDE = {BDE_HIT_THRESHOLD} $\\mathrm{{kcal\\ mol^{{-1}}}}$",
        ),
    ]
    fig.legend(
        handles=legend_handles[:2],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.9),
        ncol=2,
        fontsize=fs,
        columnspacing=1.0,
        handlelength=1.5,
        handletextpad=0.4,
        borderaxespad=0,
    )
    fig.legend(
        handles=legend_handles[2:],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.85),
        ncol=3,
        fontsize=fs,
        columnspacing=0.9,
        handlelength=1.5,
        handletextpad=0.4,
        borderaxespad=0,
    )
    for extension in ["png", "pdf", "svg"]:
        output_path = os.path.join(
            OUTPUT_DIR, f"Figure_3C_BDE_distributions_and_discovery_frontier.{extension}"
        )
        if extension == "png":
            fig.savefig(output_path, dpi=600, bbox_inches="tight")
        else:
            fig.savefig(output_path, bbox_inches="tight")
    plt.show()
    return {"fig": fig, "summary_df": summary_df}
