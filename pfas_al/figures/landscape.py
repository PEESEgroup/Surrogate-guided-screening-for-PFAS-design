"""Landscape (Active_learning_after_1_cycles_(LCB)_for_PFAS_substitution.ipynb, cell 33)."""


def run(*, AL_BASE_DIR, all_al_results, settings=None):
    settings = {} if settings is None else dict(settings)
    from IPython.display import display
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde
    from matplotlib.ticker import FormatStrFormatter

    fs = settings.get("fs", 16)
    MAX_COMPLETED_CYCLE = settings.get("MAX_COMPLETED_CYCLE", 10)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": fs,
            "axes.labelsize": fs,
            "axes.titlesize": fs,
            "xtick.labelsize": fs,
            "ytick.labelsize": fs,
            "legend.fontsize": fs,
            "axes.linewidth": 1.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
        }
    )
    BDE_HIT_THRESHOLD = settings.get("BDE_HIT_THRESHOLD", 106.5)
    LOGKI_HIT_THRESHOLD = settings.get("LOGKI_HIT_THRESHOLD", -3.0)
    X_MIN = settings.get("X_MIN", -4.2)
    X_MAX = settings.get("X_MAX", -0.5)
    Y_MIN = settings.get("Y_MIN", 88.0)
    Y_MAX = settings.get("Y_MAX", 122.0)
    COLOR_BDE_THRESHOLD = settings.get("COLOR_BDE_THRESHOLD", "#D9544D")
    COLOR_ACTIVITY_THRESHOLD = settings.get("COLOR_ACTIVITY_THRESHOLD", "#259D78")
    COLOR_TARGET_REGION = settings.get("COLOR_TARGET_REGION", "#DDF3E8")
    COLOR_CONTOUR = settings.get("COLOR_CONTOUR", "#4C97C9")
    OUTPUT_DIR = settings.get("OUTPUT_DIR", os.path.join(AL_BASE_DIR, "figures"))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    completed_cycles = np.arange(1, MAX_COMPLETED_CYCLE + 1)
    required_columns = ["molecule", "cycle", "dft_bde", "log_Ki_plot"]
    missing_columns = [
        column for column in required_columns if column not in all_al_results.columns
    ]
    if missing_columns:
        raise ValueError(
            f"The following columns are missing from all_al_results: {missing_columns}\nRun the Figure 3 data-preparation cell first."
        )
    landscape_df = all_al_results[required_columns].copy()
    for column in ["cycle", "dft_bde", "log_Ki_plot"]:
        landscape_df[column] = pd.to_numeric(landscape_df[column], errors="coerce")
    landscape_df = landscape_df.dropna(subset=["cycle", "dft_bde", "log_Ki_plot"]).copy()
    landscape_df["cycle"] = landscape_df["cycle"].astype(int)
    landscape_df = landscape_df[landscape_df["cycle"].between(1, MAX_COMPLETED_CYCLE)].reset_index(
        drop=True
    )
    if landscape_df.empty:
        raise ValueError(
            f"No valid DFT-evaluated candidates were found for Cycles 1–{MAX_COMPLETED_CYCLE}."
        )
    observed_cycles = set(landscape_df["cycle"].unique().tolist())
    missing_cycles = [cycle for cycle in completed_cycles if cycle not in observed_cycles]
    if missing_cycles:
        raise ValueError(
            f"No valid observations were found for completed cycle(s): {missing_cycles}. Check that the AL10 results were included in all_al_results."
        )
    landscape_df["is_dual_objective_hit"] = (landscape_df["dft_bde"] < BDE_HIT_THRESHOLD) & (
        landscape_df["log_Ki_plot"] > LOGKI_HIT_THRESHOLD
    )
    hit_df = landscape_df[landscape_df["is_dual_objective_hit"]].copy()
    print(f"Completed active-learning cycles: AL1–AL{MAX_COMPLETED_CYCLE}")
    print(f"Successful DFT evaluations: {len(landscape_df):,}")
    print(f"Unique molecules: {landscape_df['molecule'].nunique():,}")
    print(f"Dual-objective hits: {len(hit_df):,}")
    hit_counts = hit_df.groupby("cycle").size().reindex(completed_cycles, fill_value=0)
    hit_counts.index.name = "AL cycle"
    print("\nDual-objective hits per cycle:")
    display(hit_counts.rename("hits").to_frame())
    if len(landscape_df) < 3:
        raise ValueError(
            "At least three valid observations are required to estimate the two-dimensional density."
        )
    kde_values = np.vstack(
        [landscape_df["log_Ki_plot"].to_numpy(), landscape_df["dft_bde"].to_numpy()]
    )
    kde = gaussian_kde(kde_values)
    grid_x, grid_y = np.mgrid[X_MIN:X_MAX:180j, Y_MIN:Y_MAX:180j]
    grid_positions = np.vstack([grid_x.ravel(), grid_y.ravel()])
    grid_density = kde(grid_positions).reshape(grid_x.shape)
    maximum_density = np.nanmax(grid_density)
    if not np.isfinite(maximum_density) or maximum_density <= 0:
        raise ValueError("The KDE density could not be normalized.")
    grid_density = grid_density / maximum_density
    density_levels = np.linspace(0.0, 1.0, 11)
    cycle_colors = {
        1: "#8E6BBE",
        2: "#4C97C9",
        3: "#34A89A",
        4: "#D4AA28",
        5: "#E58B3A",
        6: "#D9544D",
        7: "#D94D85",
        8: "#258E7E",
        9: "#4D5966",
        10: "#7A5C3E",
    }
    cycle_markers = {
        1: "o",
        2: "D",
        3: "^",
        4: "s",
        5: "v",
        6: "p",
        7: "h",
        8: "*",
        9: "X",
        10: "P",
    }
    missing_color_cycles = [cycle for cycle in completed_cycles if cycle not in cycle_colors]
    missing_marker_cycles = [cycle for cycle in completed_cycles if cycle not in cycle_markers]
    if missing_color_cycles or missing_marker_cycles:
        raise ValueError(
            f"Plotting styles are missing for cycle(s). Colors missing: {missing_color_cycles}; markers missing: {missing_marker_cycles}."
        )
    fig, ax = plt.subplots(figsize=(8.4, 7.2), dpi=300)
    ax.fill_between(
        [LOGKI_HIT_THRESHOLD, X_MAX],
        Y_MIN,
        BDE_HIT_THRESHOLD,
        color=COLOR_TARGET_REGION,
        alpha=0.75,
        linewidth=0,
        zorder=0,
    )
    density_contour = ax.contourf(
        grid_x, grid_y, grid_density, levels=density_levels, cmap="Blues", alpha=0.48, zorder=1
    )
    ax.contour(
        grid_x,
        grid_y,
        grid_density,
        levels=density_levels[1::2],
        colors=COLOR_CONTOUR,
        alpha=0.45,
        linewidths=0.65,
        zorder=2,
    )
    ax.axhline(
        BDE_HIT_THRESHOLD, color=COLOR_BDE_THRESHOLD, linestyle="--", linewidth=1.4, zorder=3
    )
    ax.axvline(
        LOGKI_HIT_THRESHOLD, color=COLOR_ACTIVITY_THRESHOLD, linestyle="--", linewidth=1.4, zorder=3
    )
    for cycle in completed_cycles:
        cycle_hits = hit_df[hit_df["cycle"] == cycle]
        if cycle_hits.empty:
            continue
        ax.scatter(
            cycle_hits["log_Ki_plot"],
            cycle_hits["dft_bde"],
            s=90,
            facecolor=cycle_colors[cycle],
            edgecolor="white",
            linewidth=0.9,
            alpha=0.95,
            marker=cycle_markers[cycle],
            label=f"AL{cycle} (n = {len(cycle_hits)})",
            zorder=5,
        )
    ax.text(
        0.97,
        0.145,
        "Dual-objective region",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color=COLOR_ACTIVITY_THRESHOLD,
        fontweight="bold",
        zorder=6,
    )
    ax.text(
        0.97,
        0.095,
        f"$\\log K_i > {LOGKI_HIT_THRESHOLD:.1f}$",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color=COLOR_ACTIVITY_THRESHOLD,
        zorder=6,
    )
    ax.text(
        0.97,
        0.045,
        f"BDE $< {BDE_HIT_THRESHOLD:.1f}$ kcal mol$^{{-1}}$",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color=COLOR_ACTIVITY_THRESHOLD,
        zorder=6,
    )
    ax.text(
        0.03,
        0.97,
        f"n = {len(landscape_df):,} DFT-evaluated candidates\n{len(hit_df):,} dual-objective hits",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color="black",
        zorder=6,
    )
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_xlabel("$\\log K_i$")
    ax.set_ylabel("DFT C–F BDE (kcal mol$^{-1}$)")
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    colorbar = fig.colorbar(density_contour, ax=ax, shrink=0.72, pad=0.025, ticks=[0.0, 1.0])
    colorbar.set_label("Relative density", labelpad=-0.5, fontsize=fs)
    colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    colorbar.ax.tick_params(labelsize=fs)
    ax.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(-0.01, 0.87),
        ncol=2,
        columnspacing=0.8,
        handletextpad=0.35,
        borderaxespad=0,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    for extension in ["png", "pdf", "svg"]:
        output_path = os.path.join(OUTPUT_DIR, f"Figure_4A_density_dual_objective_hits.{extension}")
        save_kwargs = {"bbox_inches": "tight"}
        if extension == "png":
            save_kwargs["dpi"] = 600
        fig.savefig(output_path, **save_kwargs)
    plt.show()
    return {"fig": fig, "landscape_df": landscape_df}
