"""Objective outcomes (Finetuning_for_PFAS_substitution.ipynb, cell 48)."""


def run(*, OUTPUT_DIR, all_al_results, settings=None):
    settings = {} if settings is None else dict(settings)
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from IPython.display import display
    from matplotlib.patches import Patch

    fs = settings.get("fs", 16)
    MAX_COMPLETED_CYCLE = settings.get("MAX_COMPLETED_CYCLE", 10)
    PHASE_1_END_CYCLE = settings.get("PHASE_1_END_CYCLE", 3)
    PHASE_2_START_CYCLE = settings.get("PHASE_2_START_CYCLE", 4)
    BDE_HIT_THRESHOLD = settings.get("BDE_HIT_THRESHOLD", 106.5)
    LOGKI_HIT_THRESHOLD = settings.get("LOGKI_HIT_THRESHOLD", -3.0)
    COLOR_PHASE_1_BACKGROUND = settings.get("COLOR_PHASE_1_BACKGROUND", "#E6F0F8")
    COLOR_PHASE_2_BACKGROUND = settings.get("COLOR_PHASE_2_BACKGROUND", "#FAEDE1")
    COLOR_DIVIDER = settings.get("COLOR_DIVIDER", "#666666")
    COLOR_DUAL = settings.get("COLOR_DUAL", "#269D83")
    COLOR_BDE_ONLY = settings.get("COLOR_BDE_ONLY", "#597DA5")
    COLOR_LOGKI_ONLY = settings.get("COLOR_LOGKI_ONLY", "#E2A535")
    COLOR_NEITHER = settings.get("COLOR_NEITHER", "#C8CDD2")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": fs,
            "axes.titlesize": fs,
            "axes.labelsize": fs,
            "xtick.labelsize": fs,
            "ytick.labelsize": fs,
            "legend.fontsize": fs,
            "legend.title_fontsize": fs,
            "figure.titlesize": fs,
            "axes.linewidth": 1.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
        }
    )
    required_objects = ["all_al_results", "OUTPUT_DIR"]
    missing_objects = [object_name for object_name in required_objects if False]
    if missing_objects:
        raise NameError(
            f"The following required objects are missing: {missing_objects}. Run the AL-results aggregation and log Ki calculation cells first."
        )
    required_columns = {"cycle", "dft_bde", "log_Ki_plot"}
    missing_columns = required_columns - set(all_al_results.columns)
    if missing_columns:
        raise KeyError(
            f"The following required columns are missing from `all_al_results`: {sorted(missing_columns)}"
        )
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    outcome_df = all_al_results[["cycle", "dft_bde", "log_Ki_plot"]].copy()
    for column in ["cycle", "dft_bde", "log_Ki_plot"]:
        outcome_df[column] = pd.to_numeric(outcome_df[column], errors="coerce")
    outcome_df = outcome_df.dropna(subset=["cycle", "dft_bde", "log_Ki_plot"]).copy()
    outcome_df["cycle"] = outcome_df["cycle"].astype(int)
    outcome_df = outcome_df.loc[outcome_df["cycle"].between(1, MAX_COMPLETED_CYCLE)].reset_index(
        drop=True
    )
    if outcome_df.empty:
        raise ValueError(f"No complete AL results were found for Cycles 1-{MAX_COMPLETED_CYCLE}.")
    observed_cycles = set(outcome_df["cycle"].unique())
    expected_cycles = set(range(1, MAX_COMPLETED_CYCLE + 1))
    missing_cycles = sorted(expected_cycles - observed_cycles)
    if missing_cycles:
        raise ValueError(
            f"The aggregated AL results are missing completed cycles: {missing_cycles}"
        )
    cycles = np.arange(1, MAX_COMPLETED_CYCLE + 1)
    outcome_df["passes_bde"] = outcome_df["dft_bde"] < BDE_HIT_THRESHOLD
    outcome_df["passes_logki"] = outcome_df["log_Ki_plot"] > LOGKI_HIT_THRESHOLD
    outcome_df["is_dual_objective_hit"] = outcome_df["passes_bde"] & outcome_df["passes_logki"]
    outcome_df["outcome"] = np.select(
        [
            outcome_df["passes_bde"] & outcome_df["passes_logki"],
            outcome_df["passes_bde"] & ~outcome_df["passes_logki"],
            ~outcome_df["passes_bde"] & outcome_df["passes_logki"],
        ],
        ["Dual-objective hit", "BDE-only hit", "log Ki-only hit"],
        default="Neither objective",
    )
    outcome_order = ["Dual-objective hit", "BDE-only hit", "log Ki-only hit", "Neither objective"]
    outcome_counts = (
        outcome_df.groupby(["cycle", "outcome"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=cycles, fill_value=0)
        .reindex(columns=outcome_order, fill_value=0)
    )
    successful_dft = outcome_counts.sum(axis=1)
    outcome_percent = outcome_counts.div(successful_dft.replace(0, np.nan), axis=0) * 100
    early_mask = outcome_df["cycle"] <= PHASE_1_END_CYCLE
    late_mask = outcome_df["cycle"] >= PHASE_2_START_CYCLE
    early_total = int(early_mask.sum())
    late_total = int(late_mask.sum())
    early_dual_hits = int(outcome_df.loc[early_mask, "is_dual_objective_hit"].sum())
    late_dual_hits = int(outcome_df.loc[late_mask, "is_dual_objective_hit"].sum())
    total_dual_hits = int(outcome_df["is_dual_objective_hit"].sum())
    overall_total = int(len(outcome_df))
    early_yield = 100 * early_dual_hits / early_total if early_total > 0 else np.nan
    late_yield = 100 * late_dual_hits / late_total if late_total > 0 else np.nan
    overall_yield = 100 * total_dual_hits / overall_total if overall_total > 0 else np.nan
    yield_fold_change = (
        late_yield / early_yield
        if np.isfinite(early_yield) and early_yield > 0 and np.isfinite(late_yield)
        else np.nan
    )
    summary_df = outcome_counts.copy()
    summary_df["successful_DFT"] = successful_dft
    summary_df["dual_hit_rate_percent"] = outcome_percent["Dual-objective hit"]
    print("Per-cycle objective outcomes:")
    display(summary_df)
    print(
        f"\nCycles 1-{PHASE_1_END_CYCLE}: {early_dual_hits}/{early_total} dual-objective hits ({early_yield:.1f}%)"
    )
    print(
        f"Cycles {PHASE_2_START_CYCLE}-{MAX_COMPLETED_CYCLE}: {late_dual_hits}/{late_total} dual-objective hits ({late_yield:.1f}%)"
    )
    if np.isfinite(yield_fold_change):
        print(f"Observed dual-hit yield ratio: {yield_fold_change:.1f}x")
    else:
        print("Observed dual-hit yield ratio: not defined because the early-phase yield is zero.")
    print(
        f"Cycles 1-{MAX_COMPLETED_CYCLE}: {total_dual_hits}/{overall_total} dual-objective hits ({overall_yield:.1f}%)"
    )
    fig, ax = plt.subplots(figsize=(8.09, 5.48), dpi=300)
    phase_divider_position = PHASE_1_END_CYCLE + 0.5
    ax.axvspan(
        0.5,
        phase_divider_position,
        color=COLOR_PHASE_1_BACKGROUND,
        alpha=0.75,
        linewidth=0,
        zorder=0,
    )
    ax.axvspan(
        phase_divider_position,
        MAX_COMPLETED_CYCLE + 0.5,
        color=COLOR_PHASE_2_BACKGROUND,
        alpha=0.65,
        linewidth=0,
        zorder=0,
    )
    ax.axvline(phase_divider_position, color=COLOR_DIVIDER, linestyle=":", linewidth=1.3, zorder=1)
    outcome_colors = {
        "Dual-objective hit": COLOR_DUAL,
        "BDE-only hit": COLOR_BDE_ONLY,
        "log Ki-only hit": COLOR_LOGKI_ONLY,
        "Neither objective": COLOR_NEITHER,
    }
    bottom = np.zeros(len(cycles), dtype=float)
    bar_width = 0.68
    for outcome in outcome_order:
        values = outcome_percent[outcome].to_numpy(dtype=float)
        bars = ax.bar(
            cycles,
            values,
            width=bar_width,
            bottom=bottom,
            color=outcome_colors[outcome],
            edgecolor="white",
            linewidth=0.8,
            zorder=2,
        )
        for bar, value, lower_value in zip(bars, values, bottom):
            if np.isfinite(value) and value >= 9:
                if outcome in {"Dual-objective hit", "BDE-only hit"}:
                    text_color = "white"
                else:
                    text_color = "#303030"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    lower_value + value / 2,
                    f"{value:.0f}%",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=fs - 4,
                    fontweight="bold",
                    zorder=3,
                )
        bottom = bottom + np.nan_to_num(values)
    early_phase_midpoint = (1 + PHASE_1_END_CYCLE) / 2
    late_phase_midpoint = (PHASE_2_START_CYCLE + MAX_COMPLETED_CYCLE) / 2
    ax.text(
        early_phase_midpoint,
        111.5,
        f"Dual-hit yield: {early_yield:.1f}%",
        ha="center",
        va="center",
        fontsize=fs - 2,
        linespacing=1.15,
        color="#252525",
    )
    late_summary_text = f"Dual-hit yield: {late_yield:.1f}%"
    if np.isfinite(yield_fold_change):
        late_summary_text += f" ({yield_fold_change:.1f}x)"
    ax.text(
        late_phase_midpoint,
        111.5,
        late_summary_text,
        ha="center",
        va="center",
        fontsize=fs - 2,
        linespacing=1.15,
        color="#252525",
    )
    ax.set_xlim(0.5, MAX_COMPLETED_CYCLE + 0.5)
    ax.set_ylim(0, 119)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_yticklabels([f"{value}%" for value in np.arange(0, 101, 20)])
    ax.set_xticks(cycles)
    ax.set_xticklabels([f"AL{cycle}" for cycle in cycles])
    ax.set_ylabel("Fraction of successful DFT evaluations", labelpad=7)
    ax.tick_params(axis="both", which="major", length=4, width=1.0, pad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    legend_handles = [
        Patch(facecolor=COLOR_DUAL, edgecolor="none", label="Dual-objective hit"),
        Patch(facecolor=COLOR_BDE_ONLY, edgecolor="none", label="BDE-only hit"),
        Patch(facecolor=COLOR_LOGKI_ONLY, edgecolor="none", label="log $K_i$-only hit"),
        Patch(facecolor=COLOR_NEITHER, edgecolor="none", label="Neither objective"),
    ]
    fig.legend(
        handles=legend_handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        fontsize=fs,
        columnspacing=0.8,
        handlelength=1.3,
        handletextpad=0.4,
        borderaxespad=0,
    )
    fig.subplots_adjust(left=0.15, right=0.985, bottom=0.19, top=0.84)
    for extension in ["png", "pdf", "svg"]:
        output_path = os.path.join(
            OUTPUT_DIR, f"Figure_3E_objective_outcome_composition.{extension}"
        )
        if extension == "png":
            fig.savefig(output_path, dpi=600, bbox_inches="tight", facecolor="white")
        else:
            fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.show()
    return {"fig": fig, "summary_df": summary_df}
