"""Held out performance (Finetuning_for_PFAS_substitution.ipynb, cell 47)."""


def run(*, OUTPUT_DIR, all_al_results, all_cycle_results, settings=None):
    settings = {} if settings is None else dict(settings)
    from IPython.display import display
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    fs = settings.get("fs", 16)
    MAX_COMPLETED_CYCLE = settings.get("MAX_COMPLETED_CYCLE", 10)
    COLOR_PHASE_1 = settings.get("COLOR_PHASE_1", "#5B8DB8")
    COLOR_PHASE_2 = settings.get("COLOR_PHASE_2", "#D78B4B")
    COLOR_PHASE_1_BACKGROUND = settings.get("COLOR_PHASE_1_BACKGROUND", "#E6F0F8")
    COLOR_PHASE_2_BACKGROUND = settings.get("COLOR_PHASE_2_BACKGROUND", "#FAEDE1")
    COLOR_LINE = settings.get("COLOR_LINE", "#252525")
    COLOR_DIVIDER = settings.get("COLOR_DIVIDER", "#666666")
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

    def get_cycle_result(cycle):
        if cycle in all_cycle_results:
            return all_cycle_results[cycle]
        if str(cycle) in all_cycle_results:
            return all_cycle_results[str(cycle)]
        raise KeyError(f"Cycle {cycle} is missing from `all_cycle_results`.")

    cycles = np.arange(0, MAX_COMPLETED_CYCLE + 1)
    ensemble_mae = np.array([float(get_cycle_result(cycle)["ensemble_mae"]) for cycle in cycles])
    ensemble_spearman = np.array(
        [float(get_cycle_result(cycle)["ensemble_spearman"]) for cycle in cycles]
    )
    dft_count_df = all_al_results[["cycle", "dft_bde"]].copy()
    dft_count_df["cycle"] = pd.to_numeric(dft_count_df["cycle"], errors="coerce")
    dft_count_df["dft_bde"] = pd.to_numeric(dft_count_df["dft_bde"], errors="coerce")
    dft_count_df = dft_count_df.dropna(subset=["cycle", "dft_bde"]).copy()
    dft_count_df["cycle"] = dft_count_df["cycle"].astype(int)
    successful_dft_per_cycle = (
        dft_count_df.loc[dft_count_df["cycle"].between(1, MAX_COMPLETED_CYCLE)]
        .groupby("cycle")
        .size()
        .reindex(range(1, MAX_COMPLETED_CYCLE + 1), fill_value=0)
        .to_numpy()
    )
    cumulative_dft = np.concatenate([[0], np.cumsum(successful_dft_per_cycle)])
    al3_index = 3
    mae_reduction_percent = (ensemble_mae[0] - ensemble_mae[al3_index]) / ensemble_mae[0] * 100
    early_spearman_min = np.min(ensemble_spearman[: al3_index + 1])
    early_spearman_max = np.max(ensemble_spearman[: al3_index + 1])
    performance_summary = pd.DataFrame(
        {
            "AL_cycle": cycles,
            "cumulative_successful_DFT": cumulative_dft,
            "ensemble_MAE": ensemble_mae,
            "ensemble_Spearman": ensemble_spearman,
        }
    )
    print("Held-out performance across AL cycles:")
    display(performance_summary)
    print(f"\nAL0–AL3 MAE reduction: {mae_reduction_percent:.1f}%")
    phase_boundary = (cumulative_dft[3] + cumulative_dft[4]) / 2
    x_padding = max(10, cumulative_dft[-1] * 0.025)
    x_minimum = cumulative_dft[0] - x_padding
    x_maximum = cumulative_dft[-1] + x_padding
    fig, ax = plt.subplots(figsize=(8.09, 5.48), dpi=300)
    ax.axvspan(
        x_minimum, phase_boundary, color=COLOR_PHASE_1_BACKGROUND, alpha=0.75, linewidth=0, zorder=0
    )
    ax.axvspan(
        phase_boundary, x_maximum, color=COLOR_PHASE_2_BACKGROUND, alpha=0.65, linewidth=0, zorder=0
    )
    ax.axvline(phase_boundary, color=COLOR_DIVIDER, linestyle=":", linewidth=1.4, zorder=1)
    ax.plot(cumulative_dft, ensemble_mae, color=COLOR_LINE, linewidth=2.4, zorder=2)
    ax.scatter(
        cumulative_dft[:4],
        ensemble_mae[:4],
        s=95,
        color=COLOR_PHASE_1,
        edgecolor="white",
        linewidth=1.0,
        zorder=3,
    )
    ax.scatter(
        cumulative_dft[4:],
        ensemble_mae[4:],
        s=95,
        color=COLOR_PHASE_2,
        edgecolor="white",
        linewidth=1.0,
        zorder=3,
    )
    label_settings = {
        0: {"offset": (5, 10), "ha": "left", "va": "bottom"},
        1: {"offset": (-4, 10), "ha": "center", "va": "bottom"},
        3: {"offset": (0, -24), "ha": "center", "va": "top"},
        9: {"offset": (0, 10), "ha": "center", "va": "bottom"},
    }
    for cycle, settings in label_settings.items():
        ax.annotate(
            f"AL{cycle}",
            xy=(cumulative_dft[cycle], ensemble_mae[cycle]),
            xytext=settings["offset"],
            textcoords="offset points",
            ha=settings["ha"],
            va=settings["va"],
            color="#333333",
            fontsize=fs,
            annotation_clip=False,
        )
    ax.text(
        0.98,
        0.94,
        f"high BDE rank ordering\n$\\rho$: {early_spearman_min:.3f}–{early_spearman_max:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=fs - 2,
        linespacing=1.15,
        color="#252525",
        zorder=4,
    )
    ax.set_xlim(x_minimum, x_maximum)
    mae_range = ensemble_mae.max() - ensemble_mae.min()
    y_padding_lower = max(0.025, mae_range * 0.14)
    y_padding_upper = max(0.045, mae_range * 0.2)
    ax.set_ylim(ensemble_mae.min() - y_padding_lower, ensemble_mae.max() + y_padding_upper)
    ax.set_xticks(cumulative_dft)
    ax.set_xticklabels([f"{int(value)}" for value in cumulative_dft])
    ax.set_xlabel("Cumulative successful DFT calculations", labelpad=7)
    ax.set_ylabel("Held-out MAE (kcal mol$^{-1}$)", labelpad=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="major", length=4, width=1.0, pad=4)
    phase_handles = [
        Patch(facecolor=COLOR_PHASE_1, edgecolor=COLOR_PHASE_1, alpha=0.45, label="Cycles 1–3"),
        Patch(facecolor=COLOR_PHASE_2, edgecolor=COLOR_PHASE_2, alpha=0.45, label="Cycles 4–9"),
    ]
    metric_handles = [
        Line2D(
            [0],
            [0],
            color=COLOR_LINE,
            linewidth=2.4,
            marker="o",
            markersize=7,
            markerfacecolor="white",
            markeredgecolor=COLOR_LINE,
            markeredgewidth=1.2,
            label="Held-out ensemble MAE",
        )
    ]
    fig.legend(
        handles=phase_handles,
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
        handles=metric_handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.85),
        ncol=1,
        fontsize=fs,
        handlelength=1.8,
        handletextpad=0.45,
        borderaxespad=0,
    )
    fig.subplots_adjust(left=0.15, right=0.985, bottom=0.16, top=0.78)
    for extension in ["png", "pdf", "svg"]:
        output_path = os.path.join(
            OUTPUT_DIR, f"Figure_3E_held_out_MAE_across_AL_cycles.{extension}"
        )
        if extension == "png":
            fig.savefig(output_path, dpi=600, bbox_inches="tight", facecolor="white")
        else:
            fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.show()
    return {"fig": fig, "performance_summary": performance_summary}
