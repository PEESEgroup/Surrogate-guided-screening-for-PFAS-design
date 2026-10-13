"""Hit discovery plot (Active_learning_after_1_cycles_(LCB)_for_PFAS_substitution.ipynb, cell 29)."""


def run(
    *,
    COLOR_BAR,
    COLOR_DIVIDER,
    COLOR_LINE,
    COLOR_PHASE_1,
    COLOR_PHASE_2,
    MAX_COMPLETED_CYCLE,
    OUTPUT_DIR,
    cycle_summary,
    settings=None,
):
    settings = {} if settings is None else dict(settings)
    import os
    import matplotlib.pyplot as plt

    fs = settings.get("fs", 16)
    fig, ax = plt.subplots(figsize=(7, 5.48), dpi=300)
    cycles = cycle_summary["cycle"].to_numpy()
    hits_per_cycle = cycle_summary["hits"].to_numpy()
    cumulative_hits = cycle_summary["cumulative_hits"].to_numpy()
    ax.axvspan(0.5, 3.5, color=COLOR_PHASE_1, alpha=0.55, linewidth=0, zorder=0)
    ax.axvspan(
        3.5, MAX_COMPLETED_CYCLE + 0.5, color=COLOR_PHASE_2, alpha=0.45, linewidth=0, zorder=0
    )
    ax.axvline(3.5, color=COLOR_DIVIDER, linestyle=":", linewidth=1.2, zorder=1)
    bars = ax.bar(
        cycles,
        hits_per_cycle,
        width=0.62,
        color=COLOR_BAR,
        edgecolor="none",
        label="Hits per cycle",
        zorder=2,
    )
    (cumulative_line,) = ax.plot(
        cycles,
        cumulative_hits,
        color=COLOR_LINE,
        linewidth=2.4,
        marker="s",
        markersize=6,
        markeredgecolor="white",
        markeredgewidth=0.7,
        label="Cumulative hits",
        zorder=3,
    )
    for bar, value in zip(bars, hits_per_cycle):
        if value > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.45,
                f"{int(value)}",
                ha="center",
                va="bottom",
                color=COLOR_BAR,
                fontsize=fs,
            )
    final_cycle = cycles[-1]
    final_cumulative_hits = cumulative_hits[-1]
    ax.text(
        final_cycle + 0.12,
        final_cumulative_hits,
        f"{int(final_cumulative_hits)}",
        color=COLOR_LINE,
        ha="left",
        va="center",
        fontsize=fs,
        fontweight="bold",
    )
    maximum_y = max(cumulative_hits.max(), hits_per_cycle.max())
    ax.set_ylim(0, maximum_y * 1.25)
    ax.set_xlim(0.5, MAX_COMPLETED_CYCLE + 0.5)
    ax.text(
        2.0,
        0.97,
        "BDE-focused\nacquisition",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        color="black",
        fontsize=fs,
        linespacing=1.0,
    )
    ax.text(
        (4 + MAX_COMPLETED_CYCLE) / 2,
        0.97,
        "Pre-acquisition\n$\\log K_i$-constrained",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        color="black",
        fontsize=fs,
        linespacing=1.0,
    )
    ax.set_xticks(cycles)
    ax.set_xticklabels([f"AL{int(cycle)}" for cycle in cycles], fontsize=fs)
    ax.set_xlabel("")
    ax.set_ylabel("Number of dual-objective hits", fontsize=fs)
    ax.tick_params(axis="both", labelsize=fs)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    legend_handles = [cumulative_line, bars]
    legend_labels = ["Cumulative hits", "Hits per cycle"]
    ax.legend(
        handles=legend_handles,
        labels=legend_labels,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=fs,
        columnspacing=1.4,
        handletextpad=0.5,
        borderaxespad=0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    for extension in ["png", "pdf", "svg"]:
        output_path = os.path.join(OUTPUT_DIR, f"Figure_3A_hit_discovery_cycles_1_to_9.{extension}")
        if extension == "png":
            fig.savefig(output_path, dpi=600, bbox_inches="tight")
        else:
            fig.savefig(output_path, bbox_inches="tight")
    plt.show()
    return {"fig": fig}
