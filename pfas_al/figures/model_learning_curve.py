"""Model learning curve (Finetuning_for_PFAS_substitution.ipynb, cell 44)."""


def run(*, MAX_CYCLE, N_MODELS, OUTPUT_DIR, all_cycle_results, settings=None):
    settings = {} if settings is None else dict(settings)
    import os
    import numpy as np
    import matplotlib.pyplot as plt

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
    COLOR_LIGHT_BLUE = settings.get("COLOR_LIGHT_BLUE", "#9CC3E6")
    COLOR_BLACK = settings.get("COLOR_BLACK", "#252525")
    cycle_numbers = np.arange(0, MAX_CYCLE + 1)
    member_mae_matrix = np.stack(
        [all_cycle_results[cycle]["member_maes"] for cycle in cycle_numbers], axis=0
    )
    ensemble_maes = np.array([all_cycle_results[cycle]["ensemble_mae"] for cycle in cycle_numbers])
    fig, ax = plt.subplots(figsize=(5.5, 4.7), dpi=300)
    for model_index in range(N_MODELS):
        member_label = "Individual seed models" if model_index == 0 else None
        ax.plot(
            cycle_numbers,
            member_mae_matrix[:, model_index],
            color=COLOR_LIGHT_BLUE,
            alpha=0.75,
            linewidth=1.25,
            marker="o",
            markersize=3.5,
            label=member_label,
            zorder=1,
        )
    ax.plot(
        cycle_numbers,
        ensemble_maes,
        color=COLOR_BLACK,
        linewidth=2.5,
        marker="o",
        markersize=5.5,
        label="Ensemble prediction",
        zorder=3,
    )
    ax.set_xticks(cycle_numbers)
    ax.set_xticklabels([f"AL{int(cycle)}" for cycle in cycle_numbers], fontsize=fs)
    ax.set_xlabel("")
    ax.set_ylabel("External test MAE (kcal mol$^{-1}$)")
    ax.legend(frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    for extension in ["png", "pdf", "svg"]:
        output_path = os.path.join(OUTPUT_DIR, f"Figure_2D_test_MAE_by_cycle.{extension}")
        if extension == "png":
            fig.savefig(output_path, dpi=600, bbox_inches="tight")
        else:
            fig.savefig(output_path, bbox_inches="tight")
    plt.show()
    return {"fig": fig}
