"""Model residuals (Finetuning_for_PFAS_substitution.ipynb, cell 41)."""


def run(*, BDE_THRESHOLD, OUTPUT_DIR, bond_results, settings=None):
    settings = {} if settings is None else dict(settings)
    import os
    import numpy as np
    import pandas as pd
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
    COLOR_BLUE = settings.get("COLOR_BLUE", "#3B6FB6")
    COLOR_GRAY = settings.get("COLOR_GRAY", "#8B929A")
    COLOR_RED = settings.get("COLOR_RED", "#D9544D")
    COLOR_BLACK = settings.get("COLOR_BLACK", "#252525")
    if "residual" not in bond_results.columns:
        bond_results["residual"] = bond_results["bde"] - bond_results["predicted_bde"]
    mean_residual = bond_results["residual"].mean()
    residual_data = bond_results[["predicted_bde", "residual"]].copy()
    residual_data["prediction_bin"] = pd.qcut(
        residual_data["predicted_bde"], q=10, duplicates="drop"
    )
    residual_summary = (
        residual_data.groupby("prediction_bin", observed=True)
        .agg(
            mean_prediction=("predicted_bde", "mean"),
            mean_residual=("residual", "mean"),
            std_residual=("residual", "std"),
            count=("residual", "size"),
        )
        .reset_index()
    )
    residual_summary["sem_residual"] = residual_summary["std_residual"] / np.sqrt(
        residual_summary["count"]
    )
    fig, ax = plt.subplots(figsize=(5.2, 4.7), dpi=300)
    ax.scatter(
        bond_results["predicted_bde"],
        bond_results["residual"],
        s=26,
        color=COLOR_GRAY,
        alpha=0.45,
        edgecolor="none",
    )
    ax.axhline(0, color=COLOR_BLACK, linestyle="--", linewidth=1.2)
    ax.axhline(
        mean_residual,
        color=COLOR_BLUE,
        linestyle=":",
        linewidth=1.4,
        label=f"Mean error = {mean_residual:.2f} $\\mathrm{{kcal\\ mol^{{-1}}}}$",
    )
    ax.axvline(BDE_THRESHOLD, color=COLOR_RED, linestyle=":", linewidth=1.2)
    ax.errorbar(
        residual_summary["mean_prediction"],
        residual_summary["mean_residual"],
        yerr=residual_summary["sem_residual"],
        color=COLOR_RED,
        marker="o",
        markersize=4.8,
        linewidth=1.8,
        capsize=2.5,
        label="Binned mean ± SEM",
    )
    ax.set_xlabel("Predicted C–F BDE, cycle-10 ensemble\n(kcal mol$^{-1}$)")
    ax.set_ylabel("DFT − predicted BDE, external test set\n(kcal mol$^{-1}$)")
    ax.legend(frameon=False, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    for extension in ["png", "pdf", "svg"]:
        output_path = os.path.join(OUTPUT_DIR, f"Figure_2B_residuals.{extension}")
        if extension == "png":
            fig.savefig(output_path, dpi=600, bbox_inches="tight")
        else:
            fig.savefig(output_path, bbox_inches="tight")
    plt.show()
    return {"fig": fig}
