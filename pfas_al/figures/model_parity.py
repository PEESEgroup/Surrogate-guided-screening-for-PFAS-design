"""Model parity (Finetuning_for_PFAS_substitution.ipynb, cell 40)."""


def run(*, BDE_THRESHOLD, FINAL_CYCLE, OUTPUT_DIR, all_cycle_results, bond_results, settings=None):
    settings = {} if settings is None else dict(settings)
    import os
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
    COLOR_GREEN = settings.get("COLOR_GREEN", "#259D78")
    COLOR_GRAY = settings.get("COLOR_GRAY", "#8B929A")
    COLOR_RED = settings.get("COLOR_RED", "#D9544D")
    COLOR_BLACK = settings.get("COLOR_BLACK", "#252525")
    final_results = all_cycle_results[FINAL_CYCLE]
    low_bde_mask = bond_results["bde"] < BDE_THRESHOLD
    regular_bde_mask = ~low_bde_mask
    axis_min = min(bond_results["bde"].min(), bond_results["predicted_bde"].min()) - 2
    axis_max = max(bond_results["bde"].max(), bond_results["predicted_bde"].max()) + 2
    fig, ax = plt.subplots(figsize=(5.2, 4.7), dpi=300)
    ax.scatter(
        bond_results.loc[regular_bde_mask, "bde"],
        bond_results.loc[regular_bde_mask, "predicted_bde"],
        s=28,
        color=COLOR_GRAY,
        alpha=0.5,
        edgecolor="none",
        label=f"DFT BDE $\\geq {BDE_THRESHOLD}\\ \\mathrm{{kcal\\ mol^{{-1}}}}$",
    )
    ax.scatter(
        bond_results.loc[low_bde_mask, "bde"],
        bond_results.loc[low_bde_mask, "predicted_bde"],
        s=40,
        color=COLOR_GREEN,
        alpha=0.95,
        edgecolor="white",
        linewidth=0.45,
        label=f"DFT BDE $< {BDE_THRESHOLD}\\ \\mathrm{{kcal\\ mol^{{-1}}}}$",
    )
    ax.plot(
        [axis_min, axis_max], [axis_min, axis_max], color=COLOR_BLACK, linestyle="--", linewidth=1.2
    )
    ax.axvline(BDE_THRESHOLD, color=COLOR_RED, linestyle=":", linewidth=1.2)
    ax.axhline(BDE_THRESHOLD, color=COLOR_RED, linestyle=":", linewidth=1.2)
    metric_text = f"MAE = {final_results['ensemble_mae']:.2f} kcal mol$^{{-1}}$\nRMSE = {final_results['ensemble_rmse']:.2f} kcal mol$^{{-1}}$\n$R^2$ = {final_results['ensemble_r2']:.2f}\nSpearman $\\rho$ = {final_results['ensemble_spearman']:.2f}"
    ax.text(0.05, 0.95, metric_text, transform=ax.transAxes, ha="left", va="top")
    ax.set_xlim(axis_min, axis_max)
    ax.set_ylim(axis_min, axis_max)
    ax.set_xlabel("DFT C–F BDE, external test set (kcal mol$^{-1}$)")
    ax.set_ylabel("Predicted C–F BDE, cycle-10 ensemble\n(kcal mol$^{-1}$)")
    ax.legend(frameon=False, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    for extension in ["png", "pdf", "svg"]:
        output_path = os.path.join(OUTPUT_DIR, f"Figure_2A_bond_parity.{extension}")
        if extension == "png":
            fig.savefig(output_path, dpi=600, bbox_inches="tight")
        else:
            fig.savefig(output_path, bbox_inches="tight")
    plt.show()
    return {"fig": fig}
