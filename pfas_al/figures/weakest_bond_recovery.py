"""Weakest bond recovery (Finetuning_for_PFAS_substitution.ipynb, cell 43)."""


def run(*, OUTPUT_DIR, bond_results, settings=None):
    settings = {} if settings is None else dict(settings)
    import os
    from math import comb
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    fs = settings.get("fs", 12)
    DFT_TIE_TOL = settings.get("DFT_TIE_TOL", 1e-06)
    PRED_TIE_TOL = settings.get("PRED_TIE_TOL", 1e-06)
    TOP_K = settings.get("TOP_K", [1, 2, 3])
    N_BOOTSTRAPS = settings.get("N_BOOTSTRAPS", 10000)
    BOOTSTRAP_SEED = settings.get("BOOTSTRAP_SEED", 42)
    COLOR_BLUE = settings.get("COLOR_BLUE", "#3B6FB6")
    COLOR_LIGHT_GRAY = settings.get("COLOR_LIGHT_GRAY", "#D8DDE3")
    COLOR_DARK_GRAY = settings.get("COLOR_DARK_GRAY", "#5F666D")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    bootstrap_rng = np.random.default_rng(BOOTSTRAP_SEED)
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
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    required_columns = {"molecule", "bde", "predicted_bde"}
    missing_columns = required_columns.difference(bond_results.columns)
    if missing_columns:
        raise KeyError(f"bond_results is missing required columns: {sorted(missing_columns)}")
    bond_rank_df = bond_results.copy()
    bond_rank_df["bde"] = pd.to_numeric(bond_rank_df["bde"], errors="coerce")
    bond_rank_df["predicted_bde"] = pd.to_numeric(bond_rank_df["predicted_bde"], errors="coerce")
    bond_rank_df = (
        bond_rank_df.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=["molecule", "bde", "predicted_bde"])
        .reset_index(drop=True)
    )
    if bond_rank_df.empty:
        raise ValueError("No valid bond observations were found.")
    if "bond_idx" in bond_rank_df.columns:
        duplicate_bond_rows = bond_rank_df.duplicated(subset=["molecule", "bond_idx"], keep=False)
        if duplicate_bond_rows.any():
            duplicate_examples = (
                bond_rank_df.loc[duplicate_bond_rows, ["molecule", "bond_idx"]]
                .drop_duplicates()
                .head(10)
            )
            raise ValueError(
                f"Duplicate rows were found for the same molecule and bond_idx. Remove duplicated bond records first.\n{duplicate_examples.to_string(index=False)}"
            )
    molecule_groups = list(bond_rank_df.groupby("molecule", sort=False))
    n_evaluated = len(molecule_groups)

    def evaluate_molecule(group, k):
        """
        Recovery@k is successful when at least one bond tied for the
        minimum DFT BDE occurs among the k lowest predicted-BDE bonds.

        Predicted ties at the kth boundary are all included.
        """
        group = group.dropna(subset=["bde", "predicted_bde"]).copy()
        n_bonds = len(group)
        if n_bonds == 0:
            return (np.nan, np.nan)
        dft_bde = group["bde"].to_numpy(dtype=float)
        predicted_bde = group["predicted_bde"].to_numpy(dtype=float)
        minimum_dft_bde = np.min(dft_bde)
        true_weakest = np.isclose(dft_bde, minimum_dft_bde, atol=DFT_TIE_TOL, rtol=0)
        n_true_weakest = int(true_weakest.sum())
        effective_k = min(k, n_bonds)
        kth_predicted_bde = np.partition(predicted_bde, effective_k - 1)[effective_k - 1]
        model_selected = predicted_bde <= kth_predicted_bde + PRED_TIE_TOL
        n_selected = int(model_selected.sum())
        recovered = bool(np.any(true_weakest & model_selected))
        n_nonweakest = n_bonds - n_true_weakest
        if n_selected > n_nonweakest:
            random_probability = 1.0
        else:
            random_probability = 1.0 - comb(n_nonweakest, n_selected) / comb(n_bonds, n_selected)
        return (float(recovered), float(random_probability))

    model_recovery = []
    random_recovery = []
    model_recovery_sd = []
    random_recovery_sd = []
    recovered_counts = []
    for k in TOP_K:
        molecule_results = [evaluate_molecule(group, k) for _, group in molecule_groups]
        model_values = np.asarray([result[0] for result in molecule_results], dtype=float)
        random_values = np.asarray([result[1] for result in molecule_results], dtype=float)
        valid = np.isfinite(model_values) & np.isfinite(random_values)
        model_values_valid = model_values[valid]
        random_values_valid = random_values[valid]
        if len(model_values_valid) == 0:
            raise ValueError(f"No valid molecule-level results for Recovery@{k}.")
        model_mean = 100 * model_values_valid.mean()
        random_mean = 100 * random_values_valid.mean()
        model_recovery.append(model_mean)
        random_recovery.append(random_mean)
        recovered_counts.append(int(model_values_valid.sum()))
        bootstrap_indices = bootstrap_rng.integers(
            low=0, high=len(model_values_valid), size=(N_BOOTSTRAPS, len(model_values_valid))
        )
        model_bootstrap = 100 * model_values_valid[bootstrap_indices].mean(axis=1)
        random_bootstrap = 100 * random_values_valid[bootstrap_indices].mean(axis=1)
        model_recovery_sd.append(model_bootstrap.std(ddof=1))
        random_recovery_sd.append(random_bootstrap.std(ddof=1))
    model_recovery = np.asarray(model_recovery, dtype=float)
    random_recovery = np.asarray(random_recovery, dtype=float)
    model_recovery_sd = np.asarray(model_recovery_sd, dtype=float)
    random_recovery_sd = np.asarray(random_recovery_sd, dtype=float)
    print(f"External-test molecules evaluated: {n_evaluated}")
    print("Tie-aware weakest-bond Recovery@k (mean ± bootstrap SD):")
    for k, recovered_n, model_mean, model_sd, random_mean, random_sd in zip(
        TOP_K,
        recovered_counts,
        model_recovery,
        model_recovery_sd,
        random_recovery,
        random_recovery_sd,
    ):
        print(
            f"Recovery@{k} | Model: {model_mean:.1f} ± {model_sd:.1f}% ({recovered_n}/{n_evaluated}) | Random: {random_mean:.1f} ± {random_sd:.1f}%"
        )
    rank_labels = ["1", "2", "3"]
    rank_positions = np.arange(len(rank_labels))
    bar_width = 0.36
    fig, ax = plt.subplots(figsize=(5.2, 4.7), dpi=300)
    model_bars = ax.bar(
        rank_positions - bar_width / 2,
        model_recovery,
        yerr=model_recovery_sd,
        width=bar_width,
        color=COLOR_BLUE,
        edgecolor="none",
        capsize=4,
        error_kw={"elinewidth": 1.2, "capthick": 1.2, "ecolor": COLOR_DARK_GRAY},
        label="Cycle-10 ensemble",
        zorder=3,
    )
    random_bars = ax.bar(
        rank_positions + bar_width / 2,
        random_recovery,
        yerr=random_recovery_sd,
        width=bar_width,
        color=COLOR_LIGHT_GRAY,
        edgecolor=COLOR_DARK_GRAY,
        linewidth=0.7,
        capsize=4,
        error_kw={"elinewidth": 1.2, "capthick": 1.2, "ecolor": COLOR_DARK_GRAY},
        label="Random selection",
        zorder=3,
    )
    for bars, errors in [(model_bars, model_recovery_sd), (random_bars, random_recovery_sd)]:
        for bar, error in zip(bars, errors):
            value = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + error + 1.5,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=fs,
            )
    ax.set_xticks(rank_positions)
    ax.set_xticklabels(rank_labels)
    ax.set_xlim(-0.5, len(rank_labels) - 0.5)
    upper_limit = max(
        110,
        np.max(
            np.concatenate(
                [model_recovery + model_recovery_sd, random_recovery + random_recovery_sd]
            )
        )
        + 8,
    )
    ax.set_ylim(0, upper_limit)
    ax.set_xlabel("Lowest-predicted-BDE bonds considered")
    ax.set_ylabel("DFT-weakest bond recovered, external test set\n(% of molecules)")
    ax.legend(
        frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, borderaxespad=0
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="major", length=4, width=1)
    fig.tight_layout()
    for extension in ["png", "pdf", "svg"]:
        output_path = os.path.join(OUTPUT_DIR, f"Figure_2C_weakest_bond_recovery.{extension}")
        if extension == "png":
            fig.savefig(output_path, dpi=600, bbox_inches="tight", facecolor="white")
        else:
            fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.show()
    return {
        "fig": fig,
        "model_recovery": model_recovery,
        "random_recovery": random_recovery,
        "model_recovery_sd": model_recovery_sd,
        "random_recovery_sd": random_recovery_sd,
    }
