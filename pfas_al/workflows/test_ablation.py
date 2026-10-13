"""Test ablation (Finetuning_for_PFAS_substitution.ipynb, cell 26)."""


def run(*, test_df, settings=None):
    settings = {} if settings is None else dict(settings)
    from pfas_al.data import BDEFragmentDataset
    from pfas_al.models import BDEFragmentModel
    import gc
    import os
    import numpy as np
    import pandas as pd
    import torch
    import matplotlib.pyplot as plt
    from scipy import stats
    from sklearn.metrics import roc_auc_score
    from torch_geometric.loader import DataLoader
    from tqdm.auto import tqdm
    from pfas_al.paths import ProjectPaths

    paths = settings.get("paths", ProjectPaths())
    AL_BASE_DIR = settings.get("AL_BASE_DIR", paths.root)
    OUTPUT_DIR = settings.get(
        "OUTPUT_DIR", os.path.join(AL_BASE_DIR, "ablation_studies", "test_set_kappa_ablation")
    )
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    N_MODELS = settings.get("N_MODELS", 5)
    MAX_CYCLE = settings.get("MAX_CYCLE", 10)
    BDE_THRESHOLD = settings.get("BDE_THRESHOLD", 106.5)
    KAPPAS = settings.get("KAPPAS", [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    KAPPA_USED = settings.get("KAPPA_USED", 2.0)
    BATCH_SIZE = settings.get("BATCH_SIZE", 32)
    N_BOOT = settings.get("N_BOOT", 2000)
    BOOT_SEED = settings.get("BOOT_SEED", 42)
    MIN_POSITIVES_FOR_AUC = settings.get("MIN_POSITIVES_FOR_AUC", 10)
    RHO_AXIS_PAD = settings.get("RHO_AXIS_PAD", 0.06)
    fs = settings.get("fs", 14)
    FIGSIZE = settings.get("FIGSIZE", (6, 4.2))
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
    COLOR_BLUE = settings.get("COLOR_BLUE", "#3B6FB6")
    COLOR_RED = settings.get("COLOR_RED", "#D9544D")
    COLOR_GRAY = settings.get("COLOR_GRAY", "#8B929A")
    COLOR_GREEN = settings.get("COLOR_GREEN", "#259D78")
    COLOR_BLACK = settings.get("COLOR_BLACK", "#252525")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def legend_above(ax, handles=None, ncol=2):
        kwargs = dict(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=ncol,
            frameon=False,
            borderaxespad=0,
            handletextpad=0.5,
            columnspacing=1.4,
            labelspacing=0.4,
        )
        return ax.legend(handles=handles, **kwargs) if handles else ax.legend(**kwargs)

    def save(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(OUTPUT_DIR, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
        print("saved", name)
        plt.show()

    missing_columns = {"molecule", "fragment1", "fragment2", "bde"} - set(test_df.columns)
    if missing_columns:
        raise ValueError(f"test_df is missing columns: {missing_columns}")
    test_eval_df = test_df.reset_index(drop=True).copy()
    y_true = test_eval_df["bde"].to_numpy(dtype=float)
    test_loader_eval = DataLoader(
        BDEFragmentDataset(test_eval_df), batch_size=BATCH_SIZE, shuffle=False
    )
    print(f"Test bond records : {len(test_eval_df):,}")
    print(f"Test molecules    : {test_eval_df['molecule'].nunique():,}")
    print(f"DFT BDE range     : {y_true.min():.2f}-{y_true.max():.2f} kcal/mol")

    def get_checkpoint_path(cycle, model_number):
        """Cycle 0 is the pretrained ensemble; cycle k is the model saved after AL cycle k."""
        return str(paths.checkpoint(cycle, model_number))

    missing_checkpoints = [
        get_checkpoint_path(c, m)
        for c in range(MAX_CYCLE + 1)
        for m in range(1, N_MODELS + 1)
        if not os.path.exists(get_checkpoint_path(c, m))
    ]
    if missing_checkpoints:
        raise FileNotFoundError(
            f"{len(missing_checkpoints)} checkpoints not found, first few:\n  "
            + "\n  ".join(missing_checkpoints[:5])
        )

    @torch.no_grad()
    def predict_single_model(checkpoint_path):
        model_eval = BDEFragmentModel().to(device)
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model_eval.load_state_dict(state_dict)
        model_eval.eval()
        predictions = []
        for parent, fragment1, fragment2, _ in test_loader_eval:
            predictions.append(
                model_eval(parent.to(device), fragment1.to(device), fragment2.to(device))
                .detach()
                .cpu()
                .numpy()
            )
        predictions = np.concatenate(predictions)
        del model_eval, state_dict
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        return predictions

    molecule_tables = {}
    for cycle in tqdm(range(MAX_CYCLE + 1), desc="cycles"):
        members = np.stack(
            [predict_single_model(get_checkpoint_path(cycle, m)) for m in range(1, N_MODELS + 1)],
            axis=0,
        )
        bonds = test_eval_df.copy()
        bonds["mu"] = members.mean(axis=0)
        bonds["sigma"] = members.std(axis=0, ddof=1)
        selected = (
            bonds.sort_values(["molecule", "mu"])
            .groupby("molecule", as_index=False)
            .first()[["molecule", "mu", "sigma", "bde"]]
            .rename(columns={"bde": "dft_bde_of_selected_bond"})
        )
        true_min = (
            bonds.groupby("molecule", as_index=False)["bde"]
            .min()
            .rename(columns={"bde": "true_min_bde"})
        )
        table = selected.merge(true_min, on="molecule", how="inner")
        table["cycle"] = cycle
        table["is_low_bde"] = table["true_min_bde"] < BDE_THRESHOLD
        molecule_tables[cycle] = table
    molecules_all = pd.concat(molecule_tables.values(), ignore_index=True)
    molecules_all.to_csv(
        os.path.join(OUTPUT_DIR, "T0_molecule_predictions_per_cycle.csv"), index=False
    )
    n_molecules = molecule_tables[0]["molecule"].nunique()
    n_low = int(molecule_tables[0]["is_low_bde"].sum())
    print(f"\nMolecules: {n_molecules}; with true min BDE < {BDE_THRESHOLD}: {n_low}")
    if n_low < 10:
        print(
            f"NOTE: only {n_low} low-BDE molecules. AUC is unstable at this count (it saturates at 1.000) and is omitted from the figures; it is kept in the tables for completeness. Rank correlation and top-k recovery are the primary metrics."
        )
    TOP_K = settings.get("TOP_K", max(5, int(round(0.1 * n_molecules))))

    def score_table(table, kappa):
        """Rank molecules by mu - kappa*sigma (ascending) against true minimum DFT BDE."""
        score = table["mu"] - kappa * table["sigma"]
        ranked = table.assign(score=score).sort_values("score")
        true_lowest = set(table.nsmallest(TOP_K, "true_min_bde")["molecule"])
        head = ranked.head(TOP_K)
        row = {
            "spearman_rho": stats.spearmanr(score, table["true_min_bde"]).statistic,
            "pearson_r": stats.pearsonr(score, table["true_min_bde"]).statistic,
            f"lowest{TOP_K}_recovered_in_top{TOP_K}": len(true_lowest & set(head["molecule"])),
            f"median_true_min_bde_top{TOP_K}": head["true_min_bde"].median(),
            f"low_bde_molecules_in_top{TOP_K}": int(head["is_low_bde"].sum()),
        }
        row["auc_low_bde"] = (
            roc_auc_score(table["is_low_bde"], -score)
            if table["is_low_bde"].nunique() > 1
            else np.nan
        )
        return row

    rows = []
    for cycle, table in molecule_tables.items():
        for kappa in KAPPAS:
            rows.append({"cycle": cycle, "kappa": kappa, **score_table(table, kappa)})
    T1 = settings.get("T1", pd.DataFrame(rows))
    T1.to_csv(os.path.join(OUTPUT_DIR, "T1_ranking_by_cycle_and_kappa.csv"), index=False)
    T2 = settings.get(
        "T2",
        T1.groupby("kappa")
        .agg(
            mean_spearman_rho=("spearman_rho", "mean"),
            sd_spearman_rho=("spearman_rho", "std"),
            mean_auc_low_bde=("auc_low_bde", "mean"),
            mean_low_bde_in_top=(f"low_bde_molecules_in_top{TOP_K}", "mean"),
            n_cycles=("cycle", "size"),
        )
        .reset_index(),
    )
    mu_rho = T1[T1["kappa"] == 0].set_index("cycle")["spearman_rho"]
    gaps = []
    for kappa in KAPPAS:
        k_rho = T1[T1["kappa"] == kappa].set_index("cycle")["spearman_rho"]
        delta = mu_rho - k_rho
        entry = {
            "kappa": kappa,
            "mean_delta_rho_mu_minus_lcb": delta.mean(),
            "sd_delta_rho": delta.std(ddof=1),
            "cycles_favouring_mu": int((delta > 0).sum()),
            "n_cycles": len(delta),
        }
        if kappa > 0:
            wilcoxon = stats.wilcoxon(delta, alternative="greater")
            entry["wilcoxon_p_mu_better"] = wilcoxon.pvalue
        gaps.append(entry)
    T3 = settings.get("T3", pd.DataFrame(gaps))
    T2.to_csv(os.path.join(OUTPUT_DIR, "T2_mean_over_cycles.csv"), index=False)
    T3.to_csv(os.path.join(OUTPUT_DIR, "T3_mu_vs_lcb_gap.csv"), index=False)
    rng = np.random.default_rng(BOOT_SEED)
    final = molecule_tables[MAX_CYCLE].reset_index(drop=True)
    boot = {kappa: [] for kappa in KAPPAS}
    for _ in range(N_BOOT):
        sample = final.iloc[rng.integers(0, len(final), len(final))]
        base = stats.spearmanr(sample["mu"], sample["true_min_bde"]).statistic
        for kappa in KAPPAS:
            boot[kappa].append(
                base
                - stats.spearmanr(
                    sample["mu"] - kappa * sample["sigma"], sample["true_min_bde"]
                ).statistic
            )
    T4 = settings.get(
        "T4",
        pd.DataFrame(
            [
                {
                    "kappa": kappa,
                    "delta_rho_mu_minus_lcb": np.mean(boot[kappa]),
                    "ci_low": np.percentile(boot[kappa], 2.5),
                    "ci_high": np.percentile(boot[kappa], 97.5),
                    "fraction_resamples_favouring_mu": float(np.mean(np.array(boot[kappa]) > 0)),
                }
                for kappa in KAPPAS
            ]
        ),
    )
    T4.to_csv(os.path.join(OUTPUT_DIR, f"T4_bootstrap_AL{MAX_CYCLE}.csv"), index=False)
    for name, table in (
        ("T1 (per cycle and kappa)", T1),
        ("T2 (mean over cycles)", T2),
        ("T3 (mu minus LCB gap)", T3),
        (f"T4 (bootstrap, AL{MAX_CYCLE})", T4),
    ):
        print(f"\n{name}")
        print(table.round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.errorbar(
        T2["kappa"],
        T2["mean_spearman_rho"],
        yerr=T2["sd_spearman_rho"],
        fmt="o-",
        color=COLOR_BLUE,
        ms=5,
        lw=1.5,
        capsize=4,
        label="Spearman $\\rho$ (mean $\\pm$ SD over cycles)",
    )
    if n_low >= MIN_POSITIVES_FOR_AUC and T2["mean_auc_low_bde"].notna().any():
        ax.plot(
            T2["kappa"],
            T2["mean_auc_low_bde"],
            "s--",
            color=COLOR_RED,
            ms=5,
            lw=1.4,
            label=f"AUC, true min BDE < {BDE_THRESHOLD:g}",
        )
    ax.axvline(KAPPA_USED, color=COLOR_BLACK, ls=":", lw=1.0)
    ax.set_xlabel("$\\kappa$ in LCB = $\\mu - \\kappa\\sigma$")
    ax.set_ylabel("Spearman $\\rho$ vs external test C-F BDE")
    legend_above(ax, ncol=1)
    save(fig, "test_set_ranking_vs_kappa")
    fig, ax = plt.subplots(figsize=FIGSIZE)
    cycles = sorted(molecule_tables)
    ax.plot(
        cycles,
        T1[T1["kappa"] == 0]["spearman_rho"],
        "o-",
        color=COLOR_BLUE,
        ms=5,
        lw=1.5,
        label="$\\mu$ ($\\kappa$ = 0)",
    )
    ax.plot(
        cycles,
        T1[T1["kappa"] == KAPPA_USED]["spearman_rho"],
        "s--",
        color=COLOR_RED,
        ms=5,
        lw=1.5,
        label=f"LCB, $\\kappa$ = {KAPPA_USED:g}",
    )
    ax.set_xticks(cycles)
    ax.set_xticklabels([f"AL{c}" for c in cycles])
    ax.set_xlabel("Ensemble used")
    ax.set_ylabel("Spearman $\\rho$ vs external test C-F BDE")
    plotted = pd.concat(
        [T1[T1["kappa"] == 0]["spearman_rho"], T1[T1["kappa"] == KAPPA_USED]["spearman_rho"]]
    )
    centre = plotted.mean()
    half = max(RHO_AXIS_PAD, (plotted.max() - plotted.min()) * 1.4 / 2)
    ax.set_ylim(max(0.0, centre - half), min(1.0, centre + half))
    ax.text(
        0.03,
        0.04,
        f"$\\Delta\\rho$ = {plotted.iloc[: len(cycles)].mean() - plotted.iloc[len(cycles) :].mean():.3f} (mean over cycles)",
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=fs,
    )
    legend_above(ax, ncol=2)
    save(fig, "test_set_rho_per_cycle")
    fig, ax = plt.subplots(figsize=FIGSIZE)
    final_errors = (final["mu"] - final["true_min_bde"]).abs()
    rho_sigma, p_sigma = stats.spearmanr(final["sigma"], final_errors)
    ax.scatter(
        final.loc[~final["is_low_bde"], "sigma"],
        final_errors[~final["is_low_bde"]],
        s=22,
        color=COLOR_GRAY,
        alpha=0.6,
        linewidths=0,
        label=f"C-F BDE $\\geq$ {BDE_THRESHOLD:g} kcal mol$^{{-1}}$",
    )
    ax.scatter(
        final.loc[final["is_low_bde"], "sigma"],
        final_errors[final["is_low_bde"]],
        s=30,
        color=COLOR_GREEN,
        alpha=0.9,
        edgecolor="white",
        linewidths=0.4,
        label=f"C-F BDE < {BDE_THRESHOLD:g} kcal mol$^{{-1}}$",
    )
    ax.set_xlabel("Ensemble $\\sigma$ (kcal mol$^{-1}$)")
    ax.set_ylabel("$|\\mu -$ external test C-F BDE$|$ (kcal mol$^{-1}$)")
    ax.text(
        0.03,
        0.97,
        f"Spearman $\\rho$ = {rho_sigma:.3f} (p = {p_sigma:.3f})\nn = {len(final)}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=fs,
    )
    ax.set_ylim(top=final_errors.max() * 1.45)
    legend_above(ax, ncol=1)
    save(fig, f"test_set_sigma_vs_error_AL{MAX_CYCLE}")
    print(f"\nSaved to: {OUTPUT_DIR}")
    print(
        "This test set was fixed before the campaign and never selected by LCB, so the comparison between kappa values does not depend on kappa = 2 having been used during acquisition."
    )
    print(
        "\nThe sigma-error correlation measured here supersedes the same correlation measured on the acquired molecules: acquisition keeps low mu - 2*sigma, which restricts the range of sigma among the molecules evaluated and drives that correlation towards zero regardless of the true relationship."
    )
    return {"T1": T1, "T2": T2, "T3": T3, "T4": T4}
