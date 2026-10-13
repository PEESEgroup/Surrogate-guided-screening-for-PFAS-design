"""Pareto (Active_learning_after_1_cycles_(LCB)_for_PFAS_substitution.ipynb, cell 34)."""


def run(*, AL_BASE_DIR, landscape_df, settings=None):
    settings = {} if settings is None else dict(settings)
    from IPython.display import display
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from rdkit import Chem
    from matplotlib.ticker import FormatStrFormatter, MultipleLocator

    fs = settings.get("fs", 16)
    MAX_COMPLETED_CYCLE = settings.get("MAX_COMPLETED_CYCLE", 10)
    EARLY_CYCLE_END = settings.get("EARLY_CYCLE_END", 3)
    LATE_CYCLE_START = settings.get("LATE_CYCLE_START", 4)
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
    NCF_THRESHOLD = settings.get("NCF_THRESHOLD", 4)
    COLOR_EARLY = settings.get("COLOR_EARLY", "#4C97C9")
    COLOR_LATE = settings.get("COLOR_LATE", "#E5A260")
    COLOR_UNCONSTRAINED = settings.get("COLOR_UNCONSTRAINED", COLOR_EARLY)
    COLOR_CONSTRAINED = settings.get("COLOR_CONSTRAINED", COLOR_LATE)
    COLOR_TARGET = settings.get("COLOR_TARGET", "#EAF6F0")
    COLOR_THRESHOLD = settings.get("COLOR_THRESHOLD", "#D9544D")
    OUTPUT_DIR = settings.get("OUTPUT_DIR", os.path.join(AL_BASE_DIR, "figures"))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    EARLY_CYCLE_LABEL = settings.get("EARLY_CYCLE_LABEL", f"AL cycles 1–{EARLY_CYCLE_END}")
    LATE_CYCLE_LABEL = settings.get(
        "LATE_CYCLE_LABEL", f"AL cycles {LATE_CYCLE_START}–{MAX_COMPLETED_CYCLE}"
    )

    def count_nCF(smiles):
        """
        Count perfluorinated carbon atoms.

        A carbon is counted when it:
          1. is bonded to at least one fluorine atom, and
          2. is not bonded to H, Cl, Br, or I.

        This matches the nCF definition used in the AL notebook.
        """
        if not isinstance(smiles, str):
            return np.nan
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return np.nan
        molecule_with_hydrogens = Chem.AddHs(molecule)
        ncf_count = 0
        for atom in molecule_with_hydrogens.GetAtoms():
            if atom.GetSymbol() != "C":
                continue
            neighbor_symbols = [neighbor.GetSymbol() for neighbor in atom.GetNeighbors()]
            has_fluorine = "F" in neighbor_symbols
            has_excluded_neighbor = any(
                (symbol in ("H", "Cl", "Br", "I") for symbol in neighbor_symbols)
            )
            if has_fluorine and (not has_excluded_neighbor):
                ncf_count += 1
        return ncf_count

    required_columns = ["molecule", "cycle", "dft_bde", "log_Ki_plot"]
    missing_columns = [column for column in required_columns if column not in landscape_df.columns]
    if missing_columns:
        raise ValueError(
            f"The following columns are missing from landscape_df: {missing_columns}\nRun the updated Figure 4A cell first."
        )
    pareto_input_df = landscape_df[required_columns].copy()
    for column in ["cycle", "dft_bde", "log_Ki_plot"]:
        pareto_input_df[column] = pd.to_numeric(pareto_input_df[column], errors="coerce")
    pareto_input_df = pareto_input_df.dropna(
        subset=["molecule", "cycle", "dft_bde", "log_Ki_plot"]
    ).copy()
    pareto_input_df["cycle"] = pareto_input_df["cycle"].astype(int)
    pareto_input_df = pareto_input_df[
        pareto_input_df["cycle"].between(1, MAX_COMPLETED_CYCLE)
    ].reset_index(drop=True)
    if pareto_input_df.empty:
        raise ValueError(f"No valid observations were found for AL1–AL{MAX_COMPLETED_CYCLE}.")
    observed_cycles = set(pareto_input_df["cycle"].unique().tolist())
    expected_cycles = set(range(1, MAX_COMPLETED_CYCLE + 1))
    missing_cycles = sorted(expected_cycles - observed_cycles)
    if missing_cycles:
        raise ValueError(
            f"No valid observations were found for completed cycle(s): {missing_cycles}. Check that all results through AL10 were included in landscape_df."
        )
    pareto_input_df["nCF"] = pareto_input_df["molecule"].apply(count_nCF)
    invalid_ncf_count = pareto_input_df["nCF"].isna().sum()
    if invalid_ncf_count:
        print(
            f"Warning: {invalid_ncf_count:,} molecule(s) could not be parsed for nCF calculation and will be excluded."
        )
    pareto_input_df = pareto_input_df.dropna(subset=["nCF"]).copy()
    pareto_input_df["nCF"] = pareto_input_df["nCF"].astype(int)
    target_df = pareto_input_df[
        (pareto_input_df["dft_bde"] < BDE_HIT_THRESHOLD)
        & (pareto_input_df["log_Ki_plot"] > LOGKI_HIT_THRESHOLD)
    ].copy()
    if target_df.empty:
        raise ValueError(
            f"No dual-objective hits were found using:\n  DFT C–F BDE < {BDE_HIT_THRESHOLD:.1f} kcal mol⁻¹\n  calculated log Ki > {LOGKI_HIT_THRESHOLD:.1f}"
        )
    target_df = (
        target_df.sort_values(["dft_bde", "log_Ki_plot"], ascending=[True, False])
        .drop_duplicates(subset="molecule", keep="first")
        .reset_index(drop=True)
    )

    def identify_pareto(dataframe):
        """
        Identify candidates that simultaneously:
          - minimize DFT C–F BDE, and
          - maximize calculated log Ki.

        A candidate is excluded if another candidate is at least as
        favorable for both objectives and strictly more favorable
        for at least one objective.
        """
        dataframe = dataframe.copy().reset_index(drop=True)
        if dataframe.empty:
            return dataframe
        bde_values = dataframe["dft_bde"].to_numpy()
        logki_values = dataframe["log_Ki_plot"].to_numpy()
        is_pareto = np.ones(len(dataframe), dtype=bool)
        for candidate_index in range(len(dataframe)):
            candidate_bde = bde_values[candidate_index]
            candidate_logki = logki_values[candidate_index]
            dominates_candidate = (
                (bde_values <= candidate_bde)
                & (logki_values >= candidate_logki)
                & ((bde_values < candidate_bde) | (logki_values > candidate_logki))
            )
            if np.any(dominates_candidate):
                is_pareto[candidate_index] = False
        pareto_dataframe = dataframe[is_pareto].sort_values("log_Ki_plot").reset_index(drop=True)
        return pareto_dataframe

    unconstrained_input_df = target_df.copy()
    unconstrained_pareto_df = identify_pareto(unconstrained_input_df)
    constrained_input_df = target_df[
        target_df["cycle"].between(LATE_CYCLE_START, MAX_COMPLETED_CYCLE)
        & (target_df["nCF"] > NCF_THRESHOLD)
    ].copy()
    if constrained_input_df.empty:
        raise ValueError(
            f"No AL{LATE_CYCLE_START}–AL{MAX_COMPLETED_CYCLE} dual-objective hits satisfy nCF > {NCF_THRESHOLD}."
        )
    constrained_pareto_df = identify_pareto(constrained_input_df)
    if unconstrained_pareto_df.empty:
        raise ValueError("The unconstrained Pareto front is empty.")
    if constrained_pareto_df.empty:
        raise ValueError("The nCF-constrained Pareto front is empty.")
    unconstrained_pareto_df["candidate_id"] = [
        f"U{index}" for index in range(1, len(unconstrained_pareto_df) + 1)
    ]
    constrained_pareto_df["candidate_id"] = [
        f"P{index}" for index in range(1, len(constrained_pareto_df) + 1)
    ]

    def create_pareto_table(dataframe):
        table = dataframe[
            ["candidate_id", "molecule", "cycle", "nCF", "dft_bde", "log_Ki_plot"]
        ].copy()
        table = table.rename(
            columns={
                "molecule": "SMILES",
                "cycle": "AL_cycle",
                "dft_bde": "DFT_BDE_kcal_mol",
                "log_Ki_plot": "log_Ki",
            }
        )
        return table

    unconstrained_pareto_table = create_pareto_table(unconstrained_pareto_df)
    constrained_pareto_table = create_pareto_table(constrained_pareto_df)
    print(f"Completed cycles: AL1–AL{MAX_COMPLETED_CYCLE}")
    print(f"All unique dual-objective hits: {len(target_df):,}")
    print(f"Unconstrained Pareto-optimal candidates: {len(unconstrained_pareto_df):,}")
    print(
        f"AL{LATE_CYCLE_START}–AL{MAX_COMPLETED_CYCLE} hits with nCF > {NCF_THRESHOLD}: {len(constrained_input_df):,}"
    )
    print(f"nCF-constrained Pareto-optimal candidates: {len(constrained_pareto_df):,}")
    print(f"\nUnconstrained Pareto front (AL1–AL{MAX_COMPLETED_CYCLE}):")
    display(unconstrained_pareto_table)
    print(f"\nAL{LATE_CYCLE_START}–AL{MAX_COMPLETED_CYCLE}, nCF > {NCF_THRESHOLD} Pareto front:")
    display(constrained_pareto_table)
    unconstrained_pareto_table.to_csv(
        os.path.join(OUTPUT_DIR, "Figure_4B_unconstrained_Pareto_candidates.csv"), index=False
    )
    constrained_pareto_table.to_csv(
        os.path.join(OUTPUT_DIR, "Figure_4B_nCF_gt4_Pareto_candidates.csv"), index=False
    )
    constrained_pareto_table.copy()
    early_target_df = target_df[target_df["cycle"].between(1, EARLY_CYCLE_END)].copy()
    late_target_df = target_df[
        target_df["cycle"].between(LATE_CYCLE_START, MAX_COMPLETED_CYCLE)
    ].copy()
    X_MIN = settings.get(
        "X_MIN", min(LOGKI_HIT_THRESHOLD - 0.05, target_df["log_Ki_plot"].min() - 0.08)
    )
    X_MAX = settings.get("X_MAX", target_df["log_Ki_plot"].max() + 0.12)
    Y_MIN = settings.get("Y_MIN", target_df["dft_bde"].min() - 1.0)
    Y_MAX = settings.get("Y_MAX", max(BDE_HIT_THRESHOLD + 0.3, target_df["dft_bde"].max() + 0.3))
    fig, ax = plt.subplots(figsize=(8.4, 7.2), dpi=300)
    ax.fill_between(
        [LOGKI_HIT_THRESHOLD, X_MAX],
        Y_MIN,
        BDE_HIT_THRESHOLD,
        color=COLOR_TARGET,
        alpha=0.8,
        linewidth=0,
        zorder=0,
    )
    ax.axvline(LOGKI_HIT_THRESHOLD, color=COLOR_THRESHOLD, linestyle="--", linewidth=1.3, zorder=1)
    ax.axhline(BDE_HIT_THRESHOLD, color=COLOR_THRESHOLD, linestyle="--", linewidth=1.3, zorder=1)
    ax.scatter(
        early_target_df["log_Ki_plot"],
        early_target_df["dft_bde"],
        s=55,
        facecolor="white",
        edgecolor=COLOR_EARLY,
        linewidth=1.2,
        alpha=0.7,
        label=EARLY_CYCLE_LABEL,
        zorder=2,
    )
    ax.scatter(
        late_target_df["log_Ki_plot"],
        late_target_df["dft_bde"],
        s=55,
        facecolor=COLOR_LATE,
        edgecolor="white",
        linewidth=0.7,
        alpha=0.65,
        label=LATE_CYCLE_LABEL,
        zorder=2,
    )
    if len(unconstrained_pareto_df) > 1:
        ax.plot(
            unconstrained_pareto_df["log_Ki_plot"],
            unconstrained_pareto_df["dft_bde"],
            color=COLOR_UNCONSTRAINED,
            linestyle="--",
            linewidth=1.8,
            zorder=3,
        )
    ax.scatter(
        unconstrained_pareto_df["log_Ki_plot"],
        unconstrained_pareto_df["dft_bde"],
        s=95,
        facecolor="white",
        edgecolor=COLOR_UNCONSTRAINED,
        linewidth=1.7,
        marker="o",
        label="Pareto front: no $n_{\\mathrm{CF}}$ constraint",
        zorder=4,
    )
    if len(constrained_pareto_df) > 1:
        ax.plot(
            constrained_pareto_df["log_Ki_plot"],
            constrained_pareto_df["dft_bde"],
            color=COLOR_CONSTRAINED,
            linestyle="-",
            linewidth=2.0,
            zorder=5,
        )
    ax.scatter(
        constrained_pareto_df["log_Ki_plot"],
        constrained_pareto_df["dft_bde"],
        s=115,
        facecolor=COLOR_CONSTRAINED,
        edgecolor="white",
        linewidth=1.0,
        marker="D",
        label=f"Pareto front: AL{LATE_CYCLE_START}–AL{MAX_COMPLETED_CYCLE}, $n_{{\\mathrm{{CF}}}} \\geq {NCF_THRESHOLD}$",
        zorder=6,
    )
    annotation_offsets = [
        (7, 8),
        (7, -16),
        (7, 8),
        (-28, 8),
        (7, -16),
        (-28, -16),
        (7, 8),
        (-28, 8),
    ]
    MAX_PLOT_LABELS = settings.get("MAX_PLOT_LABELS", 8)
    for index, (_, row) in enumerate(constrained_pareto_df.head(MAX_PLOT_LABELS).iterrows()):
        x_offset, y_offset = annotation_offsets[index % len(annotation_offsets)]
        ax.annotate(
            row["candidate_id"],
            xy=(row["log_Ki_plot"], row["dft_bde"]),
            xytext=(x_offset, y_offset),
            textcoords="offset points",
            ha="left",
            va="bottom",
            color=COLOR_CONSTRAINED,
            fontweight="bold",
            zorder=7,
        )
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_xlabel("$\\log K_i$")
    ax.set_ylabel("DFT C–F BDE (kcal mol$^{-1}$)")
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_locator(MultipleLocator(5.0))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        ncol=2,
        columnspacing=1.0,
        handletextpad=0.45,
        borderaxespad=0,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    for extension in ["png", "pdf", "svg"]:
        output_path = os.path.join(OUTPUT_DIR, f"Figure_4B_two_Pareto_fronts.{extension}")
        save_kwargs = {"bbox_inches": "tight"}
        if extension == "png":
            save_kwargs["dpi"] = 600
        fig.savefig(output_path, **save_kwargs)
    plt.show()
    return {
        "fig": fig,
        "constrained_pareto_table": constrained_pareto_table,
        "unconstrained_pareto_table": unconstrained_pareto_table,
    }
