"""Ncf distribution (Active_learning_after_1_cycles_(LCB)_for_PFAS_substitution.ipynb, cell 37)."""


def run(*, AL_BASE_DIR, landscape_df, settings=None):
    settings = {} if settings is None else dict(settings)
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from scipy.stats import gaussian_kde
    from rdkit import Chem
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    fs = settings.get("fs", 16)
    MAX_COMPLETED_CYCLE = settings.get("MAX_COMPLETED_CYCLE", 10)
    EARLY_CYCLE_END = settings.get("EARLY_CYCLE_END", 3)
    LATE_CYCLE_START = settings.get("LATE_CYCLE_START", 4)
    BDE_HIT_THRESHOLD = settings.get("BDE_HIT_THRESHOLD", 106.5)
    LOGKI_HIT_THRESHOLD = settings.get("LOGKI_HIT_THRESHOLD", -3.0)
    NCF_THRESHOLD = settings.get("NCF_THRESHOLD", 4)
    KDE_BANDWIDTH = settings.get("KDE_BANDWIDTH", 0.55)
    COLOR_BACKGROUND = settings.get("COLOR_BACKGROUND", "#B8C0C7")
    COLOR_BACKGROUND_EDGE = settings.get("COLOR_BACKGROUND_EDGE", "#8F999F")
    COLOR_EARLY = settings.get("COLOR_EARLY", "#4C97C9")
    COLOR_LATE = settings.get("COLOR_LATE", "#E5A260")
    COLOR_HIT_OUTLINE = settings.get("COLOR_HIT_OUTLINE", "#252525")
    COLOR_ELIGIBLE_REGION = settings.get("COLOR_ELIGIBLE_REGION", "#EAF6F0")
    COLOR_THRESHOLD = settings.get("COLOR_THRESHOLD", "#259D78")
    EARLY_PHASE_LABEL = settings.get("EARLY_PHASE_LABEL", f"AL cycles 1–{EARLY_CYCLE_END}")
    LATE_PHASE_LABEL = settings.get(
        "LATE_PHASE_LABEL", f"AL cycles {LATE_CYCLE_START}–{MAX_COMPLETED_CYCLE}"
    )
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
    OUTPUT_DIR = settings.get("OUTPUT_DIR", os.path.join(AL_BASE_DIR, "figures"))
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    def count_nCF(smiles):
        """
        Count perfluorinated carbon atoms.

        A carbon is counted when it:
          1. is bonded to at least one fluorine atom, and
          2. is bonded to no H, Cl, Br, or I atoms.

        This includes CF, CF2, and CF3 environments.
        """
        if not isinstance(smiles, str):
            return np.nan
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return np.nan
        molecule = Chem.AddHs(molecule)
        count = 0
        for atom in molecule.GetAtoms():
            if atom.GetSymbol() != "C":
                continue
            neighbor_symbols = [neighbor.GetSymbol() for neighbor in atom.GetNeighbors()]
            has_fluorine = "F" in neighbor_symbols
            has_disallowed_neighbor = any(
                (symbol in ("H", "Cl", "Br", "I") for symbol in neighbor_symbols)
            )
            if has_fluorine and (not has_disallowed_neighbor):
                count += 1
        return count

    required_columns = ["molecule", "cycle", "dft_bde", "log_Ki_plot"]
    missing_columns = [column for column in required_columns if column not in landscape_df.columns]
    if missing_columns:
        raise ValueError(
            f"landscape_df is missing the following columns: {missing_columns}\nRun the updated Figure 4A cell first."
        )
    evaluated_df = landscape_df[required_columns].copy()
    for column in ["cycle", "dft_bde", "log_Ki_plot"]:
        evaluated_df[column] = pd.to_numeric(evaluated_df[column], errors="coerce")
    evaluated_df = evaluated_df.dropna(
        subset=["molecule", "cycle", "dft_bde", "log_Ki_plot"]
    ).copy()
    evaluated_df["cycle"] = evaluated_df["cycle"].astype(int)
    evaluated_df = evaluated_df[evaluated_df["cycle"].between(1, MAX_COMPLETED_CYCLE)].reset_index(
        drop=True
    )
    if evaluated_df.empty:
        raise ValueError(f"No valid DFT evaluations were found for AL1–AL{MAX_COMPLETED_CYCLE}.")
    observed_cycles = set(evaluated_df["cycle"].unique().tolist())
    expected_cycles = set(range(1, MAX_COMPLETED_CYCLE + 1))
    missing_cycles = sorted(expected_cycles - observed_cycles)
    if missing_cycles:
        raise ValueError(
            f"No valid observations were found for completed cycle(s): {missing_cycles}. Check that the AL10 results were included in landscape_df."
        )
    evaluated_df["is_dual_objective_hit"] = (evaluated_df["dft_bde"] < BDE_HIT_THRESHOLD) & (
        evaluated_df["log_Ki_plot"] > LOGKI_HIT_THRESHOLD
    )
    first_evaluation_df = evaluated_df.sort_values("cycle", kind="stable").copy()
    first_hit_df = (
        evaluated_df[evaluated_df["is_dual_objective_hit"]]
        .sort_values("cycle", kind="stable")
        .drop_duplicates(subset="molecule", keep="first")[["molecule", "cycle"]]
        .rename(columns={"cycle": "hit_cycle"})
    )
    plot_df = first_evaluation_df.merge(first_hit_df, on="molecule", how="left")
    plot_df["is_dual_objective_hit"] = plot_df["hit_cycle"].notna()
    plot_df["nCF"] = plot_df["molecule"].apply(count_nCF)
    invalid_ncf_count = int(plot_df["nCF"].isna().sum())
    if invalid_ncf_count > 0:
        print(
            f"Warning: {invalid_ncf_count:,} evaluated molecule(s) could not be assigned an nCF value."
        )
    plot_df = plot_df.dropna(subset=["nCF"]).copy()
    plot_df["nCF"] = plot_df["nCF"].astype(int)
    nonhit_df = plot_df[~plot_df["is_dual_objective_hit"]].copy()
    hit_df = plot_df[plot_df["is_dual_objective_hit"]].copy()
    early_hit_df = hit_df[hit_df["hit_cycle"].between(1, EARLY_CYCLE_END)].copy()
    late_hit_df = hit_df[hit_df["hit_cycle"].between(LATE_CYCLE_START, MAX_COMPLETED_CYCLE)].copy()
    number_nonhits = len(nonhit_df)
    number_hits = len(hit_df)
    number_early_hits = len(early_hit_df)
    number_late_hits = len(late_hit_df)
    if number_hits == 0:
        raise ValueError("No unique dual-objective hits were found.")
    if number_nonhits < 2:
        raise ValueError("At least two non-hit molecules are required for the KDE.")
    if number_early_hits < 2:
        raise ValueError(f"At least two {EARLY_PHASE_LABEL} hits are required for the KDE.")
    if number_late_hits < 2:
        raise ValueError(f"At least two {LATE_PHASE_LABEL} hits are required for the KDE.")
    nonhit_values = nonhit_df["nCF"].to_numpy(dtype=float)
    early_hit_values = early_hit_df["nCF"].to_numpy(dtype=float)
    late_hit_values = late_hit_df["nCF"].to_numpy(dtype=float)

    def fit_fixed_bandwidth_kde(values, bandwidth, population_name):
        """
        Fit a Gaussian KDE using a fixed absolute bandwidth
        measured in nCF units.
        """
        values = np.asarray(values, dtype=float)
        if len(values) < 2:
            raise ValueError(f"{population_name}: at least two observations are required for KDE.")
        sample_standard_deviation = np.std(values, ddof=1)
        if not np.isfinite(sample_standard_deviation) or sample_standard_deviation == 0:
            raise ValueError(
                f"{population_name}: all nCF values are identical, so a Gaussian KDE cannot be fitted."
            )
        bandwidth_factor = bandwidth / sample_standard_deviation
        return gaussian_kde(values, bw_method=bandwidth_factor)

    nonhit_kde = fit_fixed_bandwidth_kde(nonhit_values, KDE_BANDWIDTH, "Non-hits")
    early_hit_kde = fit_fixed_bandwidth_kde(early_hit_values, KDE_BANDWIDTH, EARLY_PHASE_LABEL)
    late_hit_kde = fit_fixed_bandwidth_kde(late_hit_values, KDE_BANDWIDTH, LATE_PHASE_LABEL)
    minimum_ncf = int(plot_df["nCF"].min())
    maximum_ncf = int(plot_df["nCF"].max())
    y_minimum = max(0, minimum_ncf - 1)
    y_maximum = maximum_ncf + 1
    ncf_grid = np.linspace(y_minimum, y_maximum, 800)
    nonhit_density = nonhit_kde(ncf_grid)
    early_weight = number_early_hits / number_hits
    late_weight = number_late_hits / number_hits
    early_hit_component = early_weight * early_hit_kde(ncf_grid)
    late_hit_component = late_weight * late_hit_kde(ncf_grid)
    combined_hit_density = early_hit_component + late_hit_component
    maximum_density = max(float(nonhit_density.max()), float(combined_hit_density.max()))
    if not np.isfinite(maximum_density) or maximum_density <= 0:
        raise ValueError("The KDE densities could not be normalized.")
    nonhit_density = nonhit_density / maximum_density
    early_hit_component = early_hit_component / maximum_density
    late_hit_component = late_hit_component / maximum_density
    combined_hit_density = combined_hit_density / maximum_density
    late_hit_upper_boundary = early_hit_component + late_hit_component
    fig, ax = plt.subplots(figsize=(7.2, 7.2), dpi=300)
    ax.axhspan(
        NCF_THRESHOLD - 0.5,
        y_maximum,
        color=COLOR_ELIGIBLE_REGION,
        alpha=0.7,
        linewidth=0,
        zorder=0,
    )
    ax.axhline(NCF_THRESHOLD - 0.5, color=COLOR_THRESHOLD, linestyle="--", linewidth=1.5, zorder=2)
    ax.fill_betweenx(
        ncf_grid, 0, nonhit_density, color=COLOR_BACKGROUND, alpha=0.42, linewidth=0, zorder=1
    )
    ax.plot(nonhit_density, ncf_grid, color=COLOR_BACKGROUND_EDGE, linewidth=2.2, zorder=3)
    ax.fill_betweenx(
        ncf_grid, 0, early_hit_component, color=COLOR_EARLY, alpha=0.72, linewidth=0, zorder=4
    )
    ax.fill_betweenx(
        ncf_grid,
        early_hit_component,
        late_hit_upper_boundary,
        color=COLOR_LATE,
        alpha=0.72,
        linewidth=0,
        zorder=5,
    )
    ax.plot(
        early_hit_component,
        ncf_grid,
        color=COLOR_HIT_OUTLINE,
        linewidth=1.8,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=8,
    )
    ax.plot(
        combined_hit_density,
        ncf_grid,
        color=COLOR_HIT_OUTLINE,
        linewidth=3.0,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=9,
    )
    ax.text(
        0.97,
        NCF_THRESHOLD + 0.05,
        "$n_{\\mathrm{CF}} \\geq 4$",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="top",
        fontsize=fs,
        color=COLOR_THRESHOLD,
    )
    ax.set_xlim(0, 1.1)
    ax.set_ylim(y_maximum, y_minimum)
    ax.set_yticks(np.arange(minimum_ncf, maximum_ncf + 1, 2))
    ax.set_ylabel("Perfluorinated-carbon count ($n_{\\mathrm{CF}}$)")
    ax.set_xlabel("Relative density")
    ax.set_xticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(COLOR_HIT_OUTLINE)
    ax.spines["left"].set_linewidth(1.0)
    ax.grid(axis="y", color="#D9DDE1", linewidth=0.7, alpha=0.55, zorder=0)
    ax.set_axisbelow(True)
    legend_handles = [
        Patch(
            facecolor=COLOR_BACKGROUND,
            edgecolor=COLOR_BACKGROUND_EDGE,
            linewidth=1.0,
            alpha=0.42,
            label="Non-hits",
        ),
        Line2D([0], [0], color=COLOR_HIT_OUTLINE, linewidth=3.0, label="Dual-objective hits"),
        Patch(
            facecolor=COLOR_EARLY,
            edgecolor=COLOR_HIT_OUTLINE,
            linewidth=1.2,
            alpha=0.72,
            label=f"{EARLY_PHASE_LABEL} ",
        ),
        Patch(
            facecolor=COLOR_LATE,
            edgecolor=COLOR_HIT_OUTLINE,
            linewidth=1.2,
            alpha=0.72,
            label=f"{LATE_PHASE_LABEL} ",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.03, 0.58),
        ncol=1,
        borderaxespad=0,
        labelspacing=1.15,
        handlelength=1.8,
        handletextpad=0.7,
    )
    fig.subplots_adjust(top=0.97, left=0.15, right=0.67, bottom=0.1)
    for extension in ["png", "pdf", "svg"]:
        output_path = os.path.join(
            OUTPUT_DIR, f"Figure_4D_vertical_phase_decomposed_nCF_KDE.{extension}"
        )
        save_kwargs = {"bbox_inches": "tight"}
        if extension == "png":
            save_kwargs["dpi"] = 600
        fig.savefig(output_path, **save_kwargs)
    data_output_path = os.path.join(
        OUTPUT_DIR, "Figure_4D_vertical_phase_decomposed_nCF_KDE_data.csv"
    )
    plot_df[["molecule", "cycle", "hit_cycle", "nCF", "is_dual_objective_hit"]].to_csv(
        data_output_path, index=False
    )
    plt.show()
    print(f"Completed cycles: AL1–AL{MAX_COMPLETED_CYCLE}")
    print(f"DFT-evaluated molecules: {len(plot_df):,}")
    print(f"Evaluated non-hits: {number_nonhits:,}")
    print(f"Dual-objective hits: {number_hits:,}")
    print(f"{EARLY_PHASE_LABEL} hits: {number_early_hits:,}")
    print(f"{LATE_PHASE_LABEL} hits: {number_late_hits:,}")
    print(f"KDE bandwidth: {KDE_BANDWIDTH:.2f} nCF units")
    print(f"\nFigure 4D data saved to:\n{data_output_path}")
    return {"fig": fig}
