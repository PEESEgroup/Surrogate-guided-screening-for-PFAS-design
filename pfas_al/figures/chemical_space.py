"""Chemical space (Active_learning_after_1_cycles_(LCB)_for_PFAS_substitution.ipynb, cell 36)."""


def run(*, AL_BASE_DIR, all_al_results, settings=None):
    settings = {} if settings is None else dict(settings)
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from umap import UMAP
    from matplotlib.lines import Line2D

    fs = settings.get("fs", 18)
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
        }
    )
    BDE_HIT_THRESHOLD = settings.get("BDE_HIT_THRESHOLD", 106.5)
    LOGKI_HIT_THRESHOLD = settings.get("LOGKI_HIT_THRESHOLD", -3.0)
    MORGAN_RADIUS = settings.get("MORGAN_RADIUS", 2)
    MORGAN_BITS = settings.get("MORGAN_BITS", 2048)
    UMAP_N_NEIGHBORS = settings.get("UMAP_N_NEIGHBORS", 20)
    UMAP_MIN_DIST = settings.get("UMAP_MIN_DIST", 0.15)
    UMAP_RANDOM_STATE = settings.get("UMAP_RANDOM_STATE", 42)
    COLOR_BACKGROUND = settings.get("COLOR_BACKGROUND", "#BFC5CA")
    COLOR_EARLY = settings.get("COLOR_EARLY", "#4C97C9")
    COLOR_LATE = settings.get("COLOR_LATE", "#E5A260")
    EARLY_PHASE_LABEL = settings.get("EARLY_PHASE_LABEL", f"AL cycles 1–{EARLY_CYCLE_END}")
    LATE_PHASE_LABEL = settings.get(
        "LATE_PHASE_LABEL", f"AL cycles {LATE_CYCLE_START}–{MAX_COMPLETED_CYCLE}"
    )
    OUTPUT_DIR = settings.get("OUTPUT_DIR", os.path.join(AL_BASE_DIR, "figures"))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    required_columns = ["molecule", "cycle", "dft_bde", "log_Ki_plot"]
    missing_columns = [
        column for column in required_columns if column not in all_al_results.columns
    ]
    if missing_columns:
        raise ValueError(
            f"The following columns are missing from all_al_results: {missing_columns}\nRun the Figure 3 data-preparation cell first."
        )
    input_df = all_al_results[required_columns].copy()
    for column in ["cycle", "dft_bde", "log_Ki_plot"]:
        input_df[column] = pd.to_numeric(input_df[column], errors="coerce")
    input_df = input_df.dropna(subset=["molecule", "cycle", "dft_bde", "log_Ki_plot"]).copy()
    input_df["cycle"] = input_df["cycle"].astype(int)
    input_df = input_df[input_df["cycle"].between(1, MAX_COMPLETED_CYCLE)].reset_index(drop=True)
    if input_df.empty:
        raise ValueError(
            f"No valid DFT-evaluated observations were found for AL1–AL{MAX_COMPLETED_CYCLE}."
        )
    observed_cycles = set(input_df["cycle"].unique().tolist())
    expected_cycles = set(range(1, MAX_COMPLETED_CYCLE + 1))
    missing_cycles = sorted(expected_cycles - observed_cycles)
    if missing_cycles:
        raise ValueError(
            f"No valid observations were found for completed cycle(s): {missing_cycles}. Check that all results through AL10 were included in all_al_results."
        )
    molecule_records = []
    invalid_smiles_count = 0
    for _, row in input_df.iterrows():
        smiles = row["molecule"]
        if not isinstance(smiles, str):
            invalid_smiles_count += 1
            continue
        rdkit_molecule = Chem.MolFromSmiles(smiles)
        if rdkit_molecule is None:
            invalid_smiles_count += 1
            continue
        canonical_smiles = Chem.MolToSmiles(rdkit_molecule, canonical=True, isomericSmiles=True)
        molecule_records.append(
            {
                "original_smiles": smiles,
                "canonical_smiles": canonical_smiles,
                "rdkit_molecule": rdkit_molecule,
                "cycle": int(row["cycle"]),
                "dft_bde": float(row["dft_bde"]),
                "log_Ki_plot": float(row["log_Ki_plot"]),
            }
        )
    umap_df = pd.DataFrame(molecule_records)
    if umap_df.empty:
        raise ValueError("RDKit could not parse any molecular SMILES.")
    print(f"Invalid SMILES excluded: {invalid_smiles_count:,}")
    umap_df = umap_df.reset_index(drop=True)
    umap_df["acquisition_phase"] = np.where(
        umap_df["cycle"] <= EARLY_CYCLE_END, EARLY_PHASE_LABEL, LATE_PHASE_LABEL
    )
    umap_df["is_dual_objective_hit"] = (umap_df["dft_bde"] < BDE_HIT_THRESHOLD) & (
        umap_df["log_Ki_plot"] > LOGKI_HIT_THRESHOLD
    )
    early_hit_mask = umap_df["is_dual_objective_hit"] & umap_df["cycle"].between(1, EARLY_CYCLE_END)
    late_hit_mask = umap_df["is_dual_objective_hit"] & umap_df["cycle"].between(
        LATE_CYCLE_START, MAX_COMPLETED_CYCLE
    )
    fingerprint_generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS, fpSize=MORGAN_BITS
    )
    fingerprints = [
        fingerprint_generator.GetFingerprint(molecule) for molecule in umap_df["rdkit_molecule"]
    ]
    n_molecules = len(fingerprints)
    n_early_hits = int(early_hit_mask.sum())
    n_late_hits = int(late_hit_mask.sum())
    n_total_hits = int(umap_df["is_dual_objective_hit"].sum())
    if n_molecules < 3:
        raise ValueError("At least three unique molecules are required to calculate the UMAP.")
    print(f"Completed cycles: AL1–AL{MAX_COMPLETED_CYCLE}")
    print(f"DFT-evaluated molecules: {n_molecules:,}")
    print(f"Dual-objective hits: {n_total_hits:,}")
    print(f"{EARLY_PHASE_LABEL} hits: {n_early_hits:,}")
    print(f"{LATE_PHASE_LABEL} hits: {n_late_hits:,}")
    tanimoto_distance = np.zeros((n_molecules, n_molecules), dtype=np.float32)
    for row_index, fingerprint in enumerate(fingerprints):
        similarities = DataStructs.BulkTanimotoSimilarity(fingerprint, fingerprints)
        tanimoto_distance[row_index, :] = 1.0 - np.asarray(similarities, dtype=np.float32)
    tanimoto_distance = (tanimoto_distance + tanimoto_distance.T) / 2.0
    np.fill_diagonal(tanimoto_distance, 0.0)
    effective_n_neighbors = min(UMAP_N_NEIGHBORS, n_molecules - 1)
    umap_model = UMAP(
        n_components=2,
        n_neighbors=effective_n_neighbors,
        min_dist=UMAP_MIN_DIST,
        metric="precomputed",
        init="random",
        random_state=UMAP_RANDOM_STATE,
    )
    embedding = umap_model.fit_transform(tanimoto_distance)
    umap_df["UMAP_1"] = embedding[:, 0]
    umap_df["UMAP_2"] = embedding[:, 1]
    fig, ax = plt.subplots(figsize=(8, 4), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.scatter(
        umap_df["UMAP_1"],
        umap_df["UMAP_2"],
        s=37,
        facecolor=COLOR_BACKGROUND,
        edgecolor="none",
        alpha=0.72,
        zorder=1,
    )
    ax.scatter(
        umap_df.loc[early_hit_mask, "UMAP_1"],
        umap_df.loc[early_hit_mask, "UMAP_2"],
        s=105,
        facecolor="white",
        edgecolor=COLOR_EARLY,
        linewidth=1.7,
        marker="o",
        alpha=1.0,
        zorder=3,
    )
    ax.scatter(
        umap_df.loc[late_hit_mask, "UMAP_1"],
        umap_df.loc[late_hit_mask, "UMAP_2"],
        s=110,
        facecolor=COLOR_LATE,
        edgecolor="white",
        linewidth=0.9,
        marker="D",
        alpha=1.0,
        zorder=4,
    )
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=COLOR_BACKGROUND,
            markeredgecolor="none",
            markersize=7.5,
            label="All AL-evaluated molecules ",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor=COLOR_EARLY,
            markeredgewidth=1.5,
            markersize=7.5,
            label=f"{EARLY_PHASE_LABEL} hits ",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="none",
            markerfacecolor=COLOR_LATE,
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=7.5,
            label=f"{LATE_PHASE_LABEL} hits ",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.6, 0.985),
        borderaxespad=0,
        handletextpad=0.55,
        fontsize=fs - 3,
    )
    x_min = umap_df["UMAP_1"].min()
    x_max = umap_df["UMAP_1"].max()
    y_min = umap_df["UMAP_2"].min()
    y_max = umap_df["UMAP_2"].max()
    x_range = x_max - x_min
    y_range = y_max - y_min
    if x_range == 0:
        x_range = 1.0
    if y_range == 0:
        y_range = 1.0
    ax.set_xlim(x_min - 0.04 * x_range, x_max + 0.04 * x_range)
    ax.set_ylim(y_min - 0.04 * y_range, y_max + 0.04 * y_range)
    ax.set_axis_off()
    fig.tight_layout(pad=0.15)
    for extension in ["png", "pdf", "svg"]:
        output_path = os.path.join(OUTPUT_DIR, f"Figure_4C_Morgan_Tanimoto_UMAP.{extension}")
        save_kwargs = {"bbox_inches": "tight", "facecolor": "white"}
        if extension == "png":
            save_kwargs["dpi"] = 600
        fig.savefig(output_path, **save_kwargs)
    coordinate_output = os.path.join(OUTPUT_DIR, "Figure_4C_Morgan_Tanimoto_UMAP_coordinates.csv")
    umap_df[
        [
            "original_smiles",
            "canonical_smiles",
            "cycle",
            "acquisition_phase",
            "dft_bde",
            "log_Ki_plot",
            "is_dual_objective_hit",
            "UMAP_1",
            "UMAP_2",
        ]
    ].to_csv(coordinate_output, index=False)
    plt.show()
    print(f"\nFigure 4C coordinates saved to:\n{coordinate_output}")
    return {"fig": fig}
