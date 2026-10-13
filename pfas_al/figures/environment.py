"""Environment (Active_learning_after_1_cycles_(LCB)_for_PFAS_substitution.ipynb, cells 38, 39)."""


def run(*, OUTPUT_DIR, all_al_results, settings=None):
    settings = {} if settings is None else dict(settings)
    FIGURE6_LABELS = settings.get(
        "FIGURE6_LABELS",
        {
            "contiguous_pf": "Contiguous PF-C count",
            "cleavage_f_count": "CF$_x$",
            "total_ncf": "$n_{\\mathrm{CF}}$",
            "oxygen_within_2": "O",
            "pi_system_1_bond_away": "$\\pi$",
            "aromatic_atom_within_2": "Ar",
            "carbonyl_within_2": "C=O",
        },
    )
    FIGURE6_COLORS = settings.get(
        "FIGURE6_COLORS",
        {
            "contiguous_pf": "#2A9D8F",
            "cleavage_f_count": "#6BAED6",
            "total_ncf": "#7CB342",
            "oxygen_within_2": "#56B4E9",
            "pi_system_1_bond_away": "#E69F00",
            "aromatic_atom_within_2": "#D55E00",
            "carbonyl_within_2": "#CC79A7",
        },
    )
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from IPython.display import display
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from scipy.stats import fisher_exact
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    fs = settings.get("fs", 11)
    MAX_COMPLETED_CYCLE = settings.get("MAX_COMPLETED_CYCLE", 10)
    BDE_CUTOFF = settings.get("BDE_CUTOFF", 106.5)
    LOG_KI_CUTOFF = settings.get("LOG_KI_CUTOFF", -3.0)
    COLOR_ABSENT = settings.get("COLOR_ABSENT", "#F1F3F5")
    COLOR_NONHIT = settings.get("COLOR_NONHIT", "#B7C0C8")
    COLOR_CONNECTOR = settings.get("COLOR_CONNECTOR", "#C8CDD2")
    COLOR_GRID = settings.get("COLOR_GRID", "#E1E5E8")
    COLOR_TEXT = settings.get("COLOR_TEXT", "#252525")
    COLOR_THRESHOLD = settings.get("COLOR_THRESHOLD", "#E45756")
    COLOR_COUNT = settings.get("COLOR_COUNT", "#2A9D8F")
    COLOR_COUNT_STEM = settings.get("COLOR_COUNT_STEM", "#A7D8CF")
    CF_COLORS = settings.get("CF_COLORS", {1: "#C6DBEF", 2: "#6BAED6", 3: "#2171B5"})
    BINARY_FEATURES = settings.get(
        "BINARY_FEATURES",
        ["oxygen_within_2", "pi_system_1_bond_away", "aromatic_atom_within_2", "carbonyl_within_2"],
    )
    FEATURE_LABELS = settings.get(
        "FEATURE_LABELS", {feature: FIGURE6_LABELS[feature] for feature in BINARY_FEATURES}
    )
    FEATURE_COLORS = settings.get(
        "FEATURE_COLORS", {feature: FIGURE6_COLORS[feature] for feature in BINARY_FEATURES}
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
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    def resolve_column(dataframe, possible_names, description):
        for column in possible_names:
            if column in dataframe.columns:
                return column
        raise KeyError(f"Could not find the {description} column. Tried: {possible_names}")

    SMILES_COLUMN = settings.get(
        "SMILES_COLUMN",
        resolve_column(all_al_results, ["molecule", "SMILES", "smiles"], "parent SMILES"),
    )
    FRAGMENT_COLUMN = settings.get(
        "FRAGMENT_COLUMN",
        resolve_column(
            all_al_results,
            ["fragment_c", "carbon_fragment", "fragment_C"],
            "carbon-radical fragment",
        ),
    )
    CYCLE_COLUMN = settings.get(
        "CYCLE_COLUMN",
        resolve_column(all_al_results, ["cycle", "AL_cycle", "al_cycle"], "AL cycle"),
    )
    BDE_COLUMN = settings.get(
        "BDE_COLUMN",
        resolve_column(all_al_results, ["dft_bde", "DFT_BDE_kcal_mol", "bde"], "DFT C-F BDE"),
    )
    LOG_KI_COLUMN = settings.get(
        "LOG_KI_COLUMN",
        resolve_column(
            all_al_results, ["log_Ki_plot", "log_Ki", "calculated_log_Ki"], "calculated log Ki"
        ),
    )
    evaluated_df = all_al_results.copy()
    for column in [CYCLE_COLUMN, BDE_COLUMN, LOG_KI_COLUMN]:
        evaluated_df[column] = pd.to_numeric(evaluated_df[column], errors="coerce")
    evaluated_df = evaluated_df.dropna(
        subset=[SMILES_COLUMN, FRAGMENT_COLUMN, CYCLE_COLUMN, BDE_COLUMN, LOG_KI_COLUMN]
    ).copy()
    evaluated_df[CYCLE_COLUMN] = evaluated_df[CYCLE_COLUMN].astype(int)
    evaluated_df = evaluated_df[
        evaluated_df[CYCLE_COLUMN].between(1, MAX_COMPLETED_CYCLE)
    ].reset_index(drop=True)
    if evaluated_df.empty:
        raise ValueError(
            f"No valid evaluated observations were found for AL1–AL{MAX_COMPLETED_CYCLE}."
        )
    observed_cycles = set(evaluated_df[CYCLE_COLUMN].unique().tolist())
    expected_cycles = set(range(1, MAX_COMPLETED_CYCLE + 1))
    missing_cycles = sorted(expected_cycles - observed_cycles)
    if missing_cycles:
        raise ValueError(
            f"No valid observations were found for completed cycle(s): {missing_cycles}. Check that the AL10 results were included in all_al_results."
        )
    cycle_summary = (
        evaluated_df.groupby(CYCLE_COLUMN)
        .agg(evaluated_rows=(SMILES_COLUMN, "size"), unique_molecules=(SMILES_COLUMN, "nunique"))
        .reindex(range(1, MAX_COMPLETED_CYCLE + 1), fill_value=0)
    )
    cycle_summary.index.name = "AL cycle"
    print(f"Figure 6A input includes AL1–AL{MAX_COMPLETED_CYCLE}.")
    display(cycle_summary)
    evaluated_df = evaluated_df.reset_index(drop=True)
    evaluated_df["is_dual_hit"] = (evaluated_df[BDE_COLUMN] < BDE_CUTOFF) & (
        evaluated_df[LOG_KI_COLUMN] > LOG_KI_CUTOFF
    )
    n_evaluated = len(evaluated_df)
    n_hits_initial = int(evaluated_df["is_dual_hit"].sum())
    n_nonhits_initial = n_evaluated - n_hits_initial
    print(f"{n_evaluated:,} DFT-evaluated molecules")
    print(f"{n_hits_initial:,} dual-objective hits")
    print(f"{n_nonhits_initial:,} evaluated non-hits")
    if n_hits_initial == 0:
        raise ValueError(
            f"No dual-objective hits were found after including AL1–AL{MAX_COMPLETED_CYCLE}."
        )
    if n_nonhits_initial == 0:
        raise ValueError("No evaluated non-hits were available for comparison.")

    def identify_radical_carbon(fragment_smiles):
        molecule = Chem.MolFromSmiles(fragment_smiles)
        if molecule is None:
            raise ValueError(f"Could not parse fragment_c: {fragment_smiles}")
        radical_carbons = [
            atom.GetIdx()
            for atom in molecule.GetAtoms()
            if atom.GetSymbol() == "C" and atom.GetNumRadicalElectrons() > 0
        ]
        if len(radical_carbons) != 1:
            raise ValueError(
                f"Expected exactly one carbon radical in fragment_c, but found {len(radical_carbons)} for {fragment_smiles}"
            )
        return (molecule, radical_carbons[0])

    def atom_is_in_pi_system(atom):
        if atom.GetIsAromatic():
            return True
        return any(
            (
                bond.GetBondType()
                in {Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC}
                for bond in atom.GetBonds()
            )
        )

    def atom_is_perfluorinated_carbon(atom):
        """
        Carbon bonded to at least one F and to no H, Cl, Br or I.
        """
        if atom.GetSymbol() != "C":
            return False
        neighbor_symbols = [neighbor.GetSymbol() for neighbor in atom.GetNeighbors()]
        fluorine_count = neighbor_symbols.count("F")
        has_hydrogen = atom.GetTotalNumHs(includeNeighbors=True) > 0
        has_other_halogen = any((symbol in {"Cl", "Br", "I"} for symbol in neighbor_symbols))
        return fluorine_count >= 1 and (not has_hydrogen) and (not has_other_halogen)

    def perfluorinated_carbon_type(atom):
        if not atom_is_perfluorinated_carbon(atom):
            return None
        fluorine_count = sum((neighbor.GetSymbol() == "F" for neighbor in atom.GetNeighbors()))
        if fluorine_count not in {1, 2, 3}:
            raise ValueError(f"Unexpected perfluorinated-carbon state: CF{fluorine_count}")
        return fluorine_count

    def atom_is_carbonyl_carbon(atom):
        if atom.GetSymbol() != "C":
            return False
        return any(
            (
                bond.GetBondType() == Chem.BondType.DOUBLE
                and bond.GetOtherAtom(atom).GetSymbol() == "O"
                for bond in atom.GetBonds()
            )
        )

    def any_atom_within_distance(
        molecule, distance_matrix, radical_index, maximum_distance, predicate
    ):
        for atom in molecule.GetAtoms():
            atom_index = atom.GetIdx()
            if atom_index == radical_index:
                continue
            if distance_matrix[radical_index, atom_index] <= maximum_distance and predicate(atom):
                return True
        return False

    def get_contiguous_pf_neighbors(molecule, radical_index):
        """
        Find every continuously connected perfluorinated carbon
        extending from all directly adjacent PF-C neighbors of the
        minimum-BDE cleavage carbon.

        Both sides of the cleavage carbon are therefore considered.
        The cleavage carbon itself is excluded.
        """
        radical_atom = molecule.GetAtomWithIdx(radical_index)
        direct_pf_indices = [
            neighbor.GetIdx()
            for neighbor in radical_atom.GetNeighbors()
            if atom_is_perfluorinated_carbon(neighbor)
        ]
        visited = set()
        stack = list(direct_pf_indices)
        while stack:
            atom_index = stack.pop()
            if atom_index in visited:
                continue
            atom = molecule.GetAtomWithIdx(atom_index)
            if not atom_is_perfluorinated_carbon(atom):
                continue
            visited.add(atom_index)
            for neighbor in atom.GetNeighbors():
                neighbor_index = neighbor.GetIdx()
                if neighbor_index == radical_index:
                    continue
                if neighbor_index in visited:
                    continue
                if atom_is_perfluorinated_carbon(neighbor):
                    stack.append(neighbor_index)
        contiguous_pf_types = sorted(
            [
                perfluorinated_carbon_type(molecule.GetAtomWithIdx(atom_index))
                for atom_index in visited
            ]
        )
        return {
            "direct_pf_count": len(direct_pf_indices),
            "contiguous_pf_indices": tuple(sorted(visited)),
            "contiguous_pf_types": tuple(contiguous_pf_types),
            "contiguous_pf_neighbor_count": len(visited),
            "contiguous_cf_count": contiguous_pf_types.count(1),
            "contiguous_cf2_count": contiguous_pf_types.count(2),
            "contiguous_cf3_count": contiguous_pf_types.count(3),
        }

    def extract_environment(fragment_smiles):
        molecule, radical_index = identify_radical_carbon(fragment_smiles)
        radical_atom = molecule.GetAtomWithIdx(radical_index)
        radical_neighbors = list(radical_atom.GetNeighbors())
        distance_matrix = Chem.GetDistanceMatrix(molecule)
        remaining_f_neighbors = sum((neighbor.GetSymbol() == "F" for neighbor in radical_neighbors))
        cleavage_f_count = remaining_f_neighbors + 1
        if cleavage_f_count not in {1, 2, 3}:
            raise ValueError(
                f"Reconstructed cleavage-carbon state was CF{cleavage_f_count} for {fragment_smiles}"
            )
        pf_environment = get_contiguous_pf_neighbors(molecule, radical_index)
        direct_pi_neighbors = [
            neighbor for neighbor in radical_neighbors if atom_is_in_pi_system(neighbor)
        ]
        return {
            "cleavage_f_count": cleavage_f_count,
            "direct_adjacent_pf_count": pf_environment["direct_pf_count"],
            "contiguous_pf_neighbor_count": pf_environment["contiguous_pf_neighbor_count"],
            "contiguous_pf_types": pf_environment["contiguous_pf_types"],
            "contiguous_cf_count": pf_environment["contiguous_cf_count"],
            "contiguous_cf2_count": pf_environment["contiguous_cf2_count"],
            "contiguous_cf3_count": pf_environment["contiguous_cf3_count"],
            "oxygen_within_2": any_atom_within_distance(
                molecule, distance_matrix, radical_index, 2, lambda atom: atom.GetSymbol() == "O"
            ),
            "pi_system_1_bond_away": len(direct_pi_neighbors) > 0,
            "aromatic_atom_within_2": any_atom_within_distance(
                molecule, distance_matrix, radical_index, 2, lambda atom: atom.GetIsAromatic()
            ),
            "carbonyl_within_2": any_atom_within_distance(
                molecule, distance_matrix, radical_index, 2, atom_is_carbonyl_carbon
            ),
            "radical_atom_index": radical_index,
        }

    environment_records = []
    extraction_errors = []
    for row_index, row in evaluated_df.iterrows():
        try:
            feature_record = extract_environment(row[FRAGMENT_COLUMN])
            feature_record.update(
                {
                    "molecule": row[SMILES_COLUMN],
                    "fragment_c": row[FRAGMENT_COLUMN],
                    "cycle": int(row[CYCLE_COLUMN]),
                    "dft_bde": float(row[BDE_COLUMN]),
                    "log_Ki": float(row[LOG_KI_COLUMN]),
                    "is_dual_hit": bool(row["is_dual_hit"]),
                }
            )
            environment_records.append(feature_record)
        except Exception as error:
            extraction_errors.append(
                {
                    "row_index": row_index,
                    "molecule": row[SMILES_COLUMN],
                    "fragment_c": row[FRAGMENT_COLUMN],
                    "error": str(error),
                }
            )
    if extraction_errors:
        extraction_error_df = pd.DataFrame(extraction_errors)
        extraction_error_path = os.path.join(
            OUTPUT_DIR, "Figure_6A_environment_extraction_errors.csv"
        )
        extraction_error_df.to_csv(extraction_error_path, index=False)
        raise ValueError(
            f"Feature extraction failed for {len(extraction_error_df)} molecule(s). Review {extraction_error_path}"
        )
    environment_all_df = pd.DataFrame(environment_records)
    if environment_all_df.empty:
        raise ValueError("No molecular environments were extracted.")
    subtype_count_sum = (
        environment_all_df[["contiguous_cf_count", "contiguous_cf2_count", "contiguous_cf3_count"]]
        .sum(axis=1)
        .astype(int)
    )
    if not np.array_equal(
        subtype_count_sum.to_numpy(),
        environment_all_df["contiguous_pf_neighbor_count"].astype(int).to_numpy(),
    ):
        raise ValueError("CF, CF2 and CF3 counts do not sum to the contiguous PF-C neighbor count.")
    if not (
        environment_all_df["contiguous_pf_neighbor_count"]
        >= environment_all_df["direct_adjacent_pf_count"]
    ).all():
        raise ValueError(
            "A contiguous PF-C count was smaller than its directly adjacent starting set."
        )
    print("\nContiguous PF-C neighbor counts:")
    display(
        pd.crosstab(
            environment_all_df["contiguous_pf_neighbor_count"],
            environment_all_df["is_dual_hit"],
            margins=True,
        ).rename(columns={False: "Non-hit", True: "Dual-objective hit"})
    )
    hit_mask = environment_all_df["is_dual_hit"].astype(bool)
    nonhit_mask = ~hit_mask
    n_hits = int(hit_mask.sum())
    n_nonhits = int(nonhit_mask.sum())
    if n_hits == 0 or n_nonhits == 0:
        raise ValueError(
            "Both dual-objective hits and evaluated non-hits are required for the prevalence comparison."
        )
    feature_audit_records = []
    for feature in BINARY_FEATURES:
        hit_positive = int(environment_all_df.loc[hit_mask, feature].sum())
        nonhit_positive = int(environment_all_df.loc[nonhit_mask, feature].sum())
        hit_negative = n_hits - hit_positive
        nonhit_negative = n_nonhits - nonhit_positive
        hit_prevalence = 100 * hit_positive / n_hits
        nonhit_prevalence = 100 * nonhit_positive / n_nonhits
        prevalence_difference = hit_prevalence - nonhit_prevalence
        odds_ratio, p_value = fisher_exact(
            [[hit_positive, hit_negative], [nonhit_positive, nonhit_negative]],
            alternative="two-sided",
        )
        feature_audit_records.append(
            {
                "feature": feature,
                "feature_label": FEATURE_LABELS[feature],
                "hit_positive": hit_positive,
                "hit_total": n_hits,
                "hit_prevalence_percent": hit_prevalence,
                "nonhit_positive": nonhit_positive,
                "nonhit_total": n_nonhits,
                "nonhit_prevalence_percent": nonhit_prevalence,
                "prevalence_difference_pp": prevalence_difference,
                "odds_ratio": odds_ratio,
                "fisher_p_value": p_value,
            }
        )
    feature_audit_df = pd.DataFrame(feature_audit_records)
    display(feature_audit_df.round(3))
    hit_environment_df = (
        environment_all_df.loc[environment_all_df["is_dual_hit"]]
        .sort_values("dft_bde", ascending=True)
        .reset_index(drop=True)
    )
    nonhit_environment_df = environment_all_df.loc[~environment_all_df["is_dual_hit"]].reset_index(
        drop=True
    )
    n_hits = len(hit_environment_df)
    n_nonhits = len(nonhit_environment_df)
    n_hit_columns = n_hits
    hit_bdes = hit_environment_df["dft_bde"].astype(float).to_numpy()
    cleavage_f_counts = hit_environment_df["cleavage_f_count"].astype(int).to_numpy()
    contiguous_pf_counts = hit_environment_df["contiguous_pf_neighbor_count"].astype(int).to_numpy()
    binary_matrix = hit_environment_df[BINARY_FEATURES].astype(int).to_numpy().T
    row_labels = [FIGURE6_LABELS["cleavage_f_count"]] + [
        FIGURE6_LABELS[feature] for feature in BINARY_FEATURES
    ]
    n_rows = len(row_labels)
    audit_lookup = feature_audit_df.set_index("feature")
    bde_min = float(hit_bdes.min())
    maximum_pf_count = int(max(1, environment_all_df["contiguous_pf_neighbor_count"].max()))
    count_tick_step = max(1, int(np.ceil(maximum_pf_count / 4)))
    fig = plt.figure(figsize=(8.09, 6.75), dpi=300)
    grid = fig.add_gridspec(
        nrows=3,
        ncols=2,
        height_ratios=[0.34, 0.34, 1.0],
        width_ratios=[5.25, 1.75],
        hspace=0.34,
        wspace=0.1,
    )
    bde_axis = fig.add_subplot(grid[0, 0])
    count_axis = fig.add_subplot(grid[1, 0], sharex=bde_axis)
    blank_axis = fig.add_subplot(grid[0:2, 1])
    oncoprint_axis = fig.add_subplot(grid[2, 0])
    prevalence_axis = fig.add_subplot(grid[2, 1], sharey=oncoprint_axis)
    blank_axis.axis("off")
    bde_positions = np.arange(n_hit_columns)
    bde_axis.plot(bde_positions, hit_bdes, color=COLOR_TEXT, linewidth=1.6, zorder=2)
    bde_axis.scatter(
        bde_positions,
        hit_bdes,
        s=22,
        facecolor="white",
        edgecolor=COLOR_TEXT,
        linewidth=0.9,
        zorder=3,
    )
    bde_axis.axhline(BDE_CUTOFF, color=COLOR_THRESHOLD, linestyle="--", linewidth=1.2, zorder=1)
    bde_axis.text(
        n_hit_columns - 0.7,
        BDE_CUTOFF + 0.15,
        f"{BDE_CUTOFF:.1f} kcal mol$^{{-1}}$",
        ha="right",
        va="bottom",
        color=COLOR_THRESHOLD,
        fontsize=fs,
    )
    bde_axis.set_xlim(-0.5, n_hit_columns - 0.5)
    bde_axis.set_ylim(np.floor(bde_min) - 0.5, BDE_CUTOFF + 0.8)
    bde_tick_start = 5 * np.ceil(bde_min / 5)
    bde_axis.set_yticks(np.arange(bde_tick_start, BDE_CUTOFF, 5))
    bde_axis.set_xticks([])
    bde_axis.text(
        0.0,
        1.05,
        "DFT C-F BDE (kcal mol$^{-1}$)",
        transform=bde_axis.transAxes,
        ha="left",
        va="bottom",
        color=COLOR_TEXT,
        fontsize=fs,
    )
    bde_axis.grid(axis="y", color=COLOR_GRID, linewidth=0.7, zorder=0)
    bde_axis.tick_params(axis="y", pad=4)
    bde_axis.tick_params(axis="x", bottom=False)
    bde_axis.spines["top"].set_visible(False)
    bde_axis.spines["right"].set_visible(False)
    bde_axis.spines["bottom"].set_visible(False)
    count_axis.vlines(
        bde_positions, 0, contiguous_pf_counts, color=COLOR_COUNT_STEM, linewidth=1.3, zorder=1
    )
    count_axis.scatter(
        bde_positions,
        contiguous_pf_counts,
        s=24,
        color=COLOR_COUNT,
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
    )
    count_axis.set_xlim(-0.5, n_hit_columns - 0.5)
    count_axis.set_ylim(-0.5, maximum_pf_count + 1)
    count_axis.set_yticks(np.arange(0, maximum_pf_count + 1, count_tick_step))
    count_axis.set_xticks([])
    count_axis.text(
        0.0,
        1.05,
        FIGURE6_LABELS["contiguous_pf"],
        transform=count_axis.transAxes,
        ha="left",
        va="bottom",
        color=COLOR_TEXT,
        fontsize=fs,
    )
    count_axis.grid(axis="y", color=COLOR_GRID, linewidth=0.7, zorder=0)
    count_axis.tick_params(axis="y", pad=4)
    count_axis.tick_params(axis="x", bottom=False)
    count_axis.spines["top"].set_visible(False)
    count_axis.spines["right"].set_visible(False)
    count_axis.spines["bottom"].set_visible(False)
    oncoprint_axis.imshow(
        np.zeros((n_rows, n_hit_columns)),
        aspect="auto",
        interpolation="none",
        cmap=ListedColormap([COLOR_ABSENT]),
        vmin=0,
        vmax=1,
        zorder=0,
    )
    for column_index, fluorine_count in enumerate(cleavage_f_counts):
        oncoprint_axis.add_patch(
            plt.Rectangle(
                (column_index - 0.5, -0.5),
                1.0,
                1.0,
                facecolor=CF_COLORS[fluorine_count],
                edgecolor="white",
                linewidth=0.45,
                zorder=3,
            )
        )
    for matrix_row, feature in enumerate(BINARY_FEATURES):
        oncoprint_row = matrix_row + 1
        feature_color = FEATURE_COLORS[feature]
        for column_index in range(n_hit_columns):
            if binary_matrix[matrix_row, column_index] == 1:
                oncoprint_axis.add_patch(
                    plt.Rectangle(
                        (column_index - 0.5, oncoprint_row - 0.5),
                        1.0,
                        1.0,
                        facecolor=feature_color,
                        edgecolor="white",
                        linewidth=0.45,
                        zorder=3,
                    )
                )
    oncoprint_axis.set_xlim(-0.5, n_hit_columns - 0.5)
    oncoprint_axis.set_ylim(n_rows - 0.5, -0.5)
    oncoprint_axis.set_yticks(np.arange(n_rows))
    oncoprint_axis.set_yticklabels(row_labels, fontsize=fs)
    oncoprint_axis.set_xticks([])
    oncoprint_axis.set_xlabel("Dual-objective hits", fontsize=fs, labelpad=7)
    oncoprint_axis.set_xticks(np.arange(-0.5, n_hit_columns, 1), minor=True)
    oncoprint_axis.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    oncoprint_axis.grid(which="minor", color="white", linewidth=0.4)
    oncoprint_axis.tick_params(which="minor", bottom=False, left=False)
    for spine in oncoprint_axis.spines.values():
        spine.set_visible(False)
    GROUP_Y_OFFSETS = settings.get("GROUP_Y_OFFSETS", {"nonhit": -0.16, "hit": 0.16})

    def category_percentages(dataframe, column, categories):
        values = dataframe[column].to_numpy()
        if len(values) == 0:
            return {category: 0.0 for category in categories}
        return {category: 100 * np.mean(values == category) for category in categories}

    def draw_stacked_distribution(axis, row_number, group_name, percentages, categories, colors):
        left_position = 0.0
        y_position = row_number + GROUP_Y_OFFSETS[group_name]
        for category in categories:
            percentage = percentages[category]
            axis.barh(
                y_position,
                percentage,
                left=left_position,
                height=0.22,
                color=colors[category],
                edgecolor="white",
                linewidth=0.45,
                zorder=3,
            )
            left_position += percentage

    def draw_group_marker(axis, x_position, y_position, group_name):
        if group_name == "nonhit":
            axis.scatter(
                x_position,
                y_position,
                s=30,
                color=COLOR_NONHIT,
                marker="o",
                edgecolor="white",
                linewidth=0.5,
                clip_on=False,
                zorder=5,
            )
        else:
            axis.scatter(
                x_position,
                y_position,
                s=38,
                facecolor=COLOR_TEXT,
                marker="D",
                edgecolor="white",
                linewidth=0.5,
                clip_on=False,
                zorder=5,
            )

    cf_categories = [1, 2, 3]
    hit_cf_percentages = category_percentages(hit_environment_df, "cleavage_f_count", cf_categories)
    nonhit_cf_percentages = category_percentages(
        nonhit_environment_df, "cleavage_f_count", cf_categories
    )
    draw_stacked_distribution(
        prevalence_axis, 0, "nonhit", nonhit_cf_percentages, cf_categories, CF_COLORS
    )
    draw_stacked_distribution(
        prevalence_axis, 0, "hit", hit_cf_percentages, cf_categories, CF_COLORS
    )
    draw_group_marker(prevalence_axis, -4, -0.16, "nonhit")
    draw_group_marker(prevalence_axis, -4, 0.16, "hit")
    for row_number, feature in enumerate(BINARY_FEATURES, start=1):
        nonhit_prevalence = float(audit_lookup.loc[feature, "nonhit_prevalence_percent"])
        hit_prevalence = float(audit_lookup.loc[feature, "hit_prevalence_percent"])
        prevalence_difference = hit_prevalence - nonhit_prevalence
        prevalence_axis.plot(
            [nonhit_prevalence, hit_prevalence],
            [row_number, row_number],
            color=COLOR_CONNECTOR,
            linewidth=1.3,
            solid_capstyle="round",
            zorder=1,
        )
        prevalence_axis.scatter(
            nonhit_prevalence,
            row_number,
            s=35,
            color=COLOR_NONHIT,
            marker="o",
            edgecolor="white",
            linewidth=0.55,
            zorder=3,
        )
        feature_color = FEATURE_COLORS[feature]
        prevalence_axis.scatter(
            hit_prevalence,
            row_number,
            s=20,
            color=feature_color,
            marker="D",
            edgecolor="white",
            linewidth=0.55,
            zorder=4,
        )
        prevalence_axis.text(
            106,
            row_number,
            f"{prevalence_difference:+.0f}",
            ha="left",
            va="center",
            color=feature_color,
            fontweight="bold",
            fontsize=fs,
        )
    prevalence_axis.set_xlim(-8, 126)
    prevalence_axis.set_ylim(n_rows - 0.5, -0.5)
    prevalence_axis.set_xticks([0, 25, 50, 75, 100])
    prevalence_axis.set_xlabel("Feature prevalence (%)", fontsize=fs, labelpad=7)
    prevalence_axis.tick_params(axis="y", left=False, labelleft=False)
    prevalence_axis.grid(axis="x", color=COLOR_GRID, linewidth=0.7, zorder=0)
    for row_boundary in np.arange(0.5, n_rows, 1):
        prevalence_axis.axhline(row_boundary, color=COLOR_GRID, linewidth=0.7, zorder=0)
    prevalence_axis.text(
        1.01,
        1.025,
        "$\\Delta$Prevalence",
        transform=prevalence_axis.transAxes,
        ha="center",
        va="bottom",
        color=COLOR_TEXT,
        fontsize=fs,
    )
    prevalence_axis.spines["top"].set_visible(False)
    prevalence_axis.spines["right"].set_visible(False)
    prevalence_axis.spines["left"].set_visible(False)
    feature_present_handle = Patch(facecolor="#6C757D", edgecolor="none", label="Feature present")
    nonhit_handle = Line2D(
        [0],
        [0],
        marker="o",
        linestyle="none",
        markerfacecolor=COLOR_NONHIT,
        markeredgecolor="white",
        markeredgewidth=0.5,
        markersize=7,
        label="Non-hits",
    )
    hit_handle = Line2D(
        [0],
        [0],
        marker="D",
        linestyle="none",
        markerfacecolor="white",
        markeredgecolor=COLOR_TEXT,
        markeredgewidth=1.0,
        markersize=7,
        label="Dual-objective hits",
    )
    cf_handle = Patch(facecolor=CF_COLORS[1], edgecolor="none", label="CF")
    cf2_handle = Patch(facecolor=CF_COLORS[2], edgecolor="none", label="CF$_2$")
    cf3_handle = Patch(facecolor=CF_COLORS[3], edgecolor="none", label="CF$_3$")
    fig.legend(
        handles=[
            feature_present_handle,
            cf_handle,
            nonhit_handle,
            cf2_handle,
            hit_handle,
            cf3_handle,
        ],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.9),
        ncol=3,
        columnspacing=1.35,
        handletextpad=0.55,
        borderaxespad=0,
        fontsize=fs,
    )
    fig.subplots_adjust(left=0.28, right=0.985, bottom=0.095, top=0.81)
    BDE_SHIFT_DOWN = settings.get("BDE_SHIFT_DOWN", 0.035)
    COUNT_SHIFT_DOWN = settings.get("COUNT_SHIFT_DOWN", 0.025)
    bde_position = bde_axis.get_position()
    bde_axis.set_position(
        [bde_position.x0, bde_position.y0 - BDE_SHIFT_DOWN, bde_position.width, bde_position.height]
    )
    count_position = count_axis.get_position()
    count_axis.set_position(
        [
            count_position.x0,
            count_position.y0 - COUNT_SHIFT_DOWN,
            count_position.width,
            count_position.height,
        ]
    )
    environment_output_path = os.path.join(
        OUTPUT_DIR, "Figure_6A_all_evaluated_environment_features.csv"
    )
    audit_output_path = os.path.join(OUTPUT_DIR, "Figure_6A_environment_feature_audit.csv")
    figure_data_path = os.path.join(OUTPUT_DIR, "Figure_6A_oncoprint_hit_data.csv")
    cycle_summary_path = os.path.join(OUTPUT_DIR, "Figure_6A_cycle_summary.csv")
    environment_all_df.to_csv(environment_output_path, index=False)
    feature_audit_df.to_csv(audit_output_path, index=False)
    hit_environment_df.to_csv(figure_data_path, index=False)
    cycle_summary.to_csv(cycle_summary_path)
    for extension in ["png", "pdf", "svg"]:
        output_path = os.path.join(
            OUTPUT_DIR, f"Figure_6A_weakest_bond_environment_oncoprint.{extension}"
        )
        save_kwargs = {"bbox_inches": "tight"}
        if extension == "png":
            save_kwargs["dpi"] = 600
        fig.savefig(output_path, **save_kwargs)
    plt.show()
    print(f"\nFigure 6A analyzed completed cycles AL1–AL{MAX_COMPLETED_CYCLE}.")
    print(f"DFT-evaluated molecules: {len(environment_all_df):,}")
    print(f"Dual-objective hits: {len(hit_environment_df):,}")
    print(f"Evaluated non-hits: {len(nonhit_environment_df):,}")
    print("\nSaved Figure 6A and audit files:")
    print(environment_output_path)
    print(audit_output_path)
    print(figure_data_path)
    print(cycle_summary_path)
    return {
        "environment_all_df": environment_all_df,
        "FIGURE6_LABELS": FIGURE6_LABELS,
        "FIGURE6_COLORS": FIGURE6_COLORS,
        "fig": fig,
    }
