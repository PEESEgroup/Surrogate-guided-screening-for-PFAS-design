"""Environment associations (Plotting.ipynb, cell 6)."""


def run(*, FIGURE6_COLORS, FIGURE6_LABELS, OUTPUT_DIR, environment_all_df, settings=None):
    settings = {} if settings is None else dict(settings)
    import os
    import warnings
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import statsmodels.formula.api as smf
    from IPython.display import display
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.ML.Cluster import Butina

    RDLogger.DisableLog("rdApp.*")
    fs = settings.get("fs", 14)
    MAX_COMPLETED_CYCLE = settings.get("MAX_COMPLETED_CYCLE", 10)
    MORGAN_RADIUS = settings.get("MORGAN_RADIUS", 2)
    MORGAN_BITS = settings.get("MORGAN_BITS", 2048)
    BUTINA_DISTANCE_CUTOFF = settings.get("BUTINA_DISTANCE_CUTOFF", 0.5)
    MIN_CLUSTER_COUNT = settings.get("MIN_CLUSTER_COUNT", 20)
    COLOR_TEXT = settings.get("COLOR_TEXT", "#252525")
    COLOR_GRID = settings.get("COLOR_GRID", "#DDE2E6")
    COLOR_ZERO = settings.get("COLOR_ZERO", "#70777D")
    COLOR_NEGATIVE_REGION = settings.get("COLOR_NEGATIVE_REGION", "#FAF0EB")
    COLOR_POSITIVE_REGION = settings.get("COLOR_POSITIVE_REGION", "#EAF5F1")
    COLOR_ORANGE_TEXT = settings.get("COLOR_ORANGE_TEXT", "#B45F3F")
    COLOR_GREEN_TEXT = settings.get("COLOR_GREEN_TEXT", "#287F68")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": fs,
            "axes.titlesize": fs,
            "axes.labelsize": fs,
            "xtick.labelsize": fs,
            "ytick.labelsize": fs,
            "legend.fontsize": fs,
            "legend.title_fontsize": fs,
            "figure.titlesize": fs,
            "axes.linewidth": 1.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
        }
    )
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    required_objects = ["environment_all_df", "FIGURE6_LABELS", "FIGURE6_COLORS", "OUTPUT_DIR"]
    missing_objects = [object_name for object_name in required_objects if False]
    if missing_objects:
        raise NameError(f"Run the updated Figure 6A cell first. Missing objects: {missing_objects}")
    required_columns = [
        "molecule",
        "cycle",
        "dft_bde",
        "log_Ki",
        "cleavage_f_count",
        "contiguous_pf_neighbor_count",
        "oxygen_within_2",
        "pi_system_1_bond_away",
        "aromatic_atom_within_2",
        "carbonyl_within_2",
    ]
    missing_columns = [
        column for column in required_columns if column not in environment_all_df.columns
    ]
    if missing_columns:
        raise KeyError(f"The following Figure 6A columns are missing: {missing_columns}")
    required_feature_keys = [
        "contiguous_pf",
        "cleavage_f_count",
        "total_ncf",
        "oxygen_within_2",
        "pi_system_1_bond_away",
        "aromatic_atom_within_2",
        "carbonyl_within_2",
    ]
    missing_label_keys = [key for key in required_feature_keys if key not in FIGURE6_LABELS]
    missing_color_keys = [key for key in required_feature_keys if key not in FIGURE6_COLORS]
    if missing_label_keys:
        raise KeyError(f"Missing Figure 6 labels: {missing_label_keys}")
    if missing_color_keys:
        raise KeyError(f"Missing Figure 6 colors: {missing_color_keys}")
    analysis_df = environment_all_df.copy().reset_index(drop=True)
    numeric_columns = [
        "cycle",
        "dft_bde",
        "log_Ki",
        "cleavage_f_count",
        "contiguous_pf_neighbor_count",
    ]
    for column in numeric_columns:
        analysis_df[column] = pd.to_numeric(analysis_df[column], errors="coerce")
    binary_columns = [
        "oxygen_within_2",
        "pi_system_1_bond_away",
        "aromatic_atom_within_2",
        "carbonyl_within_2",
    ]
    for column in binary_columns:
        analysis_df[column] = analysis_df[column].fillna(False).astype(bool).astype(int)
    analysis_df = analysis_df.dropna(
        subset=[
            "molecule",
            "cycle",
            "dft_bde",
            "log_Ki",
            "cleavage_f_count",
            "contiguous_pf_neighbor_count",
        ]
    ).copy()
    analysis_df["cycle"] = analysis_df["cycle"].astype(int)
    analysis_df = analysis_df[
        analysis_df["cycle"].between(1, MAX_COMPLETED_CYCLE)
    ].reset_index(drop=True)
    if analysis_df.empty:
        raise ValueError(
            f"No valid Figure 6A observations were found for AL1–AL{MAX_COMPLETED_CYCLE}."
        )
    if not (analysis_df["cycle"] == MAX_COMPLETED_CYCLE).any():
        raise ValueError(
            f"No AL{MAX_COMPLETED_CYCLE} observations were found in environment_all_df. Run the updated Figure 6A cell first."
        )
    analysis_df["cleavage_f_count"] = analysis_df["cleavage_f_count"].astype(int)
    analysis_df["contiguous_pf_neighbor_count"] = analysis_df[
        "contiguous_pf_neighbor_count"
    ].astype(float)
    unexpected_cleavage_states = sorted(set(analysis_df["cleavage_f_count"].unique()) - {1, 2, 3})
    if unexpected_cleavage_states:
        raise ValueError(
            f"Unexpected cleavage-carbon fluorination states: {unexpected_cleavage_states}"
        )
    cleavage_state_counts = analysis_df["cleavage_f_count"].value_counts().sort_index()
    print("\nCleavage-carbon fluorination-state counts:")
    display(cleavage_state_counts.rename("n").to_frame())
    if 2 not in set(analysis_df["cleavage_f_count"]):
        raise ValueError(
            "No CF2 cleavage-carbon observations were found. CF2 is required as the reference category."
        )
    if 3 not in set(analysis_df["cleavage_f_count"]):
        raise ValueError(
            "No CF3 cleavage-carbon observations were found. CF3 is required for the CF3-versus-CF2 comparison."
        )
    print(f"Figure 6B includes AL1–AL{MAX_COMPLETED_CYCLE}.")
    print(f"Molecules entering the analysis: {len(analysis_df):,}")

    def atom_is_perfluorinated_carbon_6b(atom):
        """
        Match the Figure 6A nCF definition.

        A carbon is counted when it is bonded to at least one
        fluorine atom and to no H, Cl, Br or I.
        """
        if atom.GetSymbol() != "C":
            return False
        neighbor_symbols = [neighbor.GetSymbol() for neighbor in atom.GetNeighbors()]
        fluorine_count = neighbor_symbols.count("F")
        has_hydrogen = atom.GetTotalNumHs(includeNeighbors=True) > 0
        has_other_halogen = any((symbol in {"Cl", "Br", "I"} for symbol in neighbor_symbols))
        return fluorine_count >= 1 and (not has_hydrogen) and (not has_other_halogen)

    def count_total_ncf(smiles):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return np.nan
        return int(sum((atom_is_perfluorinated_carbon_6b(atom) for atom in molecule.GetAtoms())))

    if "total_ncf" not in analysis_df.columns:
        analysis_df["total_ncf"] = [count_total_ncf(smiles) for smiles in analysis_df["molecule"]]
    else:
        analysis_df["total_ncf"] = pd.to_numeric(analysis_df["total_ncf"], errors="coerce")
    unparsed_smiles = analysis_df["total_ncf"].isna()
    if unparsed_smiles.any():
        failed_smiles_path = os.path.join(OUTPUT_DIR, "Figure_6B_unparsed_SMILES.csv")
        analysis_df.loc[unparsed_smiles, ["molecule", "cycle"]].to_csv(
            failed_smiles_path, index=False
        )
        raise ValueError(
            f"{unparsed_smiles.sum()} parent SMILES could not be parsed. Review {failed_smiles_path}"
        )
    analysis_df["total_ncf"] = analysis_df["total_ncf"].astype(float)
    bde_mean = analysis_df["dft_bde"].mean()
    bde_sd = analysis_df["dft_bde"].std(ddof=1)
    log_ki_mean = analysis_df["log_Ki"].mean()
    log_ki_sd = analysis_df["log_Ki"].std(ddof=1)
    if not np.isfinite(bde_sd) or bde_sd <= 0:
        raise ValueError("DFT C-F BDE has zero or invalid variance.")
    if not np.isfinite(log_ki_sd) or log_ki_sd <= 0:
        raise ValueError("Calculated log Ki has zero or invalid variance.")
    analysis_df["dft_bde_z"] = (analysis_df["dft_bde"] - bde_mean) / bde_sd
    analysis_df["log_ki_z"] = (analysis_df["log_Ki"] - log_ki_mean) / log_ki_sd
    fingerprint_generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS, fpSize=MORGAN_BITS
    )
    molecules = [Chem.MolFromSmiles(smiles) for smiles in analysis_df["molecule"]]
    if any((molecule is None for molecule in molecules)):
        raise ValueError("At least one parent SMILES failed during fingerprint generation.")
    fingerprints = [fingerprint_generator.GetFingerprint(molecule) for molecule in molecules]
    condensed_distances = []
    for fingerprint_index in range(1, len(fingerprints)):
        similarities = DataStructs.BulkTanimotoSimilarity(
            fingerprints[fingerprint_index], fingerprints[:fingerprint_index]
        )
        condensed_distances.extend([1.0 - similarity for similarity in similarities])
    butina_clusters = Butina.ClusterData(
        condensed_distances, len(fingerprints), BUTINA_DISTANCE_CUTOFF, isDistData=True
    )
    cluster_ids = np.full(len(analysis_df), -1, dtype=int)
    for cluster_id, member_indices in enumerate(butina_clusters):
        for member_index in member_indices:
            cluster_ids[member_index] = cluster_id
    if np.any(cluster_ids < 0):
        raise RuntimeError("At least one molecule was not assigned to a chemical cluster.")
    analysis_df["chemical_cluster"] = cluster_ids
    n_clusters = int(analysis_df["chemical_cluster"].nunique())
    print(f"Butina clustering produced {n_clusters:,} chemical clusters.")
    if n_clusters < MIN_CLUSTER_COUNT:
        warnings.warn(
            f"Only {n_clusters} chemical clusters were obtained. Cluster-robust confidence intervals may be unstable."
        )
    support_records = []
    for feature in binary_columns:
        n_present = int(analysis_df[feature].sum())
        n_absent = len(analysis_df) - n_present
        support_records.append(
            {
                "term": FIGURE6_LABELS[feature],
                "comparison": "present versus absent",
                "n_present": n_present,
                "n_reference": n_absent,
            }
        )
    for cleavage_state in [2, 3]:
        support_records.append(
            {
                "term": FIGURE6_LABELS["cleavage_f_count"],
                "comparison": f"CF{cleavage_state}",
                "n_present": int((analysis_df["cleavage_f_count"] == cleavage_state).sum()),
                "n_reference": np.nan,
            }
        )
    feature_support_df = pd.DataFrame(support_records)
    display(feature_support_df)
    predictor_formula = "contiguous_pf_neighbor_count + C(cleavage_f_count, Treatment(reference=2)) + total_ncf + oxygen_within_2 + pi_system_1_bond_away + aromatic_atom_within_2 + carbonyl_within_2"
    bde_formula = "dft_bde_z ~ " + predictor_formula
    log_ki_formula = "log_ki_z ~ " + predictor_formula
    cluster_groups = analysis_df["chemical_cluster"].to_numpy()
    bde_model = smf.ols(formula=bde_formula, data=analysis_df).fit(
        cov_type="cluster", cov_kwds={"groups": cluster_groups, "use_correction": True}
    )
    log_ki_model = smf.ols(formula=log_ki_formula, data=analysis_df).fit(
        cov_type="cluster", cov_kwds={"groups": cluster_groups, "use_correction": True}
    )
    print("\nIdentical adjustment set used for both outcomes:")
    print(predictor_formula)
    print(
        "\nPositive plotted estimates indicate movement toward the favorable direction for each objective."
    )
    cleavage_cf3_vs_cf2_parameter = "C(cleavage_f_count, Treatment(reference=2))[T.3]"
    plot_terms = [
        {
            "feature_key": "contiguous_pf",
            "parameter": "contiguous_pf_neighbor_count",
            "label": FIGURE6_LABELS["contiguous_pf"],
            "comparison": "per additional carbon",
        },
        {
            "feature_key": "cleavage_f_count",
            "parameter": cleavage_cf3_vs_cf2_parameter,
            "label": FIGURE6_LABELS["cleavage_f_count"] + ": CF$_3$ vs CF$_2$",
            "comparison": "CF3 versus CF2",
        },
        {
            "feature_key": "total_ncf",
            "parameter": "total_ncf",
            "label": FIGURE6_LABELS["total_ncf"],
            "comparison": "per additional carbon",
        },
        {
            "feature_key": "oxygen_within_2",
            "parameter": "oxygen_within_2",
            "label": FIGURE6_LABELS["oxygen_within_2"],
            "comparison": "present versus absent",
        },
        {
            "feature_key": "pi_system_1_bond_away",
            "parameter": "pi_system_1_bond_away",
            "label": FIGURE6_LABELS["pi_system_1_bond_away"],
            "comparison": "present versus absent",
        },
        {
            "feature_key": "aromatic_atom_within_2",
            "parameter": "aromatic_atom_within_2",
            "label": FIGURE6_LABELS["aromatic_atom_within_2"],
            "comparison": "present versus absent",
        },
        {
            "feature_key": "carbonyl_within_2",
            "parameter": "carbonyl_within_2",
            "label": FIGURE6_LABELS["carbonyl_within_2"],
            "comparison": "present versus absent",
        },
    ]

    def extract_model_estimate(fitted_model, parameter):
        if parameter not in fitted_model.params.index:
            return None
        confidence_interval = fitted_model.conf_int().loc[parameter]
        return {
            "estimate": float(fitted_model.params[parameter]),
            "ci_lower": float(confidence_interval.iloc[0]),
            "ci_upper": float(confidence_interval.iloc[1]),
            "p_value": float(fitted_model.pvalues[parameter]),
        }

    association_records = []
    for plot_term in plot_terms:
        parameter = plot_term["parameter"]
        bde_result = extract_model_estimate(bde_model, parameter)
        log_ki_result = extract_model_estimate(log_ki_model, parameter)
        if bde_result is None or log_ki_result is None:
            warnings.warn(f"Skipping unavailable model parameter: {parameter}")
            continue
        favorable_bde_estimate = -bde_result["estimate"]
        favorable_bde_lower = -bde_result["ci_upper"]
        favorable_bde_upper = -bde_result["ci_lower"]
        association_records.extend(
            [
                {
                    "feature_key": plot_term["feature_key"],
                    "feature_label": plot_term["label"],
                    "comparison": plot_term["comparison"],
                    "outcome": "DFT C-F BDE",
                    "favorable_direction": "lower",
                    "estimate": favorable_bde_estimate,
                    "ci_95_lower": favorable_bde_lower,
                    "ci_95_upper": favorable_bde_upper,
                    "p_value": bde_result["p_value"],
                    "plotted_sign_reversed": True,
                },
                {
                    "feature_key": plot_term["feature_key"],
                    "feature_label": plot_term["label"],
                    "comparison": plot_term["comparison"],
                    "outcome": "Calculated log Ki",
                    "favorable_direction": "higher",
                    "estimate": log_ki_result["estimate"],
                    "ci_95_lower": log_ki_result["ci_lower"],
                    "ci_95_upper": log_ki_result["ci_upper"],
                    "p_value": log_ki_result["p_value"],
                    "plotted_sign_reversed": False,
                },
            ]
        )
    paired_effect_df = pd.DataFrame(association_records)
    if paired_effect_df.empty:
        raise ValueError("No model terms were available for Figure 6B.")
    feature_order = [
        plot_term["label"]
        for plot_term in plot_terms
        if plot_term["label"] in set(paired_effect_df["feature_label"])
    ]
    paired_effect_df["feature_label"] = pd.Categorical(
        paired_effect_df["feature_label"], categories=feature_order, ordered=True
    )
    paired_effect_df = paired_effect_df.sort_values(["feature_label", "outcome"]).reset_index(
        drop=True
    )
    results_path = os.path.join(OUTPUT_DIR, "Figure_6B_paired_objective_associations.csv")
    paired_effect_df.to_csv(results_path, index=False)
    model_information_df = pd.DataFrame(
        {
            "quantity": [
                "maximum_completed_AL_cycle",
                "n_molecules",
                "n_chemical_clusters",
                "BDE_mean",
                "BDE_standard_deviation",
                "log_Ki_mean",
                "log_Ki_standard_deviation",
                "Butina_distance_cutoff",
                "Morgan_radius",
                "Morgan_bits",
            ],
            "value": [
                MAX_COMPLETED_CYCLE,
                len(analysis_df),
                n_clusters,
                bde_mean,
                bde_sd,
                log_ki_mean,
                log_ki_sd,
                BUTINA_DISTANCE_CUTOFF,
                MORGAN_RADIUS,
                MORGAN_BITS,
            ],
        }
    )
    model_information_path = os.path.join(OUTPUT_DIR, "Figure_6B_model_information.csv")
    model_information_df.to_csv(model_information_path, index=False)
    analysis_data_path = os.path.join(OUTPUT_DIR, "Figure_6B_analysis_molecules.csv")
    analysis_df.to_csv(analysis_data_path, index=False)
    display(paired_effect_df.round(3))
    plot_df = paired_effect_df.copy()
    for column in ["estimate", "ci_95_lower", "ci_95_upper"]:
        plot_df[column] = pd.to_numeric(plot_df[column], errors="coerce")
    plot_df = plot_df.dropna(
        subset=["feature_key", "feature_label", "outcome", "estimate", "ci_95_lower", "ci_95_upper"]
    ).copy()
    if plot_df.empty:
        raise ValueError("No complete paired-effect estimates are available.")
    expected_outcomes = ["DFT C-F BDE", "Calculated log Ki"]
    for outcome in expected_outcomes:
        if outcome not in set(plot_df["outcome"]):
            raise ValueError(f"Missing estimates for {outcome}.")
    if isinstance(plot_df["feature_label"].dtype, pd.CategoricalDtype):
        observed_labels = set(plot_df["feature_label"].astype(str))
        feature_order = [
            str(label)
            for label in plot_df["feature_label"].cat.categories
            if str(label) in observed_labels
        ]
    else:
        feature_order = plot_df["feature_label"].astype(str).drop_duplicates().tolist()
    n_features = len(feature_order)
    if n_features == 0:
        raise ValueError("No features are available for plotting.")
    display_labels = {}
    for raw_label in feature_order:
        matching_rows = plot_df.loc[plot_df["feature_label"].astype(str) == raw_label]
        feature_key = matching_rows["feature_key"].iloc[0]
        if feature_key == "contiguous_pf":
            display_labels[raw_label] = "Contiguous PF-C count"
        else:
            display_labels[raw_label] = raw_label

    def get_effect_row(feature_label, outcome):
        selected_rows = plot_df.loc[
            (plot_df["feature_label"].astype(str) == str(feature_label))
            & (plot_df["outcome"] == outcome)
        ]
        if len(selected_rows) != 1:
            raise ValueError(
                f"Expected one estimate for {feature_label}, {outcome}; found {len(selected_rows)}."
            )
        return selected_rows.iloc[0]

    def asymmetric_x_error(estimate, lower, upper):
        return np.array([[estimate - lower], [upper - estimate]])

    all_confidence_limits = np.concatenate(
        [plot_df["ci_95_lower"].to_numpy(dtype=float), plot_df["ci_95_upper"].to_numpy(dtype=float)]
    )
    maximum_absolute_limit = float(np.nanmax(np.abs(all_confidence_limits)))
    x_limit = max(0.5, np.ceil(maximum_absolute_limit * 1.12 * 2) / 2)
    figure_height = max(5.1, 0.58 * n_features + 1.6)
    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(8.2, figure_height),
        dpi=300,
        sharex=True,
        sharey=True,
        gridspec_kw={"width_ratios": [1, 1], "wspace": 0.1},
    )
    ax_bde, ax_log_ki = axes
    panel_definitions = [
        {
            "axis": ax_bde,
            "outcome": "DFT C-F BDE",
            "marker": "o",
            "title": "C-F bond weakening",
            "subtitle": "lower DFT BDE",
            "negative_region": "Higher BDE",
            "positive_region": "Lower BDE",
        },
        {
            "axis": ax_log_ki,
            "outcome": "Calculated log Ki",
            "marker": "D",
            "title": "Calculated log $K_i$",
            "subtitle": "higher",
            "negative_region": "Lower log $K_i$",
            "positive_region": "Higher log $K_i$",
        },
    ]
    y_positions = np.arange(n_features)
    for panel in panel_definitions:
        ax = panel["axis"]
        ax.axvspan(-x_limit, 0, color=COLOR_NEGATIVE_REGION, alpha=0.62, zorder=0)
        ax.axvspan(0, x_limit, color=COLOR_POSITIVE_REGION, alpha=0.72, zorder=0)
        ax.axvline(0, color=COLOR_ZERO, linestyle="--", linewidth=1.0, zorder=1)
        for row_index, raw_label in enumerate(feature_order):
            effect_row = get_effect_row(raw_label, panel["outcome"])
            feature_key = effect_row["feature_key"]
            feature_color = FIGURE6_COLORS[feature_key]
            estimate = float(effect_row["estimate"])
            ci_lower = float(effect_row["ci_95_lower"])
            ci_upper = float(effect_row["ci_95_upper"])
            x_error = asymmetric_x_error(estimate, ci_lower, ci_upper)
            ax.scatter(
                estimate,
                row_index,
                marker=panel["marker"],
                s=48,
                facecolor=feature_color,
                edgecolor="white",
                linewidth=0.9,
                zorder=4,
            )
            ax.errorbar(
                estimate,
                row_index,
                xerr=x_error,
                fmt="none",
                ecolor=feature_color,
                elinewidth=1.8,
                capsize=3.5,
                capthick=1.4,
                zorder=5,
            )
        ax.set_xlim(-x_limit, x_limit)
        ax.set_ylim(n_features - 0.5, -0.5)
        ax.grid(axis="x", color=COLOR_GRID, linewidth=0.8, zorder=0.5)
        ax.grid(axis="y", color=COLOR_GRID, linewidth=0.65, zorder=0.5)
        ax.set_title(
            panel["title"] + "\n" + panel["subtitle"],
            fontsize=fs,
            fontweight="normal",
            color=COLOR_TEXT,
            pad=36,
            linespacing=1.2,
        )
        ax.text(
            0.25,
            1.018,
            panel["negative_region"],
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=fs,
            fontweight="normal",
            color=COLOR_ORANGE_TEXT,
        )
        ax.text(
            0.75,
            1.018,
            panel["positive_region"],
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=fs,
            fontweight="normal",
            color=COLOR_GREEN_TEXT,
        )
        ax.set_xlabel(
            "Multivariable coefficient, $\\beta$", fontsize=fs, fontweight="normal", labelpad=8
        )
        ax.tick_params(axis="both", labelsize=fs)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax_bde.set_yticks(y_positions)
    ax_bde.set_yticklabels(
        [display_labels[label] for label in feature_order], fontsize=fs, fontweight="normal"
    )
    ax_bde.tick_params(axis="y", length=0, pad=9, labelsize=fs, labelleft=True)
    ax_log_ki.tick_params(axis="y", length=0, labelsize=fs, labelleft=False)
    for ax in axes:
        ax.tick_params(axis="x", labelsize=fs)
    ax_bde.spines["right"].set_visible(False)
    ax_log_ki.spines["left"].set_visible(False)
    for ax in axes:
        ax.title.set_fontsize(fs)
        ax.xaxis.label.set_fontsize(fs)
        ax.yaxis.label.set_fontsize(fs)
        for tick_label in ax.get_xticklabels():
            tick_label.set_fontsize(fs)
            tick_label.set_fontweight("normal")
        for tick_label in ax.get_yticklabels():
            tick_label.set_fontsize(fs)
            tick_label.set_fontweight("normal")
        for text_object in ax.texts:
            text_object.set_fontsize(fs)
            text_object.set_fontweight("normal")
    fig.subplots_adjust(left=0.31, right=0.98, top=0.72, bottom=0.18, wspace=0.1)
    for extension in ["png", "pdf", "svg"]:
        output_path = os.path.join(
            OUTPUT_DIR, f"Figure_6B_aligned_dual_objective_forest.{extension}"
        )
        save_kwargs = {"bbox_inches": "tight", "facecolor": "white"}
        if extension == "png":
            save_kwargs["dpi"] = 600
        fig.savefig(output_path, **save_kwargs)
    plt.show()
    print(f"\nFigure 6B completed with AL1–AL{MAX_COMPLETED_CYCLE} data.")
    print(f"Model estimates: {results_path}")
    print(f"Model information: {model_information_path}")
    print(f"Molecule-level analysis data: {analysis_data_path}")
    return {"fig": fig}
