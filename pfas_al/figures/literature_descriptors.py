"""Literature descriptors (SMILES_to_structure_and_BDE_for_experimental.ipynb, cells 6, 7)."""


def run(*, literature_df, settings=None):
    settings = {} if settings is None else dict(settings)
    from IPython.display import display
    import re
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from rdkit import Chem
    from pfas_al.paths import ProjectPaths

    fs = settings.get("fs", 18)
    MIN_PERFLUORINATED_CARBONS = settings.get("MIN_PERFLUORINATED_CARBONS", 4)
    LOGKI_HIT_THRESHOLD = settings.get("LOGKI_HIT_THRESHOLD", -3.0)
    paths = settings.get("paths", ProjectPaths())
    INPUT_FILE = settings.get(
        "INPUT_FILE",
        paths.root / "literature" / "PFAS_literature_structures_collated_with_logKi.xlsx",
    )
    SHEET_NAME = settings.get("SHEET_NAME", "PFAS Structures")
    OUTPUT_DIR = settings.get("OUTPUT_DIR", paths.root / "figures")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    COLOR_NCF_PASS = settings.get("COLOR_NCF_PASS", "#5B7FA6")
    COLOR_NCF_FAIL = settings.get("COLOR_NCF_FAIL", "#B8C0D4")
    COLOR_NCF_REGION = settings.get("COLOR_NCF_REGION", "#E9EDF7")
    COLOR_NCF_THRESHOLD = settings.get("COLOR_NCF_THRESHOLD", "#5B7FA6")
    COLOR_LOGKI_PASS = settings.get("COLOR_LOGKI_PASS", "#269D83")
    COLOR_LOGKI_FAIL = settings.get("COLOR_LOGKI_FAIL", "#AEB5BC")
    COLOR_LOGKI_REGION = settings.get("COLOR_LOGKI_REGION", "#DDF2E7")
    COLOR_LOGKI_THRESHOLD = settings.get("COLOR_LOGKI_THRESHOLD", "#D9544D")
    COLOR_GUIDE = settings.get("COLOR_GUIDE", "#D9DDE1")
    COLOR_TEXT = settings.get("COLOR_TEXT", "#252525")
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
    if False or "Calculated log Ki" not in literature_df.columns:
        literature_df = pd.read_excel(INPUT_FILE, sheet_name=SHEET_NAME)
    required_columns = {"Paper", "Compound / label", "SMILES used for log Ki", "Calculated log Ki"}
    missing_columns = required_columns - set(literature_df.columns)
    if missing_columns:
        raise KeyError(f"The following required columns are missing: {sorted(missing_columns)}")
    plot_df = literature_df[
        ["Paper", "Compound / label", "SMILES used for log Ki", "Calculated log Ki"]
    ].copy()
    plot_df["Calculated log Ki"] = pd.to_numeric(plot_df["Calculated log Ki"], errors="coerce")
    plot_df = plot_df.dropna(subset=["SMILES used for log Ki", "Calculated log Ki"]).copy()
    n_rows_before_deduplication = len(plot_df)

    def canonicalize_smiles(smiles):
        if not isinstance(smiles, str):
            return np.nan
        try:
            molecule = Chem.MolFromSmiles(smiles.strip())
            if molecule is None:
                return np.nan
            return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        except Exception:
            return np.nan

    plot_df["canonical_smiles"] = plot_df["SMILES used for log Ki"].apply(canonicalize_smiles)
    plot_df = (
        plot_df.dropna(subset=["canonical_smiles"])
        .drop_duplicates(subset=["canonical_smiles"], keep="first")
        .copy()
    )
    n_duplicates_removed = n_rows_before_deduplication - len(plot_df)

    def count_perfluorinated_carbons(smiles):
        """
        Count perfluorinated carbon atoms.

        A carbon contributes one when it is bonded to at least
        one F and to no H, Cl, Br or I.
        """
        if not isinstance(smiles, str):
            return np.nan
        try:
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
                has_disqualifying_atom = any(
                    (symbol in {"H", "Cl", "Br", "I"} for symbol in neighbor_symbols)
                )
                if has_fluorine and (not has_disqualifying_atom):
                    count += 1
            return count
        except Exception:
            return np.nan

    plot_df["nCF"] = plot_df["SMILES used for log Ki"].apply(count_perfluorinated_carbons)
    plot_df = plot_df.dropna(subset=["nCF"]).copy()
    plot_df["nCF"] = plot_df["nCF"].astype(int)
    plot_df["passes_nCF"] = plot_df["nCF"] >= MIN_PERFLUORINATED_CARBONS
    plot_df["passes_logki"] = plot_df["Calculated log Ki"] > LOGKI_HIT_THRESHOLD

    def clean_compound_name(value):
        """
        Retain only the concise compound name.

        Removes:
        - '(novel)'
        - class and family descriptions following spaced dashes
        - em and en dashes
        - literal TM markup
        """
        if pd.isna(value):
            return "Unnamed structure"
        text = str(value).strip()
        text = re.sub("\\s*\\(\\s*novel\\s*\\)\\s*", "", text, flags=re.IGNORECASE)
        text = re.sub("\\s*[—–]\\s*", " - ", text)
        if " - " in text:
            text = text.split(" - ", maxsplit=1)[0].strip()
        text = text.replace("^{TM}", "™").replace("{TM}", "™")
        text = re.sub("\\s+", " ", text).strip()
        return text

    plot_df["clean_compound_name"] = plot_df["Compound / label"].apply(clean_compound_name)
    plot_df = plot_df.sort_values(
        ["passes_logki", "Calculated log Ki"], ascending=[False, False]
    ).reset_index(drop=True)
    n_structures = len(plot_df)
    y_positions = np.arange(n_structures - 1, -1, -1)
    ncf_values = plot_df["nCF"].to_numpy()
    logki_values = plot_df["Calculated log Ki"].to_numpy()
    ncf_colors = np.where(plot_df["passes_nCF"], COLOR_NCF_PASS, COLOR_NCF_FAIL)
    logki_colors = np.where(plot_df["passes_logki"], COLOR_LOGKI_PASS, COLOR_LOGKI_FAIL)
    figure_width = 18.0
    figure_height = max(10.0, 0.4 * n_structures + 2.8)
    fig = plt.figure(figsize=(figure_width, figure_height), dpi=300)
    grid = fig.add_gridspec(nrows=1, ncols=3, width_ratios=[1.75, 1.15, 2.0], wspace=0.06)
    ax_names = fig.add_subplot(grid[0, 0])
    ax_ncf = fig.add_subplot(grid[0, 1], sharey=ax_names)
    ax_logki = fig.add_subplot(grid[0, 2], sharey=ax_names)
    ax_names.set_xlim(0, 1)
    ax_names.set_ylim(-0.8, n_structures - 0.2)
    for y_position, compound_name in zip(y_positions, plot_df["clean_compound_name"]):
        ax_names.text(
            0.98, y_position, compound_name, ha="right", va="center", fontsize=fs, color=COLOR_TEXT
        )
    ax_names.axis("off")
    maximum_ncf = max(int(ncf_values.max()), MIN_PERFLUORINATED_CARBONS)
    ncf_x_maximum = maximum_ncf + 1
    ax_ncf.axvspan(
        MIN_PERFLUORINATED_CARBONS - 0.5,
        ncf_x_maximum,
        color=COLOR_NCF_REGION,
        alpha=0.8,
        linewidth=0,
        zorder=0,
    )
    ax_ncf.axvline(
        MIN_PERFLUORINATED_CARBONS - 0.5,
        color=COLOR_NCF_THRESHOLD,
        linestyle="--",
        linewidth=1.8,
        zorder=1,
    )
    ax_ncf.hlines(
        y=y_positions,
        xmin=0.5,
        xmax=ncf_x_maximum,
        color=COLOR_GUIDE,
        linewidth=0.55,
        alpha=0.65,
        zorder=0,
    )
    for y_position, ncf_value, bead_color in zip(y_positions, ncf_values, ncf_colors):
        bead_positions = np.arange(1, ncf_value + 1)
        ax_ncf.scatter(
            bead_positions,
            np.full(ncf_value, y_position),
            s=80,
            color=bead_color,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        ax_ncf.scatter(
            ncf_value,
            y_position,
            s=125,
            color=bead_color,
            edgecolor="white",
            linewidth=0.8,
            zorder=4,
        )
    ax_ncf.set_xlim(0.5, ncf_x_maximum)
    ncf_ticks = [value for value in [1, 4, 8, 12, 16, 20] if value <= maximum_ncf]
    ax_ncf.set_xticks(ncf_ticks)
    ax_ncf.set_xlabel("Perfluorinated-carbon count, $n_{\\mathrm{CF}}$", fontsize=fs, labelpad=8)
    minimum_logki = min(logki_values.min(), LOGKI_HIT_THRESHOLD)
    maximum_logki = max(logki_values.max(), LOGKI_HIT_THRESHOLD)
    logki_range = maximum_logki - minimum_logki
    if logki_range == 0:
        logki_range = 1.0
    logki_padding = max(0.3, logki_range * 0.08)
    logki_x_minimum = minimum_logki - logki_padding
    logki_x_maximum = maximum_logki + logki_padding
    ax_logki.axvspan(
        LOGKI_HIT_THRESHOLD,
        logki_x_maximum,
        color=COLOR_LOGKI_REGION,
        alpha=0.75,
        linewidth=0,
        zorder=0,
    )
    ax_logki.axvline(
        LOGKI_HIT_THRESHOLD, color=COLOR_LOGKI_THRESHOLD, linestyle="--", linewidth=1.8, zorder=1
    )
    ax_logki.hlines(
        y=y_positions,
        xmin=logki_x_minimum,
        xmax=logki_x_maximum,
        color=COLOR_GUIDE,
        linewidth=0.55,
        alpha=0.65,
        zorder=0,
    )
    segment_minimum = np.minimum(logki_values, LOGKI_HIT_THRESHOLD)
    segment_maximum = np.maximum(logki_values, LOGKI_HIT_THRESHOLD)
    ax_logki.hlines(
        y=y_positions,
        xmin=segment_minimum,
        xmax=segment_maximum,
        color=logki_colors,
        linewidth=1.6,
        alpha=0.75,
        zorder=2,
    )
    ax_logki.scatter(
        logki_values,
        y_positions,
        s=125,
        color=logki_colors,
        edgecolor="white",
        linewidth=0.9,
        zorder=3,
    )
    ax_logki.set_xlim(logki_x_minimum, logki_x_maximum)
    ax_logki.set_xlabel("Calculated $\\log K_i$", fontsize=fs, labelpad=8)
    for axis in [ax_ncf, ax_logki]:
        axis.set_ylim(-0.8, n_structures - 0.2)
        axis.tick_params(axis="x", labelsize=fs, length=4, width=1.0, pad=5)
        axis.tick_params(axis="y", left=False, labelleft=False)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_visible(False)
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=COLOR_NCF_PASS,
            markeredgecolor="white",
            markersize=12,
            label=f"$n_{{\\mathrm{{CF}}}}\\geq{MIN_PERFLUORINATED_CARBONS}$",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=COLOR_NCF_FAIL,
            markeredgecolor="white",
            markersize=12,
            label=f"$n_{{\\mathrm{{CF}}}}<{MIN_PERFLUORINATED_CARBONS}$",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=COLOR_LOGKI_PASS,
            markeredgecolor="white",
            markersize=12,
            label="Predicted $\\log K_i>-3.0$",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=COLOR_LOGKI_FAIL,
            markeredgecolor="white",
            markersize=12,
            label="Predicted $\\log K_i\\leq-3.0$",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=4,
        fontsize=fs,
        columnspacing=1.0,
        handlelength=1.2,
        handletextpad=0.4,
        borderaxespad=0,
    )
    fig.subplots_adjust(left=0.04, right=0.99, bottom=0.065, top=0.95)
    for extension in ["png", "pdf", "svg"]:
        output_path = (
            OUTPUT_DIR / f"Literature_structures_nCF_bead_chain_logKi_lollipop_matrix.{extension}"
        )
        if extension == "png":
            fig.savefig(output_path, dpi=600, bbox_inches="tight", facecolor="white")
        else:
            fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.show()
    print(f"Unique canonical structures: {n_structures}")
    print(
        f"Structures with nCF >= {MIN_PERFLUORINATED_CARBONS}: {int(plot_df['passes_nCF'].sum())}"
    )
    print(
        f"Structures with predicted log Ki > {LOGKI_HIT_THRESHOLD:.1f}: {int(plot_df['passes_logki'].sum())}"
    )
    print(f"Duplicate structure rows removed: {n_duplicates_removed}")
    display(
        plot_df[
            [
                "Paper",
                "clean_compound_name",
                "nCF",
                "Calculated log Ki",
                "passes_nCF",
                "passes_logki",
                "canonical_smiles",
            ]
        ].reset_index(drop=True)
    )
    DFT_INPUT_FILE = settings.get(
        "DFT_INPUT_FILE", INPUT_FILE.parent / "PFAS_literature_structures_for_DFT.xlsx"
    )
    dft_input_df = plot_df[
        [
            "Paper",
            "Compound / label",
            "clean_compound_name",
            "SMILES used for log Ki",
            "canonical_smiles",
            "nCF",
            "Calculated log Ki",
            "passes_nCF",
            "passes_logki",
        ]
    ].copy()
    dft_input_df["molecule"] = dft_input_df["canonical_smiles"]
    dft_input_df = dft_input_df.sort_values(["Paper", "Compound / label"]).reset_index(drop=True)
    dft_input_df.insert(0, "query_id", [f"LIT_{index:03d}" for index in range(len(dft_input_df))])
    dft_input_df.to_excel(DFT_INPUT_FILE, sheet_name="PFAS Structures", index=False)
    print(f"\nSaved DFT input workbook:\n{DFT_INPUT_FILE}")
    print(f"Unique structures saved: {len(dft_input_df)}")
    display(dft_input_df)
    return {"dft_input_df": dft_input_df, "DFT_INPUT_FILE": DFT_INPUT_FILE}
