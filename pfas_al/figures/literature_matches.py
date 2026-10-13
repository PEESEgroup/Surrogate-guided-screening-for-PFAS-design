"""Literature matches (Plotting.ipynb, cell 13)."""


def run(*, all_al_results, settings=None):
    settings = {} if settings is None else dict(settings)
    from pfas_al.paths import ProjectPaths
    import re
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    paths = settings.get("paths", ProjectPaths())
    LITERATURE_CSV = settings.get(
        "LITERATURE_CSV", paths.root / "literature" / "literature_molecules_with_DFT_BDE.csv"
    )
    OUTPUT_DIR = settings.get("OUTPUT_DIR", LITERATURE_CSV.parent / "figures_v1")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BDE_CUTOFF = settings.get("BDE_CUTOFF", 106.5)
    KI_CUTOFF = settings.get("KI_CUTOFF", -3.0)
    FONT_SIZE = settings.get("FONT_SIZE", 22)
    settings.get("TEXT", "black")
    settings.get("LIT_COLOR", "#929BA5")
    settings.get("AL_COLOR", "#239987")
    settings.get("PURPLE", "#725198")
    settings.get("THRESHOLD", "#E45555")
    available_fonts = {f.name for f in font_manager.fontManager.ttflist}
    FONT = settings.get(
        "FONT",
        next(
            (f for f in ["Arial", "Liberation Sans", "DejaVu Sans"] if f in available_fonts),
            "DejaVu Sans",
        ),
    )
    plt.rcParams.update(
        {
            "font.family": FONT,
            "font.size": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "axes.titlesize": FONT_SIZE,
            "xtick.labelsize": FONT_SIZE,
            "ytick.labelsize": FONT_SIZE,
            "legend.fontsize": FONT_SIZE,
            "mathtext.fontset": "custom",
            "mathtext.rm": FONT,
            "mathtext.it": f"{FONT}:italic",
            "mathtext.bf": f"{FONT}:bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    def find_column(frame, candidates, required=True):
        lookup = {re.sub("[^a-z0-9]", "", str(c).lower()): c for c in frame.columns}
        for candidate in candidates:
            key = re.sub("[^a-z0-9]", "", candidate.lower())
            if key in lookup:
                return lookup[key]
        if required:
            raise KeyError(f"Missing column: {candidates}\nAvailable: {list(frame.columns)}")
        return None

    def canonical_smiles(value):
        mol = Chem.MolFromSmiles(str(value).strip())
        if mol is None:
            raise ValueError(f"Invalid SMILES: {value}")
        return Chem.MolToSmiles(mol, isomericSmiles=True)

    def join_unique(values):
        return "; ".join(dict.fromkeys((str(v) for v in values if pd.notna(v))))

    audit = []

    def prepare(frame, name, bde_candidates, ki_candidates):
        smi_col = find_column(frame, ["molecule", "SMILES", "canonical_smiles"])
        bde_col = find_column(frame, bde_candidates)
        ki_col = find_column(frame, ki_candidates)
        id_col = find_column(frame, ["query_id", "mol_id", "molecule_id"], required=False)
        label_col = find_column(frame, ["Compound / label", "compound_name"], required=False)
        data = pd.DataFrame(
            {
                "smiles": frame[smi_col],
                "bde": pd.to_numeric(frame[bde_col], errors="coerce"),
                "ki": pd.to_numeric(frame[ki_col], errors="coerce"),
            }
        )
        data["source_id"] = frame[id_col].astype("string") if id_col else ""
        data["label"] = frame[label_col].astype("string") if label_col else ""
        valid_id = data.smiles.notna() & data.smiles.astype(str).str.strip().ne("")
        missing_id_rows = int((~valid_id).sum())
        data = data.loc[valid_id].copy()
        data["smiles"] = data.smiles.map(canonical_smiles)
        data = data.replace([np.inf, -np.inf], np.nan)
        spread = data.groupby("smiles").ki.agg(lambda x: x.max() - x.min())
        if (spread > 1e-06).any():
            raise ValueError(f"{name}: inconsistent log Ki values for duplicate molecules.")
        data = data.groupby("smiles", as_index=False).agg(
            bde=("bde", "min"),
            ki=("ki", "first"),
            source_id=("source_id", join_unique),
            label=("label", join_unique),
        )
        missing = data[["bde", "ki"]].isna().any(axis=1)
        excluded = int(missing.sum())
        data = data.loc[~missing].reset_index(drop=True)
        if data.empty:
            raise ValueError(f"{name}: no complete records.")
        data["dual_hit"] = (data.bde < BDE_CUTOFF) & (data.ki > KI_CUTOFF)
        audit.append(
            {
                "cohort": name,
                "unique_complete_molecules": len(data),
                "missing_SMILES_rows": missing_id_rows,
                "missing_property_molecules": excluded,
                "BDE_column": bde_col,
                "log_Ki_column": ki_col,
            }
        )
        return data

    lit = prepare(pd.read_csv(LITERATURE_CSV), "Literature", ["dft_bde"], ["Calculated log Ki"])
    al_source = all_al_results.copy()
    cycle_col = find_column(al_source, ["cycle", "AL_cycle"])
    cycle_text = al_source[cycle_col].astype(str).str.strip()
    cycle = pd.to_numeric(cycle_text, errors="coerce").fillna(
        pd.to_numeric(
            cycle_text.str.extract("(?i)^(?:AL|cycle)[ _-]*(\\d+)$", expand=False), errors="coerce"
        )
    )
    if cycle.isna().any() or (cycle % 1 != 0).any():
        raise ValueError("Unrecognized AL cycle labels.")
    al = prepare(
        al_source.loc[cycle.between(1, 10)],
        "AL1–AL10",
        ["dft_bde"],
        ["log_Ki_plot", "log_Ki", "calculated_log_Ki"],
    )
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MaxNLocator

    hits = al.loc[al.dual_hit].sort_values("smiles", kind="stable").reset_index(drop=True)
    lit = lit.sort_values("smiles", kind="stable").reset_index(drop=True)
    if hits.empty:
        raise ValueError("No AL1–AL10 molecules satisfy DFT C-F BDE <106.5 and log Ki >-3.")
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )
    lit_fps = [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in lit.smiles]
    matched_records, tied_records = ([], [])
    for _, hit in hits.iterrows():
        fp = generator.GetFingerprint(Chem.MolFromSmiles(hit.smiles))
        similarities = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, lit_fps))
        maximum = float(similarities.max())
        tied = np.flatnonzero(np.isclose(similarities, maximum, rtol=0, atol=1e-12))
        identical = [i for i in tied if lit.iloc[i].smiles == hit.smiles]
        selected = int(identical[0] if identical else tied[0])
        ref = lit.iloc[selected]
        record = {
            "AL_id": hit.source_id,
            "AL_smiles": hit.smiles,
            "AL_DFT_BDE": hit.bde,
            "AL_log_Ki": hit.ki,
            "literature_id": ref.source_id,
            "literature_name": ref.label,
            "literature_smiles": ref.smiles,
            "literature_DFT_BDE": ref.bde,
            "literature_log_Ki": ref.ki,
            "Tanimoto": maximum,
            "delta_log_Ki": float(hit.ki - ref.ki),
            "DFT_BDE_reduction": float(ref.bde - hit.bde),
            "n_tied_closest_references": len(tied),
            "identical_structure": hit.smiles == ref.smiles,
        }
        matched_records.append(record)
        for i in tied:
            candidate = lit.iloc[int(i)]
            tied_records.append(
                {
                    "AL_smiles": hit.smiles,
                    "literature_smiles": candidate.smiles,
                    "literature_name": candidate.label,
                    "Tanimoto": maximum,
                    "selected": int(i) == selected,
                    "delta_log_Ki": float(hit.ki - candidate.ki),
                    "DFT_BDE_reduction": float(candidate.bde - hit.bde),
                }
            )
    matches = pd.DataFrame(matched_records)
    matches["both_improved"] = (matches.delta_log_Ki > 0) & (matches.DFT_BDE_reduction > 0)
    assert len(matches) == len(hits) and matches.AL_smiles.is_unique
    fig = plt.figure(figsize=(7.5, 8.4), dpi=180)
    ax = fig.add_axes([0.18, 0.19, 0.77, 0.64])
    x = matches.delta_log_Ki.to_numpy()
    y = matches.DFT_BDE_reduction.to_numpy()

    def symmetric_limit(values, minimum, step):
        return max(minimum, step * np.ceil(1.12 * np.max(np.abs(values)) / step))

    xlim = symmetric_limit(x, 1.0, 0.5)
    ylim = symmetric_limit(y, 5.0, 5.0)
    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(-ylim, ylim)
    ax.add_patch(Rectangle((0, 0), xlim, ylim, facecolor="#EBF6F2", edgecolor="none", zorder=0))
    ax.axhline(0, color="#87939A", linewidth=1.0, zorder=2)
    ax.axvline(0, color="#87939A", linewidth=1.0, zorder=2)
    ax.set_axisbelow(True)
    ax.grid(color="#E8ECEE", linewidth=0.6, alpha=0.7)
    norm = Normalize(vmin=0, vmax=0.42, clip=True)
    cmap = plt.get_cmap("Purples")
    ax.scatter(
        x,
        y,
        c=matches.Tanimoto,
        cmap=cmap,
        norm=norm,
        s=90,
        edgecolors="#62566F",
        linewidths=0.7,
        zorder=4,
    )
    ax.text(
        0.97,
        0.97,
        "Both improved",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=FONT_SIZE,
        color="#238F7D",
    )
    ax.set_xlabel("$\\Delta\\log K_i$ (AL hits − literature)", labelpad=12)
    ax.set_ylabel(
        "DFT C-F BDE reduction\n" + "(literature − AL hits; kcal mol$^{-1}$)", labelpad=12
    )
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(direction="out", length=4, pad=7)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#87939A")
        ax.spines[side].set_linewidth(0.8)
    cax = ax.inset_axes([0.065, 0.12, 0.38, 0.03])
    cb = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        cax=cax,
        orientation="horizontal",
        ticks=[0, 0.21, 0.42],
    )
    cb.set_ticklabels(["0", "0.21", "0.42+"])
    cb.ax.set_title("Tanimoto similarity", fontsize=FONT_SIZE, pad=3)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=3, pad=5, labelsize=FONT_SIZE)
    stem = "Figure_5C_matched_property_differences"
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(
            OUTPUT_DIR / f"{stem}.{extension}", dpi=600, bbox_inches="tight", facecolor="white"
        )
    matches.to_csv(OUTPUT_DIR / f"{stem}_matches.csv", index=False)
    pd.DataFrame(tied_records).to_csv(OUTPUT_DIR / f"{stem}_all_tied_matches.csv", index=False)
    pd.DataFrame(audit).to_csv(OUTPUT_DIR / f"{stem}_cohort_audit.csv", index=False)
    (OUTPUT_DIR / f"{stem}_methods.txt").write_text(
        f"Each point represents one of {len(hits)} unique AL1–AL10 dual-objective hits, matched against {len(lit)} unique complete literature molecules.\nBoth cohorts use dft_bde. Hits require DFT C-F BDE <106.5 kcal/mol and calculated log Ki >-3.0. Canonical isomeric SMILES preserves charge; duplicate records retain minimum available BDE.\nClosest references maximize Morgan fingerprint Tanimoto similarity (radius 2, 2048 bits, chirality). No property values enter matching. Ties prefer identical canonical structure, otherwise canonical-SMILES order. All tied alternatives and their property differences are exported for sensitivity checks.\nX = AL-hit minus literature calculated log Ki. Y = literature minus AL-hit DFT C-F BDE. Positive values on both axes indicate both objectives improve relative to the selected reference. Exact overlaps are retained and flagged; fingerprint similarity 1 alone does not establish molecular identity.\nColor is linear Tanimoto similarity from 0 to 0.42, saturating above 0.42; exact values are exported. No points are jittered. Coincident points may overlap. Reference molecules may be reused.\nThis is a descriptive comparison of selected hits, not a success-rate estimate, causal transformation, or degradation-rate measurement. DFT protocols and molecular states should be comparable. Closest available matches can still have low structural similarity.\nHits improving both objectives relative to their selected reference: {int(matches.both_improved.sum())}/{len(hits)}.\nFont used: {FONT}.\n",
        encoding="utf-8",
    )
    plt.show()
    return {"fig": fig, "matches": matches}
