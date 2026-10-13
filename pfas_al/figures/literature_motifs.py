"""Literature motifs (Figure 5B).
"""

from pathlib import Path


def find_al_results_csv(
    *,
    paths=None,
    source_dir="data/ablation_studies/source_collections",
    pattern="**/all_al_results*.csv",
):
    """Newest all_al_results*.csv, so a command-line run needs no arguments."""
    from pfas_al.paths import ProjectPaths

    paths = paths or ProjectPaths()
    for root in (Path(source_dir), paths.root / source_dir):
        hits = sorted(root.glob(pattern)) if root.exists() else []
        if hits:
            return max(hits, key=lambda p: p.stat().st_mtime)
    raise FileNotFoundError(f"no {pattern} under {source_dir}")


def run(*, all_al_results=None, settings=None):
    settings = {} if settings is None else dict(settings)
    from pfas_al.paths import ProjectPaths
    import re
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import MultipleLocator
    from rdkit import Chem

    paths = settings.get("paths", ProjectPaths())
    if all_al_results is None:
        source = find_al_results_csv(paths=paths)
        print(f"AL results: {source}")
        all_al_results = pd.read_csv(source)

    LITERATURE_CSV = settings.get(
        "LITERATURE_CSV", paths.root / "literature" / "literature_molecules_with_DFT_BDE.csv"
    )
    OUTPUT_DIR = settings.get("OUTPUT_DIR", LITERATURE_CSV.parent / "figures_v1")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BDE_CUTOFF = settings.get("BDE_CUTOFF", 106.5)
    KI_CUTOFF = settings.get("KI_CUTOFF", -3.0)

    # the filtered PFAS PubChem pool: the reference that makes a prevalence
    # difference a result rather than a statement about where we searched
    POOL_CSV = settings.get("POOL_CSV", None)
    POOL_CACHE = settings.get("POOL_CACHE", OUTPUT_DIR / "Figure_5B_eligible_pool.csv")
    MIN_LOG_KI = settings.get("MIN_LOG_KI", -4.0)
    MAX_LOG_KI = settings.get("MAX_LOG_KI", -1.5)
    MIN_NCF = settings.get("MIN_NCF", 4)
    SORT_BY = settings.get("SORT_BY", "difference_vs_pool")

    FONT_SIZE = settings.get("FONT_SIZE", 25)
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

    def safe_canonical(value):
        mol = Chem.MolFromSmiles(str(value).strip())
        return Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else None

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
    from matplotlib.patches import Patch

    hits = al.loc[(al.bde < BDE_CUTOFF) & (al.ki > KI_CUTOFF)].copy()
    if hits.empty:
        raise ValueError("No complete AL dual-objective hits were found.")

    def eligible_pool():
        """The molecules acquisition was allowed to choose from, filtered with
        the acquisition estimator so the count matches the campaign's own."""
        if Path(POOL_CACHE).exists():
            frame = pd.read_csv(POOL_CACHE)
            print(f"PFAS PubChem pool, filtered (cached): {len(frame)} molecules")
            return frame
        from pfas_al.descriptors import compute_log_ki_fast, count_perfluorinated_carbons

        candidates = (
            [Path(POOL_CSV)]
            if POOL_CSV
            else [
                paths.root / "pubchem_pfas_pool.csv.gz",
                paths.root / "data" / "pubchem_pfas_pool.csv.gz",
                Path("data/pubchem_pfas_pool.csv.gz"),
                Path("pubchem_pfas_pool.csv.gz"),
            ]
        )
        source = next((p for p in candidates if Path(p).exists()), None)
        if source is None:
            raise FileNotFoundError(
                "pubchem_pfas_pool.csv.gz not found; tried "
                + ", ".join(str(p) for p in candidates)
            )
        print(f"pool: {source}")
        pool_frame = pd.read_csv(source, low_memory=False)
        smi_col = find_column(
            pool_frame,
            ["molecule", "SMILES", "canonical_smiles", "isosmiles", "CanonicalSMILES"],
        )
        frame = pd.DataFrame({"smiles": pool_frame[smi_col].astype(str)})
        frame["smiles"] = frame.smiles.map(safe_canonical)
        frame = frame.dropna(subset=["smiles"]).drop_duplicates("smiles")
        frame["log_Ki"] = frame.smiles.map(compute_log_ki_fast)
        frame["nCF"] = frame.smiles.map(count_perfluorinated_carbons)
        keep = (
            (frame.log_Ki > MIN_LOG_KI) & (frame.log_Ki < MAX_LOG_KI) & (frame.nCF >= MIN_NCF)
        )
        frame = frame.loc[keep].reset_index(drop=True)
        frame.to_csv(POOL_CACHE, index=False)
        print(f"PFAS PubChem pool, filtered: {len(frame)} of {len(pool_frame)} molecules")
        return frame

    pool = eligible_pool().assign(bde=np.nan, ki=np.nan, source_id="")
    audit.append(
        {
            "cohort": "PFAS PubChem pool",
            "unique_complete_molecules": len(pool),
            "missing_SMILES_rows": 0,
            "missing_property_molecules": 0,
            "BDE_column": "",
            "log_Ki_column": "compute_log_ki_fast",
        }
    )

    motifs = [
        {
            "key": "carboxyl",
            "label": "Carboxylic acid / carboxylate",
            "smarts": "[CX3](=[OX1])[OX2H1,OX1-]",
            "drawing": "*C(=O)O",
            "definition": "At least one C(=O)OH or C(=O)O- group; esters excluded.",
        },
        {
            "key": "sulfonate",
            "label": "Sulfonic acid / sulfonate",
            "smarts": "[#6][SX4](=[OX1])(=[OX1])[OX2H1,OX1-]",
            "drawing": "*S(=O)(=O)O",
            "definition": "Carbon-bound S(=O)2OH or S(=O)2O-; sulfate esters excluded.",
        },
        {
            "key": "sulfonamide",
            "label": "Sulfonamide",
            "smarts": "[#6][SX4](=[OX1])(=[OX1])[#7]",
            "drawing": "*S(=O)(=O)N*",
            "definition": "Carbon-bound S(=O)2N linkage.",
        },
        {
            "key": "ether",
            "label": "Ether",
            "smarts": "[OD2]([#6;!$(C=O)])[#6;!$(C=O)]",
            "drawing": "*O*",
            "definition": "Divalent oxygen between two carbon atoms; neither carbon is carbonyl carbon. Includes cyclic and aryl ethers.",
        },
        {
            "key": "thioether",
            "label": "Thioether",
            "smarts": "[SX2]([#6;!$(C=O)])[#6;!$(C=O)]",
            "drawing": "*S*",
            "definition": "Divalent sulfur directly bonded to two carbon atoms; thioesters, sulfoxides and sulfones excluded.",
        },
        {
            "key": "aromatic",
            "label": "Aromatic ring",
            "smarts": "[a;r]",
            "drawing": "*c1ccccc1",
            "definition": "At least one aromatic ring atom according to RDKit aromaticity; includes heteroaromatic rings.",
        },
        {
            "key": "alkene",
            "label": "Nonaromatic C=C",
            "smarts": "[C;!a]=[C;!a]",
            "drawing": "*C=C*",
            "definition": "At least one nonaromatic carbon-carbon double bond.",
        },
        {
            "key": "branched_fluorocarbon",
            "label": "Branched fluorinated skeleton",
            "smarts": None,
            "drawing": "FC(C(F)(F)F)(C(F)(F)F)C(F)(F)F",
            "definition": "A fluorine-bearing carbon directly bonded to at least three other fluorine-bearing carbons. Branching through nonfluorinated atoms is not counted.",
        },
    ]
    for motif in motifs:
        motif["query"] = Chem.MolFromSmarts(motif["smarts"]) if motif["smarts"] else None
        if motif["smarts"] and motif["query"] is None:
            raise ValueError(f"Invalid SMARTS: {motif['label']}")
        if Chem.MolFromSmiles(motif["drawing"]) is None:
            raise ValueError(f"Invalid motif drawing: {motif['label']}")

    def fluorinated_branch(mol):
        fluorinated_carbons = {
            atom.GetIdx()
            for atom in mol.GetAtoms()
            if atom.GetAtomicNum() == 6
            and any((neighbor.GetAtomicNum() == 9 for neighbor in atom.GetNeighbors()))
        }
        return any(
            (
                sum(
                    (
                        neighbor.GetIdx() in fluorinated_carbons
                        for neighbor in mol.GetAtomWithIdx(index).GetNeighbors()
                    )
                )
                >= 3
                for index in fluorinated_carbons
            )
        )

    def extract_features(frame, cohort):
        result = frame[["smiles", "bde", "ki", "source_id"]].copy()
        result.insert(0, "cohort", cohort)
        molecules = [Chem.MolFromSmiles(s) for s in result.smiles]
        if any((m is None for m in molecules)):
            raise ValueError(f"Invalid structure in {cohort}.")
        for motif in motifs:
            if motif["query"] is None:
                result[motif["key"]] = [fluorinated_branch(m) for m in molecules]
            else:
                result[motif["key"]] = [m.HasSubstructMatch(motif["query"]) for m in molecules]
        return result

    literature_features = extract_features(lit, "Literature")
    hit_features = extract_features(hits, "AL dual-objective hits")
    pool_features = extract_features(pool, "PFAS PubChem pool")

    summary_records = []
    for motif in motifs:
        literature_count = int(literature_features[motif["key"]].sum())
        hit_count = int(hit_features[motif["key"]].sum())
        pool_count = int(pool_features[motif["key"]].sum())
        literature_percent = 100 * literature_count / len(lit)
        hit_percent = 100 * hit_count / len(hits)
        pool_percent = 100 * pool_count / len(pool)
        summary_records.append(
            {
                "motif": motif["key"],
                "label": motif["label"],
                "literature_count": literature_count,
                "literature_n": len(lit),
                "literature_percent": literature_percent,
                "pool_count": pool_count,
                "pool_n": len(pool),
                "pool_percent": pool_percent,
                "AL_hit_count": hit_count,
                "AL_hit_n": len(hits),
                "AL_hit_percent": hit_percent,
                "difference_vs_literature": hit_percent - literature_percent,
                "difference_vs_pool": hit_percent - pool_percent,
                "definition": motif["definition"],
                "SMARTS": motif["smarts"] or "Graph-based fluorinated-carbon branching test",
            }
        )
    summary = (
        pd.DataFrame(summary_records)
        .sort_values(SORT_BY, ascending=False, kind="stable")
        .reset_index(drop=True)
    )

    plt.rcParams.update(
        {
            "font.size": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "xtick.labelsize": FONT_SIZE,
            "ytick.labelsize": FONT_SIZE,
            "legend.fontsize": FONT_SIZE,
        }
    )
    N = settings.get("N", len(summary))
    fig, ax = plt.subplots(figsize=(13.4, 8.4), dpi=180, layout="constrained")

    POOL_BAR = settings.get("POOL_BAR", "#259B8D")
    LITERATURE_BAR = settings.get("LITERATURE_BAR", "#9EA6B3")
    pool_delta = summary.difference_vs_pool.to_numpy()[:N]
    literature_delta = summary.difference_vs_literature.to_numpy()[:N]
    maximum = max(
        20,
        10 * np.ceil((np.max(np.abs(np.concatenate([pool_delta, literature_delta]))) + 5) / 10),
    )
    ax.set_xlim(-maximum, maximum)
    ax.set_ylim(N - 0.5, -2.6)
    ax.set_yticks(np.arange(N), labels=summary["label"].tolist()[:N])
    ax.tick_params(axis="y", length=0, pad=14)
    ax.plot(
        [0, 0], [-0.5, N - 0.5], color="#52616A", linewidth=1.0, zorder=3,
        solid_capstyle="butt", clip_on=False,
    )

    rows = np.arange(N)
    ax.barh(rows - 0.19, pool_delta, height=0.34, color=POOL_BAR, edgecolor="none", zorder=4)
    ax.barh(
        rows + 0.19,
        literature_delta,
        height=0.34,
        color=LITERATURE_BAR,
        edgecolor="none",
        zorder=4,
    )

    ax.xaxis.set_major_locator(MultipleLocator(20 if maximum >= 40 else 10))
    ax.tick_params(axis="x", length=4, width=0.8, pad=8)
    step = 20 if maximum >= 40 else 10
    for tick in np.arange(-maximum, maximum + step, step):
        if tick == 0:
            continue
        ax.plot(
            [tick, tick], [-0.5, N - 0.5], color="#E7EBED", linewidth=0.7, zorder=0,
            solid_capstyle="butt", clip_on=False,
        )
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#8B959B")
    ax.spines["bottom"].set_linewidth(0.8)
    ax.set_xlabel("$\\Delta$Prevalence (AL hits − pool or literature prevalence; %)", labelpad=13)
    ax.legend(
        handles=[
            Patch(
                facecolor=POOL_BAR,
                edgecolor="none",
                label=f"vs PFAS PubChem pool (n = {len(pool):,})",
            ),
            Patch(
                facecolor=LITERATURE_BAR,
                edgecolor="none",
                label=f"vs literature PFAS (n = {len(lit):,})",
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=1,
        frameon=False,
        fontsize=FONT_SIZE,
        handlelength=1.0,
        columnspacing=1.4,
        handletextpad=0.45,
    )

    stem = "Figure_5B_molecular_architecture_compact"
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(
            OUTPUT_DIR / f"{stem}.{extension}", dpi=600, bbox_inches=None, facecolor="white"
        )
    summary.to_csv(OUTPUT_DIR / f"{stem}_prevalence.csv", index=False)
    pd.concat(
        [literature_features, pool_features, hit_features], ignore_index=True
    ).to_csv(OUTPUT_DIR / f"{stem}_molecule_features.csv", index=False)
    pd.DataFrame(audit).to_csv(OUTPUT_DIR / f"{stem}_cohort_audit.csv", index=False)
    (OUTPUT_DIR / f"{stem}_caption_and_methods.txt").write_text(
        f"Whole-molecule architectural differences for the AL1-AL10 dual-objective hits "
        f"(n={len(hits)}), measured against two comparators. Teal bars give the percentage of "
        f"AL hits containing each motif minus the percentage of PFAS PubChem pool "
        f"molecules containing it (n={len(pool)}); these isolate what acquisition selected for, "
        f"because both cohorts are drawn from the same chemical space. Grey bars give the same "
        f"difference against the literature PFAS cohort (n={len(lit)}); these describe how the "
        f"hits differ from PFAS in current use and are governed partly by the composition of the "
        f"screened PubChem pool rather than by selection. Positive values indicate greater "
        f"prevalence among AL hits. Each molecule is counted at most once per motif. Motifs "
        f"overlap and do not sum to 100%. Differences are descriptive comparisons of cohorts, "
        f"not causal effects or estimates of search efficiency. No significance tests are "
        f"implied. Rows are ordered by decreasing difference against the PFAS PubChem pool.\n\n"
        f"AL hits satisfy minimum available DFT C-F BDE <106.5 kcal mol-1 and calculated "
        f"log Ki >-3.0. The PFAS PubChem pool cohort is the screened pool restricted to "
        f"{MIN_LOG_KI} < log Ki < {MAX_LOG_KI} and nCF >= {MIN_NCF}, using the same fast "
        f"log Ki estimator that acquisition used, so the cohort matches the candidate set the "
        f"campaign could draw from. The entire complete literature cohort is used. Structural "
        f"identities use canonical isomeric SMILES. Acid/conjugate-base forms are combined in "
        f"motif definitions. Separately exported drawings are illustrative motifs: R denotes "
        f"attachment to the rest of the molecule. The aromatic category includes heteroaromatics "
        f"despite the illustrative benzene ring.\n\n"
        f"Exact counts, definitions and per-molecule assignments are exported. Sulfonamide and "
        f"thioether assignments follow the supplied SMARTS and the encoded molecular states. "
        f"Branched fluorinated skeleton requires a fluorine-bearing carbon with three "
        f"fluorine-bearing carbon neighbors.\nFont used: {FONT}.\n",
        encoding="utf-8",
    )
    print(
        summary[
            ["label", "pool_percent", "AL_hit_percent", "difference_vs_pool",
             "difference_vs_literature"]
        ].to_string(index=False)
    )
    plt.show()
    return {"fig": fig, "summary": summary}


if __name__ == "__main__":
    run()