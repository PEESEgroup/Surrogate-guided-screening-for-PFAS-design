"""Pool ablation (Active_learning_after_1_cycles_(LCB)_for_PFAS_substitution.ipynb, cell 25)."""


def run(*, settings=None):
    settings = {} if settings is None else dict(settings)
    from pfas_al.data import BDEFragmentDataset
    from pfas_al.models import BDEFragmentModel
    from pfas_al.data import collate_fn
    from pfas_al.chemistry import dedup_by_fragment_pair
    from pfas_al.chemistry import enumerate_cf_bonds
    import gc
    import os
    from itertools import combinations
    import numpy as np
    import pandas as pd
    import torch
    import matplotlib.pyplot as plt
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem
    from sklearn.cluster import KMeans
    from torch.utils.data import DataLoader
    from tqdm.auto import tqdm
    from pfas_al.paths import ProjectPaths

    paths = settings.get("paths", ProjectPaths())
    AL_BASE_DIR = settings.get("AL_BASE_DIR", paths.root)
    ROUND = settings.get("ROUND", 10)
    POOL_CSV = settings.get("POOL_CSV", paths.pool(ROUND))
    ACTUAL_SELECTION_CSV = settings.get("ACTUAL_SELECTION_CSV", paths.selection(ROUND))
    OUTPUT_DIR = settings.get(
        "OUTPUT_DIR", os.path.join(AL_BASE_DIR, "ablation_studies", "kappa_clustering")
    )
    CACHE_CSV = settings.get(
        "CACHE_CSV", os.path.join(OUTPUT_DIR, f"pool_round_{ROUND}_predictions.csv.gz")
    )
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    MODEL_DIR_CANDIDATES = settings.get(
        "MODEL_DIR_CANDIDATES",
        [
            str(paths.round_dir(ROUND) / "checkpoints"),
            str(paths.round_dir(ROUND - 1) / "checkpoints"),
        ],
    )
    N_MODELS = settings.get("N_MODELS", 5)
    REPRODUCTION_TOLERANCE = settings.get("REPRODUCTION_TOLERANCE", 0.02)
    MIN_LOG_KI = settings.get("MIN_LOG_KI", -4.0)
    MAX_LOG_KI = settings.get("MAX_LOG_KI", -1.5)
    MIN_PERFLUORO_C = settings.get("MIN_PERFLUORO_C", 4)
    BDE_QUANTILE = settings.get("BDE_QUANTILE", 0.1)
    BATCH_SIZE = settings.get("BATCH_SIZE", 50)
    KMEANS_SEED = settings.get("KMEANS_SEED", 42)
    KMEANS_N_INIT = settings.get("KMEANS_N_INIT", 10)
    FP_RADIUS, FP_BITS = (2, 2048)
    KAPPAS = settings.get("KAPPAS", [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    KAPPA_USED = settings.get("KAPPA_USED", 2.0)
    INFERENCE_BATCH = settings.get("INFERENCE_BATCH", 256)
    fs = settings.get("fs", 12)
    FIGSIZE = settings.get("FIGSIZE", (5.6, 4.2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    settings.get("COLOR_GREEN", "#259D78")
    COLOR_BLACK = settings.get("COLOR_BLACK", "#252525")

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

    from pfas_al.descriptors import compute_log_ki_fast

    def count_perfluorinated_carbons(smiles):
        """OECD definition: C bonded to >=1 F and no H/Cl/Br/I."""
        if not isinstance(smiles, str):
            return 0
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return 0
        mol = Chem.AddHs(mol)
        count = 0
        for atom in mol.GetAtoms():
            if atom.GetSymbol() != "C":
                continue
            neighbours = [n.GetSymbol() for n in atom.GetNeighbors()]
            if "F" in neighbours and (not any((s in ("H", "Cl", "Br", "I") for s in neighbours))):
                count += 1
        return count

    def morgan_fp_bitvect(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return AllChem.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, nBits=FP_BITS)

    def morgan_fp_array(smiles):
        fp = morgan_fp_bitvect(smiles)
        return np.zeros(FP_BITS) if fp is None else np.array(fp)

    def load_ensemble(model_dir):
        models = []
        for index in range(1, N_MODELS + 1):
            path = os.path.join(model_dir, f"bde_finetuned_{index}.pt")
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            model = BDEFragmentModel().to(device)
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            model.eval()
            models.append(model)
        return models

    @torch.no_grad()
    def predict_bonds(bonds_df, models, desc="inference"):
        """Returns (mean, std) per bond row. std uses ddof = 0, as in the AL cell."""
        loader = DataLoader(
            BDEFragmentDataset(bonds_df),
            batch_size=INFERENCE_BATCH,
            shuffle=False,
            collate_fn=collate_fn,
        )
        member_predictions = []
        for model in tqdm(models, desc=desc, leave=False):
            predictions = []
            for parent, fragment1, fragment2, _ in loader:
                predictions.append(
                    model(parent.to(device), fragment1.to(device), fragment2.to(device))
                    .cpu()
                    .numpy()
                )
            member_predictions.append(np.concatenate(predictions))
        stacked = np.stack(member_predictions)
        return (stacked.mean(axis=0), stacked.std(axis=0))

    def enumerate_pool(smiles_list, desc):
        records = []
        for smiles in tqdm(smiles_list, desc=desc):
            records.extend(enumerate_cf_bonds(smiles))
        bonds = pd.DataFrame(records)
        if bonds.empty:
            return bonds
        bonds = dedup_by_fragment_pair(bonds)
        return bonds.drop_duplicates(subset=["molecule", "fragment_c", "fragment_f"]).reset_index(
            drop=True
        )

    actual = pd.read_csv(ACTUAL_SELECTION_CSV)
    print(f"Batch actually run: {len(actual)} molecules from {ACTUAL_SELECTION_CSV}")
    check_bonds = enumerate_pool(actual["molecule"].tolist(), "Enumerating bonds of the run batch")
    model_dir_used, reproduction = (None, {})
    for candidate_dir in MODEL_DIR_CANDIDATES:
        if not os.path.isdir(candidate_dir):
            print(f"  {candidate_dir}: not found, skipped")
            continue
        mean, std = predict_bonds(
            check_bonds,
            load_ensemble(candidate_dir),
            desc=f"checking {os.path.basename(os.path.dirname(candidate_dir))}",
        )
        scored = check_bonds.assign(bde_mean=mean, bde_std=std)
        weakest = scored.loc[scored.groupby("molecule")["bde_mean"].idxmin()]
        merged = actual.merge(
            weakest[["molecule", "bde_mean", "bde_std"]], on="molecule", how="inner"
        )
        deviation = float((merged["min_bde_mean"] - merged["bde_mean"]).abs().max())
        reproduction[candidate_dir] = deviation
        print(
            f"  {candidate_dir}\n    max |stored mu - reproduced mu| = {deviation:.4f} kcal/mol over {len(merged)} molecules"
        )
        if deviation <= REPRODUCTION_TOLERANCE:
            model_dir_used = candidate_dir
            break
    if model_dir_used is None:
        raise RuntimeError(
            f"No candidate ensemble reproduces the stored mu of {os.path.basename(ACTUAL_SELECTION_CSV)} within {REPRODUCTION_TOLERANCE} kcal/mol.\n"
            + "\n".join((f"  {k}: {v:.4f}" for k, v in reproduction.items()))
            + "\nAdd the correct checkpoint folder to MODEL_DIR_CANDIDATES before continuing; the ablation is only meaningful with the ensemble that did the selecting."
        )
    print(f"\nSelecting ensemble identified: {model_dir_used}")
    if os.path.exists(CACHE_CSV):
        print(f"Loading cached pool predictions: {CACHE_CSV}")
        mol_stats = pd.read_csv(CACHE_CSV)
    else:
        pool_df = pd.read_csv(POOL_CSV)
        smiles_column = "SMILES" if "SMILES" in pool_df.columns else "molecule"
        pool_smiles = pool_df[smiles_column].dropna().astype(str).unique().tolist()
        print(f"Pool molecules: {len(pool_smiles):,}")
        pool_bonds = enumerate_pool(pool_smiles, "Enumerating CF2/CF3 C-F bonds")
        print(f"Unique C-F bond records: {len(pool_bonds):,}")
        mean, std = predict_bonds(pool_bonds, load_ensemble(model_dir_used), desc="pool inference")
        pool_bonds["bde_mean"], pool_bonds["bde_std"] = (mean, std)
        weakest = pool_bonds.loc[pool_bonds.groupby("molecule")["bde_mean"].idxmin()][
            ["molecule", "fragment_c", "fragment_f", "bde_mean", "bde_std"]
        ].rename(columns={"bde_mean": "min_bde_mean", "bde_std": "weakest_bond_std"})
        mol_stats = (
            pool_bonds.groupby("molecule")
            .agg(n_cf_bonds=("bde_mean", "count"))
            .reset_index()
            .merge(weakest, on="molecule", how="left")
        )
        tqdm.pandas(desc="log Ki (fast)")
        mol_stats["log_Ki"] = mol_stats["molecule"].progress_apply(compute_log_ki_fast)
        tqdm.pandas(desc="nCF")
        mol_stats["nCF"] = mol_stats["molecule"].progress_apply(count_perfluorinated_carbons)
        mol_stats.to_csv(CACHE_CSV, index=False)
        del pool_bonds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    valid = mol_stats[
        (mol_stats["log_Ki"] > MIN_LOG_KI)
        & (mol_stats["log_Ki"] < MAX_LOG_KI)
        & (mol_stats["nCF"] >= MIN_PERFLUORO_C)
    ].copy()
    threshold = valid["min_bde_mean"].quantile(BDE_QUANTILE)
    candidates = valid[valid["min_bde_mean"] <= threshold].copy().reset_index(drop=True)
    print(f"\nValid surfactants          : {len(valid):,} / {len(mol_stats):,}")
    print(f"BDE pre-filter threshold   : {threshold:.1f} kcal/mol")
    print(f"Candidates after pre-filter: {len(candidates):,}")
    print("\nComputing fingerprints for the candidate set ...")
    fingerprints = np.stack([morgan_fp_array(s) for s in tqdm(candidates["molecule"])])
    bitvects = [morgan_fp_bitvect(s) for s in candidates["molecule"]]
    n_clusters = min(BATCH_SIZE, len(candidates))
    kmeans = KMeans(n_clusters=n_clusters, random_state=KMEANS_SEED, n_init=KMEANS_N_INIT)
    candidates["cluster"] = kmeans.fit_predict(fingerprints)

    def select_batch(kappa, use_kmeans):
        """Reproduces the AL selection: best LCB per cluster, or plain top-N by LCB."""
        scored = candidates.assign(
            lcb=candidates["min_bde_mean"] - kappa * candidates["weakest_bond_std"]
        )
        if not use_kmeans:
            return scored.nsmallest(BATCH_SIZE, "lcb").reset_index(drop=True)
        picks = [
            group.loc[group["lcb"].idxmin()] for _, group in scored.groupby("cluster") if len(group)
        ]
        return pd.DataFrame(picks).reset_index(drop=True)

    def mean_pairwise_tanimoto(index_list):
        fps = [bitvects[i] for i in index_list if bitvects[i] is not None]
        if len(fps) < 2:
            return np.nan
        sims = [
            s
            for i, fp in enumerate(fps[:-1])
            for s in DataStructs.BulkTanimotoSimilarity(fp, fps[i + 1 :])
        ]
        return float(np.mean(sims))

    index_of = {smiles: i for i, smiles in enumerate(candidates["molecule"])}
    actual_set = set(actual["molecule"])
    batches, rows = ({}, [])
    for use_kmeans in (True, False):
        for kappa in KAPPAS:
            batch = select_batch(kappa, use_kmeans)
            key = (kappa, use_kmeans)
            batches[key] = batch
            indices = [index_of[s] for s in batch["molecule"] if s in index_of]
            selected_set = set(batch["molecule"])
            rows.append(
                {
                    "kappa": kappa,
                    "kmeans": use_kmeans,
                    "n_selected": len(batch),
                    "overlap_with_run_batch": len(selected_set & actual_set),
                    "jaccard_with_run_batch": len(selected_set & actual_set)
                    / len(selected_set | actual_set),
                    "pred_bde_min": batch["min_bde_mean"].min(),
                    "pred_bde_median": batch["min_bde_mean"].median(),
                    "pred_bde_max": batch["min_bde_mean"].max(),
                    "sigma_median": batch["weakest_bond_std"].median(),
                    "sigma_max": batch["weakest_bond_std"].max(),
                    "mean_pairwise_tanimoto": mean_pairwise_tanimoto(indices),
                    "clusters_represented": batch["cluster"].nunique(),
                    "log_Ki_median": batch["log_Ki"].median(),
                    "nCF_median": batch["nCF"].median(),
                }
            )
    T1 = settings.get("T1", pd.DataFrame(rows))
    overlap_rows = []
    for (key_a, batch_a), (key_b, batch_b) in combinations(batches.items(), 2):
        set_a, set_b = (set(batch_a["molecule"]), set(batch_b["molecule"]))
        overlap_rows.append(
            {
                "kappa_a": key_a[0],
                "kmeans_a": key_a[1],
                "kappa_b": key_b[0],
                "kmeans_b": key_b[1],
                "shared_molecules": len(set_a & set_b),
                "jaccard": len(set_a & set_b) / len(set_a | set_b),
            }
        )
    T2 = settings.get("T2", pd.DataFrame(overlap_rows))
    membership = []
    for key, batch in batches.items():
        for smiles in batch["molecule"]:
            membership.append({"molecule": smiles, "kappa": key[0], "kmeans": key[1]})
    T3 = settings.get(
        "T3",
        pd.DataFrame(membership)
        .assign(
            setting=lambda df: df.apply(
                lambda r: f"kappa={r['kappa']:g}{('+kmeans' if r['kmeans'] else '')}", axis=1
            )
        )
        .groupby("molecule")["setting"]
        .apply(lambda s: "; ".join(sorted(s)))
        .reset_index()
        .assign(
            n_settings=lambda df: df["setting"].str.count(";") + 1,
            selected_in_run_batch=lambda df: df["molecule"].isin(actual_set),
        )
        .merge(
            candidates[
                ["molecule", "min_bde_mean", "weakest_bond_std", "log_Ki", "nCF", "cluster"]
            ],
            on="molecule",
            how="left",
        )
        .sort_values(["n_settings", "min_bde_mean"], ascending=[False, True])
        .reset_index(drop=True),
    )
    for name, table in (
        ("T1_batch_properties", T1),
        ("T2_pairwise_overlap", T2),
        ("T3_molecule_membership", T3),
    ):
        table.to_csv(os.path.join(OUTPUT_DIR, f"{name}.csv"), index=False)
    print("\nT1: batch properties")
    print(T1.round(3).to_string(index=False))
    short = T1[T1["n_selected"] < BATCH_SIZE]
    if len(short):
        print(
            f"\nNOTE: {len(short)} setting(s) returned fewer than {BATCH_SIZE} molecules, because k-means produced fewer distinct clusters than requested (duplicate fingerprints in the candidate set)."
        )
    reference = batches[KAPPA_USED, True]
    print(
        f"\nSetting actually used (kappa = {KAPPA_USED:g}, k-means on) reproduces {len(set(reference['molecule']) & actual_set)}/{len(actual)} of the run batch."
    )
    fig, ax = plt.subplots(figsize=FIGSIZE)
    reference_set = set(reference["molecule"])
    for use_kmeans, color, marker, label in (
        (True, COLOR_BLUE, "o", "With k-means"),
        (False, COLOR_RED, "s", "Without k-means"),
    ):
        shared = [
            len(set(batches[kappa, use_kmeans]["molecule"]) & reference_set) for kappa in KAPPAS
        ]
        ax.plot(
            KAPPAS,
            shared,
            marker=marker,
            ls="-" if use_kmeans else "--",
            color=color,
            ms=5,
            lw=1.5,
            label=label,
        )
    ax.axvline(KAPPA_USED, color=COLOR_BLACK, ls=":", lw=1.0)
    ax.set_xlabel("$\\kappa$ in LCB = $\\mu - \\kappa\\sigma$")
    ax.set_ylabel(f"Molecules shared with the\n$\\kappa$ = {KAPPA_USED:g} + k-means batch")
    ax.set_ylim(0, BATCH_SIZE + 2)
    legend_above(ax, ncol=2)
    save(fig, "selection_overlap_vs_kappa")
    fig, ax = plt.subplots(figsize=FIGSIZE)
    positions, data, colors = ([], [], [])
    for offset, (use_kmeans, color) in enumerate(((True, COLOR_BLUE), (False, COLOR_RED))):
        for kappa in KAPPAS:
            positions.append(kappa + (offset - 0.5) * 0.18)
            data.append(batches[kappa, use_kmeans]["min_bde_mean"].values)
            colors.append(color)
    box = ax.boxplot(
        data,
        positions=positions,
        widths=0.15,
        showfliers=False,
        patch_artist=True,
        medianprops=dict(color="black", lw=1.1),
        whiskerprops=dict(lw=0.8),
        capprops=dict(lw=0.8),
    )
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.45)
        patch.set_edgecolor("black")
        patch.set_linewidth(0.7)
    ax.axhline(threshold, color=COLOR_GRAY, ls="--", lw=1.0)
    ax.annotate(
        f"Pre-filter cutoff {threshold:.1f}",
        xy=(KAPPAS[-1], threshold),
        xytext=(0, 4),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=fs,
    )
    ax.set_xticks(KAPPAS)
    ax.set_xticklabels([f"{kappa:g}" for kappa in KAPPAS])
    ax.set_xlabel("$\\kappa$ in LCB = $\\mu - \\kappa\\sigma$")
    ax.set_ylabel("Predicted min BDE of batch (kcal mol$^{-1}$)")
    legend_above(
        ax,
        handles=[
            plt.Line2D(
                [], [], marker="s", ls="none", color=COLOR_BLUE, alpha=0.6, label="With k-means"
            ),
            plt.Line2D(
                [], [], marker="s", ls="none", color=COLOR_RED, alpha=0.6, label="Without k-means"
            ),
        ],
        ncol=2,
    )
    save(fig, "batch_predicted_bde_vs_kappa")
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for use_kmeans, color, marker, label in (
        (True, COLOR_BLUE, "o", "With k-means"),
        (False, COLOR_RED, "s", "Without k-means"),
    ):
        values = T1[T1["kmeans"] == use_kmeans].sort_values("kappa")
        ax.plot(
            values["kappa"],
            values["mean_pairwise_tanimoto"],
            marker=marker,
            ls="-" if use_kmeans else "--",
            color=color,
            ms=5,
            lw=1.5,
            label=label,
        )
    ax.axvline(KAPPA_USED, color=COLOR_BLACK, ls=":", lw=1.0)
    ax.set_xlabel("$\\kappa$ in LCB = $\\mu - \\kappa\\sigma$")
    ax.set_ylabel("Mean pairwise Tanimoto within batch\n(lower = more diverse)")
    legend_above(ax, ncol=2)
    save(fig, "batch_diversity_vs_kappa")
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for use_kmeans, color, marker, label in (
        (True, COLOR_BLUE, "o", "With k-means"),
        (False, COLOR_RED, "s", "Without k-means"),
    ):
        values = T1[T1["kmeans"] == use_kmeans].sort_values("kappa")
        ax.plot(
            values["kappa"],
            values["sigma_median"],
            marker=marker,
            ls="-" if use_kmeans else "--",
            color=color,
            ms=5,
            lw=1.5,
            label=label,
        )
    ax.axhline(candidates["weakest_bond_std"].median(), color=COLOR_GRAY, ls="--", lw=1.0)
    ax.annotate(
        "Median $\\sigma$ of candidate pool",
        xy=(KAPPAS[-1], candidates["weakest_bond_std"].median()),
        xytext=(0, 4),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=fs,
    )
    ax.axvline(KAPPA_USED, color=COLOR_BLACK, ls=":", lw=1.0)
    ax.set_xlabel("$\\kappa$ in LCB = $\\mu - \\kappa\\sigma$")
    ax.set_ylabel("Median $\\sigma$ of selected batch (kcal mol$^{-1}$)")
    legend_above(ax, ncol=2)
    save(fig, "batch_sigma_vs_kappa")
    print(f"\nSaved to: {OUTPUT_DIR}")
    print(
        "Selection only: this shows which molecules each setting picks, not which setting yields better DFT outcomes. Molecules unique to a setting have no DFT label; T3 lists them if you want to evaluate any of them."
    )
    return {"T1": T1, "T2": T2, "T3": T3}
