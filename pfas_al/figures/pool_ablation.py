"""Pool ablation (Active_learning_after_1_cycles_(LCB)_for_PFAS_substitution.ipynb, cell 26).
"""

def run(*, settings=None):
    settings = {} if settings is None else dict(settings)
    import os
    from itertools import combinations

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem

    from pfas_al.paths import ProjectPaths

    RDLogger.DisableLog("rdApp.*")

    paths = settings.get("paths", ProjectPaths())
    AL_BASE_DIR = settings.get("AL_BASE_DIR", paths.root)
    ROUND = settings.get("ROUND", 10)
    OUTPUT_DIR = settings.get(
        "OUTPUT_DIR", os.path.join(AL_BASE_DIR, "ablation_studies", "kappa_clustering")
    )
    ROUND_DIR = os.path.dirname(paths.labels(ROUND))
    ABLATION_DIR = settings.get("ABLATION_DIR", os.path.join(ROUND_DIR, "kappa_ablation"))
    CACHE_CSV = settings.get(
        "CACHE_CSV", os.path.join(OUTPUT_DIR, f"pool_round_{ROUND}_predictions.csv.gz")
    )
    SELECTION_CSV = settings.get("SELECTION_CSV", paths.selection(ROUND))
    DFT_CSV = settings.get("DFT_CSV", paths.labels(ROUND))
    REBUILD = settings.get("rebuild", True)
    KAPPAS_BUILD = settings.get("KAPPAS", [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    LOGKI_HIT = settings.get("LOGKI_HIT", -3.0)
    FP_RADIUS = settings.get("FP_RADIUS", 2)
    FP_BITS = settings.get("FP_BITS", 2048)
    TIE_TOLERANCE = settings.get("TIE_TOLERANCE", 1e-9)
    KAPPA_USED = settings.get("KAPPA_USED", 2.0)
    BDE_HIT = settings.get("BDE_HIT", 106.5)
    MIN_LOG_KI, MAX_LOG_KI, MIN_PERFLUORO_C = (-4.0, -1.5, 4)
    BDE_QUANTILE = settings.get("BDE_QUANTILE", 0.1)
    fs = settings.get("fs", 12)
    FIGSIZE = settings.get("FIGSIZE", (5.6, 4.2))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(ABLATION_DIR, exist_ok=True)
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
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
            "figure.dpi": 140,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    BLUE, RED, GRAY, GREEN, BLACK = ("#3B6FB6", "#D9544D", "#8B929A", "#259D78", "#252525")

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
            fig.savefig(os.path.join(OUTPUT_DIR, f"{name}.{ext}"), bbox_inches="tight")
        print("saved", name)
        plt.show()

    def canonical(smiles):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        return Chem.MolToSmiles(mol) if mol is not None else None

    def fingerprint(smiles):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        return (
            None
            if mol is None
            else AllChem.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, nBits=FP_BITS)
        )

    A1_PATH = os.path.join(ABLATION_DIR, "A1_batch_properties.csv")
    A2_PATH = os.path.join(ABLATION_DIR, "A2_pairwise_overlap.csv")
    A3_PATH = os.path.join(ABLATION_DIR, "A3_molecule_membership.csv")
    PARTITION_PATH = os.path.join(ABLATION_DIR, "reconstructed_partition.csv")
    VERIFICATION_PATH = os.path.join(ABLATION_DIR, "partition_verification.csv")
    PAIRS_PATH = os.path.join(ABLATION_DIR, "kappa_pairs_corrected.csv")
    summary = {}

    # ------------------------------------------------------------------
    # Stage 1 - verified partition and ablation tables
    # ------------------------------------------------------------------
    if REBUILD:
        selection = pd.read_csv(SELECTION_CSV)
        pool_all = pd.read_csv(CACHE_CSV)
        pool_all["_canonical"] = pool_all["molecule"].map(canonical)
        valid_build = pool_all[
            (pool_all["log_Ki"] > MIN_LOG_KI)
            & (pool_all["log_Ki"] < MAX_LOG_KI)
            & (pool_all["nCF"] >= MIN_PERFLUORO_C)
        ]
        cutoff = valid_build["min_bde_mean"].quantile(BDE_QUANTILE)
        cand = valid_build[valid_build["min_bde_mean"] <= cutoff].reset_index(drop=True).copy()
        selection["_canonical"] = selection["molecule"].map(canonical)
        print(
            f"valid surfactants {len(valid_build):,} | cutoff {cutoff:.2f} | "
            f"candidates {len(cand)} | winners {len(selection)}"
        )
        absent = set(selection["_canonical"]) - set(cand["_canonical"])
        if absent:
            raise RuntimeError(f"{len(absent)} selected molecules are outside the candidate set")

        winner_cluster = dict(zip(selection["_canonical"], selection["cluster"]))
        winner_fps = [fingerprint(s) for s in selection["_canonical"]]
        winner_clusters = list(selection["cluster"])

        cluster_ids, similarities = [], []
        for smiles in cand["_canonical"]:
            if smiles in winner_cluster:
                cluster_ids.append(int(winner_cluster[smiles]))
                similarities.append(1.0)
                continue
            sims = DataStructs.BulkTanimotoSimilarity(fingerprint(smiles), winner_fps)
            best = int(np.argmax(sims))
            cluster_ids.append(int(winner_clusters[best]))
            similarities.append(float(sims[best]))
        cand["cluster"] = cluster_ids
        cand["similarity_to_winner"] = similarities
        cand["is_winner"] = cand["_canonical"].isin(winner_cluster)
        for kappa in KAPPAS_BUILD:
            cand[f"lcb_{kappa:g}"] = (
                cand["min_bde_mean"] - kappa * cand["weakest_bond_std"]
            )
        sizes = cand["cluster"].value_counts()
        print(
            f"cluster sizes: {sizes.min()}-{sizes.max()} (median {sizes.median():.0f}); "
            f"{cand['cluster'].nunique()} clusters populated"
        )

        lcb_used = f"lcb_{KAPPA_USED:g}"
        checks = []
        for smiles, cluster in winner_cluster.items():
            members = cand[cand["cluster"] == cluster]
            winner_value = float(members.loc[members["_canonical"] == smiles, lcb_used].iloc[0])
            best_value = float(members[lcb_used].min())
            # A tie means another member matches the best LCB, so idxmin could
            # have returned either one; the stored winner is kept in that case.
            n_at_best = int((members[lcb_used] <= best_value + TIE_TOLERANCE).sum())
            checks.append(
                {
                    "cluster": cluster,
                    "cluster_size": len(members),
                    "stored_winner_lcb": winner_value,
                    "best_member_lcb": best_value,
                    "tie": bool(
                        n_at_best > 1 and abs(winner_value - best_value) <= TIE_TOLERANCE
                    ),
                    "verified": bool(winner_value <= best_value + TIE_TOLERANCE),
                }
            )
        checks_df = pd.DataFrame(checks).sort_values("cluster")
        checks_df.to_csv(VERIFICATION_PATH, index=False)
        verified = set(checks_df.loc[checks_df["verified"], "cluster"])
        n_ties = int(checks_df["tie"].sum())
        print(f"\n{'=' * 72}\nVERIFICATION\n{'=' * 72}")
        print(
            f"{len(verified)} of {len(winner_cluster)} clusters verified "
            f"({n_ties} resolved as exact ties)"
        )
        failed = checks_df[~checks_df["verified"]]
        if len(failed):
            print(f"{len(failed)} failed and are excluded:")
            print(
                failed[["cluster", "cluster_size", "stored_winner_lcb", "best_member_lcb"]]
                .round(2)
                .to_string(index=False)
            )
        if len(verified) < 0.8 * len(winner_cluster):
            print(
                "\nWARNING: most clusters failed; the nearest-winner assignment is not "
                "recovering the original partition. Do not use this ablation."
            )
        cand.to_csv(PARTITION_PATH, index=False)
        working = cand[cand["cluster"].isin(verified)].reset_index(drop=True)
        print(f"working set: {len(working)} candidates across {len(verified)} verified clusters")

        n_picks = len(verified)
        fps = {row["_canonical"]: fingerprint(row["_canonical"]) for _, row in working.iterrows()}

        def select(kappa, use_clustering):
            column = f"lcb_{kappa:g}"
            if not use_clustering:
                return working.nsmallest(n_picks, column)
            return pd.DataFrame(
                [group.loc[group[column].idxmin()] for _, group in working.groupby("cluster")]
            )

        def mean_similarity(frame):
            members = [fps[s] for s in frame["_canonical"] if fps.get(s) is not None]
            if len(members) < 2:
                return np.nan
            sims = [
                s
                for i, fp in enumerate(members[:-1])
                for s in DataStructs.BulkTanimotoSimilarity(fp, members[i + 1 :])
            ]
            return float(np.mean(sims))

        reference_set = set(select(KAPPA_USED, True)["_canonical"])
        stored_verified = set(selection.loc[selection["cluster"].isin(verified), "_canonical"])
        if reference_set != stored_verified:
            raise RuntimeError(
                "kappa = 2 on the verified partition does not return the stored winners"
            )
        print(
            f"kappa = {KAPPA_USED:g} + clustering returns the stored winners exactly "
            f"({len(reference_set)}/{len(reference_set)})"
        )

        built, table_rows = {}, []
        for use_clustering in (True, False):
            for kappa in KAPPAS_BUILD:
                batch = select(kappa, use_clustering)
                built[(kappa, use_clustering)] = batch
                chosen = set(batch["_canonical"])
                table_rows.append(
                    {
                        "kappa": kappa,
                        "clustering": use_clustering,
                        "n_selected": len(batch),
                        "shared_with_run_batch": len(chosen & reference_set),
                        "changed_vs_run_batch": len(reference_set - chosen),
                        "jaccard_with_run_batch": len(chosen & reference_set)
                        / len(chosen | reference_set),
                        "pred_bde_min": batch["min_bde_mean"].min(),
                        "pred_bde_median": batch["min_bde_mean"].median(),
                        "pred_bde_max": batch["min_bde_mean"].max(),
                        "sigma_median": batch["weakest_bond_std"].median(),
                        "mean_pairwise_tanimoto": mean_similarity(batch),
                        "clusters_represented": batch["cluster"].nunique(),
                        "log_Ki_median": batch["log_Ki"].median(),
                        "nCF_median": batch["nCF"].median(),
                    }
                )
        pd.DataFrame(table_rows).to_csv(A1_PATH, index=False)
        pd.DataFrame(
            [
                {
                    "kappa_a": a[0],
                    "clustering_a": a[1],
                    "kappa_b": b[0],
                    "clustering_b": b[1],
                    "shared": len(set(x["_canonical"]) & set(y["_canonical"])),
                    "jaccard": len(set(x["_canonical"]) & set(y["_canonical"]))
                    / len(set(x["_canonical"]) | set(y["_canonical"])),
                }
                for (a, x), (b, y) in combinations(built.items(), 2)
            ]
        ).to_csv(A2_PATH, index=False)
        membership_rows = [
            {
                "molecule": row["molecule"],
                "_canonical": row["_canonical"],
                "setting": f"kappa={kappa:g}" + ("+cluster" if use else ""),
            }
            for (kappa, use), batch in built.items()
            for _, row in batch.iterrows()
        ]
        (
            pd.DataFrame(membership_rows)
            .groupby(["molecule", "_canonical"])["setting"]
            .apply(lambda s: "; ".join(sorted(s)))
            .reset_index()
            .merge(
                cand[
                    [
                        "_canonical",
                        "cluster",
                        "min_bde_mean",
                        "weakest_bond_std",
                        "log_Ki",
                        "nCF",
                        "is_winner",
                    ]
                ],
                on="_canonical",
                how="left",
            )
            .to_csv(A3_PATH, index=False)
        )

        dft_lookup = {}
        if os.path.exists(DFT_CSV):
            labels_df = pd.read_csv(DFT_CSV)
            bde_column = next(c for c in ("dft_bde", "bde") if c in labels_df.columns)
            dft_lookup = {
                canonical(s): v for s, v in zip(labels_df["molecule"], labels_df[bde_column])
            }
        kappa0 = built[(min(KAPPAS_BUILD), True)].set_index("cluster")
        pair_rows = []
        for cluster in sorted(verified):
            alternative = kappa0.loc[cluster]
            winner_smiles = selection.loc[selection["cluster"] == cluster, "_canonical"].iloc[0]
            if alternative["_canonical"] == winner_smiles:
                continue
            winner = cand[cand["_canonical"] == winner_smiles].iloc[0]
            pair_rows.append(
                {
                    "cluster": cluster,
                    "cluster_size": int((cand["cluster"] == cluster).sum()),
                    "kappa0_molecule": alternative["molecule"],
                    "kappa0_fragment_c": alternative.get("fragment_c"),
                    "kappa0_fragment_f": alternative.get("fragment_f"),
                    "kappa0_min_bde_mean": alternative["min_bde_mean"],
                    "kappa0_weakest_bond_std": alternative["weakest_bond_std"],
                    "kappa0_log_Ki": alternative["log_Ki"],
                    "kappa0_nCF": alternative["nCF"],
                    "kappa0_dft_bde": dft_lookup.get(alternative["_canonical"], np.nan),
                    "kappa2_molecule": winner["molecule"],
                    "kappa2_min_bde_mean": winner["min_bde_mean"],
                    "kappa2_weakest_bond_std": winner["weakest_bond_std"],
                    "kappa2_log_Ki": winner["log_Ki"],
                    "kappa2_nCF": winner["nCF"],
                    "kappa2_dft_bde": dft_lookup.get(winner_smiles, np.nan),
                }
            )
        pairs_df = pd.DataFrame(pair_rows)
        if len(pairs_df):
            pairs_df["delta_bde"] = pairs_df["kappa0_dft_bde"] - pairs_df["kappa2_dft_bde"]
            pairs_df["kappa0_is_hit"] = (pairs_df["kappa0_dft_bde"] < BDE_HIT) & (
                pairs_df["kappa0_log_Ki"] > LOGKI_HIT
            )
            pairs_df["kappa2_is_hit"] = (pairs_df["kappa2_dft_bde"] < BDE_HIT) & (
                pairs_df["kappa2_log_Ki"] > LOGKI_HIT
            )
        pairs_df.to_csv(PAIRS_PATH, index=False)
        summary.update(
            {
                "verified_clusters": len(verified),
                "total_clusters": len(winner_cluster),
                "ties_resolved": n_ties,
                "discordant_clusters": len(pairs_df),
            }
        )
        print(f"\ndiscordant clusters (kappa = 0 would differ): {len(pairs_df)}")
        print(f"tables written to {ABLATION_DIR}\n")

    # ------------------------------------------------------------------
    # Stage 2 - tables: corrected (A1/A3) if present, else the legacy T1/T3
    # ------------------------------------------------------------------
    corrected = os.path.exists(A1_PATH) and os.path.exists(A3_PATH)

    if corrected:
        T1 = settings.get("T1", pd.read_csv(A1_PATH))
        T3 = settings.get("T3", pd.read_csv(A3_PATH))
        CLUSTER_FLAG, TAG_SUFFIX = "clustering", "+cluster"
        partition = pd.read_csv(PARTITION_PATH) if os.path.exists(PARTITION_PATH) else None
        print(f"using the corrected tables in {ABLATION_DIR}")
    else:
        T1 = settings.get("T1", pd.read_csv(os.path.join(OUTPUT_DIR, "T1_batch_properties.csv")))
        T3 = settings.get("T3", pd.read_csv(os.path.join(OUTPUT_DIR, "T3_molecule_membership.csv")))
        CLUSTER_FLAG, TAG_SUFFIX = "kmeans", "+kmeans"
        partition = None
        print(
            "WARNING: corrected tables not found in "
            f"{ABLATION_DIR}; using T1/T3 in {OUTPUT_DIR}.\n"
            "         That partition reproduces only 39 of the 50 selected molecules,\n"
            "         so panels A, D and E are not the batch that was run."
        )

    pool = pd.read_csv(CACHE_CSV)
    KAPPAS = settings.get("KAPPAS", sorted(T1["kappa"].unique()))

    if partition is not None:
        candidates = partition
        threshold = candidates["min_bde_mean"].max()
    else:
        valid = pool[
            (pool["log_Ki"] > MIN_LOG_KI)
            & (pool["log_Ki"] < MAX_LOG_KI)
            & (pool["nCF"] >= MIN_PERFLUORO_C)
        ]
        threshold = valid["min_bde_mean"].quantile(BDE_QUANTILE)
        candidates = valid[valid["min_bde_mean"] <= threshold]

    def batch_molecules(kappa, kmeans):
        tag = f"kappa={kappa:g}" + (TAG_SUFFIX if kmeans else "")
        mask = T3["setting"].str.split("; ").apply(lambda tags: tag in tags)
        return set(T3.loc[mask, "molecule"])

    batches = {
        (kappa, kmeans): batch_molecules(kappa, kmeans)
        for kmeans in (True, False)
        for kappa in KAPPAS
    }
    reference = batches[KAPPA_USED, True]
    dft = pd.read_csv(DFT_CSV) if os.path.exists(DFT_CSV) else None

    def series(kmeans, column):
        rows = T1[T1[CLUSTER_FLAG].astype(bool) == kmeans]
        return rows.sort_values("kappa")[column].to_numpy()

    STYLE = settings.get(
        "STYLE",
        {
            True: dict(color=BLUE, marker="o", ls="-", label="With k-means"),
            False: dict(color=RED, marker="s", ls="--", label="Without k-means"),
        },
    )

    # ------------------------------------------------------------------
    # A. Selection overlap
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=FIGSIZE)
    batch_size = int(T1["n_selected"].max())
    for kmeans in (True, False):
        shared = [len(batches[kappa, kmeans] & reference) for kappa in KAPPAS]
        ax.plot(KAPPAS, shared, ms=5, lw=1.6, **STYLE[kmeans])
    ax.axvline(KAPPA_USED, color=BLACK, ls=":", lw=1.0)
    changed_kappa = batch_size - len(batches[min(KAPPAS), True] & reference)
    changed_kmeans = batch_size - len(batches[KAPPA_USED, False] & reference)
    ax.annotate(
        f"$\\kappa$ changes {changed_kappa} of {batch_size}",
        xy=(min(KAPPAS), batch_size - changed_kappa),
        xytext=(10, -26),
        textcoords="offset points",
        fontsize=fs,
        color=BLUE,
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0),
    )
    ax.annotate(
        f"k-means changes {changed_kmeans} of {batch_size}",
        xy=(KAPPA_USED, batch_size - changed_kmeans),
        xytext=(-8, 26),
        textcoords="offset points",
        ha="right",
        fontsize=fs,
        color=RED,
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.0),
    )
    ax.set_xlabel("$\\kappa$ in LCB = $\\mu - \\kappa\\sigma$ (kcal mol$^{-1}$)")
    ax.set_ylabel(f"Molecules shared with the\n$\\kappa$ = {KAPPA_USED:g} + k-means batch")
    ax.set_ylim(0, batch_size * 1.1)
    ax.set_yticks(np.linspace(0, batch_size, 6).astype(int))
    legend_above(ax, ncol=2)
    save(fig, "fig1_selection_overlap")

    # ------------------------------------------------------------------
    # B. Predicted BDE of each batch against the candidate set
    # ------------------------------------------------------------------
    SHOWN_KAPPAS = settings.get("SHOWN_KAPPAS", [k for k in KAPPAS if float(k).is_integer()])
    mu_of = dict(zip(pool["molecule"], pool["min_bde_mean"]))
    rows = [
        (
            "Candidate set\n(n = %d)" % len(candidates),
            candidates["min_bde_mean"].to_numpy(),
            GRAY,
            None,
        )
    ]
    for kmeans in (True, False):
        for kappa in SHOWN_KAPPAS:
            values = np.array([mu_of[m] for m in batches[kappa, kmeans] if m in mu_of])
            label = f"$\\kappa$ = {kappa:g}" + ("  + k-means" if kmeans else "")
            rows.append((label, values, STYLE[kmeans]["color"], kmeans))
    fig, ax = plt.subplots(figsize=(FIGSIZE[0], 0.44 * len(rows) + 1.5))
    rng_jitter = np.random.default_rng(0)
    for position, (label, values, color, kmeans) in enumerate(rows):
        y = len(rows) - 1 - position
        if len(values) == 0:
            continue
        if kmeans is None:
            density = np.histogram(values, bins=28, density=True)[0]
            edges = np.histogram(values, bins=28)[1]
            centres = 0.5 * (edges[:-1] + edges[1:])
            height = 0.34 * density / density.max()
            ax.fill_between(centres, y - height, y + height, color=color, alpha=0.35, lw=0)
        else:
            ax.scatter(
                values,
                y + rng_jitter.uniform(-0.16, 0.16, len(values)),
                s=13,
                color=color,
                alpha=0.55,
                linewidths=0,
            )
        ax.plot([np.median(values)] * 2, [y - 0.3, y + 0.3], color=BLACK, lw=1.6, zorder=4)
        ax.plot([np.min(values), np.max(values)], [y, y], color=color, lw=0.9, alpha=0.8, zorder=1)
    ax.axvline(threshold, color=BLACK, ls="--", lw=1.0)
    ax.annotate(
        f"Pre-filter cutoff {threshold:.1f} kcal mol$^{{-1}}$",
        xy=(threshold, len(rows) - 0.35),
        xytext=(-5, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=fs,
    )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for label, *_ in rows][::-1])
    ax.set_ylim(-0.7, len(rows) - 0.2)
    ax.set_xlabel("Predicted C-F BDE (kcal mol$^{-1}$)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    spread = max((np.ptp(values) for _, values, _, km in rows if km is not None and len(values)))
    ax.text(
        0.5,
        -0.16,
        f"Vertical bar = median. Every batch spans the same {spread:.1f} kcal mol$^{{-1}}$ window.",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=fs,
        color=GRAY,
    )
    legend_above(
        ax,
        handles=[
            Patch(facecolor=GRAY, alpha=0.35, label="Candidate set"),
            Line2D([], [], marker="o", ls="none", color=BLUE, label="With k-means"),
            Line2D([], [], marker="s", ls="none", color=RED, label="Without k-means"),
        ],
        ncol=3,
    )
    save(fig, "fig2_batch_predicted_bde")

    # ------------------------------------------------------------------
    # C. Predicted vs achieved, for the batch that was run
    # ------------------------------------------------------------------
    if dft is not None and "dft_bde" in dft.columns:
        merged = dft.merge(
            pool[["molecule", "min_bde_mean"]], on="molecule", how="left", suffixes=("", "_pool")
        )
        predicted = merged["min_bde_mean"].to_numpy(dtype=float)
        achieved = merged["dft_bde"].to_numpy(dtype=float)
        bias = np.nanmean(achieved - predicted)
        fig, ax = plt.subplots(figsize=FIGSIZE)
        below = achieved < BDE_HIT
        ax.scatter(
            predicted[~below],
            achieved[~below],
            s=26,
            color=GRAY,
            alpha=0.65,
            linewidths=0,
            label=f"DFT $\\geq$ {BDE_HIT:g} kcal mol$^{{-1}}$",
        )
        ax.scatter(
            predicted[below],
            achieved[below],
            s=38,
            color=GREEN,
            alpha=0.95,
            edgecolor="white",
            linewidths=0.5,
            label=f"DFT < {BDE_HIT:g} kcal mol$^{{-1}}$",
        )
        limits = [np.nanmin([predicted, achieved]) - 1.5, np.nanmax([predicted, achieved]) + 1.5]
        ax.plot(limits, limits, ls="--", lw=1.0, color=BLACK, label="Parity")
        ax.axhline(BDE_HIT, color=GREEN, ls=":", lw=1.2)
        ax.axvline(threshold, color=BLACK, ls="--", lw=1.0)
        ax.annotate(
            f"Pre-filter cutoff {threshold:.1f} kcal mol$^{{-1}}$",
            xy=(threshold, limits[0]),
            xytext=(20, 6),
            textcoords="offset points",
            rotation=90,
            ha="right",
            va="bottom",
            fontsize=fs,
        )
        ax.annotate(
            f"Hit threshold {BDE_HIT:g} kcal mol$^{{-1}}$",
            xy=(limits[0], BDE_HIT),
            xytext=(4, 4),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=fs,
            color=GREEN,
        )
        ax.text(
            0.03,
            0.97,
            f"Mean DFT $-$ predicted = {bias:.1f} kcal mol$^{{-1}}$\n"
            f"{int(np.nansum(below))} of {len(achieved)} below the hit threshold",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=fs,
        )
        ax.set_xlim(*limits)
        ax.set_ylim(*limits)
        ax.set_xlabel("Predicted C-F BDE (kcal mol$^{-1}$)")
        ax.set_ylabel("DFT C-F BDE (kcal mol$^{-1}$)")
        legend_above(ax, ncol=2)
        save(fig, "fig3_predicted_vs_achieved")
    else:
        print(f"Skipped fig3: {DFT_CSV} not found or has no dft_bde column.")

    # ------------------------------------------------------------------
    # D. Batch diversity
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for kmeans in (True, False):
        ax.plot(KAPPAS, series(kmeans, "mean_pairwise_tanimoto"), ms=5, lw=1.6, **STYLE[kmeans])
    ax.axvline(KAPPA_USED, color=BLACK, ls=":", lw=1.0)
    no_kmeans = series(False, "mean_pairwise_tanimoto")
    ax.annotate(
        "more diverse",
        xy=(0.975, 0.3),
        xycoords="axes fraction",
        rotation=90,
        ha="right",
        va="center",
        fontsize=fs,
        color=GRAY,
    )
    ax.annotate(
        "",
        xy=(0.99, 0.13),
        xytext=(0.99, 0.47),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.0),
    )
    ax.annotate(
        f"{100 * (no_kmeans[-1] / no_kmeans[0] - 1):+.0f}% less diverse\nacross $\\kappa$",
        xy=(KAPPAS[-1], no_kmeans[-1]),
        xytext=(-6, -34),
        textcoords="offset points",
        ha="right",
        fontsize=fs,
        color=RED,
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.0),
    )
    ax.set_xlabel("$\\kappa$ in LCB = $\\mu - \\kappa\\sigma$ (kcal mol$^{-1}$)")
    ax.set_ylabel("Mean pairwise Tanimoto within batch")
    span = np.concatenate([series(True, "mean_pairwise_tanimoto"), no_kmeans])
    ax.set_ylim(span.min() - 0.02, span.max() + 0.02)
    legend_above(ax, ncol=2)
    save(fig, "fig4_batch_diversity")

    # ------------------------------------------------------------------
    # E. Median ensemble sigma of the selected batch
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for kmeans in (True, False):
        ax.plot(KAPPAS, series(kmeans, "sigma_median"), ms=5, lw=1.6, **STYLE[kmeans])
    pool_median = candidates["weakest_bond_std"].median()
    ax.axhline(pool_median, color=GRAY, ls="-", lw=1.0)
    ax.annotate(
        f"Candidate-set median $\\sigma$ = {pool_median:.2f} kcal mol$^{{-1}}$",
        xy=(KAPPAS[0], pool_median),
        xytext=(2, 5),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=fs,
        color=GRAY,
    )
    ax.axvline(KAPPA_USED, color=BLACK, ls=":", lw=1.0)
    ax.set_xlabel("$\\kappa$ in LCB = $\\mu - \\kappa\\sigma$ (kcal mol$^{-1}$)")
    ax.set_ylabel("Median $\\sigma$ of selected batch (kcal mol$^{-1}$)")
    legend_above(ax, ncol=2)
    save(fig, "fig5_batch_sigma")

    print(f"\nSaved to: {OUTPUT_DIR}")
    if not corrected:
        print("Reminder: panels A, D and E came from the uncorrected partition.")
    summary.update({
        "corrected": corrected,
        "batch_size": batch_size,
        "changed_by_kappa": changed_kappa,
        "changed_by_clustering": changed_kmeans,
        "threshold": float(threshold),
        "output_dir": OUTPUT_DIR,
        "ablation_dir": ABLATION_DIR,
    })
    return summary