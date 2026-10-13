"""Kappa results (SI_figures_AL_for_PFAS.ipynb, cells 9, 10)."""


def run(*, settings=None):
    settings = {} if settings is None else dict(settings)
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from scipy import stats
    from pfas_al.paths import ProjectPaths

    paths = settings.get("paths", ProjectPaths())
    ROUND = settings.get("ROUND", 10)
    ABLATION_DIR = settings.get("ABLATION_DIR", paths.round_dir(ROUND) / "kappa_ablation")
    OUTPUTS = settings.get("OUTPUTS", ABLATION_DIR / "sp_freq_results")
    PAIRS_CSV = settings.get("PAIRS_CSV", ABLATION_DIR / "kappa_pairs.csv")
    F_RAD_DIR = settings.get("F_RAD_DIR", OUTPUTS / "F_radical")
    if not F_RAD_DIR.exists():
        F_RAD_DIR = paths.round_dir(ROUND) / "sp_freq_results" / "F_radical"
    QUERY_PREFIX = settings.get("QUERY_PREFIX", "K0")
    HARTREE_TO_KCAL = settings.get("HARTREE_TO_KCAL", 627.509474)
    BDE_HIT = settings.get("BDE_HIT", 106.5)
    LOGKI_HIT = settings.get("LOGKI_HIT", -3.0)
    fs = settings.get("fs", 12)
    FIGSIZE = settings.get("FIGSIZE", (5.6, 4.2))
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
    from pfas_al.orca import extract_energy
    from pfas_al.orca import extract_zpe

    E_F = settings.get("E_F", extract_energy(F_RAD_DIR / "F_radical_sp.out"))
    ZPE_F = settings.get("ZPE_F", extract_zpe(F_RAD_DIR / "F_radical_freq.out"))
    print(f"F radical source : {F_RAD_DIR}")
    print(f"F radical energy : {E_F:.6f} Eh")
    print(f"F radical ZPE    : {ZPE_F:.6f} Eh\n")
    records = []
    al_folders = sorted(OUTPUTS.glob(f"{QUERY_PREFIX}_*"))
    print(f"Found {len(al_folders)} {QUERY_PREFIX}_xxx output folders\n")
    for folder in al_folders:
        mol_id = folder.name
        parent_sp = list(folder.glob("*_parent_sp.out"))
        parent_freq = list(folder.glob("*_parent_freq.out"))
        frag_sp = list(folder.glob("*_frag_sp.out"))
        frag_freq = list(folder.glob("*_frag_freq.out"))
        missing = []
        if not parent_sp:
            missing.append("parent_sp")
        if not parent_freq:
            missing.append("parent_freq")
        if not frag_sp:
            missing.append("frag_sp")
        if not frag_freq:
            missing.append("frag_freq")
        if missing:
            print(f"  {mol_id}: missing {missing} — skipping")
            records.append({"query_id": mol_id, "dft_bde": np.nan, "error": str(missing)})
            continue
        try:
            E_parent = extract_energy(parent_sp[0])
            ZPE_parent = extract_zpe(parent_freq[0])
            E_frag = extract_energy(frag_sp[0])
            ZPE_frag = extract_zpe(frag_freq[0])
            BDE = (E_frag + ZPE_frag + (E_F + ZPE_F) - (E_parent + ZPE_parent)) * HARTREE_TO_KCAL
            if BDE < 0:
                print(f"  {mol_id}: negative BDE ({BDE:.2f}) — flagged")
                records.append({"query_id": mol_id, "dft_bde": np.nan, "error": "negative BDE"})
            else:
                print(f"  {mol_id}: BDE = {BDE:.3f} kcal/mol")
                records.append({"query_id": mol_id, "dft_bde": BDE, "error": None})
        except Exception as exc:
            print(f"  {mol_id}: FAILED — {exc}")
            records.append({"query_id": mol_id, "dft_bde": np.nan, "error": str(exc)})
    results_df = pd.DataFrame(records)
    valid_df = results_df.dropna(subset=["dft_bde"]).reset_index(drop=True)
    print(f"\n{'=' * 50}")
    print(f"Total molecules  : {len(results_df)}")
    print(f"Valid BDEs       : {len(valid_df)}")
    print(f"Failed / skipped : {len(results_df) - len(valid_df)}")
    pairs = pd.read_csv(PAIRS_CSV).merge(
        results_df[["query_id", "dft_bde", "error"]], on="query_id", how="left"
    )
    pairs = pairs.rename(columns={"dft_bde": "kappa0_dft_bde", "partner_dft_bde": "kappa2_dft_bde"})
    pairs["delta_bde"] = pairs["kappa0_dft_bde"] - pairs["kappa2_dft_bde"]
    pairs["kappa0_is_hit"] = (pairs["kappa0_dft_bde"] < BDE_HIT) & (pairs["log_Ki"] > LOGKI_HIT)
    pairs["kappa2_is_hit"] = (pairs["kappa2_dft_bde"] < BDE_HIT) & (
        pairs["partner_log_Ki"] > LOGKI_HIT
    )
    pairs.to_csv(ABLATION_DIR / "kappa_pairs_with_dft.csv", index=False)
    complete = pairs.dropna(subset=["delta_bde"])
    delta = complete["delta_bde"].to_numpy()
    n = len(delta)
    print(f"\n{'=' * 50}")
    print("PAIRED COMPARISON  (kappa = 0 minus kappa = 2; negative favours kappa = 0)")
    print(f"{'=' * 50}")
    print(f"Complete pairs : {n} of {len(pairs)}")
    if n == 0:
        raise SystemExit("No complete pairs; nothing to compare yet.")
    mean_delta = delta.mean()
    sd_delta = delta.std(ddof=1) if n > 1 else np.nan
    sem = sd_delta / np.sqrt(n) if n > 1 else np.nan
    ci = stats.t.ppf(0.975, n - 1) * sem if n > 1 else np.nan
    favour_kappa0 = int((delta < 0).sum())
    print(
        f"Mean delta BDE : {mean_delta:+.2f} kcal/mol"
        + (f"  (95% CI {mean_delta - ci:+.2f} to {mean_delta + ci:+.2f})" if n > 1 else "")
    )
    print(f"Median delta   : {np.median(delta):+.2f} kcal/mol")
    print(f"Pairs favouring kappa = 0 (lower BDE): {favour_kappa0} of {n}")
    if n > 1:
        sign = stats.binomtest(favour_kappa0, n, 0.5, alternative="two-sided")
        print(f"Sign test      : p = {sign.pvalue:.4f}")
        try:
            wilcoxon = stats.wilcoxon(delta)
            print(f"Wilcoxon       : p = {wilcoxon.pvalue:.4f}")
        except ValueError as exc:
            print(f"Wilcoxon       : not computed ({exc})")
        ttest = stats.ttest_rel(complete["kappa0_dft_bde"], complete["kappa2_dft_bde"])
        print(f"Paired t-test  : p = {ttest.pvalue:.4f}")
        detectable = stats.t.ppf(0.975, n - 1) * sd_delta / np.sqrt(n)
        print(
            f"\nSmallest mean difference this many pairs could resolve: {detectable:.2f} kcal/mol"
        )
    print(
        f"\nDual-objective hits: kappa = 0 arm {int(complete['kappa0_is_hit'].sum())}, kappa = 2 arm {int(complete['kappa2_is_hit'].sum())} (of {n} pairs)"
    )
    print("\nPer-pair detail")
    print(
        complete[
            [
                "query_id",
                "cluster",
                "min_bde_mean",
                "kappa0_dft_bde",
                "partner_min_bde_mean",
                "kappa2_dft_bde",
                "delta_bde",
                "kappa0_is_hit",
                "kappa2_is_hit",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )

    def save(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(ABLATION_DIR / f"{name}.{ext}", bbox_inches="tight")
        print("saved", name)
        plt.show()

    fig, ax = plt.subplots(figsize=FIGSIZE)
    for _, row in complete.iterrows():
        colour = BLUE if row["delta_bde"] < 0 else RED
        ax.plot(
            [0, 1],
            [row["kappa2_dft_bde"], row["kappa0_dft_bde"]],
            "-o",
            color=colour,
            ms=5,
            lw=1.2,
            alpha=0.8,
        )
    ax.axhline(BDE_HIT, color=GREEN, ls=":", lw=1.3)
    ax.annotate(
        f"Hit threshold {BDE_HIT:g}",
        xy=(0.02, BDE_HIT),
        xytext=(0, 4),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=fs,
        color=GREEN,
    )
    ax.set_xlim(-0.25, 1.25)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["$\\kappa$ = 2\n(run)", "$\\kappa$ = 0\n(this work)"])
    ax.set_ylabel("DFT min BDE (kcal mol$^{-1}$)")
    ax.text(
        0.5,
        1.04,
        f"{favour_kappa0} of {n} pairs favour $\\kappa$ = 0",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=fs,
    )
    save(fig, "kappa_pairs_slopes")
    fig, ax = plt.subplots(figsize=FIGSIZE)
    order = np.argsort(delta)
    positions = np.arange(n)
    ax.barh(
        positions,
        delta[order],
        color=[BLUE if d < 0 else RED for d in delta[order]],
        edgecolor="black",
        lw=0.6,
        alpha=0.85,
    )
    ax.axvline(0, color=BLACK, lw=1.0)
    ax.axvline(mean_delta, color=BLACK, ls="--", lw=1.2)
    ax.annotate(
        f"mean {mean_delta:+.2f}",
        xy=(mean_delta, n - 0.5),
        xytext=(4, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=fs,
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(complete["query_id"].to_numpy()[order])
    ax.set_xlabel("DFT BDE difference, $\\kappa$ = 0 $-$ $\\kappa$ = 2 (kcal mol$^{-1}$)")
    ax.set_ylabel("Pair")
    ax.text(
        0.5,
        -0.22,
        "Negative favours $\\kappa$ = 0",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=fs,
        color=GRAY,
    )
    save(fig, "kappa_pairs_differences")

    # Panel F: paired DFT outcome of the kappa swap, one row per discordant cluster
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ordered = complete.sort_values("kappa2_dft_bde").reset_index(drop=True)
    positions = np.arange(len(ordered))
    x_low = ordered[["kappa0_dft_bde", "kappa2_dft_bde"]].min().min() - 1.5
    x_high = ordered[["kappa0_dft_bde", "kappa2_dft_bde"]].max().max() + 1.5
    ax.axvline(BDE_HIT, color=GREEN, ls=":", lw=1.4, zorder=1)
    for position, row in zip(positions, ordered.itertuples()):
        ax.plot(
            [row.kappa2_dft_bde, row.kappa0_dft_bde],
            [position, position],
            color=GRAY,
            lw=1.4,
            alpha=0.5,
            zorder=2,
        )
    ax.scatter(
        ordered["kappa2_dft_bde"],
        positions,
        s=64,
        color=BLUE,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
        label=r"$\kappa$ = 2 (as run)",
    )
    ax.scatter(
        ordered["kappa0_dft_bde"],
        positions,
        s=64,
        color=RED,
        marker="s",
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
        label=r"$\kappa$ = 0 (counterfactual)",
    )
    ax.set_yticks(positions)
    ax.set_yticklabels([f"C{int(c)}" for c in ordered["cluster"]])
    ax.set_ylim(-0.6, len(ordered) - 0.4)
    ax.invert_yaxis()
    ax.set_xlim(x_low, x_high)
    ax.set_xlabel(r"DFT C-F BDE (kcal mol$^{-1}$)")
    ax.set_ylabel("Discordant cluster")
    ax.annotate(
        f"{BDE_HIT:g}",
        xy=(BDE_HIT, 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=fs - 1,
        color=GREEN,
    )
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=2)
    save(fig, "Figure_SI_kappa_F_paired_dft_outcome")
    n_k2_lower = int((ordered["kappa2_dft_bde"] < ordered["kappa0_dft_bde"]).sum())
    print(
        f"kappa=2 lower in {n_k2_lower} of {len(ordered)}; "
        f"mean delta {-mean_delta:+.2f} kcal/mol; "
        f"hits {int(ordered['kappa2_is_hit'].sum())} vs {int(ordered['kappa0_is_hit'].sum())}"
    )

    print(f"\nSaved to: {ABLATION_DIR}")
    return {}
