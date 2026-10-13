"""Prospective error (SI_figures_AL_for_PFAS.ipynb, cell 5)."""


def run(*, settings=None):
    settings = {} if settings is None else dict(settings)
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from scipy import stats
    from scipy.stats import norm
    from pfas_al.paths import ProjectPaths

    paths = settings.get("paths", ProjectPaths())
    ROOT = settings.get("ROOT", paths.root)
    SI_DIR = settings.get("SI_DIR", ROOT / "ablation_studies")
    COLLECTION = settings.get("COLLECTION", None)
    if COLLECTION is None:
        collections = sorted((d for d in (SI_DIR / "source_collections").glob("*") if d.is_dir()))
        if not collections:
            raise FileNotFoundError(f"No source_collections/* directory in {SI_DIR}")
        COLLECTION = collections[-1]
    COLLECTION = settings.get("COLLECTION", Path(COLLECTION))
    RESULTS_CSV = settings.get("RESULTS_CSV", COLLECTION / "all_al_results_AS_USED_BY_FIGURES.csv")
    OUT_DIR = settings.get("OUT_DIR", SI_DIR / "prospective_error_panels")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Reading :", RESULTS_CSV)
    print("Writing :", OUT_DIR)
    BDE_FOCUSED_CYCLES = settings.get("BDE_FOCUSED_CYCLES", [1, 2, 3])
    SIGMA_TRIM = settings.get("SIGMA_TRIM", 4.0)
    YCLIP = settings.get("YCLIP", (-20, 10))
    FIGSIZE = settings.get("FIGSIZE", (5.6, 4.2))
    fs = settings.get("fs", 14)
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
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 600,
            "figure.dpi": 600,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    BLUE, ORANGE, RED, GREY, GREEN = ("#3B6FB6", "#E1A254", "#C0392B", "#7A7A7A", "#4F9D69")

    def legend_above(ax, handles=None, ncol=2):
        """Legend centred above the axes, wrapping onto as many rows as it needs.

        Entries keep their natural width (no mode="expand"), so long labels do not
        run into each other when fs is large.
        """
        kwargs = dict(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=ncol,
            frameon=False,
            borderaxespad=0,
            handletextpad=0.5,
            columnspacing=0.2,
            labelspacing=0.4,
        )
        return ax.legend(handles=handles, **kwargs) if handles else ax.legend(**kwargs)

    def save(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(OUT_DIR / f"{name}.{ext}", bbox_inches="tight")
        print("saved", name)
        plt.show()

    d = pd.read_csv(RESULTS_CSV)
    d["error"] = d["dft_bde"] - d["min_bde_mean"]
    d["abs_error"] = d["error"].abs()
    d["z"] = d["error"] / d["weakest_bond_std"]
    CYCLES = settings.get("CYCLES", sorted(d["cycle"].unique()))
    SPLIT = settings.get("SPLIT", max(BDE_FOCUSED_CYCLES) + 0.5)
    per_cycle = (
        d.groupby("cycle")
        .apply(
            lambda g: pd.Series(
                {
                    "MAE": g["abs_error"].mean(),
                    "RMSE": np.sqrt((g["error"] ** 2).mean()),
                    "mean_error": g["error"].mean(),
                    "mean_sigma": g["weakest_bond_std"].mean(),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    d["sigma_quintile"] = pd.qcut(d["weakest_bond_std"], 5, labels=False)
    quintiles = d.groupby("sigma_quintile", observed=True).apply(
        lambda g: pd.Series(
            {"median_sigma": g["weakest_bond_std"].median(), "MAE": g["abs_error"].mean()}
        ),
        include_groups=False,
    )
    rho_all, p_all = stats.spearmanr(d["weakest_bond_std"], d["abs_error"])
    r_all, _ = stats.pearsonr(d["weakest_bond_std"], d["abs_error"])
    trim = d[d["weakest_bond_std"] <= SIGMA_TRIM]
    rho_trim, p_trim = stats.spearmanr(trim["weakest_bond_std"], trim["abs_error"])
    coverage = pd.DataFrame(
        [
            {
                "nominal": p,
                "k": norm.ppf(0.5 + p / 2),
                "empirical": (d["z"].abs() <= norm.ppf(0.5 + p / 2)).mean(),
            }
            for p in (0.5, 0.68, 0.8, 0.9, 0.95, 0.99)
        ]
    )
    fig, ax = plt.subplots(figsize=(5.8, 5))
    box = ax.boxplot(
        [d.loc[d["cycle"] == c, "error"].values for c in CYCLES],
        positions=CYCLES,
        widths=0.62,
        showfliers=False,
        patch_artist=True,
        medianprops=dict(color="black", lw=1.2),
        whiskerprops=dict(lw=0.8),
        capprops=dict(lw=0.8),
    )
    for patch, c in zip(box["boxes"], CYCLES):
        patch.set_facecolor(BLUE if c in BDE_FOCUSED_CYCLES else ORANGE)
        patch.set_alpha(0.45)
        patch.set_edgecolor("black")
        patch.set_linewidth(0.8)
    rng = np.random.default_rng(0)
    for c in CYCLES:
        y = d.loc[d["cycle"] == c, "error"].values
        ax.scatter(
            c + rng.uniform(-0.2, 0.2, len(y)),
            y,
            s=7,
            color="black",
            alpha=0.35,
            linewidths=0,
            zorder=3,
        )
    ax.axhline(0, color="black", ls="--", lw=0.9)
    ax.axhline(d["error"].mean(), color=RED, ls=":", lw=1.2)
    above = d[d["error"] > YCLIP[1]]
    below = d[d["error"] < YCLIP[0]]
    for group, y, marker in ((above, YCLIP[1], "^"), (below, YCLIP[0], "v")):
        if len(group):
            ax.scatter(
                group["cycle"],
                np.full(len(group), y),
                marker=marker,
                s=22,
                color="black",
                clip_on=False,
                zorder=4,
            )
    ax.set_ylim(*YCLIP)
    if len(above) or len(below):
        ax.annotate(
            f"{len(above) + len(below)} points beyond axis (max {d['error'].max():.0f})",
            xy=(0.985, 0.965),
            xycoords="axes fraction",
            ha="right",
            va="top",
            fontsize=fs,
        )
    ax.set_xlabel("AL cycle")
    ax.set_xticks(CYCLES)
    ax.set_ylabel("DFT $-$ predicted BDE (kcal mol$^{-1}$)")
    fig.subplots_adjust(top=0.82)
    fig.legend(
        handles=[
            Patch(facecolor=BLUE, alpha=0.45, edgecolor="black", label="AL1-3, BDE-focused"),
            Patch(
                facecolor=ORANGE,
                alpha=0.45,
                edgecolor="black",
                label="AL4-10, log $K_i$-constrained",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=2,
        frameon=False,
        handletextpad=0.5,
        columnspacing=0.4,
        fontsize=fs,
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=RED,
                ls=":",
                lw=1.2,
                label=f"Mean error = {d['error'].mean():.2f} kcal mol$^{{-1}}$",
            )
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        frameon=False,
        handletextpad=0.5,
        fontsize=fs,
    )
    save(fig, "prospective_error_per_cycle")
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(per_cycle["cycle"], per_cycle["RMSE"], "o-", color=RED, ms=4.5, lw=1.4, label="RMSE")
    ax.plot(per_cycle["cycle"], per_cycle["MAE"], "s-", color=BLUE, ms=4.5, lw=1.4, label="MAE")
    ax.plot(
        per_cycle["cycle"],
        per_cycle["mean_error"],
        "^-",
        color=GREY,
        ms=4.5,
        lw=1.4,
        label="Mean error",
    )
    ax.plot(
        per_cycle["cycle"],
        per_cycle["mean_sigma"],
        "d--",
        color=GREEN,
        ms=4.5,
        lw=1.2,
        label="Mean ensemble $\\sigma$",
    )
    ax.axhline(0, color="black", ls="--", lw=0.9)
    ax.axvline(SPLIT, color="black", ls=":", lw=0.9)
    ax.set_xlabel("AL cycle")
    ax.set_xticks(CYCLES)
    ax.set_ylabel("kcal mol$^{-1}$")
    legend_above(ax, ncol=2)
    save(fig, "error_magnitude_per_cycle")
    fig, ax = plt.subplots(figsize=FIGSIZE)
    early = d[d["cycle"].isin(BDE_FOCUSED_CYCLES)]
    late = d[~d["cycle"].isin(BDE_FOCUSED_CYCLES)]
    ax.scatter(
        early["weakest_bond_std"],
        early["abs_error"],
        s=13,
        color=BLUE,
        alpha=0.55,
        linewidths=0,
        label="AL1-3",
    )
    ax.scatter(
        late["weakest_bond_std"],
        late["abs_error"],
        s=13,
        color=ORANGE,
        alpha=0.55,
        linewidths=0,
        label="AL4-10",
    )
    ax.errorbar(
        quintiles["median_sigma"],
        quintiles["MAE"],
        fmt="o-",
        color="black",
        ms=5,
        lw=1.4,
        zorder=5,
        label="Quintile MAE",
    )
    xs = np.linspace(d["weakest_bond_std"].min(), d["weakest_bond_std"].max(), 50)
    ax.plot(xs, xs, ls="--", lw=1.0, color=GREY, label="$|$error$| = \\sigma$")
    ax.set_xscale("log")
    ax.set_xlabel("Ensemble $\\sigma$ (kcal mol$^{-1}$, log scale)")
    ax.set_ylabel("$|$DFT $-$ predicted$|$ (kcal mol$^{-1}$)")
    ax.set_ylim(top=d["abs_error"].max() * 1.45)
    ax.text(
        0.03,
        0.97,
        f"Spearman $\\rho$ = {rho_all:.3f} (p = {p_all:.2f})\nPearson $r$ = {r_all:.3f}\n$\\sigma \\leq {SIGMA_TRIM:g}$: $\\rho$ = {rho_trim:.3f} (p = {p_trim:.2f})",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=fs,
    )
    legend_above(ax, ncol=2)
    save(fig, "sigma_vs_abs_error")
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot([0, 1], [0, 1], ls="--", lw=1.0, color="black", label="Perfect calibration")
    ax.plot(
        coverage["nominal"], coverage["empirical"], "o-", color=BLUE, ms=5, lw=1.5, label="Observed"
    )
    ax.fill_between(
        coverage["nominal"], coverage["empirical"], coverage["nominal"], color=BLUE, alpha=0.15
    )
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Nominal coverage of $\\mu \\pm k\\sigma$")
    ax.set_ylabel("Empirical coverage")
    ax.text(
        0.03,
        0.96,
        f"RMSE / mean $\\sigma$ = {np.sqrt((d['error'] ** 2).mean()) / d['weakest_bond_std'].mean():.2f}\nDFT BDE above LCB ($\\mu - 2\\sigma$): {(d['dft_bde'] >= d['lcb']).mean() * 100:.0f}%\nn = {len(d)} molecules",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=fs,
    )
    ax.legend(frameon=False, loc="lower right")
    save(fig, "uncertainty_calibration")
    return {"per_cycle": per_cycle, "coverage": coverage}
