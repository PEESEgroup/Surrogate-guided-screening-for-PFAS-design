"""Hit-threshold sensitivity for the dual-objective definition.

Panels
------
A  hit count over the grid BDE cutoff 104-108 kcal mol-1 x log Ki cutoff -3.5 to -2.5
B  per-cycle hit rate at several BDE cutoffs (log Ki cutoff held at the paper value)
C  where the paper's BDE cutoff sits in the literature-PFAS DFT BDE distribution
D  Jaccard overlap of each grid cell's hit set with the paper's hit set
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

# --------------------------------------------------------------------------- #
# settings
# --------------------------------------------------------------------------- #

DEFAULTS = {
    # inputs
    # explicit path if you have one; otherwise the newest snapshot under
    # data/ablation_studies/source_collections/ is used
    "AL_RESULTS_CSV": None,
    "SOURCE_COLLECTIONS_DIR": "data/ablation_studies/source_collections",
    "AL_RESULTS_GLOB": "**/all_al_results*.csv",
    # explicit path if you have one; otherwise left None and located by search below
    "LITERATURE_CSV": None,
    # roots searched for the literature DFT table when LITERATURE_CSV is None
    "SEARCH_ROOTS": ("data", "."),
    "OUTPUT_DIR": "data/ablation_studies/threshold_sensitivity",
    # column names
    "BDE_COL": "dft_bde",
    "LOGKI_COL": "log_Ki_plot",
    "CYCLE_COL": "cycle",
    "ID_COL": "molecule",
    # leave None to auto-detect from the file's own columns
    "LIT_BDE_COL": None,
    # thresholds used in the paper
    "BDE_HIT": 106.5,
    "LOGKI_HIT": -3.0,
    # grid
    "BDE_GRID": np.arange(104.0, 108.001, 0.5),
    "LOGKI_GRID": np.arange(-3.5, -2.499, 0.1),
    # panel B
    "BDE_TRACES": (104.0, 105.0, 106.5, 108.0),
    # first cycle whose acquisition carried the log Ki constraint; None to disable
    "PHASE_SWITCH_CYCLE": 4,
    # style
    "fs": 14,
    "FIGSIZE": (5.4, 4.2),
    "DPI": 400,
    "SAVE": True,
    "SHOW": True,
}

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.linewidth": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "savefig.bbox": "tight",
}

BDE_UNIT = r"kcal mol$^{-1}$"

# one wording for the quantity, everywhere
BDE_LABEL = f"DFT C–F BDE ({BDE_UNIT})"
BDE_CUTOFF_LABEL = f"DFT C–F BDE cutoff ({BDE_UNIT})"

_CMAP = LinearSegmentedColormap.from_list(
    "hits", ["#f7f7f7", "#c6dbef", "#6baed6", "#2171b5", "#08306b"]
)
_TRACE_COLORS = ["#b2182b", "#ef8a62", "#4393c3", "#2166ac"]

# phase-background colors, matched to Figure 3A
PHASE_COLORS = ("#ebf3f9", "#fdf3ec")


def _apply_style(fs: int) -> None:
    plt.rcParams.update(STYLE)
    plt.rcParams.update(
        {
            "font.size": fs,
            "axes.labelsize": fs,
            "axes.titlesize": fs,
            "xtick.labelsize": fs - 2,
            "ytick.labelsize": fs - 2,
            "legend.fontsize": fs - 2,
        }
    )


def _finish(fig, name, cfg, out_dir):
    if cfg["SAVE"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"{name}.{ext}", dpi=cfg["DPI"])
        print(f"saved {name}")
    if cfg["SHOW"]:
        plt.show()
    else:
        plt.close(fig)


# --------------------------------------------------------------------------- #
# counting
# --------------------------------------------------------------------------- #


def build_grid(df: pd.DataFrame, cfg: dict) -> dict:
    """Hit counts and hit-set overlaps over the threshold grid."""
    bde = df[cfg["BDE_COL"]].to_numpy(float)
    ki = df[cfg["LOGKI_COL"]].to_numpy(float)
    ids = df[cfg["ID_COL"]].to_numpy()

    B = np.asarray(cfg["BDE_GRID"], float)
    K = np.asarray(cfg["LOGKI_GRID"], float)

    base = set(ids[(bde < cfg["BDE_HIT"]) & (ki > cfg["LOGKI_HIT"])])

    counts = np.zeros((K.size, B.size), int)
    jaccard = np.zeros((K.size, B.size), float)
    for i, k in enumerate(K):
        for j, b in enumerate(B):
            sel = set(ids[(bde < b) & (ki > k)])
            counts[i, j] = len(sel)
            union = len(base | sel)
            jaccard[i, j] = len(base & sel) / union if union else np.nan

    rows = [
        {"bde_cutoff": b, "logki_cutoff": k, "n_hits": counts[i, j],
         "jaccard_vs_paper": jaccard[i, j]}
        for i, k in enumerate(K)
        for j, b in enumerate(B)
    ]
    return {
        "B": B,
        "K": K,
        "counts": counts,
        "jaccard": jaccard,
        "n_base": len(base),
        "grid_df": pd.DataFrame(rows),
    }


def build_cycle_rates(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per-cycle hit rate at each BDE cutoff in BDE_TRACES."""
    cyc = df[cfg["CYCLE_COL"]]
    order = sorted(cyc.dropna().unique())
    n_per_cycle = cyc.value_counts().reindex(order, fill_value=0)

    out = {"cycle": order, "n_scored": n_per_cycle.to_numpy()}
    for b in cfg["BDE_TRACES"]:
        sel = df[(df[cfg["BDE_COL"]] < b) & (df[cfg["LOGKI_COL"]] > cfg["LOGKI_HIT"])]
        n_hit = sel[cfg["CYCLE_COL"]].value_counts().reindex(order, fill_value=0)
        out[f"n_hits_bde_lt_{b:g}"] = n_hit.to_numpy()
        out[f"rate_bde_lt_{b:g}"] = (n_hit / n_per_cycle).to_numpy()
    return pd.DataFrame(out)


def find_al_results_csv(cfg: dict) -> Path:
    """Newest all_al_results snapshot, unless AL_RESULTS_CSV is given."""
    if cfg.get("AL_RESULTS_CSV"):
        return Path(cfg["AL_RESULTS_CSV"])

    root = Path(cfg["SOURCE_COLLECTIONS_DIR"])
    hits = sorted(root.glob(cfg["AL_RESULTS_GLOB"])) if root.exists() else []
    if not hits:
        raise FileNotFoundError(
            f"no {cfg['AL_RESULTS_GLOB']} under {root}. "
            "Pass AL_RESULTS_CSV in settings."
        )
    # snapshot directories are timestamped, so the newest mtime is the newest run
    return max(hits, key=lambda p: p.stat().st_mtime)


def find_literature_csv(cfg: dict):
    """Locate the literature DFT BDE table without being told where it is.

    Any csv under SEARCH_ROOTS whose name mentions literature and whose contents
    carry a DFT BDE column. The largest number of DFT values wins.
    """
    if cfg.get("LITERATURE_CSV"):
        p = Path(cfg["LITERATURE_CSV"])
        return p if p.exists() else None

    best, best_n = None, 0
    seen = set()
    for root in cfg["SEARCH_ROOTS"]:
        root = Path(root)
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.csv")):
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            name = p.name.lower()
            if "lit" not in name and "experimental" not in name:
                continue
            try:
                df = pd.read_csv(p, nrows=5)
            except Exception:
                continue
            col = detect_bde_column(df)
            if col is None:
                continue
            try:
                n = pd.read_csv(p, usecols=[col])[col].dropna().size
            except Exception:
                continue
            if n > best_n:
                best, best_n = p, n
    return best


def detect_bde_column(df: pd.DataFrame):
    """Pick the DFT BDE column from the file's own column names."""
    cols = list(df.columns)
    lower = {c: c.lower() for c in cols}

    def numeric(c):
        return pd.api.types.is_numeric_dtype(pd.to_numeric(df[c], errors="coerce"))

    for want in (
        lambda s: "dft" in s and "bde" in s,
        lambda s: "bde" in s and "pred" not in s and "mean" not in s and "std" not in s,
        lambda s: "bde" in s,
    ):
        hits = [c for c in cols if want(lower[c]) and numeric(c)]
        if hits:
            return hits[0]
    return None


def literature_position(lit: pd.DataFrame, cfg: dict) -> dict:
    """Where the paper's BDE cutoff falls in the literature DFT distribution."""
    col = cfg.get("LIT_BDE_COL") or detect_bde_column(lit)
    if col is None:
        raise KeyError(
            f"no DFT BDE column found; columns are {list(lit.columns)}. "
            "Set LIT_BDE_COL in settings."
        )
    print(f"literature BDE column: {col!r}")
    v = pd.to_numeric(lit[col], errors="coerce").dropna().to_numpy(float)
    v = np.sort(v)
    thr = cfg["BDE_HIT"]
    below = v < thr
    return {
        "values": v,
        "n": v.size,
        "min": v.min(),
        "max": v.max(),
        "median": float(np.median(v)),
        "n_below": int(below.sum()),
        "frac_below": float(below.mean()),
        "percentile_of_threshold": float(100.0 * below.mean()),
    }


# --------------------------------------------------------------------------- #
# panels
# --------------------------------------------------------------------------- #


def panel_A_grid(grid, cfg, out_dir):
    fs = cfg["fs"]
    B, K, C = grid["B"], grid["K"], grid["counts"]

    fig, ax = plt.subplots(figsize=cfg["FIGSIZE"])
    im = ax.imshow(C, origin="lower", aspect="auto", cmap=_CMAP)

    ax.set_xticks(range(B.size))
    ax.set_xticklabels([f"{b:g}" for b in B], rotation=0)
    ax.set_yticks(range(K.size))
    ax.set_yticklabels([f"{k:.1f}" for k in K])
    ax.set_xlabel(BDE_CUTOFF_LABEL)
    ax.set_ylabel(r"log $K_i$ cutoff")

    lo, hi = C.min(), C.max()
    for i in range(K.size):
        for j in range(B.size):
            frac = (C[i, j] - lo) / (hi - lo) if hi > lo else 0.0
            ax.text(j, i, f"{C[i, j]:d}", ha="center", va="center",
                    fontsize=fs - 4, color="white" if frac > 0.55 else "#1a1a1a")

    jb = int(np.argmin(np.abs(B - cfg["BDE_HIT"])))
    ik = int(np.argmin(np.abs(K - cfg["LOGKI_HIT"])))
    ax.add_patch(plt.Rectangle((jb - 0.5, ik - 0.5), 1, 1, fill=False,
                               edgecolor="#d62728", linewidth=2.2, zorder=5))
    ax.set_title(
        f"red box: thresholds used in the paper ({grid['n_base']} hits)",
        fontsize=fs - 2, color="#d62728", pad=8,
    )

    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("dual-objective hits (of 487 DFT results)", fontsize=fs - 2)
    cb.ax.tick_params(labelsize=fs - 3)
    _finish(fig, "A_threshold_grid_counts", cfg, out_dir)


def panel_B_cycle_rates(rates, cfg, out_dir):
    fs = cfg["fs"]
    fig, ax = plt.subplots(figsize=cfg["FIGSIZE"])
    for color, b in zip(_TRACE_COLORS, cfg["BDE_TRACES"]):
        ax.plot(rates["cycle"], 100 * rates[f"rate_bde_lt_{b:g}"],
                marker="o", ms=4, lw=1.4, color=color,
                label=f"BDE < {b:g} {BDE_UNIT}")
    ax.set_xlabel("AL cycle")
    ax.set_ylabel("hit rate within cycle (%)")
    ax.set_xticks(list(rates["cycle"]))
    ax.spines[["top", "right"]].set_visible(False)

    c0 = cfg.get("PHASE_SWITCH_CYCLE")
    if c0:
        c_min, c_max = min(rates["cycle"]), max(rates["cycle"])
        lo, hi = c_min - 0.5, c_max + 0.5
        cut = c0 - 0.5
        ax.set_xlim(lo, hi)
        ax.axvspan(lo, cut, color=PHASE_COLORS[0], zorder=0)
        ax.axvspan(cut, hi, color=PHASE_COLORS[1], zorder=0)
        ax.axvline(cut, color="#666666", lw=1.0, ls=(0, (1, 3)), zorder=1)

        y_top = ax.get_ylim()[1]
        ax.text((lo + cut) / 2, y_top, "BDE-focused\nacquisition",
                ha="center", va="top", fontsize=fs - 3, color="#4a4a4a")
        ax.text((cut + hi) / 2, y_top, "Pre-acquisition\nlog $K_i$-constrained",
                ha="center", va="top", fontsize=fs - 3, color="#4a4a4a")
        ax.set_ylim(top=y_top * 1.02)
    ax.legend(
        title=rf"C–F BDE cutoff, log $K_i$ > {cfg['LOGKI_HIT']:g}",
        title_fontsize=fs - 2, frameon=False, ncol=2,
        loc="lower center", bbox_to_anchor=(0.5, 1.01),
    )
    _finish(fig, "B_cycle_hit_rate_by_cutoff", cfg, out_dir)


def panel_C_literature(pos, cfg, out_dir):
    fs = cfg["fs"]
    v = pos["values"]
    y = np.arange(1, v.size + 1) / v.size

    thr = cfg["BDE_HIT"]
    pct = 100 * pos["frac_below"]

    fig, ax = plt.subplots(figsize=cfg["FIGSIZE"])
    x0 = np.floor(v.min()) - 0.5
    x1 = np.ceil(v.max()) + 0.5

    ax.axvspan(x0, thr, color="#d62728", alpha=0.06, lw=0)
    ax.step(np.r_[x0, v], np.r_[0, 100 * y], where="post", color="#333333", lw=1.7)
    ax.axvline(thr, color="#d62728", lw=1.5, ls=(0, (5, 3)))
    ax.hlines(pct, x0, thr, color="#d62728", lw=1.0, ls=(0, (1, 2)))
    ax.plot([thr], [pct], marker="o", ms=5, color="#d62728", zorder=5)

    # headroom above the curve so the callout never sits on the steps
    y_top = 118
    ax.text(
        thr + 0.6, y_top,
        f"cutoff {thr:g} {BDE_UNIT}\n"
        f"{pos['n_below']} of {pos['n']} below "
        f"({pos['percentile_of_threshold']:.0f}th percentile)",
        ha="left", va="top", fontsize=fs - 3, color="#d62728", linespacing=1.4,
    )

    ax.set_xlabel(BDE_LABEL)
    ax.set_ylabel("literature PFAS at or below (%)")
    ax.set_xlim(x0, x1)
    ax.set_ylim(0, y_top)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(np.arange(105, np.ceil(v.max()) + 1, 5))
    ax.spines[["top", "right"]].set_visible(False)
    _finish(fig, "C_literature_bde_ecdf", cfg, out_dir)


def panel_D_overlap(grid, cfg, out_dir):
    fs = cfg["fs"]
    B, K, J = grid["B"], grid["K"], grid["jaccard"]

    fig, ax = plt.subplots(figsize=cfg["FIGSIZE"])
    im = ax.imshow(J, origin="lower", aspect="auto", cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(B.size))
    ax.set_xticklabels([f"{b:g}" for b in B])
    ax.set_yticks(range(K.size))
    ax.set_yticklabels([f"{k:.1f}" for k in K])
    ax.set_xlabel(BDE_CUTOFF_LABEL)
    ax.set_ylabel(r"log $K_i$ cutoff")

    for i in range(K.size):
        for j in range(B.size):
            ax.text(j, i, f"{J[i, j]:.2f}".lstrip("0"), ha="center", va="center",
                    fontsize=fs - 4, color="white" if J[i, j] > 0.55 else "#1a1a1a")

    jb = int(np.argmin(np.abs(B - cfg["BDE_HIT"])))
    ik = int(np.argmin(np.abs(K - cfg["LOGKI_HIT"])))
    ax.add_patch(plt.Rectangle((jb - 0.5, ik - 0.5), 1, 1, fill=False,
                               edgecolor="#d62728", linewidth=2.2, zorder=5))

    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Jaccard overlap with paper hit set", fontsize=fs - 2)
    cb.ax.tick_params(labelsize=fs - 3)
    _finish(fig, "D_threshold_grid_overlap", cfg, out_dir)


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #


def run(*, settings=None):
    cfg = dict(DEFAULTS)
    cfg.update(settings or {})
    _apply_style(cfg["fs"])

    out_dir = Path(cfg["OUTPUT_DIR"])

    al_path = find_al_results_csv(cfg)
    print(f"AL results table: {al_path}")
    df = pd.read_csv(al_path)
    n_raw = len(df)
    df = df.dropna(subset=[cfg["BDE_COL"], cfg["LOGKI_COL"]]).copy()
    print(f"AL results: {n_raw} rows, {len(df)} with both DFT BDE and log Ki")

    grid = build_grid(df, cfg)
    rates = build_cycle_rates(df, cfg)

    print(
        f"paper thresholds (BDE < {cfg['BDE_HIT']:g} kcal/mol, "
        f"log Ki > {cfg['LOGKI_HIT']:g}): {grid['n_base']} hits"
    )
    print(f"grid range: {grid['counts'].min()} to {grid['counts'].max()} hits")

    panel_A_grid(grid, cfg, out_dir)
    panel_B_cycle_rates(rates, cfg, out_dir)
    panel_D_overlap(grid, cfg, out_dir)

    pos = None
    lit_path = find_literature_csv(cfg)
    if lit_path is None:
        warnings.warn(
            "no literature DFT BDE table found under "
            f"{list(cfg['SEARCH_ROOTS'])}; panel C skipped. "
            "Pass LITERATURE_CSV in settings to point at it directly."
        )
    else:
        print(f"literature table: {lit_path}")
        pos = literature_position(pd.read_csv(lit_path), cfg)
        pos["source_file"] = str(lit_path)
        print(
            f"literature DFT BDE: n={pos['n']}, "
            f"range {pos['min']:.2f}-{pos['max']:.2f}, "
            f"median {pos['median']:.2f} kcal/mol; "
            f"{pos['n_below']} below {cfg['BDE_HIT']:g} "
            f"({pos['percentile_of_threshold']:.1f}th percentile)"
        )
        panel_C_literature(pos, cfg, out_dir)

    if cfg["SAVE"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        grid["grid_df"].to_csv(out_dir / "S1_threshold_grid.csv", index=False)
        rates.to_csv(out_dir / "S2_cycle_hit_rates.csv", index=False)
        if pos is not None:
            pd.DataFrame(
                [{k: v for k, v in pos.items() if k != "values"}]
            ).to_csv(out_dir / "S3_literature_position.csv", index=False)
        print(f"tables written to {out_dir}")

    return {
        "threshold_grid": grid["grid_df"],
        "cycle_hit_rates": rates,
        "literature_position": pos,
        "n_hits_paper": grid["n_base"],
    }