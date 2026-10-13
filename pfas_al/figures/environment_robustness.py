"""Robustness checks for Figure 6B (weakest-bond environment associations).

Outputs
-------
T1  full multivariable coefficient tables, both outcomes: beta, SE, t, p, 95% CI
T2  variance inflation factors for the shared design matrix
T3  cluster-robust refits at Butina cutoffs 0.4 / 0.5 / 0.6
T4  logistic model on dual-objective hit status (plain + cluster-robust)
T5  coefficients refit within AL1-3 and AL4-10, plus a phase-interaction test
F1  coefficient-stability forest across all of the above

"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# --------------------------------------------------------------------------- #
# settings
# --------------------------------------------------------------------------- #

DEFAULTS = {
    "ENVIRONMENT_CSV": None,        # only needed if environment_all_df is not passed
    "OUTPUT_DIR": "data/ablation_studies/environment_robustness",
    "COLUMNS": {},                  # canonical -> actual column name overrides
    "BUTINA_CUTOFFS": (0.4, 0.5, 0.6),
    "FP_RADIUS": 2,
    "FP_BITS": 2048,
    "PHASE_SWITCH_CYCLE": 4,
    "CFX_SOURCE_COL": "cleavage_f_count",  # F count on the cleaved carbon
    "CF3_F_COUNT": 3,                      # value of that column meaning CF3
    "MERGE_KEY": "molecule",               # key joining environment <-> AL results
    "STANDARDIZE": False,           # True -> betas per SD of each predictor
    "fs": 15,
    "FIGSIZE": (6.4, 4.6),
    "DPI": 400,
    "SAVE": True,
    "SHOW": True,
}

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.linewidth": 0.8,
    "savefig.bbox": "tight",
}

BDE_UNIT = r"kcal mol$^{-1}$"

# Full-data fits differ only in how standard errors are computed: one blue ramp,
# dark to light, so they read as one family but stay individually legible.
# The phase subsets are different data, so they get a warm pair no blue step can
# be mistaken for, plus a square marker.
SE_FAMILY = ["#08306b", "#2171b5", "#6baed6", "#a8d3ea"]
PHASE_MODEL_COLORS = {"AL1-3": "#e6853a", "AL4-10": "#b2182b"}
PHASE_MODEL_MARKER = "s"

OUTCOME_TITLES = {
    "dft_bde": "C–F bond weakening\nlower DFT BDE",
    "log_ki": r"Calculated log $K_i$" + "\nhigher",
}
SE_FAMILY_MARKER = "o"


def model_style(name: str, index: int):
    """Color and marker for one model row of the stability forest."""
    if name in PHASE_MODEL_COLORS:
        return PHASE_MODEL_COLORS[name], PHASE_MODEL_MARKER
    return SE_FAMILY[index % len(SE_FAMILY)], SE_FAMILY_MARKER

# canonical predictor name -> (regex tried against lowercased column names)
FEATURE_PATTERNS = {
    "contiguous_pfc": r"contig.*(pf|per).*c|pfc.*count|contiguous",
    "cf3_vs_cf2": r"cf3.*cf2|cf3_vs|is_cf3|cf3$",
    "n_cf": r"^n_?cf$|ncf|n_cf_bonds",
    "O": r"^o$|o_prox|oxygen|has_o\b",
    "pi": r"^pi(_|$)|(?<![a-z])pi(?![a-z])|unsatur|alkene|c=c",
    "Ar": r"^ar$|aromatic",
    "C=O": r"c=o|carbonyl",
}

OUTCOME_PATTERNS = {
    "dft_bde": r"dft.*bde|^bde$",
    "log_ki": r"log_?ki",
    "hit": r"hit",
}

ID_PATTERNS = {
    "smiles": r"smiles|^molecule$|canonical",
    "cycle": r"^cycle$|al_?cycle|round",
}

PRETTY = {
    "contiguous_pfc": "Contiguous PF-C count",
    "cf3_vs_cf2": r"CF$_x$: CF$_3$ vs CF$_2$",
    "n_cf": r"$n_{\mathrm{CF}}$",
    "O": "O",
    "pi": r"$\pi$",
    "Ar": "Ar",
    "C=O": "C=O",
}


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


# --------------------------------------------------------------------------- #
# column resolution
# --------------------------------------------------------------------------- #


def resolve_columns(df: pd.DataFrame, cfg: dict) -> dict:
    """Map canonical names onto this table's actual columns, by pattern."""
    cols = list(df.columns)
    lowered = {c: c.lower() for c in cols}
    override = dict(cfg.get("COLUMNS") or {})
    resolved: dict = {}

    def match(pattern, numeric_only=True):
        """Best candidate for a pattern: the one with the fewest missing values.

        Several columns can match (log_Ki and log_Ki_plot, say) and they are not
        interchangeable -- one may be blank for the early cycles.
        """
        cands = []
        for c in cols:
            if not re.search(pattern, lowered[c]):
                continue
            series = pd.to_numeric(df[c], errors="coerce") if numeric_only else df[c]
            if numeric_only and not pd.api.types.is_numeric_dtype(series):
                continue
            cands.append((int(series.notna().sum()), -cols.index(c), c))
        if not cands:
            return None
        best = max(cands)[2]
        if len(cands) > 1:
            print(f"  (matched {[c for _, _, c in cands]}; using {best!r})")
        return best

    for name, pattern in {**FEATURE_PATTERNS, **OUTCOME_PATTERNS}.items():
        resolved[name] = override.get(name, match(pattern))
    for name, pattern in ID_PATTERNS.items():
        resolved[name] = override.get(name, match(pattern, numeric_only=False))

    print("resolved columns:")
    for k, v in resolved.items():
        print(f"  {k:16s} -> {v}")
    missing = [k for k in FEATURE_PATTERNS if resolved.get(k) is None]
    if missing:
        warnings.warn(
            f"unresolved predictors {missing}; they are dropped from the models. "
            f"Available columns: {cols}. "
            "Pass settings['COLUMNS'] = {'pi': 'your_col', ...} to fix."
        )
    return resolved


def prune_rank_deficient(X: pd.DataFrame) -> pd.DataFrame:
    """Drop predictors that are exact linear combinations of the others.

    A rank-deficient design gives coefficients that are not uniquely determined,
    so the offending column is removed and named rather than silently fitted.
    """
    Xc = X.dropna().astype(float)
    while Xc.shape[1] > 1 and np.linalg.matrix_rank(Xc.to_numpy()) < Xc.shape[1]:
        with np.errstate(divide="ignore", invalid="ignore"):
            vifs = [variance_inflation_factor(Xc.to_numpy(), i)
                    for i in range(Xc.shape[1])]
        worst = Xc.columns[int(np.nanargmax(vifs))]
        warnings.warn(
            f"predictor {worst!r} is an exact linear combination of the others "
            "(rank-deficient design); dropped from every model."
        )
        Xc = Xc.drop(columns=[worst])
        X = X.drop(columns=[worst])
    return X


def augment_predictors(df: pd.DataFrame, cfg: dict, all_al_results=None) -> pd.DataFrame:
    """Add the two Figure 6B predictors the environment table does not carry.

    n_CF lives in the AL results table, not the environment table, so it is
    merged in on the molecule (SMILES) key. CF_x is the substitution at the
    cleaved carbon, which the environment table stores as cleavage_f_count
    (number of F on that carbon), so CF3-vs-CF2 is built from it as an
    indicator. Both derivations are printed with their input distribution.
    """
    df = df.copy()

    cfx_src = cfg.get("CFX_SOURCE_COL", "cleavage_f_count")
    if "cf3_vs_cf2" not in df.columns and cfx_src in df.columns:
        counts = df[cfx_src].value_counts().sort_index().to_dict()
        df["cf3_vs_cf2"] = (pd.to_numeric(df[cfx_src], errors="coerce")
                            == cfg.get("CF3_F_COUNT", 3)).astype(float)
        print(f"derived cf3_vs_cf2 from {cfx_src!r} "
              f"(== {cfg.get('CF3_F_COUNT', 3)}); {cfx_src} distribution: {counts}; "
              f"CF3 rows: {int(df['cf3_vs_cf2'].sum())} of {len(df)}")

    if "n_cf" not in df.columns and all_al_results is not None:
        key = cfg.get("MERGE_KEY", "molecule")
        ncf_col = next(
            (c for c in ("n_cf_bonds", "nCF", "n_cf") if c in all_al_results.columns),
            None,
        )
        if key in df.columns and key in all_al_results.columns and ncf_col:
            lut = (all_al_results[[key, ncf_col]]
                   .dropna(subset=[key])
                   .drop_duplicates(subset=[key])
                   .set_index(key)[ncf_col])
            df["n_cf"] = pd.to_numeric(df[key].map(lut), errors="coerce")
            print(f"merged n_cf from all_al_results[{ncf_col!r}] on {key!r}: "
                  f"{int(df['n_cf'].notna().sum())} of {len(df)} rows matched")
        else:
            warnings.warn(
                "could not merge n_cf: need a shared "
                f"{key!r} column and one of n_cf_bonds/nCF/n_cf in all_al_results."
            )
    return df


def build_design(df: pd.DataFrame, res: dict, cfg: dict):
    """Design matrix in Figure 6B's predictor order, plus a name map."""
    order = [k for k in FEATURE_PATTERNS if res.get(k)]
    X = pd.DataFrame(
        {k: pd.to_numeric(df[res[k]], errors="coerce").astype(float) for k in order}
    )
    X = prune_rank_deficient(X)
    order = [k for k in order if k in X.columns]
    if cfg["STANDARDIZE"]:
        X = (X - X.mean()) / X.std(ddof=0)
    return X, order


# --------------------------------------------------------------------------- #
# Butina clustering
# --------------------------------------------------------------------------- #


def butina_labels(smiles: pd.Series, cutoff: float, cfg: dict) -> np.ndarray:
    """Butina cluster id per molecule at the given Tanimoto distance cutoff."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.ML.Cluster import Butina

    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=cfg["FP_RADIUS"], fpSize=cfg["FP_BITS"]
    )
    fps, ok = [], []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            continue
        fps.append(gen.GetFingerprint(mol))
        ok.append(i)

    n = len(fps)
    dists = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend(1.0 - s for s in sims)

    clusters = Butina.ClusterData(dists, n, cutoff, isDistData=True)
    labels = np.full(len(smiles), -1, dtype=int)
    for cid, members in enumerate(clusters):
        for m in members:
            labels[ok[m]] = cid
    return labels


# --------------------------------------------------------------------------- #
# model fitting
# --------------------------------------------------------------------------- #


def _tidy(result, order, label: str, outcome: str, n_clusters=None) -> pd.DataFrame:
    ci = result.conf_int()
    rows = []
    for name in ["const"] + order:
        if name not in result.params.index:
            continue
        rows.append(
            {
                "model": label,
                "outcome": outcome,
                "term": name,
                "beta": result.params[name],
                "se": result.bse[name],
                "stat": result.tvalues[name],
                "p": result.pvalues[name],
                "ci_low": ci.loc[name, 0],
                "ci_high": ci.loc[name, 1],
                "n": int(result.nobs),
                "n_clusters": n_clusters,
            }
        )
    out = pd.DataFrame(rows)
    if hasattr(result, "rsquared"):
        out["r_squared"] = result.rsquared
        out["r_squared_adj"] = result.rsquared_adj
    elif hasattr(result, "prsquared"):
        out["pseudo_r_squared"] = result.prsquared
    return out


MIN_ROWS_PER_PREDICTOR = 3


def _too_few(keep, X, label, outcome):
    n, k = int(keep.sum()), X.shape[1] + 1
    if n >= max(k + 2, MIN_ROWS_PER_PREDICTOR * k // 2):
        return False
    warnings.warn(
        f"skipping '{label}' for {outcome}: only {n} usable rows for {k} terms. "
        "Check that this outcome column is populated for this subset."
    )
    return True


def drop_constant(X: pd.DataFrame, label: str, outcome: str):
    """Remove predictors with no variation in this subset.

    A column that is constant here carries no information: OLS returns a
    floating-point-noise coefficient with a meaningless p-value, and any
    interaction built on it is spurious. Such terms are not estimable and are
    reported as such rather than fitted.
    """
    nunique = X.nunique(dropna=True)
    dead = list(nunique[nunique < 2].index)
    if dead:
        for col in dead:
            val = X[col].dropna().unique()
            val = val[0] if len(val) else float("nan")
            warnings.warn(
                f"{label} / {outcome}: {col!r} is constant (= {val:g}) across these "
                f"{len(X)} rows, so it is not estimable; dropped from this fit."
            )
    return X.drop(columns=dead), dead


def fit_ols(X, y, order, label, outcome, groups=None, n_clusters=None):
    keep = X.notna().all(axis=1) & y.notna()
    if _too_few(keep, X, label, outcome):
        return pd.DataFrame(), None
    X, dead = drop_constant(X[keep], label, outcome)
    y, keep = y[keep], pd.Series(True, index=X.index)
    order = [t for t in order if t not in dead]
    Xk, yk = sm.add_constant(X, has_constant="add"), y
    if groups is None:
        res = sm.OLS(yk, Xk).fit()
    else:
        res = sm.OLS(yk, Xk).fit(cov_type="cluster",
                                 cov_kwds={"groups": groups[keep.to_numpy()]})
    tidy = _tidy(res, order, label, outcome, n_clusters)
    for col in dead:
        tidy = pd.concat([tidy, pd.DataFrame([{
            "model": label, "outcome": outcome, "term": col,
            "beta": np.nan, "se": np.nan, "stat": np.nan, "p": np.nan,
            "ci_low": np.nan, "ci_high": np.nan, "n": int(res.nobs),
            "n_clusters": n_clusters, "note": "not estimable: constant in subset",
        }])], ignore_index=True)
    return tidy, res


def fit_logit(X, y, order, label, groups=None, n_clusters=None):
    keep = X.notna().all(axis=1) & y.notna()
    if _too_few(keep, X, label, "hit"):
        return pd.DataFrame(), None
    X, dead = drop_constant(X[keep], label, "hit")
    y, keep = y[keep], pd.Series(True, index=X.index)
    order = [t for t in order if t not in dead]
    Xk, yk = sm.add_constant(X, has_constant="add"), y.astype(float)
    model = sm.Logit(yk, Xk)
    try:
        if groups is None:
            res = model.fit(disp=0)
        else:
            res = model.fit(cov_type="cluster",
                            cov_kwds={"groups": groups[keep.to_numpy()]}, disp=0)
    except Exception as exc:  # separation or a singular Hessian
        warnings.warn(
            f"logistic fit '{label}' did not converge ({type(exc).__name__}: {exc}). "
            "Usually complete separation on a binary predictor with few hits; "
            "check the hit counts per predictor level before interpreting."
        )
        return pd.DataFrame(), None
    tidy = _tidy(res, order, label, "hit", n_clusters)
    tidy["odds_ratio"] = np.exp(tidy["beta"])
    tidy["or_ci_low"] = np.exp(tidy["ci_low"])
    tidy["or_ci_high"] = np.exp(tidy["ci_high"])
    return tidy, res


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #


def _draw_forest(ax, tidy, order, cfg, outcome):
    """One outcome's coefficients, all models overlaid."""
    models = list(tidy["model"].unique())
    styles, se_i = [], 0
    for m in models:
        if m in PHASE_MODEL_COLORS:
            styles.append(model_style(m, 0))
        else:
            styles.append(model_style(m, se_i))
            se_i += 1
    offs = np.linspace(-0.28, 0.28, len(models)) if len(models) > 1 else [0.0]

    handles = []
    for (m, (color, marker), off) in zip(models, styles, offs):
        sub = tidy[(tidy["model"] == m) & (tidy["outcome"] == outcome)]
        sub = sub[sub["term"] != "const"].set_index("term").reindex(order)
        yy = np.arange(len(order))[::-1] + off
        h = ax.errorbar(
            sub["beta"], yy,
            xerr=[sub["beta"] - sub["ci_low"], sub["ci_high"] - sub["beta"]],
            fmt=marker, ms=4, lw=1.1, capsize=2, color=color, label=m,
        )
        handles.append(h)
    ax.axvline(0, color="#999999", lw=1.0, ls="--", zorder=0)
    ax.set_yticks(np.arange(len(order))[::-1])
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.spines[["top", "right"]].set_visible(False)
    return handles, models


def figure_stability(tidy: pd.DataFrame, order, cfg, out_dir, outcomes):
    """Both outcomes side by side: one shared predictor column, one legend."""
    fs = cfg["fs"]
    outcomes = [o for o in outcomes if (tidy["outcome"] == o).any()]
    if not outcomes:
        return

    w, h = cfg["FIGSIZE"]
    fig, axes = plt.subplots(
        1, len(outcomes), figsize=(w * len(outcomes), h), sharey=True
    )
    axes = np.atleast_1d(axes)

    for ax, outcome in zip(axes, outcomes):
        handles, models = _draw_forest(ax, tidy, order, cfg, outcome)
        unit = f" ({BDE_UNIT})" if outcome == "dft_bde" and not cfg["STANDARDIZE"] else ""
        ax.set_xlabel(rf"Multivariable coefficient, $\beta${unit}")
        ax.set_title(OUTCOME_TITLES.get(outcome, outcome), fontsize=fs, pad=6)

    axes[0].set_yticklabels([PRETTY.get(k, k) for k in order])
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)

    fig.legend(
        handles, models, frameon=False, ncol=min(len(models), 6),
        loc="lower center", bbox_to_anchor=(0.5, 1.0),
        columnspacing=1.4, handletextpad=0.5, fontsize=fs - 2,
    )
    fig.subplots_adjust(wspace=0.08)

    if cfg["SAVE"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"F1_coefficient_stability.{ext}", dpi=cfg["DPI"])
        print("saved F1_coefficient_stability")
    plt.show() if cfg["SHOW"] else plt.close(fig)


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #


def run(*, environment_all_df=None, all_al_results=None, settings=None):
    cfg = dict(DEFAULTS)
    cfg.update(settings or {})
    _apply_style(cfg["fs"])
    out_dir = Path(cfg["OUTPUT_DIR"])

    if environment_all_df is None:
        if not cfg["ENVIRONMENT_CSV"]:
            raise ValueError(
                "pass environment_all_df=... (the table Figure 6B is built from) "
                "or set ENVIRONMENT_CSV in settings"
            )
        environment_all_df = pd.read_csv(cfg["ENVIRONMENT_CSV"])

    df = environment_all_df.copy()
    print(f"environment table: {df.shape[0]} rows, {df.shape[1]} columns")

    df = augment_predictors(df, cfg, all_al_results=all_al_results)
    res = resolve_columns(df, cfg)
    X, order = build_design(df, res, cfg)

    outcomes = {}
    if res.get("dft_bde"):
        outcomes["dft_bde"] = pd.to_numeric(df[res["dft_bde"]], errors="coerce")
    if res.get("log_ki"):
        outcomes["log_ki"] = pd.to_numeric(df[res["log_ki"]], errors="coerce")
    if not outcomes:
        raise KeyError(f"no outcome column resolved; columns are {list(df.columns)}")

    tables = []

    # ---- T1 full coefficient tables ------------------------------------- #
    t1 = []
    for name, y in outcomes.items():
        tidy, fitted = fit_ols(X, y, order, "OLS (base)", name)
        if fitted is None:
            continue
        t1.append(tidy)
        print(f"\n{name}: n={int(fitted.nobs)}, R2={fitted.rsquared:.3f}")
    t1 = pd.concat(t1, ignore_index=True) if t1 else pd.DataFrame()
    tables.append(("T1_coefficients_full", t1))

    # ---- T2 VIF ---------------------------------------------------------- #
    keep = X.notna().all(axis=1)
    Xv = sm.add_constant(X[keep], has_constant="add")
    with np.errstate(divide="ignore", invalid="ignore"):
        t2 = pd.DataFrame(
            {
                "term": Xv.columns,
                "vif": [variance_inflation_factor(Xv.to_numpy(), i)
                        for i in range(Xv.shape[1])],
            }
        )
    t2 = t2[t2["term"] != "const"].reset_index(drop=True)
    tables.append(("T2_vif", t2))
    print("\nVIF:")
    print(t2.to_string(index=False))

    # ---- T3 Butina cluster-robust --------------------------------------- #
    t3 = []
    if res.get("smiles"):
        for cut in cfg["BUTINA_CUTOFFS"]:
            labels = butina_labels(df[res["smiles"]], cut, cfg)
            n_cl = int(len(set(labels[labels >= 0])))
            print(f"Butina cutoff {cut}: {n_cl} clusters")
            for name, y in outcomes.items():
                tidy, _ = fit_ols(X, y, order, f"Butina {cut}", name,
                                  groups=labels, n_clusters=n_cl)
                if len(tidy):
                    t3.append(tidy)
        t3 = pd.concat(t3, ignore_index=True) if t3 else pd.DataFrame()
        if len(t3):
            tables.append(("T3_cluster_robust_butina", t3))
    else:
        t3 = pd.DataFrame()
        warnings.warn("no SMILES column resolved; Butina checks skipped.")

    # ---- T4 logistic on hit status --------------------------------------- #
    t4 = pd.DataFrame()
    if res.get("hit"):
        hit = df[res["hit"]]
        hit = hit.map({True: 1, False: 0}).fillna(pd.to_numeric(hit, errors="coerce"))
        parts = [fit_logit(X, hit, order, "Logit (base)")[0]]
        if res.get("smiles"):
            mid = cfg["BUTINA_CUTOFFS"][len(cfg["BUTINA_CUTOFFS"]) // 2]
            labels = butina_labels(df[res["smiles"]], mid, cfg)
            n_cl = int(len(set(labels[labels >= 0])))
            parts.append(
                fit_logit(X, hit, order, f"Logit (Butina {mid})",
                          groups=labels, n_clusters=n_cl)[0]
            )
        parts = [p for p in parts if len(p)]
        t4 = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if len(t4):
            tables.append(("T4_logistic_hit_status", t4))
        print(f"\nlogistic: {int(hit.sum())} hits of {int(hit.notna().sum())}")
    else:
        warnings.warn("no hit-status column resolved; logistic model skipped.")

    # ---- T5 phase split + interaction ------------------------------------ #
    t5 = pd.DataFrame()
    if res.get("cycle"):
        cyc = pd.to_numeric(df[res["cycle"]], errors="coerce")
        late = (cyc >= cfg["PHASE_SWITCH_CYCLE"]).astype(float)
        parts = []
        for label, mask in [("AL1-3", late == 0), ("AL4-10", late == 1)]:
            for name, y in outcomes.items():
                tidy, _ = fit_ols(X[mask], y[mask], order, label, name)
                if len(tidy):
                    parts.append(tidy)
        # interaction: does any coefficient actually differ between phases?
        for name, y in outcomes.items():
            Xi = X.copy()
            Xi["phase_late"] = late
            varies_both = [
                k for k in order
                if X.loc[late == 0, k].nunique(dropna=True) > 1
                and X.loc[late == 1, k].nunique(dropna=True) > 1
            ]
            skipped = [k for k in order if k not in varies_both]
            if skipped:
                warnings.warn(
                    f"{name}: no phase interaction fitted for {skipped} -- constant "
                    "within one phase, so the interaction is not identified."
                )
            for k in varies_both:
                Xi[f"{k}:phase_late"] = X[k] * late
            inter_order = (order + ["phase_late"]
                           + [f"{k}:phase_late" for k in varies_both])
            tidy, fitted = fit_ols(Xi, y, inter_order, "phase interaction", name)
            if fitted is None:
                continue
            parts.append(tidy)
            terms = [f"{k}:phase_late" for k in varies_both
                     if f"{k}:phase_late" in fitted.params]
            if terms:
                ftest = fitted.f_test(" = 0, ".join(terms) + " = 0")
                print(f"\n{name}: joint test that all phase interactions are zero -> "
                      f"F={float(np.squeeze(ftest.fvalue)):.2f}, p={float(np.squeeze(ftest.pvalue)):.4f}")
        t5 = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if len(t5):
            tables.append(("T5_phase_split", t5))
    else:
        warnings.warn("no cycle column resolved; phase split skipped.")

    # ---- figure + write -------------------------------------------------- #
    stack = pd.concat(
        [t for t in (t1, t3, t5) if len(t)], ignore_index=True
    )
    stack = stack[stack["model"].isin(
        ["OLS (base)"] + [f"Butina {c}" for c in cfg["BUTINA_CUTOFFS"]] + ["AL1-3", "AL4-10"]
    )]
    if len(stack):
        figure_stability(stack, order, cfg, out_dir, list(outcomes))

    if cfg["SAVE"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname, table in tables:
            table.to_csv(out_dir / f"{fname}.csv", index=False)
        print(f"\ntables written to {out_dir}")

    return {
        "coefficients": t1,
        "vif": t2,
        "cluster_robust": t3,
        "logistic": t4,
        "phase_split": t5,
        "resolved_columns": res,
        "predictors": order,
    }