"""Random-selection control for the AL campaign.

Design
------
The AL arm already exists (the 338 molecules of cycles 4-10), so only the
random arm has to be computed. Against that comparator a random arm of ~50 is
enough if the random hit rate is near 2-3%, and ~100 if it is near 5%, so the
sampling is staged: draw STAGE_SIZE, run DFT, then call analyse(); it reports
whether the comparison is already decided or a second stage is needed.

Which bond is calculated
------------------------
Both arms use the same weakest-bond model to choose which C-F bond to send to
DFT; only the molecule choice differs. That isolates the contribution of
acquisition rather than confounding it with bond selection, which Figure 2C
already validates separately. Set BOND_CHOICE to "random" to ablate both
together instead.

Outputs
-------
R1  the sampled molecules, in the same schema as a round's selection.csv
R2  the sampling manifest: pool size, filters applied, exclusions, seed
R3  comparison against the AL arm, once DFT values are available
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULTS = {
    # the pool the campaign started from, not a round's remnant
    "POOL_CSV": "data/pubchem_pfas_pool.csv.gz",
    "AL_RESULTS_CSV": None,
    "SOURCE_COLLECTIONS_DIR": "data/ablation_studies/source_collections",
    "AL_RESULTS_GLOB": "**/all_al_results*.csv",
    "OUTPUT_DIR": "data/ablation_studies/random_control",
    # None -> detect the SMILES column from the file's own headers
    "ID_COL": None,
    "ID_CANDIDATES": ("molecule", "smiles", "canonical_smiles", "isosmiles",
                      "SMILES", "CanonicalSMILES", "IsomericSMILES", "structure"),
    # bond-level predictions for BOND_CHOICE="model"; the pool file itself may
    # be molecule-level, in which case point this at the prediction cache
    "PREDICTIONS_CSV": None,
    # acquisition filters, taken from AcquisitionConfig so the two arms see
    # the same candidate set
    "MIN_LOG_KI": -4.0,
    "MAX_LOG_KI": -1.5,
    "MIN_NCF": 4,
    # staged sampling
    "STAGE_SIZE": 50,
    "SEED": 20260926,
    "PREVIOUS_SELECTION": None,      # csv of an earlier stage, to exclude
    # a sampled molecule that already has a DFT value keeps it rather than
    # being dropped; excluding them would remove the AL-enriched part of the
    # pool from the control and bias the comparison
    "REUSE_EXISTING_LABELS": True,
    "BOND_CHOICE": "random",         # "random" needs no model; "model" needs predictions
    "PREDICT_FN": None,              # optional callable scoring a bond-level frame
    # comparison
    "AL_PHASE_FROM_CYCLE": 4,
    "BDE_HIT": 106.5,
    "LOGKI_HIT": -3.0,
    # the control runs as a pseudo-round so it goes through the campaign's own
    # ORCA stages unchanged; quantum.write_sp_freq_jobs globs AL{round}_* , so
    # the ids must follow that pattern
    "RANDOM_ROUND": 99,
    "NPROCS": 12,
    "NUM_CONF": 10,
    "CONF_SEED": 42,
    "SAVE": True,
}


def detect_id_column(frame: pd.DataFrame, cfg: dict) -> str:
    """The SMILES column, chosen by name and confirmed by parsing a sample."""
    from rdkit import Chem
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    if cfg.get("ID_COL"):
        if cfg["ID_COL"] not in frame.columns:
            raise KeyError(
                f"{cfg['ID_COL']!r} not in {list(frame.columns)[:12]}..."
            )
        return cfg["ID_COL"]

    lowered = {c.lower(): c for c in frame.columns}
    ordered = [lowered[n.lower()] for n in cfg["ID_CANDIDATES"]
               if n.lower() in lowered]
    ordered += [c for c in frame.columns if c not in ordered]

    for column in ordered:
        sample = frame[column].dropna().astype(str).head(20)
        if sample.empty:
            continue
        parsed = sum(Chem.MolFromSmiles(v) is not None for v in sample)
        if parsed >= max(3, int(0.8 * len(sample))):
            print(f"SMILES column: {column!r}")
            return column
    raise KeyError(
        "no parseable SMILES column found; set ID_COL in settings. "
        f"Columns: {list(frame.columns)}"
    )


def find_al_results_csv(cfg):
    if cfg.get("AL_RESULTS_CSV"):
        return Path(cfg["AL_RESULTS_CSV"])
    root = Path(cfg["SOURCE_COLLECTIONS_DIR"])
    hits = sorted(root.glob(cfg["AL_RESULTS_GLOB"])) if root.exists() else []
    if not hits:
        raise FileNotFoundError(f"no {cfg['AL_RESULTS_GLOB']} under {root}")
    return max(hits, key=lambda p: p.stat().st_mtime)


# --------------------------------------------------------------------------- #
# candidate set
# --------------------------------------------------------------------------- #


def enumerate_bonds(molecules, cfg) -> pd.DataFrame:
    """Bond-level rows for a molecule-level pool, using the project's own
    C-F enumeration so the bond set matches what acquisition saw."""
    from pfas_al.acquisition import enumerate_pool

    frame = enumerate_pool(list(molecules))
    print(f"enumerated {len(frame)} C-F bonds across "
          f"{frame['molecule'].nunique()} molecules")
    return frame


def choose_bonds(sample: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Pick the C-F bond that will be sent to DFT, for the sampled molecules.

    "random" needs nothing but RDKit. "model" needs predicted BDEs, supplied
    either through PREDICTIONS_CSV or by a predict_fn in settings taking a
    bond-level frame and returning it with a bde_mean column.
    """
    bonds = enumerate_bonds(sample["molecule"], cfg)
    if bonds.empty:
        raise ValueError("no C-F bonds enumerated for the sampled molecules")

    if cfg["BOND_CHOICE"] == "random":
        chosen = (bonds.groupby("molecule", sort=True)
                  .sample(n=1, random_state=cfg["SEED"])
                  .reset_index(drop=True))
        chosen["bond_choice"] = "random bond"
    else:
        scored = None
        if cfg.get("PREDICT_FN") is not None:
            scored = cfg["PREDICT_FN"](bonds)
        elif cfg.get("PREDICTIONS_CSV"):
            preds = pd.read_csv(cfg["PREDICTIONS_CSV"], low_memory=False)
            key = [c for c in ("molecule", "bond_idx") if c in preds.columns]
            scored = bonds.merge(preds, on=key, how="left")
        if scored is None:
            raise KeyError(
                "BOND_CHOICE='model' needs predictions: pass PREDICT_FN (a "
                "callable scoring a bond-level frame) or PREDICTIONS_CSV. "
                "Use BOND_CHOICE='random' for a model-free control."
            )
        mean_col = next((c for c in ("bde_mean", "min_bde_mean", "pred_bde")
                         if c in scored.columns), None)
        if mean_col is None:
            raise KeyError(f"no predicted-BDE column after scoring: "
                           f"{list(scored.columns)}")
        idx = scored.groupby("molecule", sort=True)[mean_col].idxmin()
        chosen = scored.loc[idx].reset_index(drop=True)
        chosen["bond_choice"] = "model weakest"

    chosen["n_cf_bonds"] = chosen["molecule"].map(bonds.groupby("molecule").size())
    keep = [c for c in sample.columns if c not in chosen.columns]
    return chosen.merge(sample[["molecule"] + keep], on="molecule", how="left")


def apply_filters(frame: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """The acquisition window, recomputed with the acquisition estimator."""
    from pfas_al.descriptors import compute_log_ki_fast, count_perfluorinated_carbons

    frame = frame.copy()
    frame["log_Ki"] = frame[cfg["ID_COL"]].map(compute_log_ki_fast)
    frame["nCF"] = frame[cfg["ID_COL"]].map(count_perfluorinated_carbons)

    in_window = ((frame["log_Ki"] > cfg["MIN_LOG_KI"])
                 & (frame["log_Ki"] < cfg["MAX_LOG_KI"]))
    enough_cf = frame["nCF"] >= cfg["MIN_NCF"]
    kept = frame.loc[in_window & enough_cf].copy()

    counts = {
        "molecules_in_pool": int(len(frame)),
        "fail_log_ki_window": int((~in_window).sum()),
        "fail_ncf": int((~enough_cf).sum()),
        "eligible": int(len(kept)),
    }
    return kept, counts


# --------------------------------------------------------------------------- #
# sampling
# --------------------------------------------------------------------------- #


def run(*, settings=None):
    """Sample the control arm.

    Order matters: filter and sample at molecule level first, then work out
    which bond to calculate for the handful that were drawn. Enumerating or
    scoring bonds across the whole 100k pool would cost hours and change
    nothing about the sample.
    """
    cfg = dict(DEFAULTS)
    cfg.update(settings or {})
    out_dir = Path(cfg["OUTPUT_DIR"])

    pool = pd.read_csv(cfg["POOL_CSV"], low_memory=False)
    cfg["ID_COL"] = detect_id_column(pool, cfg)
    pool = pool.rename(columns={cfg["ID_COL"]: "molecule"})
    cfg["ID_COL"] = "molecule"
    pool = pool.drop_duplicates(subset=["molecule"])
    print(f"pool: {cfg['POOL_CSV']}, {len(pool)} molecules")

    # 1. the acquisition window, at molecule level
    eligible, counts = apply_filters(pool, cfg)

    # 2. molecules that already carry a DFT value keep it
    al = pd.read_csv(find_al_results_csv(cfg))
    labelled = al.drop_duplicates(subset=["molecule"]).set_index("molecule")
    counts["already_dft_evaluated"] = int(len(labelled))
    if cfg["REUSE_EXISTING_LABELS"]:
        counts["eligible_with_existing_label"] = int(
            eligible["molecule"].isin(labelled.index).sum()
        )
    else:
        eligible = eligible[~eligible["molecule"].isin(labelled.index)]

    if cfg["PREVIOUS_SELECTION"]:
        previous = pd.read_csv(cfg["PREVIOUS_SELECTION"])["molecule"].tolist()
        eligible = eligible[~eligible["molecule"].isin(previous)]
        counts["excluded_previous_stage"] = len(previous)
    counts["eligible_after_exclusions"] = int(len(eligible))

    # 3. the draw
    n = min(cfg["STAGE_SIZE"], len(eligible))
    if n < cfg["STAGE_SIZE"]:
        warnings.warn(
            f"only {n} eligible molecules remain; requested {cfg['STAGE_SIZE']}"
        )
    sample = eligible.sample(n=n, random_state=cfg["SEED"]).reset_index(drop=True)

    # 4. which bond to calculate, for the sampled molecules only
    sample = choose_bonds(sample, cfg)

    sample["mol_id"] = [f"AL{cfg['RANDOM_ROUND']}_{i:03d}"
                        for i in range(len(sample))]
    sample["arm"] = "random"
    sample["seed"] = cfg["SEED"]

    if cfg["REUSE_EXISTING_LABELS"]:
        for column in ("dft_bde", "log_Ki_plot"):
            if column in labelled.columns:
                sample[column] = sample["molecule"].map(labelled[column])
        sample["needs_dft"] = sample.get(
            "dft_bde", pd.Series(np.nan, index=sample.index)
        ).isna()
        print(f"\n{int((~sample['needs_dft']).sum())} of {len(sample)} sampled "
              f"molecules already have a DFT value; "
              f"{int(sample['needs_dft'].sum())} need calculation")

    print("\nsampling:")
    for key, value in counts.items():
        print(f"  {key:30s} {value}")
    print(f"  {'sampled this stage':30s} {len(sample)}")

    if cfg["SAVE"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        sample.to_csv(out_dir / "R1_random_selection.csv", index=False)
        pd.DataFrame([{**counts, "stage_size": len(sample),
                       "seed": cfg["SEED"], "bond_choice": cfg["BOND_CHOICE"],
                       "min_log_ki": cfg["MIN_LOG_KI"],
                       "max_log_ki": cfg["MAX_LOG_KI"],
                       "min_ncf": cfg["MIN_NCF"],
                       "pool": str(cfg["POOL_CSV"])}]).to_csv(
            out_dir / "R2_sampling_manifest.csv", index=False)
        print(f"\nwritten to {out_dir}")
        print("next: run the DFT pipeline on the rows with needs_dft = True, "
              "then call random_control.analyse(labels_csv=...)")

    return {"selection": sample, "manifest": counts}


def stage_for_dft(*, selection_csv=None, settings=None):
    """Write the control's selection.csv where the DFT pipeline expects it.

    The rows land in data/al_rounds/round_{RANDOM_ROUND}/selection.csv so that
    quantum.write_optimization_jobs, write_sp_freq_jobs and collect_results all
    work on the control arm with no changes and with the campaign's settings.
    """
    from pfas_al.paths import ProjectPaths

    cfg = dict(DEFAULTS)
    cfg.update(settings or {})
    out_dir = Path(cfg["OUTPUT_DIR"])
    paths = cfg.get("paths") or ProjectPaths()
    round_number = cfg["RANDOM_ROUND"]

    selection = pd.read_csv(selection_csv or (out_dir / "R1_random_selection.csv"))
    todo = selection[selection.get("needs_dft", True).astype(bool)].copy()
    print(f"{len(todo)} of {len(selection)} sampled molecules need DFT")
    if todo.empty:
        return todo

    missing = [c for c in ("molecule", "fragment_c", "fragment_f")
               if c not in todo.columns or todo[c].isna().all()]
    if missing:
        raise KeyError(
            f"quantum.write_optimization_jobs needs {missing}; the enumerated "
            "bonds did not carry them"
        )

    # ids must be unique, path-safe, and match the AL{round}_* glob
    todo["mol_id"] = [f"AL{round_number}_{i:03d}" for i in range(len(todo))]
    for column, value in (("min_bde_mean", np.nan), ("weakest_bond_std", np.nan),
                          ("lcb", np.nan), ("cluster", -1)):
        todo[column] = todo.get(column, value)

    target = Path(paths.selection(round_number))
    target.parent.mkdir(parents=True, exist_ok=True)
    todo.to_csv(target, index=False)
    todo.to_csv(out_dir / "R4_staged_for_dft.csv", index=False)
    print(f"written to {target}")
    return todo


def write_jobs(*, settings=None):
    """ORCA optimisation inputs, through the campaign's own writer."""
    from pfas_al.paths import ProjectPaths
    from pfas_al.workflows import quantum

    cfg = dict(DEFAULTS)
    cfg.update(settings or {})
    paths = cfg.get("paths") or ProjectPaths()
    result = quantum.write_optimization_jobs(
        paths=paths,
        round_number=cfg["RANDOM_ROUND"],
        nprocs=cfg["NPROCS"],
        num_conf=cfg["NUM_CONF"],
        seed=cfg["CONF_SEED"],
    )
    print(f"{len(result['manifest'])} jobs written, "
          f"{len(result['failures'])} embedding failures")
    print(f"run ORCA, copy the finished folders to "
          f"{paths.round_dir(cfg['RANDOM_ROUND']) / 'opt_jobs_complete'}, "
          "then call write_sp_freq() ")
    return result


def audit_opt_jobs(*, settings=None, quarantine=True):
    """Report - and optionally set aside - optimisation folders that did not finish.

    quantum.write_sp_freq_jobs requires exactly one *_parent.xyz and one
    *_frag.xyz per folder and raises on the first that is short. A folder is
    short when the Opt did not converge or the geometry never came back from
    the cluster. Moving those into opt_jobs_incomplete/ leaves the campaign's
    writer untouched and keeps the skipped molecules auditable: they stay in
    selection.csv, so collect_results records them with dft_bde = NaN and they
    drop out of analyse() through its dropna.
    """
    from pfas_al.paths import ProjectPaths

    cfg = dict(DEFAULTS)
    cfg.update(settings or {})
    paths = cfg.get("paths") or ProjectPaths()
    round_number = cfg["RANDOM_ROUND"]

    base = Path(paths.round_dir(round_number))
    completed = base / "opt_jobs_complete"
    parked = base / "opt_jobs_incomplete"
    if not completed.exists():
        raise FileNotFoundError(f"{completed} does not exist")

    folders = sorted(p for p in completed.glob(f"AL{round_number}_*") if p.is_dir())
    if not folders:
        raise FileNotFoundError(f"No AL{round_number}_* folders in {completed}")

    rows = []
    for folder in folders:
        counts = {s: len(list(folder.glob(f"*_{s}.xyz"))) for s in ("parent", "frag")}
        rows.append({
            "mol_id": folder.name,
            "n_parent_xyz": counts["parent"],
            "n_frag_xyz": counts["frag"],
            "complete": counts["parent"] == 1 and counts["frag"] == 1,
        })
    audit = pd.DataFrame(rows)
    short = audit.loc[~audit["complete"]]

    print(f"{len(audit)} optimisation folders in {completed}")
    print(f"  complete   {int(audit['complete'].sum())}")
    print(f"  incomplete {len(short)}")
    for _, row in short.iterrows():
        print(f"    {row.mol_id}  parent={row.n_parent_xyz} frag={row.n_frag_xyz}")

    if quarantine and not short.empty:
        import shutil

        parked.mkdir(parents=True, exist_ok=True)
        for mol_id in short["mol_id"]:
            destination = parked / mol_id
            if destination.exists():
                shutil.rmtree(destination)
            shutil.move(str(completed / mol_id), str(destination))
        print(f"  moved {len(short)} folders to {parked}")

    if cfg["SAVE"]:
        out_dir = Path(cfg["OUTPUT_DIR"])
        out_dir.mkdir(parents=True, exist_ok=True)
        audit.to_csv(out_dir / "R6_optimisation_audit.csv", index=False)
        print(f"written to {out_dir / 'R6_optimisation_audit.csv'}")
    return audit


def write_sp_freq(*, settings=None, skip_incomplete=True):
    from pfas_al.paths import ProjectPaths
    from pfas_al.workflows import quantum

    cfg = dict(DEFAULTS)
    cfg.update(settings or {})
    paths = cfg.get("paths") or ProjectPaths()

    skipped = 0
    if skip_incomplete:
        audit = audit_opt_jobs(settings=settings, quarantine=True)
        skipped = int((~audit["complete"]).sum())

    written = quantum.write_sp_freq_jobs(
        paths=paths, round_number=cfg["RANDOM_ROUND"], nprocs=cfg["NPROCS"]
    )
    # 4 inputs per molecule (parent/frag x sp/freq), plus one F radical SP
    molecules = (len(written) - 1) // 4
    print(f"{len(written)} SP/FREQ inputs written for {molecules} molecules; "
          f"{skipped} skipped for incomplete optimisation")
    return written


def collect(*, settings=None):
    """ZPE-corrected BDEs for the control arm, then merge back onto R1."""
    from pfas_al.paths import ProjectPaths
    from pfas_al.workflows import quantum

    cfg = dict(DEFAULTS)
    cfg.update(settings or {})
    out_dir = Path(cfg["OUTPUT_DIR"])
    paths = cfg.get("paths") or ProjectPaths()

    labelled = quantum.collect_results(
        paths=paths, round_number=cfg["RANDOM_ROUND"]
    )
    ok = labelled["dft_bde"].notna().sum()
    print(f"{ok} of {len(labelled)} control calculations produced a BDE")

    selection = pd.read_csv(out_dir / "R1_random_selection.csv")
    new = labelled.set_index("molecule")["dft_bde"]
    selection["dft_bde"] = selection["dft_bde"].fillna(
        selection["molecule"].map(new)
    ) if "dft_bde" in selection else selection["molecule"].map(new)
    if "log_Ki_plot" not in selection:
        from pfas_al.descriptors import compute_log_ki

        selection["log_Ki_plot"] = selection["molecule"].map(compute_log_ki)
    else:
        blank = selection["log_Ki_plot"].isna()
        if blank.any():
            from pfas_al.descriptors import compute_log_ki

            selection.loc[blank, "log_Ki_plot"] = (
                selection.loc[blank, "molecule"].map(compute_log_ki)
            )
    selection.to_csv(out_dir / "R5_random_arm_labelled.csv", index=False)
    print(f"written to {out_dir / 'R5_random_arm_labelled.csv'}")
    return selection


def cleanup(*, settings=None, confirm=False):
    """Delete the control's bulky ORCA folders once the BDEs are collected.

    Only the pseudo-round's own job directories are touched. The campaign's
    rounds are never removed: their outputs are the paper's raw data.
    """
    import shutil

    from pfas_al.paths import ProjectPaths

    cfg = dict(DEFAULTS)
    cfg.update(settings or {})
    paths = cfg.get("paths") or ProjectPaths()
    base = Path(paths.round_dir(cfg["RANDOM_ROUND"]))
    labels = Path(paths.labels(cfg["RANDOM_ROUND"]))

    if not labels.exists():
        raise FileNotFoundError(
            f"{labels} not found; collect the BDEs before deleting the jobs"
        )
    targets = [base / name for name in
               ("opt_jobs", "opt_jobs_complete", "sp_freq_jobs", "sp_freq_results")]
    targets = [t for t in targets if t.exists()]
    total = sum(sum(f.stat().st_size for f in t.rglob("*") if f.is_file())
                for t in targets)
    print(f"{len(targets)} folders under {base}, {total / 1e6:.0f} MB")
    for t in targets:
        print(f"  {t}")
    if not confirm:
        print("nothing deleted; call cleanup(confirm=True) to remove them")
        return targets
    for t in targets:
        shutil.rmtree(t)
    print(f"deleted; {labels.name} and selection.csv kept")
    return targets


# --------------------------------------------------------------------------- #
# comparison
# --------------------------------------------------------------------------- #


def analyse(*, labels_csv, settings=None):
    """Compare the random arm against AL cycles 4-10 once DFT is done."""
    from scipy import stats

    cfg = dict(DEFAULTS)
    cfg.update(settings or {})
    out_dir = Path(cfg["OUTPUT_DIR"])

    random_arm = pd.read_csv(labels_csv)
    al = pd.read_csv(find_al_results_csv(cfg))
    al = al[al["cycle"] >= cfg["AL_PHASE_FROM_CYCLE"]]

    def hit_rate(frame, bde_col, logki_col):
        frame = frame.dropna(subset=[bde_col, logki_col])
        hits = ((frame[bde_col] < cfg["BDE_HIT"])
                & (frame[logki_col] > cfg["LOGKI_HIT"])).sum()
        return int(hits), int(len(frame))

    bde_col = next((c for c in ("dft_bde", "bde") if c in random_arm.columns), None)
    logki_col = next((c for c in ("log_Ki_plot", "log_Ki")
                      if c in random_arm.columns), None)
    if bde_col is None or logki_col is None:
        raise KeyError(
            f"need a DFT BDE and a log Ki column in {labels_csv}; "
            f"found {list(random_arm.columns)}"
        )

    r_hits, r_n = hit_rate(random_arm, bde_col, logki_col)
    a_hits, a_n = hit_rate(al, "dft_bde", "log_Ki_plot")

    table = [[a_hits, a_n - a_hits], [r_hits, r_n - r_hits]]
    odds, p = stats.fisher_exact(table, alternative="greater")

    r_rate, a_rate = r_hits / r_n if r_n else np.nan, a_hits / a_n
    print(f"AL cycles {cfg['AL_PHASE_FROM_CYCLE']}-10: {a_hits}/{a_n} "
          f"({100 * a_rate:.1f}%)")
    print(f"random arm            : {r_hits}/{r_n} ({100 * r_rate:.1f}%)")
    print(f"Fisher exact, AL > random: p = {p:.4g}, odds ratio = {odds:.2f}")

    if p < 0.05:
        verdict = "decided: AL hit rate exceeds random"
    elif r_rate >= a_rate:
        verdict = "decided against: random matches or beats AL"
    else:
        from statsmodels.stats.power import NormalIndPower
        from statsmodels.stats.proportion import proportion_effectsize

        needed = NormalIndPower().solve_power(
            proportion_effectsize(a_rate, max(r_rate, 1e-3)),
            power=0.8, alpha=0.05, ratio=a_n, alternative="larger",
        )
        verdict = (f"not yet decided: about {int(np.ceil(needed))} random "
                   "molecules needed in total for 80% power at the observed rates")
    print(verdict)

    result = pd.DataFrame([{
        "al_hits": a_hits, "al_n": a_n, "al_rate": a_rate,
        "random_hits": r_hits, "random_n": r_n, "random_rate": r_rate,
        "fisher_p": p, "odds_ratio": odds, "verdict": verdict,
    }])
    if cfg["SAVE"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        result.to_csv(out_dir / "R3_comparison.csv", index=False)
        print(f"written to {out_dir / 'R3_comparison.csv'}")
    return result