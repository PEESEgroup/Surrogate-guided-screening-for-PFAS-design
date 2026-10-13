"""Hit discovery (Finetuning_for_PFAS_substitution.ipynb, cell 46)."""


def run(*, settings=None):
    settings = {} if settings is None else dict(settings)
    from IPython.display import display
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from tqdm.auto import tqdm
    from pfas_al.paths import ProjectPaths

    tqdm.pandas()
    fs = settings.get("fs", 12)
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
    paths = settings.get("paths", ProjectPaths())
    AL_BASE_DIR = settings.get("AL_BASE_DIR", paths.root)
    OUTPUT_DIR = settings.get("OUTPUT_DIR", os.path.join(AL_BASE_DIR, "figures"))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    MAX_COMPLETED_CYCLE = settings.get("MAX_COMPLETED_CYCLE", 10)
    BDE_HIT_THRESHOLD = settings.get("BDE_HIT_THRESHOLD", 106.5)
    LOGKI_HIT_THRESHOLD = settings.get("LOGKI_HIT_THRESHOLD", -3.0)
    COLOR_BAR = settings.get("COLOR_BAR", "#7FB3D5")
    COLOR_LINE = settings.get("COLOR_LINE", "#E74C3C")
    COLOR_PHASE_1 = settings.get("COLOR_PHASE_1", "#DCEAF5")
    COLOR_PHASE_2 = settings.get("COLOR_PHASE_2", "#FBE5D6")
    COLOR_DIVIDER = settings.get("COLOR_DIVIDER", "#666666")
    settings.get("COLOR_TEXT", "#252525")

    def compute_log_ki(smiles):
        """
        Calculate log Ki using the molecular-volume QSPR:

            log Ki = 0.0174 * Vm - 7.05

        Vm is calculated from an RDKit-generated and MMFF-optimized
        three-dimensional structure.

        The same calculation is applied to every AL cycle, including
        Cycles 1–3, for which log Ki was not used during acquisition.
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return np.nan
            mol = Chem.AddHs(mol)
            embedding_status = AllChem.EmbedMolecule(mol, randomSeed=42)
            if embedding_status != 0:
                return np.nan
            try:
                AllChem.MMFFOptimizeMolecule(mol, maxIters=1000)
            except Exception:
                pass
            molecular_volume = AllChem.ComputeMolVolume(mol) * 0.6022
            log_ki = 0.0174 * molecular_volume - 7.05
            return log_ki
        except Exception:
            return np.nan

    cycle_data = []
    for cycle in range(1, MAX_COMPLETED_CYCLE + 1):
        file_path = str(paths.labels(cycle))
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Cycle {cycle} file not found:\n{file_path}")
        cycle_df = pd.read_csv(file_path)
        if "molecule" not in cycle_df.columns:
            raise ValueError(f"'molecule' is missing from Cycle {cycle}.")
        if "dft_bde" not in cycle_df.columns:
            raise ValueError(f"'dft_bde' is missing from Cycle {cycle}.")
        cycle_df = cycle_df.copy()
        cycle_df["cycle"] = cycle
        cycle_data.append(cycle_df)
        print(f"Cycle {cycle}: {len(cycle_df)} rows loaded")
    all_al_results = pd.concat(cycle_data, ignore_index=True)
    print(f"\nTotal loaded rows: {len(all_al_results):,}")
    all_al_results["dft_bde"] = pd.to_numeric(all_al_results["dft_bde"], errors="coerce")
    all_al_results["log_Ki_plot"] = all_al_results["molecule"].progress_apply(compute_log_ki)
    n_missing_bde = all_al_results["dft_bde"].isna().sum()
    n_missing_logki = all_al_results["log_Ki_plot"].isna().sum()
    print(f"Missing DFT BDE values: {n_missing_bde}")
    print(f"Missing log Ki values: {n_missing_logki}")
    all_al_results["is_dual_objective_hit"] = (all_al_results["dft_bde"] < BDE_HIT_THRESHOLD) & (
        all_al_results["log_Ki_plot"] > LOGKI_HIT_THRESHOLD
    )
    all_al_results["acquisition_phase"] = np.where(
        all_al_results["cycle"] <= 3, "BDE-focused", "Activity-constrained"
    )
    cycle_summary = (
        all_al_results.groupby("cycle")
        .agg(
            successful_dft=("dft_bde", lambda values: values.notna().sum()),
            hits=("is_dual_objective_hit", "sum"),
        )
        .reindex(range(1, MAX_COMPLETED_CYCLE + 1), fill_value=0)
        .reset_index()
    )
    cycle_summary["hits"] = cycle_summary["hits"].astype(int)
    cycle_summary["cumulative_hits"] = cycle_summary["hits"].cumsum()
    cycle_summary["hit_rate_percent"] = np.where(
        cycle_summary["successful_dft"] > 0,
        100 * cycle_summary["hits"] / cycle_summary["successful_dft"],
        np.nan,
    )
    display(cycle_summary)
    print("\nTotal dual-objective hits:", cycle_summary["hits"].sum())
    return {
        "all_al_results": all_al_results,
        "cycle_summary": cycle_summary,
        "AL_BASE_DIR": AL_BASE_DIR,
        "OUTPUT_DIR": OUTPUT_DIR,
        "MAX_COMPLETED_CYCLE": MAX_COMPLETED_CYCLE,
        "COLOR_BAR": COLOR_BAR,
        "COLOR_DIVIDER": COLOR_DIVIDER,
        "COLOR_LINE": COLOR_LINE,
        "COLOR_PHASE_1": COLOR_PHASE_1,
        "COLOR_PHASE_2": COLOR_PHASE_2,
    }
