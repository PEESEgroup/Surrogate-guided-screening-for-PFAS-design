"""Literature results (SMILES_to_structure_and_BDE_for_experimental.ipynb, cell 12)."""


def run(*, settings=None):
    settings = {} if settings is None else dict(settings)
    from IPython.display import display
    import numpy as np
    import pandas as pd
    from pfas_al.paths import ProjectPaths

    paths = settings.get("paths", ProjectPaths())
    LITERATURE_DIR = settings.get("LITERATURE_DIR", paths.root / "literature")
    OUTPUTS = settings.get("OUTPUTS", LITERATURE_DIR / "sp_freq_results")
    F_RADICAL_DIRECTORY = settings.get("F_RADICAL_DIRECTORY", OUTPUTS / "F_radical")
    HARTREE_TO_KCAL = settings.get("HARTREE_TO_KCAL", 627.509474)
    FINAL_RESULTS_FILE = settings.get(
        "FINAL_RESULTS_FILE", LITERATURE_DIR / "literature_molecules_with_DFT_BDE.csv"
    )
    from pfas_al.orca import extract_energy
    from pfas_al.orca import extract_zpe

    fluorine_energy = extract_energy(F_RADICAL_DIRECTORY / "F_radical_sp.out")
    fluorine_zpe = extract_zpe(F_RADICAL_DIRECTORY / "F_radical_freq.out")
    print(f"F radical energy: {fluorine_energy:.6f} Eh")
    print(f"F radical ZPE: {fluorine_zpe:.6f} Eh")
    records = []
    literature_output_folders = sorted(OUTPUTS.glob("LIT_*"))
    print(f"\nFound {len(literature_output_folders)} literature output folders")
    for folder in literature_output_folders:
        query_id = folder.name
        parent_sp = list(folder.glob("*_parent_sp.out"))
        parent_frequency = list(folder.glob("*_parent_freq.out"))
        fragment_sp = list(folder.glob("*_frag_sp.out"))
        fragment_frequency = list(folder.glob("*_frag_freq.out"))
        missing_files = []
        if not parent_sp:
            missing_files.append("parent_sp")
        if not parent_frequency:
            missing_files.append("parent_freq")
        if not fragment_sp:
            missing_files.append("fragment_sp")
        if not fragment_frequency:
            missing_files.append("fragment_freq")
        if missing_files:
            print(f"{query_id}: missing {missing_files}")
            records.append({"query_id": query_id, "dft_bde": np.nan, "error": str(missing_files)})
            continue
        try:
            parent_energy = extract_energy(parent_sp[0])
            parent_zpe = extract_zpe(parent_frequency[0])
            fragment_energy = extract_energy(fragment_sp[0])
            fragment_zpe = extract_zpe(fragment_frequency[0])
            dft_bde = (
                fragment_energy
                + fragment_zpe
                + (fluorine_energy + fluorine_zpe)
                - (parent_energy + parent_zpe)
            ) * HARTREE_TO_KCAL
            if dft_bde < 0:
                print(f"{query_id}: negative BDE ({dft_bde:.2f})")
                records.append({"query_id": query_id, "dft_bde": np.nan, "error": "negative BDE"})
            else:
                print(f"{query_id}: BDE = {dft_bde:.3f} kcal/mol")
                records.append({"query_id": query_id, "dft_bde": dft_bde, "error": None})
        except Exception as error:
            print(f"{query_id}: FAILED - {error}")
            records.append({"query_id": query_id, "dft_bde": np.nan, "error": str(error)})
    dft_results_df = pd.DataFrame(records)
    PREDICTION_OUTPUT = settings.get(
        "PREDICTION_OUTPUT", LITERATURE_DIR / "literature_predicted_weakest_CF_bonds.csv"
    )
    literature_prediction_df = pd.read_csv(PREDICTION_OUTPUT)
    literature_dft_df = literature_prediction_df.merge(
        dft_results_df[["query_id", "dft_bde", "error"]], on="query_id", how="left"
    )
    literature_dft_df.to_csv(FINAL_RESULTS_FILE, index=False)
    valid_dft_df = literature_dft_df.dropna(subset=["dft_bde"])
    print(f"\nTotal predicted molecules: {len(literature_dft_df)}")
    print(f"Valid DFT BDEs: {len(valid_dft_df)}")
    print(f"Failed or missing: {len(literature_dft_df) - len(valid_dft_df)}")
    if len(valid_dft_df) > 0:
        print(
            f"BDE range: {valid_dft_df['dft_bde'].min():.2f} - {valid_dft_df['dft_bde'].max():.2f} kcal/mol"
        )
    print(f"\nSaved:\n{FINAL_RESULTS_FILE}")
    display(
        literature_dft_df[
            [
                "query_id",
                "Paper",
                "Compound / label",
                "molecule",
                "fragment_c",
                "fragment_f",
                "min_bde_mean",
                "weakest_bond_std",
                "dft_bde",
                "error",
            ]
        ]
    )
    return {"literature_dft_df": literature_dft_df}
