"""Literature prepare (SMILES_to_structure_and_BDE_for_experimental.ipynb, cell 8)."""


def run(*, settings=None):
    settings = {} if settings is None else dict(settings)
    from IPython.display import display
    import numpy as np
    import pandas as pd
    from rdkit import Chem, RDLogger
    from pfas_al.paths import ProjectPaths

    RDLogger.DisableLog("rdApp.*")
    paths = settings.get("paths", ProjectPaths())
    LITERATURE_DIR = settings.get("LITERATURE_DIR", paths.root / "literature")
    INPUT_XLSX = settings.get(
        "INPUT_XLSX", LITERATURE_DIR / "PFAS_literature_structures_collated_with_logKi.xlsx"
    )
    SHEET_NAME = settings.get("SHEET_NAME", "PFAS Structures")
    PREDICTION_OUTPUT = settings.get(
        "PREDICTION_OUTPUT", LITERATURE_DIR / "literature_predicted_weakest_CF_bonds.csv"
    )
    LITERATURE_DIR.mkdir(parents=True, exist_ok=True)
    literature_df = pd.read_excel(INPUT_XLSX, sheet_name=SHEET_NAME)
    required_columns = {"Paper", "Compound / label", "SMILES used for log Ki"}
    missing_columns = required_columns - set(literature_df.columns)
    if missing_columns:
        raise KeyError(
            f"Required columns are missing: {sorted(missing_columns)}\nRun the previous literature log Ki calculation cell first."
        )

    def canonicalize_smiles(smiles):
        if pd.isna(smiles):
            return np.nan
        smiles = str(smiles).strip()
        if not smiles:
            return np.nan
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return np.nan
        return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)

    literature_input_df = literature_df.copy()
    literature_input_df["molecule"] = literature_input_df["SMILES used for log Ki"].apply(
        canonicalize_smiles
    )
    literature_input_df = (
        literature_input_df.dropna(subset=["molecule"])
        .drop_duplicates(subset=["molecule"], keep="first")
        .reset_index(drop=True)
    )
    literature_input_df["query_id"] = [
        f"LIT_{index:03d}" for index in range(len(literature_input_df))
    ]

    def is_single_neutral_structure(smiles):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return False
        if len(Chem.GetMolFrags(molecule)) != 1:
            return False
        if any((atom.GetFormalCharge() != 0 for atom in molecule.GetAtoms())):
            return False
        return True

    literature_input_df["is_single_neutral_structure"] = literature_input_df["molecule"].apply(
        is_single_neutral_structure
    )
    invalid_input_df = literature_input_df[
        ~literature_input_df["is_single_neutral_structure"]
    ].copy()
    literature_input_df = (
        literature_input_df[literature_input_df["is_single_neutral_structure"]]
        .copy()
        .reset_index(drop=True)
    )
    print(f"Unique ML-compatible structures: {len(literature_input_df)}")
    print(f"Rejected after final neutral-structure check: {len(invalid_input_df)}")
    display(literature_input_df[["query_id", "Paper", "Compound / label", "molecule"]])
    return {
        "literature_input_df": literature_input_df,
        "LITERATURE_DIR": LITERATURE_DIR,
        "PREDICTION_OUTPUT": PREDICTION_OUTPUT,
    }
