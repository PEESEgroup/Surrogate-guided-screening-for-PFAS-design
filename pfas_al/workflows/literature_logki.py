"""Literature logki (SMILES_to_structure_and_BDE_for_experimental.ipynb, cell 5)."""


def run(*, settings=None):
    settings = {} if settings is None else dict(settings)
    from IPython.display import display
    import shutil
    from copy import copy
    import numpy as np
    import pandas as pd
    from tqdm.auto import tqdm
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from openpyxl import load_workbook
    from openpyxl.utils import get_column_letter
    from pfas_al.paths import ProjectPaths

    paths = settings.get("paths", ProjectPaths())
    INPUT_FILE = settings.get(
        "INPUT_FILE", paths.root / "literature" / "PFAS_literature_structures_collated.xlsx"
    )
    OUTPUT_FILE = settings.get(
        "OUTPUT_FILE", INPUT_FILE.with_name("PFAS_literature_structures_collated_with_logKi.xlsx")
    )
    SHEET_NAME = settings.get("SHEET_NAME", "PFAS Structures")
    COLLECTED_SMILES_COLUMN = settings.get("COLLECTED_SMILES_COLUMN", "SMILES as collected")
    NEUTRAL_SMILES_COLUMN = settings.get("NEUTRAL_SMILES_COLUMN", "Neutral / charge-free ML SMILES")
    COMPOUND_COLUMN = settings.get("COMPOUND_COLUMN", "Compound / label")

    def compute_log_ki(smiles):
        """
        Calculate log Ki using:

            log Ki = 0.0174 * Vm - 7.05

        Vm is calculated from an RDKit-generated and MMFF-optimized
        3D structure.

        AllChem.ComputeMolVolume returns molecular volume in Å^3.
        Multiplication by 0.6022 converts Å^3 per molecule to
        cm^3 mol^-1.

        Returns
        -------
        molecular_volume : float
            Vm in cm^3 mol^-1.

        log_ki : float
            Calculated log Ki.

        status : str
            Calculation status.
        """
        if smiles is None or pd.isna(smiles):
            return (np.nan, np.nan, "Skipped: no ML-compatible SMILES")
        smiles = str(smiles).strip()
        if not smiles:
            return (np.nan, np.nan, "Skipped: empty SMILES")
        try:
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                return (np.nan, np.nan, "Failed: RDKit could not parse SMILES")
            if len(Chem.GetMolFrags(molecule)) != 1:
                return (np.nan, np.nan, "Skipped: disconnected structure or salt")
            if any((atom.GetFormalCharge() != 0 for atom in molecule.GetAtoms())):
                return (np.nan, np.nan, "Skipped: formally charged structure")
            molecule = Chem.AddHs(molecule)
            embedding_status = AllChem.EmbedMolecule(molecule, randomSeed=42)
            if embedding_status != 0:
                return (np.nan, np.nan, "Failed: 3D embedding")
            optimization_status = None
            try:
                optimization_status = AllChem.MMFFOptimizeMolecule(molecule, maxIters=1000)
            except Exception:
                optimization_status = -1
            volume_angstrom3 = AllChem.ComputeMolVolume(molecule)
            molecular_volume = volume_angstrom3 * 0.6022
            log_ki = 0.0174 * molecular_volume - 7.05
            if optimization_status == 0:
                status = "Calculated: MMFF converged"
            elif optimization_status == 1:
                status = "Calculated: MMFF reached iteration limit"
            else:
                status = "Calculated: embedded geometry used; MMFF unavailable"
            return (float(molecular_volume), float(log_ki), status)
        except Exception as error:
            return (np.nan, np.nan, f"Failed: {type(error).__name__}: {error}")

    def clean_smiles_cell(value):
        if pd.isna(value):
            return None
        value = str(value).strip()
        if not value:
            return None
        if value.lower() in {"nan", "none", "null"}:
            return None
        return value

    def inspect_smiles(smiles):
        """
        Check whether a SMILES is parseable, single-component,
        and free of formal atomic charges.
        """
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return (False, "unparseable")
        if len(Chem.GetMolFrags(molecule)) != 1:
            return (False, "multiple fragments")
        if any((atom.GetFormalCharge() != 0 for atom in molecule.GetAtoms())):
            return (False, "formal atomic charge present")
        return (True, "charge-free")

    def select_ml_smiles(row):
        """
        Selection order:

        1. Use the explicitly supplied neutral/charge-free ML SMILES.
        2. Otherwise, use the collected SMILES only if it is already
           single-component and charge-free.
        3. Never neutralize, remove salts, or rewrite a structure here.
        """
        neutral_smiles = clean_smiles_cell(row.get(NEUTRAL_SMILES_COLUMN))
        if neutral_smiles is not None:
            is_valid, reason = inspect_smiles(neutral_smiles)
            if is_valid:
                return (
                    neutral_smiles,
                    NEUTRAL_SMILES_COLUMN,
                    "Selected explicit neutral ML structure",
                )
            return (None, None, f"Skipped: supplied neutral ML SMILES is {reason}")
        collected_smiles = clean_smiles_cell(row.get(COLLECTED_SMILES_COLUMN))
        if collected_smiles is None:
            return (None, None, "Skipped: no SMILES available")
        is_valid, reason = inspect_smiles(collected_smiles)
        if is_valid:
            return (
                collected_smiles,
                COLLECTED_SMILES_COLUMN,
                "Selected collected structure because it is already charge-free",
            )
        return (None, None, f"Skipped: collected structure is not ML-compatible ({reason})")

    literature_df = pd.read_excel(INPUT_FILE, sheet_name=SHEET_NAME)
    required_columns = {COMPOUND_COLUMN, COLLECTED_SMILES_COLUMN, NEUTRAL_SMILES_COLUMN}
    missing_columns = required_columns - set(literature_df.columns)
    if missing_columns:
        raise KeyError(f"Required workbook columns are missing: {sorted(missing_columns)}")
    selection_results = literature_df.apply(select_ml_smiles, axis=1, result_type="expand")
    selection_results.columns = [
        "SMILES used for log Ki",
        "SMILES source for log Ki",
        "ML SMILES selection status",
    ]
    literature_df = pd.concat([literature_df, selection_results], axis=1)
    unique_ml_smiles = literature_df["SMILES used for log Ki"].dropna().drop_duplicates().tolist()
    calculation_cache = {}
    for smiles in tqdm(unique_ml_smiles, desc="Calculating literature log Ki"):
        calculation_cache[smiles] = compute_log_ki(smiles)
    molecular_volumes = []
    calculated_log_ki = []
    calculation_statuses = []
    for _, row in literature_df.iterrows():
        smiles = row["SMILES used for log Ki"]
        if pd.isna(smiles):
            molecular_volumes.append(np.nan)
            calculated_log_ki.append(np.nan)
            calculation_statuses.append(row["ML SMILES selection status"])
            continue
        molecular_volume, log_ki, calculation_status = calculation_cache[smiles]
        molecular_volumes.append(molecular_volume)
        calculated_log_ki.append(log_ki)
        calculation_statuses.append(calculation_status)
    literature_df["Vm (cm3 mol-1)"] = molecular_volumes
    literature_df["Calculated log Ki"] = calculated_log_ki
    literature_df["log Ki calculation status"] = calculation_statuses
    n_total = len(literature_df)
    n_calculated = literature_df["Calculated log Ki"].notna().sum()
    n_skipped = n_total - n_calculated
    print(f"Literature rows: {n_total}")
    print(f"log Ki calculated: {n_calculated}")
    print(f"Skipped or failed: {n_skipped}")
    display_columns = [
        "Paper",
        COMPOUND_COLUMN,
        "SMILES used for log Ki",
        "SMILES source for log Ki",
        "Vm (cm3 mol-1)",
        "Calculated log Ki",
        "log Ki calculation status",
    ]
    display(literature_df[display_columns])
    shutil.copy2(INPUT_FILE, OUTPUT_FILE)
    workbook = load_workbook(OUTPUT_FILE)
    worksheet = workbook[SHEET_NAME]
    if worksheet.max_row - 1 != len(literature_df):
        raise ValueError(
            "Excel row count does not match the pandas table. Results were not written."
        )
    output_columns = [
        "SMILES used for log Ki",
        "SMILES source for log Ki",
        "ML SMILES selection status",
        "Vm (cm3 mol-1)",
        "Calculated log Ki",
        "log Ki calculation status",
    ]
    first_output_column = worksheet.max_column + 1
    template_header = worksheet.cell(row=1, column=worksheet.max_column)
    for offset, column_name in enumerate(output_columns):
        column_number = first_output_column + offset
        header_cell = worksheet.cell(row=1, column=column_number, value=column_name)
        header_cell._style = copy(template_header._style)
        header_cell.font = copy(template_header.font)
        header_cell.fill = copy(template_header.fill)
        header_cell.border = copy(template_header.border)
        header_cell.alignment = copy(template_header.alignment)
        header_cell.number_format = template_header.number_format
    for dataframe_index, row in literature_df.iterrows():
        excel_row = dataframe_index + 2
        for offset, column_name in enumerate(output_columns):
            value = row[column_name]
            if pd.isna(value):
                value = None
            elif isinstance(value, np.generic):
                value = value.item()
            worksheet.cell(row=excel_row, column=first_output_column + offset, value=value)
    column_widths = {
        "SMILES used for log Ki": 55,
        "SMILES source for log Ki": 30,
        "ML SMILES selection status": 42,
        "Vm (cm3 mol-1)": 18,
        "Calculated log Ki": 18,
        "log Ki calculation status": 44,
    }
    for offset, column_name in enumerate(output_columns):
        column_number = first_output_column + offset
        column_letter = get_column_letter(column_number)
        worksheet.column_dimensions[column_letter].width = column_widths[column_name]
    vm_column = get_column_letter(first_output_column + output_columns.index("Vm (cm3 mol-1)"))
    logki_column = get_column_letter(
        first_output_column + output_columns.index("Calculated log Ki")
    )
    for excel_row in range(2, worksheet.max_row + 1):
        worksheet[f"{vm_column}{excel_row}"].number_format = "0.000"
        worksheet[f"{logki_column}{excel_row}"].number_format = "0.000"
    workbook.save(OUTPUT_FILE)
    print(f"\nSaved without overwriting the source:\n{OUTPUT_FILE}")
    return {"literature_df": literature_df}
