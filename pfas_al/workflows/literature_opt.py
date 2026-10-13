"""Literature opt (SMILES_to_structure_and_BDE_for_experimental.ipynb, cell 10)."""


def run(*, LITERATURE_DIR, PREDICTION_OUTPUT, settings=None):
    settings = {} if settings is None else dict(settings)
    import pandas as pd

    INPUT_CSV = settings.get("INPUT_CSV", PREDICTION_OUTPUT)
    OPT_OUTPUT_DIR = settings.get("OPT_OUTPUT_DIR", LITERATURE_DIR / "opt_jobs")
    NPROCS = settings.get("NPROCS", 12)
    PARENT_CHARGE = settings.get("PARENT_CHARGE", 0)
    PARENT_MULT = settings.get("PARENT_MULT", 1)
    FRAG_CHARGE = settings.get("FRAG_CHARGE", 0)
    FRAG_MULT = settings.get("FRAG_MULT", 2)
    NUM_CONF = settings.get("NUM_CONF", 10)
    SEED = settings.get("SEED", 42)
    OPT_TEMPLATE = settings.get(
        "OPT_TEMPLATE",
        "# Literature PFAS validation\n# Query ID: {query_id}\n# Species: {species}\n# Predicted weakest-bond BDE: {pred_bde:.4f} kcal/mol\n# Ensemble std: {pred_std:.4f} kcal/mol\n\n! r2SCAN-3c TightSCF Opt\n\n%pal nprocs {nprocs} end\n\n* xyzfile {charge} {mult} {xyz_file}\n",
    )
    from pfas_al.geometry import get_non_f_fragment
    from pfas_al.geometry import smiles_to_xyz

    def write_orca_job(
        job_directory, query_id, species, smiles, predicted_bde, predicted_std, charge, multiplicity
    ):
        xyz_content, error = smiles_to_xyz(
            smiles, label=f"{query_id}_{species}", num_conf=NUM_CONF, seed=SEED
        )
        if error:
            return (False, error)
        xyz_filename = f"{query_id}_{species}.xyz"
        with open(job_directory / xyz_filename, "w") as output_file:
            output_file.write(xyz_content)
        input_text = OPT_TEMPLATE.format(
            query_id=query_id,
            species=species,
            pred_bde=predicted_bde,
            pred_std=predicted_std,
            nprocs=NPROCS,
            charge=charge,
            mult=multiplicity,
            xyz_file=xyz_filename,
        )
        input_filename = f"{query_id}_{species}.inp"
        with open(job_directory / input_filename, "w") as output_file:
            output_file.write(input_text)
        return (True, {"xyz_file": xyz_filename, "inp_file": input_filename})

    prediction_df = pd.read_csv(INPUT_CSV)
    required_columns = {
        "query_id",
        "molecule",
        "fragment_c",
        "fragment_f",
        "min_bde_mean",
        "weakest_bond_std",
    }
    missing_columns = required_columns - set(prediction_df.columns)
    if missing_columns:
        raise KeyError(f"Required columns are missing: {sorted(missing_columns)}")
    OPT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    failures = []
    manifest_rows = []
    for _, row in prediction_df.iterrows():
        query_id = row["query_id"]
        parent_smiles = row["molecule"]
        fragment_c = str(row["fragment_c"]).strip()
        fragment_f = str(row["fragment_f"]).strip()
        carbon_radical_smiles = get_non_f_fragment(fragment_c, fragment_f)
        predicted_bde = float(row["min_bde_mean"])
        predicted_std = float(row["weakest_bond_std"])
        if carbon_radical_smiles is None:
            failures.append(
                {
                    "query_id": query_id,
                    "molecule": parent_smiles,
                    "fragment_c": fragment_c,
                    "fragment_f": fragment_f,
                    "reason": "Could not identify unique non-F fragment",
                }
            )
            print(f"[FAIL] {query_id}: could not identify non-F fragment")
            continue
        job_directory = OPT_OUTPUT_DIR / query_id
        job_directory.mkdir(parents=True, exist_ok=True)
        parent_success, parent_information = write_orca_job(
            job_directory=job_directory,
            query_id=query_id,
            species="parent",
            smiles=parent_smiles,
            predicted_bde=predicted_bde,
            predicted_std=predicted_std,
            charge=PARENT_CHARGE,
            multiplicity=PARENT_MULT,
        )
        if not parent_success:
            failures.append(
                {
                    "query_id": query_id,
                    "molecule": parent_smiles,
                    "reason": f"Parent job failed: {parent_information}",
                }
            )
            print(f"[FAIL] {query_id} parent: {parent_information}")
            continue
        fragment_success, fragment_information = write_orca_job(
            job_directory=job_directory,
            query_id=query_id,
            species="frag",
            smiles=carbon_radical_smiles,
            predicted_bde=predicted_bde,
            predicted_std=predicted_std,
            charge=FRAG_CHARGE,
            multiplicity=FRAG_MULT,
        )
        if not fragment_success:
            failures.append(
                {
                    "query_id": query_id,
                    "molecule": parent_smiles,
                    "fragment_c": fragment_c,
                    "fragment_f": fragment_f,
                    "reason": f"Fragment job failed: {fragment_information}",
                }
            )
            print(f"[FAIL] {query_id} fragment: {fragment_information}")
            continue
        manifest_rows.append(
            {
                "query_id": query_id,
                "job_dir": str(job_directory),
                "molecule": parent_smiles,
                "fragment_c": fragment_c,
                "fragment_f": fragment_f,
                "relaxed_fragment": carbon_radical_smiles,
                "pred_bde_mean": predicted_bde,
                "pred_bde_std": predicted_std,
                "parent_charge": PARENT_CHARGE,
                "parent_mult": PARENT_MULT,
                "frag_charge": FRAG_CHARGE,
                "frag_mult": FRAG_MULT,
                "parent_xyz": parent_information["xyz_file"],
                "parent_inp": parent_information["inp_file"],
                "frag_xyz": fragment_information["xyz_file"],
                "frag_inp": fragment_information["inp_file"],
            }
        )
        print(f"[OK] {query_id}")
    job_manifest_df = pd.DataFrame(manifest_rows)
    job_manifest_path = OPT_OUTPUT_DIR / "job_manifest.csv"
    job_manifest_df.to_csv(job_manifest_path, index=False)
    if failures:
        failure_path = OPT_OUTPUT_DIR / "embedding_failures.csv"
        pd.DataFrame(failures).to_csv(failure_path, index=False)
        print(f"Failures saved to:\n{failure_path}")
    print(f"\nSucceeded: {len(job_manifest_df)}")
    print(f"Failed: {len(failures)}")
    print(f"Manifest:\n{job_manifest_path}")
    return {}
