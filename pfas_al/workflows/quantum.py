"""Three separate ORCA stages; executing ORCA remains an external step."""

from pathlib import Path

from pfas_al.paths import ProjectPaths


def write_optimization_jobs(
    *, paths=ProjectPaths(), round_number=10, nprocs=12, num_conf=10, seed=42
):
    import pandas as pd
    from rdkit import Chem
    from pfas_al.geometry import smiles_to_xyz, get_non_f_fragment

    selection = pd.read_csv(paths.selection(round_number))
    if "mol_id" not in selection:
        selection["mol_id"] = [f"AL{round_number}_{i:03d}" for i in range(len(selection))]
    if selection.mol_id.duplicated().any():
        raise ValueError("mol_id must be unique")
    output = paths.round_dir(round_number) / "opt_jobs"
    output.mkdir(parents=True, exist_ok=True)
    manifest, failures = [], []
    for _, row in selection.iterrows():
        query = str(row.mol_id)
        if Path(query).name != query or query in {".", ".."}:
            raise ValueError(f"Invalid job ID: {query}")
        fragment = get_non_f_fragment(row.fragment_c, row.fragment_f)
        if fragment is None:
            failures.append({"mol_id": query, "error": "No unique carbon radical fragment"})
            continue
        job = output / query
        job.mkdir(exist_ok=True)
        failed = False
        for species, smiles, multiplicity in [("parent", row.molecule, 1), ("frag", fragment, 2)]:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or Chem.GetFormalCharge(mol) != 0:
                error = "Original ORCA workflow requires a neutral, valid structure"
                xyz = None
            else:
                xyz, error = smiles_to_xyz(smiles, f"{query}_{species}", num_conf, seed)
            if error:
                failures.append({"mol_id": query, "species": species, "error": error})
                failed = True
                break
            stem = f"{query}_{species}"
            (job / f"{stem}.xyz").write_text(xyz + "\n")
            (job / f"{stem}.inp").write_text(
                f"# AL round {round_number}; {query}; {species}\n"
                f"! r2SCAN-3c TightSCF Opt\n%pal nprocs {nprocs} end\n"
                f"* xyzfile 0 {multiplicity} {stem}.xyz\n"
            )
        if not failed:
            manifest.append({**row.to_dict(), "query_id": query, "job_dir": str(job)})
    pd.DataFrame(manifest).to_csv(output / "job_manifest.csv", index=False)
    pd.DataFrame(failures, columns=["mol_id", "species", "error"]).to_csv(
        output / "embedding_failures.csv", index=False
    )
    return {"manifest": pd.DataFrame(manifest), "failures": pd.DataFrame(failures)}


def write_sp_freq_jobs(*, paths=ProjectPaths(), round_number=10, nprocs=12):
    from pfas_al.orca import xyz_coordinates, write_input

    base = paths.round_dir(round_number)
    completed = base / "opt_jobs_complete"
    output = base / "sp_freq_jobs"
    folders = sorted(p for p in completed.glob(f"AL{round_number}_*") if p.is_dir())
    if not folders:
        raise FileNotFoundError(f"No completed optimization folders in {completed}")
    written = []
    for folder in folders:
        for species, multiplicity in [("parent", 1), ("frag", 2)]:
            matches = list(folder.glob(f"*_{species}.xyz"))
            if len(matches) != 1:
                raise ValueError(
                    f"Expected one optimized {species} XYZ in {folder}, found {len(matches)}"
                )
            coords = xyz_coordinates(matches[0])
            for suffix, method in [
                ("sp", "M062X def2-TZVP TightSCF DefGrid3"),
                ("freq", "M062X def2-TZVP TightSCF DefGrid3 Freq"),
            ]:
                written.append(
                    write_input(
                        output / folder.name / f"{matches[0].stem}_{suffix}.inp",
                        coords,
                        method=method,
                        multiplicity=multiplicity,
                        nprocs=nprocs,
                    )
                )
    # Atomic F has no vibrational modes: use its electronic energy and exactly zero ZPE.
    written.append(
        write_input(
            output / "F_radical/F_radical_sp.inp", "F 0.0 0.0 0.0", multiplicity=2, nprocs=nprocs
        )
    )
    return written


def collect_results(*, paths=ProjectPaths(), round_number=10):
    import pandas as pd
    from pfas_al.orca import extract_energy, extract_zpe, calculate_bde

    base = paths.round_dir(round_number)
    output = base / "sp_freq_results"
    fluorine = output / "F_radical"
    e_f = extract_energy(fluorine / "F_radical_sp.out")
    # Preserve an existing F frequency output, when supplied by the old workflow.
    zpe_file = fluorine / "F_radical_freq.out"
    zpe_f = extract_zpe(zpe_file) if zpe_file.exists() else 0.0
    selection = pd.read_csv(paths.selection(round_number))
    if "mol_id" not in selection:
        selection["mol_id"] = [f"AL{round_number}_{i:03d}" for i in range(len(selection))]
    if selection.mol_id.duplicated().any():
        raise ValueError("mol_id must be unique")
    records = []
    for query in selection.mol_id:
        folder = output / str(query)
        try:
            values = []
            for suffix in ["parent_sp", "parent_freq", "frag_sp", "frag_freq"]:
                files = list(folder.glob(f"*_{suffix}.out"))
                if len(files) != 1:
                    raise ValueError(f"Expected one {suffix}.out, found {len(files)}")
                values.append((extract_energy if suffix.endswith("sp") else extract_zpe)(files[0]))
            bde = calculate_bde(*values, e_f, zpe_f)
            records.append({"mol_id": query, "dft_bde": bde, "error": None})
        except (OSError, ValueError) as error:
            records.append({"mol_id": query, "dft_bde": float("nan"), "error": str(error)})
    results = pd.DataFrame(records, columns=["mol_id", "dft_bde", "error"])
    labelled = selection.drop(columns=["dft_bde", "error"], errors="ignore").merge(
        results, on="mol_id", validate="one_to_one"
    )
    labelled.to_csv(paths.labels(round_number), index=False)
    return labelled
