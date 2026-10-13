"""Literature sp freq (SMILES_to_structure_and_BDE_for_experimental.ipynb, cell 11)."""


def run(*, settings=None):
    settings = {} if settings is None else dict(settings)
    from tqdm.auto import tqdm
    from pfas_al.paths import ProjectPaths

    paths = settings.get("paths", ProjectPaths())
    LITERATURE_DIR = settings.get("LITERATURE_DIR", paths.root / "literature")
    OPT_COMPLETE_DIR = settings.get("OPT_COMPLETE_DIR", LITERATURE_DIR / "opt_jobs_complete")
    SP_FREQ_DIR = settings.get("SP_FREQ_DIR", LITERATURE_DIR / "sp_freq_jobs")
    NPROCS = settings.get("NPROCS", 12)
    CHARGE = settings.get("CHARGE", 0)
    METHOD_SCF = settings.get("METHOD_SCF", "! M062X def2-TZVP TightSCF DefGrid3")
    METHOD_FREQ = settings.get("METHOD_FREQ", "! M062X def2-TZVP TightSCF DefGrid3 Freq")
    SP_FREQ_DIR.mkdir(parents=True, exist_ok=True)

    def extract_xyz_from_orca_xyz(xyz_file):
        with open(xyz_file) as input_file:
            lines = input_file.readlines()
        if len(lines) < 3:
            return None
        try:
            number_of_atoms = int(lines[0].strip())
        except ValueError:
            return None
        coordinates = [line.strip() for line in lines[2 : 2 + number_of_atoms] if line.strip()]
        if len(coordinates) != number_of_atoms:
            return None
        return coordinates

    def write_orca_input(coordinates, output_path, method_line, multiplicity):
        with open(output_path, "w") as output_file:
            output_file.write(f"{method_line}\n\n")
            output_file.write("%pal\n")
            output_file.write(f"  nprocs {NPROCS}\n")
            output_file.write("end\n\n")
            output_file.write(f"* xyz {CHARGE} {multiplicity}\n")
            for coordinate_line in coordinates:
                output_file.write(coordinate_line + "\n")
            output_file.write("*\n")

    fluorine_directory = SP_FREQ_DIR / "F_radical"
    fluorine_directory.mkdir(parents=True, exist_ok=True)
    fluorine_coordinates = ["F  0.0  0.0  0.0"]
    write_orca_input(
        coordinates=fluorine_coordinates,
        output_path=fluorine_directory / "F_radical_sp.inp",
        method_line=METHOD_SCF,
        multiplicity=2,
    )
    write_orca_input(
        coordinates=fluorine_coordinates,
        output_path=fluorine_directory / "F_radical_freq.inp",
        method_line=METHOD_FREQ,
        multiplicity=2,
    )
    print("F radical SP and frequency inputs written.")
    literature_folders = sorted(OPT_COMPLETE_DIR.glob("LIT_*"))
    print(f"Found {len(literature_folders)} literature optimization folders")
    pairs = []
    skipped = []
    for folder in literature_folders:
        folder_label = folder.name
        parent_xyz = list(folder.glob("*_parent.xyz"))
        fragment_xyz = list(folder.glob("*_frag.xyz"))
        if not parent_xyz:
            print(f"{folder_label}: missing parent XYZ")
            skipped.append(folder_label)
            continue
        if not fragment_xyz:
            print(f"{folder_label}: missing fragment XYZ")
            skipped.append(folder_label)
            continue
        pairs.append((folder_label, parent_xyz[0], fragment_xyz[0]))
    print(f"\nComplete pairs: {len(pairs)}")
    print(f"Skipped: {len(skipped)}")
    written_species = []
    for folder_label, parent_xyz, fragment_xyz in tqdm(
        pairs, desc="Writing SP and frequency inputs"
    ):
        output_subdirectory = SP_FREQ_DIR / folder_label
        output_subdirectory.mkdir(parents=True, exist_ok=True)
        for xyz_path, multiplicity, species in [
            (parent_xyz, 1, "parent"),
            (fragment_xyz, 2, "frag"),
        ]:
            base_name = xyz_path.stem
            coordinates = extract_xyz_from_orca_xyz(xyz_path)
            if coordinates is None:
                print(f"Failed to extract coordinates from {xyz_path.name}")
                skipped.append(base_name)
                continue
            sp_path = output_subdirectory / f"{base_name}_sp.inp"
            frequency_path = output_subdirectory / f"{base_name}_freq.inp"
            write_orca_input(
                coordinates=coordinates,
                output_path=sp_path,
                method_line=METHOD_SCF,
                multiplicity=multiplicity,
            )
            write_orca_input(
                coordinates=coordinates,
                output_path=frequency_path,
                method_line=METHOD_FREQ,
                multiplicity=multiplicity,
            )
            written_species.append((folder_label, species))
    print(f"\nMolecules processed: {len(pairs)}")
    print(f"Species processed: {len(written_species)}")
    print(f"Input files written: {2 * len(written_species)}")
    print(f"Skipped entries: {len(skipped)}")
    return {}
