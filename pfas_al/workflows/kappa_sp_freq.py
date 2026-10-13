"""Kappa sp freq (SI_figures_AL_for_PFAS.ipynb, cell 8)."""


def run(*, settings=None):
    settings = {} if settings is None else dict(settings)
    import glob
    import os
    from tqdm.auto import tqdm
    from pfas_al.paths import ProjectPaths

    paths = settings.get("paths", ProjectPaths())
    ROUND = settings.get("ROUND", 10)
    ABLATION_DIR = settings.get(
        "ABLATION_DIR", os.path.join(paths.round_dir(ROUND), "kappa_ablation")
    )
    AL_DIR = settings.get("AL_DIR", os.path.join(ABLATION_DIR, "opt_jobs_complete"))
    OUT_DIR = settings.get("OUT_DIR", os.path.join(ABLATION_DIR, "sp_freq_jobs"))
    QUERY_PREFIX = settings.get("QUERY_PREFIX", "K0")
    NPROCS = settings.get("NPROCS", 12)
    CHARGE = settings.get("CHARGE", 0)
    METHOD_SCF = settings.get("METHOD_SCF", "! M062X def2-TZVP TightSCF DefGrid3")
    METHOD_FREQ = settings.get("METHOD_FREQ", "! M062X def2-TZVP TightSCF DefGrid3 Freq")
    WRITE_F_RADICAL = settings.get("WRITE_F_RADICAL", False)
    os.makedirs(OUT_DIR, exist_ok=True)

    def extract_xyz_from_orca_xyz(xyz_file):
        with open(xyz_file) as f:
            lines = f.readlines()
        if len(lines) < 3:
            return None
        try:
            n_atoms = int(lines[0].strip())
        except ValueError:
            return None
        coords = [l.strip() for l in lines[2 : 2 + n_atoms] if l.strip()]
        if len(coords) != n_atoms:
            return None
        return coords

    def write_orca_input(coords, out_path, method_line, mult):
        with open(out_path, "w") as f:
            f.write(f"{method_line}\n\n")
            f.write("%pal\n")
            f.write(f"  nprocs {NPROCS}\n")
            f.write("end\n\n")
            f.write(f"* xyz {CHARGE} {mult}\n")
            for line in coords:
                f.write(line + "\n")
            f.write("*\n")

    if WRITE_F_RADICAL:
        F_DIR = os.path.join(OUT_DIR, "F_radical")
        os.makedirs(F_DIR, exist_ok=True)
        F_COORDS = ["F  0.0  0.0  0.0"]
        write_orca_input(F_COORDS, os.path.join(F_DIR, "F_radical_sp.inp"), METHOD_SCF, mult=2)
        write_orca_input(F_COORDS, os.path.join(F_DIR, "F_radical_freq.inp"), METHOD_FREQ, mult=2)
        print("F radical SP and FREQ written.\n")
    else:
        print(f"F radical not rewritten; stage 3 reuses the round {ROUND} F_radical output.\n")
    al_folders = sorted(glob.glob(os.path.join(AL_DIR, f"{QUERY_PREFIX}_*")))
    print(f"Found {len(al_folders)} {QUERY_PREFIX}_xxx folders in {AL_DIR}")
    pairs, skipped = ([], [])
    for folder in al_folders:
        folder_label = os.path.basename(folder)
        frag_xyz = glob.glob(os.path.join(folder, "*_frag.xyz"))
        parent_xyz = glob.glob(os.path.join(folder, "*_parent.xyz"))
        all_xyz = glob.glob(os.path.join(folder, "*.xyz"))
        print(f"  {folder_label}: xyz files → {[os.path.basename(f) for f in all_xyz]}")
        if not parent_xyz:
            print("    ✗ Missing *_parent.xyz — skipping")
            skipped.append(folder_label)
            continue
        if not frag_xyz:
            print("    ✗ Missing *_frag.xyz — skipping")
            skipped.append(folder_label)
            continue
        pairs.append((folder_label, parent_xyz[0], frag_xyz[0]))
    print(f"\nComplete pairs found: {len(pairs)}")
    print(f"Skipped             : {len(skipped)}\n")
    written = []
    for folder_label, parent_xyz, frag_xyz in tqdm(pairs, desc="Writing SP+FREQ inputs"):
        out_subdir = os.path.join(OUT_DIR, folder_label)
        os.makedirs(out_subdir, exist_ok=True)
        for xyz_path, mult, label in [(parent_xyz, 1, "parent"), (frag_xyz, 2, "frag")]:
            base = os.path.splitext(os.path.basename(xyz_path))[0]
            coords = extract_xyz_from_orca_xyz(xyz_path)
            if coords is None:
                print(f"  Failed to extract coords from {base}.xyz — skipping")
                skipped.append(base)
                continue
            sp_path = os.path.join(out_subdir, f"{base}_sp.inp")
            freq_path = os.path.join(out_subdir, f"{base}_freq.inp")
            write_orca_input(coords, sp_path, METHOD_SCF, mult)
            write_orca_input(coords, freq_path, METHOD_FREQ, mult)
            written.append(base)
    print(f"\n{'=' * 50}")
    print(f"Molecules processed : {len(pairs)}")
    print(f"Input files written : {len(written) * 2}  ({len(written)} SP + {len(written)} FREQ)")
    print(f"Skipped             : {len(skipped)}")
    if pairs:
        sample_label, sample_parent, _ = pairs[0]
        sample_base = os.path.splitext(os.path.basename(sample_parent))[0]
        sample_sp = os.path.join(OUT_DIR, sample_label, f"{sample_base}_sp.inp")
        print(f"\nSample ({sample_base}_sp.inp):")
        print("─" * 50)
        with open(sample_sp) as f:
            print(f.read())
    return {}
