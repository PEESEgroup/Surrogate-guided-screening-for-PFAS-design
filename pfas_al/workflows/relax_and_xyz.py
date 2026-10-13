"""Sample XYZ structures for illustration/SI (Relax_and_xyz.ipynb, all cells)."""

from pathlib import Path

from pfas_al.paths import ProjectPaths

PFHXS_SMILES = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)S(=O)(=O)[O-]"
REFERENCE_ATOMS = ["C", "F", "Cl", "N", "O", "S"]


def sample_molecules(*, paths=ProjectPaths(), n_bde=5, n_pubchem=20, seed=42):
    """BDE-db2 C-F molecules and PubChem PFAS molecules, seeded for reproducibility."""
    import pandas as pd

    bde = pd.read_csv(paths.base_bde)
    pubchem = pd.read_csv(paths.pubchem, low_memory=False)

    bde_smiles = (
        bde[bde["bond_type"] == "C-F"]["molecule"]
        .dropna()
        .drop_duplicates()
        .sample(n_bde, random_state=seed)
    )
    pubchem_smiles = (
        pubchem["SMILES"].dropna().drop_duplicates().sample(n_pubchem, random_state=seed)
    )
    return bde_smiles, pubchem_smiles


def relax_xyz(mol, filename, *, seed=42):
    """Single-conformer relaxation for small fragments; MMFF with a UFF fallback."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    conf_id = AllChem.EmbedMolecule(mol, params)

    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, confId=conf_id)
    else:
        AllChem.UFFOptimizeMolecule(mol, confId=conf_id)

    Chem.MolToXYZFile(mol, str(filename), confId=conf_id)


def run(*, paths=ProjectPaths(), output_dir="xyz", seed=42):
    """Write sample-set XYZs, an example radical pair, PFHxS, and single-atom references."""
    from pfas_al.chemistry import homolytic_cf_cleavage
    from pfas_al.geometry import smiles_to_xyz

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bde_smiles, pubchem_smiles = sample_molecules(paths=paths, seed=seed)

    for i, smiles in enumerate(bde_smiles):
        xyz, error = smiles_to_xyz(smiles, label=f"BDEdb2_{i}", seed=seed)
        if error:
            print(f"BDEdb2_{i}: {error}")
            continue
        (output_dir / f"BDEdb2_{i}.xyz").write_text(xyz + "\n")

    for i, smiles in enumerate(pubchem_smiles):
        xyz, error = smiles_to_xyz(smiles, label=f"PubChem_{i}", seed=seed)
        if error:
            print(f"PubChem_{i}: {error}")
            continue
        (output_dir / f"PubChem_{i}.xyz").write_text(xyz + "\n")

    # Example homolytic C-F cleavage: relax the R* and F* fragments of the first BDE-db2 sample
    from rdkit import Chem

    first_smiles = bde_smiles.iloc[0]
    mol = Chem.MolFromSmiles(first_smiles)
    for bond in mol.GetBonds():
        atoms = {bond.GetBeginAtom().GetSymbol(), bond.GetEndAtom().GetSymbol()}
        if atoms == {"C", "F"}:
            fragments = homolytic_cf_cleavage(first_smiles, bond.GetIdx())
            break
    else:
        fragments = None

    if fragments is not None:
        r_radical = Chem.MolFromSmiles(fragments["fragment_c"])
        f_radical = Chem.MolFromSmiles(fragments["fragment_f"])
        relax_xyz(r_radical, output_dir / "BDEdb2_0_R_radical.xyz", seed=seed)
        relax_xyz(f_radical, output_dir / "BDEdb2_0_F_radical.xyz", seed=seed)

    # PFHxS: representative long-chain PFAS surfactant
    pfhxs_xyz, error = smiles_to_xyz(PFHXS_SMILES, label="PFHxS", seed=seed)
    if error:
        print(f"PFHxS: {error}")
    else:
        (output_dir / "PFHxS.xyz").write_text(pfhxs_xyz + "\n")
        print(f"Saved {output_dir / 'PFHxS.xyz'}")

    # Single-atom references, used as isolated-atom energies in DFT thermochemistry
    for element in REFERENCE_ATOMS:
        xyz = f"1\n{element}\n{element}  0.000000  0.000000  0.000000\n"
        (output_dir / f"{element}.xyz").write_text(xyz)
        print(f"Saved {output_dir / f'{element}.xyz'}")

    return {"bde_smiles": bde_smiles, "pubchem_smiles": pubchem_smiles, "output_dir": output_dir}
