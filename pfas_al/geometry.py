"""Seeded ETKDG conformers and minimum-MMFF-energy XYZ export."""

from rdkit import Chem
from rdkit.Chem import AllChem


def get_non_f_fragment(fragment1, fragment2):
    f_like = {"[F]", "F"}

    f1 = str(fragment1).strip()
    f2 = str(fragment2).strip()

    if f1 in f_like and f2 not in f_like:
        return f2
    if f2 in f_like and f1 not in f_like:
        return f1
    if f1 not in f_like and f2 in f_like:
        return f1

    return None


def smiles_to_xyz(smiles, label, num_conf=10, seed=42):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "SMILES parse failed"

    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 0

    conf_ids = AllChem.EmbedMultipleConfs(mol, numConfs=num_conf, params=params)
    if len(conf_ids) == 0:
        return None, "ETKDG embedding failed"

    mmff_props = AllChem.MMFFGetMoleculeProperties(mol)
    if mmff_props is None:
        return None, "MMFF properties failed"

    energies = []
    for conf_id in conf_ids:
        try:
            AllChem.MMFFOptimizeMolecule(mol, confId=conf_id, maxIters=2000)
            ff = AllChem.MMFFGetMoleculeForceField(mol, mmff_props, confId=conf_id)
            if ff is None:
                continue
            energy = ff.CalcEnergy()
            energies.append((energy, conf_id))
        except Exception:
            continue

    if len(energies) == 0:
        return None, "MMFF optimization failed"

    best_conf_id = min(energies, key=lambda x: x[0])[1]
    conf = mol.GetConformer(best_conf_id)
    n_atoms = mol.GetNumAtoms()

    lines = [str(n_atoms), label]
    for i in range(n_atoms):
        symbol = mol.GetAtomWithIdx(i).GetSymbol()
        pos = conf.GetAtomPosition(i)
        lines.append(f"{symbol:<4} {pos.x:>14.8f} {pos.y:>14.8f} {pos.z:>14.8f}")

    return "\n".join(lines), None
