"""Distinct acquisition (MolMR) and reporting (3-D volume) descriptors."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors


def compute_log_ki_fast(smiles):
    """Fast log_Ki via MolMR approximation (~0.95 correlation with Vm)."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.nan
        mr = Descriptors.MolMR(mol)
        vm = mr * 2.7  # empirical MolMR → Vm conversion
        return 0.0174 * vm - 7.05
    except:
        return np.nan


def count_perfluorinated_carbons(smiles):
    """OECD PFAS definition: C bonded to >=1 F and no H/Cl/Br/I."""
    if not isinstance(smiles, str):
        return 0
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0
    mol = Chem.AddHs(mol)
    count = 0
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "C":
            continue
        nbr = [n.GetSymbol() for n in atom.GetNeighbors()]
        if "F" in nbr and not any(s in ("H", "Cl", "Br", "I") for s in nbr):
            count += 1
    return count


def morgan_fp(smi, radius=2, nbits=2048):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return np.zeros(nbits)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
    return np.array(fp)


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

        # MMFF optimization may not be available for every molecule.
        # If it fails, the embedded geometry is still used.
        try:
            AllChem.MMFFOptimizeMolecule(mol, maxIters=1000)
        except Exception:
            pass

        molecular_volume = AllChem.ComputeMolVolume(mol) * 6.022e-1

        log_ki = 0.0174 * molecular_volume - 7.05

        return log_ki

    except Exception:
        return np.nan
