"""CF2/CF3-core bond enumeration and homolytic radical fragments.
"""

from rdkit import Chem


def is_cf2_or_cf3_carbon(mol, c_idx):
    atom = mol.GetAtomWithIdx(c_idx)
    if atom.GetAtomicNum() != 6:
        return False
    neighbors = atom.GetNeighbors()
    f_count = sum(1 for n in neighbors if n.GetAtomicNum() == 9)
    bad_count = (
        atom.GetTotalNumHs()
        + sum(1 for n in neighbors if n.GetAtomicNum() in (17, 35, 53))  # Cl, Br, I
    )
    return bad_count == 0 and f_count >= 2


def is_pfas_molecule(mol):
    """
    Molecule-level PFAS gate (OECD definition):
    A molecule is PFAS if it contains at least one CF2 or CF3 carbon.

    This is evaluated once per molecule and controls dataset entry.
    It is kept strictly separate from the bond-level CF2/CF3 filter below.
    """
    return any(
        is_cf2_or_cf3_carbon(mol, atom.GetIdx())
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() == 6
    )


def mol_to_canonical_smiles(mol):
    return Chem.MolToSmiles(mol, canonical=True)


def homolytic_cf_cleavage(smiles, bond_idx):
    """
    Performs a homolytic cleavage of the C-F bond at bond_idx and returns
    the two radical fragments as canonical SMILES.

    Atom map numbers are used internally to track which fragment contains
    the carbon vs fluorine radical center, then stripped from the output.

    Returns None if the bond is not a C-F bond or if fragmentation fails.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    bond = mol.GetBondWithIdx(bond_idx)
    a1_idx = bond.GetBeginAtomIdx()
    a2_idx = bond.GetEndAtomIdx()

    z1 = mol.GetAtomWithIdx(a1_idx).GetAtomicNum()
    z2 = mol.GetAtomWithIdx(a2_idx).GetAtomicNum()

    if z1 == 6 and z2 == 9:
        c_atom_idx, f_atom_idx = a1_idx, a2_idx
    elif z1 == 9 and z2 == 6:
        c_atom_idx, f_atom_idx = a2_idx, a1_idx
    else:
        return None  # Not a C-F bond

    rw = Chem.RWMol(mol)

    # Tag every atom with a map number so we can track fragments after cleavage
    for atom in rw.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)

    rw.RemoveBond(c_atom_idx, f_atom_idx)

    c_atom = rw.GetAtomWithIdx(c_atom_idx)
    f_atom = rw.GetAtomWithIdx(f_atom_idx)

    # Place one radical electron on each cleavage site (homolytic)
    c_atom.SetNumRadicalElectrons(1)
    f_atom.SetNumRadicalElectrons(1)

    # Prevent RDKit from adding implicit H to the radical centers
    c_atom.SetNoImplicit(True)
    f_atom.SetNoImplicit(True)

    frag_mol = rw.GetMol()

    try:
        frag_mol.UpdatePropertyCache(strict=False)
    except Exception:
        pass

    try:
        frags = Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=True)
    except Exception:
        try:
            frags = Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=False)
        except Exception:
            return None

    if len(frags) != 2:
        return None

    c_mapnum = c_atom_idx + 1
    f_mapnum = f_atom_idx + 1

    frag_c = frag_f = None
    for frag in frags:
        atom_mapnums = {atom.GetAtomMapNum() for atom in frag.GetAtoms()}
        if c_mapnum in atom_mapnums:
            frag_c = frag
        if f_mapnum in atom_mapnums:
            frag_f = frag

    if frag_c is None or frag_f is None:
        return None

    # Strip atom map numbers from output — they are internal bookkeeping only
    for frag in (frag_c, frag_f):
        for atom in frag.GetAtoms():
            atom.SetAtomMapNum(0)

    return {
        "fragment_c": mol_to_canonical_smiles(frag_c),  # carbon-radical fragment
        "fragment_f": mol_to_canonical_smiles(frag_f),  # fluorine radical ([F·])
        "bond_idx": bond_idx,
        "c_atom_idx": c_atom_idx,
        "f_atom_idx": f_atom_idx,
    }


def enumerate_cf_bonds(smiles):
    """
    For a given SMILES:

    1. Molecule-level gate: reject non-PFAS molecules (no CF2/CF3 group).
       This implements the OECD PFAS definition and controls dataset entry.

    2. Bond-level filter: restrict cleavage to C-F bonds on CF2/CF3 carbons.
       Scientific rationale: CHF carbons are already partially non-persistent
       at that site — they are not representative of the perfluorinated core.
       The scientifically meaningful target for degradable PFAS design is a
       low BDE *within* the persistent CF2/CF3 core itself, not an incidental
       CHF bond that bypasses the core persistence question entirely.

    Returns a list of dicts, one per cleavable CF2/CF3 C-F bond.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []

    # --- Gate 1: molecule must qualify as PFAS ---
    if not is_pfas_molecule(mol):
        return []

    cf_bonds = []
    for bond in mol.GetBonds():
        a1 = bond.GetBeginAtom()
        a2 = bond.GetEndAtom()

        # Must be a C-F bond
        is_cf = (a1.GetAtomicNum() == 6 and a2.GetAtomicNum() == 9) or (
            a1.GetAtomicNum() == 9 and a2.GetAtomicNum() == 6
        )
        if not is_cf:
            continue

        c_idx = a1.GetIdx() if a1.GetAtomicNum() == 6 else a2.GetIdx()

        # --- Gate 2: carbon must be CF2 or CF3, not CHF or CF(X) ---
        # Uses explicit F-neighbor counting, NOT just GetTotalNumHs() == 0,
        # which would incorrectly pass CF(Cl), CF(OR), or any no-H quaternary carbon.
        if not is_cf2_or_cf3_carbon(mol, c_idx):
            continue

        frag_info = homolytic_cf_cleavage(smiles, bond.GetIdx())
        if frag_info is None:
            continue

        cf_bonds.append(
            {
                "molecule": smiles,
                "fragment_c": frag_info["fragment_c"],
                "fragment_f": frag_info["fragment_f"],
                "bond_idx": frag_info["bond_idx"],
                "c_atom_idx": frag_info["c_atom_idx"],
                "f_atom_idx": frag_info["f_atom_idx"],
            }
        )

    return cf_bonds


def dedup_by_fragment_pair(df):
    """
    Removes duplicate bond records that produce identical fragment pairs,
    regardless of which fragment is labeled C vs F (order-invariant).

    Two bonds are considered duplicates if they yield the same unordered
    {fragment_c, fragment_f} set — i.e. the same homolytic cleavage products.
    """
    df = df.copy()
    df["_dedup_key"] = df.apply(
        lambda row: frozenset([row["fragment_c"], row["fragment_f"]]), axis=1
    )
    return df.drop_duplicates(subset="_dedup_key").drop(columns="_dedup_key").reset_index(drop=True)
