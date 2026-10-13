"""Surfactant screen (Active_learning_after_1_cycles_(LCB)_for_PFAS_substitution.ipynb, cells 44, 45)."""


def run(*, pubchem_df, selected_df, settings=None):
    settings = {} if settings is None else dict(settings)
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from tqdm.auto import tqdm

    tqdm.pandas()

    def featurize(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        atoms = mol.GetAtoms()
        nF = sum((a.GetAtomicNum() == 9 for a in atoms))
        nHeavy = mol.GetNumHeavyAtoms()
        cf = {
            a.GetIdx()
            for a in atoms
            if a.GetAtomicNum() == 6
            and (not a.GetIsAromatic())
            and (a.GetTotalNumHs() == 0)
            and (sum((n.GetAtomicNum() == 9 for n in a.GetNeighbors())) >= 2)
        }
        bridging_O = set()
        for a in atoms:
            if a.GetAtomicNum() == 8 and a.GetTotalNumHs() == 0:
                cnbrs = [n.GetIdx() for n in a.GetNeighbors() if n.GetIdx() in cf]
                if len(cnbrs) >= 1:
                    bridging_O.add(a.GetIdx())
        tail_nodes = cf | bridging_O
        seen, runs = (set(), [])
        for start in tail_nodes:
            if start in seen:
                continue
            stack, comp_cf = ([start], 0)
            while stack:
                c = stack.pop()
                if c in seen:
                    continue
                seen.add(c)
                if c in cf:
                    comp_cf += 1
                for n in mol.GetAtomWithIdx(c).GetNeighbors():
                    if n.GetIdx() in tail_nodes and n.GetIdx() not in seen:
                        stack.append(n.GetIdx())
            runs.append(comp_cf)
        longest_perfluoro = max(runs) if runs else 0
        n_perfluoro_chains = sum((1 for r in runs if r >= 3))
        n_tail_cf = sum(runs)
        n_alkyl = sum(
            (
                1
                for a in atoms
                if a.GetAtomicNum() == 6
                and (not a.GetIsAromatic())
                and (sum((n.GetAtomicNum() == 9 for n in a.GetNeighbors())) == 0)
            )
        )
        N_eff = 1.5 * n_tail_cf + n_alkyl
        return {
            "MolWt": Descriptors.MolWt(mol),
            "MolLogP": Descriptors.MolLogP(mol),
            "TPSA": Descriptors.TPSA(mol),
            "nF": nF,
            "fracF": nF / max(nHeavy, 1),
            "nRotB": Descriptors.NumRotatableBonds(mol),
            "nHBD": rdMolDescriptors.CalcNumHBD(mol),
            "nHBA": rdMolDescriptors.CalcNumHBA(mol),
            "longest_perfluoro": longest_perfluoro,
            "n_perfluoro_chains": n_perfluoro_chains,
            "N_eff": N_eff,
        }

    _HEADS = settings.get(
        "_HEADS",
        {
            k: Chem.MolFromSmarts(v)
            for k, v in {
                "sulfonate": "[SX4](=O)(=O)[O-,OX2H]",
                "sulfate": "[OX2][SX4](=O)(=O)[O-,OX2H]",
                "carboxylate": "[CX3](=O)[O-,OX2H]",
                "phosphate": "[PX4](=O)([OX1-,OX2H])[OX1-,OX2H]",
                "phosphonate": "[PX4](=O)([CX4])[OX1-,OX2H]",
                "ammonium": "[NX4+]",
                "sulfobetaine": "[N+].[SX4](=O)(=O)[O-]",
                "carboxybetaine": "[N+].[CX3](=O)[O-]",
                "amineoxide": "[NX3,NX4][OX1-,OX1]",
                "peg": "[OX2][CX4][CX4][OX2][CX4][CX4][OX2]",
            }.items()
        },
    )

    def has_head(smiles):
        mol = Chem.MolFromSmiles(smiles)
        return bool(mol) and any((mol.HasSubstructMatch(p) for p in _HEADS.values()))

    feats = pubchem_df["SMILES"].progress_apply(featurize)
    valid = feats.notna()
    pubchem_df = pubchem_df.join(pd.DataFrame(feats[valid].tolist(), index=pubchem_df.index[valid]))
    pubchem_df.loc[valid, "has_head"] = pubchem_df.loc[valid, "SMILES"][valid].progress_apply(
        has_head
    )
    pubchem_df["is_surfactant"] = (pubchem_df["longest_perfluoro"] >= 4) & (
        pubchem_df["has_head"] == True
    )
    screened = (
        pubchem_df[pubchem_df["is_surfactant"]]
        .sort_values("N_eff", ascending=False)
        .reset_index(drop=True)
    )
    print(f"Parsed: {valid.sum():,}  |  Surfactant candidates: {len(screened):,}")
    screened.to_csv("pfas_surfactant_screened.csv", index=False)
    screened.head(20)
    import pandas as pd
    from rdkit import Chem
    from tqdm.auto import tqdm

    tqdm.pandas()
    feats = selected_df["molecule"].progress_apply(featurize)
    selected_df = selected_df.join(pd.DataFrame(feats.tolist(), index=selected_df.index))
    selected_df["has_head"] = selected_df["molecule"].progress_apply(has_head)
    selected_df["is_surfactant"] = (selected_df["longest_perfluoro"] >= 4) & selected_df["has_head"]
    ranked = selected_df.sort_values(
        ["is_surfactant", "N_eff"], ascending=[False, False]
    ).reset_index(drop=True)
    print(
        ranked[
            ["molecule", "is_surfactant", "longest_perfluoro", "N_eff", "min_bde_mean"]
        ].to_string()
    )
    ranked.to_csv("AL_candidates_ranked_by_surfactant.csv", index=False)
    return {"screened": screened, "ranked": ranked}
