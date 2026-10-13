"""Representative hits (Plotting.ipynb, cell 7)."""


def run(*, OUTPUT_DIR, environment_all_df, settings=None):
    settings = {} if settings is None else dict(settings)
    import os
    import numpy as np
    import pandas as pd
    from IPython.display import display
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Draw
    from rdkit.Chem.Draw import rdMolDraw2D

    RDLogger.DisableLog("rdApp.*")
    BDE_CUTOFF = settings.get("BDE_CUTOFF", 106.5)
    LOG_KI_CUTOFF = settings.get("LOG_KI_CUTOFF", -3.0)
    MIN_TOTAL_NCF = settings.get("MIN_TOTAL_NCF", 4)
    MOLECULES_PER_ROW = settings.get("MOLECULES_PER_ROW", 3)
    SUBIMAGE_SIZE = settings.get("SUBIMAGE_SIZE", (700, 440))
    settings.get("PNG_DPI", 300)
    required_objects = ["environment_all_df", "OUTPUT_DIR"]
    missing_objects = [object_name for object_name in required_objects if False]
    if missing_objects:
        raise NameError(f"Run the Figure 6A cell first. Missing objects: {missing_objects}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    required_columns = [
        "molecule",
        "fragment_c",
        "dft_bde",
        "log_Ki",
        "is_dual_hit",
        "cleavage_f_count",
        "contiguous_pf_neighbor_count",
        "oxygen_within_2",
        "pi_system_1_bond_away",
        "aromatic_atom_within_2",
        "carbonyl_within_2",
    ]
    missing_columns = [
        column for column in required_columns if column not in environment_all_df.columns
    ]
    if missing_columns:
        raise KeyError(f"Figure 6A is missing the following columns: {missing_columns}")
    candidate_df = environment_all_df.copy()
    numeric_columns = ["dft_bde", "log_Ki", "cleavage_f_count", "contiguous_pf_neighbor_count"]
    for column in numeric_columns:
        candidate_df[column] = pd.to_numeric(candidate_df[column], errors="coerce")
    binary_columns = [
        "is_dual_hit",
        "oxygen_within_2",
        "pi_system_1_bond_away",
        "aromatic_atom_within_2",
        "carbonyl_within_2",
    ]
    for column in binary_columns:
        candidate_df[column] = candidate_df[column].fillna(False).astype(bool)
    candidate_df = (
        candidate_df.dropna(
            subset=[
                "molecule",
                "fragment_c",
                "dft_bde",
                "log_Ki",
                "cleavage_f_count",
                "contiguous_pf_neighbor_count",
            ]
        )
        .drop_duplicates(subset="molecule", keep="first")
        .reset_index(drop=True)
    )
    candidate_df["cleavage_f_count"] = candidate_df["cleavage_f_count"].astype(int)
    candidate_df["contiguous_pf_neighbor_count"] = candidate_df[
        "contiguous_pf_neighbor_count"
    ].astype(int)

    def atom_is_perfluorinated_carbon(atom):
        """
        Carbon bonded to at least one fluorine and to no
        H, Cl, Br, or I.
        """
        if atom.GetSymbol() != "C":
            return False
        neighbor_symbols = [neighbor.GetSymbol() for neighbor in atom.GetNeighbors()]
        fluorine_count = neighbor_symbols.count("F")
        has_hydrogen = atom.GetTotalNumHs(includeNeighbors=True) > 0
        has_other_halogen = any((symbol in {"Cl", "Br", "I"} for symbol in neighbor_symbols))
        return fluorine_count >= 1 and (not has_hydrogen) and (not has_other_halogen)

    def count_total_ncf(smiles):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return np.nan
        return int(sum((atom_is_perfluorinated_carbon(atom) for atom in molecule.GetAtoms())))

    def atom_is_in_pi_system(atom):
        if atom.GetIsAromatic():
            return True
        return any(
            (
                bond.GetBondType()
                in {Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC}
                for bond in atom.GetBonds()
            )
        )

    def atom_is_carbonyl_carbon(atom):
        if atom.GetSymbol() != "C":
            return False
        return any(
            (
                bond.GetBondType() == Chem.BondType.DOUBLE
                and bond.GetOtherAtom(atom).GetSymbol() == "O"
                for bond in atom.GetBonds()
            )
        )

    def contiguous_pf_count_from_parent(molecule, cleavage_carbon_index):
        """
        Count the continuously connected perfluorinated-carbon
        environment extending from every carbon neighbor of the
        cleavage carbon.

        The cleavage carbon itself is excluded.
        """
        cleavage_atom = molecule.GetAtomWithIdx(cleavage_carbon_index)
        stack = [
            neighbor.GetIdx()
            for neighbor in cleavage_atom.GetNeighbors()
            if atom_is_perfluorinated_carbon(neighbor)
        ]
        visited = set()
        while stack:
            atom_index = stack.pop()
            if atom_index in visited:
                continue
            atom = molecule.GetAtomWithIdx(atom_index)
            if not atom_is_perfluorinated_carbon(atom):
                continue
            visited.add(atom_index)
            for neighbor in atom.GetNeighbors():
                neighbor_index = neighbor.GetIdx()
                if neighbor_index == cleavage_carbon_index:
                    continue
                if neighbor_index in visited:
                    continue
                if atom_is_perfluorinated_carbon(neighbor):
                    stack.append(neighbor_index)
        return len(visited)

    candidate_df["total_ncf"] = candidate_df["molecule"].map(count_total_ncf)
    candidate_df = candidate_df.dropna(subset=["total_ncf"]).copy()
    candidate_df["total_ncf"] = candidate_df["total_ncf"].astype(int)
    eligible_df = candidate_df.loc[
        candidate_df["is_dual_hit"]
        & (candidate_df["dft_bde"] < BDE_CUTOFF)
        & (candidate_df["log_Ki"] > LOG_KI_CUTOFF)
        & (candidate_df["total_ncf"] > MIN_TOTAL_NCF)
    ].copy()
    if eligible_df.empty:
        raise ValueError("No dual-objective hits satisfy nCF > 4.")
    print(f"{len(eligible_df):,} dual-objective hits satisfy nCF > {MIN_TOTAL_NCF}.")
    eligible_cfx_counts = eligible_df["cleavage_f_count"].value_counts().sort_index()
    print("\nEligible cleavage-carbon states:")
    for fluorine_count, count in eligible_cfx_counts.items():
        print(f"  CF{int(fluorine_count)}: {int(count)} molecule(s)")
    has_eligible_cf3 = bool((eligible_df["cleavage_f_count"] == 3).any())
    if not has_eligible_cf3:
        print(
            "\nNo CF3-cleavage structure satisfies both the dual-objective-hit criteria and nCF > 4. Figure 6C will therefore not display an artificial CF3 representative."
        )
    bde_scale = float(eligible_df["dft_bde"].std(ddof=0))
    logki_scale = float(eligible_df["log_Ki"].std(ddof=0))
    if not np.isfinite(bde_scale) or bde_scale == 0:
        bde_scale = 1.0
    if not np.isfinite(logki_scale) or logki_scale == 0:
        logki_scale = 1.0
    eligible_df["bde_margin_scaled"] = (BDE_CUTOFF - eligible_df["dft_bde"]) / bde_scale
    eligible_df["logki_margin_scaled"] = (eligible_df["log_Ki"] - LOG_KI_CUTOFF) / logki_scale
    eligible_df["balanced_score"] = np.minimum(
        eligible_df["bde_margin_scaled"], eligible_df["logki_margin_scaled"]
    )
    used_molecules = set()
    selected_records = []

    def select_unique_candidate(
        panel, selection_role, preferred_masks, sort_columns=None, ascending=None
    ):
        if sort_columns is None:
            sort_columns = ["balanced_score", "log_Ki", "dft_bde"]
        if ascending is None:
            ascending = [False, False, True]
        unused_mask = ~eligible_df["molecule"].isin(used_molecules)
        for preference_level, mask_function in enumerate(preferred_masks, start=1):
            role_mask = mask_function(eligible_df)
            role_mask = pd.Series(role_mask, index=eligible_df.index).astype(bool)
            pool = eligible_df.loc[unused_mask & role_mask].copy()
            if pool.empty:
                continue
            pool = pool.sort_values(sort_columns, ascending=ascending, kind="stable")
            selected = pool.iloc[0].copy()
            selected["panel"] = panel
            selected["selection_role"] = selection_role
            selected["preference_level"] = preference_level
            selected_records.append(selected)
            used_molecules.add(selected["molecule"])
            return
        raise ValueError(
            f"Could not select a unique eligible structure for panel {panel}: {selection_role}."
        )

    select_unique_candidate(
        panel="A",
        selection_role="π proximity",
        preferred_masks=[
            lambda df: (
                (df["cleavage_f_count"] == 2)
                & df["pi_system_1_bond_away"]
                & ~df["oxygen_within_2"]
                & ~df["carbonyl_within_2"]
            ),
            lambda df: (
                df["pi_system_1_bond_away"] & ~df["oxygen_within_2"] & ~df["carbonyl_within_2"]
            ),
            lambda df: (df["cleavage_f_count"] == 2) & df["pi_system_1_bond_away"],
            lambda df: df["pi_system_1_bond_away"],
        ],
    )
    select_unique_candidate(
        panel="B",
        selection_role="O proximity",
        preferred_masks=[
            lambda df: (
                (df["cleavage_f_count"] == 2)
                & df["oxygen_within_2"]
                & ~df["pi_system_1_bond_away"]
                & ~df["carbonyl_within_2"]
            ),
            lambda df: (
                df["oxygen_within_2"] & ~df["pi_system_1_bond_away"] & ~df["carbonyl_within_2"]
            ),
            lambda df: (
                (df["cleavage_f_count"] == 2) & df["oxygen_within_2"] & ~df["pi_system_1_bond_away"]
            ),
            lambda df: df["oxygen_within_2"] & ~df["pi_system_1_bond_away"],
            lambda df: df["oxygen_within_2"],
        ],
    )
    select_unique_candidate(
        panel="C",
        selection_role="Combined π and O proximity",
        preferred_masks=[
            lambda df: (
                (df["cleavage_f_count"] == 2) & df["pi_system_1_bond_away"] & df["oxygen_within_2"]
            ),
            lambda df: df["pi_system_1_bond_away"] & df["oxygen_within_2"],
        ],
    )
    select_unique_candidate(
        panel="F",
        selection_role="Carbonyl proximity",
        preferred_masks=[
            lambda df: (df["cleavage_f_count"] == 2) & df["carbonyl_within_2"],
            lambda df: df["carbonyl_within_2"],
        ],
    )
    select_unique_candidate(
        panel="E",
        selection_role="Extended contiguous PF-C environment",
        preferred_masks=[lambda df: df["contiguous_pf_neighbor_count"] > 0],
        sort_columns=["contiguous_pf_neighbor_count", "balanced_score", "log_Ki"],
        ascending=[False, False, False],
    )
    select_unique_candidate(
        panel="D",
        selection_role="Lowest-BDE eligible hit",
        preferred_masks=[lambda df: np.ones(len(df), dtype=bool)],
        sort_columns=["dft_bde", "log_Ki", "balanced_score"],
        ascending=[True, False, False],
    )
    representative_hits_df = pd.DataFrame(selected_records)
    representative_hits_df = representative_hits_df.sort_values("panel").reset_index(drop=True)

    def canonical_radical_smiles(molecule):
        molecule_copy = Chem.Mol(molecule)
        for atom in molecule_copy.GetAtoms():
            atom.SetAtomMapNum(0)
        return Chem.MolToSmiles(molecule_copy, canonical=True, isomericSmiles=False)

    def generate_radical_after_cf_cleavage(parent_molecule, carbon_index, fluorine_index):
        editable = Chem.RWMol(parent_molecule)
        editable.RemoveAtom(fluorine_index)
        adjusted_carbon_index = carbon_index - 1 if fluorine_index < carbon_index else carbon_index
        radical_atom = editable.GetAtomWithIdx(adjusted_carbon_index)
        radical_atom.SetNoImplicit(True)
        radical_atom.SetNumRadicalElectrons(1)
        radical_molecule = editable.GetMol()
        try:
            Chem.SanitizeMol(radical_molecule)
        except Exception:
            return None
        return radical_molecule

    def get_parent_cf_bonds(parent_molecule):
        candidates = []
        for bond in parent_molecule.GetBonds():
            atom_1 = bond.GetBeginAtom()
            atom_2 = bond.GetEndAtom()
            symbols = {atom_1.GetSymbol(), atom_2.GetSymbol()}
            if symbols != {"C", "F"}:
                continue
            if atom_1.GetSymbol() == "C":
                carbon_index = atom_1.GetIdx()
                fluorine_index = atom_2.GetIdx()
            else:
                carbon_index = atom_2.GetIdx()
                fluorine_index = atom_1.GetIdx()
            candidates.append(
                {
                    "carbon_index": carbon_index,
                    "fluorine_index": fluorine_index,
                    "bond_index": bond.GetIdx(),
                }
            )
        return candidates

    def local_candidate_features(molecule, carbon_index):
        distance_matrix = Chem.GetDistanceMatrix(molecule)
        carbon_atom = molecule.GetAtomWithIdx(carbon_index)
        cleavage_f_count = sum(
            (neighbor.GetSymbol() == "F" for neighbor in carbon_atom.GetNeighbors())
        )
        oxygen_within_2 = any(
            (
                atom.GetIdx() != carbon_index
                and atom.GetSymbol() == "O"
                and (distance_matrix[carbon_index, atom.GetIdx()] <= 2)
                for atom in molecule.GetAtoms()
            )
        )
        pi_system_1_bond_away = any(
            (
                atom_is_in_pi_system(neighbor)
                for neighbor in carbon_atom.GetNeighbors()
                if neighbor.GetSymbol() != "F"
            )
        )
        aromatic_atom_within_2 = any(
            (
                atom.GetIdx() != carbon_index
                and atom.GetIsAromatic()
                and (distance_matrix[carbon_index, atom.GetIdx()] <= 2)
                for atom in molecule.GetAtoms()
            )
        )
        carbonyl_within_2 = any(
            (
                atom.GetIdx() != carbon_index
                and atom_is_carbonyl_carbon(atom)
                and (distance_matrix[carbon_index, atom.GetIdx()] <= 2)
                for atom in molecule.GetAtoms()
            )
        )
        contiguous_count = contiguous_pf_count_from_parent(molecule, carbon_index)
        return {
            "cleavage_f_count": int(cleavage_f_count),
            "contiguous_pf_neighbor_count": int(contiguous_count),
            "oxygen_within_2": bool(oxygen_within_2),
            "pi_system_1_bond_away": bool(pi_system_1_bond_away),
            "aromatic_atom_within_2": bool(aromatic_atom_within_2),
            "carbonyl_within_2": bool(carbonyl_within_2),
        }

    def candidate_mismatch_score(candidate_features, row):
        score = 0
        score += (candidate_features["cleavage_f_count"] != int(row["cleavage_f_count"])) * 100
        score += (
            abs(
                candidate_features["contiguous_pf_neighbor_count"]
                - int(row["contiguous_pf_neighbor_count"])
            )
            * 10
        )
        for feature in [
            "oxygen_within_2",
            "pi_system_1_bond_away",
            "aromatic_atom_within_2",
            "carbonyl_within_2",
        ]:
            score += candidate_features[feature] != bool(row[feature])
        return float(score)

    def locate_cleavage_bond(row):
        parent_molecule = Chem.MolFromSmiles(row["molecule"])
        radical_fragment = Chem.MolFromSmiles(row["fragment_c"])
        if parent_molecule is None:
            raise ValueError(f"Could not parse parent molecule: {row['molecule']}")
        if radical_fragment is None:
            raise ValueError(f"Could not parse radical fragment: {row['fragment_c']}")
        target_key = canonical_radical_smiles(radical_fragment)
        candidates = get_parent_cf_bonds(parent_molecule)
        if not candidates:
            raise ValueError(f"No C-F bonds were found in parent molecule: {row['molecule']}")
        exact_matches = []
        for candidate in candidates:
            radical_candidate = generate_radical_after_cf_cleavage(
                parent_molecule, candidate["carbon_index"], candidate["fluorine_index"]
            )
            if radical_candidate is None:
                continue
            candidate_key = canonical_radical_smiles(radical_candidate)
            if candidate_key == target_key:
                exact_matches.append(candidate)
        if exact_matches:
            candidates = exact_matches
        for candidate in candidates:
            candidate["mismatch_score"] = candidate_mismatch_score(
                local_candidate_features(parent_molecule, candidate["carbon_index"]), row
            )
        minimum_score = min((candidate["mismatch_score"] for candidate in candidates))
        best_candidates = [
            candidate for candidate in candidates if candidate["mismatch_score"] == minimum_score
        ]
        canonical_ranks = list(Chem.CanonicalRankAtoms(parent_molecule, breakTies=True))
        best_candidates = sorted(
            best_candidates,
            key=lambda candidate: (
                canonical_ranks[candidate["carbon_index"]],
                canonical_ranks[candidate["fluorine_index"]],
            ),
        )
        selected_candidate = best_candidates[0]
        return (
            parent_molecule,
            selected_candidate["carbon_index"],
            selected_candidate["fluorine_index"],
            selected_candidate["bond_index"],
            minimum_score,
        )

    molecules = []
    highlight_atom_lists = []
    highlight_bond_lists = []
    cleavage_match_scores = []
    for _, row in representative_hits_df.iterrows():
        molecule, carbon_index, fluorine_index, bond_index, mismatch_score = locate_cleavage_bond(
            row
        )
        molecules.append(molecule)
        highlight_atom_lists.append([carbon_index, fluorine_index])
        highlight_bond_lists.append([bond_index])
        cleavage_match_scores.append(mismatch_score)
    representative_hits_df["cleavage_match_mismatch_score"] = cleavage_match_scores
    drawing_options = rdMolDraw2D.MolDrawOptions()
    drawing_options.padding = 0.06
    drawing_options.bondLineWidth = 2.0
    drawing_options.highlightBondWidthMultiplier = 10
    drawing_options.continuousHighlight = True
    drawing_options.circleAtoms = True
    drawing_options.addAtomIndices = False
    drawing_options.addStereoAnnotation = False
    drawing_options.clearBackground = True
    drawing_options.setBackgroundColour((1.0, 1.0, 1.0, 1.0))
    drawing_options.setHighlightColour((0.894, 0.341, 0.337, 0.45))
    blank_legends = ["" for _ in molecules]
    figure_6c_png = Draw.MolsToGridImage(
        molecules,
        molsPerRow=MOLECULES_PER_ROW,
        subImgSize=SUBIMAGE_SIZE,
        legends=blank_legends,
        highlightAtomLists=highlight_atom_lists,
        highlightBondLists=highlight_bond_lists,
        useSVG=False,
        drawOptions=drawing_options,
    )
    figure_6c_png_path = os.path.join(OUTPUT_DIR, "Figure_6C_representative_dual_hits.png")
    Draw.MolsToGridImage(
        molecules,
        molsPerRow=MOLECULES_PER_ROW,
        subImgSize=SUBIMAGE_SIZE,
        legends=blank_legends,
        highlightAtomLists=highlight_atom_lists,
        highlightBondLists=highlight_bond_lists,
        useSVG=True,
        drawOptions=drawing_options,
    )
    figure_6c_svg_path = os.path.join(OUTPUT_DIR, "Figure_6C_representative_dual_hits.svg")
    display(figure_6c_png)
    audit_df = representative_hits_df[
        [
            "panel",
            "selection_role",
            "molecule",
            "fragment_c",
            "total_ncf",
            "cleavage_f_count",
            "contiguous_pf_neighbor_count",
            "oxygen_within_2",
            "pi_system_1_bond_away",
            "aromatic_atom_within_2",
            "carbonyl_within_2",
            "dft_bde",
            "log_Ki",
            "preference_level",
            "cleavage_match_mismatch_score",
        ]
    ].copy()
    audit_df = audit_df.rename(
        columns={
            "total_ncf": "nCF",
            "cleavage_f_count": "CFx",
            "contiguous_pf_neighbor_count": "Contiguous PF-C count",
            "oxygen_within_2": "O",
            "pi_system_1_bond_away": "π",
            "aromatic_atom_within_2": "Ar",
            "carbonyl_within_2": "C=O",
            "dft_bde": "DFT C-F BDE",
            "log_Ki": "Calculated log Ki",
        }
    )
    audit_df["CFx"] = "CF" + audit_df["CFx"].astype(int).astype(str)
    for column in ["O", "π", "Ar", "C=O"]:
        audit_df[column] = np.where(audit_df[column], "Yes", "No")
    audit_df["DFT C-F BDE"] = audit_df["DFT C-F BDE"].round(2)
    audit_df["Calculated log Ki"] = audit_df["Calculated log Ki"].round(2)
    audit_path = os.path.join(OUTPUT_DIR, "Figure_6C_selected_structure_audit.csv")
    audit_df.to_csv(audit_path, index=False)
    display_columns = [
        "panel",
        "selection_role",
        "nCF",
        "CFx",
        "Contiguous PF-C count",
        "O",
        "π",
        "Ar",
        "C=O",
        "DFT C-F BDE",
        "Calculated log Ki",
    ]
    display(audit_df[display_columns].style.hide(axis="index"))
    eligible_audit_path = os.path.join(OUTPUT_DIR, "Figure_6C_all_eligible_nCF_gt_4_hits.csv")
    eligible_df.to_csv(eligible_audit_path, index=False)
    verification_checks = {
        "six_structures_selected": len(representative_hits_df) == 6,
        "all_structures_unique": representative_hits_df["molecule"].nunique() == 6,
        "all_are_dual_hits": bool(representative_hits_df["is_dual_hit"].all()),
        "all_BDE_values_below_cutoff": bool((representative_hits_df["dft_bde"] < BDE_CUTOFF).all()),
        "all_logKi_values_above_cutoff": bool(
            (representative_hits_df["log_Ki"] > LOG_KI_CUTOFF).all()
        ),
        "all_nCF_values_greater_than_4": bool(
            (representative_hits_df["total_ncf"] > MIN_TOTAL_NCF).all()
        ),
        "pi_example_present": bool(representative_hits_df["pi_system_1_bond_away"].any()),
        "oxygen_example_present": bool(representative_hits_df["oxygen_within_2"].any()),
        "carbonyl_example_present": bool(representative_hits_df["carbonyl_within_2"].any()),
        "contiguous_PF_C_present": bool(
            (representative_hits_df["contiguous_pf_neighbor_count"] > 0).all()
        ),
    }
    failed_checks = [check_name for check_name, passed in verification_checks.items() if not passed]
    if failed_checks:
        raise ValueError(f"Figure 6C verification failed: {failed_checks}")
    print("\nFigure 6C verification:")
    for check_name, passed in verification_checks.items():
        print(f"  {check_name}: {passed}")
    print()
    print(
        "CF3 representation: "
        + (
            "available"
            if has_eligible_cf3
            else "not available under the dual-hit and nCF > 4 filter"
        )
    )
    print()
    print(f"Saved PNG:             {figure_6c_png_path}")
    print(f"Saved SVG:             {figure_6c_svg_path}")
    print(f"Saved selected audit:  {audit_path}")
    print(f"Saved candidate audit: {eligible_audit_path}")
    return {
        "representative_hits_df": representative_hits_df,
        "molecules": molecules,
        "highlight_atom_lists": highlight_atom_lists,
        "highlight_bond_lists": highlight_bond_lists,
        "locate_cleavage_bond": locate_cleavage_bond,
    }
