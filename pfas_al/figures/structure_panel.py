"""Structure panel (Plotting.ipynb, cell 8)."""


def run(
    *,
    OUTPUT_DIR,
    highlight_atom_lists,
    highlight_bond_lists,
    molecules,
    representative_hits_df,
    settings=None,
):
    settings = {} if settings is None else dict(settings)
    import os
    from io import BytesIO
    import pandas as pd
    from PIL import Image
    from IPython.display import display
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    RDLogger.DisableLog("rdApp.*")
    INDIVIDUAL_WIDTH = settings.get("INDIVIDUAL_WIDTH", 1600)
    INDIVIDUAL_HEIGHT = settings.get("INDIVIDUAL_HEIGHT", 950)
    PANEL_COLUMNS = settings.get("PANEL_COLUMNS", 3)
    PANEL_ROWS = settings.get("PANEL_ROWS", 2)
    PNG_DPI = settings.get("PNG_DPI", 600)
    CLEAVAGE_HIGHLIGHT_COLOR = settings.get("CLEAVAGE_HIGHLIGHT_COLOR", (0.894, 0.341, 0.337, 0.42))
    required_objects = [
        "representative_hits_df",
        "molecules",
        "highlight_atom_lists",
        "highlight_bond_lists",
        "OUTPUT_DIR",
    ]
    missing_objects = [object_name for object_name in required_objects if False]
    if missing_objects:
        raise NameError(
            f"Run the complete Figure 6C selection cell first. Missing objects: {missing_objects}"
        )
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    representative_hits_df = representative_hits_df.sort_values("panel").reset_index(drop=True)
    if len(representative_hits_df) != 6:
        raise ValueError(
            f"Figure 6C requires exactly six selected structures. Found {len(representative_hits_df)}."
        )
    if len(molecules) != 6:
        raise ValueError("The molecule list must contain exactly six structures.")
    if len(highlight_atom_lists) != 6:
        raise ValueError("The highlight-atom list must contain six entries.")
    if len(highlight_bond_lists) != 6:
        raise ValueError("The highlight-bond list must contain six entries.")
    rdDepictor.SetPreferCoordGen(True)
    prepared_molecules = []
    for molecule in molecules:
        molecule_copy = Chem.Mol(molecule)
        molecule_copy.RemoveAllConformers()
        rdDepictor.Compute2DCoords(molecule_copy, canonOrient=True, clearConfs=True)
        molecule_copy = rdMolDraw2D.PrepareMolForDrawing(
            molecule_copy, kekulize=True, addChiralHs=False, wedgeBonds=True
        )
        prepared_molecules.append(molecule_copy)

    def configure_drawer(drawer):
        options = drawer.drawOptions()
        options.clearBackground = False
        options.padding = 0.055
        options.bondLineWidth = 3.0
        options.minFontSize = 22
        options.maxFontSize = 38
        options.baseFontSize = 0.72
        options.highlightBondWidthMultiplier = 10
        options.highlightRadius = 0.22
        options.continuousHighlight = True
        options.circleAtoms = True
        options.addAtomIndices = False
        options.addBondIndices = False
        options.addStereoAnnotation = False
        options.setHighlightColour(CLEAVAGE_HIGHLIGHT_COLOR)

    def draw_transparent_png(molecule, highlight_atoms, highlight_bonds):
        drawer = rdMolDraw2D.MolDraw2DCairo(INDIVIDUAL_WIDTH, INDIVIDUAL_HEIGHT)
        configure_drawer(drawer)
        atom_color_dictionary = {
            atom_index: CLEAVAGE_HIGHLIGHT_COLOR for atom_index in highlight_atoms
        }
        bond_color_dictionary = {
            bond_index: CLEAVAGE_HIGHLIGHT_COLOR for bond_index in highlight_bonds
        }
        atom_radius_dictionary = {atom_index: 0.22 for atom_index in highlight_atoms}
        drawer.DrawMolecule(
            molecule,
            highlightAtoms=list(highlight_atoms),
            highlightBonds=list(highlight_bonds),
            highlightAtomColors=atom_color_dictionary,
            highlightBondColors=bond_color_dictionary,
            highlightAtomRadii=atom_radius_dictionary,
        )
        drawer.FinishDrawing()
        image = Image.open(BytesIO(drawer.GetDrawingText())).convert("RGBA")
        return image

    def draw_transparent_svg(molecule, highlight_atoms, highlight_bonds):
        drawer = rdMolDraw2D.MolDraw2DSVG(INDIVIDUAL_WIDTH, INDIVIDUAL_HEIGHT)
        configure_drawer(drawer)
        atom_color_dictionary = {
            atom_index: CLEAVAGE_HIGHLIGHT_COLOR for atom_index in highlight_atoms
        }
        bond_color_dictionary = {
            bond_index: CLEAVAGE_HIGHLIGHT_COLOR for bond_index in highlight_bonds
        }
        atom_radius_dictionary = {atom_index: 0.22 for atom_index in highlight_atoms}
        drawer.DrawMolecule(
            molecule,
            highlightAtoms=list(highlight_atoms),
            highlightBonds=list(highlight_bonds),
            highlightAtomColors=atom_color_dictionary,
            highlightBondColors=bond_color_dictionary,
            highlightAtomRadii=atom_radius_dictionary,
        )
        drawer.FinishDrawing()
        return drawer.GetDrawingText()

    individual_images = []
    individual_svg_strings = []
    for structure_index, row in representative_hits_df.iterrows():
        panel = str(row["panel"])
        molecule = prepared_molecules[structure_index]
        highlight_atoms = highlight_atom_lists[structure_index]
        highlight_bonds = highlight_bond_lists[structure_index]
        png_image = draw_transparent_png(molecule, highlight_atoms, highlight_bonds)
        svg_string = draw_transparent_svg(molecule, highlight_atoms, highlight_bonds)
        individual_images.append(png_image)
        individual_svg_strings.append(svg_string)
        individual_png_path = os.path.join(
            OUTPUT_DIR, f"Figure_6C_{panel}_structure_transparent.png"
        )
        individual_svg_path = os.path.join(
            OUTPUT_DIR, f"Figure_6C_{panel}_structure_transparent.svg"
        )
        png_image.save(individual_png_path, dpi=(PNG_DPI, PNG_DPI))
        with open(individual_svg_path, "w", encoding="utf-8") as svg_file:
            svg_file.write(svg_string)
    panel_width = PANEL_COLUMNS * INDIVIDUAL_WIDTH
    panel_height = PANEL_ROWS * INDIVIDUAL_HEIGHT
    panel_image = Image.new(mode="RGBA", size=(panel_width, panel_height), color=(255, 255, 255, 0))
    for structure_index, image in enumerate(individual_images):
        row_index = structure_index // PANEL_COLUMNS
        column_index = structure_index % PANEL_COLUMNS
        x_position = column_index * INDIVIDUAL_WIDTH
        y_position = row_index * INDIVIDUAL_HEIGHT
        panel_image.alpha_composite(image, dest=(x_position, y_position))
    panel_png_path = os.path.join(OUTPUT_DIR, "Figure_6C_structures_transparent.png")
    panel_image.save(panel_png_path, dpi=(PNG_DPI, PNG_DPI))
    svg_panel_width = PANEL_COLUMNS * INDIVIDUAL_WIDTH
    svg_panel_height = PANEL_ROWS * INDIVIDUAL_HEIGHT
    svg_components = []
    for structure_index, svg_string in enumerate(individual_svg_strings):
        row_index = structure_index // PANEL_COLUMNS
        column_index = structure_index % PANEL_COLUMNS
        x_position = column_index * INDIVIDUAL_WIDTH
        y_position = row_index * INDIVIDUAL_HEIGHT
        svg_body_start = svg_string.find(">") + 1
        svg_body_end = svg_string.rfind("</svg>")
        svg_body = svg_string[svg_body_start:svg_body_end]
        svg_components.append(f'<g transform="translate({x_position},{y_position})">{svg_body}</g>')
    panel_svg = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="{svg_panel_width}px" height="{svg_panel_height}px" viewBox="0 0 {svg_panel_width} {svg_panel_height}">\n'
        + "\n".join(svg_components)
        + "\n</svg>"
    )
    panel_svg_path = os.path.join(OUTPUT_DIR, "Figure_6C_structures_transparent.svg")
    with open(panel_svg_path, "w", encoding="utf-8") as svg_file:
        svg_file.write(panel_svg)
    display(panel_image)

    def yes_or_no(value):
        return "present" if bool(value) else "absent"

    def format_feature_summary(row):
        cleavage_state = f"CF{int(row['cleavage_f_count'])}"
        contiguous_count = int(row["contiguous_pf_neighbor_count"])
        total_ncf = int(row["total_ncf"])
        binary_features_present = []
        if bool(row["oxygen_within_2"]):
            binary_features_present.append("O")
        if bool(row["pi_system_1_bond_away"]):
            binary_features_present.append("π")
        if bool(row["aromatic_atom_within_2"]):
            binary_features_present.append("Ar")
        if bool(row["carbonyl_within_2"]):
            binary_features_present.append("C=O")
        if binary_features_present:
            local_features = ", ".join(binary_features_present)
        else:
            local_features = "none of O, π, Ar, or C=O"
        return f"{cleavage_state} cleavage; contiguous PF-C count = {contiguous_count}; nCF = {total_ncf}; local features = {local_features}"

    printed_records = []
    print()
    print("=" * 78)
    print("FIGURE 6C STRUCTURE DETAILS")
    print("=" * 78)
    for _, row in representative_hits_df.iterrows():
        molecule = Chem.MolFromSmiles(row["molecule"])
        canonical_smiles = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        panel = str(row["panel"])
        selection_role = str(row["selection_role"])
        bde_value = float(row["dft_bde"])
        logki_value = float(row["log_Ki"])
        feature_summary = format_feature_summary(row)
        print()
        print(f"6C-{panel}")
        print(f"Representative quality: {selection_role}")
        print(f"SMILES: {canonical_smiles}")
        print(f"DFT C-F BDE: {bde_value:.2f} kcal mol⁻¹")
        print(f"Calculated log Ki: {logki_value:.2f}")
        print(f"Figure 6 features: {feature_summary}")
        print("-" * 78)
        printed_records.append(
            {
                "panel": panel,
                "selection_role": selection_role,
                "canonical_SMILES": canonical_smiles,
                "DFT_C_F_BDE_kcal_mol": bde_value,
                "calculated_log_Ki": logki_value,
                "CFx": f"CF{int(row['cleavage_f_count'])}",
                "contiguous_PF_C_count": int(row["contiguous_pf_neighbor_count"]),
                "nCF": int(row["total_ncf"]),
                "O": yes_or_no(row["oxygen_within_2"]),
                "pi": yes_or_no(row["pi_system_1_bond_away"]),
                "Ar": yes_or_no(row["aromatic_atom_within_2"]),
                "C=O": yes_or_no(row["carbonyl_within_2"]),
            }
        )
    structure_details_df = pd.DataFrame(printed_records)
    structure_details_csv_path = os.path.join(OUTPUT_DIR, "Figure_6C_structure_details.csv")
    structure_details_df.to_csv(structure_details_csv_path, index=False)
    structure_details_txt_path = os.path.join(OUTPUT_DIR, "Figure_6C_structure_details.txt")
    with open(structure_details_txt_path, "w", encoding="utf-8") as text_file:
        for record in printed_records:
            text_file.write(f"6C-{record['panel']}\n")
            text_file.write(f"Representative quality: {record['selection_role']}\n")
            text_file.write(f"SMILES: {record['canonical_SMILES']}\n")
            text_file.write(f"DFT C-F BDE: {record['DFT_C_F_BDE_kcal_mol']:.2f} kcal mol-1\n")
            text_file.write(f"Calculated log Ki: {record['calculated_log_Ki']:.2f}\n")
            text_file.write(
                f"Features: {record['CFx']}; contiguous PF-C count = {record['contiguous_PF_C_count']}; nCF = {record['nCF']}; O = {record['O']}; pi = {record['pi']}; Ar = {record['Ar']}; C=O = {record['C=O']}\n"
            )
            text_file.write("\n")
    alpha_channel = panel_image.getchannel("A")
    has_transparency = alpha_channel.getextrema()[0] < 255
    print()
    print("=" * 78)
    print(f"Transparent background verified: {has_transparency}")
    print(f"Transparent PNG: {panel_png_path}")
    print(f"Transparent SVG: {panel_svg_path}")
    print(f"Structure details CSV: {structure_details_csv_path}")
    print(f"Structure details TXT: {structure_details_txt_path}")
    print("=" * 78)
    return {}
