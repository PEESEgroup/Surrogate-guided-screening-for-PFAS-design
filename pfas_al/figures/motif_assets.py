"""Motif assets (Plotting.ipynb, cell 12)."""


def run(*, settings=None):
    settings = {} if settings is None else dict(settings)
    import csv
    import io
    import zipfile
    from PIL import Image
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D
    from pfas_al.paths import ProjectPaths

    paths = settings.get("paths", ProjectPaths())
    ASSET_DIR = settings.get(
        "ASSET_DIR", paths.root / "literature" / "figures_v1" / "Figure_5B_motif_assets"
    )
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    WIDTH, HEIGHT = (2400, 1400)
    MOTIFS = settings.get(
        "MOTIFS",
        [
            {
                "key": "carboxyl",
                "label": "Carboxylic acid / carboxylate",
                "smarts": "[CX3](=[OX1])[OX2H1,OX1-]",
                "drawing": "*C(=O)O",
                "definition": "At least one C(=O)OH or C(=O)O- group; esters excluded.",
            },
            {
                "key": "sulfonate",
                "label": "Sulfonic acid / sulfonate",
                "smarts": "[#6][SX4](=[OX1])(=[OX1])[OX2H1,OX1-]",
                "drawing": "*S(=O)(=O)O",
                "definition": "Carbon-bound S(=O)2OH or S(=O)2O-; sulfate esters excluded.",
            },
            {
                "key": "sulfonamide",
                "label": "Sulfonamide",
                "smarts": "[#6][SX4](=[OX1])(=[OX1])[#7]",
                "drawing": "*S(=O)(=O)N*",
                "definition": "Carbon-bound S(=O)2N linkage.",
            },
            {
                "key": "ether",
                "label": "Ether",
                "smarts": "[OD2]([#6;!$(C=O)])[#6;!$(C=O)]",
                "drawing": "*O*",
                "definition": "Divalent oxygen between two carbon atoms; neither carbon is carbonyl carbon. Includes cyclic and aryl ethers.",
            },
            {
                "key": "thioether",
                "label": "Thioether",
                "smarts": "[SX2]([#6;!$(C=O)])[#6;!$(C=O)]",
                "drawing": "*S*",
                "definition": "Divalent sulfur directly bonded to two carbon atoms; thioesters, sulfoxides and sulfones excluded.",
            },
            {
                "key": "aromatic",
                "label": "Aromatic ring",
                "smarts": "[a;r]",
                "drawing": "*c1ccccc1",
                "definition": "At least one aromatic ring atom according to RDKit aromaticity; includes heteroaromatic rings.",
            },
            {
                "key": "alkene",
                "label": "Nonaromatic C=C",
                "smarts": "[C;!a]=[C;!a]",
                "drawing": "*C=C*",
                "definition": "At least one nonaromatic carbon-carbon double bond.",
            },
            {
                "key": "branched_fluorocarbon",
                "label": "Branched fluorinated skeleton",
                "smarts": None,
                "drawing": "FC(C(F)(F)F)(C(F)(F)F)C(F)(F)F",
                "definition": "A fluorine-bearing carbon directly bonded to at least three other fluorine-bearing carbons. Branching through nonfluorinated atoms is not counted.",
            },
        ],
    )
    exported = []
    manifest = []
    for motif in MOTIFS:
        mol = Chem.MolFromSmiles(motif["drawing"])
        if mol is None:
            raise ValueError(f"Invalid structure: {motif['label']}")
        rdDepictor.Compute2DCoords(mol)
        for extension, drawer_class in [
            ("svg", rdMolDraw2D.MolDraw2DSVG),
            ("png", rdMolDraw2D.MolDraw2DCairo),
        ]:
            drawer = drawer_class(WIDTH, HEIGHT)
            options = drawer.drawOptions()
            options.clearBackground = False
            options.padding = 0.12
            options.bondLineWidth = 7
            options.fixedFontSize = 180 if extension == "png" else 110
            options.useBWAtomPalette()
            for atom in mol.GetAtoms():
                if atom.GetAtomicNum() == 0:
                    options.atomLabels[atom.GetIdx()] = "R"
            rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
            drawer.FinishDrawing()
            path = ASSET_DIR / f"{motif['key']}.{extension}"
            if extension == "svg":
                path.write_text(drawer.GetDrawingText(), encoding="utf-8")
            else:
                image = Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")
                image.save(path, dpi=(600, 600))
            exported.append(path)
        manifest.append(
            {
                "file_stem": motif["key"],
                "figure_label": motif["label"],
                "illustrative_SMILES": motif["drawing"],
                "feature_definition": motif["definition"],
            }
        )
    manifest_path = ASSET_DIR / "motif_labels_and_definitions.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    exported.append(manifest_path)
    notes = ASSET_DIR / "README.txt"
    notes.write_text(
        "SVG files remain sharp at any size and are preferred for assembly.\nPNG files are 2400 x 1400 pixels with transparent backgrounds.\nNames are in filenames and the manifest, not embedded in drawings.\nR denotes attachment to the rest of a molecule.\nAcid drawings also represent their conjugate-base feature categories.\nThe benzene illustration represents a category that includes heteroaromatic rings.\nUse file stems to match the motif column in the prevalence CSV; plot order depends on your data.\n",
        encoding="utf-8",
    )
    exported.append(notes)
    archive = ASSET_DIR.parent / "Figure_5B_motif_assets.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in exported:
            bundle.write(path, arcname=path.name)
    print(f"Saved {len(MOTIFS)} motifs as transparent PNGs and SVGs to:\n{ASSET_DIR}")
    print(f"All assets: {archive}")
    return {"archive": archive}
