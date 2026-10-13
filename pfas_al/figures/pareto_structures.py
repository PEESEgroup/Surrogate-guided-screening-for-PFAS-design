"""Pareto structures (Active_learning_after_1_cycles_(LCB)_for_PFAS_substitution.ipynb, cell 35)."""


def run(*, OUTPUT_DIR, all_al_results, pareto_table, settings=None):
    settings = {} if settings is None else dict(settings)
    from pathlib import Path
    import io
    import xml.etree.ElementTree as ET
    from PIL import Image, ImageDraw
    import numpy as np
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D
    from IPython.display import display, Image as IPythonImage

    SELECTED_IDS = settings.get("SELECTED_IDS", ["P1", "P2", "P3", "P4"])
    WIDTH, HEIGHT = (900, 650)
    SHADE_RGB = settings.get("SHADE_RGB", (239, 83, 80))
    SHADE_OPACITY = settings.get("SHADE_OPACITY", 0.45)
    SHADE_WIDTH = settings.get("SHADE_WIDTH", 30)
    BDE_TIE_TOLERANCE = settings.get("BDE_TIE_TOLERANCE", 1e-06)
    STRUCTURE_OUTPUT_DIR = settings.get(
        "STRUCTURE_OUTPUT_DIR", Path(OUTPUT_DIR) / "Pareto_candidate_structures_shaded"
    )

    def column(frame, names, required=True):
        for name in names:
            if name in frame.columns:
                return name
        if required:
            raise KeyError(f"Required column missing: {names}; available: {list(frame.columns)}")
        return None

    def mol_from(value):
        mol = Chem.MolFromSmiles(str(value).strip())
        if mol is None:
            raise ValueError(f"Invalid SMILES: {value}")
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        return mol

    def structure_key(mol):
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

    def radical_key(mol):
        mol = Chem.Mol(mol)
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
            if atom.GetNumRadicalElectrons():
                atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        return structure_key(mol)

    def cleavage_fragment_key(parent, bond):
        a, b = (bond.GetBeginAtom(), bond.GetEndAtom())
        if {a.GetAtomicNum(), b.GetAtomicNum()} != {6, 9}:
            return None
        c, f = (a, b) if a.GetAtomicNum() == 6 else (b, a)
        if f.GetDegree() != 1 or bond.GetBondType() != Chem.BondType.SINGLE:
            return None
        rw = Chem.RWMol(parent)
        carbon = rw.GetAtomWithIdx(c.GetIdx())
        carbon.SetNumExplicitHs(c.GetTotalNumHs())
        carbon.SetNoImplicit(True)
        carbon.SetNumRadicalElectrons(c.GetNumRadicalElectrons() + 1)
        carbon.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        rw.RemoveAtom(f.GetIdx())
        fragment = rw.GetMol()
        Chem.SanitizeMol(fragment)
        return radical_key(fragment)

    structure_df = pareto_table.loc[pareto_table["candidate_id"].isin(SELECTED_IDS)].copy()
    if structure_df["candidate_id"].duplicated().any():
        raise ValueError("pareto_table contains more than one row for a selected candidate.")
    missing = set(SELECTED_IDS) - set(structure_df["candidate_id"])
    if missing:
        raise ValueError(f"Missing candidates: {sorted(missing)}")
    structure_df = structure_df.set_index("candidate_id").loc[SELECTED_IDS].reset_index()
    smi_col = column(structure_df, ["SMILES", "molecule", "smiles"])
    source = all_al_results
    if not isinstance(source, pd.DataFrame):
        source = structure_df
    source = source.copy()
    source_smi = column(source, ["molecule", "SMILES", "smiles"])
    source_bde = column(source, ["dft_bde", "DFT_BDE_kcal_mol", "DFT_BDE"])
    source_fragment = column(source, ["fragment_c", "carbon_fragment", "fragment_C"])
    if "cycle" in source.columns:
        cycles = pd.to_numeric(
            source["cycle"].astype(str).str.replace("(?i)^(?:AL|cycle)[ _-]*", "", regex=True),
            errors="coerce",
        )
        if cycles.isna().any():
            raise ValueError("Unrecognized cycle labels in the source table.")
        source = source.loc[cycles.between(1, 10)].copy()
    source["_key"] = source[source_smi].map(lambda s: structure_key(mol_from(s)))
    source["_bde"] = pd.to_numeric(source[source_bde], errors="coerce")
    prepared, audit = ([], [])
    for _, row in structure_df.iterrows():
        candidate = row["candidate_id"]
        parent = mol_from(row[smi_col])
        matches = source.loc[source["_key"].eq(structure_key(parent))].copy()
        matches = matches.loc[np.isfinite(matches["_bde"])]
        if matches.empty:
            raise ValueError(f"{candidate}: no matching parent with a finite DFT BDE.")
        lowest = float(matches["_bde"].min())
        weakest = matches.loc[np.isclose(matches["_bde"], lowest, atol=BDE_TIE_TOLERANCE, rtol=0)]
        if (
            weakest[source_fragment].isna().any()
            or weakest[source_fragment].astype(str).str.strip().eq("").any()
        ):
            raise ValueError(f"{candidate}: missing carbon-radical fragment at the lowest DFT BDE.")
        targets = sorted(set((radical_key(mol_from(s)) for s in weakest[source_fragment])))
        drawn_bonds = []
        for target in targets:
            alternatives = []
            for bond in parent.GetBonds():
                try:
                    product = cleavage_fragment_key(parent, bond)
                except (ValueError, RuntimeError):
                    product = None
                if product == target:
                    alternatives.append(bond.GetIdx())
            if not alternatives:
                raise ValueError(
                    f"{candidate}: could not map the recorded radical fragment to a C-F bond. Check parent/fragment charge, stereochemistry, and counterions; no bond was guessed."
                )
            representative = min(alternatives)
            drawn_bonds.append(representative)
            audit.append(
                {
                    "candidate_id": candidate,
                    "drawn_parent_SMILES": str(row[smi_col]),
                    "DFT_BDE_kcal_mol": lowest,
                    "recorded_radical_fragment_canonical_SMILES": target,
                    "highlighted_bond_index_0based": representative,
                    "equivalent_bond_indices_0based": ";".join(map(str, alternatives)),
                    "mapping": "representative of bonds yielding the same recorded radical fragment",
                }
            )
        rdDepictor.Compute2DCoords(parent)
        prepared.append((candidate, parent, sorted(set(drawn_bonds)), lowest))

    def shaded_png(png_bytes, segments):
        scale = 4
        layer = Image.new("RGBA", (WIDTH * scale, HEIGHT * scale), (0, 0, 0, 0))
        painter = ImageDraw.Draw(layer)
        color = (*SHADE_RGB, round(255 * SHADE_OPACITY))
        radius = SHADE_WIDTH * scale / 2
        for p1, p2 in segments:
            ends = [(x * scale, y * scale) for x, y in (p1, p2)]
            painter.line(ends, fill=color, width=round(SHADE_WIDTH * scale))
            for x, y in ends:
                painter.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        layer = layer.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        molecule_image = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        composite = Image.alpha_composite(layer, molecule_image)
        result = io.BytesIO()
        composite.save(result, format="PNG")
        return result.getvalue()

    def shaded_svg(svg_text, segments):
        namespace = "http://www.w3.org/2000/svg"
        ET.register_namespace("", namespace)
        root = ET.fromstring(svg_text)
        group = ET.Element(
            f"{{{namespace}}}g",
            {
                "id": "low-BDE-shading",
                "opacity": str(SHADE_OPACITY),
                "fill": "none",
                "stroke": "rgb(%s,%s,%s)" % SHADE_RGB,
                "stroke-width": str(SHADE_WIDTH),
                "stroke-linecap": "round",
            },
        )
        for (x1, y1), (x2, y2) in segments:
            ET.SubElement(
                group,
                f"{{{namespace}}}line",
                {"x1": str(x1), "y1": str(y1), "x2": str(x2), "y2": str(y2)},
            )
        root.insert(0, group)
        return ET.tostring(root, encoding="unicode")

    STRUCTURE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for candidate, parent, bonds, lowest in prepared:
        for extension, drawer_type in [
            ("png", rdMolDraw2D.MolDraw2DCairo),
            ("svg", rdMolDraw2D.MolDraw2DSVG),
        ]:
            drawer = drawer_type(WIDTH, HEIGHT)
            opts = drawer.drawOptions()
            opts.clearBackground = False
            opts.bondLineWidth = 2.2
            opts.padding = 0.08
            opts.legendFontSize = 28
            opts.annotationFontScale = 0.8
            rdMolDraw2D.PrepareAndDrawMolecule(drawer, parent)
            segments = []
            for bond_index in bonds:
                bond = parent.GetBondWithIdx(bond_index)
                a = drawer.GetDrawCoords(bond.GetBeginAtomIdx())
                b = drawer.GetDrawCoords(bond.GetEndAtomIdx())
                segments.append(((a.x, a.y), (b.x, b.y)))
            drawer.FinishDrawing()
            drawing = drawer.GetDrawingText()
            path = STRUCTURE_OUTPUT_DIR / f"{candidate}_structure_low_BDE_shaded.{extension}"
            if extension == "png":
                drawing = shaded_png(drawing, segments)
                path.write_bytes(drawing)
                print(f"{candidate}: shaded lowest available DFT C-F BDE = {lowest:.2f} kcal/mol")
                display(IPythonImage(data=drawing))
            else:
                path.write_text(shaded_svg(drawing, segments), encoding="utf-8")
    pd.DataFrame(audit).to_csv(STRUCTURE_OUTPUT_DIR / "highlighted_bond_mapping.csv", index=False)
    print(f"Saved transparent PNGs, SVGs, and bond mapping to:\n{STRUCTURE_OUTPUT_DIR}")
    return {"audit": audit}
