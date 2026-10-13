"""Amphiphile audit of the dual-objective hits.

log Ki is computed from molecular volume alone, so a molecule can clear the
interfacial-activity criterion without having surfactant architecture. This
module resolves each hit structurally and narrows the hit set to the molecules
that could actually work as surfactants.

Three structural tests, in order:

  1. polar head group     SMARTS, classified ionic / ionizable / weakly polar
  2. perfluorinated tail  longest contiguous perfluorinated-carbon chain
  3. architecture         how many separate tails of at least MIN_TAIL carbons
                          -- one gives head-tail, two or more gives a polar
                          core flanked by hydrophobic arms, which is not a
                          surfactant however large its volume

Molecules passing all three are split into the PFCA family (a perfluoroalkyl
carboxylic acid, or a group that hydrolyses to one) and everything else, since
the first group is the incumbent chemistry rather than a substitute for it.

Outputs
-------
A1  per-hit table: head class, tail length, tail count, architecture, family
A2  counts by architecture, family and head class
A3  index of the rendered structure files
A4  the shortlist on its own
A5  the cascade counts
F1  the filtering cascade, pool through to the final shortlist
F2  shortlist on the BDE / log Ki landscape, against all evaluated molecules
F3  head-group composition of the hits (SI)
F4  tail length against log Ki (SI)
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULTS = {
    "AL_RESULTS_CSV": None,
    "SOURCE_COLLECTIONS_DIR": "data/ablation_studies/source_collections",
    "AL_RESULTS_GLOB": "**/all_al_results*.csv",
    "OUTPUT_DIR": "data/ablation_studies/amphiphile_audit",
    "ID_COL": "molecule",
    "HIT_COL": "is_dual_objective_hit",
    "LOGKI_COL": "log_Ki_plot",
    "BDE_COL": "dft_bde",
    "LABEL_COL": "mol_id",
    "MIN_TAIL": 4,
    "BDE_HIT": 106.5,
    "LOGKI_HIT": -3.0,
    # first cascade stage; the screened PubChem pool. None omits the stage.
    "POOL_SIZE": 100000,
    # the cascade reports DFT calculations; a molecule selected in more than
    # one cycle is deduplicated for every stage below it
    "CASCADE_TOP_LABEL": "evaluated by DFT",
    # structure rendering
    "DRAW_STRUCTURES": True,
    "STRUCTURE_SUBDIR": "structures",
    "IMG_SIZE": (900, 700),
    "ATOM_FONT_SIZE": 34,
    "BOND_LINE_WIDTH": 3.0,
    "HIGHLIGHT_HEAD": True,
    # mark the bond the DFT BDE refers to, in red
    "HIGHLIGHT_WEAKEST_BOND": True,
    "FRAGMENT_COL": "fragment_c",
    "WEAK_BOND_COLOR": (0.84, 0.15, 0.16, 0.45),
    "HEAD_COLOR": (0.85, 0.33, 0.10, 0.32),
    "WRITE_PNG": True,
    # wipe the structure folder first; without this, files from earlier runs
    # with different names survive alongside the new ones
    "CLEAN_STRUCTURE_DIR": True,
    # SI gallery: every hit on paginated sheets, grouped by architecture
    "DRAW_GALLERY": True,
    "GALLERY_SCOPE": "all",          # "all" or "non_shortlist"
    "GALLERY_NCOLS": 3,
    "GALLERY_NROWS": 4,
    "GALLERY_PAGESIZE": (8.27, 11.69),   # A4 portrait, inches
    "GALLERY_IMG": (1000, 820),          # px per structure, before scaling
    "GALLERY_FONT": 46,                  # atom label size at that resolution
    "GALLERY_SUBDIR": "gallery",
    "LABEL_SHORTLIST": False,
    # shortlist structure panel
    "PANEL_NCOLS": 4,
    "PANEL_CELL": (3.1, 2.7),
    "PANEL_IMG": (620, 520),
    "PANEL_TRANSPARENT": True,
    # lay the panel out family by family, each starting on a fresh row, so a
    # box can be drawn round a family afterwards
    "PANEL_GROUP_BY_FAMILY": True,
    "PANEL_FAMILY_ORDER": ("non-PFCA", "PFCA family"),
    # "number" -> 1, 2, 3 ...; "id" -> the mol_id column
    "PANEL_LABEL_MODE": "number",
    # F2 shows only the dual-objective quadrant, where every shortlist
    # molecule lies; False draws the whole landscape instead
    "ZOOM_TO_HITS": True,
    "fs": 15,
    "FIGSIZE": (5.8, 4.4),
    "DPI": 400,
    "SAVE": True,
    "SHOW": True,
}

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.linewidth": 0.8,
    "savefig.bbox": "tight",
}

BDE_UNIT = r"kcal mol$^{-1}$"

HEAD_GROUPS = [
    ("carboxylate", "ionic", "[CX3](=O)[OX1H0-,OX2H1]"),
    ("sulfonate", "ionic", "[SX4](=O)(=O)[OX1H0-,OX2H1]"),
    ("sulfate", "ionic", "[OX2][SX4](=O)(=O)[OX1H0-,OX2H1]"),
    ("phosphate/phosphonate", "ionic", "[PX4](=O)([OX1H0-,OX2H1])[OX1H0-,OX2H1,CX4]"),
    ("quaternary ammonium", "ionic", "[NX4+]"),
    ("sulfonamide", "ionizable", "[SX4](=O)(=O)[#7]"),
    ("aliphatic amine", "ionizable",
     "[NX3;H2,H1,H0;!$(N[#6]=[O,N,S]);!$(N[SX4]);!$([N+]);!$(N[#6]=[#6])]"),
    ("acyl halide (hydrolyses to carboxylate)", "ionizable", "[CX3](=O)[F,Cl,Br,I]"),
    ("anhydride (hydrolyses to carboxylate)", "ionizable", "[CX3](=O)[OX2][CX3]=O"),
    ("amide", "weakly polar", "[CX3](=O)[#7]"),
    ("alcohol/polyol", "weakly polar", "[OX2H][CX4]"),
    ("ester", "weakly polar", "[CX3](=O)[OX2][CX4]"),
    ("ketone", "weakly polar", "[CX3](=O)([#6])[#6]"),
    ("ether", "weakly polar", "[CX4,c][OX2][CX4,c]"),
    ("azole/pyridine N", "weakly polar", "[n]"),
]

CLASS_ORDER = ["ionic", "ionizable", "weakly polar", "none"]
ARCH_ORDER = ["head-tail", "multi-tail", "no tail", "no head group"]
ARCH_COLORS = {
    "head-tail": "#2171b5",
    "multi-tail": "#e6853a",
    "no tail": "#9ecae1",
    "no head group": "#b2182b",
}
FAMILY_COLORS = {"PFCA family": "#b2182b", "non-PFCA": "#2171b5"}


def _apply_style(fs):
    plt.rcParams.update(STYLE)
    plt.rcParams.update({
        "font.size": fs, "axes.labelsize": fs, "axes.titlesize": fs,
        "xtick.labelsize": fs - 2, "ytick.labelsize": fs - 2,
        "legend.fontsize": fs - 2,
    })


def _save(fig, name, cfg, out_dir):
    if cfg["SAVE"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"{name}.{ext}", dpi=cfg["DPI"])
        print(f"saved {name}")
    plt.show() if cfg["SHOW"] else plt.close(fig)


def find_al_results_csv(cfg):
    if cfg.get("AL_RESULTS_CSV"):
        return Path(cfg["AL_RESULTS_CSV"])
    root = Path(cfg["SOURCE_COLLECTIONS_DIR"])
    hits = sorted(root.glob(cfg["AL_RESULTS_GLOB"])) if root.exists() else []
    if not hits:
        raise FileNotFoundError(f"no {cfg['AL_RESULTS_GLOB']} under {root}")
    return max(hits, key=lambda p: p.stat().st_mtime)


# --------------------------------------------------------------------------- #
# structure
# --------------------------------------------------------------------------- #


def is_perfluorinated_carbon(atom) -> bool:
    """OECD-style: carbon bearing at least one F and no H/Cl/Br/I."""
    if atom.GetSymbol() != "C":
        return False
    neighbours = [n.GetSymbol() for n in atom.GetNeighbors()]
    return "F" in neighbours and not any(
        s in ("H", "Cl", "Br", "I") for s in neighbours
    )


def pf_components(mol):
    """Connected components of the perfluorinated-carbon subgraph."""
    from rdkit import Chem

    mol = Chem.AddHs(mol)
    pf = {a.GetIdx() for a in mol.GetAtoms() if is_perfluorinated_carbon(a)}
    adjacency = {
        i: [n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() in pf]
        for i in pf
    }
    seen, components = set(), []
    for start in pf:
        if start in seen:
            continue
        stack, component = [start], set()
        while stack:
            node = stack.pop()
            if node in component:
                continue
            component.add(node)
            stack.extend(v for v in adjacency[node] if v not in component)
        seen |= component
        components.append(component)
    return components, adjacency


def longest_path_in(component, adjacency) -> int:
    """Exact longest simple path; these components are small enough for DFS."""
    best = 1

    def walk(node, seen):
        nonlocal best
        best = max(best, len(seen))
        for nxt in adjacency[node]:
            if nxt not in seen:
                walk(nxt, seen | {nxt})

    for start in component:
        walk(start, {start})
    return best


def tail_profile(mol, min_tail: int):
    """(longest tail, number of separate tails of at least min_tail carbons)."""
    components, adjacency = pf_components(mol)
    if not components:
        return 0, 0
    lengths = [longest_path_in(c, adjacency) for c in components]
    return max(lengths), sum(1 for length in lengths if length >= min_tail)


def head_groups(mol):
    from rdkit import Chem

    matched = []
    for name, klass, smarts in HEAD_GROUPS:
        patt = Chem.MolFromSmarts(smarts)
        if patt is not None and mol.HasSubstructMatch(patt):
            matched.append((name, klass))
    if not matched:
        return "", "none"
    best = min(matched, key=lambda item: CLASS_ORDER.index(item[1]))
    return "; ".join(name for name, _ in matched), best[1]


def is_pfca_family(mol) -> bool:
    """Perfluoroalkyl carboxylic acid, or a group that hydrolyses to one.

    A carbonyl carbon bonded directly to a perfluorinated carbon and to an
    oxygen or halide leaving group: the acid, its esters, acyl halides and
    anhydrides. This is the incumbent PFAS surfactant chemistry rather than a
    substitute for it, so it is reported separately.
    """
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "C":
            continue
        neighbours = list(atom.GetNeighbors())
        carbonyl = any(
            n.GetSymbol() == "O"
            and mol.GetBondBetweenAtoms(
                atom.GetIdx(), n.GetIdx()).GetBondTypeAsDouble() == 2
            for n in neighbours
        )
        if not carbonyl:
            continue
        leaving = any(
            n.GetSymbol() in ("O", "F", "Cl", "Br", "I")
            and mol.GetBondBetweenAtoms(
                atom.GetIdx(), n.GetIdx()).GetBondTypeAsDouble() == 1
            for n in neighbours
        )
        on_pf = any(is_perfluorinated_carbon(n) for n in neighbours)
        if leaving and on_pf:
            return True
    return False


def classify(smiles: str, cfg: dict) -> dict:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    matched, klass = head_groups(mol)
    longest, n_tails = tail_profile(mol, cfg["MIN_TAIL"])

    if klass == "none":
        architecture = "no head group"
    elif n_tails == 0:
        architecture = "no tail"
    elif n_tails == 1:
        architecture = "head-tail"
    else:
        architecture = "multi-tail"

    return {
        "head_groups": matched,
        "head_class": klass,
        "longest_pf_chain": longest,
        "n_tails": n_tails,
        "architecture": architecture,
        "is_amphiphile": architecture in ("head-tail", "multi-tail"),
        "in_shortlist": architecture == "head-tail",
        "family": "PFCA family" if is_pfca_family(mol) else "non-PFCA",
    }


def audit(hits: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    for _, row in hits.iterrows():
        entry = classify(row[cfg["ID_COL"]], cfg)
        if not entry:
            warnings.warn(f"unparsable SMILES skipped: {row[cfg['ID_COL']]!r}")
            continue
        entry["molecule"] = row[cfg["ID_COL"]]
        for col in (cfg["LOGKI_COL"], cfg["BDE_COL"], cfg["LABEL_COL"],
                    cfg["FRAGMENT_COL"], "cycle", "nCF"):
            if col in hits.columns:
                entry[col] = row[col]
        rows.append(entry)
    out = pd.DataFrame(rows)
    lead = ["molecule"] + ([cfg["LABEL_COL"]] if cfg["LABEL_COL"] in out else [])
    return out[lead + [c for c in out.columns if c not in lead]]


# --------------------------------------------------------------------------- #
# structure images
# --------------------------------------------------------------------------- #


def weakest_bond_atoms(mol, fragment_c: str):
    """Atom indices of the C-F bond whose cleavage gives fragment_c.

    The results table stores the carbon-side radical fragment rather than the
    bond index, so each C-F bond is broken in turn and the fragment compared
    against it. Returns (carbon index, fluorine index), or None if no bond
    reproduces the stored fragment.
    """
    from rdkit import Chem

    if not isinstance(fragment_c, str) or not fragment_c:
        return None
    reference = Chem.MolFromSmiles(fragment_c)
    if reference is None:
        return None
    target = Chem.MolToSmiles(reference)

    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtom(), bond.GetEndAtom()
        if sorted([begin.GetSymbol(), end.GetSymbol()]) != ["C", "F"]:
            continue
        carbon, fluorine = ((begin, end) if begin.GetSymbol() == "C"
                            else (end, begin))
        editable = Chem.RWMol(mol)
        editable.RemoveBond(begin.GetIdx(), end.GetIdx())
        editable.GetAtomWithIdx(carbon.GetIdx()).SetNumRadicalElectrons(1)
        editable.GetAtomWithIdx(fluorine.GetIdx()).SetNumRadicalElectrons(1)
        broken = editable.GetMol()
        try:
            Chem.SanitizeMol(broken)
        except Exception:
            continue
        for piece in Chem.GetMolFrags(broken, asMols=True, sanitizeFrags=False):
            try:
                if Chem.MolToSmiles(piece) == target:
                    return carbon.GetIdx(), fluorine.GetIdx()
            except Exception:
                continue
    return None


def highlight_spec(mol, fragment_c, cfg):
    """Atoms, bonds and colours: head group in orange, weakest C-F in red."""
    atom_colors, bond_colors = {}, {}
    if cfg["HIGHLIGHT_HEAD"]:
        for idx in head_atom_indices(mol):
            atom_colors[idx] = cfg["HEAD_COLOR"]

    bonds = []
    if cfg["HIGHLIGHT_WEAKEST_BOND"]:
        pair = weakest_bond_atoms(mol, fragment_c)
        if pair is not None:
            carbon, fluorine = pair
            atom_colors[carbon] = cfg["WEAK_BOND_COLOR"]
            atom_colors[fluorine] = cfg["WEAK_BOND_COLOR"]
            bond = mol.GetBondBetweenAtoms(carbon, fluorine)
            if bond is not None:
                bonds = [bond.GetIdx()]
                bond_colors[bond.GetIdx()] = cfg["WEAK_BOND_COLOR"]
    return sorted(atom_colors), atom_colors, bonds, bond_colors


def head_atom_indices(mol) -> list:
    from rdkit import Chem

    idx = set()
    for _, _, smarts in HEAD_GROUPS:
        patt = Chem.MolFromSmarts(smarts)
        if patt is None:
            continue
        for match in mol.GetSubstructMatches(patt):
            idx.update(match)
    return sorted(idx)


def draw_structures(a1: pd.DataFrame, cfg: dict, out_dir: Path,
                    panel_index=None) -> pd.DataFrame:
    """One transparent image per hit, foldered by architecture.

    Shortlist files are prefixed with the number they carry in the structure
    panel, so a file can be matched to the figure at a glance.
    """
    numbers = {}
    if panel_index is not None and len(panel_index):
        numbers = dict(zip(panel_index["molecule"], panel_index["panel_index"]))
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    root = out_dir / cfg["STRUCTURE_SUBDIR"]
    if cfg["CLEAN_STRUCTURE_DIR"] and root.exists():
        import shutil

        stale = sum(1 for _ in root.rglob("*") if _.is_file())
        shutil.rmtree(root)
        print(f"cleared {stale} existing files from {root}")
    width, height = cfg["IMG_SIZE"]
    written = []

    has_cairo = True
    try:
        rdMolDraw2D.MolDraw2DCairo(10, 10)
    except Exception:
        has_cairo = False
        if cfg["WRITE_PNG"]:
            warnings.warn("RDKit Cairo backend unavailable; writing SVG only.")

    for _, row in a1.iterrows():
        mol = Chem.MolFromSmiles(row["molecule"])
        if mol is None:
            continue
        rdDepictor.Compute2DCoords(mol)
        rdDepictor.StraightenDepiction(mol)

        fragment = row.get(cfg["FRAGMENT_COL"], "")
        highlight, colors, hl_bonds, bond_colors = highlight_spec(
            mol, fragment, cfg)

        if row["in_shortlist"]:
            folder = root / "shortlist" / row["family"].replace(" ", "_")
        else:
            folder = root / row["architecture"].replace(" ", "_")
        folder.mkdir(parents=True, exist_ok=True)

        label = row[cfg["LABEL_COL"]] if cfg["LABEL_COL"] in row else ""
        parts = []
        if row["molecule"] in numbers:
            parts.append(f"{int(numbers[row['molecule']]):02d}")
        parts += [
            str(label or "mol"),
            row["head_class"].replace(" ", "-"),
            f"pf{int(row['longest_pf_chain'])}",
            f"tails{int(row['n_tails'])}",
        ]
        stem = "_".join(parts)

        backends = [("svg", ".svg")]
        if cfg["WRITE_PNG"] and has_cairo:
            backends.append(("png", ".png"))
        for backend, suffix in backends:
            drawer = (rdMolDraw2D.MolDraw2DSVG(width, height) if backend == "svg"
                      else rdMolDraw2D.MolDraw2DCairo(width, height))
            opts = drawer.drawOptions()
            opts.clearBackground = False          # transparent, not white
            opts.bondLineWidth = cfg["BOND_LINE_WIDTH"]
            if cfg["ATOM_FONT_SIZE"]:
                size = int(cfg["ATOM_FONT_SIZE"])
                opts.fixedFontSize = size
                opts.minFontSize = size
                opts.maxFontSize = size
            opts.addAtomIndices = False
            rdMolDraw2D.PrepareAndDrawMolecule(
                drawer, mol,
                highlightAtoms=highlight or None,
                highlightAtomColors=colors or None,
                highlightBonds=hl_bonds or None,
                highlightBondColors=bond_colors or None,
            )
            drawer.FinishDrawing()
            data = drawer.GetDrawingText()
            with open(folder / (stem + suffix),
                      "w" if backend == "svg" else "wb") as handle:
                handle.write(data)
            written.append({
                "molecule": row["molecule"], "label": label,
                "panel_index": numbers.get(row["molecule"]),
                "architecture": row["architecture"], "family": row["family"],
                "in_shortlist": row["in_shortlist"],
                "file": str(folder / (stem + suffix)),
            })

    index = pd.DataFrame(written)
    print(f"wrote {len(index)} structure files under {root}")
    return index


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #


def figure_funnel(stages, cfg, out_dir):
    """The filtering cascade, pool through to the shortlist."""
    fs = cfg["fs"]
    labels = [s[0] for s in stages]
    values = [s[1] for s in stages]
    colors = [s[2] for s in stages]

    fig, ax = plt.subplots(figsize=(cfg["FIGSIZE"][0] + 1.0, cfg["FIGSIZE"][1]))
    y = np.arange(len(values))[::-1]
    widths = np.log10(np.array(values, dtype=float).clip(min=1))
    ax.barh(y, widths, color=colors, height=0.62, edgecolor="#888888", linewidth=0.5)

    for yi, value, width in zip(y, values, widths):
        ax.text(width + 0.06, yi, f"{value:,}", va="center", ha="left",
                fontsize=fs - 1)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("molecules (log scale)")
    ax.set_xlim(0, max(widths) * 1.24)
    ax.set_xticks([])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    _save(fig, "F1_filtering_cascade", cfg, out_dir)


def place_labels(ax, xs, ys, texts, fs, dx_px=14):
    """Label points without overlap: stack the labels, then draw leader lines.

    Labels are laid out in display space so the minimum gap is a true pixel
    distance, then converted back to data coordinates for annotation.
    """
    if not len(xs):
        return
    points = ax.transData.transform(np.column_stack([xs, ys]))
    order = np.argsort(-points[:, 1])
    gap = (fs + 3) * 1.15
    placed = {}
    last = None
    for idx in order:
        px, py = points[idx]
        target = py if last is None else min(py, last - gap)
        placed[idx] = (px + dx_px, target)
        last = target

    inverse = ax.transData.inverted()
    for idx, (lx, ly) in placed.items():
        x_data, y_data = inverse.transform((lx, ly))
        ax.annotate(
            texts[idx], xy=(xs[idx], ys[idx]), xytext=(x_data, y_data),
            fontsize=fs - 4, color="#333333", va="center", ha="left",
            arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.6,
                            shrinkA=0, shrinkB=2),
        )


def _mol_image(smiles, cfg, fragment_c=""):
    """Rendered molecule as an RGBA array, transparent background."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    rdDepictor.Compute2DCoords(mol)
    rdDepictor.StraightenDepiction(mol)
    atoms, colors, bonds, bond_colors = highlight_spec(mol, fragment_c, cfg)

    width, height = cfg["PANEL_IMG"]
    try:
        drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    except Exception:
        warnings.warn("RDKit Cairo backend unavailable; structure panel skipped.")
        return None
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = cfg["BOND_LINE_WIDTH"]
    if cfg["ATOM_FONT_SIZE"]:
        size = int(cfg["ATOM_FONT_SIZE"])
        opts.fixedFontSize = size
        opts.minFontSize = size
        opts.maxFontSize = size
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer, mol,
        highlightAtoms=atoms or None, highlightAtomColors=colors or None,
        highlightBonds=bonds or None, highlightBondColors=bond_colors or None,
    )
    drawer.FinishDrawing()

    import io

    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA"))


def figure_shortlist_panel(shortlist, cfg, out_dir):
    """The shortlist drawn as structures, each captioned with its numbers."""
    if shortlist.empty:
        return
    fs = cfg["fs"]
    bde, logki = cfg["BDE_COL"], cfg["LOGKI_COL"]
    label = cfg["LABEL_COL"] if cfg["LABEL_COL"] in shortlist else None

    ncols = min(cfg["PANEL_NCOLS"], len(shortlist))

    # slot each molecule into a grid position; when grouping, a family always
    # starts on a new row and the trailing cells of the previous row stay empty
    order, slots, position = [], [], 0
    if cfg["PANEL_GROUP_BY_FAMILY"]:
        families = [f for f in cfg["PANEL_FAMILY_ORDER"]
                    if (shortlist["family"] == f).any()]
        families += [f for f in shortlist["family"].unique() if f not in families]
        for family in families:
            group = (shortlist[shortlist["family"] == family]
                     .sort_values(bde).reset_index(drop=True))
            if position % ncols:
                position += ncols - (position % ncols)
            for _, row in group.iterrows():
                order.append(row)
                slots.append(position)
                position += 1
    else:
        for _, row in shortlist.sort_values(bde).reset_index(drop=True).iterrows():
            order.append(row)
            slots.append(position)
            position += 1

    data = pd.DataFrame(order).reset_index(drop=True)
    data["panel_index"] = np.arange(1, len(data) + 1)
    data["panel_slot"] = slots

    nrows = int(np.ceil((max(slots) + 1) / ncols))
    cell_w, cell_h = cfg["PANEL_CELL"]

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(cell_w * ncols, cell_h * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax in axes:
        ax.axis("off")

    for i, row in data.iterrows():
        ax = axes[row["panel_slot"]]
        image = _mol_image(row["molecule"], cfg,
                           fragment_c=row.get(cfg["FRAGMENT_COL"], ""))
        if image is None:
            return
        ax.imshow(image)
        colour = FAMILY_COLORS.get(row["family"], "#333333")
        if cfg["PANEL_LABEL_MODE"] == "id" and label:
            name = str(row[label])
        else:
            name = str(int(row["panel_index"]))
        ax.set_title(name, fontsize=fs + 1, color=colour, pad=2,
                     fontweight="bold")
        ax.text(0.5, -0.04,
                f"BDE {row[bde]:.1f} {BDE_UNIT}" + "\n"
                + rf"log $K_i$ {row[logki]:.2f}  ·  $n$ tail C {int(row['longest_pf_chain'])}",
                transform=ax.transAxes, ha="center", va="top",
                fontsize=fs - 3, color="#333333", linespacing=1.3)

    handles = [plt.Line2D([], [], marker="s", ls="none", ms=8,
                          markerfacecolor=FAMILY_COLORS[f],
                          markeredgecolor="none", label=f)
               for f in ("non-PFCA", "PFCA family") if (data["family"] == f).any()]
    fig.legend(handles=handles, frameon=False, ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, 1.0), fontsize=fs - 1)
    fig.subplots_adjust(hspace=0.45, wspace=0.05)

    if cfg["SAVE"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"F2_shortlist_structures.{ext}",
                        dpi=cfg["DPI"], transparent=cfg["PANEL_TRANSPARENT"])
        print("saved F2_shortlist_structures")
    plt.show() if cfg["SHOW"] else plt.close(fig)
    return data[["panel_index", "panel_slot"] +
                [c for c in (label, "family", bde, logki, "longest_pf_chain",
                             "molecule") if c]]


def figure_shortlist(shortlist, cfg, out_dir):
    """The shortlist as a ranked chart: one row per molecule, no overlap.

    The BDE/log Ki landscape already exists as a main figure, so repeating it
    with fifteen labels attached is both redundant and unreadable. Ranking the
    shortlist on the axis that decides it -- DFT BDE -- puts every candidate on
    its own row and leaves room for the numbers that matter beside it.
    """
    if shortlist.empty:
        return
    fs = cfg["fs"]
    bde, logki = cfg["BDE_COL"], cfg["LOGKI_COL"]
    label = cfg["LABEL_COL"] if cfg["LABEL_COL"] in shortlist else None

    data = shortlist.sort_values(bde, ascending=False).reset_index(drop=True)
    y = np.arange(len(data))
    colors = [FAMILY_COLORS.get(f, "#333333") for f in data["family"]]

    height = max(cfg["FIGSIZE"][1], 0.34 * len(data) + 1.6)
    fig, ax = plt.subplots(figsize=(cfg["FIGSIZE"][0] + 2.4, height))

    x_min = float(data[bde].min()) - 1.6
    ax.hlines(y, x_min, data[bde], color="#dddddd", lw=1.0, zorder=1)
    ax.scatter(data[bde], y, s=64, marker="D", c=colors,
               edgecolor="white", linewidths=0.6, zorder=3)

    ax.axvline(cfg["BDE_HIT"], color="#d62728", lw=1.2, ls="--", zorder=2)
    ax.text(cfg["BDE_HIT"], len(data) - 0.3, f" {cfg['BDE_HIT']:g}",
            color="#d62728", fontsize=fs - 3, ha="left", va="center")

    ax.set_yticks(y)
    ax.set_yticklabels(data[label] if label else data.index.astype(str))
    ax.set_ylim(-0.8, len(data) - 0.2)
    ax.set_xlim(x_min, cfg["BDE_HIT"] + 0.6)
    ax.set_xlabel(f"DFT C–F BDE ({BDE_UNIT})")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)

    # log Ki and tail length as their own columns to the right of the axes
    trans = ax.get_yaxis_transform()
    for column, (title, values) in enumerate((
        (r"log $K_i$", [f"{v:.2f}" for v in data[logki]]),
        (r"$n$ tail C", [f"{int(v)}" for v in data["longest_pf_chain"]]),
    )):
        x_pos = 1.06 + 0.13 * column
        ax.text(x_pos, len(data) - 0.2, title, transform=trans, fontsize=fs - 3,
                ha="center", va="bottom", color="#333333")
        for yi, value in zip(y, values):
            ax.text(x_pos, yi, value, transform=trans, fontsize=fs - 3,
                    ha="center", va="center", color="#333333")

    handles = [plt.Line2D([], [], marker="D", ls="none", ms=7,
                          markerfacecolor=FAMILY_COLORS[f],
                          markeredgecolor="white", label=f)
               for f in ("non-PFCA", "PFCA family") if (data["family"] == f).any()]
    ax.legend(handles=handles, frameon=False, ncol=2, loc="lower center",
              bbox_to_anchor=(0.5, 1.01))
    _save(fig, "F6_shortlist_ranked", cfg, out_dir)


def figure_landscape(all_df, a1, cfg, out_dir):
    """Shortlist placed on the dual-objective landscape."""
    bde, logki = cfg["BDE_COL"], cfg["LOGKI_COL"]
    if bde not in all_df.columns or logki not in all_df.columns:
        warnings.warn("BDE or log Ki column missing; landscape figure skipped.")
        return
    fs = cfg["fs"]
    fig, ax = plt.subplots(figsize=cfg["FIGSIZE"])

    ax.scatter(all_df[logki], all_df[bde], s=12, color="#cccccc",
               alpha=0.7, linewidths=0, label="all DFT-evaluated", zorder=1)

    rest = a1[~a1["in_shortlist"]]
    ax.scatter(rest[logki], rest[bde], s=26, color="#9ecae1", alpha=0.9,
               linewidths=0, label="hit, not head-tail", zorder=2)

    for family, sub in a1[a1["in_shortlist"]].groupby("family"):
        ax.scatter(sub[logki], sub[bde], s=54, marker="D",
                   color=FAMILY_COLORS.get(family, "#333333"),
                   edgecolor="white", linewidths=0.6, label=family, zorder=3)


    ax.axhline(cfg["BDE_HIT"], color="#d62728", lw=1.0, ls="--")
    ax.axvline(cfg["LOGKI_HIT"], color="#2ca02c", lw=1.0, ls="--")
    if cfg["ZOOM_TO_HITS"]:
        ax.set_xlim(cfg["LOGKI_HIT"] - 0.12, float(a1[logki].max()) + 0.75)
        ax.set_ylim(float(a1[bde].min()) - 1.2, cfg["BDE_HIT"] + 0.8)

    short = a1[a1["in_shortlist"]]
    if cfg["LABEL_SHORTLIST"] and cfg["LABEL_COL"] in short and len(short):
        place_labels(ax, short[logki].to_numpy(), short[bde].to_numpy(),
                     [str(v) for v in short[cfg["LABEL_COL"]]], fs)

    ax.set_xlabel(r"log $K_i$")
    ax.set_ylabel(f"DFT C–F BDE ({BDE_UNIT})")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    _save(fig, "F5_shortlist_landscape", cfg, out_dir)


def figure_composition(a1, cfg, out_dir):
    fs = cfg["fs"]
    counts = (a1.groupby(["head_class", "architecture"]).size()
              .unstack(fill_value=0)
              .reindex(index=CLASS_ORDER, fill_value=0)
              .reindex(columns=ARCH_ORDER, fill_value=0))
    fig, ax = plt.subplots(figsize=cfg["FIGSIZE"])
    bottom = np.zeros(len(counts))
    for arch in ARCH_ORDER:
        vals = counts[arch].to_numpy()
        if not vals.any():
            continue
        ax.bar(range(len(counts)), vals, bottom=bottom, width=0.62,
               color=ARCH_COLORS[arch], label=arch)
        for i, (v, b) in enumerate(zip(vals, bottom)):
            if v:
                ax.text(i, b + v / 2, str(int(v)), ha="center", va="center",
                        fontsize=fs - 3, color="white")
        bottom += vals
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels(counts.index, rotation=15, ha="right")
    ax.set_xlabel("strongest head group present")
    ax.set_ylabel("dual-objective hits")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    _save(fig, "F3_head_group_composition", cfg, out_dir)


def figure_tail(a1, cfg, out_dir):
    logki = cfg["LOGKI_COL"]
    if logki not in a1.columns:
        return
    fs = cfg["fs"]
    fig, ax = plt.subplots(figsize=cfg["FIGSIZE"])
    for arch in ARCH_ORDER:
        sub = a1[a1["architecture"] == arch]
        if sub.empty:
            continue
        ax.scatter(sub["longest_pf_chain"], sub[logki], s=34,
                   color=ARCH_COLORS[arch], alpha=0.85,
                   linewidths=0.4, edgecolor="white", label=arch)
    ax.axvline(cfg["MIN_TAIL"] - 0.5, color="#999999", lw=1.0, ls="--")
    chains = a1["longest_pf_chain"].astype(int)
    ax.set_xticks(np.arange(chains.min(), chains.max() + 1))
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlabel("longest contiguous perfluorinated chain (carbons)")
    ax.set_ylabel(r"log $K_i$")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    _save(fig, "F4_tail_length_vs_logki", cfg, out_dir)


def draw_gallery(a1: pd.DataFrame, cfg: dict, out_dir: Path) -> pd.DataFrame:
    """Every hit on paginated sheets, one architecture group per sheet run.

    Structures are rendered larger and fewer per page than the main-text panel
    so that the fluorine labels stay legible at supplementary-figure scale.
    """
    scope = cfg["GALLERY_SCOPE"]
    data = a1 if scope == "all" else a1[~a1["in_shortlist"]]
    if data.empty:
        return pd.DataFrame()

    gallery_cfg = dict(cfg)
    gallery_cfg["PANEL_IMG"] = cfg["GALLERY_IMG"]
    gallery_cfg["ATOM_FONT_SIZE"] = cfg["GALLERY_FONT"]

    folder = out_dir / cfg["GALLERY_SUBDIR"]
    folder.mkdir(parents=True, exist_ok=True)
    for stale in folder.glob("S_gallery_*"):
        stale.unlink()

    bde, logki = cfg["BDE_COL"], cfg["LOGKI_COL"]
    label = cfg["LABEL_COL"] if cfg["LABEL_COL"] in data else None
    ncols, nrows = cfg["GALLERY_NCOLS"], cfg["GALLERY_NROWS"]
    per_page = ncols * nrows
    fs = cfg["fs"]

    rows, page = [], 0
    for architecture in ARCH_ORDER:
        group = data[data["architecture"] == architecture]
        if group.empty:
            continue
        group = group.sort_values(bde).reset_index(drop=True)
        n_pages = int(np.ceil(len(group) / per_page))

        for chunk in range(n_pages):
            page += 1
            part = group.iloc[chunk * per_page:(chunk + 1) * per_page]
            # a partial page gets a shorter sheet rather than blank rows
            rows_used = int(np.ceil(len(part) / ncols))
            page_w, page_h = cfg["GALLERY_PAGESIZE"]
            fig, axes = plt.subplots(
                rows_used, ncols,
                figsize=(page_w, page_h * rows_used / nrows),
            )
            axes = np.atleast_1d(axes).ravel()
            for ax in axes:
                ax.axis("off")

            heading = architecture
            if n_pages > 1:
                heading += f"  ({chunk + 1} of {n_pages})"
            fig.suptitle(f"{heading}  —  {len(group)} molecules",
                         fontsize=fs + 1,
                         color=ARCH_COLORS.get(architecture, "#333333"),
                         y=1 - 0.012 * nrows / rows_used)

            for slot, (_, row) in enumerate(part.iterrows()):
                ax = axes[slot]
                image = _mol_image(row["molecule"], gallery_cfg,
                                   fragment_c=row.get(cfg["FRAGMENT_COL"], ""))
                if image is None:
                    continue
                ax.imshow(image)
                name = str(row[label]) if label else ""
                ax.set_title(name, fontsize=fs - 2, color="#333333", pad=1)
                ax.text(0.5, -0.02,
                        f"BDE {row[bde]:.1f} · log $K_i$ {row[logki]:.2f}" + "\n"
                        + f"{row['head_class']} · {int(row['n_tails'])} tail(s)"
                        + f" · longest {int(row['longest_pf_chain'])} C",
                        transform=ax.transAxes, ha="center", va="top",
                        fontsize=fs - 4, color="#444444", linespacing=1.25)
                rows.append({"page": page, "slot": slot,
                             "architecture": architecture,
                             "label": name, "molecule": row["molecule"]})

            top = 1 - 0.06 * nrows / rows_used
            fig.subplots_adjust(hspace=0.42, wspace=0.03,
                                top=top, bottom=0.03 * nrows / rows_used,
                                left=0.02, right=0.98)
            for ext in ("pdf", "png"):
                fig.savefig(folder / f"S_gallery_p{page:02d}.{ext}",
                            dpi=cfg["DPI"], transparent=False)
            plt.close(fig)

    print(f"wrote {page} gallery pages to {folder}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #


def run(*, all_al_results=None, settings=None):
    cfg = dict(DEFAULTS)
    cfg.update(settings or {})
    _apply_style(cfg["fs"])
    out_dir = Path(cfg["OUTPUT_DIR"])

    if all_al_results is None:
        path = find_al_results_csv(cfg)
        print(f"AL results table: {path}")
        all_al_results = pd.read_csv(path)

    evaluated = all_al_results.drop_duplicates(subset=[cfg["ID_COL"]])
    hits = evaluated[evaluated[cfg["HIT_COL"]].astype(bool)].copy()
    print(f"{len(all_al_results)} DFT calculations on {len(evaluated)} unique "
          f"molecules ({len(all_al_results) - len(evaluated)} selected in more "
          f"than one cycle); {len(hits)} dual-objective hits")

    a1 = audit(hits, cfg)
    n_amph = int(a1["is_amphiphile"].sum())
    shortlist = a1[a1["in_shortlist"]]
    families = shortlist["family"].value_counts()

    print("\narchitecture:")
    print(a1["architecture"].value_counts()
          .reindex(ARCH_ORDER, fill_value=0).to_string())
    print(f"\namphiphilic (head + at least one tail): {n_amph}")
    print(f"head-tail shortlist: {len(shortlist)}")
    if len(families):
        print(families.to_string())
    if len(shortlist):
        cols = [c for c in (cfg["LABEL_COL"], "head_class", "longest_pf_chain",
                            "family", cfg["BDE_COL"], cfg["LOGKI_COL"])
                if c in shortlist]
        print("\nshortlist:")
        print(shortlist[cols].round(2).to_string(index=False))

    a2 = (a1.groupby(["architecture", "family", "head_class"])
          .size().rename("n").reset_index())

    stages = [(cfg["CASCADE_TOP_LABEL"], len(all_al_results), "#cccccc"),
              ("dual-objective hits", len(a1), "#9ecae1"),
              ("amphiphilic", n_amph, "#6baed6"),
              ("head-tail architecture", len(shortlist), "#2171b5")]
    if cfg["POOL_SIZE"]:
        stages.insert(0, ("screened pool", int(cfg["POOL_SIZE"]), "#eeeeee"))
    for family in ("non-PFCA", "PFCA family"):
        if family in families:
            stages.append((f"   {family}", int(families[family]),
                           FAMILY_COLORS[family]))

    figure_funnel(stages, cfg, out_dir)
    panel_index = figure_shortlist_panel(shortlist, cfg, out_dir)
    figure_shortlist(shortlist, cfg, out_dir)
    figure_landscape(evaluated, a1, cfg, out_dir)
    figure_composition(a1, cfg, out_dir)
    figure_tail(a1, cfg, out_dir)

    gallery = pd.DataFrame()
    if cfg["DRAW_GALLERY"]:
        gallery = draw_gallery(a1, cfg, out_dir)

    index = pd.DataFrame()
    if cfg["DRAW_STRUCTURES"]:
        index = draw_structures(a1, cfg, out_dir, panel_index=panel_index)

    if cfg["SAVE"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        a1.to_csv(out_dir / "A1_hit_amphiphile_audit.csv", index=False)
        a2.to_csv(out_dir / "A2_counts_by_architecture.csv", index=False)
        if panel_index is not None and len(panel_index):
            panel_index.to_csv(out_dir / "A6_panel_index.csv", index=False)
        shortlist.to_csv(out_dir / "A4_shortlist.csv", index=False)
        pd.DataFrame([{"stage": s[0].strip(), "n": s[1]} for s in stages]).to_csv(
            out_dir / "A5_cascade.csv", index=False)
        if len(index):
            index.to_csv(out_dir / "A3_structure_files.csv", index=False)
        if len(gallery):
            gallery.to_csv(out_dir / "A7_gallery_index.csv", index=False)
        print(f"\ntables written to {out_dir}")

    return {"audit": a1, "counts": a2, "shortlist": shortlist,
            "cascade": stages, "structures": index, "gallery": gallery}