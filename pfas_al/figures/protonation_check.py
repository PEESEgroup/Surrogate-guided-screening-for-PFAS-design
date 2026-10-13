"""Does the neutral-form log Ki change any hit call? (SI)

log Ki is computed from the molecular volume of the neutral structure. At
environmental pH a carboxylic acid is deprotonated and an aliphatic amine is
protonated, so for those molecules the species whose volume matters is charged.
This recomputes log Ki for the ionized form and reports whether any molecule
crosses the hit threshold as a result.

Outputs
-------
Q1  per molecule: ionizable groups found, neutral and ionized log Ki, the shift
Q2  summary: how many molecules ionize, how many change hit status
F1  paired neutral -> ionized log Ki for the molecules that ionize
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
    "OUTPUT_DIR": "data/ablation_studies/protonation_check",
    "ID_COL": "molecule",
    "LOGKI_COL": "log_Ki_plot",
    "BDE_COL": "dft_bde",
    "HIT_COL": "is_dual_objective_hit",
    "LABEL_COL": "mol_id",
    "SCOPE": "hits",            # "hits" or "all"
    "LOGKI_HIT": -3.0,
    "BDE_HIT": 106.5,
    # structure panel
    "DRAW_STRUCTURES": True,
    "PANEL_NCOLS": 3,
    "PANEL_CELL": (3.2, 2.8),
    "PANEL_IMG": (640, 540),
    "ATOM_FONT_SIZE": 32,
    "BOND_LINE_WIDTH": 3.0,
    "PANEL_TRANSPARENT": True,
    "GROUP_COLOR": (0.85, 0.33, 0.10, 0.35),
    "fs": 12,
    "FIGSIZE": (5.4, 4.4),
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

# groups that carry a charge at environmental pH, with the transformation
# applied to the neutral SMILES. Reaction SMARTS are used so the change is
# explicit and auditable rather than string surgery.
IONIZATIONS = [
    ("carboxylic acid -> carboxylate", -1,
     "[CX3:1](=[OX1:2])[OX2H1:3]>>[C:1](=[O:2])[O-:3]"),
    ("sulfonic acid -> sulfonate", -1,
     "[SX4:1](=[OX1:2])(=[OX1:3])[OX2H1:4]>>[S:1](=[O:2])(=[O:3])[O-:4]"),
    ("phosphonic acid -> phosphonate", -1,
     "[PX4:1](=[OX1:2])([OX2H1:3])>>[P:1](=[O:2])([O-:3])"),
    ("aliphatic amine -> ammonium", +1,
     "[NX3;H2,H1,H0;!$(N[#6]=[O,N,S]);!$(N[SX4]);!$(N[#6]=[#6]);!$([N+]):1]"
     ">>[N+;H1:1]"),
]


def _apply_style(fs):
    plt.rcParams.update(STYLE)
    plt.rcParams.update({
        "font.size": fs, "axes.labelsize": fs, "axes.titlesize": fs,
        "xtick.labelsize": fs - 2, "ytick.labelsize": fs - 2,
        "legend.fontsize": fs - 2,
    })


def find_al_results_csv(cfg):
    if cfg.get("AL_RESULTS_CSV"):
        return Path(cfg["AL_RESULTS_CSV"])
    root = Path(cfg["SOURCE_COLLECTIONS_DIR"])
    hits = sorted(root.glob(cfg["AL_RESULTS_GLOB"])) if root.exists() else []
    if not hits:
        raise FileNotFoundError(f"no {cfg['AL_RESULTS_GLOB']} under {root}")
    return max(hits, key=lambda p: p.stat().st_mtime)


# --------------------------------------------------------------------------- #
# ionization
# --------------------------------------------------------------------------- #


def ionize(smiles: str):
    """Apply every matching ionization once per site.

    Returns (ionized SMILES or None, list of group names, net formal charge).
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, [], 0

    applied = []
    for name, _, smarts in IONIZATIONS:
        reaction = AllChem.ReactionFromSmarts(smarts)
        if reaction is None:
            continue
        # apply repeatedly: a diacid ionizes at both sites
        changed = True
        while changed:
            changed = False
            products = reaction.RunReactants((mol,))
            if not products:
                break
            candidate = products[0][0]
            try:
                Chem.SanitizeMol(candidate)
            except Exception:
                break
            if Chem.MolToSmiles(candidate) == Chem.MolToSmiles(mol):
                break
            mol = candidate
            applied.append(name)
            changed = True

    if not applied:
        return None, [], 0
    return Chem.MolToSmiles(mol), sorted(set(applied)), Chem.GetFormalCharge(mol)


def recompute(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    from pfas_al.descriptors import compute_log_ki

    rows = []
    for _, row in frame.iterrows():
        smiles = row[cfg["ID_COL"]]
        ionized, groups, charge = ionize(smiles)
        entry = {
            "molecule": smiles,
            "ionized_smiles": ionized,
            "ionizable_groups": "; ".join(groups),
            "formal_charge": charge,
            "logki_neutral": row[cfg["LOGKI_COL"]],
        }
        for column in (cfg["LABEL_COL"], cfg["BDE_COL"], cfg["HIT_COL"]):
            if column in frame.columns:
                entry[column] = row[column]
        entry["logki_ionized"] = (
            compute_log_ki(ionized) if ionized else np.nan
        )
        entry["shift"] = entry["logki_ionized"] - entry["logki_neutral"]
        from rdkit import Chem as _Chem

        parsed = _Chem.MolFromSmiles(smiles)
        entry["already_charged"] = bool(
            parsed is not None
            and any(a.GetFormalCharge() for a in parsed.GetAtoms())
        )
        rows.append(entry)
    return pd.DataFrame(rows)


def hit_changes(q1: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Hit status under each log Ki, for molecules that ionize."""
    ionizing = q1[q1["ionized_smiles"].notna()].copy()
    if ionizing.empty:
        return ionizing

    bde_ok = ionizing[cfg["BDE_COL"]] < cfg["BDE_HIT"]
    ionizing["hit_neutral"] = bde_ok & (ionizing["logki_neutral"] > cfg["LOGKI_HIT"])
    ionizing["hit_ionized"] = bde_ok & (ionizing["logki_ionized"] > cfg["LOGKI_HIT"])
    ionizing["status_change"] = ionizing["hit_neutral"] != ionizing["hit_ionized"]
    return ionizing


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #


def ionizable_atoms(mol, ionized_smiles=None) -> list:
    """Atoms the ionization reactions actually match.

    Taken from each reaction's own reactant template, so the highlight is by
    construction the site the transformation acts on. Comparing neutral and
    ionized structures directly does not work: canonical atom ordering differs
    between them, so the indices do not correspond.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    idx = set()
    for _, _, smarts in IONIZATIONS:
        reaction = AllChem.ReactionFromSmarts(smarts)
        if reaction is None or reaction.GetNumReactantTemplates() != 1:
            continue
        template = reaction.GetReactantTemplate(0)
        for hit in mol.GetSubstructMatches(template):
            idx.update(hit)
            # include the hydrogens' heavy-atom neighbours for a readable blob
            for i in hit:
                atom = mol.GetAtomWithIdx(i)
                if atom.GetSymbol() in ("N", "O", "P", "S"):
                    idx.update(n.GetIdx() for n in atom.GetNeighbors()
                               if n.GetSymbol() != "C")
    return sorted(idx)


def _mol_image(smiles, cfg, ionized_smiles=None):
    """Rendered molecule, transparent, ionizable group highlighted."""
    import io

    from PIL import Image
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    rdDepictor.Compute2DCoords(mol)
    rdDepictor.StraightenDepiction(mol)
    atoms = ionizable_atoms(mol, ionized_smiles)
    colors = {a: cfg["GROUP_COLOR"] for a in atoms}

    width, height = cfg["PANEL_IMG"]
    try:
        drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    except Exception:
        warnings.warn("RDKit Cairo backend unavailable; structure panel skipped")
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
        drawer, mol, highlightAtoms=atoms or None,
        highlightAtomColors=colors or None,
    )
    drawer.FinishDrawing()
    return np.asarray(Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA"))


def figure_structures(ionizing, cfg, out_dir):
    """The ionizable molecules themselves, captioned with the shift."""
    if ionizing.empty or not cfg["DRAW_STRUCTURES"]:
        return
    fs = cfg["fs"]
    data = ionizing.sort_values("logki_neutral").reset_index(drop=True)
    ncols = min(cfg["PANEL_NCOLS"], len(data))
    nrows = int(np.ceil(len(data) / ncols))
    cell_w, cell_h = cfg["PANEL_CELL"]

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(cell_w * ncols, cell_h * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")

    for i, row in data.iterrows():
        image = _mol_image(row["molecule"], cfg,
                           ionized_smiles=row.get("ionized_smiles"))
        if image is None:
            return
        ax = axes[i]
        ax.imshow(image)
        verdict = "unchanged" if not row["status_change"] else "STATUS CHANGES"
        ax.set_title(row["ionizable_groups"].replace("; ", "\n"),
                     fontsize=fs - 4, color="#b35a1f", pad=3)
        ax.text(0.5, -0.03,
                rf"log $K_i$  {row['logki_neutral']:.2f} $\rightarrow$ "
                rf"{row['logki_ionized']:.2f}   ($\Delta$ {row['shift']:+.3f})"
                + "\n" + f"hit {verdict}",
                transform=ax.transAxes, ha="center", va="top",
                fontsize=fs - 3,
                color="#333333" if not row["status_change"] else "#d62728",
                linespacing=1.3)

    fig.subplots_adjust(hspace=0.5, wspace=0.05)
    if cfg["SAVE"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"F1_ionizable_structures.{ext}",
                        dpi=cfg["DPI"], transparent=cfg["PANEL_TRANSPARENT"])
        print("saved F1_ionizable_structures")
    plt.show() if cfg["SHOW"] else plt.close(fig)


def figure_paired(ionizing, cfg, out_dir):
    if ionizing.empty:
        print("no ionizable molecules; figure skipped")
        return
    fs = cfg["fs"]
    fig, ax = plt.subplots(figsize=cfg["FIGSIZE"])

    order = ionizing.sort_values("logki_neutral").reset_index(drop=True)
    y = np.arange(len(order))
    for i, row in order.iterrows():
        colour = "#d62728" if row["status_change"] else "#999999"
        ax.plot([row["logki_neutral"], row["logki_ionized"]], [i, i],
                color=colour, lw=1.2, zorder=1)
    ax.scatter(order["logki_neutral"], y, s=34, color="#2171b5",
               label="neutral", zorder=3)
    ax.scatter(order["logki_ionized"], y, s=34, color="#e6853a",
               label="ionized", zorder=3)
    ax.axvline(cfg["LOGKI_HIT"], color="#2ca02c", lw=1.2, ls="--")

    # rows are identified by the group that ionizes, not by an internal id
    ax.set_yticks(y)
    ax.set_yticklabels(
        [g.replace("carboxylic acid -> carboxylate", "COOH")
          .replace("sulfonic acid -> sulfonate", "SO$_3$H")
          .replace("phosphonic acid -> phosphonate", "PO$_3$H")
          .replace("aliphatic amine -> ammonium", "amine")
          .replace("; ", " + ")
         for g in order["ionizable_groups"]],
        fontsize=fs - 3,
    )
    ax.set_xlabel(r"log $K_i$")
    ax.set_ylim(-0.8, len(order) - 0.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01))

    if cfg["SAVE"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"F2_protonation_shift.{ext}", dpi=cfg["DPI"])
        print("saved F2_protonation_shift")
    plt.show() if cfg["SHOW"] else plt.close(fig)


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

    frame = all_al_results.drop_duplicates(subset=[cfg["ID_COL"]])
    if cfg["SCOPE"] == "hits":
        frame = frame[frame[cfg["HIT_COL"]].astype(bool)]
    frame = frame.dropna(subset=[cfg["LOGKI_COL"], cfg["BDE_COL"]])
    print(f"checking {len(frame)} molecules ({cfg['SCOPE']})")

    q1 = recompute(frame, cfg)
    ionizing = hit_changes(q1, cfg)

    pre_charged = int(q1.get("already_charged", pd.Series(dtype=bool)).sum())
    if pre_charged:
        print(f"{pre_charged} molecule(s) already carry a formal charge in the "
              "source SMILES; their neutral-form log Ki was never neutral")
    n_ion = int(q1["ionized_smiles"].notna().sum())
    print(f"\n{n_ion} of {len(q1)} carry an ionizable group")
    if n_ion:
        print(q1[q1["ionized_smiles"].notna()]["ionizable_groups"]
              .value_counts().to_string())
        shift = ionizing["shift"].dropna()
        if len(shift):
            print(f"\nlog Ki shift on ionization: mean {shift.mean():+.3f}, "
                  f"range {shift.min():+.3f} to {shift.max():+.3f}")
        changed = int(ionizing["status_change"].sum())
        print(f"hit status changes: {changed} of {len(ionizing)}")
        if changed:
            cols = [c for c in (cfg["LABEL_COL"], "logki_neutral",
                                "logki_ionized", "hit_neutral", "hit_ionized")
                    if c in ionizing]
            print(ionizing[ionizing["status_change"]][cols]
                  .round(3).to_string(index=False))

    q2 = pd.DataFrame([{
        "n_checked": len(q1),
        "n_ionizable": n_ion,
        "mean_shift": ionizing["shift"].mean() if n_ion else np.nan,
        "n_status_change": int(ionizing["status_change"].sum()) if n_ion else 0,
        "logki_cutoff": cfg["LOGKI_HIT"],
        "scope": cfg["SCOPE"],
    }])

    figure_structures(ionizing, cfg, out_dir)
    figure_paired(ionizing, cfg, out_dir)

    if cfg["SAVE"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        q1.to_csv(out_dir / "Q1_per_molecule.csv", index=False)
        q2.to_csv(out_dir / "Q2_summary.csv", index=False)
        print(f"\ntables written to {out_dir}")

    return {"per_molecule": q1, "summary": q2, "ionizing": ionizing}