"""Literature similarity (Plotting.ipynb, cell 10)."""


def run(*, all_al_results, settings=None):
    settings = {} if settings is None else dict(settings)
    from pfas_al.paths import ProjectPaths
    import re
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.colors import (
        TwoSlopeNorm,
        ListedColormap,
        LinearSegmentedColormap,
        BoundaryNorm,
        Normalize,
    )
    from matplotlib.cm import ScalarMappable
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    from scipy.cluster.hierarchy import linkage, leaves_list
    from scipy.spatial.distance import squareform

    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import rdFingerprintGenerator
    except ImportError as exc:
        raise ImportError(
            "RDKit is required. Install it in Colab with: %pip install rdkit"
        ) from exc
    paths = settings.get("paths", ProjectPaths())
    LITERATURE_CSV = settings.get(
        "LITERATURE_CSV", paths.root / "literature" / "literature_molecules_with_DFT_BDE.csv"
    )
    OUTPUT_DIR = settings.get("OUTPUT_DIR", LITERATURE_CSV.parent / "figures_v1")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BDE_CUTOFF = settings.get("BDE_CUTOFF", 106.5)
    KI_CUTOFF = settings.get("KI_CUTOFF", -3.0)
    FINGERPRINT_RADIUS = settings.get("FINGERPRINT_RADIUS", 2)
    FINGERPRINT_BITS = settings.get("FINGERPRINT_BITS", 2048)
    SIMILARITY_PERCENTILE_CAP = settings.get("SIMILARITY_PERCENTILE_CAP", 99)
    settings.get("SIMILARITY_VMAX", 0.5)
    BEST_MATCH_LOW_PERCENTILE = settings.get("BEST_MATCH_LOW_PERCENTILE", 5)
    FONT_SIZE = settings.get("FONT_SIZE", 19)
    TEXT = settings.get("TEXT", "black")
    SIMILARITY_CMAP = settings.get(
        "SIMILARITY_CMAP",
        LinearSegmentedColormap.from_list(
            "Purples_soft", plt.get_cmap("Purples")(np.linspace(0.0, 1.0, 256))
        ),
    )
    BEST_MATCH_CMAP = settings.get(
        "BEST_MATCH_CMAP",
        LinearSegmentedColormap.from_list(
            "Teal_soft", plt.get_cmap("BuGn")(np.linspace(0.0, 1.0, 256))
        ),
    )
    BDE_CMAP = settings.get("BDE_CMAP", "RdBu")
    KI_CMAP = settings.get("KI_CMAP", "coolwarm")
    CYCLE_CMAP = settings.get("CYCLE_CMAP", ListedColormap(plt.get_cmap("tab10").colors[:10]))
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.sf": "Arial",
            "mathtext.default": "it",
            "font.size": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "xtick.labelsize": FONT_SIZE,
            "ytick.labelsize": FONT_SIZE,
            "axes.titlesize": FONT_SIZE,
            "legend.fontsize": FONT_SIZE,
            "figure.titlesize": FONT_SIZE,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    def find_column(frame, candidates, required=True):
        lookup = {re.sub("[^a-z0-9]", "", str(c).lower()): c for c in frame.columns}
        for candidate in candidates:
            key = re.sub("[^a-z0-9]", "", candidate.lower())
            if key in lookup:
                return lookup[key]
        if required:
            raise KeyError(f"Missing column: {candidates}\nAvailable: {list(frame.columns)}")
        return None

    def canonical_smiles(value):
        mol = Chem.MolFromSmiles(str(value).strip())
        if mol is None:
            raise ValueError(f"Invalid SMILES: {value}")
        return Chem.MolToSmiles(mol, isomericSmiles=True)

    def join_unique(values):
        return "; ".join(dict.fromkeys((str(v) for v in values if pd.notna(v))))

    audit = []

    def prepare(frame, name, bde_candidates, ki_candidates, cycle_values=None, collapse=True):
        smi_col = find_column(frame, ["molecule", "SMILES", "canonical_smiles"])
        bde_col = find_column(frame, bde_candidates)
        ki_col = find_column(frame, ki_candidates)
        id_col = find_column(frame, ["query_id", "mol_id", "molecule_id"], required=False)
        label_col = find_column(frame, ["Compound / label", "compound_name"], required=False)
        data = pd.DataFrame(
            {
                "smiles": frame[smi_col],
                "bde": pd.to_numeric(frame[bde_col], errors="coerce"),
                "ki": pd.to_numeric(frame[ki_col], errors="coerce"),
            }
        )
        data["source_id"] = frame[id_col].astype("string") if id_col else ""
        data["label"] = frame[label_col].astype("string") if label_col else ""
        if cycle_values is not None:
            data["cycle"] = np.asarray(cycle_values)
        valid_id = data.smiles.notna() & data.smiles.astype(str).str.strip().ne("")
        missing_id_rows = int((~valid_id).sum())
        data = data.loc[valid_id].copy()
        data["smiles"] = data.smiles.map(canonical_smiles)
        data = data.replace([np.inf, -np.inf], np.nan)
        spread = data.groupby("smiles").ki.agg(lambda x: x.max() - x.min())
        if (spread > 1e-06).any():
            raise ValueError(f"{name}: inconsistent log Ki values for duplicate molecules.")
        if collapse:
            agg_kwargs = dict(
                bde=("bde", "min"),
                ki=("ki", "first"),
                source_id=("source_id", join_unique),
                label=("label", join_unique),
            )
            if "cycle" in data.columns:
                agg_kwargs["cycle"] = ("cycle", "min")
            data = data.groupby("smiles", as_index=False).agg(**agg_kwargs)
        else:
            data = data.reset_index(drop=True)
        missing = data[["bde", "ki"]].isna().any(axis=1)
        excluded = int(missing.sum())
        data = data.loc[~missing].reset_index(drop=True)
        if data.empty:
            raise ValueError(f"{name}: no complete records.")
        data["dual_hit"] = (data.bde < BDE_CUTOFF) & (data.ki > KI_CUTOFF)
        audit.append(
            {
                "cohort": name,
                "unique_complete_molecules": len(data),
                "missing_SMILES_rows": missing_id_rows,
                "missing_property_molecules": excluded,
                "BDE_column": bde_col,
                "log_Ki_column": ki_col,
            }
        )
        return data

    lit = prepare(pd.read_csv(LITERATURE_CSV), "Literature", ["dft_bde"], ["Calculated log Ki"])
    al_source = all_al_results.copy()
    cycle_col = find_column(al_source, ["cycle", "AL_cycle"])
    cycle_text = al_source[cycle_col].astype(str).str.strip()
    cycle = pd.to_numeric(cycle_text, errors="coerce").fillna(
        pd.to_numeric(
            cycle_text.str.extract("(?i)^(?:AL|cycle)[ _-]*(\\d+)$", expand=False), errors="coerce"
        )
    )
    if cycle.isna().any() or (cycle % 1 != 0).any():
        raise ValueError("Unrecognized AL cycle labels.")
    al_mask = cycle.between(1, 10)
    al = prepare(
        al_source.loc[al_mask],
        "AL1–AL10",
        ["dft_bde"],
        ["log_Ki_plot", "log_Ki", "calculated_log_Ki"],
        cycle_values=cycle.loc[al_mask].to_numpy(),
        collapse=False,
    )
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=FINGERPRINT_RADIUS, fpSize=FINGERPRINT_BITS, includeChirality=True
    )

    def fingerprints(frame):
        return [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in frame.smiles]

    lit_fp = fingerprints(lit)
    al_fp = fingerprints(al)

    def within_similarity(fps):
        matrix = np.eye(len(fps))
        for i in range(1, len(fps)):
            values = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
            matrix[i, :i] = values
            matrix[:i, i] = values
        return matrix

    def structural_order(fps):
        if len(fps) < 3:
            return np.arange(len(fps))
        distance = 1.0 - within_similarity(fps)
        np.fill_diagonal(distance, 0.0)
        condensed = squareform(distance, checks=False)
        tree = linkage(condensed, method="average", optimal_ordering=True)
        return leaves_list(tree)

    row_order = structural_order(lit_fp)
    col_order = np.lexsort((al["bde"].to_numpy(), al["cycle"].to_numpy()))
    similarity = np.array([DataStructs.BulkTanimotoSimilarity(fp, al_fp) for fp in lit_fp])
    similarity = similarity[np.ix_(row_order, col_order)]
    lit = lit.iloc[row_order].reset_index(drop=True)
    al = al.iloc[col_order].reset_index(drop=True)
    n_lit, n_al = similarity.shape
    all_bde = np.r_[lit.bde, al.bde]
    all_ki = np.r_[lit.ki, al.ki]
    bde_min = min(5 * np.floor(all_bde.min() / 5), BDE_CUTOFF - 1)
    bde_max = max(5 * np.ceil(all_bde.max() / 5), BDE_CUTOFF + 1)
    ki_min = min(np.floor(all_ki.min()), KI_CUTOFF - 1)
    ki_max = max(np.ceil(all_ki.max()), KI_CUTOFF + 1)
    bde_norm = TwoSlopeNorm(vmin=bde_min, vcenter=BDE_CUTOFF, vmax=bde_max)
    ki_norm = TwoSlopeNorm(vmin=ki_min, vcenter=KI_CUTOFF, vmax=ki_max)
    similarity_vmax = float(np.percentile(similarity, SIMILARITY_PERCENTILE_CAP))
    similarity_vmax = max(similarity_vmax, float(similarity.min()) + 1e-06)
    best_sim = similarity.max(axis=1)
    best_al_idx = similarity.argmax(axis=1)
    best_vmin = float(np.percentile(best_sim, BEST_MATCH_LOW_PERCENTILE))
    best_vmax = float(best_sim.max())
    if best_vmax <= best_vmin:
        best_vmin = float(best_sim.min())
    best_match_norm = Normalize(vmin=best_vmin, vmax=best_vmax)

    def display_label(row, position):
        name = str(row.label).strip()
        name = name.replace("Dynax^{TM}", "Dynax™")
        name = re.sub("\\s*\\(novel\\)", "", name, flags=re.IGNORECASE)
        if " — " in name:
            name = name.split(" — ", 1)[0].strip()
        if not name:
            raise ValueError("Missing literature compound name.")
        if name in {"ECF sulfonamide amino-carboxylate", "ECF sulfonamide dimethylammonium"}:
            mol = Chem.MolFromSmiles(row.smiles)
            if mol is None:
                raise ValueError(f"Invalid structure for {name}")
            tail_carbons = sum(
                (
                    atom.GetAtomicNum() == 6
                    and any((neighbor.GetAtomicNum() == 9 for neighbor in atom.GetNeighbors()))
                    for atom in mol.GetAtoms()
                )
            )
            if tail_carbons not in (4, 5, 6):
                raise ValueError(f"Unexpected ECF homologue: C{tail_carbons}")
            name = f"C{tail_carbons} {name}"
        return name

    row_labels = [display_label(row, i) for i, row in lit.iterrows()]
    figure_height = max(12.5, 0.235 * n_lit + 2.6) * 1.6
    label_font = FontProperties(family="STIXGeneral", size=12)
    max_name_inches = max(
        (TextPath((0, 0), name, prop=label_font).get_extents().width / 72 for name in row_labels)
    )
    figure_width = max(15.0, (max_name_inches + 0.4) / 0.307)
    figure_width *= 1.2
    name_font = FontProperties(family="STIXGeneral", size=17)
    full_name_width = max(
        (TextPath((0, 0), name, prop=name_font).get_extents().width / 72 for name in row_labels)
    )
    figure_width = max(figure_width, (full_name_width + 0.3) / 0.362)
    fig = plt.figure(figsize=(figure_width, figure_height), dpi=300)
    actual_name_font = FontProperties(family="Arial", size=FONT_SIZE)
    actual_name_width = max(
        (
            TextPath((0, 0), name, prop=actual_name_font).get_extents().width / 72
            for name in row_labels
        )
    )
    matrix_left = max(0.47, actual_name_width / figure_width + 0.21)
    matrix_bottom = 0.155
    matrix_width = 0.99 - matrix_left
    matrix_height = 0.63
    track_width = 0.026
    track_gap = 0.009
    n_side_tracks = 4
    side_block_width = n_side_tracks * track_width + (n_side_tracks - 1) * track_gap
    side_left = matrix_left - side_block_width - 0.028
    side_positions = [side_left + i * (track_width + track_gap) for i in range(3)]
    best_match_x = side_left + 3 * (track_width + track_gap)
    ax_main = fig.add_axes([matrix_left, matrix_bottom, matrix_width, matrix_height])
    ax_labels = fig.add_axes([0.005, matrix_bottom, side_left - 0.02, matrix_height])
    side_axes = [
        fig.add_axes([x, matrix_bottom, track_width, matrix_height]) for x in side_positions
    ]
    ax_best_match = fig.add_axes([best_match_x, matrix_bottom, track_width, matrix_height])
    top_row_height = 0.036
    top_row_gap = 0.017
    top_base = matrix_bottom + matrix_height + 0.010
    top_positions_bottom_up = [top_base + i * (top_row_height + top_row_gap) for i in range(4)]
    y_hit, y_ki, y_bde, y_cycle = top_positions_bottom_up
    top_axes = [
        fig.add_axes([matrix_left, y_bde, matrix_width, top_row_height]),
        fig.add_axes([matrix_left, y_ki, matrix_width, top_row_height]),
        fig.add_axes([matrix_left, y_hit, matrix_width, top_row_height]),
    ]
    ax_cycle_top = fig.add_axes([matrix_left, y_cycle, matrix_width, top_row_height])
    im = ax_main.imshow(
        similarity,
        cmap=SIMILARITY_CMAP,
        vmin=0,
        vmax=similarity_vmax,
        origin="upper",
        aspect="auto",
        interpolation="nearest",
        rasterized=True,
    )
    ax_main.set_xticks([])
    ax_main.set_yticks([])
    for spine in ax_main.spines.values():
        spine.set_visible(False)
    for y in np.arange(0.5, n_lit - 0.5, 1):
        ax_main.axhline(y, color="white", linewidth=0.25, alpha=0.65)
    cycle_vals = al["cycle"].to_numpy()
    cycle_bounds = np.arange(0.5, 11.5, 1)
    cycle_norm = BoundaryNorm(cycle_bounds, CYCLE_CMAP.N)
    ax_cycle_top.imshow(
        cycle_vals[None, :],
        cmap=CYCLE_CMAP,
        norm=cycle_norm,
        origin="upper",
        aspect="auto",
        interpolation="nearest",
        rasterized=True,
    )
    ax_cycle_top.set_xticks([])
    ax_cycle_top.set_yticks([])
    for spine in ax_cycle_top.spines.values():
        spine.set_visible(False)
    ax_cycle_top.text(
        -0.015,
        0.5,
        "AL Cycle",
        transform=ax_cycle_top.transAxes,
        ha="right",
        va="center",
        fontsize=FONT_SIZE,
        color=TEXT,
    )
    cycle_ids = sorted(set((int(c) for c in cycle_vals)))
    boundaries = []
    for c in cycle_ids:
        idx = np.flatnonzero(cycle_vals == c)
        center = float(idx.mean())
        ax_cycle_top.text(
            center,
            0,
            str(c),
            ha="center",
            va="center",
            fontsize=FONT_SIZE,
            color="white",
            path_effects=[pe.withStroke(linewidth=2.0, foreground="black")],
        )
        if idx.max() < n_al - 1:
            boundaries.append(idx.max() + 0.5)
    for ax in [ax_main] + top_axes:
        for b in boundaries:
            ax.axvline(b, color="white", linewidth=0.6, alpha=0.85, zorder=5)
    fig.text(
        matrix_left + matrix_width / 2,
        y_cycle + top_row_height + 0.010,
        "",
        fontweight="bold",
        ha="center",
        va="center",
        fontsize=FONT_SIZE,
        color=TEXT,
    )
    ax_labels.set_xlim(0, 1)
    ax_labels.set_ylim(n_lit - 0.5, -0.5)
    ax_labels.axis("off")
    for i, label in enumerate(row_labels):
        ax_labels.text(1, i, label, ha="right", va="center", fontsize=FONT_SIZE, color=TEXT)
    ax_labels.text(
        1,
        1.035,
        "Literature PFAS",
        fontweight="bold",
        transform=ax_labels.transAxes,
        ha="right",
        va="bottom",
        fontsize=FONT_SIZE,
        color=TEXT,
    )
    SIDE_CELL_GAP = settings.get("SIDE_CELL_GAP", 0.12)

    def draw_spaced_side_track(axis, values, cmap, norm):
        from matplotlib.collections import PolyCollection

        values = np.asarray(values, dtype=float).ravel()
        half_height = (1.0 - SIDE_CELL_GAP) / 2.0
        boxes = [
            [
                (-0.5, i - half_height),
                (0.5, i - half_height),
                (0.5, i + half_height),
                (-0.5, i + half_height),
            ]
            for i in range(len(values))
        ]
        cells = PolyCollection(
            boxes,
            array=values,
            cmap=cmap,
            norm=norm if norm is not None else Normalize(0, 1),
            edgecolors="none",
            linewidths=0,
            antialiaseds=False,
        )
        axis.add_collection(cells)
        axis.set_facecolor("white")
        axis.set_xlim(-0.5, 0.5)
        axis.set_ylim(len(values) - 0.5, -0.5)
        axis.set_aspect("auto")
        return cells

    hit_cmap = ListedColormap(["#F1F2F3", "#252525"])
    track_specs = [
        ("DFT C-F BDE", "bde", BDE_CMAP, bde_norm),
        ("$\\log K_i$", "ki", KI_CMAP, ki_norm),
        ("Hit", "dual_hit", hit_cmap, None),
    ]
    LABEL_OFFSET_PTS = settings.get("LABEL_OFFSET_PTS", -14)
    for j, (label, column, cmap, norm) in enumerate(track_specs):
        left_values = lit[column].to_numpy(dtype=float)[:, None]
        upper_values = al[column].to_numpy(dtype=float)[None, :]
        kwargs = dict(
            cmap=cmap, origin="upper", aspect="auto", interpolation="nearest", rasterized=True
        )
        if norm is None:
            kwargs.update(vmin=0, vmax=1)
        else:
            kwargs["norm"] = norm
        draw_spaced_side_track(side_axes[j], left_values, cmap, norm)
        if column == "dual_hit":
            top_axes[j].set_facecolor("#F1F2F3")
            top_axes[j].set_xlim(-0.5, n_al - 0.5)
            top_axes[j].set_ylim(0, 1)
            for hit_column in np.flatnonzero(al["dual_hit"].to_numpy()):
                top_axes[j].axvspan(
                    hit_column - 0.5,
                    hit_column + 0.5,
                    ymin=0.08,
                    ymax=0.92,
                    color="#252525",
                    linewidth=0,
                )
        else:
            top_axes[j].imshow(upper_values, **kwargs)
        for axis in [side_axes[j], top_axes[j]]:
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        side_label = "DFT C-F\nBDE" if column == "bde" else label
        side_axes[j].annotate(
            side_label,
            xy=(0.5, 0),
            xycoords="axes fraction",
            xytext=(0, LABEL_OFFSET_PTS),
            textcoords="offset points",
            rotation=90,
            ha="center",
            va="top",
            fontsize=FONT_SIZE,
            color=TEXT,
            annotation_clip=False,
        )
        top_axes[j].text(
            -0.015,
            0.5,
            label,
            transform=top_axes[j].transAxes,
            ha="right",
            va="center",
            fontsize=FONT_SIZE,
            color=TEXT,
        )
    draw_spaced_side_track(ax_best_match, best_sim, BEST_MATCH_CMAP, best_match_norm)
    ax_best_match.set_xticks([])
    ax_best_match.set_yticks([])
    for spine in ax_best_match.spines.values():
        spine.set_visible(False)
    ax_best_match.annotate(
        "Best",
        xy=(0.5, 0),
        xycoords="axes fraction",
        xytext=(0, LABEL_OFFSET_PTS),
        textcoords="offset points",
        rotation=90,
        ha="center",
        va="top",
        fontsize=FONT_SIZE,
        color=TEXT,
        annotation_clip=False,
    )
    legend_span_left = 0.025
    legend_span_right = 0.985
    legend_span_width = legend_span_right - legend_span_left
    n_colorbars = 4
    colorbar_slot = legend_span_width / n_colorbars
    colorbar_height = 0.014
    colorbar_y = 0.055
    bar_width = colorbar_slot * 0.76
    slot_pad = colorbar_slot * 0.12
    cax_similarity = fig.add_axes(
        [legend_span_left + 0 * colorbar_slot + slot_pad, colorbar_y, bar_width, colorbar_height]
    )
    cax_best = fig.add_axes(
        [legend_span_left + 1 * colorbar_slot + slot_pad, colorbar_y, bar_width, colorbar_height]
    )
    cax_bde = fig.add_axes(
        [legend_span_left + 2 * colorbar_slot + slot_pad, colorbar_y, bar_width, colorbar_height]
    )
    cax_ki = fig.add_axes(
        [legend_span_left + 3 * colorbar_slot + slot_pad, colorbar_y, bar_width, colorbar_height]
    )
    cb_similarity = fig.colorbar(
        im,
        cax=cax_similarity,
        orientation="horizontal",
        ticks=[0, similarity_vmax / 2, similarity_vmax],
    )
    cb_similarity.ax.set_xticklabels(["0", f"{similarity_vmax / 2:.2f}", f"{similarity_vmax:.2f}+"])
    cb_similarity.set_label("Tanimoto similarity", fontsize=FONT_SIZE, labelpad=12)
    cb_best = fig.colorbar(
        ScalarMappable(norm=best_match_norm, cmap=BEST_MATCH_CMAP),
        cax=cax_best,
        orientation="horizontal",
        ticks=[best_vmin, (best_vmin + best_vmax) / 2, best_vmax],
    )
    cb_best.ax.set_xticklabels(
        [f"{best_vmin:.2f}", f"{(best_vmin + best_vmax) / 2:.2f}", f"{best_vmax:.2f}"]
    )
    cb_best.set_label("Best-match similarity", fontsize=FONT_SIZE, labelpad=12)
    cb_bde = fig.colorbar(
        ScalarMappable(norm=bde_norm, cmap=BDE_CMAP),
        cax=cax_bde,
        orientation="horizontal",
        ticks=[bde_min, BDE_CUTOFF, bde_max],
    )
    cb_bde.set_label("DFT C-F BDE " + "(kcal mol$^{-1}$)", fontsize=FONT_SIZE, labelpad=12)
    cb_ki = fig.colorbar(
        ScalarMappable(norm=ki_norm, cmap=KI_CMAP),
        cax=cax_ki,
        orientation="horizontal",
        ticks=[ki_min, KI_CUTOFF, ki_max],
    )
    cb_ki.set_label("$\\log K_i$", fontsize=FONT_SIZE, labelpad=12)
    for cb in [cb_similarity, cb_best, cb_bde, cb_ki]:
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=3, labelsize=FONT_SIZE)
    from matplotlib.text import Text

    fig.canvas.draw()
    for text_artist in fig.findobj(match=Text):
        text_artist.set_fontfamily("Arial")
        text_artist.set_fontsize(FONT_SIZE)
    fig.canvas.draw()
    stem = "Figure_5_structural_similarity"
    for extension in ["pdf", "svg", "png"]:
        fig.savefig(
            OUTPUT_DIR / f"{stem}.{extension}", dpi=600, bbox_inches=None, facecolor="white"
        )
    lit_export = lit.copy()
    lit_export.insert(0, "heatmap_row", np.arange(1, n_lit + 1))
    lit_export["figure_label"] = row_labels
    lit_export["best_AL_similarity"] = best_sim
    lit_export["best_AL_smiles"] = al["smiles"].to_numpy()[best_al_idx]
    lit_export["best_AL_source_id"] = al["source_id"].to_numpy()[best_al_idx]
    lit_export["best_AL_cycle"] = al["cycle"].to_numpy()[best_al_idx]
    al_export = al.copy()
    al_export.insert(0, "heatmap_column", np.arange(1, n_al + 1))
    lit_export.to_csv(OUTPUT_DIR / f"{stem}_literature_rows.csv", index=False)
    al_export.to_csv(OUTPUT_DIR / f"{stem}_AL_columns.csv", index=False)
    pd.DataFrame(
        similarity,
        index=[f"row_{i + 1:03d}" for i in range(n_lit)],
        columns=[f"col_{i + 1:03d}" for i in range(n_al)],
    ).to_csv(OUTPUT_DIR / f"{stem}_matrix.csv")
    pd.DataFrame(audit).to_csv(OUTPUT_DIR / f"{stem}_cohort_audit.csv", index=False)
    (OUTPUT_DIR / f"{stem}_methods.txt").write_text(
        f"Rows: unique literature molecules. Columns: AL1–AL10 DFT-evaluated molecules.\nMolecular identities: canonical isomeric SMILES; charge states preserved.\nFingerprints: Morgan radius {FINGERPRINT_RADIUS}, {FINGERPRINT_BITS} bits, chirality included.\nSimilarity: fingerprint Tanimoto coefficient.\nLiterature rows ordered using average-linkage clustering of 1 minus Tanimoto similarity with optimal leaf ordering. AL columns are grouped into contiguous blocks by cycle, then sorted by increasing minimum available DFT BDE within each cycle. All annotation tracks follow the same molecular order.\nBDE: minimum available bond value per molecule. Equivalent bond coverage must be checked before interpreting both cohorts as molecular minima.\nLiterature and AL BDEs both use the dft_bde column (DFT values).\nProperty color scales are shared across cohorts, centered at BDE 106.5 kcal/mol and calculated log Ki -3.0. Each half of each diverging scale is linear; slopes may differ.\nRed indicates lower BDE or higher log Ki.\nBlack Hit cells indicate BDE <106.5 and calculated log Ki >-3.0.\nMain heatmap color scale (colorbar labeled 'Tanimoto similarity') is capped at the {SIMILARITY_PERCENTILE_CAP}th percentile of observed values ({similarity_vmax:.3f}) rather than 1.0, to preserve contrast in the typical range; cells above this value are shown at full saturation.\nThe 'Best match' track / 'Best-match similarity' colorbar reports, per literature molecule, the single highest Tanimoto similarity to any AL1-10 molecule, colored on its own scale ({best_vmin:.3f}-{best_vmax:.3f}) rather than the main heatmap's scale, since row-wise maxima are systematically higher than typical cell values. Matched molecule identity is exported in the literature-rows CSV as best_AL_smiles / best_AL_source_id / best_AL_cycle.\nStructural similarity does not establish a shared reaction mechanism.\n",
        encoding="utf-8",
    )
    plt.show()
    return {"fig": fig}