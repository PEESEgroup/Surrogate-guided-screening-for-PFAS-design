"""Weakest predicted bonds, surfactant filtering, LCB and cluster selection."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .chemistry import enumerate_cf_bonds, dedup_by_fragment_pair
from .descriptors import compute_log_ki_fast, count_perfluorinated_carbons, morgan_fp


@dataclass(frozen=True)
class AcquisitionConfig:
    min_log_ki: float = -4.0
    max_log_ki: float = -1.5
    min_ncf: int = 4
    bde_quantile: float = 0.10
    kappa: float = 2.0
    batch_size: int = 50
    seed: int = 42
    use_clustering: bool = True

    def __post_init__(self):
        if not 0 < self.bde_quantile <= 1 or self.batch_size < 1:
            raise ValueError("Require 0 < bde_quantile <= 1 and batch_size >= 1")
        if self.min_log_ki >= self.max_log_ki or self.kappa < 0:
            raise ValueError("Invalid log-Ki interval or negative kappa")


def enumerate_pool(smiles):
    columns = ["molecule", "fragment_c", "fragment_f", "bond_idx", "c_atom_idx", "f_atom_idx"]
    records = [record for smi in dict.fromkeys(smiles) for record in enumerate_cf_bonds(smi)]
    frame = pd.DataFrame(records, columns=columns)
    return dedup_by_fragment_pair(frame) if not frame.empty else frame


def weakest_bonds(scored):
    """Choose by mean BDE before applying LCB; retain bond identity and its sigma."""
    scored = scored.reset_index(drop=True)
    required = {"molecule", "bde_mean", "bde_std"}
    if required - set(scored):
        raise ValueError(f"Missing columns: {sorted(required - set(scored))}")
    if not np.isfinite(scored[["bde_mean", "bde_std"]].to_numpy()).all():
        raise ValueError("Predictions and uncertainties must be finite")
    if (scored.bde_std < 0).any():
        raise ValueError("Uncertainties must be nonnegative")
    indices = scored.groupby("molecule", sort=True).bde_mean.idxmin()
    weakest = scored.loc[indices].copy()
    weakest["n_cf_bonds"] = weakest.molecule.map(scored.groupby("molecule").size())
    return weakest.rename(
        columns={"bde_mean": "min_bde_mean", "bde_std": "weakest_bond_std"}
    ).reset_index(drop=True)


def select_candidates(molecules, config=AcquisitionConfig()):
    """Return (selected, eligible low-BDE candidates), including their LCB scores."""
    frame = molecules.copy()
    if frame.molecule.duplicated().any():
        raise ValueError("Expected exactly one weakest-bond record per molecule")
    # Always use the acquisition estimator, never an accidentally supplied 3-D log Ki.
    frame["log_Ki"] = frame.molecule.map(compute_log_ki_fast)
    frame["nCF"] = frame.molecule.map(count_perfluorinated_carbons)
    valid = frame.loc[
        (frame.log_Ki > config.min_log_ki)
        & (frame.log_Ki < config.max_log_ki)
        & (frame.nCF >= config.min_ncf)
    ].copy()
    threshold = valid.min_bde_mean.quantile(config.bde_quantile)
    candidates = valid.loc[valid.min_bde_mean <= threshold].copy()
    candidates["lcb"] = candidates.min_bde_mean - config.kappa * candidates.weakest_bond_std
    candidates = candidates.sort_values("lcb", kind="stable").reset_index(drop=True)
    if candidates.empty:
        candidates["cluster"] = pd.Series(dtype=int)
        return candidates.copy(), candidates
    count = min(config.batch_size, len(candidates))
    if config.use_clustering:
        fps = np.stack([morgan_fp(smi) for smi in candidates.molecule])
        candidates["cluster"] = KMeans(
            n_clusters=count, random_state=config.seed, n_init=10
        ).fit_predict(fps)
        selected = candidates.loc[candidates.groupby("cluster").lcb.idxmin()]
    else:
        candidates["cluster"] = -1
        selected = candidates.head(count)
    # Like the original, collapsed fingerprint clusters can produce fewer than batch_size.
    return selected.reset_index(drop=True), candidates
