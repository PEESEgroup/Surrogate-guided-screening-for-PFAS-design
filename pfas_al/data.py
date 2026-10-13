"""Validated fragment tables and disjoint parent-molecule splits."""

from itertools import combinations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch

from .graphs import smiles_to_graph


def normalize_fragments(frame):
    """Accept either training or acquisition column names without changing rows."""
    frame = frame.copy()
    aliases = {"fragment_c": "fragment1", "fragment_f": "fragment2", "dft_bde": "bde"}
    frame = frame.rename(columns={k: v for k, v in aliases.items() if v not in frame})
    required = {"molecule", "fragment1", "fragment2"}
    missing = required - set(frame)
    if missing:
        raise ValueError(f"Missing fragment columns: {sorted(missing)}")
    if frame[list(required)].isna().any().any():
        raise ValueError("Molecule and fragment SMILES must not be missing")
    return frame.reset_index(drop=True)


def deduplicate_fragments(frame):
    """Keep the first label for each unordered fragment pair, as in the notebooks."""
    frame = normalize_fragments(frame)
    keys = [tuple(sorted(pair)) for pair in zip(frame.fragment1, frame.fragment2)]
    return frame.loc[~pd.Series(keys).duplicated().to_numpy()].reset_index(drop=True)


def assert_disjoint_parents(**splits):
    """Reject canonical parent overlap, including alternate SMILES spellings."""
    from rdkit import Chem

    parents = {}
    for name, frame in splits.items():
        values = set()
        for smiles in frame.molecule:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"Invalid parent in {name}: {smiles}")
            values.add(Chem.MolToSmiles(mol, canonical=True))
        parents[name] = values
    for left, right in combinations(parents, 2):
        overlap = parents[left] & parents[right]
        if overlap:
            raise ValueError(f"{left}/{right} parent leakage: {len(overlap)} molecule(s)")


def prepare_splits(base, external, al_rounds=()):
    columns = ["molecule", "fragment1", "fragment2", "bde"]
    cf = base.loc[base.bond_type.eq("C-F")]
    train = deduplicate_fragments(cf.loc[cf["set"].eq("train"), columns])
    valid = deduplicate_fragments(cf.loc[cf["set"].eq("valid"), columns])
    test = deduplicate_fragments(external.loc[external.bond_type.eq("C-F"), columns])
    additions = [normalize_fragments(frame).dropna(subset=["bde"])[columns] for frame in al_rounds]
    if additions:
        train = deduplicate_fragments(pd.concat([train, *additions], ignore_index=True))
    assert_disjoint_parents(train=train, valid=valid, test=test)
    for name, frame in [("train", train), ("valid", valid), ("test", test)]:
        if frame.empty or not np.isfinite(frame.bde.to_numpy(dtype=float)).all():
            raise ValueError(f"{name} requires nonempty, finite BDE labels")
    return train, valid, test


class BDEFragmentDataset(Dataset):
    """Cache graphs while accepting both historical fragment-column schemas."""

    def __init__(self, df):
        self.df = normalize_fragments(df)
        self.cache = {}

    def _get_graph(self, smiles):
        if smiles not in self.cache:
            graph = smiles_to_graph(smiles)
            if graph is None or graph.num_nodes == 0:
                raise ValueError(f"Invalid SMILES: {smiles}")
            self.cache[smiles] = graph
        return self.cache[smiles].clone()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        return (
            *(self._get_graph(row[column]) for column in ("molecule", "fragment1", "fragment2")),
            torch.tensor(row.get("bde", float("nan")), dtype=torch.float),
        )


def collate_fn(batch):
    parents, first, second, targets = zip(*batch)
    return (
        Batch.from_data_list(parents),
        Batch.from_data_list(first),
        Batch.from_data_list(second),
        torch.stack(targets),
    )
