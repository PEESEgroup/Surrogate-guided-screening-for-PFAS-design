"""Construct training data and fine-tune the original five checkpoint members."""

from pathlib import Path

from pfas_al.paths import ProjectPaths


def load_splits(*, paths=ProjectPaths(), completed_round=10, filter_al_labels=True):
    """Retain the historical AL-label filter; expose it rather than applying it silently."""
    import pandas as pd
    from pfas_al.data import prepare_splits
    from pfas_al.descriptors import compute_log_ki, count_perfluorinated_carbons

    if completed_round < 0:
        raise ValueError("completed_round must be >= 0")
    labels = []
    for cycle in range(1, completed_round + 1):
        frame = pd.read_csv(paths.labels(cycle))
        if filter_al_labels:
            frame["log_Ki"] = frame.molecule.map(compute_log_ki)
            frame["nCF"] = frame.molecule.map(count_perfluorinated_carbons)
            frame = frame.loc[(frame.log_Ki > -4.0) & (frame.log_Ki < -1.5) & (frame.nCF >= 4)]
        labels.append(frame)
    return prepare_splits(pd.read_csv(paths.base_bde), pd.read_csv(paths.external_test), labels)


def run(
    *,
    paths=ProjectPaths(),
    completed_round=10,
    members=range(1, 6),
    filter_al_labels=True,
    device="cpu",
    epochs=49,
):
    """Each member starts from its pretrained checkpoint, matching the notebook."""
    import pandas as pd
    from pfas_al.training import finetune

    train, valid, test = load_splits(
        paths=paths, completed_round=completed_round, filter_al_labels=filter_al_labels
    )
    histories = {}
    for member in members:
        output = paths.checkpoint(completed_round, member)
        _, history = finetune(
            train,
            valid,
            paths.checkpoint(0, member),
            output,
            epochs=epochs,
            device=device,
            seed=42 + member - 1,
        )
        histories[member] = history
        pd.DataFrame(history).to_csv(Path(output).with_suffix(".history.csv"), index=False)
    return {"train_df": train, "valid_df": valid, "test_df": test, "histories": histories}


def update_pool(*, paths=ProjectPaths(), completed_round=10):
    """Remove every successfully labelled parent, including labels outside the training filter."""
    import pandas as pd
    from rdkit import Chem

    def canonical(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid pool/label SMILES: {smiles}")
        return Chem.MolToSmiles(mol, canonical=True)

    labelled = set()
    for cycle in range(1, completed_round + 1):
        frame = pd.read_csv(paths.labels(cycle)).dropna(subset=["dft_bde"])
        labelled.update(frame.molecule.map(canonical))
    pool = pd.read_csv(paths.pool(completed_round))
    column = "SMILES" if "SMILES" in pool else "molecule"
    pool = pool.loc[~pool[column].map(canonical).isin(labelled)].reset_index(drop=True)
    destination = paths.pool(completed_round + 1)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pool.to_csv(destination, index=False)
    return pool
