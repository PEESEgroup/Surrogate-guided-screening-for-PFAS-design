"""One acquisition round, with the selecting checkpoint cycle explicit."""

from pfas_al.paths import ProjectPaths
from pfas_al.acquisition import AcquisitionConfig


def run(
    *,
    paths=ProjectPaths(),
    round_number=10,
    checkpoint_cycle=10,
    members=range(1, 6),
    config=AcquisitionConfig(),
    device="cpu",
):
    import pandas as pd
    from pfas_al.acquisition import enumerate_pool, weakest_bonds, select_candidates
    from pfas_al.inference import predict_ensemble

    pool = pd.read_csv(paths.pool(round_number))
    smiles_column = "SMILES" if "SMILES" in pool else "molecule"
    bonds = enumerate_pool(pool[smiles_column].dropna().unique())
    checkpoints = [paths.checkpoint(checkpoint_cycle, member) for member in members]
    scored, _ = predict_ensemble(bonds, checkpoints, device=device, ddof=0)
    selected, candidates = select_candidates(weakest_bonds(scored), config)
    selected.insert(0, "mol_id", [f"AL{round_number}_{i:03d}" for i in range(len(selected))])
    destination = paths.selection(round_number)
    destination.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(destination, index=False)
    return {"selected_df": selected, "candidates": candidates, "pool_bonds_df": scored}
