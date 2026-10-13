"""Literature predict (SMILES_to_structure_and_BDE_for_experimental.ipynb, cell 9)."""


def run(*, LITERATURE_DIR, PREDICTION_OUTPUT, literature_input_df, settings=None):
    settings = {} if settings is None else dict(settings)
    from IPython.display import display
    import numpy as np
    import pandas as pd
    from tqdm.auto import tqdm
    import torch
    from torch.utils.data import DataLoader
    from pfas_al.chemistry import enumerate_cf_bonds
    from pfas_al.chemistry import dedup_by_fragment_pair
    from pfas_al.paths import ProjectPaths

    records = []
    for _, row in tqdm(
        literature_input_df.iterrows(),
        total=len(literature_input_df),
        desc="Enumerating literature CF2/CF3 C-F bonds",
    ):
        records.extend(enumerate_cf_bonds(row["molecule"]))
    pool_bonds_df = pd.DataFrame(records)
    if pool_bonds_df.empty:
        raise ValueError("No eligible CF2/CF3 C-F bonds were generated.")
    pool_bonds_df = dedup_by_fragment_pair(pool_bonds_df)
    pool_bonds_df = pool_bonds_df.drop_duplicates(
        subset=["molecule", "fragment_c", "fragment_f"]
    ).reset_index(drop=True)
    print(f"Unique eligible C-F bond records: {len(pool_bonds_df)}")
    print(f"Literature parent molecules represented: {pool_bonds_df['molecule'].nunique()}")
    from pfas_al.data import BDEFragmentDataset
    from pfas_al.models import BDEFragmentModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = settings.get("paths", ProjectPaths())
    MODEL_DIRECTORY = settings.get("MODEL_DIRECTORY", paths.round_dir(10) / "checkpoints")
    ensemble_models = []
    for model_number in range(1, 6):
        model = BDEFragmentModel().to(device)
        checkpoint_path = MODEL_DIRECTORY / f"bde_finetuned_{model_number}.pt"
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
        model.eval()
        ensemble_models.append(model)
    print(f"Loaded {len(ensemble_models)} ensemble models on {device}")
    from pfas_al.data import collate_fn

    pool_dataset = BDEFragmentDataset(pool_bonds_df)
    pool_loader = DataLoader(pool_dataset, batch_size=256, shuffle=False, collate_fn=collate_fn)
    all_predictions = []
    for model_number, model in enumerate(ensemble_models, start=1):
        predictions = []
        with torch.no_grad():
            for parent, fragment_1, fragment_2, _ in tqdm(
                pool_loader, desc=f"Inference model {model_number}"
            ):
                parent = parent.to(device)
                fragment_1 = fragment_1.to(device)
                fragment_2 = fragment_2.to(device)
                prediction = model(parent, fragment_1, fragment_2)
                predictions.append(prediction.cpu().numpy())
        all_predictions.append(np.concatenate(predictions))
    all_predictions = np.stack(all_predictions)
    pool_bonds_df["bde_mean"] = all_predictions.mean(axis=0)
    pool_bonds_df["bde_std"] = all_predictions.std(axis=0)
    weakest_indices = pool_bonds_df.groupby("molecule")["bde_mean"].idxmin()
    weakest_bonds_df = (
        pool_bonds_df.loc[
            weakest_indices,
            [
                "molecule",
                "fragment_c",
                "fragment_f",
                "bond_idx",
                "c_atom_idx",
                "f_atom_idx",
                "bde_mean",
                "bde_std",
            ],
        ]
        .rename(columns={"bde_mean": "min_bde_mean", "bde_std": "weakest_bond_std"})
        .reset_index(drop=True)
    )
    molecule_statistics_df = (
        pool_bonds_df.groupby("molecule").agg(n_cf_bonds=("bde_mean", "count")).reset_index()
    )
    literature_prediction_df = (
        literature_input_df.merge(molecule_statistics_df, on="molecule", how="inner")
        .merge(weakest_bonds_df, on="molecule", how="inner")
        .sort_values("query_id")
        .reset_index(drop=True)
    )
    output_columns = [
        "query_id",
        "Paper",
        "Compound / label",
        "molecule",
        "fragment_c",
        "fragment_f",
        "bond_idx",
        "c_atom_idx",
        "f_atom_idx",
        "n_cf_bonds",
        "min_bde_mean",
        "weakest_bond_std",
    ]
    optional_columns = ["Calculated log Ki", "n fluorocarbons", "Class / family"]
    for column in optional_columns:
        if column in literature_prediction_df.columns:
            output_columns.append(column)
    literature_prediction_df[output_columns].to_csv(PREDICTION_OUTPUT, index=False)
    not_predicted_df = literature_input_df[
        ~literature_input_df["molecule"].isin(literature_prediction_df["molecule"])
    ].copy()
    if len(not_predicted_df) > 0:
        not_predicted_df.to_csv(
            LITERATURE_DIR / "literature_no_eligible_CF2_CF3_bond.csv", index=False
        )
    print(f"\nPredicted literature molecules: {len(literature_prediction_df)}")
    print(f"No eligible CF2/CF3 bond: {len(not_predicted_df)}")
    print(f"\nSaved:\n{PREDICTION_OUTPUT}")
    display(literature_prediction_df[output_columns])
    return {
        "literature_prediction_df": literature_prediction_df,
        "PREDICTION_OUTPUT": PREDICTION_OUTPUT,
    }
