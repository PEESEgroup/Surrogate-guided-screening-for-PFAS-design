"""Evaluate models (Finetuning_for_PFAS_substitution.ipynb, cells 29, 30, 31, 32, 33, 34, 35, 37, 38, 39)."""


def run(*, test_df, settings=None):
    settings = {} if settings is None else dict(settings)
    from pfas_al.data import BDEFragmentDataset
    from pfas_al.models import BDEFragmentModel
    from pfas_al.paths import ProjectPaths
    from torch_geometric.loader import DataLoader
    from IPython.display import display
    from tqdm.auto import tqdm
    import os
    import gc
    import numpy as np
    import pandas as pd
    import torch
    from scipy.stats import spearmanr, pearsonr

    paths = settings.get("paths", ProjectPaths())
    AL_BASE_DIR = settings.get("AL_BASE_DIR", paths.root)
    OUTPUT_DIR = settings.get("OUTPUT_DIR", os.path.join(AL_BASE_DIR, "figures"))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    N_MODELS = settings.get("N_MODELS", 5)
    MAX_CYCLE = settings.get("MAX_CYCLE", 10)
    FINAL_CYCLE = settings.get("FINAL_CYCLE", 10)
    BDE_THRESHOLD = settings.get("BDE_THRESHOLD", 106.5)

    def get_checkpoint_path(cycle, model_number):
        """
        Parameters
        ----------
        cycle : int
            0 means the original pretrained model.
            1–9 means the model after the corresponding AL cycle.

        model_number : int
            Ensemble member from 1 to 5.

        Returns
        -------
        path : str
            Path to the model checkpoint.
        """
        return str(paths.checkpoint(cycle, model_number))

    missing_checkpoints = []
    print("Checking model checkpoints...\n")
    for cycle in range(MAX_CYCLE + 1):
        print(f"Cycle {cycle}:")
        for model_number in range(1, N_MODELS + 1):
            checkpoint_path = get_checkpoint_path(cycle, model_number)
            exists = os.path.exists(checkpoint_path)
            print(f"  Member {model_number}: {('FOUND' if exists else 'MISSING')}")
            if not exists:
                print(f"    {checkpoint_path}")
                missing_checkpoints.append(checkpoint_path)
        print()
    if missing_checkpoints:
        print("=" * 60)
        print(f"WARNING: {len(missing_checkpoints)} checkpoints were not found.")
        print("The analysis will stop to avoid using an incorrect mapping.")
        raise FileNotFoundError("\n".join(missing_checkpoints))
    print("All checkpoints found.")
    required_test_columns = {"molecule", "fragment1", "fragment2", "bde"}
    missing_test_columns = required_test_columns - set(test_df.columns)
    if missing_test_columns:
        raise ValueError(f"test_df is missing columns: {missing_test_columns}")
    test_eval_df = test_df.reset_index(drop=True).copy()
    test_eval_df["test_row_id"] = np.arange(len(test_eval_df))
    y_true = test_eval_df["bde"].to_numpy(dtype=float)
    print(f"Test bond records : {len(test_eval_df):,}")
    print(f"Test molecules    : {test_eval_df['molecule'].nunique():,}")
    print(f"DFT BDE range     : {y_true.min():.2f}–{y_true.max():.2f} kcal/mol")

    @torch.no_grad()
    def predict_single_model(checkpoint_path):
        """
        Load one checkpoint and predict every bond in test_loader.
        """
        model_eval = BDEFragmentModel().to(device)
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model_eval.load_state_dict(state_dict)
        model_eval.eval()
        predictions = []
        for parent, fragment1, fragment2, targets in test_loader:
            parent = parent.to(device)
            fragment1 = fragment1.to(device)
            fragment2 = fragment2.to(device)
            pred = model_eval(parent, fragment1, fragment2)
            predictions.append(pred.detach().cpu().numpy())
        predictions = np.concatenate(predictions)
        del model_eval
        del state_dict
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        return predictions

    def predict_cycle_ensemble(cycle):
        """
        Generate predictions from all five models for one cycle.

        Returns
        -------
        member_predictions : ndarray
            Shape: [5, number_of_test_bonds]

        ensemble_mean : ndarray
            Mean prediction for each test bond.

        ensemble_std : ndarray
            Sample standard deviation across the five models.
        """
        member_predictions = []
        for model_number in range(1, N_MODELS + 1):
            checkpoint_path = get_checkpoint_path(cycle, model_number)
            print(f"Cycle {cycle} | Ensemble member {model_number}/{N_MODELS}")
            predictions = predict_single_model(checkpoint_path)
            if len(predictions) != len(test_eval_df):
                raise ValueError(
                    f"Prediction length mismatch for Cycle {cycle}, model {model_number}: {len(predictions)} predictions versus {len(test_eval_df)} test rows."
                )
            member_predictions.append(predictions)
        member_predictions = np.stack(member_predictions, axis=0)
        ensemble_mean = member_predictions.mean(axis=0)
        ensemble_std = member_predictions.std(axis=0, ddof=1)
        return (member_predictions, ensemble_mean, ensemble_std)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    test_loader = DataLoader(BDEFragmentDataset(test_df), batch_size=32)
    all_cycle_results = {}
    cycle_metric_rows = []
    for cycle in tqdm(range(MAX_CYCLE + 1)):
        print("\n" + "=" * 65)
        print(f"EVALUATING MODEL AFTER CYCLE {cycle}")
        print("=" * 65)
        member_predictions, ensemble_mean, ensemble_std = predict_cycle_ensemble(cycle)
        member_absolute_errors = np.abs(member_predictions - y_true[None, :])
        member_squared_errors = (member_predictions - y_true[None, :]) ** 2
        member_maes = member_absolute_errors.mean(axis=1)
        member_rmses = np.sqrt(member_squared_errors.mean(axis=1))
        ensemble_residuals = y_true - ensemble_mean
        ensemble_mae = np.mean(np.abs(ensemble_residuals))
        ensemble_rmse = np.sqrt(np.mean(ensemble_residuals**2))
        denominator = np.sum((y_true - y_true.mean()) ** 2)
        ensemble_r2 = 1 - np.sum(ensemble_residuals**2) / denominator
        ensemble_spearman, spearman_p = spearmanr(y_true, ensemble_mean)
        ensemble_pearson, pearson_p = pearsonr(y_true, ensemble_mean)
        all_cycle_results[cycle] = {
            "member_predictions": member_predictions,
            "ensemble_mean": ensemble_mean,
            "ensemble_std": ensemble_std,
            "member_maes": member_maes,
            "member_rmses": member_rmses,
            "ensemble_mae": ensemble_mae,
            "ensemble_rmse": ensemble_rmse,
            "ensemble_r2": ensemble_r2,
            "ensemble_spearman": ensemble_spearman,
            "ensemble_pearson": ensemble_pearson,
        }
        cycle_metric_rows.append(
            {
                "cycle": cycle,
                "member_mae_mean": member_maes.mean(),
                "member_mae_std": member_maes.std(ddof=1),
                "member_rmse_mean": member_rmses.mean(),
                "member_rmse_std": member_rmses.std(ddof=1),
                "ensemble_mae": ensemble_mae,
                "ensemble_rmse": ensemble_rmse,
                "ensemble_r2": ensemble_r2,
                "ensemble_spearman": ensemble_spearman,
                "ensemble_pearson": ensemble_pearson,
            }
        )
        print(f"Member MAE       : {member_maes.mean():.3f} ± {member_maes.std(ddof=1):.3f}")
        print(f"Ensemble MAE     : {ensemble_mae:.3f}")
        print(f"Ensemble RMSE    : {ensemble_rmse:.3f}")
        print(f"Ensemble R²      : {ensemble_r2:.3f}")
        print(f"Ensemble Pearson : {ensemble_pearson:.3f}")
        print(f"Ensemble Spearman: {ensemble_spearman:.3f}")
    cycle_metrics_df = pd.DataFrame(cycle_metric_rows)
    display(cycle_metrics_df)
    cycle_metrics_df.to_csv(
        os.path.join(OUTPUT_DIR, "Figure2_cycle_metrics_0_to_9.csv"), index=False
    )
    final_results = all_cycle_results[FINAL_CYCLE]
    final_mean = final_results["ensemble_mean"]
    final_std = final_results["ensemble_std"]
    bond_results = test_eval_df.copy()
    bond_results["predicted_bde"] = final_mean
    bond_results["ensemble_std"] = final_std
    bond_results["residual"] = bond_results["bde"] - bond_results["predicted_bde"]
    bond_results["absolute_error"] = np.abs(bond_results["residual"])
    bond_results["low_bde"] = bond_results["bde"] < BDE_THRESHOLD
    bond_results.to_csv(
        os.path.join(OUTPUT_DIR, f"Figure2_AL{FINAL_CYCLE}_bond_predictions.csv"), index=False
    )
    display(bond_results.head())
    true_minimum = (
        bond_results.sort_values(["molecule", "bde"])
        .groupby("molecule", as_index=False)
        .first()[["molecule", "bde"]]
        .rename(columns={"bde": "true_min_bde"})
    )
    predicted_minimum = (
        bond_results.sort_values(["molecule", "predicted_bde"])
        .groupby("molecule", as_index=False)
        .first()[["molecule", "predicted_bde", "ensemble_std"]]
        .rename(columns={"predicted_bde": "predicted_min_bde", "ensemble_std": "predicted_min_std"})
    )
    molecule_results = true_minimum.merge(predicted_minimum, on="molecule", how="inner")
    molecule_results["absolute_error"] = np.abs(
        molecule_results["true_min_bde"] - molecule_results["predicted_min_bde"]
    )
    molecule_results["is_low_bde"] = molecule_results["true_min_bde"] < BDE_THRESHOLD
    molecule_results.to_csv(
        os.path.join(OUTPUT_DIR, f"Figure2_AL{FINAL_CYCLE}_molecule_predictions.csv"), index=False
    )
    print(f"Molecule-level records: {len(molecule_results):,}")
    print(f"True low-BDE molecules: {molecule_results['is_low_bde'].sum():,}")
    uncertainty_df = bond_results[["ensemble_std", "absolute_error"]].dropna().copy()
    uncertainty_df["uncertainty_bin"] = pd.qcut(
        uncertainty_df["ensemble_std"], q=5, duplicates="drop"
    )
    uncertainty_summary = (
        uncertainty_df.groupby("uncertainty_bin", observed=True)
        .agg(
            mean_uncertainty=("ensemble_std", "mean"),
            mean_absolute_error=("absolute_error", "mean"),
            std_absolute_error=("absolute_error", "std"),
            count=("absolute_error", "size"),
        )
        .reset_index()
    )
    uncertainty_summary["sem_absolute_error"] = uncertainty_summary["std_absolute_error"] / np.sqrt(
        uncertainty_summary["count"]
    )
    uncertainty_spearman, uncertainty_spearman_p = spearmanr(
        uncertainty_df["ensemble_std"], uncertainty_df["absolute_error"]
    )
    uncertainty_pearson, uncertainty_pearson_p = pearsonr(
        uncertainty_df["ensemble_std"], uncertainty_df["absolute_error"]
    )
    print(f"Uncertainty–error Spearman correlation: {uncertainty_spearman:.3f}")
    print(f"Uncertainty–error Pearson correlation: {uncertainty_pearson:.3f}")

    def calculate_recovery_curve(true_bde, predicted_bde, threshold):
        """
        Sort molecules by predicted minimum BDE and calculate the
        fraction of true low-BDE molecules recovered as progressively
        more of the test set is screened.
        """
        recovery = pd.DataFrame(
            {"true_bde": np.asarray(true_bde), "predicted_bde": np.asarray(predicted_bde)}
        )
        recovery["is_low_bde"] = recovery["true_bde"] < threshold
        recovery = recovery.sort_values("predicted_bde", ascending=True).reset_index(drop=True)
        number_of_molecules = len(recovery)
        number_of_hits = recovery["is_low_bde"].sum()
        recovery["screened_fraction"] = np.arange(1, number_of_molecules + 1) / number_of_molecules
        if number_of_hits > 0:
            recovery["recovered_fraction"] = recovery["is_low_bde"].cumsum() / number_of_hits
        else:
            recovery["recovered_fraction"] = np.nan
        return recovery

    recovery_curve = calculate_recovery_curve(
        true_bde=molecule_results["true_min_bde"],
        predicted_bde=molecule_results["predicted_min_bde"],
        threshold=BDE_THRESHOLD,
    )
    ten_percent_index = np.argmin(np.abs(recovery_curve["screened_fraction"].to_numpy() - 0.1))
    ten_percent_screened = 100 * recovery_curve.iloc[ten_percent_index]["screened_fraction"]
    ten_percent_recovery = 100 * recovery_curve.iloc[ten_percent_index]["recovered_fraction"]
    print(
        f"At {ten_percent_screened:.1f}% screened, {ten_percent_recovery:.1f}% of low-BDE molecules were recovered."
    )
    return {
        "all_cycle_results": all_cycle_results,
        "bond_results": bond_results,
        "molecule_results": molecule_results,
        "cycle_metrics_df": cycle_metrics_df,
        "uncertainty_summary": uncertainty_summary,
        "recovery_curve": recovery_curve,
        "FINAL_CYCLE": FINAL_CYCLE,
        "MAX_CYCLE": MAX_CYCLE,
        "N_MODELS": N_MODELS,
        "BDE_THRESHOLD": BDE_THRESHOLD,
        "OUTPUT_DIR": OUTPUT_DIR,
    }
