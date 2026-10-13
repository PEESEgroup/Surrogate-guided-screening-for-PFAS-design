"""Checkpoint loading and ensemble predictions in input-row order."""

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import BDEFragmentDataset, collate_fn
from .models import BDEFragmentModel


def load_model(path, device="cpu"):
    model = BDEFragmentModel().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


@torch.no_grad()
def predict_ensemble(frame, checkpoints, *, batch_size=256, device="cpu", ddof=0):
    """Return a scored copy and [member, bond] predictions. Acquisition uses ddof=0."""
    checkpoints = list(checkpoints)
    if not checkpoints or not 0 <= ddof < len(checkpoints):
        raise ValueError("Require at least one checkpoint and 0 <= ddof < ensemble size")
    loader = DataLoader(
        BDEFragmentDataset(frame), batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )
    predictions = []
    for path in checkpoints:
        model = load_model(path, device)
        pieces = [
            model(p.to(device), f1.to(device), f2.to(device)).cpu().numpy()
            for p, f1, f2, _ in loader
        ]
        predictions.append(np.concatenate(pieces) if pieces else np.empty(0))
    members = np.stack(predictions)
    result = frame.reset_index(drop=True).copy()
    result["bde_mean"] = members.mean(axis=0)
    result["bde_std"] = members.std(axis=0, ddof=ddof)
    return result, members
