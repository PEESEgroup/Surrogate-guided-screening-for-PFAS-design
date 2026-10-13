"""Readout-only fine-tuning with explicit model/optimizer state."""

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import BDEFragmentDataset, collate_fn
from .inference import load_model


def run_epoch(model, loader, *, device="cpu", optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    with torch.set_grad_enabled(training):
        for parent, first, second, target in loader:
            target = target.to(device)
            if not torch.isfinite(target).all():
                raise ValueError("Training/evaluation requires finite BDE labels")
            prediction = model(parent.to(device), first.to(device), second.to(device))
            loss = torch.nn.functional.l1_loss(prediction, target)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * target.numel()
            count += target.numel()
    if not count:
        raise ValueError("Cannot evaluate an empty dataset")
    return total / count


def finetune(
    train,
    valid,
    checkpoint,
    output,
    *,
    epochs=49,
    batch_size=32,
    learning_rate=5e-4,
    seed=42,
    device="cpu",
):
    """Preserve the original frozen encoder and final-epoch checkpoint policy."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    from .data import assert_disjoint_parents

    assert_disjoint_parents(train=train, valid=valid)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = load_model(checkpoint, device)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.encoder.readout.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.Adam(model.encoder.readout.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min")
    train_loader = DataLoader(
        BDEFragmentDataset(train), batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )
    valid_loader = DataLoader(
        BDEFragmentDataset(valid), batch_size=batch_size, collate_fn=collate_fn
    )
    history = []
    for epoch in range(1, epochs + 1):
        tr = run_epoch(model, train_loader, device=device, optimizer=optimizer)
        va = run_epoch(model, valid_loader, device=device)
        scheduler.step(va)
        history.append({"epoch": epoch, "train_mae": tr, "valid_mae": va})
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output)
    return model, history
