"""Train in memory on procedural signals or user-supplied records."""
import argparse
import copy
from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import Windows
from .loss import masked_loss
from .model import NyTRL


@dataclass(frozen=True)
class Schedule:
    epochs: int
    batch_size: int
    train_windows: int
    valid_windows: int


DEMO = Schedule(1, 2, 24, 6)
MANUSCRIPT = Schedule(100, 1024, 40960, 10240)


def _epoch(model, loader, device, rescale, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, active = 0., False
    with torch.set_grad_enabled(training):
        for observation, mask in loader:
            active |= bool(mask.any())
            x, m = observation.to(device), mask.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = masked_loss(model(x), x, m, rescale=rescale)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite reconstruction loss.")
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item() * x.size(0)
    if not active:
        raise ValueError("All sampled masks are empty. Increase the window count or inspect the data.")
    return total / len(loader.dataset)


def fit(folder=None, schedule=DEMO, seed=0, device="cpu",
        mask_source="regenerate", mask_seed=0, rescale=False):
    """Select the lowest validation loss in memory. No files are written."""
    if schedule == MANUSCRIPT and folder is None:
        raise ValueError("The manuscript schedule requires --field PATH.")
    torch.manual_seed(seed)
    train = Windows(folder, "train", schedule.train_windows, seed, mask_source, mask_seed)
    valid = Windows(folder, "valid", schedule.valid_windows, seed, mask_source, mask_seed)
    batches = DataLoader(train, batch_size=schedule.batch_size)
    validation = DataLoader(valid, batch_size=schedule.batch_size)
    model = NyTRL().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.99),
                                 eps=1e-8, weight_decay=1e-4)
    policy = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min",
                                                        patience=10, factor=0.5)
    minimum = math.inf
    best = None
    for epoch in range(schedule.epochs):
        train.draw(epoch)
        _epoch(model, batches, device, rescale, optimizer)
        # Keep validation starts fixed for comparison across epochs.
        value = _epoch(model, validation, device, rescale)
        policy.step(value)
        if value < minimum:
            minimum = value
            best = copy.deepcopy(model.state_dict())
    if best is None:
        raise ValueError("Training requires at least one epoch.")
    model.load_state_dict(best)
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field", type=Path, metavar="PATH",
                        help="Folder of train_*.npz and valid_*.npz records. "
                             "Omit to generate toy signals in memory.")
    parser.add_argument("--schedule", choices=("demo", "manuscript"), default="demo")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mask-seed", type=int, default=0)
    parser.add_argument("--mask-source", choices=("regenerate", "mask", "archived_mask"),
                        default="regenerate")
    parser.add_argument("--rescale", action="store_true",
                        help="Use the source utility's (coefficient + 1) / 2 convention.")
    for option in ("epochs", "batch-size", "train-windows", "valid-windows"):
        parser.add_argument("--" + option, type=int)
    args = parser.parse_args()
    if args.field is None and args.schedule == "manuscript":
        parser.error("--schedule manuscript requires --field PATH.")
    if args.field is None and args.mask_source != "regenerate":
        parser.error("Stored masks require --field PATH.")
    defaults = MANUSCRIPT if args.schedule == "manuscript" else DEMO
    values = vars(defaults).copy()
    for key in values:
        override = getattr(args, key)
        if override is not None:
            if override < 1:
                parser.error("Schedule values must be positive.")
            values[key] = override
    if min(args.seed, args.mask_seed) < 0:
        parser.error("Seeds must be non-negative.")
    if args.device == "cpu" and args.schedule == "demo":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.field is None:
        print("Demo only: using procedural toy signals generated in memory.")
    fit(args.field, Schedule(**values), args.seed, args.device, args.mask_source,
        args.mask_seed, args.rescale)
    print("Training and validation complete. No model or predictions were saved.")


if __name__ == "__main__":
    main()
