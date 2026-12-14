"""Training loop. One identical budget for every subset."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import numpy as np

from . import metrics as M

__all__ = ["RunResult", "train_and_evaluate", "evaluate", "set_seed", "pick_device"]


def pick_device(requested: str = "auto") -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def set_seed(seed: int) -> None:
    """Seed every RNG the run touches."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # MPS draws from the global torch generator, so manual_seed covers it.


@dataclass
class RunResult:
    accuracy: float = float("nan")
    macro_f1: float = float("nan")
    top3: float = float("nan")
    eer: float = float("nan")
    val_accuracy: float = float("nan")
    chance: float = float("nan")
    train_seconds: float = 0.0
    eval_seconds: float = 0.0
    n_parameters: int = 0
    n_train: int = 0
    n_test: int = 0
    epochs_run: int = 0
    final_train_loss: float = float("nan")
    #: Per-epoch (train_acc, test_acc) when track_history=True. The gap between
    #: them is what distinguishes "this subset carries less information" from
    #: "this subset has too many input dimensions for the training set".
    history: list = field(default_factory=list, repr=False)
    confusion: np.ndarray | None = field(default=None, repr=False)
    test_logits: np.ndarray | None = field(default=None, repr=False)
    test_targets: np.ndarray | None = field(default=None, repr=False)
    #: Cosine-similarity pair scores and genuine/impostor labels, for DET curves.
    verification_scores: np.ndarray | None = field(default=None, repr=False)
    verification_labels: np.ndarray | None = field(default=None, repr=False)


def _loader(x, y, batch_size, shuffle, seed, num_workers=0):
    import torch
    from torch.utils.data import DataLoader

    from .data import ArrayDataset

    ds = ArrayDataset(x, y)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        generator=generator if shuffle else None,
    )


def evaluate(model, loader, device, n_classes: int):
    """Returns (logits, targets, embeddings) as numpy arrays."""
    import torch

    model.eval()
    logits_all, targets_all, embed_all = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            emb = model.embed(xb)
            logits = model.head(emb)
            logits_all.append(logits.float().cpu().numpy())
            embed_all.append(emb.float().cpu().numpy())
            targets_all.append(yb.numpy())
    if not logits_all:
        empty = np.zeros((0, n_classes), dtype=np.float32)
        return empty, np.zeros(0, dtype=np.int64), np.zeros((0, 1), dtype=np.float32)
    return (
        np.concatenate(logits_all),
        np.concatenate(targets_all),
        np.concatenate(embed_all),
    )


def train_and_evaluate(
    model,
    *,
    x_train, y_train,
    x_val, y_val,
    x_test, y_test,
    n_classes: int,
    cfg,
    seed: int,
    is_identification: bool,
    verbose: bool = False,
    track_history: bool = False,
) -> RunResult:
    """Train with a fixed budget, then evaluate on the test partition."""
    import torch
    from torch import nn

    device = pick_device(cfg.device)
    set_seed(seed)

    model = model.to(device)
    result = RunResult(
        n_parameters=model.n_parameters,
        n_train=len(y_train),
        n_test=len(y_test),
        chance=M.chance_level(n_classes),
    )

    train_loader = _loader(x_train, y_train, cfg.batch_size, True, seed, cfg.num_workers)
    val_loader = (
        _loader(x_val, y_val, cfg.batch_size, False, seed, cfg.num_workers)
        if len(y_val) else None
    )
    test_loader = _loader(x_test, y_test, cfg.batch_size, False, seed, cfg.num_workers)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = cfg.warmup_epochs * steps_per_epoch

    def lr_at(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + np.cos(np.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_at)

    t0 = time.time()
    step = 0
    last_loss = float("nan")
    for epoch in range(cfg.epochs):
        model.train()
        epoch_loss, n_batches = 0.0, 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            step += 1
            epoch_loss += float(loss.detach().cpu())
            n_batches += 1
        last_loss = epoch_loss / max(1, n_batches)
        result.epochs_run = epoch + 1

        if track_history:
            tr_logits, tr_targets, _ = evaluate(model, train_loader, device, n_classes)
            te_logits, te_targets, _ = evaluate(model, test_loader, device, n_classes)
            result.history.append({
                "epoch": epoch + 1,
                "loss": last_loss,
                "train_acc": M.accuracy(tr_logits, tr_targets),
                "test_acc": M.accuracy(te_logits, te_targets),
            })
            model.train()
        if verbose and (epoch + 1) % max(1, cfg.epochs // 5) == 0:
            print(f"    epoch {epoch + 1}/{cfg.epochs} loss={last_loss:.4f}", flush=True)

    result.train_seconds = time.time() - t0
    result.final_train_loss = last_loss

    t1 = time.time()
    if val_loader is not None:
        v_logits, v_targets, _ = evaluate(model, val_loader, device, n_classes)
        result.val_accuracy = M.accuracy(v_logits, v_targets)

    logits, targets, embeddings = evaluate(model, test_loader, device, n_classes)
    result.eval_seconds = time.time() - t1

    result.accuracy = M.accuracy(logits, targets)
    result.macro_f1 = M.macro_f1(logits, targets)
    result.top3 = M.top_k_accuracy(logits, targets, k=3)
    result.confusion = M.confusion_matrix(logits, targets, n_classes)
    result.test_logits = logits
    result.test_targets = targets

    if is_identification:
        # Verification EER from penultimate embeddings on the test partition.
        # Keep the underlying pair scores too: an EER is a single point on a
        # DET curve, and the curve is what a verification result is normally
        # reported with. Recomputing it later would need the embeddings, which
        # are not persisted.
        scores, labels = M.verification_pairs(embeddings, targets, seed=seed)
        result.eer = M.equal_error_rate(scores, labels)[0]
        result.verification_scores = scores
        result.verification_labels = labels

    return result
