"""ベースライン CNN の学習。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import optim
from tqdm import tqdm

from mnist_pyro.config import (
    BATCH_SIZE,
    CHECKPOINT_DIR,
    CNN_CHECKPOINT,
    CNN_EPOCHS,
    CNN_LR,
    DEVICE,
    SEED,
)
from mnist_pyro.data import get_mnist_loaders
from mnist_pyro.models.cnn import MNISTCNN


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model: MNISTCNN, loader, device: str) -> tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        pred = logits.argmax(dim=-1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / total, loss_sum / total


def train(
    epochs: int = CNN_EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = CNN_LR,
    seed: int = SEED,
    device: str = DEVICE,
    out: Path = CNN_CHECKPOINT,
) -> dict:
    set_seed(seed)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = get_mnist_loaders(batch_size=batch_size, seed=seed)
    model = MNISTCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history: list[dict] = []
    best_val = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        n = 0
        pbar = tqdm(train_loader, desc=f"CNN epoch {epoch}/{epochs}", leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            running += loss.item() * y.size(0)
            n += y.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running / n
        val_acc, val_loss = evaluate(model, val_loader, device)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc}
        )
        print(
            f"[CNN] epoch {epoch}: train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    test_acc, test_loss = evaluate(model, test_loader, device)
    payload = {
        "model": "cnn",
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "best_val_acc": best_val,
        "test_acc": test_acc,
        "test_loss": test_loss,
        "history": history,
        "state_dict": model.state_dict(),
    }
    torch.save(payload, out)
    meta = {k: v for k, v in payload.items() if k != "state_dict"}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[CNN] saved {out} (test_acc={test_acc:.4f})")
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train baseline CNN on MNIST (CPU)")
    parser.add_argument("--epochs", type=int, default=CNN_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=CNN_LR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=CNN_CHECKPOINT)
    args = parser.parse_args(argv)
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        out=args.out,
    )


if __name__ == "__main__":
    main()
