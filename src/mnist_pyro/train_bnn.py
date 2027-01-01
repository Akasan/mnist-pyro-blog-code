"""Pyro BNN（最終層ベイズ）の SVI 学習。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyro
import torch
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
from tqdm import tqdm

from mnist_pyro.config import (
    BATCH_SIZE,
    BNN_CHECKPOINT,
    BNN_EPOCHS,
    BNN_LR,
    CHECKPOINT_DIR,
    DEFAULT_NUM_SAMPLES,
    DEVICE,
    SEED,
)
from mnist_pyro.data import get_mnist_loaders
from mnist_pyro.models.bnn import BayesianMNISTNet, make_guide, predict_bnn


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    pyro.set_rng_seed(seed)


@torch.no_grad()
def evaluate_bnn(model, guide, loader, device: str, num_samples: int = 10) -> float:
    model.eval()
    guide.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = predict_bnn(model, guide, x, num_samples=num_samples)
        correct += (pred.pred == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)


def train(
    epochs: int = BNN_EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = BNN_LR,
    seed: int = SEED,
    device: str = DEVICE,
    out: Path = BNN_CHECKPOINT,
    eval_samples: int = 10,
) -> dict:
    set_seed(seed)
    pyro.clear_param_store()
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = get_mnist_loaders(batch_size=batch_size, seed=seed)
    model = BayesianMNISTNet().to(device)
    guide = make_guide(model)
    # ガイドを初期化するために一度ダミー呼び出し
    x0, y0 = next(iter(train_loader))
    guide(x0.to(device), y0.to(device))

    svi = SVI(model, guide, Adam({"lr": lr}), loss=Trace_ELBO())

    history: list[dict] = []
    best_val = -1.0
    best_guide_state = None
    best_model_state = None

    num_train = len(train_loader.dataset)

    for epoch in range(1, epochs + 1):
        model.train()
        guide.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"BNN epoch {epoch}/{epochs}", leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            loss = svi.step(x, y)
            epoch_loss += loss
            pbar.set_postfix(elbo=f"{loss / x.size(0):.2f}")

        # ELBO loss はデータセット全体の負の ELBO 近似
        avg_loss = epoch_loss / num_train
        val_acc = evaluate_bnn(model, guide, val_loader, device, num_samples=eval_samples)
        history.append({"epoch": epoch, "elbo_loss": avg_loss, "val_acc": val_acc})
        print(f"[BNN] epoch {epoch}: elbo_loss={avg_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val:
            best_val = val_acc
            best_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            store_state = pyro.get_param_store().get_state()
            best_guide_state = {
                "params": {
                    k: (v.detach().cpu() if torch.is_tensor(v) else v)
                    for k, v in store_state["params"].items()
                },
                "constraints": store_state["constraints"],
            }

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        pyro.get_param_store().set_state(
            {
                "params": {
                    k: v.to(device) if torch.is_tensor(v) else v
                    for k, v in best_guide_state["params"].items()
                },
                "constraints": best_guide_state["constraints"],
            }
        )

    test_acc = evaluate_bnn(
        model, guide, test_loader, device, num_samples=max(eval_samples, DEFAULT_NUM_SAMPLES)
    )

    payload = {
        "model": "bnn_last_layer",
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "prior_scale": model.prior_scale,
        "best_val_acc": best_val,
        "test_acc": test_acc,
        "history": history,
        "model_state_dict": model.state_dict(),
        "param_store": pyro.get_param_store().get_state(),
    }
    # CPU 化
    payload["model_state_dict"] = {
        k: v.detach().cpu() for k, v in payload["model_state_dict"].items()
    }
    payload["param_store"] = {
        "params": {
            k: (v.detach().cpu() if torch.is_tensor(v) else v)
            for k, v in payload["param_store"]["params"].items()
        },
        "constraints": payload["param_store"]["constraints"],
    }

    torch.save(payload, out)
    meta = {
        k: v
        for k, v in payload.items()
        if k not in {"model_state_dict", "param_store"}
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[BNN] saved {out} (test_acc={test_acc:.4f})")
    return meta


def load_bnn(path: Path = BNN_CHECKPOINT, device: str = DEVICE):
    """学習済み BNN とガイドを読み込む。"""
    payload = torch.load(path, map_location=device, weights_only=False)
    pyro.clear_param_store()
    model = BayesianMNISTNet(prior_scale=payload.get("prior_scale", 1.0)).to(device)
    model.load_state_dict(payload["model_state_dict"])
    guide = make_guide(model)
    # ガイドのパラメータ形状を作るためダミー入力
    dummy = torch.zeros(1, 1, 28, 28, device=device)
    guide(dummy)
    state = payload["param_store"]
    pyro.get_param_store().set_state(
        {
            "params": {
                k: v.to(device) if torch.is_tensor(v) else v for k, v in state["params"].items()
            },
            "constraints": state["constraints"],
        }
    )
    model.eval()
    guide.eval()
    return model, guide, payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Bayesian NN on MNIST with Pyro SVI (CPU)")
    parser.add_argument("--epochs", type=int, default=BNN_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=BNN_LR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=BNN_CHECKPOINT)
    parser.add_argument("--eval-samples", type=int, default=10)
    args = parser.parse_args(argv)
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        out=args.out,
        eval_samples=args.eval_samples,
    )


if __name__ == "__main__":
    main()
