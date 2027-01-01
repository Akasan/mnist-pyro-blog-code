"""記事用の数値・図を出力する評価スクリプト。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from mnist_pyro.config import (
    BATCH_SIZE,
    BNN_CHECKPOINT,
    CNN_CHECKPOINT,
    DEFAULT_MI_THRESHOLD,
    DEFAULT_NUM_SAMPLES,
    DEVICE,
    RESULTS_DIR,
    SEED,
    THRESHOLD_PATH,
)
from mnist_pyro.data import (
    get_fashion_mnist_loader,
    get_mnist_loaders,
    get_noise_loader,
    get_rotated_mnist_loader,
)
from mnist_pyro.models.cnn import MNISTCNN
from mnist_pyro.train_bnn import load_bnn
from mnist_pyro.uncertainty import (
    calibrate_mi_threshold,
    decide_unknown,
    predictive_entropy,
)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def load_cnn(path: Path = CNN_CHECKPOINT, device: str = DEVICE) -> MNISTCNN:
    payload = torch.load(path, map_location=device, weights_only=False)
    model = MNISTCNN().to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def collect_cnn(model: MNISTCNN, loader, device: str) -> dict[str, np.ndarray]:
    confs, preds, labels, ents = [], [], [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        probs = F.softmax(logits, dim=-1)
        conf, pred = probs.max(dim=-1)
        ent = predictive_entropy(probs)
        confs.append(conf.cpu())
        preds.append(pred.cpu())
        labels.append(y.cpu())
        ents.append(ent.cpu())
    return {
        "confidence": torch.cat(confs).numpy(),
        "pred": torch.cat(preds).numpy(),
        "label": torch.cat(labels).numpy(),
        "entropy": torch.cat(ents).numpy(),
    }


@torch.no_grad()
def collect_bnn(model, guide, loader, device: str, num_samples: int) -> dict[str, np.ndarray]:
    from mnist_pyro.models.bnn import predict_bnn

    confs, preds, labels, pe, ee, mi = [], [], [], [], [], []
    for x, y in tqdm(loader, desc="BNN eval", leave=False):
        x = x.to(device)
        out = predict_bnn(model, guide, x, num_samples=num_samples)
        confs.append(out.mean_probs.max(dim=-1).values.cpu())
        preds.append(out.pred.cpu())
        labels.append(y.cpu())
        pe.append(out.predictive_entropy.cpu())
        ee.append(out.expected_entropy.cpu())
        mi.append(out.mutual_information.cpu())
    return {
        "confidence": torch.cat(confs).numpy(),
        "pred": torch.cat(preds).numpy(),
        "label": torch.cat(labels).numpy(),
        "predictive_entropy": torch.cat(pe).numpy(),
        "expected_entropy": torch.cat(ee).numpy(),
        "mutual_information": torch.cat(mi).numpy(),
    }


def plot_histograms(
    series: dict[str, np.ndarray],
    title: str,
    out_path: Path,
    xlabel: str,
    bins: int = 40,
) -> None:
    plt.figure(figsize=(8, 4.5))
    for name, values in series.items():
        plt.hist(values, bins=bins, alpha=0.45, density=True, label=name)
    plt.xlabel(xlabel)
    plt.ylabel("density")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close()


def rejection_curve(
    mi: np.ndarray,
    pred: np.ndarray,
    label: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> dict[str, list[float]]:
    """しきい値ごとに『わからない』割合と、答えたものだけの精度。"""
    if thresholds is None:
        thresholds = np.quantile(mi, np.linspace(0.5, 0.99, 20))
        thresholds = np.unique(np.concatenate([[0.0], thresholds, [mi.max() + 1e-6]]))

    reject_rates, keep_accs, overall_accs = [], [], []
    for thr in thresholds:
        unknown = mi > thr
        reject_rates.append(float(unknown.mean()))
        keep = ~unknown
        if keep.any():
            keep_accs.append(float((pred[keep] == label[keep]).mean()))
        else:
            keep_accs.append(float("nan"))
        # わからないを不正解扱いしない「答えたときだけ」の精度が主指標
        overall_accs.append(float((pred == label).mean()))

    return {
        "threshold": thresholds.tolist(),
        "reject_rate": reject_rates,
        "accuracy_when_answered": keep_accs,
        "accuracy_all": overall_accs,
    }


def plot_rejection_curve(curve: dict, out_path: Path) -> None:
    plt.figure(figsize=(7, 4.5))
    plt.plot(curve["reject_rate"], curve["accuracy_when_answered"], marker="o")
    plt.xlabel("reject rate (answered 'unknown')")
    plt.ylabel("accuracy on answered samples")
    plt.title("Rejection accuracy curve (BNN, MI threshold)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close()


def summarize_ood(name: str, cnn: dict, bnn: dict) -> dict:
    return {
        "dataset": name,
        "cnn_mean_confidence": float(np.mean(cnn["confidence"])),
        "cnn_mean_entropy": float(np.mean(cnn["entropy"])),
        "bnn_mean_confidence": float(np.mean(bnn["confidence"])),
        "bnn_mean_predictive_entropy": float(np.mean(bnn["predictive_entropy"])),
        "bnn_mean_mutual_information": float(np.mean(bnn["mutual_information"])),
        "bnn_mean_expected_entropy": float(np.mean(bnn["expected_entropy"])),
    }


def run_evaluation(
    *,
    cnn_path: Path = CNN_CHECKPOINT,
    bnn_path: Path = BNN_CHECKPOINT,
    out_dir: Path = RESULTS_DIR,
    num_samples: int = DEFAULT_NUM_SAMPLES,
    seed: int = SEED,
    target_reject_rate: float = 0.05,
    mi_threshold: float | None = None,
) -> dict:
    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not cnn_path.exists() or not bnn_path.exists():
        missing = []
        if not cnn_path.exists():
            missing.append(str(cnn_path))
        if not bnn_path.exists():
            missing.append(str(bnn_path))
        raise FileNotFoundError(
            "学習済みモデルがありません: "
            + ", ".join(missing)
            + "\n先に `uv run train-cnn` と `uv run train-bnn` を実行してください。"
        )

    device = DEVICE
    cnn = load_cnn(cnn_path, device)
    bnn_model, bnn_guide, _ = load_bnn(bnn_path, device)

    _, val_loader, test_loader = get_mnist_loaders(batch_size=BATCH_SIZE, seed=seed)
    fashion_loader = get_fashion_mnist_loader(batch_size=BATCH_SIZE)
    noise_loader = get_noise_loader(n=2000, batch_size=BATCH_SIZE, seed=seed)
    rotated_loader = get_rotated_mnist_loader(
        degrees=90.0, batch_size=BATCH_SIZE, n=2000, seed=seed
    )

    # --- ID ---
    cnn_test = collect_cnn(cnn, test_loader, device)
    bnn_test = collect_bnn(bnn_model, bnn_guide, test_loader, device, num_samples)
    cnn_val = collect_cnn(cnn, val_loader, device)
    bnn_val = collect_bnn(bnn_model, bnn_guide, val_loader, device, num_samples)

    cnn_acc = float((cnn_test["pred"] == cnn_test["label"]).mean())
    bnn_acc = float((bnn_test["pred"] == bnn_test["label"]).mean())

    # しきい値較正（検証セットの正解サンプル MI 分位点）
    if mi_threshold is None:
        correct = torch.from_numpy(bnn_val["pred"] == bnn_val["label"])
        mi_threshold = calibrate_mi_threshold(
            torch.from_numpy(bnn_val["mutual_information"]),
            correct,
            target_reject_rate=target_reject_rate,
        )
    THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLD_PATH.write_text(
        json.dumps(
            {
                "mi_threshold": mi_threshold,
                "target_reject_rate": target_reject_rate,
                "method": "quantile_on_correct_val_mi",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    unknown_test = decide_unknown(
        torch.from_numpy(bnn_test["mutual_information"]),
        torch.from_numpy(bnn_test["predictive_entropy"]),
        mi_threshold=mi_threshold,
    ).numpy()
    answered = ~unknown_test
    answered_acc = (
        float((bnn_test["pred"][answered] == bnn_test["label"][answered]).mean())
        if answered.any()
        else float("nan")
    )

    # --- OOD ---
    ood_sets = {
        "fashion_mnist": fashion_loader,
        "noise": noise_loader,
        "rotated90": rotated_loader,
    }
    ood_summaries = []
    for name, loader in ood_sets.items():
        cnn_ood = collect_cnn(cnn, loader, device)
        bnn_ood = collect_bnn(bnn_model, bnn_guide, loader, device, num_samples)
        ood_summaries.append(summarize_ood(name, cnn_ood, bnn_ood))

        plot_histograms(
            {
                "MNIST-test CNN conf": cnn_test["confidence"],
                f"{name} CNN conf": cnn_ood["confidence"],
            },
            title=f"CNN confidence: MNIST vs {name}",
            out_path=out_dir / f"hist_cnn_confidence_{name}.png",
            xlabel="max softmax probability",
        )
        plot_histograms(
            {
                "MNIST-test BNN MI": bnn_test["mutual_information"],
                f"{name} BNN MI": bnn_ood["mutual_information"],
            },
            title=f"BNN mutual information: MNIST vs {name}",
            out_path=out_dir / f"hist_bnn_mi_{name}.png",
            xlabel="mutual information",
        )
        plot_histograms(
            {
                "MNIST-test BNN PE": bnn_test["predictive_entropy"],
                f"{name} BNN PE": bnn_ood["predictive_entropy"],
            },
            title=f"BNN predictive entropy: MNIST vs {name}",
            out_path=out_dir / f"hist_bnn_entropy_{name}.png",
            xlabel="predictive entropy",
        )

    curve = rejection_curve(bnn_test["mutual_information"], bnn_test["pred"], bnn_test["label"])
    plot_rejection_curve(curve, out_dir / "rejection_curve.png")

    report = {
        "seed": seed,
        "num_samples": num_samples,
        "mi_threshold": mi_threshold,
        "target_reject_rate": target_reject_rate,
        "mnist_test_accuracy": {
            "cnn": cnn_acc,
            "bnn": bnn_acc,
        },
        "unknown_on_test": {
            "rate": float(unknown_test.mean()),
            "accuracy_when_answered": answered_acc,
        },
        "id_uncertainty_means": {
            "cnn_confidence": float(np.mean(cnn_test["confidence"])),
            "cnn_entropy": float(np.mean(cnn_test["entropy"])),
            "bnn_confidence": float(np.mean(bnn_test["confidence"])),
            "bnn_predictive_entropy": float(np.mean(bnn_test["predictive_entropy"])),
            "bnn_expected_entropy": float(np.mean(bnn_test["expected_entropy"])),
            "bnn_mutual_information": float(np.mean(bnn_test["mutual_information"])),
        },
        "ood": ood_summaries,
        "rejection_curve": curve,
        "val_cnn_accuracy": float((cnn_val["pred"] == cnn_val["label"]).mean()),
        "val_bnn_accuracy": float((bnn_val["pred"] == bnn_val["label"]).mean()),
    }

    (out_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report["mnist_test_accuracy"], indent=2))
    print(f"mi_threshold={mi_threshold:.4f}")
    print(f"unknown_rate={report['unknown_on_test']['rate']:.4f}")
    print(f"wrote results to {out_dir}")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate CNN vs BNN uncertainty (CPU)")
    parser.add_argument("--cnn", type=Path, default=CNN_CHECKPOINT)
    parser.add_argument("--bnn", type=Path, default=BNN_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument("--num-samples", type=int, default=DEFAULT_NUM_SAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--target-reject-rate", type=float, default=0.05)
    parser.add_argument(
        "--mi-threshold",
        type=float,
        default=None,
        help="指定時は検証較正をスキップしてこのしきい値を使う",
    )
    args = parser.parse_args(argv)
    run_evaluation(
        cnn_path=args.cnn,
        bnn_path=args.bnn,
        out_dir=args.out,
        num_samples=args.num_samples,
        seed=args.seed,
        target_reject_rate=args.target_reject_rate,
        mi_threshold=args.mi_threshold,
    )


if __name__ == "__main__":
    main()
