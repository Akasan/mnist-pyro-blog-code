"""不確実性指標と『わからない』判定。"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


EPS = 1e-12


def predictive_entropy(mean_probs: torch.Tensor) -> torch.Tensor:
    """予測エントロピー H[y|x] = -Σ_c p̄_c log p̄_c。

    Args:
        mean_probs: (N, C) または (C,) の平均予測確率
    """
    p = mean_probs.clamp_min(EPS)
    return -(p * p.log()).sum(dim=-1)


def expected_entropy(probs: torch.Tensor) -> torch.Tensor:
    """期待エントロピー E_w[H[y|x,w]]（偶然的不確実性）。

    Args:
        probs: (S, N, C) または (S, C) のサンプルごとの確率
    """
    p = probs.clamp_min(EPS)
    ent = -(p * p.log()).sum(dim=-1)  # (S, N) or (S,)
    return ent.mean(dim=0)


def mutual_information(probs: torch.Tensor) -> torch.Tensor:
    """相互情報量 I[y;w|x] = H[y|x] - E_w[H[y|x,w]]（認識的不確実性）。

    Args:
        probs: (S, N, C) または (S, C)
    """
    mean_probs = probs.mean(dim=0)
    return predictive_entropy(mean_probs) - expected_entropy(probs)


def softmax_confidence(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ベースライン用: 予測ラベル・最大確率・全クラス確率。"""
    probs = F.softmax(logits, dim=-1)
    conf, pred = probs.max(dim=-1)
    return pred, conf, probs


@dataclass
class BNNPrediction:
    pred: torch.Tensor  # (N,)
    mean_probs: torch.Tensor  # (N, C)
    sample_probs: torch.Tensor  # (S, N, C)
    predictive_entropy: torch.Tensor  # (N,)
    expected_entropy: torch.Tensor  # (N,)
    mutual_information: torch.Tensor  # (N,)
    sample_preds: torch.Tensor  # (S, N)


def summarize_bnn_probs(sample_probs: torch.Tensor) -> BNNPrediction:
    """サンプル確率 (S, N, C) から不確実性指標をまとめる。"""
    if sample_probs.ndim == 2:
        sample_probs = sample_probs.unsqueeze(1)  # (S, 1, C)

    mean_probs = sample_probs.mean(dim=0)
    pred = mean_probs.argmax(dim=-1)
    sample_preds = sample_probs.argmax(dim=-1)
    pe = predictive_entropy(mean_probs)
    ee = expected_entropy(sample_probs)
    mi = pe - ee
    return BNNPrediction(
        pred=pred,
        mean_probs=mean_probs,
        sample_probs=sample_probs,
        predictive_entropy=pe,
        expected_entropy=ee,
        mutual_information=mi,
        sample_preds=sample_preds,
    )


def decide_unknown(
    mutual_info: torch.Tensor | float,
    predictive_ent: torch.Tensor | float | None = None,
    *,
    mi_threshold: float = 0.15,
    entropy_threshold: float | None = None,
) -> torch.Tensor:
    """しきい値を超えたら True（わからない）。

    既定は相互情報量のみ。entropy_threshold を渡すと OR 条件。
    """
    mi = torch.as_tensor(mutual_info)
    unknown = mi > mi_threshold
    if entropy_threshold is not None and predictive_ent is not None:
        pe = torch.as_tensor(predictive_ent)
        unknown = unknown | (pe > entropy_threshold)
    return unknown


def calibrate_mi_threshold(
    mi_values: torch.Tensor,
    labels_correct: torch.Tensor | None = None,
    *,
    target_reject_rate: float = 0.05,
    quantile: float | None = None,
) -> float:
    """検証データ上の相互情報量からしきい値を決める。

    既定: 正解サンプルの MI の (1 - target_reject_rate) 分位点。
    labels_correct が無い場合は全体の分位点を使う。
    """
    if quantile is None:
        quantile = 1.0 - target_reject_rate

    values = mi_values.detach().float().cpu()
    if labels_correct is not None:
        mask = labels_correct.bool().cpu()
        if mask.any():
            values = values[mask]

    if values.numel() == 0:
        return 0.15

    q = float(torch.quantile(values, quantile).item())
    return max(q, 1e-6)
