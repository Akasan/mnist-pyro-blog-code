"""Pyro によるベイズニューラルネット（最終層のみベイズ化）。"""

from __future__ import annotations

import pyro
import pyro.distributions as dist
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyro.nn import PyroModule, PyroSample

from mnist_pyro.uncertainty import BNNPrediction, summarize_bnn_probs


class BayesianMNISTNet(PyroModule):
    """特徴抽出は通常の CNN、最終全結合層だけをベイズ化する BNN。

    最終層のみにする理由:
    - CPU 上で現実的な時間で SVI が回る
    - 認識的不確実性（モデルの知識不足）は出力層の重み不確実性でも十分に観測できる
    - ブログの比較実験としてベースライン CNN と同じ特徴抽出器を共有しやすい
    """

    def __init__(self, num_classes: int = 10, prior_scale: float = 1.0) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.prior_scale = prior_scale

        self.conv1 = PyroModule[nn.Conv2d](1, 16, kernel_size=5, padding=2)
        self.conv2 = PyroModule[nn.Conv2d](16, 32, kernel_size=5, padding=2)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = PyroModule[nn.Linear](32 * 7 * 7, 64)
        self.dropout = nn.Dropout(0.25)

        # 最終層のみベイズ化: weight / bias に Normal 事前分布
        self.fc2 = PyroModule[nn.Linear](64, num_classes)
        self.fc2.weight = PyroSample(
            dist.Normal(0.0, prior_scale)
            .expand([num_classes, 64])
            .to_event(2)
        )
        self.fc2.bias = PyroSample(
            dist.Normal(0.0, prior_scale).expand([num_classes]).to_event(1)
        )

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = self.dropout(F.relu(self.fc1(x)))
        return x

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        features = self.features(x)
        logits = self.fc2(features)
        # 観測モデル: カテゴリカル（logits）
        with pyro.plate("data", x.size(0)):
            pyro.sample("obs", dist.Categorical(logits=logits), obs=y)
        return logits


def make_guide(model: BayesianMNISTNet):
    """変分ガイド（平均場正規分布）。観測サイト obs はガイド対象外。"""
    from pyro.infer.autoguide import AutoNormal
    from pyro import poutine

    return AutoNormal(poutine.block(model, hide=["obs"]))


@torch.no_grad()
def predict_bnn(
    model: BayesianMNISTNet,
    guide,
    x: torch.Tensor,
    num_samples: int = 20,
) -> BNNPrediction:
    """Predictive で重みをサンプリングし、予測分布を作る。"""
    model.eval()
    guide.eval()

    predictive = pyro.infer.Predictive(
        model,
        guide=guide,
        num_samples=num_samples,
        return_sites=("obs", "_RETURN"),
    )
    samples = predictive(x)
    # _RETURN: (S, N, C) logits
    logits = samples["_RETURN"]
    probs = F.softmax(logits, dim=-1)
    return summarize_bnn_probs(probs)
