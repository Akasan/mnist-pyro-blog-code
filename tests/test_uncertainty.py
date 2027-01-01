"""不確実性指標の単体テスト。"""

from __future__ import annotations

import torch

from mnist_pyro.uncertainty import (
    calibrate_mi_threshold,
    decide_unknown,
    expected_entropy,
    mutual_information,
    predictive_entropy,
    summarize_bnn_probs,
)


def test_predictive_entropy_uniform_is_high():
    probs = torch.full((10,), 0.1)
    ent = predictive_entropy(probs)
    # log(10) ≈ 2.302
    assert 2.2 < float(ent) < 2.4


def test_predictive_entropy_one_hot_is_near_zero():
    probs = torch.zeros(10)
    probs[3] = 1.0
    ent = predictive_entropy(probs)
    assert float(ent) < 1e-5


def test_mutual_information_nonnegative_and_decomposition():
    # サンプル間で予測がばらつくケース
    s0 = torch.zeros(10)
    s0[0] = 1.0
    s1 = torch.zeros(10)
    s1[1] = 1.0
    probs = torch.stack([s0, s1], dim=0)  # (2, 10)
    pe = predictive_entropy(probs.mean(0))
    ee = expected_entropy(probs)
    mi = mutual_information(probs)
    assert float(ee) < 1e-5  # 各サンプルは確定的
    assert float(mi) == float(pe)
    assert float(mi) > 0.5


def test_summarize_bnn_probs_shapes():
    probs = torch.rand(5, 4, 10)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    out = summarize_bnn_probs(probs)
    assert out.mean_probs.shape == (4, 10)
    assert out.predictive_entropy.shape == (4,)
    assert out.mutual_information.shape == (4,)
    assert torch.all(out.mutual_information >= -1e-5)


def test_decide_unknown_threshold():
    mi = torch.tensor([0.01, 0.2, 0.5])
    unknown = decide_unknown(mi, mi_threshold=0.15)
    assert unknown.tolist() == [False, True, True]


def test_calibrate_mi_threshold_quantile():
    mi = torch.linspace(0.0, 1.0, 101)
    correct = torch.ones(101, dtype=torch.bool)
    thr = calibrate_mi_threshold(mi, correct, target_reject_rate=0.1)
    assert 0.85 < thr < 0.95
