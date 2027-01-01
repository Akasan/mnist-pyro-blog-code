"""手書き前処理の単体テスト。"""

from __future__ import annotations

import numpy as np

from mnist_pyro.preprocess import is_blank, preprocess_digit, to_model_tensor


def test_blank_canvas_returns_none():
    canvas = np.ones((280, 280), dtype=np.float32)
    assert preprocess_digit(canvas) is None


def test_none_input_returns_none():
    assert preprocess_digit(None) is None


def test_drawn_digit_becomes_28x28():
    canvas = np.ones((280, 280), dtype=np.float32)
    # 黒い縦棒（白背景）
    canvas[40:240, 120:160] = 0.0
    out = preprocess_digit(canvas)
    assert out is not None
    assert out.shape == (28, 28)
    assert out.dtype == np.float32
    assert 0.0 <= float(out.min()) <= float(out.max()) <= 1.0
    # MNIST 風に白っぽいインクが残る
    assert float(out.max()) > 0.3


def test_is_blank_true_for_white():
    gray = np.ones((100, 100), dtype=np.float32)
    assert is_blank(gray)


def test_to_model_tensor_shape():
    digit = np.random.rand(28, 28).astype(np.float32)
    t = to_model_tensor(digit)
    assert tuple(t.shape) == (1, 1, 28, 28)
