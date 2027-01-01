"""手書きキャンバス画像を MNIST 形式へ前処理する。"""

from __future__ import annotations

import numpy as np
from PIL import Image


def _to_grayscale_array(image: Image.Image | np.ndarray | None) -> np.ndarray | None:
    """入力を float32 のグレースケール配列 (H, W) [0, 1] に変換。空なら None。"""
    if image is None:
        return None

    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGBA"), dtype=np.float32)
    else:
        arr = np.asarray(image, dtype=np.float32)

    if arr.size == 0:
        return None

    if arr.ndim == 3:
        # RGBA / RGB: アルファがあれば背景を白として合成
        if arr.shape[2] == 4:
            rgb = arr[..., :3] / 255.0 if arr.max() > 1.0 else arr[..., :3]
            alpha = arr[..., 3] / 255.0 if arr[..., 3].max() > 1.0 else arr[..., 3]
            # キャンバスは白背景・黒インクを想定。アルファ付きブラシにも対応
            bg = np.ones_like(rgb)
            composed = rgb * alpha[..., None] + bg * (1.0 - alpha[..., None])
            gray = 0.299 * composed[..., 0] + 0.587 * composed[..., 1] + 0.114 * composed[..., 2]
        else:
            rgb = arr[..., :3] / 255.0 if arr.max() > 1.0 else arr[..., :3]
            gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    else:
        gray = arr / 255.0 if arr.max() > 1.0 else arr

    return gray.astype(np.float32)


def is_blank(gray: np.ndarray, ink_threshold: float = 0.08, min_ink_pixels: int = 20) -> bool:
    """ほぼ白紙かどうかを判定（インクは暗い画素を想定）。"""
    ink = gray < (1.0 - ink_threshold)
    return int(ink.sum()) < min_ink_pixels


def preprocess_digit(
    image: Image.Image | np.ndarray | None,
    *,
    final_size: int = 28,
    digit_size: int = 20,
) -> np.ndarray | None:
    """手書き数字を MNIST 風 28x28 float32 画像に変換する。

    手順:
    1. グレースケール化
    2. 空キャンバスなら None
    3. 白背景・黒インクを白黒反転（MNISTは黒背景・白数字）
    4. 余白を切り出し
    5. 長辺を digit_size にリサイズ
    6. 重心で中央寄せして final_size x final_size に配置

    Returns:
        shape (28, 28) の [0, 1] 画像。空の場合は None。
    """
    gray = _to_grayscale_array(image)
    if gray is None or is_blank(gray):
        return None

    # MNIST: 黒背景に白い数字。キャンバスは白背景に黒い線が多いので反転。
    # 平均が暗い（もともと黒背景）なら反転しない。
    if float(gray.mean()) > 0.5:
        ink = 1.0 - gray
    else:
        ink = gray

    # 弱いインクを落とす
    ink = np.clip(ink, 0.0, 1.0)
    mask = ink > 0.15
    if not np.any(mask):
        return None

    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cropped = ink[y0:y1, x0:x1]

    h, w = cropped.shape
    scale = digit_size / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    resized = np.asarray(
        Image.fromarray((cropped * 255).astype(np.uint8), mode="L").resize(
            (new_w, new_h), resample=Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0

    canvas = np.zeros((final_size, final_size), dtype=np.float32)
    # いったん中央に仮配置
    y_off = (final_size - new_h) // 2
    x_off = (final_size - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized

    # 重心で中央寄せ
    total = float(canvas.sum())
    if total > 1e-6:
        yy, xx = np.indices(canvas.shape)
        cy = float((yy * canvas).sum() / total)
        cx = float((xx * canvas).sum() / total)
        shift_y = int(round(final_size / 2.0 - cy))
        shift_x = int(round(final_size / 2.0 - cx))
        canvas = np.roll(canvas, shift_y, axis=0)
        canvas = np.roll(canvas, shift_x, axis=1)
        # ロールで反対側に回り込んだゴミを消す
        if shift_y > 0:
            canvas[:shift_y, :] = 0.0
        elif shift_y < 0:
            canvas[shift_y:, :] = 0.0
        if shift_x > 0:
            canvas[:, :shift_x] = 0.0
        elif shift_x < 0:
            canvas[:, shift_x:] = 0.0

    return canvas


def to_model_tensor(digit_28: np.ndarray, mean: float = 0.1307, std: float = 0.3081):
    """正規化済み (1, 1, 28, 28) torch.Tensor を返す。"""
    import torch

    x = torch.from_numpy(digit_28).float().unsqueeze(0).unsqueeze(0)
    return (x - mean) / std
