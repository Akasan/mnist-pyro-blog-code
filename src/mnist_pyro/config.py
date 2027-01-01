"""共通設定（CPU前提・再現性重視）。"""

from __future__ import annotations

from pathlib import Path

# リポジトリルート（src/mnist_pyro の親の親）
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

SEED = 42
DEVICE = "cpu"
NUM_WORKERS = 0  # CPU / 再現性のため 0

# 学習ハイパーパラメータ（CPUで数分〜十数分を想定）
CNN_EPOCHS = 5
BNN_EPOCHS = 8
BATCH_SIZE = 128
CNN_LR = 1e-3
BNN_LR = 1e-3

# BNN 推論
DEFAULT_NUM_SAMPLES = 20  # UI / 評価の既定サンプル数
UI_NUM_SAMPLES = 12  # リアルタイムUI向け（軽い）

# 「わからない」判定の既定しきい値（相互情報量）
# evaluate.py で検証データから較正し、checkpoints/threshold.json に保存する
DEFAULT_MI_THRESHOLD = 0.15
DEFAULT_ENTROPY_THRESHOLD = 1.0

# チェックポイントパス
CNN_CHECKPOINT = CHECKPOINT_DIR / "cnn.pt"
BNN_CHECKPOINT = CHECKPOINT_DIR / "bnn.pt"
THRESHOLD_PATH = CHECKPOINT_DIR / "threshold.json"

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
