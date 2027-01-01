"""Gradio UI: 手書き数字をリアルタイム分析。"""

from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import torch

from mnist_pyro.config import (
    BNN_CHECKPOINT,
    CNN_CHECKPOINT,
    DEFAULT_ENTROPY_THRESHOLD,
    DEFAULT_MI_THRESHOLD,
    DEVICE,
    MNIST_MEAN,
    MNIST_STD,
    THRESHOLD_PATH,
    UI_NUM_SAMPLES,
)
from mnist_pyro.evaluate import load_cnn
from mnist_pyro.models.bnn import predict_bnn
from mnist_pyro.preprocess import preprocess_digit, to_model_tensor
from mnist_pyro.train_bnn import load_bnn
from mnist_pyro.uncertainty import decide_unknown


def _load_threshold() -> float:
    if THRESHOLD_PATH.exists():
        data = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
        return float(data.get("mi_threshold", DEFAULT_MI_THRESHOLD))
    return DEFAULT_MI_THRESHOLD


class ModelBundle:
    def __init__(self) -> None:
        self.cnn = None
        self.bnn = None
        self.guide = None
        self.error: str | None = None
        self._load()

    def _load(self) -> None:
        missing = []
        if not CNN_CHECKPOINT.exists():
            missing.append(f"  uv run train-cnn   # -> {CNN_CHECKPOINT}")
        if not BNN_CHECKPOINT.exists():
            missing.append(f"  uv run train-bnn   # -> {BNN_CHECKPOINT}")
        if missing:
            self.error = (
                "学習済みモデルがありません。先に次を実行してください:\n"
                + "\n".join(missing)
            )
            return
        try:
            self.cnn = load_cnn(CNN_CHECKPOINT, DEVICE)
            self.bnn, self.guide, _ = load_bnn(BNN_CHECKPOINT, DEVICE)
            self.error = None
        except Exception as exc:  # noqa: BLE001
            self.error = f"モデル読み込みに失敗しました: {exc}"


BUNDLE = ModelBundle()


def _empty_bar_figure(title: str):
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(range(10), np.zeros(10), color="#888888")
    ax.set_ylim(0, 1)
    ax.set_xticks(range(10))
    ax.set_title(title)
    ax.set_xlabel("digit")
    ax.set_ylabel("probability")
    fig.tight_layout()
    return fig


def _cnn_bar(probs: np.ndarray):
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(range(10), probs, color="#2a6f97")
    ax.set_ylim(0, 1)
    ax.set_xticks(range(10))
    ax.set_title("CNN softmax")
    ax.set_xlabel("digit")
    ax.set_ylabel("probability")
    fig.tight_layout()
    return fig


def _bnn_bar_with_err(mean_probs: np.ndarray, sample_probs: np.ndarray):
    # sample_probs: (S, C)
    std = sample_probs.std(axis=0)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(range(10), mean_probs, yerr=std, capsize=3, color="#bc4749", ecolor="#333333")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(10))
    ax.set_title("BNN mean ± std")
    ax.set_xlabel("digit")
    ax.set_ylabel("probability")
    fig.tight_layout()
    return fig


def _sample_label_hist(sample_preds: np.ndarray):
    fig, ax = plt.subplots(figsize=(5, 3))
    counts = np.bincount(sample_preds.astype(int), minlength=10)
    ax.bar(range(10), counts, color="#6a994e")
    ax.set_xticks(range(10))
    ax.set_title("BNN sample predicted labels")
    ax.set_xlabel("digit")
    ax.set_ylabel("count")
    fig.tight_layout()
    return fig


def _blank_outputs(message: str):
    blank = np.zeros((28, 28), dtype=np.float32)
    return (
        message,
        _empty_bar_figure("CNN softmax"),
        _empty_bar_figure("BNN mean ± std"),
        _empty_bar_figure("BNN sample predicted labels"),
        blank,
        "—",
        "—",
        "—",
        "—",
    )


def analyze(
    sketch,
    num_samples: int,
    mi_threshold: float,
    entropy_threshold: float,
    use_entropy: bool,
):
    """Sketchpad の変更のたびに呼ばれるリアルタイム解析。"""
    if BUNDLE.error:
        return _blank_outputs(BUNDLE.error)

    # Gradio Sketchpad / ImageEditor は dict や numpy を返すことがある
    # numpy 配列は truthiness 判定できないので is None で取り出す
    image = sketch
    if isinstance(sketch, dict):
        image = None
        for key in ("composite", "image", "background"):
            candidate = sketch.get(key)
            if candidate is not None:
                image = candidate
                break
        # layers 形式: {"layers": [arr, ...], ...}
        if image is None and isinstance(sketch.get("layers"), list) and sketch["layers"]:
            image = sketch["layers"][-1]

    digit = preprocess_digit(image)
    if digit is None:
        return _blank_outputs("キャンバスが空です。数字を書いてください。")

    x = to_model_tensor(digit, MNIST_MEAN, MNIST_STD).to(DEVICE)

    # CNN
    with torch.no_grad():
        cnn_probs = BUNDLE.cnn.predict_proba(x).cpu().numpy()[0]
    cnn_pred = int(cnn_probs.argmax())
    cnn_conf = float(cnn_probs[cnn_pred])

    # BNN
    n_samples = int(max(2, min(int(num_samples), 40)))
    out = predict_bnn(BUNDLE.bnn, BUNDLE.guide, x, num_samples=n_samples)
    mean_probs = out.mean_probs.cpu().numpy()[0]
    sample_probs = out.sample_probs.cpu().numpy()[:, 0, :]
    sample_preds = out.sample_preds.cpu().numpy()[:, 0]
    bnn_pred = int(out.pred[0].item())
    pe = float(out.predictive_entropy[0].item())
    ee = float(out.expected_entropy[0].item())
    mi = float(out.mutual_information[0].item())

    unknown = bool(
        decide_unknown(
            mi,
            pe,
            mi_threshold=float(mi_threshold),
            entropy_threshold=float(entropy_threshold) if use_entropy else None,
        ).item()
    )

    if unknown:
        verdict = "わからない！"
        detail = (
            f"BNNはクラス {bnn_pred} 寄りですが、不確実性が高いため棄却します。\n"
            f"（CNNは {cnn_pred} / conf={cnn_conf:.3f}）"
        )
    else:
        verdict = f"たぶん {bnn_pred} です"
        detail = (
            f"BNN予測={bnn_pred}（平均確率 {mean_probs[bnn_pred]:.3f}）\n"
            f"CNN予測={cnn_pred}（softmax {cnn_conf:.3f}）"
        )

    headline = f"## {verdict}\n{detail}"

    metrics = (
        f"予測エントロピー H[y|x] = **{pe:.4f}**\n\n"
        f"期待エントロピー E[H|w] = **{ee:.4f}**\n\n"
        f"相互情報量 I[y;w|x] = **{mi:.4f}**\n\n"
        f"しきい値 MI > {mi_threshold:.4f}"
        + (f" または H > {entropy_threshold:.4f}" if use_entropy else "")
    )

    return (
        headline,
        _cnn_bar(cnn_probs),
        _bnn_bar_with_err(mean_probs, sample_probs),
        _sample_label_hist(sample_preds),
        digit,
        f"{cnn_pred} ({cnn_conf:.3f})",
        f"{bnn_pred} ({mean_probs[bnn_pred]:.3f})",
        f"{mi:.4f}",
        metrics,
    )


def build_ui() -> gr.Blocks:
    default_thr = _load_threshold()
    with gr.Blocks(title="MNIST × Pyro: わからない！デモ") as demo:
        gr.Markdown(
            """
# MNIST × Pyro: モデルに『わからない！』と言わせる

キャンバスに数字を書くと、**書きながらリアルタイム**で CNN / BNN の予測と不確実性を更新します。
ボタン操作は不要です。
"""
        )
        if BUNDLE.error:
            gr.Warning(BUNDLE.error)

        with gr.Row():
            with gr.Column(scale=1):
                sketch = gr.Sketchpad(
                    label="ここに数字を書いてください",
                    canvas_size=(280, 280),
                    type="numpy",
                    layers=False,
                    brush=gr.Brush(default_size=18, colors=["#000000"], color_mode="fixed"),
                )
                num_samples = gr.Slider(
                    2,
                    40,
                    value=UI_NUM_SAMPLES,
                    step=1,
                    label="BNN サンプル数（多いほど安定、遅い）",
                )
                mi_threshold = gr.Slider(
                    0.0,
                    1.5,
                    value=default_thr,
                    step=0.01,
                    label="相互情報量しきい値（超えたら『わからない』）",
                )
                use_entropy = gr.Checkbox(value=False, label="予測エントロピーもしきい値に使う")
                entropy_threshold = gr.Slider(
                    0.0,
                    2.5,
                    value=DEFAULT_ENTROPY_THRESHOLD,
                    step=0.05,
                    label="予測エントロピーしきい値",
                )
                clear_btn = gr.ClearButton(components=[sketch], value="キャンバスをクリア")

            with gr.Column(scale=1):
                verdict = gr.Markdown("## キャンバスに数字を書いてください")
                metrics = gr.Markdown("—")
                with gr.Row():
                    cnn_label = gr.Textbox(label="CNN 予測", interactive=False)
                    bnn_label = gr.Textbox(label="BNN 予測", interactive=False)
                    mi_box = gr.Textbox(label="相互情報量", interactive=False)
                processed = gr.Image(
                    label="モデル入力（28×28 前処理後）",
                    image_mode="L",
                    interactive=False,
                )

        with gr.Row():
            cnn_plot = gr.Plot(label="CNN")
            bnn_plot = gr.Plot(label="BNN")
            sample_plot = gr.Plot(label="BNN samples")

        inputs = [sketch, num_samples, mi_threshold, entropy_threshold, use_entropy]
        outputs = [
            verdict,
            cnn_plot,
            bnn_plot,
            sample_plot,
            processed,
            cnn_label,
            bnn_label,
            mi_box,
            metrics,
        ]

        # 書いている途中から更新（ボタン不要）
        sketch.change(fn=analyze, inputs=inputs, outputs=outputs)
        for ctrl in (num_samples, mi_threshold, entropy_threshold, use_entropy):
            ctrl.change(fn=analyze, inputs=inputs, outputs=outputs)

        # 初期表示
        demo.load(
            fn=lambda: _blank_outputs(
                BUNDLE.error or "キャンバスに数字を書いてください。"
            ),
            inputs=None,
            outputs=outputs,
        )
        _ = clear_btn  # used above

    return demo


def main() -> None:
    demo = build_ui()
    demo.queue().launch(server_name="0.0.0.0", server_port=7860, share=False)


if __name__ == "__main__":
    main()
