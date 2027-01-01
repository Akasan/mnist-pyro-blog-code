# Pyro でディープラーニングモデルに『わからない！』を言わせる（MNIST 編）

ブログ記事の検証用コード置き場です。CPU のみで、通常の CNN と Pyro のベイズニューラルネット（BNN）を比較し、不確実性が高いときに「わからない！」と答える振る舞いを確認できます。

## 何ができるか

- **ベースライン CNN**: softmax の最大確率を確信度として使う
- **Pyro BNN**: 重みに事前分布を置き、変分推論（SVI）で事後近似。推論時は重みを複数回サンプルして予測分布を作る
- **「わからない」判定**: 予測エントロピー / 期待エントロピー / 相互情報量から棄却
- **評価**: MNIST 精度、Fashion-MNIST・ノイズ・回転数字などの分布外での確信度・不確実性ヒストグラム、しきい値ごとの棄却曲線
- **Gradio UI**: キャンバスに数字を書くと、書いている途中からリアルタイムで解析結果が更新される

## 設計判断

### BNN は最終層だけベイズ化

`BayesianMNISTNet` は CNN 特徴抽出器 + **最終全結合層のみ** `PyroSample` でベイズ化しています。

理由:

1. **CPU で現実的な時間**に収めるため（全層ベイズだと SVI が重い）
2. 認識的不確実性（モデルの知識不足）は、出力層の重み不確実性でも分布外検知に十分効くことが多い
3. ベースライン CNN と同じ容量の特徴抽出器と比較しやすい

事前分布は `Normal(0, 1)`、ガイドは `AutoNormal`（平均場正規）、損失は `Trace_ELBO`、推論は `pyro.infer.Predictive` です。

### 「わからない」のしきい値

既定は **相互情報量** `I[y; w | x] = H[y|x] - E_w[H[y|x,w]]` のしきい値です。

- `evaluate.py` が検証セットの**正解サンプル**の MI について、目標棄却率（既定 5%）の分位点からしきい値を較正し `checkpoints/threshold.json` に保存します
- UI / 評価ともにしきい値を引数やスライダーで変更できます

指標の意味:

| 指標 | 意味 |
|------|------|
| 予測エントロピー `H[y\|x]` | 予測分布全体のあいまいさ（全体の不確実性） |
| 期待エントロピー `E[H\|w]` | 各重みではっきりしているが平均すると揺れる成分以外の、データの本質的なあいまいさ（偶然的） |
| 相互情報量 `I[y;w\|x]` | 重みの不確実性に由来する成分（認識的＝知識不足） |

## 必要環境

- Python **3.12**（`.python-version` 参照）
- [uv](https://docs.astral.sh/uv/)
- GPU **不要**（PyTorch は CPU 版インデックスから入れます）

## セットアップ

```bash
# uv が無ければ
curl -LsSf https://astral.sh/uv/install.sh | sh

cd mnist-pyro-blog-code
uv sync --extra dev
```

PyTorch は `pyproject.toml` の `[[tool.uv.index]]` + `[tool.uv.sources]` で
`https://download.pytorch.org/whl/cpu` から入るようにしてあります。

## コマンド一覧

```bash
# 依存関係
uv sync --extra dev

# テスト
uv run pytest -q

# 学習（CPU）
uv run train-cnn                 # 目安: 数分（既定 5 epoch）
uv run train-bnn                 # 目安: 数分〜十数分（既定 8 epoch）

# 短い動作確認用
uv run train-cnn --epochs 1
uv run train-bnn --epochs 1 --eval-samples 5

# 評価（図と metrics.json を results/ へ）
uv run evaluate-models
uv run evaluate-models --num-samples 20 --target-reject-rate 0.05

# UI（http://127.0.0.1:7860 ）
uv run mnist-ui
```

学習済み重みは `checkpoints/cnn.pt` / `checkpoints/bnn.pt` に保存されます（git 管理外）。
データセットは `data/` に自動ダウンロードされます（git 管理外）。

## ディレクトリ構成

```
src/mnist_pyro/
  config.py          # パス・ハイパーパラメータ
  data.py            # MNIST / Fashion-MNIST / ノイズ / 回転
  preprocess.py      # 手書き → MNIST 風 28x28
  uncertainty.py     # エントロピー・MI・棄却判定
  models/
    cnn.py           # ベースライン CNN
    bnn.py           # Pyro BNN（最終層ベイズ）
  train_cnn.py
  train_bnn.py
  evaluate.py
  app.py             # Gradio リアルタイム UI
tests/
results/             # 評価出力（コミットしない）
checkpoints/         # 学習済みモデル（コミットしない）
```

## UI の見方

1. 左のキャンバスにマウスで数字を書く（ボタン不要、描画中に更新）
2. 右に「たぶん 7 です」/「わからない！」が大きく出る
3. CNN の softmax 棒グラフ、BNN の平均確率±標準偏差、サンプルごとの予測ラベル分布
4. 前処理後の 28×28 画像、エントロピー / 相互情報量
5. サンプル数・しきい値はスライダーで変更可能

空キャンバスではエラーにせず案内メッセージを出します。

## 再現性

- 乱数シード既定値は `42`（`config.SEED`）
- DataLoader の `num_workers=0`
- 評価結果は `results/metrics.json` と各 PNG

## ライセンス

検証・ブログ用途のサンプルコードです。MNIST / Fashion-MNIST のライセンスに従って利用してください。
