# rob（Roboflow Sports — コンピュータビジョン×スポーツ分析）

## 概要
[Roboflow](https://github.com/roboflow/sports) のスポーツ向けコンピュータビジョンツールキットのクローン。
物体検出・画像セグメンテーション・キーポイント検出等をスポーツ分析に適用するためのツール群。

## 内容
- `sports/` — Python パッケージ本体（ボール追跡、ジャージ番号読み取り、選手追跡等）
- `examples/` — 使用例

## 主な対象課題
- ボール追跡（高速移動する小さなボール）
- ジャージ番号読み取り
- 選手追跡・再識別
- カメラキャリブレーション

## 使用技術
- Python（Roboflow, Supervision, OpenCV）
