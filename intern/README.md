# intern（インターン — 物体検出・セグメンテーション）

## 概要
インターンシップ期間中のプロジェクト。ディープラーニングによる物体検出・セグメンテーション技術の
検証と実装。DINO、SAM、Grounded SAM、MaskDINO等のモデルを使用。

## ディレクトリ構成

| ディレクトリ | 説明 |
|-------------|------|
| `dino_and_sam/` | Grounding DINO + SAM（Segment Anything Model）を使った物体検出・セグメンテーション。Zero-shotで画像中の物体を検出しバウンディングボックス/セグメンテーションマスクを生成。Geminiとの連携あり。 |
| `grounded_sam/` | Grounded Segment Anything のクローン。テキスト記述に基づく物体検出とセグメンテーション、Inpainting、音声連携（Whisper）等のデモ。 |
| `mask_dino/` | MaskDINO のクローン。統合的な物体検出・セグメンテーション・パノプティックセグメンテーションモデル。 |

## 主要スクリプト（`dino_and_sam/`）
- `dino.py` / `dino2.py` — Grounding DINO による物体検出
- `sam.py` / `SAM_ikkini.py` / `SAM_kobetsu.py` — SAM によるセグメンテーション
- `gemini.py` / `gemini_bb.py` / `gemini_seg.py` — Gemini APIとの連携
- `make_image.py` — 画像生成ユーティリティ

## 使用技術
- Python（Transformers, PyTorch, OpenCV, PIL）
- Grounding DINO, SAM, MaskDINO, Gemini API
