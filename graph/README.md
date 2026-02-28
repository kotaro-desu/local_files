# graph（キャラクター心理グラフ分析 — Talk Like a Graph）

## 概要
テキストデータから心理・対人関係のグラフを構築・可視化するプロジェクト。
「Talk Like a Graph」論文に基づくグラフ構造データの処理と、
エヴァンゲリオンのアスカの心理分析グラフが含まれる。

## 主要ファイル

| ファイル | 説明 |
|---------|------|
| `build_asuka_graph.py` | ノード/エッジCSVから NetworkX の有向グラフ（GraphML）を構築 |
| `visualize_asuka_graph.py` | GraphMLからノードタイプ別に色分けしたグラフを可視化・PNG出力（japanize-matplotlib使用） |
| `asuka_graph_spec.md` | グラフ設計の仕様書（自己定義・欲求/恐れ・防衛/対処・感情遷移・対人ダイナミクス） |
| `asuka.txt` | アスカの心理・対人関係テキストデータ |
| `asuka_personal_nodes.csv` | ノード定義CSV |
| `asuka_personal_edges.csv` | エッジ定義CSV |

## ディレクトリ
- `talk-like-a-graph/` — Talk Like a Graph 論文の関連コード
- `tlag_data/` — Talk Like a Graph データセット
- `tlag_tasks/` — Talk Like a Graph タスク定義

## 使用技術
- Python（NetworkX, matplotlib, japanize-matplotlib）
