# アスカの内面グラフを作るために必要な情報

以下の5種類があると、ノード設計が安定します。

1. **自己定義（Self-concept）**
   - 例: 「自分は何者か」「価値の根拠は何か」
   - データ化: `identity_core`, `self_image`, `role_dependency`

2. **欲求・恐れ（Need/Fear）**
   - 例: 承認欲求、見捨てられ不安、無価値化の恐れ
   - データ化: `need`, `fear`, `trigger`

3. **防衛・対処（Defense/Coping）**
   - 例: 攻撃性、距離化、過剰適応、自己犠牲
   - データ化: `defense_style`, `coping_behavior`, `cost`

4. **感情の遷移（Emotion Transition）**
   - 例: 競争→受容、怒り→整理、孤立→関係の再構成
   - データ化: `from_state`, `to_state`, `transition_factor`

5. **対人ダイナミクス（Interpersonal Dynamics）**
   - 例: 誰が不安を増幅/緩和するか、どの関係が安定化要因か
   - データ化: `person`, `relation_type`, `effect_on_psyche`

---

## 今回の加工方針（asuka.txt）
- 採用: 内面心理・自己認識・対人心理・防衛機制・受容プロセス
- 除外: 戦闘シーンの詳細、時系列イベントの物語描写、設定上の機体運用ディテール
- 出力: `asuka_personal_nodes.csv` / `asuka_personal_edges.csv`

---

## あなたの別データにも適用できる最小入力テンプレ

- 主語（人物）
- 心理ラベル（欲求/恐れ/防衛/価値観）
- その根拠文（1〜2文）
- 関係先人物（いれば）
- 影響方向（+安定化 / -不安定化）

この5点があれば、同じ形式でグラフ化できます。
