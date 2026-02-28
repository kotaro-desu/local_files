# app（Reactルーティングテスト）

## 概要
React Router v6 と Context API を使ったルーティング・状態管理の学習用プロジェクト。

## 構成
- `routertest/` — Create React App ベースのReactプロジェクト

## 主要ファイル（`routertest/src/`）

| ファイル | 説明 |
|---------|------|
| `App.js` | ルーティング定義（`/` → ComponentA、`/b` → ComponentB）。MessageProviderでContext共有。 |
| `Context.js` | `MessageContext` の定義。`MessageProvider` と `useMessage` フックで状態（message）を提供。 |
| `ComponentA.js` | 入力フォーム画面。テキスト入力 → ComponentC経由で送信 → `/b` へ遷移。 |
| `ComponentB.js` | 遷移先画面。 |
| `ComponentC.js` | 送信処理用の子コンポーネント。 |

## 使用技術
- React 18, React Router DOM v6, Context API
- Create React App
