# AOI Conversational Runtime

## 目的

既存のEGO認知コアを、実際に利用できるローカル対話アプリケーションへ接続する縦断実装です。ブラウザー入力、セッション管理、PATHOS評価、PECP状態更新、推論、応答保存、明示的フィードバックまでを一つの実行経路として統合します。

外部推論プロバイダーへの接続は、AGI・意識・自律的な科学的発見を成立させるものではありません。AOIの言語生成能力は、設定された外部推論エンドポイントが提供します。

## 構成

```text
Browser (web/)
  │ same-origin JSON
  ▼
ego-server (127.0.0.1:3030)
  ├── SessionStore
  │     ├── per-conversation async mutex
  │     ├── bounded message history
  │     └── atomic JSON replacement
  │
  ├── PATHOS / PECP
  │     ├── user-message observation
  │     ├── affect and Drive generation
  │     ├── associative + hippocampal memory
  │     ├── self-assessment and knowledge index
  │     └── append-only, hash-chained experience ledger
  │
  └── OpenAI Chat Completions-compatible provider
        ├── HTTPS by default
        ├── bearer credential held server-side
        ├── bounded recent context
        └── non-streaming response with size limit
```

## 認知ターン

1. リクエストサイズ、本文、会話UUIDを検証します。
2. 会話ごとのロックで同一会話のターンを直列化します。外部推論中にグローバル認知ロックは保持しません。
3. ユーザー発話を上限付きの観測値へ変換します。語彙多様性とユニークトークン数は浅い新規性・情報量シグナルに限り、感情・意図・真偽・危険性を本文から推定しません。
4. ユーザー発話をPECPへ記録します。検証済み結果ではないため、結果価値は中立、結果確信度はゼロです。
5. 現在のPATHOS情動チャネル、高次情動複合信号、Drive候補、人格傾向、PECP自己評価、知識索引の要約を読み取ります。
6. その認知スナップショットと直近会話履歴を推論コンテキストに入れます。
7. 現在の発話とともに設定プロバイダーへ送信します。このランタイムにはツール実行能力やExecutor権限を与えていません。
8. 応答と情動テレメトリを会話ストアへ保存します。
9. ユーザーが明示的に評価した場合だけ、別の経験としてPECPへ記録します。

プロバイダーが失敗しても回答を捏造しません。ユーザー発話は受信済み観測であるため、推論失敗時にもその観測記録は残ります。

## フィードバック学習

回答結果の価値は、明示的な評価APIだけが記録します。イベントIDは会話と回答の組から決定的に作り、再送はPECP台帳上で冪等に扱います。

評価はユーザーが感じた有用性の信号であり、事実の正確性や真実の証明ではありません。同じ評価の再送は許可し、既存評価を反対方向へ書き換える操作は拒否します。

## API

- `GET /api/v1/health`
- `POST /api/v1/chat` — `conversation_id` と `message`
- `POST /api/v1/feedback` — `conversation_id`、`message_id`、`rating`

チャット応答には `conversation_id`、`message_id`、`reply` と、ブラウザーUIが使う9つの高次情動テレメトリ値を含みます。

## 設定

- `EGO_LLM_API_KEY`: プロバイダー認証情報
- `EGO_LLM_MODEL`: プロバイダーのモデル識別子
- `EGO_LLM_BASE_URL`: Chat Completions互換APIのベースURL。既定値は `https://api.openai.com/v1`
- `EGO_DATA_DIR`: ローカルデータディレクトリ。既定値は `./data`
- `EGO_BIND_ADDRESS`: loopback待受アドレス。既定値は `127.0.0.1:3030`
- `EGO_WEB_DIR`: 静的Webディレクトリ。既定値は `web`

サーバーはloopback以外へのbindを拒否します。プロバイダーURLはHTTPSを要求し、HTTPはlocalhost接続に限り許可します。認証情報をブラウザーへ送信したり、ログへ出力したりしません。

## リソース上限

- HTTPリクエスト本文: 48 KiB
- ユーザー発話: 12,000 UTF-8 bytes
- プロバイダー応答本文: 256 KiB、抽出した応答テキスト: 30,000 bytes
- プロバイダーへ送る履歴: 直近24件・本文合計48 KiBまで
- 起動時に読むセッション数: 最大128
- 1セッションのメッセージ数: 最大40
- 1セッションJSON: 最大3 MiB
- PECP台帳: 最大100,000レコード、既存の64 MiB上限

## 既知の制限

- 推論プロバイダーは外部モデルサービスです。モデル能力、データ保持、可用性、遅延、費用は設定先サービスに依存します。
- 認知コンテキストを推論へ渡しますが、モデルがそれに従うことや、回答品質が向上することを保証しません。
- PATHOSへ渡す入力特徴は浅い語彙統計に限られます。意味理解に基づく観測アダプターは未実装です。
- 既存の経験台帳には構造化された経験メタデータを保存し、会話本文は別のセッションストアへ保存します。会話本文を長期意味記憶として検索する機能は未実装です。
- ユーザーフィードバックは有用性の信号であり、正確性のラベルではありません。独立したファクトチェックや出典検証は実装していません。
- セッションJSONとPECP台帳は平文です。暗号化、鍵管理、バックアップ、削除ポリシー、認証、CSRF防御、レート制限、マルチユーザー分離はデプロイ作業として残ります。
- 言語モデルからOSコマンドや任意ツールを実行する経路はありません。PECP ExecutionGatewayは独立したままであり、迂回できません。
