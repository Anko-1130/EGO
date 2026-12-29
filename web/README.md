# AOI Web対話UI

黒基調・白アクセントのレスポンシブ対話UIです。Rustの `aoi-server` がこのディレクトリを同一オリジンで配信し、`/api/v1/*` のAPIを受け付けます。

## 起動

外部AIサービスのAPIキー・モデル名・URLは必要ありません。リポジトリルートで実行します。

```bash
cargo run -p aoi-server
```

ブラウザーで `http://127.0.0.1:3030` を開きます。

## API

### Health

`GET /api/v1/health`

```json
{
  "status": "ok",
  "engine": "AOI",
  "assistant": "AOI",
  "inference_mode": "native_local",
  "ledger_records": 12,
  "persistent_memories": 6,
  "knowledge_records": 8
}
```

### Chat

`POST /api/v1/chat`

```json
{
  "conversation_id": null,
  "message": "質問本文"
}
```

応答には会話ID、回答ID、応答本文、任意の計画ID、PATHOS情動テレメトリ、ネイティブ推論テレメトリが含まれます。

### Explicit feedback

`POST /api/v1/feedback`

```json
{
  "conversation_id": "server-generated-uuid",
  "message_id": "assistant-message-uuid",
  "rating": 1
}
```

`rating` は `1` または `-1` です。これはユーザーが示す有用性の信号であり、回答の事実正確性の証明ではありません。

### Plan outcome

`POST /api/v1/plans/outcome`

計画ID、ステップID、成功可否、結果説明を送信します。結果はユーザー報告として保存され、独立観測済みとは扱いません。

## 推論モード

- `auto`: 入力複雑度とPATHOS制御信号に応じて直接処理または追加検討を選択します。
- `deep`: 追加検討経路を選択します。
- `direct`: 直接処理を優先します。

現行の追加検討はローカル解析結果に対する処理であり、複数LLMの並列実行や独立モデルによる監査ではありません。UIのテレメトリは実際の処理状態を示し、未実行のレビュー・修正を実施済みとは表示しません。

## 保存データ

`AOI_DATA_DIR`（既定 `./data`）に会話、経験台帳、長期意味記憶、知識候補、計画、学習状態を保存します。ブラウザー側のUI履歴はサーバー保存とは別です。

## セキュリティ境界

- 既定待受は `127.0.0.1:3030` です。サーバーはループバック以外へのbindを拒否します。
- このブランチの推論経路は外部AI APIへ接続しません。
- 入力サイズ・保存件数・各ストアのサイズには上限があります。
- 永続ストアは平文です。OS側でデータディレクトリへのアクセスを制限してください。
- インターネットへ未認証で公開しないでください。認証、CSRF防御、レート制限、マルチユーザー分離はこのローカルランタイムの提供範囲外です。
- PATHOSの情動値は機能的な制御テレメトリであり、主観的感情や意識の証明ではありません。
