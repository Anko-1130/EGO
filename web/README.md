# AOI Web対話UI

黒基調・白アクセントのレスポンシブチャットUIです。Rustの `ego-server` がこのディレクトリを同一オリジンで配信し、`/api/v1/*` のAPIも同じホストで受け付けます。

## 起動

リポジトリルートで、推論プロバイダーの環境変数を設定してから実行します。

```bash
export EGO_LLM_API_KEY="your-provider-api-key"
export EGO_LLM_MODEL="your-chat-completions-model"
export EGO_LLM_BASE_URL="https://api.openai.com/v1"
cargo run -p ego-server
```

ブラウザーで `http://127.0.0.1:3030` を開きます。EGO_LLM_BASE_URLはOpenAI Chat Completions互換のAPIベースURLです。HTTPSを必須とし、HTTPはlocalhostへの接続に限って許可します。APIキーとモデル名の両方が未設定ならサーバーは起動できますが、チャットAPIは503を返し、架空の返答は生成しません。

## API

### Health

`GET /api/v1/health`

```json
{
  "status": "ok",
  "engine": "EGO",
  "assistant": "AOI",
  "provider_configured": true,
  "model": "configured-model",
  "ledger_records": 12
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

成功時の応答：

```json
{
  "conversation_id": "server-generated-uuid",
  "message_id": "assistant-message-uuid",
  "reply": "AOIからの応答",
  "affect": {
    "wonder": 0.42,
    "awe_like": 0.12,
    "determination": 0.30,
    "relief": 0.08,
    "epistemic_humility": 0.64,
    "cognitive_tension": 0.20,
    "empathic_resonance": 0.00,
    "care_motivation": 0.00,
    "interpersonal_caution": 0.00
  }
}
```

### Explicit feedback

`POST /api/v1/feedback`

```json
{
  "conversation_id": "server-generated-uuid",
  "message_id": "assistant-message-uuid",
  "rating": 1
}
```

`rating` は `1`（役に立った）または `-1`（改善が必要）です。同じ評価の再送は冪等で、反対評価への変更は拒否します。評価は有用性に関するユーザーの明示的信号であり、回答の事実正確性を証明するものではありません。

## 保存データ

- `EGO_DATA_DIR`（既定 `./data`）にPECPの追記型経験台帳と会話JSONを保存します。
- ブラウザー側にもUI履歴を保存します。ブラウザー側の履歴とサーバー側会話は別の保存先です。
- サーバー側の会話は平文JSONです。共有端末では使用しないでください。データディレクトリへのOSアクセスを制限し、必要なバックアップ・削除・暗号化を運用側で管理してください。
- `.gitignore` で既定の `data/` はGit管理対象外です。

## セキュリティ境界

- 既定待受は `127.0.0.1:3030`。サーバーはloopback以外へのbindを拒否します。
- APIキーはRustサーバーの環境変数からだけ読み込み、ブラウザーへ返しません。
- 入力サイズ、応答サイズ、会話数、履歴件数に上限があります。
- 推論プロバイダーへの送信では、保存済みの直近会話と現在の発話が外部サービスへ送られます。機密情報を入力する前に、設定先プロバイダーのデータ保持・利用条件を確認してください。
- リモート公開用の認証・CSRF防御・利用者ごとの分離は、このローカルランタイムには実装していません。loopback制約を外したり、未認証のままインターネットへ公開したりしないでください。リモート利用には認証・CSRF・レート制限・テナント分離を持つゲートウェイが別途必要です。
- LLM出力は未信頼データとして扱い、UIはDOMのtextContentへ描画します。推論ランタイムからOSコマンドや任意ツールを実行する経路は接続していません。
- PATHOSの情動値は機能的な制御テレメトリであり、主観的感情や意識の証明ではありません。
