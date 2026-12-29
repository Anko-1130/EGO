# AOI Web対話UI

黒基調・白アクセントのレスポンシブチャットUIです。Rustの `aoi-server` がこのディレクトリを同一オリジンで配信し、`/api/v1/*` のAPIも同じホストで受け付けます。

## 起動

リポジトリルートで、推論プロバイダーの環境変数を設定してから実行します。

```bash
export AOI_API_KEY="your-provider-api-key"
export AOI_MODEL="your-chat-completions-model"
export AOI_BASE_URL="https://api.openai.com/v1"
export AOI_REASONING_MODE="auto" # auto / deep / direct
# 任意: 別モデルを反証レビューに使用
export AOI_ANALYST_MODEL="analysis-model-id"
export AOI_CRITIC_MODEL="critic-model-id"
export AOI_REVIEW_MODEL="review-model-id"
# 任意: 意味抽出・長期記憶に使う専用モデル
export AOI_LEARNING_MODEL="small-learning-model-id"
cargo run -p aoi-server
```

ブラウザーで `http://127.0.0.1:3030` を開きます。AOI_BASE_URLはOpenAI Chat Completions互換のAPIベースURLです。APIキーとモデル名の両方が未設定ならサーバーは起動できますが、チャットAPIは503を返し、架空の返答は生成しません。

## Renderへのデプロイ

リポジトリ直下の `render.yaml` を使ってBlueprintとしてデプロイできます。Render Web Serviceでは `PORT` を自動検出し、`0.0.0.0` で待ち受けます。ローカル開発時は従来どおり `127.0.0.1:3030` です。

Render DashboardのEnvironmentで次のSecretを設定してください。

- `AOI_API_KEY`: 推論プロバイダーのAPIキー
- `AOI_MODEL`: 使用するChat Completions互換モデルID
- `AOI_ACCESS_TOKEN`: 32文字以上のランダムな専用アクセスキー（APIキーとは別の値）

`AOI_ACCESS_TOKEN` はチャット・評価APIを保護します。ブラウザーでは初回送信時に入力し、そのタブのsessionStorageにだけ保持します。URLやGitへ秘密情報を含めないでください。Health endpointは接続確認用として公開されます。

**データ保持に注意:** Render Freeのファイルシステムは永続ストレージではありません。再デプロイやインスタンス再起動で `data/` 内の会話・PECP経験台帳・長期意味記憶が失われる可能性があります。まず無料環境で対話動作を確認し、AOIの学習履歴を保持する段階で有料Web ServiceにPersistent Diskを `/var/data` で接続し、`AOI_DATA_DIR=/var/data` を設定してください。Freeインスタンスは一定時間アクセスがないとスリープし、次のアクセスで起動待ちが発生します。

## API

### Health

`GET /api/v1/health`

```json
{
  "status": "ok",
  "engine": "AOI",
  "assistant": "AOI",
  "provider_configured": true,
  "model": "configured-model",
  "ledger_records": 12,
  "persistent_memories": 6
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
  "reasoning": {
    "mode": "deliberative",
    "complexity_score": 3,
    "provider_calls": 9,
    "learning_extraction_calls": 1,
    "learning_extraction_succeeded": true,
    "drive_triggered_deliberation": false,
    "review_budget": 2,
    "exploration_pressure": 0.71,
    "verification_pressure": 0.82,
    "protection_pressure": 0.12,
    "replanning_pressure": 0.28,
    "plan_valid": true,
    "parallel_analysis": true,
    "analysis_tracks": 3,
    "review_rounds": 2,
    "review_performed": true,
    "review_valid": true,
    "revision_rounds": 1,
    "revision_applied": true,
    "review_status": "accepted"
  },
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

## 推論モード

- AOI_REASONING_MODE=auto（既定）: 依頼の複雑度を判定し、複雑な依頼では計画・並列分析・統合・反証監査を行います。
- AOI_REASONING_MODE=deep: すべての依頼で並列分析・統合・監査を実行します。
- AOI_REASONING_MODE=direct: すべての依頼を1回の生成で処理します。
- AOI_ANALYST_MODEL / AOI_CRITIC_MODEL / AOI_REVIEW_MODEL: 任意。主分析・独立チャレンジ・反証監査を別モデルにできます。未指定時はAOI_MODELを共有します。
- AOI_LEARNING_MODEL: 任意。毎ターンの意味抽出・記憶更新を小型モデルなどへ分離できます。未指定時はAOI_MODELを使用します。

多段階経路では、タスク計画の後に主分析・独立チャレンジ・創造的探索の3系統を並列実行し、候補回答を統合します。その後、PATHOSのExplore / Verify / Protect / Replan Driveと高次情動信号に応じて探索温度と監査予算を調整します。途中の内部思考文や計画原文はUIへ表示せず、実際のプロバイダー呼び出し数、並列分析系統数、監査・修正回数、および推論制御テレメトリを示します。役割別モデルを分離すると視点の独立性を高められますが、外部ソース照合や実行検証ではありません。

## 保存データ

- `AOI_DATA_DIR`（既定 `./data`）にPECPの追記型経験台帳、会話JSON、長期意味記憶 `learning-memory.json` を保存します。
- 長期意味記憶は、明示された好み・目標・プロジェクト仕様・定義・訂正・ユーザーが教えた知識を元発話引用付きで選択的に保持し、関連する次の会話に再投入します。訂正は既存キーを更新し、回答評価は記憶の有用性優先度に反映します。会話全文をそのまま無期限保存する方式ではありません。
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
