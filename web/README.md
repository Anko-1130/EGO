# AOI Web対話UI

## 起動

最初にAOI独自LLMのチェックポイントを作成します。学習コマンド、評価方法、モデル仕様は [AOI Native LLM](../docs/AOI_NATIVE_LLM.md) を参照してください。

\`\`\`bash
cargo run -p aoi-llm --bin aoi-train -- train ./corpus/train.txt ./models/aoi.aoi \\
  --vocab 4096 --hidden 256 --layers 6 --heads 8 \\
  --context 512 --sequence-length 128 --epochs 3

AOI_MODEL_PATH=./models/aoi.aoi cargo run -p aoi-server
\`\`\`

ブラウザーで \`http://127.0.0.1:3030\` を開きます。推論はAOI独自Transformerとローカルチェックポイントだけで実行します。外部API・外部LLM・APIキー・リモート推論URLは使用しません。チェックポイントが指定されていない場合、サーバーは起動できますがチャットAPIは503を返し、外部モデルへフォールバックしません。

## Scheduled Tasks

AOIのサイドバーにある「Scheduled」から、1回のみ・毎日・毎週・毎月・毎年のタスクを登録・編集・一時停止・再開・削除できます。タスクは AOI_DATA_DIR/scheduled-tasks.json にローカル保存され、AOIサーバーのプロセスが動作している間に実行されます。実行結果は画面から確認できます。ブラウザー通知はAOI画面を開いている間だけ受け取れます。

実行はAOI独自のローカルLLMによるテキスト生成に限定され、メール送信、外部API呼び出し、Web閲覧、OS操作などは実行しません。設計、タイムゾーン、リトライ、再起動復旧、HTTP APIは [AOI Scheduled Tasks](../docs/AOI_SCHEDULED_TASKS.md) を参照してください。

## API

### Health

\`GET /api/v1/health\`

\`\`\`json
{
  "status": "ok",
  "engine": "AOI",
  "assistant": "AOI",
  "inference_ready": true,
  "model": "AOI Native Transformer (...)",
  "ledger_records": 12,
  "persistent_memories": 3
}
\`\`\`

### Chat

\`POST /api/v1/chat\`

\`\`\`json
{
  "conversation_id": null,
  "message": "こんにちは"
}
\`\`\`

応答には \`conversation_id\`、\`message_id\`、\`reply\`、PATHOSの \`affect\`、推論の \`reasoning\` が含まれます。

主な推論テレメトリ：

- \`mode\`: direct / deliberative
- \`complexity_score\`: タスクルーティング用の複雑度指標
- \`inference_passes\`: AOI独自モデルの生成パス数（意味抽出パスを含む）
- \`plan_valid\`: タスク計画JSONの検証結果
- \`parallel_analysis\` / \`analysis_tracks\`: 3役割パスの実行有無と成功数
- \`review_rounds\` / \`review_performed\` / \`review_valid\`: 監査状態
- \`revision_rounds\` / \`revision_applied\`: 修正回数と実施有無
- PATHOS由来の探索・検証・保護・再計画圧力

### Explicit feedback

\`POST /api/v1/feedback\`

\`\`\`json
{
  "conversation_id": "existing-conversation-uuid",
  "message_id": "assistant-message-uuid",
  "rating": 1
}
\`\`\`

\`rating\` は \`1\` または \`-1\` です。同一評価の再送は冪等に扱い、反対評価への上書きは拒否します。

## 推論モード

- \`AOI_REASONING_MODE=auto\`（既定）：タスク特徴とPATHOS Driveに基づいて直接生成または多段階推論を選びます。
- \`AOI_REASONING_MODE=deep\`：多段階推論を常に実行します。
- \`AOI_REASONING_MODE=direct\`：直接生成を使用します。

多段階経路では、タスク計画、主分析、チャレンジ分析、創造的探索、統合、反証監査、必要な修正を実施します。すべて同じAOI独自モデルの重みを使用し、役割プロンプトとサンプリング条件を変えます。別々に学習されたモデルによる独立検証ではありません。

## ローカルモデル設定

- \`AOI_MODEL_PATH\`: AOI独自LLMのローカルチェックポイント（必須）
- \`AOI_REASONING_MODE\`: auto / deep / direct
- \`AOI_DATA_DIR\`: ローカル永続データの保存先（既定 \`./data\`）
- \`AOI_BIND_ADDRESS\`: loopback待受アドレス（既定 \`127.0.0.1:3030\`）
- \`AOI_WEB_DIR\`: Web UIディレクトリ（既定 \`web\`）

外部モデルの選択や外部APIキーの設定項目はありません。

## 保存データ

サーバー側：

- \`AOI_DATA_DIR/experiences.jsonl\`: PECP追記型経験台帳
- \`AOI_DATA_DIR/learning-memory.json\`: 永続意味記憶
- \`AOI_DATA_DIR/conversations/*.json\`: 会話履歴

ブラウザー側：

- 会話一覧と画面状態はブラウザーのローカル保存領域に保持します。
- サーバー側の会話データを削除するAPIは、このランタイムにはありません。

## セキュリティ境界

- 推論入力、会話履歴、モデル重みは外部推論サービスへ送信しません。
- サーバーはloopback以外へのbindを拒否します。
- APIキーや外部推論URLは不要です。
- セッションJSONとPECP台帳は現時点で平文です。暗号化、鍵管理、バックアップ、削除ポリシー、認証、CSRF対策、レート制限、マルチユーザー分離はデプロイ前に別途設計・実装する必要があります。
- 言語モデルからOSコマンドや任意ツールを実行する経路はありません。
- チェックポイントはローカルファイルであり、学習データの収集・配布機能はありません。

## 能力上の注意

学習・推論コードが実装されていることと、ChatGPT相当の学習済み言語能力があることは別です。リポジトリには高性能な事前学習済み重みや大規模コーパスを同梱していません。新規モデルは学習前には有用な会話を行えません。品質は別途用意した学習コーパスと、独立した検証用データセットで評価してください。
