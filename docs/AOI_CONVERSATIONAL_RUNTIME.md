# AOI Conversational Runtime

## 目的と実行境界

AOIの対話ランタイムは、ブラウザー、Rustサーバー、AOI独自LLM、PATHOS、PECP、永続セッションをローカルで接続します。

**外部API、外部LLM、外部推論サービス、APIキー、リモートモデルのフォールバックは使用しません。** 推論は \`aoi-llm\` が実装するTransformerと、ローカルに配置したAOIチェックポイントだけで実行します。チェックポイントが未設定・不正・未学習の場合、チャットは明示的に利用不可を返し、他のAIサービスへ接続しません。

## 構成

\`\`\`text
Browser UI (web/)
   |
   v
aoi-server (127.0.0.1:3030)
   |
   +-- SessionStore
   |     +-- per-conversation async mutex
   |     +-- bounded message history
   |     +-- atomic JSON persistence
   |
   +-- Semantic Learning Adapter
   |     +-- topic and dialogue-signal extraction
   |     +-- explicit preference / goal / project / fact memory
   |     +-- correction-aware upsert and relevance retrieval
   |     +-- bounded local JSON persistence
   |
   +-- PATHOS / PECP
   |     +-- affect and Drive generation
   |     +-- associative and hippocampal-inspired memory
   |     +-- self-assessment and knowledge index
   |     +-- append-only hash-chained experience ledger
   |
   +-- AOI Native Runtime
         +-- local checkpoint loader
         +-- AOI BPE tokenizer
         +-- AOI-owned Transformer and tensor operations
         +-- generation and decoding
         +-- local multi-pass reasoning
\`\`\`

## 認知ターン

1. リクエストサイズ、本文、会話UUIDを検証します。
2. 会話ごとのロックで同一会話のターンを直列化します。モデル推論中にグローバル認知ロックは保持しません。
3. AOI独自LLMが最新発話を解析し、話題タグと新規性・目標関連性・情報利得・不確実性・進捗・障害などの対話シグナルを構造化します。
4. 明示された長期目標・好み・プロジェクト仕様・定義・知識・訂正を抽出し、安定キーで永続記憶へ追加または更新します。各候補には元発話からの根拠引用を要求し、引用が元発話に存在しない候補は保存しません。
5. 現在の話題に関連する記憶を検索し、最新の明示的訂正を優先して推論コンテキストへ戻します。
6. 対話シグナルと話題タグをPATHOS/PECPへ渡します。ユーザー発話は未検証の観測であり、結果価値・真偽・危険性を捏造しません。
7. 現在のPATHOS情動チャネル、高次情動複合信号、社会的配慮信号、Drive候補、人格傾向、PECP自己評価、知識索引、長期記憶をモデルの入力コンテキストへ入れます。
8. 複雑な依頼では、AOI独自LLMで計画・主分析・チャレンジ分析・創造的探索・統合・反証監査・修正を実施します。
9. 応答と情動・推論テレメトリを会話ストアへ保存します。
10. ユーザーが明示的に評価した場合だけ、別の経験としてPECPへ記録します。

モデル推論が失敗しても回答を捏造しません。ユーザー発話は受信済み観測であるため、推論失敗時にもその観測記録は残ります。

## 適応型・多段階推論

### モード

- \`AOI_REASONING_MODE=auto\`（既定）：文字量、複数質問、プログラミング・数学・計画などのタスク特徴とPATHOSのDriveから直接生成か多段階処理かを選びます。
- \`AOI_REASONING_MODE=deep\`：常に多段階経路を使用します。
- \`AOI_REASONING_MODE=direct\`：常に直接生成経路を使用します。

タスク分類と複雑度はルーティング用の信号であり、モデル能力や回答品質の測定値ではありません。

### Deliberative path

1. **Task plan**：要求、制約、依存関係、前提、検証項目を構造化します。不正なJSONは境界付きの汎用計画へ置き換えます。
2. **Parallel analysis**：主分析・チャレンジ分析・創造的探索をtokio::join!で並列実行します。すべて同じAOIモデルの重みを利用し、役割プロンプトとサンプリング条件を変えます。これは別々に学習されたモデルによる独立検証ではありません。
3. **Synthesis**：一致点・不一致点・別解を統合し、ユーザーの目標と要求範囲を維持した回答案を作ります。
4. **Adversarial audit**：元の要求と計画に照らして、根拠、論理、要件漏れ、反例、数値、コード、セキュリティ、性能を監査します。
5. **Targeted repair**：具体的な欠陥がある場合に修正し、最大2回まで監査・修正します。

### PATHOS駆動の推論制御

PATHOSのDrive強度と確信度をReasoningControlへ渡し、好奇心・警戒・認知的緊張なども併用します。

- **Auto**：複雑度に加え、Explore / Verify / Protect / ReplanやCognitive Tensionが十分に高い場合は短い入力でも多段階推論を起動します。
- **Direct**：明示的な直接モードを優先します。
- **Deep**：常に多段階推論を行います。
- **Creative Explorer**：Explore DriveとCuriosityから探索サンプリング温度を調整します。
- **Audit budget**：Verify、Protect、Cognitive Tensionに応じて最大2回の監査・修正機会を割り当てます。

情動は事実判断を上書きせず、探索と検証へ配分する処理量を調整します。

## 継続学習と長期意味記憶

意味抽出は各ターンの最新ユーザー発話から話題タグ、対話シグナル、明示された長期情報を抽出します。保存対象は preference / goal / project / fact / definition / correction です。安定キーが一致する訂正は既存項目を更新し、同内容の再言及は強化回数を増やします。

記憶は \`AOI_DATA_DIR/learning-memory.json\` に最大256件、最大1 MiBで保存します。項目ごとに抽出確信度、重要度、元発話引用、参照元メッセージID、最終更新時刻を保持し、現在の発話に関連する記憶だけを推論コンテキストへ戻します。明示的な👍/👎評価は、参照元ターンの記憶項目へ有用性信号として反映し、次回の検索優先度を調整します。評価は内容の真偽や確信度を変更しません。

この機構はユーザーが明示した情報を保持して次の関連会話で再利用するものです。保存情報は文脈情報であり、独立に検証された世界知識として扱いません。生成した回答を自動的に真実として記憶する機構や、外部Webを自律巡回する機構は含みません。

## フィードバック学習

回答結果の価値は、明示的な評価APIだけが記録します。評価はユーザーが感じた有用性の信号であり、事実の正確性や真実の証明ではありません。同じ評価の再送は許可し、既存評価を反対方向へ書き換える操作は拒否します。

## ローカルモデルの作成と起動

モデルの構築・学習・評価・保存方法は [AOI Native LLM](AOI_NATIVE_LLM.md) を参照してください。

\`\`\`bash
cargo run -p aoi-llm --bin aoi-train -- train ./corpus/train.txt ./models/aoi.aoi \\
  --vocab 4096 --hidden 256 --layers 6 --heads 8 \\
  --context 512 --sequence-length 128 --epochs 3

AOI_MODEL_PATH=./models/aoi.aoi cargo run -p aoi-server
\`\`\`

学習済みチェックポイントはローカルファイルとしてロードします。モデル未設定時、\`GET /api/v1/health\` は \`inference_ready: false\` を返し、\`POST /api/v1/chat\` は503を返します。外部サービスへの自動切替はありません。

## Scheduled tasks

The local one-time and recurring scheduler is documented in [AOI Scheduled Tasks](AOI_SCHEDULED_TASKS.md). It persists tasks under AOI_DATA_DIR/scheduled-tasks.json and executes them through the AOI-owned local model only. The AOI server process must remain running. Browser notifications require the AOI page to be open and notification permission; there is no remote push service. No external API, LLM, remote scheduler, or action provider is used.

## API

- \`GET /api/v1/health\`
- \`POST /api/v1/chat\` — \`conversation_id\` と \`message\`
- \`POST /api/v1/feedback\` — \`conversation_id\`、\`message_id\`、\`rating\`

チャット応答は \`conversation_id\`、\`message_id\`、\`reply\`、情動テレメトリ、推論テレメトリを返します。\`inference_passes\` はAOI独自モデルの生成パス数を示します。意味抽出パスは追加のローカル生成として計上されます。

## 設定

- \`AOI_MODEL_PATH\`：AOI独自LLMのチェックポイントファイル（必須）
- \`AOI_REASONING_MODE\`：auto / deep / direct
- \`AOI_DATA_DIR\`：ローカルデータディレクトリ。既定値は \`./data\`
- \`AOI_BIND_ADDRESS\`：loopback待受アドレス。既定値は \`127.0.0.1:3030\`
- \`AOI_WEB_DIR\`：静的Webディレクトリ。既定値は \`web\`

外部APIキーや外部モデルのURLを設定する項目はありません。サーバーはloopback以外へのbindを拒否します。

## リソース上限とセキュリティ境界

- HTTPリクエスト本文：48 KiB
- ユーザー発話：12,000 UTF-8 bytes
- モデルへ渡す履歴：直近24件・本文合計48 KiBまで
- 起動時に読むセッション数：最大128
- 1セッションのメッセージ数：最大40
- 1セッションJSON：最大3 MiB
- PECP台帳：最大100,000レコード、既存の64 MiB上限
- 長期意味記憶：最大256件、1 MiB、スキーマバージョン2

セッションJSONとPECP台帳は現時点で平文です。暗号化、鍵管理、バックアップ、削除ポリシー、認証、CSRF防御、レート制限、マルチユーザー分離はデプロイ時の追加作業です。言語モデルからOSコマンドや任意ツールを実行する経路はありません。PECP ExecutionGatewayは独立したままであり、迂回できません。

## 既知の能力境界

- AOI Native LLMは実行可能な学習・推論ソフトウェアですが、学習済みの高性能重みや大規模な事前学習コーパスはリポジトリに含まれません。新規初期化した重みは、十分に学習するまで有用な会話応答を生成できません。
- 同じモデル重みを用いた複数役割のレビューは、独立したモデルや外部の事実検証者と同等ではありません。
- 現在のネイティブモデルはCPU FP32で動作し、KV cache、量子化カーネル、GPU推論、分散学習はありません。
- PATHOSに渡す一部入力特徴は意味抽出モデルの出力に依存します。抽出結果はユーザー発話の証拠引用などの検証を経て扱います。
- 会話本文全体を長期意味記憶として検索する機能は未実装です。
- ユーザーフィードバックは有用性の信号であり、正確性のラベルではありません。独立したファクトチェックや出典検証は実装していません。
- 実機・ブラウザー・長時間運用・モデル品質の比較検証は、このコードの実装とは別に評価する必要があります。
