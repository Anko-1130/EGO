# AOI Conversational Runtime

## 目的

AOIの認知コアを、実際に利用できるローカル対話アプリケーションへ接続する縦断実装です。ブラウザー入力、セッション管理、PATHOS評価、PECP状態更新、推論、応答保存、明示的フィードバックまでを一つの実行経路として統合します。

外部推論プロバイダーへの接続は、AGI・意識・自律的な科学的発見を成立させるものではありません。AOIの言語生成能力は、設定された外部推論エンドポイントが提供します。

## 構成

```text
Browser (web/)
  │ same-origin JSON
  ▼
aoi-server (127.0.0.1:3030)
  ├── SessionStore
  │     ├── per-conversation async mutex
  │     ├── bounded message history
  │     └── atomic JSON replacement
  │
  ├── Semantic Learning Adapter
  │     ├── topic and dialogue-signal extraction
  │     ├── durable preference / goal / project / fact memory
  │     ├── correction-aware upsert and relevance retrieval
  │     └── bounded JSON persistence (learning-memory.json)
  │
  ├── PATHOS / PECP
  │     ├── semantically enriched user-message observation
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
3. 意味抽出モデルが発話を解析し、話題タグと新規性・目標関連性・情報利得・不確実性・進捗・障害などの対話シグナルを構造化します。
4. 長期目標・好み・プロジェクト仕様・定義・ユーザーが教えた知識・明示的訂正を抽出し、安定キーで永続記憶へ追加または更新します。各候補には元発話からの完全一致引用を要求し、引用が元発話に存在しない候補は保存しません。曖昧な推測や機微情報は保存対象にしません。
5. 現在の話題に関連する記憶を検索し、最新の明示的訂正を優先して推論コンテキストへ戻します。
6. 意味的な対話シグナルと話題タグをPATHOS/PECPへ渡します。ユーザー発話は未検証の観測であり、結果価値・真偽・危険性を捏造しません。
7. 現在のPATHOS情動チャネル、高次情動複合信号、社会的配慮信号、Drive候補、人格傾向、PECP自己評価、知識索引、長期記憶を推論コンテキストへ入れます。
8. 複雑な依頼では、主分析・独立チャレンジ・創造的探索の3系統を並列実行して統合し、反証監査と必要な修正を行います。
9. 現在の発話とともに設定プロバイダーへ送信します。このランタイムにはツール実行能力やExecutor権限を与えていません。
10. 応答と情動テレメトリを会話ストアへ保存します。
11. ユーザーが明示的に評価した場合だけ、別の経験としてPECPへ記録します。

プロバイダーが失敗しても回答を捏造しません。ユーザー発話は受信済み観測であるため、推論失敗時にもその観測記録は残ります。

## 適応型・並列多段階推論

### モード

- AOI_REASONING_MODE=auto（既定）: 文字量、複数質問、複雑な作業語、コード構文などを使った軽量ヒューリスティックで複雑度を判定します。スコア2以上を多段階経路へ送ります。
- AOI_REASONING_MODE=deep: 常に多段階経路を使います。
- AOI_REASONING_MODE=direct: 常に単段階の直接生成を使います。

このスコアはタスクルーティング用のヒューリスティックであり、モデル能力や回答品質の測定値ではありません。

### Deliberative path

1. **Task plan**: 要求、制約、依存関係、前提、検証項目を構造化し、不正なJSONは境界付きの汎用計画へ置き換えます。
2. **Parallel analysis**: 主分析・独立チャレンジ・創造的探索をtokio::join!で並列実行します。個別系統が失敗しても、他の系統が成功すれば縮退して続行します。すべて失敗した場合だけ処理を失敗させます。
3. **Synthesis**: 3系統の一致点・不一致点・別解を統合し、ユーザーの目標と要求範囲を維持した完全な回答案を作ります。
4. **Adversarial audit**: 元の要求と計画に照らして、根拠、論理、要件漏れ、反例、数値、コード、セキュリティ、性能を監査します。
5. **Targeted repair**: 指摘がある場合にだけ修正し、再監査します。監査・修正ループは最大2回で停止します。

単純な質問は意味抽出1回＋回答生成1回です。複雑な依頼は意味抽出を含めて監査結果に応じて6〜10回程度のプロバイダー呼び出しです。3系統の分析は並列実行されるため、API呼び出し数と逐次レイテンシは異なります。

### 役割別モデル

- AOI_MODEL: 既定の回答モデル
- AOI_ANALYST_MODEL: 主分析モデル。未指定時はAOI_MODEL
- AOI_CRITIC_MODEL: 独立チャレンジ分析モデル。未指定時はAOI_MODEL
- AOI_REVIEW_MODEL: 反証監査モデル。未指定時はAOI_MODEL
- AOI_LEARNING_MODEL: 意味抽出・長期記憶専用モデル。未指定時はAOI_MODEL

モデルを分離すると役割間の視点差を利用できます。すべて同じモデルでも並列処理は動きますが、独立した知識源になるわけではありません。

### PATHOS駆動の適応型推論制御

PATHOSのDriveを単なるプロンプト表示で終わらせず、推論実行ポリシーへ接続します。Driveの強度と確信度を掛け合わせた値をReasoningControlへ渡し、現在の好奇心・警戒・認知的緊張も併用します。

- **Auto**: 通常は複雑度スコアで推論経路を選びます。さらにExplore 0.78以上、Verify 0.55以上、Protect 0.62以上、Replan 0.58以上、またはCognitive Tension 0.72以上なら、短い入力でも多段階推論を起動します。
- **Direct**: 明示的な直接モードを優先し、Driveによる多段階化は行いません。
- **Deep**: 常に多段階推論を行います。
- **Creative Explorer**: Explore DriveとCuriosityが高いほど探索系統の温度を上げます（0.25〜0.8に制限）。
- **Audit budget**: Verify、Protect、Cognitive Tensionが強い場合は最大2回の監査・修正機会を割り当て、それ以外の多段階推論では1回を基本とします。

すべての制御値は有限な0〜1へクランプしてから使用します。情動が事実判断を上書きするのではなく、どれだけ探索し、どれだけ検証工程へ資源を割り当てるかを調整します。

### UI telemetry

各回答に以下を返し、サーバー会話JSONとブラウザー履歴へ保存します。

- mode: direct または deliberative
- complexity_score: ルーティング用ヒューリスティック値（モデル能力の評価値ではありません）
- drive_triggered_deliberation: PATHOSのDriveがAuto経路を多段階推論へ切り替えたか
- review_budget: 現在の情動・動機状態から割り当てた監査回数
- exploration_pressure / verification_pressure / protection_pressure / replanning_pressure: 推論実行へ渡した各制御圧力
- provider_calls: 実際に試行したプロバイダー呼び出し数
- plan_valid: タスク計画JSONの検証結果
- parallel_analysis、analysis_tracks: 並列分析の実行有無と成功系統数
- review_rounds、review_performed、review_valid: 監査回数・実行有無・形式検証結果
- revision_rounds、revision_applied: 修正回数と修正実施有無
- review_status: 受理、監査未完了、修正上限到達などの状態

画面のラベルは、これらの実行テレメトリだけを示します。内部思考文、非公開の推論過程、計画JSON、レビュー原文は表示しません。

### 品質と制限

このパイプラインは、同じ依頼に対して複数の視点・工程を順に適用し、漏れや矛盾を発見して修正する機会を増やします。ただし、同一モデルによる自己レビューは独立した検証者ではありません。別レビュー用モデルを指定した場合も、Web検索、出典認証、コンパイル、テスト実行を行うわけではありません。モデルが誤った計画やレビューを返す可能性は残ります。

各ターンでは意味抽出リクエストが1回追加されます。AOI_LEARNING_MODELへ小型モデルを指定すると、意味抽出の費用を回答生成モデルから分離できます。複雑な依頼では監査結果に応じて全体で6〜10回程度のリクエストを行うため、トークン消費と費用が増えます。3系統の分析は並列なので、総呼び出し数が逐次レイテンシになるわけではありません。プロバイダーの1呼び出しは最大90秒で、逐次処理の最悪ケースを考慮してブラウザー側のリクエストタイムアウトは660秒に設定しています。外部モデルが実際に改善したかは、同一評価セットを使う前後比較で測定する必要があります。

## 継続学習と長期意味記憶

意味抽出モデルは各ターンの最新ユーザー発話から話題タグ、対話シグナル、明示された長期情報を抽出します。保存対象は preference / goal / project / fact / definition / correction です。安定キーが一致する訂正は既存項目を更新し、同内容の再言及は強化回数を増やします。

記憶は `AOI_DATA_DIR/learning-memory.json` に最大256件、最大1 MiBで保存します。項目ごとに抽出確信度、重要度、最終更新時刻、参照元メッセージIDを保持し、現在の発話に関連する記憶だけを推論コンテキストへ戻します。秘密情報、連絡先、住所、健康情報などの機微な内容は抽出プロンプトと保存時フィルターの両方で除外します。

この機構は「ユーザーが明示した内容を一度で保持し、次の関連会話で再利用する」ための実装です。保存候補の明示性はモデルの判定だけに委ねず、元発話に完全一致する根拠引用があることも保存条件にしています。会話本文全体を無条件に保存する方式ではありません。保存されたユーザー提供情報は文脈情報であり、独立に検証された世界知識として扱いません。モデルが生成した回答を自動的に真実として記憶する機構や、外部Webを自律巡回する機構は含みません。

## フィードバック学習

回答結果の価値は、明示的な評価APIだけが記録します。イベントIDは会話と回答の組から決定的に作り、再送はPECP台帳上で冪等に扱います。

評価はユーザーが感じた有用性の信号であり、事実の正確性や真実の証明ではありません。同じ評価の再送は許可し、既存評価を反対方向へ書き換える操作は拒否します。

## API

- `GET /api/v1/health`
- `POST /api/v1/chat` — `conversation_id` と `message`
- `POST /api/v1/feedback` — `conversation_id`、`message_id`、`rating`

チャット応答には `conversation_id`、`message_id`、`reply` と、ブラウザーUIが使う9つの高次情動テレメトリ値を含みます。

## 設定

- `AOI_API_KEY`: プロバイダー認証情報
- `AOI_MODEL`: 既定モデルの識別子
- `AOI_ANALYST_MODEL`: 任意。主分析モデル
- `AOI_CRITIC_MODEL`: 任意。独立チャレンジ分析モデル
- `AOI_REVIEW_MODEL`: 任意。反証監査モデル
- `AOI_LEARNING_MODEL`: 任意。意味抽出用モデル
- `AOI_REASONING_MODE`: auto / deep / direct
- `AOI_BASE_URL`: Chat Completions互換APIのベースURL。既定値は `https://api.openai.com/v1`
- `AOI_DATA_DIR`: ローカルデータディレクトリ。既定値は `./data`
- `AOI_BIND_ADDRESS`: loopback待受アドレス。既定値は `127.0.0.1:3030`
- `AOI_WEB_DIR`: 静的Webディレクトリ。既定値は `web`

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
- 長期意味記憶: 最大256件、1 MiB

## 既知の制限

- 推論プロバイダーは外部モデルサービスです。モデル能力、データ保持、可用性、遅延、費用は設定先サービスに依存します。
- 認知コンテキストを推論へ渡しますが、モデルがそれに従うことや、回答品質が向上することを保証しません。
- PATHOSへ渡す入力特徴は浅い語彙統計に限られます。意味理解に基づく観測アダプターは未実装です。
- 既存の経験台帳には構造化された経験メタデータを保存し、会話本文は別のセッションストアへ保存します。会話本文を長期意味記憶として検索する機能は未実装です。
- ユーザーフィードバックは有用性の信号であり、正確性のラベルではありません。独立したファクトチェックや出典検証は実装していません。
- セッションJSONとPECP台帳は平文です。暗号化、鍵管理、バックアップ、削除ポリシー、認証、CSRF防御、レート制限、マルチユーザー分離はデプロイ作業として残ります。
- 言語モデルからOSコマンドや任意ツールを実行する経路はありません。PECP ExecutionGatewayは独立したままであり、迂回できません。
