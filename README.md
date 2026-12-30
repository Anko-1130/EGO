# AOI

AOIは、情と理を不可分の中核として、自律的な学習・認識・創造へ向かう知能システムの開発プロジェクトです。

**AOI対話ランタイムの言語理解・生成・推論はAOI独自実装のみで実行します。外部API、外部LLM、外部推論サービス、APIキー、リモートモデルへのフォールバックはありません。** ローカルに学習済みチェックポイントがなければ、推論を利用不可として明示します。

## 現在の開発対象

### PATHOS — 情動・動機・人格

PATHOSは感情ラベルを出す分類器ではなく、出来事を評価し、複数の情動を同時に形成・持続・変化させ、内発的動機へつなぐ制御層です。

- 6つの情動チャネル：Curiosity / Boredom / Alarm / Frustration / Satisfaction / Anticipation
- 下位評価要素と最新イベントの説明可能なAppraisal breakdown
- 予測誤差・報酬予測誤差に基づく注意、警戒、学習感度の調整
- 感覚・文脈・タスク・目標の4階層を持つ予測符号化
- 予測確信度と実績精度、リスク校正、過信／過小信頼を評価するメタ認知
- 認知負荷・不確実性・探索必要性・安定化必要性を持つ恒常性制御
- phasic / episode / mood baselineの時間発展
- 内発的Drive生成と競合調停（Explore / Continue / Prepare / SwitchTask / Verify / Protect / Replan / Consolidate）
- 感情状態とは別に保持する長期的なPersonalityProfile
- 高次情動合成と社会的配慮信号
- 経験窓に基づく自己評価と、PECP評価後の緩やかな性格・気分基線の更新

### PECP — 経験・記憶・知識・実行統制

- SHA-256連鎖付き追記型経験記憶
- 類似経験の検索と限定的なフィードバック
- 作業記憶・重要度選択型エピソード記憶・意味記憶プロトタイプ
- 重要エピソードの優先再生と現在の証拠との照合
- 追記記録を保持したまま行う矛盾時の再評価
- 予測誤差からの反証可能な相関仮説の生成と後続観測による検証
- PATHOSのExplore / Verify / Replan / Consolidate Driveとの統合
- 好奇心とアクセス権限を分離するPECP ExecutionGateway

### AOI Native LLM — 独自言語モデル

\`crates/aoi-llm\` に、モデル構築・学習・評価・保存・推論を外部LLMなしで実行する独自基盤を実装しています。

- **Tokenizer**：Byte-level BPE。UTF-8日本語と絵文字を扱い、コーパスからマージ語彙を学習。
- **Tensor / Autograd**：デコーダーに必要なテンソル演算と逆伝播をAOI独自実装。
- **Transformer**：因果マスク付きMulti-Head Self-Attention、RoPE、RMSNorm、SwiGLU、残差接続、Embedding共有出力層。
- **Generation**：Greedy、temperature、top-k、top-p、repetition penalty、EOS停止、コンテキスト上限。
- **Incremental inference**：各層のKey/Value cacheで新規トークンのみを計算し、コンテキスト窓の更新時は保持窓を再構築。
- **INT8 inference weights**：出力チャネル単位の対称量子化で推論用重みを圧縮し、サーバー起動時に一度だけ変換して複数ワーカーで共有。活性値も動的INT8化し、スカラーINT8×INT8・INT64累積で射影します。ARM NEON専用SIMDは未実装です。
- **Training**：Next-token cross entropy、AdamW、gradient clipping、warmup、cosine learning-rate decay、コーパスシャッフル。会話JSONLではユーザー／システム文脈を保持し、assistant応答だけに損失を適用する教師あり会話微調整（SFT）にも対応。
- **Evaluation**：held-out cross entropyとperplexity。
- **Checkpoint**：学習用FP32形式と推論用INT8形式（AOIQ8V01）を分離。どちらもTokenizer・モデル構成・形式バージョン・整合性チェックを含み、temporary file、fsync、atomic renameで保存。サーバーは形式を自動判定し、Q8形式ならFP32モデルを再構築せず直接ロード。
- **Reasoning**：タスク分類、計画、主分析、チャレンジ分析、創造的探索、統合、反証監査、修正をローカルモデルで実行。

複数の推論役割は同じAOIモデルの重みを共有し、プロンプトとサンプリング条件を変えます。別々に学習された複数モデルと同等の独立性があるとは扱いません。

**重要：** これは実行・学習可能なLLMソフトウェアスタックです。リポジトリに大規模な事前学習済み重みや十分な学習コーパスは同梱していません。新規初期化モデルは学習前には有用な会話応答を生成できません。ChatGPT相当の能力は、学習と独立評価なしに主張しません。

詳細：[docs/AOI_NATIVE_LLM.md](docs/AOI_NATIVE_LLM.md) / [低電力推論設計・評価](docs/AOI_LOW_POWER_INFERENCE.md)

### Quantum-Inspired Optimization — 量子着想型最適化

`crates/aoi-quantum` は、量子アニーリングで使われるQUBO / Ising表現をAOIのローカルCPU上で扱う独自モジュールです。QUBOからIsingへのエネルギー等価変換と、決定的な古典シミュレーテッドアニーリングを実装しています。変数数・相互作用数・係数・探索スケジュールに上限を設け、再現可能なseedと境界値テストを備えます。

これは量子コンピューターによる実行ではなく、量子優位性を主張するものでもありません。現段階ではAOIコアから利用できる最適化基盤として追加し、認知ループへの採用は既存の古典アルゴリズムとの品質・遅延・消費電力比較を通過してから行います。

詳細：[docs/AOI_QUANTUM_INSPIRED.md](docs/AOI_QUANTUM_INSPIRED.md)

## Web対話インターフェース

黒基調・白アクセントのレスポンシブ対話UIです。PCは左側の会話履歴＋中央チャット、モバイルはスライド式履歴ドロワーへ切り替わります。ブラウザー内の会話履歴、会話検索、Enter送信、クイックプロンプト、PATHOS高次情動メトリクス表示に対応します。

## ローカルモデルの学習と起動

UTF-8の学習コーパスをローカルに用意し、AOI独自モデルのチェックポイントを作成します。

\`\`\`bash
cargo run -p aoi-llm --bin aoi-train -- train ./corpus/train.txt ./models/aoi.aoi \\
  --vocab 4096 --hidden 256 --layers 6 --heads 8 \\
  --context 512 --sequence-length 128 --epochs 3
\`\`\`

学習済みモデルを別の検証用コーパスで評価します。

\`\`\`bash
cargo run -p aoi-llm --bin aoi-train -- evaluate \\
  ./models/aoi.aoi ./corpus/validation.txt

# 学習済みFP32モデルをコンパクトなINT8推論形式へ変換
cargo run -p aoi-llm --bin aoi-train -- quantize \\
  ./models/aoi.aoi ./models/aoi.aoiq8

# 形式・サイズ・モデル構成の確認
cargo run -p aoi-llm --bin aoi-train -- inspect ./models/aoi.aoiq8

# 同じ検証コーパスでINT8モデルのLoss / Perplexityを測定
cargo run -p aoi-llm --bin aoi-train -- evaluate-q8 \\
  ./models/aoi.aoiq8 ./corpus/validation.txt

# Q8モデルのロード時間・生成速度・重みサイズを測定
cargo run -p aoi-llm --bin aoi-bench -- \\
  ./models/aoi.aoiq8 "AOIの設計方針を説明してください。" 5 64
\`\`\`

会話JSONLでassistant応答だけを学習する場合は、各行を次の形式にします。

```jsonl
{"messages":[{"role":"system","content":"日本語で正確かつ自然に回答する。"},{"role":"user","content":"AOIとは？"},{"role":"assistant","content":"AOIは独自の認知アーキテクチャを持つAIです。"}]}
```

```bash
cargo run -p aoi-llm --bin aoi-train -- train-chat \
  ./corpus/conversations.jsonl ./models/aoi-chat.aoi \
  --vocab 4096 --hidden 256 --layers 6 --heads 8 \
  --context 512 --sequence-length 256 --epochs 3

cargo run -p aoi-llm --bin aoi-train -- evaluate-chat \
  ./models/aoi-chat.aoi ./corpus/validation.jsonl
```

学習時は会話全体を因果コンテキストとして使い、assistant本文のトークンだけを教師信号にします。JSONLは最大4 MiB、1会話256メッセージまでです。tool/function roleは誤学習を避けるため拒否します。

ローカル推論サーバーを起動します。

\`\`\`bash
AOI_MODEL_PATH=./models/aoi.aoiq8 cargo run -p aoi-server
\`\`\`

ブラウザーで \`http://127.0.0.1:3030\` を開きます。モデルがない場合は \`inference_ready: false\` を返し、チャットは503で応答します。外部APIへ接続する経路はありません。

## 対話時の認知ループ

1. 入力検証と会話IDの確認を行い、会話単位のロックで同一会話の同時ターンを直列化します。
2. AOI独自LLMで話題・対話シグナル・明示情報を抽出します。
3. 明示された好み・目標・プロジェクト仕様・知識・定義・訂正を永続意味記憶へ登録または更新します。
4. 関連する既存記憶を検索し、明示的訂正を優先して現在の認知コンテキストへ戻します。
5. 対話シグナルをPATHOS/PECPへ渡し、情動・Drive・経験記憶を更新します。観測されていない結果や満足度は捏造しません。
6. 情動・Drive・人格傾向・メタ認知評価・知識索引・長期記憶をモデルの文脈へ注入します。
7. タスク難易度とPATHOSのDriveに応じて直接生成または多段階推論を実行します。
8. 応答と実行テレメトリを会話ストアへ保存します。
9. ユーザーが明示的に回答を評価した場合、PECPへ経験として記録します。

## API

- \`GET /api/v1/health\` — サーバー・ローカルモデル準備状態・経験件数・永続意味記憶件数
- \`POST /api/v1/chat\` — \`{ "conversation_id": null, "message": "..." }\`
- \`POST /api/v1/feedback\` — \`{ "conversation_id": "...", "message_id": "...", "rating": 1 }\`。ratingは \`1\` または \`-1\`

モデル実行テレメトリ \`inference_passes\` はAOI独自モデルの生成パス数を示します。意味抽出もローカルモデルの生成パスとして計上します。

## 設定

- \`AOI_MODEL_PATH\`: AOI独自LLMのローカルチェックポイント（必須）
- \`AOI_REASONING_MODE\`: auto / deep / direct
- \`AOI_DATA_DIR\`: ローカルデータディレクトリ。既定値は \`./data\`
- \`AOI_BIND_ADDRESS\`: loopback待受アドレス。既定値は \`127.0.0.1:3030\`
- \`AOI_WEB_DIR\`: 静的Webディレクトリ。既定値は \`web\`

外部APIキーや外部モデルURLを指定する設定はありません。

## リポジトリ構成

\`\`\`text
.
├── Cargo.toml
├── crates/
│   ├── aoi-quantum/\n│   │   └── src/qubo.rs\n│   ├── aoi-llm/
│   │   ├── src/
│   │   │   ├── tensor.rs
│   │   │   ├── tokenizer.rs
│   │   │   ├── model.rs
│   │   │   ├── training.rs
│   │   │   ├── checkpoint.rs
│   │   │   ├── reasoning.rs
│   │   │   └── bin/aoi-train.rs
│   ├── ego-server/
│   │   └── src/
│   │       ├── api.rs
│   │       ├── cognition.rs
│   │       ├── inference.rs
│   │       ├── learning.rs
│   │       ├── reasoning.rs
│   │       ├── sessions.rs
│   │       └── main.rs
│   ├── pathos/
│   └── pecp/
├── docs/
│   ├── AOI_QUANTUM_INSPIRED.md\n│   ├── AOI_NATIVE_LLM.md
│   ├── AOI_CONVERSATIONAL_RUNTIME.md
│   ├── PATHOS_FOUNDATION.md
│   ├── PATHOS_AFFECT_PERSONALITY.md
│   ├── PECP_INTEGRATION.md
│   └── AUTONOMOUS_KNOWLEDGE_ACQUISITION.md
└── web/
\`\`\`

## PATHOSの処理フロー

1. **Event / Context validation** — 入力イベント、予測値、確信度、識別子、時刻、学習コンテキストを検証します。
2. **PECP memory retrieval** — 連想記憶と海馬着想の作業・エピソード・意味記憶から関連経験を優先再生します。
3. **Memory-conditioned context** — 記憶の影響を上限付きで予測・情報不足・学習可能性へ反映します。
4. **Appraisal + hierarchical predictive coding** — 現在の観測を感覚・文脈・タスク・目標の4階層で評価します。
5. **Metacognitive and neuromodulatory regulation** — 確信度校正・リスク校正・自己監視状態を使って注意と警戒を調整します。
6. **Affect dynamics + cross-channel interactions** — 複数の感情を同時に保ち、両価性や再計画圧力などを調停します。
7. **Personality modulation + Drive arbitration** — 長期傾向と現在状態から探索・継続・検証・保護・再計画などを生成・調停します。
8. **ExecutionGateway** — TrustedPermissionAuthorityによる対象分類、同意・確認の検証、実行環境のSandbox確認を通過した操作だけをExecutorへ渡します。
9. **Observed outcome feedback** — 実績を受け取り、報酬予測誤差・階層予測・メタ認知校正を更新します。
10. **Append-only experience commit** — 入力・予測コンテキスト・結果を追記型台帳へ記録します。
11. **Hippocampal / semantic consolidation** — 重要エピソードを索引化し、ドメイン概念の意味記憶を更新します。
12. **Self-reflection** — 経験窓から自己評価を行い、十分な根拠がある場合だけ人格と気分基線を緩やかに更新します。
13. **Knowledge acquisition** — 予測誤差を未解決課題として保持し、後続の観測で仮説を検証します。

## 人格と感情の分離

人格は一時的な情動状態や気分基線とは異なる、長期的な行動傾向として保持します。通常のイベント入力では変化せず、PECPが評価した十分な根拠を受け取った場合にだけ、小さく更新します。

好奇心は探索の動機を生成できますが、アクセス権限や変更権限は付与しません。探索ポリシーは感情強度とは独立し、同意、対象範囲、有効期限、可逆性、明示確認を検証します。

## 開発・テスト

Rust stable が必要です。

\`\`\`bash
cargo fmt --all -- --check
cargo test --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
node --check web/app.js
\`\`\`

## 現時点の重要な限界

- 大規模な事前学習済み重み・学習データはリポジトリに含まれません。学習コーパスを別途準備する必要があります。
- 学習はCPU FP32です。推論はINT8量子化重みと増分KV cacheを利用し、AOIQ8V01の量子化済みチェックポイントから直接起動できます。ただし専用整数dotカーネル、INT4、Android実機での速度・電力測定はまだありません。
- 同じモデル重みを使う複数役割のレビューは、独立したモデルや外部の事実検証者と同等ではありません。
- モデル品質、Android実機性能、長時間運用は独立した評価が必要です。
- セッションJSONとPECP台帳は平文です。暗号化、鍵管理、バックアップ、削除ポリシー、認証、CSRF防御、レート制限、マルチユーザー分離は本番デプロイ前の課題です。
- このソフトウェアの実装だけで、人間のような主観的経験や意識が成立したとは主張しません。

## 統合認知アーキテクチャ：EAB / AHC / PECP

EAB（拡張型人工脳）とAHC（人工心臓中核）を、PECP（永久創発統制プロトコル）の経験・記憶・検証・実行統制基盤へ接続する統合クレート `aoi-core` を追加しました。

- **EAB:** 構造化された概念・関係の候補グラフ、出所付き経験、作業記憶、依存関係を考慮した計画、検証済み結果による予測校正。
- **AHC:** PATHOSのライブ情動エンジンを所有し、情動・内発的Driveを価値重み付きの認知優先度へ変換。
- **PECP:** 追記型経験台帳への永続化をコミット境界とし、同意・権限・ExecutionGatewayを含む統制を担う。

EABとAHCは操作権限を持ちません。経験の確定保存はPECPの台帳コミット後に反映されます。詳細は [COGNITIVE_ARCHITECTURE.md](docs/COGNITIVE_ARCHITECTURE.md) を参照してください。

この `aoi-core` 経路は既存のRust内部クレートのみを使用し、外部LLM・推論API・ネットワーク推論に依存しません。既存 `aoi-server` のプロバイダー接続経路は別のレガシー実装として残っており、この追加だけでリポジトリ全体の外部推論依存が解消されたわけではありません。

## Web対話インターフェース

web/ に黒基調・白アクセントのレスポンシブ対話UIを追加しました。PCは左側の会話履歴＋中央チャット、モバイルはスライド式履歴ドロワーへ切り替わります。ブラウザー内の会話履歴、会話検索、Enter送信、クイックプロンプト、PATHOS高次情動メトリクス表示に対応します。

AOI対話ランタイムを追加し、Rust HTTPサーバー・OpenAI Chat Completions互換推論アダプター・永続会話ストア・PATHOS/PECP統合を接続しました。チャットは同一サーバーから配信され、推論プロバイダー未設定時は応答を捏造せず、明示的な未設定状態を返します。

### AOI対話ランタイムの起動

Rust stableで次を実行します。

```bash
export AOI_API_KEY="your-provider-api-key"
export AOI_MODEL="your-chat-completions-model"
# 互換APIを使う場合のみ変更。既定値は https://api.openai.com/v1
export AOI_BASE_URL="https://api.openai.com/v1"
export AOI_REASONING_MODE="auto" # auto / deep / direct
# 任意: 役割別モデル
export AOI_ANALYST_MODEL="analysis-model-id"
export AOI_CRITIC_MODEL="critic-model-id"
export AOI_REVIEW_MODEL="review-model-id"
# optional: route semantic extraction and long-term memory through a smaller model
export AOI_LEARNING_MODEL="small-learning-model-id"
# 任意: 意味抽出・長期記憶専用の低コストモデル
export AOI_LEARNING_MODEL="small-learning-model-id"
cargo run -p aoi-server
```

ブラウザーで `http://127.0.0.1:3030` を開きます。APIキーは環境変数だけで読み込み、ソースコード・ブラウザー・会話履歴へ保存しません。データは既定で `./data/` に保存されます。変更する場合は `AOI_DATA_DIR`、待受ポートを変える場合は `AOI_BIND_ADDRESS`（loopbackアドレス限定）、Webファイルの場所を変える場合は `AOI_WEB_DIR` を指定します。

### 対話時の認知ループ

1. 入力検証と会話IDの確認を行い、会話単位のロックで同一会話の同時ターンを直列化します。
2. 意味抽出アダプターが最新発話の話題・対話シグナル・長期的に再利用できる明示情報を抽出します。
3. 明示された好み・目標・プロジェクト仕様・知識・定義・訂正を永続意味記憶へ登録または更新します。
4. 関連する既存記憶を検索し、最新の明示的訂正を優先して現在の認知コンテキストへ戻します。
5. 意味的な対話シグナルと話題タグをPATHOS/PECPへ渡し、情動・Drive・経験記憶を更新します。観測されていない結果や満足度は捏造しません。
6. 現在の情動チャネル、高次情動制御信号、社会的配慮信号、Drive、人格傾向、メタ認知評価、知識索引、長期記憶を推論コンテキストへ注入します。
7. PATHOSのDrive強度・確信度と高次情動信号をReasoningControlへ変換します。Autoでは探索・検証・保護・再計画の必要性が高いとき、文章量だけに依存せず多段階推論を起動します。
8. 複雑な依頼では計画の後、主分析・独立チャレンジ・創造的探索の3系統を並列実行し、情動状態に応じた探索温度と監査予算で統合・反証監査・必要な修正を行います。
9. 応答と実行テレメトリを会話ストアへ保存します。
10. ユーザーが明示的に回答を評価した場合、PECPへ経験として記録し、対象ターンで獲得した意味記憶には有用性フィードバックを反映します。モデル自身の自己採点は正解ラベルとして扱いません。

### 適応型・並列多段階推論

AOIの推論経路を、複雑度に応じて切り替える構成へ拡張しました。

- **direct**：短い単純な質問を1回の推論で処理
- **auto（既定）**：日本語・英語の複雑度指標、コード記法、質問数、文章量から多段階推論の要否を決定
- **deep**：全ての依頼でタスク計画・並列分析・統合・反証監査を実行

複雑な依頼では、タスク仕様化の後に主分析・独立チャレンジ・創造的探索の3系統を並列実行し、統合段階で解決策を組み立てます。その後、反証監査と最大2回の修正・再監査を行います。AOI_ANALYST_MODEL、AOI_CRITIC_MODEL、AOI_REVIEW_MODELで役割ごとのモデルを分離できます。意味抽出には任意のAOI_LEARNING_MODELを指定でき、未指定時はAOI_MODELを共有します。UIには意味抽出を含む実際のAPI呼び出し数、並列分析系統数、監査・修正回数を表示します。

起動時の設定例：

```bash
export AOI_REASONING_MODE="auto" # auto / deep / direct
export AOI_REVIEW_MODEL="review-model-id" # optional
```

多段階推論は複雑な依頼で推論の抜け・矛盾・要件漏れを見つけやすくする構成です。ただし、同じモデルによる自己レビューは独立検証ではありません。別レビュー用モデルを指定しても、外部情報のファクトチェックやコード実行を代替するものではありません。複雑な依頼では監査結果に応じて6〜10回程度のプロバイダー呼び出し（意味抽出1回を含む）が発生します。3系統の分析は並列実行するため、呼び出し数と逐次レイテンシは一致しませんが、トークン費用は増加します。

ユーザー発話の観測記録では、正解・不正解や満足度を推定しません。回答評価も事実の正確性の証明ではなく、ユーザーが示した有用性フィードバックとして扱います。Web UIの評価操作は `POST /api/v1/feedback` に対応しています。

### API

- `GET /api/v1/health` — サーバー・推論設定・経験件数・永続意味記憶件数の状態
- `POST /api/v1/chat` — `{ "conversation_id": null, "message": "..." }` を受け取り、`conversation_id`、`message_id`、`reply`、`affect` を返す
- `POST /api/v1/feedback` — `{ "conversation_id": "...", "message_id": "...", "rating": 1 }`。ratingは `1` または `-1`

詳細な設計境界、環境変数、セキュリティ上の制限は [AOI_CONVERSATIONAL_RUNTIME.md](docs/AOI_CONVERSATIONAL_RUNTIME.md) と [web/README.md](web/README.md) を参照してください。

## リポジトリ構成

```text
.
├── Cargo.toml
├── crates/
│   ├── ego-server/
│   │   └── src/
│   │       ├── api.rs
│   │       ├── cognition.rs
│   │       ├── learning.rs
│   │       ├── provider.rs
│   │       ├── reasoning.rs
│   │       ├── sessions.rs
│   │       └── main.rs
│   ├── pathos/
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── appraisal.rs
│   │       ├── arbitration.rs
│   │       ├── boundary.rs
│   │       ├── context.rs
│   │       ├── cognition.rs
│   │       ├── complex.rs
│   │       ├── drive.rs
│   │       ├── dynamics.rs
│   │       ├── engine.rs
│   │       ├── event.rs
│   │       ├── model.rs
│   │       ├── neuro.rs
│   │       ├── personality.rs
│   │       └── lib.rs
│   └── pecp/
│       ├── Cargo.toml
│       └── src/
│           ├── core.rs
│           ├── executor.rs
│           ├── hippocampus.rs
│           ├── knowledge.rs
│           ├── ledger.rs
│           ├── memory.rs
│           ├── reflection.rs
│           ├── runtime.rs
│           └── lib.rs
├── docs/
│   ├── PATHOS_FOUNDATION.md
│   ├── PATHOS_AFFECT_PERSONALITY.md
│   ├── PECP_INTEGRATION.md
│   └── AUTONOMOUS_KNOWLEDGE_ACQUISITION.md
└── .github/
    └── workflows/
        └── pathos.yml
```

## PATHOSの処理フロー

1. **Event / Context validation** — 入力イベント、予測値、確信度、識別子、時刻、学習コンテキストを検証します。
2. **PECP memory retrieval** — 連想記憶と海馬着想の作業・エピソード・意味記憶から関連経験を優先再生します。
3. **Memory-conditioned context** — 記憶の影響を上限付きで予測・情報不足・学習可能性へ反映し、想起された情動を持続エピソードへ弱く反映します。
4. **Appraisal + hierarchical predictive coding** — 現在の観測を感覚・文脈・タスク・目標の4階層で評価し、上位予測と下位誤差を循環させます。
5. **Metacognitive and neuromodulatory regulation** — 継続的な確信度校正・リスク校正・自己監視状態を使って、次の注意精度・警戒ゲインを調整します。
6. **Affect dynamics + cross-channel interactions** — 複数の感情を同時に保ち、慎重な好奇心・両価性・再計画圧力などを調停します。
7. **Personality modulation + Drive arbitration** — 長期傾向と現在状態から探索・継続・検証・保護・再計画などを生成・調停します。
8. **ExecutionGateway** — TrustedPermissionAuthorityによる対象分類、同意・確認の検証、実行環境のSandbox確認を通過した操作だけをExecutorへ渡します。
9. **Observed outcome feedback** — 実績を受け取り、報酬予測誤差・階層予測・メタ認知校正を更新します。
10. **Append-only experience commit** — 元の入力・実際に使った予測コンテキスト・記憶由来の影響・結果を追記型台帳へ記録します。
11. **Hippocampal / semantic consolidation** — 重要エピソードを索引化し、ドメイン概念の意味記憶プロトタイプを更新します。
12. **Self-reflection** — 経験窓から予測誤差・リスク校正・確信度校正・学習成果・行動傾向を評価し、十分な根拠がある場合だけ人格と気分基線を緩やかに更新します。
13. **Knowledge acquisition** — 大きな予測誤差を未解決課題として保持し、ドメイン別の反復観測から相関仮説を提案します。発見後の観測だけで仮説を検証し、証拠の状態に応じてExplore / Verify / Replan / Consolidateを提案します。

## 人格と感情の分離

人格は一時的な情動状態や気分基線とは異なる、長期的な行動傾向として保持します。AOIの初期性格は探索性と持続性を高めつつ、慎重さと熟考性も備えた暫定プロファイルです。通常のイベント入力では変化せず、PECPが評価した十分な根拠を受け取った場合にだけ、小さく更新します。

好奇心は探索の動機を生成できますが、アクセス権限や変更権限は付与しません。探索ポリシーは感情強度とは独立し、同意、対象範囲、有効期限、可逆性、明示確認を検証します。

## 開発・テスト

Rust stable が必要です。

```bash
cargo fmt --all -- --check
cargo test --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
```

PATHOSは外部crateに依存しないRust標準ライブラリ中心の実装です。PECPは永続化とハッシュ連鎖にserde / serde_json / sha2を使用します。

## 現時点の重要な限界

現在の実装は、説明可能で時間変化する機能的な情動制御モデルです。これだけで人間のような主観的感情体験や意識が成立したとは主張しません。

PECPのJSONL台帳は現時点で平文保存です。ファイル権限・暗号化・鍵管理・バックアップ・クラッシュ後のロック回復、および実OSの権限サービスや同意UIとの接続はデプロイ先のTrusted Adapterで実装・検証する必要があります。SHA-256連鎖は改ざん検出用であり、記録者の真正性を単独では保証しません。観測入力の信頼度は出所認証ではないため、人格形成に使う観測イベントは信頼できるSensor / Observation Adapterから供給する必要があります。

詳細仕様：[PATHOS_AFFECT_PERSONALITY.md](docs/PATHOS_AFFECT_PERSONALITY.md) / [PECP_INTEGRATION.md](docs/PECP_INTEGRATION.md) / [AFFECTIVE_COMPLEXES.md](docs/AFFECTIVE_COMPLEXES.md) / [AUTONOMOUS_KNOWLEDGE_ACQUISITION.md](docs/AUTONOMOUS_KNOWLEDGE_ACQUISITION.md)
