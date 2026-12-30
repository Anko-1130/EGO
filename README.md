# AOI

AOIは、情と理を不可分の中核として、自律的な学習・認識・創造へ向かう知能システムの開発プロジェクトです。

## 現在の開発対象

最初の実装対象は、AOIの情動エンジン **PATHOS** です。PATHOSは感情ラベルを出す分類器ではなく、出来事を評価し、複数の情動を同時に形成・持続・変化させ、内発的動機へつなぐ制御層です。

現在の実装範囲：

- 6つの情動チャネル：Curiosity / Boredom / Alarm / Frustration / Satisfaction / Anticipation
- 各チャネルの下位評価要素と、最新イベントの説明可能なAppraisal breakdown
- 予測誤差・報酬予測誤差に基づく注意、警戒、学習感度の調整
- 感覚・文脈・タスク・目標の4階層を持つ予測符号化と、上位予測／下位誤差の循環
- 予測確信度と実績精度、リスク校正、過信／過小信頼を評価するメタ認知
- 認知負荷・不確実性・探索必要性・安定化必要性を持つ恒常性制御
- 正・負・不確実・準備動機を分けたAnticipation
- 予測・学習・目標価値を分離したAppraisalContext
- phasic / episode / mood baselineの時間発展
- 内発的Drive生成と競合調停（Explore / Continue / Prepare / SwitchTask / Verify / Protect / Replan / Consolidate）
- 感情状態とは別に保持する、ゆっくり変化するPersonalityProfile
- 好奇心とアクセス権限を分離するPECP ExecutionGateway
- SHA-256連鎖付き追記型経験記憶（JSONL、重複・時刻逆行・破損検出）
- 類似経験の検索と、予測・情報不足・学習可能性への限定的なフィードバック
- 作業記憶・重要度選択型エピソード記憶・意味記憶プロトタイプを持つ海馬着想の記憶階層
- 重要エピソードの優先再生、現在の証拠との照合、矛盾時の再評価（元の追記記録は変更しない）
- 複数感情の同時活性を保ちながら、慎重な好奇心・両価性・再計画圧力などを説明可能に調停
- 高次情動合成（Wonder / Awe-like / Determination / Relief / Epistemic Humility / Cognitive Tension）を既存状態から純粋関数で導出
- 明示的な根拠と確信度を要求する社会的配慮信号（Empathic Resonance / Care Motivation / Interpersonal Caution）
- 記憶された情動パターンを持続エピソードへ最大12%の信頼度比例で反映し、再起動時も同じベクトルで再生
- 経験窓に基づく自己評価と、PECP評価後の緩やかな性格・気分基線の更新
- Executor結果から経験記憶までの接続と、状態・記憶のステージング更新
- 高い予測誤差を未解決シグナルとして保持し、反復するドメイン別結果から反証可能な相関仮説を生成
- 発見用データと後続検証データを分離し、支持・中立・反証の重みで仮説状態を更新
- PATHOSのExplore / Verify / Replan / Consolidate Driveを認知上の必要性と統合し、次の知識獲得行動を提案
- 知識索引を追記型経験台帳から決定論的に再構築し、状態更新を台帳コミットと原子的に統合
- 経験台帳のファイルサイズ上限（64 MiB）と、追記失敗時のロールバック／書込停止
- 対話ごとの意味理解アダプター：話題タグ、情報利得、目標関連性、不確実性、進捗、障害などを構造化しPATHOSへ接続
- 一度の明示的な発話から、長期目標・好み・プロジェクト仕様・定義・訂正・ユーザーが教えた知識を抽出する永続意味記憶
- 記憶の安定キー更新、訂正による置換、重要度・確信度・再言及回数による統合、話題関連度に応じた検索と推論コンテキストへの再投入
- 推論時の3系統並列化：主分析・独立チャレンジ・創造的探索を統合し、要件を保ったまま別解や新しい構成を探索
- PATHOSのExplore / Verify / Protect / Replan Driveを推論制御へ直結し、情動・動機から推論深度、探索強度、監査回数を適応的に選択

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
