# AOI

AOIは、情と理を不可分の中核として、自律的な学習・認識・創造へ向かう知能システムの開発プロジェクトです。

**AOI対話ランタイムの言語理解・生成・推論はAOI独自実装のみで実行します。外部API、外部LLM、外部推論サービス、APIキー、リモートモデルへのフォールバックはありません。** ローカルに学習済みチェックポイントがなければ、推論を利用不可として明示します。

## 現在の開発対象

### PATHOS — 情動・動機・人格

PATHOSは感情ラベルを出す分類器ではなく、出来事を評価し、複数の情動を同時に形成・持続・変化させ、内発的動機へつなぐ制御層です。

- 6つの基礎情動チャネル：Curiosity / Boredom / Alarm / Frustration / Satisfaction / Anticipation
- 追加の人間情動信号：Fear / Guilt / Anger / Love / Trust。明示的な証拠がある場合だけ更新
- 長期関係状態としてのAttachment。Trust・Loveとは別状態であり、長期履歴・相互性・継続性を要求
- Fear / Guilt / Angerを独立評価し、保護・検証・修復へ接続
- Love / Attachmentをケアの継続性へ接続。愛着だけから愛情を生成しない
- 下位評価要素と最新イベントの説明可能なAppraisal breakdown
- 予測誤差・報酬予測誤差に基づく注意、警戒、学習感度の調整
- 感覚・文脈・タスク・目標の4階層を持つ予測符号化
- 予測確信度と実績精度、リスク校正、過信／過小信頼を評価するメタ認知
- 認知負荷・不確実性・探索必要性・安定化必要性を持つ恒常性制御
- phasic / episode / mood baselineの時間発展
- 内発的Drive生成と競合調停（Explore / Continue / Prepare / SwitchTask / Verify / Protect / Replan / Consolidate / Repair / Care）。Repair / Careは計画意図であり実行権限ではありません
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
- **Mixed-precision inference**：Attention / EmbeddingはINT8、FFNのGate / Up / Downは32入力行グループ単位のpacked INT4。旧AOIQ8V01も読み込め、AOIMX001は直接ロード可能です。
- **Versioned KV cache**：AOIQ8V01とAOIMX001 v1はINT8、AOIMX001 v2はpacked signed INT4 K/V（2値/byte）を使います。v1の既存チェックポイントはINT8挙動のまま読み込みます。論理K/VサイズはFP32 scaleを含みますが、allocator等の実メモリ使用量とは区別します。
- **Symbolic logic**：AOI独自の有界命題論理エンジンが、最大16原子の全真理値割当を調べ、含意・反例・前提矛盾を区別します。構造化された明示的制約の検査用であり、任意の日本語／英語を自動で形式論理へ変換する機能ではありません。
- **ARM64 SIMD**：基準NEON射影カーネル、scalar参照パス、CIのAArch64クロスビルド。Android実機の速度・電力は未測定です。
- **Training**：Next-token cross entropy、AdamW、gradient clipping、warmup、cosine learning-rate decay、コーパスシャッフル。会話JSONLではユーザー／システム文脈を保持し、assistant応答だけに損失を適用する教師あり会話微調整（SFT）にも対応。
- **Evaluation**：held-out cross entropyとperplexity。
- **Checkpoint**：学習用FP32、旧INT8形式AOIQ8V01、混合精度形式AOIMX001を分離。Tokenizer・モデル構成・形式バージョン・整合性チェックを含み、temporary file、fsync、atomic renameで保存。サーバーは形式を自動判定します。
- **Reasoning**：タスク分類、計画、主分析、チャレンジ分析、創造的探索、統合、反証監査、修正をローカルモデルで実行。計画が明示的な形式論理チェックを含む場合、モデルの自己申告結果を捨ててAOI側で再計算し、反例や矛盾を分析プロセスへ渡します。

複数の推論役割は同じAOIモデルの重みを共有し、プロンプトとサンプリング条件を変えます。別々に学習された複数モデルと同等の独立性があるとは扱いません。

**重要：** これは実行・学習可能なLLMソフトウェアスタックです。リポジトリに大規模な事前学習済み重みや十分な学習コーパスは同梱していません。新規初期化モデルは学習前には有用な会話応答を生成できません。ChatGPT相当の能力は、学習と独立評価なしに主張しません。

詳細：[docs/AOI_NATIVE_LLM.md](docs/AOI_NATIVE_LLM.md) / [低電力推論設計・評価](docs/AOI_LOW_POWER_INFERENCE.md) / [記号論理エンジン](docs/AOI_SYMBOLIC_LOGIC.md)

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

# 旧互換INT8推論形式
cargo run -p aoi-llm --bin aoi-train -- quantize ./models/aoi.aoi ./models/aoi.aoiq8

# コンパクト混合精度（INT8 Attention/Embedding + groupwise INT4 FFN）
cargo run -p aoi-llm --bin aoi-train -- quantize-mixed ./models/aoi.aoi ./models/aoi.aoimx

# 形式・モデル構成・容量の確認
cargo run -p aoi-llm --bin aoi-train -- inspect ./models/aoi.aoimx

# 混合精度モデルのheld-out Loss / Perplexity
cargo run -p aoi-llm --bin aoi-train -- evaluate-mixed ./models/aoi.aoimx ./corpus/validation.txt

# FP32 / Q8 / 混合精度を同一held-outコーパスで比較（Loss/Perplexity/論理容量）
cargo run -p aoi-llm --bin aoi-train -- compare-precision ./models/aoi.aoi ./corpus/validation.txt

# 混合精度モデルの速度・遅延・論理KVサイズ
cargo run -p aoi-llm --bin aoi-bench -- ./models/aoi.aoimx "AOIの設計方針を説明してください。" 5 64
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
│   │   │   ├── logic.rs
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
- 学習と自動微分はCPU FP32です。推論はAOIQ8V01（INT8）またはAOIMX001（INT8 + groupwise INT4）を直接ロードでき、K/VキャッシュもINT8化します。ARM64 NEONはCIクロスビルド済みですが、Android実機での速度・メモリ・電力は未測定です。
- 同じモデル重みを使う複数役割のレビューは、独立したモデルや外部の事実検証者と同等ではありません。
- モデル品質、Android実機性能、長時間運用は独立した評価が必要です。
- セッションJSONとPECP台帳は平文です。暗号化、鍵管理、バックアップ、削除ポリシー、認証、CSRF防御、レート制限、マルチユーザー分離は本番デプロイ前の課題です。
- このソフトウェアの実装だけで、人間のような主観的経験や意識が成立したとは主張しません。
