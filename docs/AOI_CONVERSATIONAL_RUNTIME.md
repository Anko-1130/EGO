# AOI Conversational Runtime

## 目的

AOIのローカル認知コアを、ブラウザーから利用できる対話ランタイムへ接続します。入力検証、会話管理、LINGUA/native cognition、PATHOS/PECP、知識候補の保存、計画生成、応答保存、明示的フィードバックをRustサーバー内で処理します。

このランタイムは外部LLM、ホスト型推論サービス、外部AI APIに接続しません。推論と意味処理はリポジトリ内のローカル実装で実行します。

## 構成

```text
Browser (web/)
  │ same-origin JSON
  ▼
aoi-server (127.0.0.1:3030)
  ├── SessionStore
  │     ├── conversation-scoped async mutex
  │     ├── bounded recent message history
  │     └── local JSON persistence
  ├── LINGUA
  │     ├── Japanese-first segmentation
  │     ├── semantic frames and role arguments
  │     ├── polarity / modality / tense
  │     └── bounded ambiguity and reference candidates
  ├── Native Cognition
  │     ├── clauses, dependencies, constraints and goals
  │     ├── concepts and typed relations
  │     ├── propositions and bounded symbolic inference
  │     ├── contradiction detection
  │     └── controlled response composition
  ├── PATHOS / PECP
  │     ├── affect and Drive arbitration
  │     ├── predictive and metacognitive signals
  │     ├── append-only experience ledger
  │     └── explicit feedback integration
  ├── KnowledgeStore
  ├── PlanStore
  └── local learning and conversation stores
```

## 認知ターン

1. リクエスト本文、長さ、NUL文字を検証します。
2. 会話IDを検証または生成し、会話単位のロックで同一会話の更新を直列化します。
3. 直近の会話履歴をLINGUA/native cognitionへ渡し、節、意味役割、否定、条件、照応候補などを抽出します。
4. 明示的な発話から候補知識を抽出します。導出命題はユーザー発話由来の命題と区別して扱います。
5. 知識候補を出所メッセージID、引用、時刻、確信度、認識論的状態とともに保存します。ユーザー発話や推論だけで外部事実として検証済みに昇格させません。
6. PATHOS/PECPの状態と制御信号を取得し、ローカル推論経路へ渡します。
7. 依頼として解析された場合、制約・会話文脈・過去の計画実績に基づいてタスク計画を生成します。計画は提案であり、ステップを自動的に完了扱いにはしません。
8. ネイティブ認知処理から応答とテレメトリを構成します。
9. 会話履歴と関連する永続ストアをローカルに更新します。
10. ユーザーが明示的に評価した場合のみ、フィードバックとしてPECP/学習状態に記録します。

## 推論モードとテレメトリ

- `auto`: 入力複雑度とPATHOS制御信号に基づいて、直接経路または追加検討を選びます。
- `deep`: 追加検討経路を選択します。
- `direct`: 直接経路を優先します。

`deep`、および`auto`が追加検討を選んだ場合は、同じローカル解析結果に対する1回の構造整合性監査を実行します。監査対象は、トークン順序、照応記録、概念グラフの参照整合性、根拠の存在、推論結果の再現性、矛盾一覧の再計算、確信度の範囲、計画DAGの依存関係です。これは内部整合性の検査であり、事実の真偽を独立に証明するものではありません。

複数モデルによる並列推論・独立した意味評価者・自動修正は実装していません。そのため`parallel_analysis=false`、`analysis_tracks=1`、`revision_applied=false`は維持し、未実行の処理を実施済みとは報告しません。`review_performed`と`review_valid`は上記の構造監査の実行有無と合格状態を示します。

主なテレメトリ：

- `mode`, `complexity_score`
- `drive_triggered_deliberation`
- PATHOS由来の探索・検証・保護・再計画圧力
- 構文・概念・矛盾・照応の件数と信頼度指標
- `parallel_analysis`, `analysis_tracks`
- `review_rounds`, `review_performed`, `review_valid`
- `revision_rounds`, `revision_applied`, `review_status`

`parallel_analysis=false`、`analysis_tracks=1`、`review_performed=false`等は、現行コードで当該処理を実行していないことを示します。値を将来の設計目標として解釈しないでください。

## 永続データ

`AOI_DATA_DIR`（既定 `./data`）に以下を保存します。

- PECP経験台帳
- 会話セッション
- 長期意味記憶
- ネイティブ学習状態
- 知識候補ストア
- 計画ストア

各ストアは件数・ファイルサイズ等に上限があります。現行ストアの平文保存を前提に、OS側でデータディレクトリへのアクセスを制限してください。暗号化、鍵管理、バックアップ、削除ポリシーは別途実装・検証が必要です。

## API

- `GET /api/v1/health`
- `POST /api/v1/chat`
- `POST /api/v1/feedback`
- `POST /api/v1/plans/outcome`

計画結果APIに送信した結果はユーザー報告として記録されます。サーバーが独立に観測・検証した実行結果として扱いません。

## 設定と起動

外部AIのAPIキー・モデル名・エンドポイントは不要です。

```bash
cargo run -p aoi-server
```

既定URLは `http://127.0.0.1:3030` です。

- `AOI_DATA_DIR`: データディレクトリ
- `AOI_BIND_ADDRESS`: ループバック待受アドレス
- `AOI_WEB_DIR`: 静的Webディレクトリ
- `AOI_REASONING_MODE`: `auto` / `deep` / `direct`

サーバーはループバック以外へのbindを拒否します。

## 現在の境界

LINGUAは語彙・規則ベースの日本語優先解析基盤です。完全な日本語依存構造解析や自由な意味理解を保証するものではありません。照応・格役割・曖昧性の処理は限定的なヒューリスティックです。記号推論と計画生成には計算上限があり、任意領域で無制限に推論するものではありません。実機性能、長時間の耐障害性、学習の一般化性能、AGI水準の能力は、現行CIの成功だけから結論できません。
