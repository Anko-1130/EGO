# EGO

EGO（Emergent Generative Organism）は、情と理を不可分の中核として、自律的な学習・認識・創造へ向かう知能システムの開発プロジェクトです。

## 現在の開発対象

最初の実装対象は、EGOの情動エンジン **PATHOS** です。PATHOSは感情ラベルを出す分類器ではなく、出来事を評価し、複数の情動を同時に形成・持続・変化させ、内発的動機へつなぐ制御層です。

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
- 記憶された情動パターンを持続エピソードへ最大12%の信頼度比例で反映し、再起動時も同じベクトルで再生
- 経験窓に基づく自己評価と、PECP評価後の緩やかな性格・気分基線の更新
- Executor結果から経験記憶までの接続と、状態・記憶のステージング更新
- 経験台帳のファイルサイズ上限（64 MiB）と、追記失敗時のロールバック／書込停止

## リポジトリ構成

```text
.
├── Cargo.toml
├── crates/
│   ├── pathos/
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── appraisal.rs
│   │       ├── arbitration.rs
│   │       ├── boundary.rs
│   │       ├── context.rs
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
│           ├── ledger.rs
│           ├── memory.rs
│           ├── reflection.rs
│           ├── runtime.rs
│           └── lib.rs
├── docs/
│   ├── PATHOS_FOUNDATION.md
│   ├── PATHOS_AFFECT_PERSONALITY.md
│   └── PECP_INTEGRATION.md
└── .github/
    └── workflows/
        └── pathos.yml
```

## PATHOSの処理フロー

1. **Event validation** — 入力イベント、数値、識別子、時刻を検証します。
2. **Context validation** — 予測の価値・確信度・時間的近さ・学習可能性を検証します。
3. **Appraisal** — 好奇心、退屈、危機感、不満、満足、期待をそれぞれ複数の要素に分解して評価します。
4. **Hierarchical predictive coding** — 感覚・文脈・タスク・目標の4階層で予測と誤差を往復させ、各階層の精度を観測信頼度から更新します。
5. **Metacognitive monitoring** — 予測確信度を実績精度と比較し、過信・過小信頼・リスク校正を追跡します。自己監視要求は次の注意・警戒調整へ戻ります。
6. **Predictive / neuromodulatory regulation** — 階層的予測誤差と観測結果との差を使い、注意精度・警戒ゲイン・報酬学習感度を調整します。
7. **Homeostatic regulation** — 認知負荷・不確実性圧力・探索必要性・安定化必要性を保持し、休止時には基準値へ緩やかに戻します。
8. **Affect dynamics** — 短期反応・持続エピソード・気分基線・神経調整状態を別々の時間尺度で発展させます。
9. **Personality modulation** — 開放性、持続性、慎重さ、熟考性、欲求不満耐性、情動反応性で評価傾向を調整します。
10. **Drive generation / arbitration** — 探索、継続、準備、切替、検証、防衛、再計画、記憶整理の要求を生成し、主動機とGuardを調停します。
11. **PECP memory recall** — 作業記憶・重要エピソード・意味記憶を検索し、関連経験を優先再生します。記憶と現在の証拠が矛盾すれば、予測を限定的に再評価して不確実性を上げます。
12. **Self-reflection** — 経験窓から予測誤差・リスク校正・確信度校正・学習成果・行動傾向を評価し、十分な根拠がある場合だけ人格と気分基線を緩やかに更新します。
13. **ExecutionGateway** — TrustedPermissionAuthorityによる対象分類、同意・確認の検証、実行環境のSandbox確認を通過した操作だけをExecutorへ渡します。
14. **Execution feedback** — Executorの観測結果を経験記憶へ戻し、次の情動評価に接続します。

## 人格と感情の分離

人格は一時的な情動状態や気分基線とは異なる、長期的な行動傾向として保持します。EGOの初期性格は探索性と持続性を高めつつ、慎重さと熟考性も備えた暫定プロファイルです。通常のイベント入力では変化せず、PECPが評価した十分な根拠を受け取った場合にだけ、小さく更新します。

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

詳細仕様：[PATHOS_AFFECT_PERSONALITY.md](docs/PATHOS_AFFECT_PERSONALITY.md) / [PECP_INTEGRATION.md](docs/PECP_INTEGRATION.md)
