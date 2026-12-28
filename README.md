# EGO

EGO（Emergent Generative Organism）は、情と理を不可分の中核として、自律的な学習・認識・創造へ向かう知能システムの開発プロジェクトです。

## 現在の開発対象

最初の実装対象は、EGOの情動エンジン **PATHOS** です。PATHOSは感情ラベルを出す分類器ではなく、出来事を評価し、複数の情動を同時に形成・持続・変化させ、内発的動機へつなぐ制御層です。

現在の実装範囲：

- 6つの情動チャネル：Curiosity / Boredom / Alarm / Frustration / Satisfaction / Anticipation
- 各チャネルの下位評価要素と、最新イベントの説明可能なAppraisal breakdown
- 正・負・不確実・準備動機を分けたAnticipation
- 予測・学習・目標価値を分離したAppraisalContext
- phasic / episode / mood baselineの時間発展
- 内発的Drive生成と競合調停（Explore / Continue / Prepare / SwitchTask / Verify / Protect / Replan / Consolidate）
- 感情状態とは別に保持する、ゆっくり変化するPersonalityProfile
- 好奇心とアクセス権限を分離するExplorationPolicy
- 入力検証、重複排除、単調時刻、履歴上限、境界判定テスト

## リポジトリ構成

```text
.
├── Cargo.toml
├── crates/
│   └── pathos/
│       ├── Cargo.toml
│       ├── src/
│       │   ├── appraisal.rs
│       │   ├── arbitration.rs
│       │   ├── boundary.rs
│       │   ├── context.rs
│       │   ├── drive.rs
│       │   ├── dynamics.rs
│       │   ├── engine.rs
│       │   ├── event.rs
│       │   ├── model.rs
│       │   ├── personality.rs
│       │   └── lib.rs
│       ├── examples/
│       └── tests/
├── docs/
│   ├── PATHOS_FOUNDATION.md
│   └── PATHOS_AFFECT_PERSONALITY.md
└── .github/
    └── workflows/
        └── pathos.yml
```

## PATHOSの処理フロー

1. **Event validation** — 入力イベント、数値、識別子、時刻を検証します。
2. **Context validation** — 予測の価値・確信度・時間的近さ・学習可能性を検証します。
3. **Appraisal** — 好奇心、退屈、危機感、不満、満足、期待をそれぞれ複数の要素に分解して評価します。
4. **Affect dynamics** — 短期反応・持続エピソード・気分基線を別々に時間発展させます。
5. **Personality modulation** — 開放性、持続性、慎重さ、熟考性、欲求不満耐性、情動反応性で評価傾向を調整します。
6. **Drive generation / arbitration** — 探索、継続、切替、検証、防衛、再計画、記憶整理の要求を生成し、主動機とGuardを調停します。
7. **Exploration permission boundary** — 公開情報の観察、非公開データの読取・変更、削除、コード実行、外部作用を権限と同意に基づいて判定します。
8. **PECP / Scheduler boundary** — 実際の計画・制約・計算資源割当・行動実行は統制側に委ねます。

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

PATHOSは現在、外部crateに依存せずRust標準ライブラリのみで構築しています。

## 現時点の重要な限界

現在の実装は、説明可能で時間変化する機能的な情動制御モデルです。これだけで人間のような主観的感情体験や意識が成立したとは主張しません。

また、ExplorationPolicyは実行側が利用する権限判定契約です。実際のファイル・アカウント・ツール操作を保護するには、将来のPECP / Executorアダプターがこの判定を必ず実行前に強制する必要があります。

詳細仕様：[PATHOS_AFFECT_PERSONALITY.md](docs/PATHOS_AFFECT_PERSONALITY.md)
