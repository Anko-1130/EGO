# EGO

EGO（Emergent Generative Organism）は、情動と理性を不可分の中核として、自律的な学習・認識・創造へ向かう知能システムの開発プロジェクトです。

## 現在の開発対象

最初に、EGOの情動エンジン **PATHOS** の基礎を構築しています。

PATHOS は感情ラベルを出力するだけの分類器ではありません。入力イベントを評価し、複数の情動チャネルを時間発展させ、内発的動機（Drive）と注意・計算資源の要求を生成する制御中枢です。

### リポジトリ構成

```text
.
├── Cargo.toml
├── crates/
│   └── pathos/
│       ├── Cargo.toml
│       ├── src/
│       │   ├── appraisal.rs
│       │   ├── arbitration.rs
│       │   ├── drive.rs
│       │   ├── dynamics.rs
│       │   ├── engine.rs
│       │   ├── event.rs
│       │   ├── model.rs
│       │   └── lib.rs
│       ├── examples/
│       │   └── affect_cycle.rs
│       └── tests/
│           └── integration.rs
├── docs/
│   └── PATHOS_FOUNDATION.md
└── .github/
    └── workflows/
        └── pathos.yml
```

## PATHOS の初期パイプライン

1. **Event validation** — 入力の識別子・時刻・数値範囲を検証します。
2. **Appraisal** — 新規性、情報獲得見込み、目標関連性、危険、停滞、進捗などを評価します。
3. **Affect dynamics** — 好奇心、退屈、危機感、フラストレーション、満足、期待を同時に保持し、短期反応・持続状態・気分基線を別々に更新します。
4. **Drive generation** — 探索、継続、切替、検証、防衛、再計画、記憶整理の要求を生成します。各Driveには、対応する情動チャネルに寄与したイベントだけを根拠として関連付けます。
5. **Drive arbitration** — 期限、優先度、信頼度、切替ヒステリシスを使って主動機を決め、検証要求を並行するガードとして保持します。重大な防衛要求は通常の切替待ち時間を迂回します。
6. **PECP integration boundary** — PATHOS は理由付きの要求を出し、最終的な計画・制約・実行可否はPECPやScheduler側に委ねます。

同じ初期状態・設定・イベント列に対して、状態更新は決定論的に再現できることを基本とします。重複イベントの再加算、時刻逆行、不正な数値、無制限な履歴増加も防止対象です。保持対象外の古い証拠に依存するDriveは、無関係なイベントを原因として誤表示せず、`PersistentState` として示します。

## 開発・テスト

Rust stable が必要です。

```bash
cargo fmt --all -- --check
cargo test --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
```

PATHOS は現在、外部クレートに依存せず Rust 標準ライブラリのみで構築しています。

## 開発状況

- [x] PATHOS の言語非依存基礎設計
- [x] Rust workspace / PATHOS core crate
- [x] 情動イベント検証と重複排除
- [x] 情動評価と時間発展
- [x] 内発的 Drive 生成と根拠追跡
- [x] Drive競合調停・切替ヒステリシス
- [ ] ArbitrationのCI検証
- [x] 初期ユニット・統合テスト（22 unit + 2 integration）
- [x] CIによるフォーマット・テスト・Clippyの正常完了確認
- [ ] PECPとの実接続
- [ ] 計算資源Schedulerとの実接続
- [ ] PECPの評価結果を使った長期情動基線の調整

この段階の情動モデルは、検証可能な機能的制御機構です。情動状態の数値表現だけをもって、主観的体験や意識の成立を断定しません。

詳細な仕様は [PATHOS_FOUNDATION.md](docs/PATHOS_FOUNDATION.md) を参照してください。
