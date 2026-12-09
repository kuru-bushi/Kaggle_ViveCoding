# 04_01 — reader 強化（long-context reader / 世代差）

## 概要（最初に読む）

**何の文書か**: Cycle04 の本命レバー「強い reader」の実験記録。診断(04_00b)で cdeotte in-corpus の読解ミス67%＝reader 律速と判明 → reader を ModernBERT-large 等に替えて cdeotte adjudicator（m2 baseline: full 0.6216 / in-corpus 0.698）を超えるか測る。計画 [[../../knowledge/04/cycle04_1_selfroute_plan]]。

**結論（04_01a/c で確定）**: **素の reader 差し替えでは m2 を超えられない**。ModernBERT-large(cv938) は train-harder(10ep/lr2e-5)でも cdeotte full 0.483（m2 0.622）止まりで頭打ち＋過学習。**過小学習説は否定**。根本原因＝**160問という学習データ希少 × reader 事前学習の差**（m2=reward-model 事前学習で MCQ 直結・少データで高精度／ModernBERT=generic backbone でゼロ head・160問では学習不足）。診断の「reader 律速」は正しいが、**強い reader を得るには (a)学習データ拡張 か (b)fine-tune 不要の生成LLM** が要る＝戦略的分岐。

最終更新: 2026-06-17（04_01a/c 完了・ボトルネック=データ希少×事前学習差 を確定）。

---

## 04_01a — reader swap: m2 → ModernBERT-large（context 統制 top5@512）

| 指標 | ModernBERT-large(cv938) | m2 baseline | Δ |
|---|---|---|---|
| official-40 MAP@3 | 0.8167 | 0.9875 | −0.171 |
| cdeotte full MAP@3 | 0.4523 | 0.6216 | −0.169 |
| cdeotte in-corpus MAP@3 | 0.5353 | 0.6980 | −0.163 |

学習中 official-val: epoch1 0.767 → epoch2 0.829 → epoch3 0.817（頭打ち前）。wall 56分。

### 考察（型・批判的）

- **設定基準**: reader=ModernBERT-large(cv938, model_type modernbert/8k 確認)、retrieval/context は 03_04b 統制(top5@512)、学習は m2 と同じ lr1e-5/3ep/eff16。
- **事前の言える化**: 同 context で ModernBERT > m2 なら reader 世代差が読解ミスに効く。
- **事後考察（断定回避）**: **下回った。だが「reader 強化無効」とは言えない**。confound:
  1. **過小学習（最有力）**: 160問/eff16 = **30 optimizer step**。新規 MCQ ヘッドが訓練不足。official-val が伸び切る前に頭打ち（0.83 止まり）。m2 は reward-model 事前学習で MCQ に好条件、ModernBERT は generic backbone ゼロ head で 30 step は不足。
  2. **backbone 交絡**: cv938 は別タスク fine-tune 済（pristine base でない）。
  3. **データ希少**: reader を official-160 のみで学習する本プロジェクト方針が、事前学習の弱い ModernBERT には不利かも。
- **情報不足→次**: まず**過小学習を潰す**（04_01c: epochs↑/lr↑/warmup↑、cv938 据え置き＝1変更）。届けば学習量律速、なお駄目なら pristine base / 学習データ拡張 / 生成LLM(Qwen) を検討。

## 04_01c — train-harder（epochs 3→10 / lr 1e-5→2e-5 / warmup 0.01→0.1, cv938 据え置き）

| 指標 | 04_01a(3ep) | 04_01c(10ep) | m2 |
|---|---|---|---|
| official-40 | 0.8167 | 0.8417 | 0.9875 |
| cdeotte full | 0.4523 | 0.4833 | 0.6216 |
| cdeotte in-corpus | 0.5353 | 0.5804 | 0.6980 |

学習曲線 official-val: 0.79→0.87(ep2-3)→0.84(頭打ち)。eval_loss 1.53→0.70（下降継続）だが val MAP 頭打ち＝**160問に過学習**。

### 考察（確定）
- **過小学習説は否定**: 学習量↑で +0.03〜0.045 のみ・val 頭打ち・train loss だけ下降（過学習）。hyperparams は律速でない。
- **根本原因＝データ希少×事前学習差**: m2(reward-model 事前学習) は 160問で MCQ 直結・高精度。ModernBERT(generic) は 160問では不足。**素の差し替えで m2 超えは不可**。
- **次の分岐（戦略）**: ①学習データ拡張（cdeotte held-out で train・両 reader 再評価）②pristine base 確認（confound 除去・ただしデータ希少は残る）③生成LLM Qwen（fine-tune 不要で少データ問題を回避・高天井・重い）④m2 据え置き→long-context(04_01b 上位漏れ33%)へ。→ **ユーザー判断**。

---

## 関連
- [[04_00_diagnostic]] — 本命=reader を示した診断（adjudicator=cdeotte in-corpus）
- [[../../knowledge/04/cycle04_1_selfroute_plan]] — Cycle04 計画
