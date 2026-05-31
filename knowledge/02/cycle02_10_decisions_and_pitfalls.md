# Cycle 02 決定ログ & 落とし穴集（後日の再現用）

> **このファイルの役割**: Cycle 02 で **何を・なぜ決めたか（意思決定）** と **どこで詰まり・どう抜けたか（落とし穴）** を、
> 後日忘れても**同じ判断を再現／同じ罠を回避**できる粒度で残す決定ログ。
> - 「最終的に何を実装したか・図」→ [[../../report/02_cycle02_implementation_review.md]]
> - 「なぜ精度が上がるか（理論）」→ [[cycle02_9_why_rag_ensemble_works]]
> - 「スコア正本」→ [[../../report/02_score_report.md]]
> 本ファイルは上記と**重複させず、決定の経緯・捨てた選択肢・再現コマンド**に絞る。

最終更新: 2026-05-31

---

## 0. 再現に必要な確定値（まずここ）

| 項目 | 確定値 |
|---|---|
| コンペ | `kaggle-llm-science-exam`（Code Competition, internet OFF, T4×2, 9h） |
| retrieval コーパス Dataset | `mbanaei/all-paraphs-parsed-expanded`（270K STEM → 2,101,279 段落, cols: title/section/text, 549MB） |
| reader 重み Dataset | m1=`radek1/deberta-v3-large-hf-weights` / m2=`nags98/openassistantreward-model-deberta-v3-large-v2` / m3=`katwooo/deberta-v3-large-squad2` |
| kernel id (f1) | `kunihiro1997/llm-science-exam-02-rag-ensemble` |
| kernel id (g1) | `kunihiro1997/llm-science-exam-02-rag-m2-only` |
| kernel id (案①) | `kunihiro1997/llm-science-exam-02-days-cascade` |
| 学習設定 | max_len 512 / fp16 / batch2 / grad_accum8 / 3 epoch / lr 1e-5 / gradient_checkpointing=True |
| TF-IDF | `TfidfVectorizer(stop_words="english", ngram_range=(1,2), max_features=2_000_000)`、query=prompt+5択、top-5（cascade は top-20→4 view） |
| val | 公式 train 200 行を 80/20, val=40, SEED=42（Cycle 01 と同一分割） |
| 実測 val | f1 ens **0.9333** / g1 m2 **0.9042** / 案① cascade **0.8750** / (参照)C01 closed **0.7958** |
| LB | **未 submit**（自主 1/日の枠を温存） |

再現の基本動線:
```bash
# push（Kaggle T4 で学習+推論。1日制限なし。配線確認もこれで行う）
~/.local/bin/uv run kaggle kernels push -p kaggle/02_rag_ensemble/
# 完了確認
~/.local/bin/uv run kaggle kernels status kunihiro1997/llm-science-exam-02-rag-ensemble
# 出力（submission.csv + ログ）取得
~/.local/bin/uv run kaggle kernels output kunihiro1997/llm-science-exam-02-rag-ensemble -p data/tmp/k02_ens
```

---

## 1. 意思決定ログ（D1〜D8）

各項目: **決定 / 理由 / 捨てた選択肢 / 根拠の所在**。

### D1. コーパスを cirrussearch → `mbanaei/all-paraphs-parsed-expanded`(270K) に変更
- **決定**: 記事準拠の TF-IDF コーパスとして 270K STEM 段落を採用。
- **理由**: ① 記事を `r.jina.ai` で全文取得して読むと **cirrussearch は記事に一切出てこない**（手元ナレッジの誤り）。記事の実体は "MB 270K + TF-IDF"。② 6.67M の Wikipedia-20230801 full より圧倒的に軽く（549MB）、Kaggle Dataset マウントで Notebook 内完結＝ローカル DL 不要。
- **捨てた選択肢**: cirrussearch dump（記事と不一致 + 数十〜数百GB）、Wikipedia-20230801 full（重い、Cycle 03 以降の候補）。
- **根拠**: 旧前提は `knowledge/02/old/` に隔離。記事原典 `data/tmp/days_jina.txt`。

### D2. reader を新規 LLM でなく Cycle 01 の m1/m2/m3 にする
- **決定**: 記事の reader（DeBERTa 4 種 + LLM 3 種）を **Cycle 01 で学習済の m1/m2/m3 で代替**。
- **理由**: 新規学習ゼロで「今すぐ Cycle 01 超え」を狙える。LLM(Mistral QLoRA) 学習は数時間 + コードゼロで急ぎに不適。
- **捨てた選択肢**: Mistral-7B QLoRA を新規学習（案①の本来形）。reference target として `cycle02_5` に温存。

### D3. 案を 3 つに分解しビルド順を 案③→案②→案① にした
- **決定**: 案③ RAG基盤 → 案② 既存3モデル ensemble → 案① 記事忠実 cascade。
- **理由**: retrieval が無いと reader 強化も ensemble の context 軸も成立しない（依存関係）。最小実装で最速に LB 級を出す。
- **実際の着手順との差**: 実装は f1(案②相当)+g1 を先に push し、案① cascade を後から実装した（retrieval が f1 に内蔵されていたため、案②と案③が 1 本にまとまった）。
- **根拠**: `cycle02_5/6/7` の依存図、[[../../report/02_cycle02_implementation_review.md]] §2。

### D4. context を「学習時にも」注入する（最重要の設計判断）
- **決定**: retrieve した context を **train 行にも test 行にも**付与し、`text_a="{context} {prompt}"` で fine-tune。
- **理由**: 推論時だけ context を渡すと reader が context を読む訓練を受けておらず**効果ゼロ or 劣化**。train-test consistency。
- **捨てた選択肢**: 推論時のみ context 注入（楽だが効かない）。
- **根拠**: `knowledge/search/04` 原則4。実測で plain m1 が 0.40→0.85 と激変し正しさが裏付けられた。

### D5. アンサンブル集計は mean+max（Cycle 01 流用）
- **決定**: `score = mean_models(P) + max_models(P)` → top-3。
- **理由**: mean=分散低減、max=強い確信の保持。**1 モデルが壊れても(max が)足を引っ張らない**（実際 m3 が 0.32 に崩れた run でも ens 0.9333 を維持）。
- **捨てた選択肢**: 単純平均（弱モデルに薄まる。Cycle 01 で mean<mean+max を確認済）。

### D6. cascade の 11 スロットを「3 モデル × TF-IDF top-20 の 4 TTA view」で作る
- **決定**: 記事の「11 = モデル×context」を、我々は「m1/m2/m3 × view A/B/C/D」で再現。view は top-20 を `[0:5]`/`[0]+[5:10]`/`[0]+[10:15]`/`[0]+[15:20]` に分割。
- **理由**: 我々は 1 retrieval（TF-IDF）しか持たないので、記事の TTA（検索 ranking を slice する手法）で台数を作った。
- **捨てた選択肢**: 4 種コーパス（記事の Wikipedia/MB-TFIDF/MB-ST/Cohere）。重い・Cycle 03 以降。

### D7. weight は記事の表を忠実コピー（後で「効かない」と判明、それでも維持）
- **決定**: 記事の final-submission weight 表をそのまま m1/m2/m3 に割当（§D7 の帰結は落とし穴 P5）。
- **理由**: 「記事忠実再現」がユーザー指示だったため、性能順に振り直すのではなく**忠実さを優先**。
- **結果**: 弱モデル(m1)に最大 weight 4.25、最強(m2)に最小 1.5 → cascade 0.8750 と最下位。**「忠実だが効かない」ことを実証データとして残す**判断。
- **再調整するなら**: weight を val MAP@3 順（m2>m3>m1）に振り直し、1st stage に m2 を置く（もう「忠実」ではない）。

### D8. 学習・推論は 100% Kaggle、配線確認も push で行う
- **決定**: ローカル GPU 学習は禁止。動作確認も基本 push（Kaggle 上実行ログ）で行う。
- **理由**: push は**1 日回数制限が無い**（消費は GPU 週 30h のみ）。ローカル GPU 学習は WSL2 I/O で非常に遅い。submit だけが希少（自主 1/日）。
- **根拠**: `CLAUDE.md` §3-bis / §4-0。memory `feedback-no-local-training-kaggle-t4`。

---

## 2. 落とし穴集（P1〜P6）— 同じ罠を踏まないために

各項目: **症状 / 原因 / 対処 / 教訓**。

### P1. ローカル smoke を縮めすぎて偽陽性エラー
- **症状**: cascade のローカル smoke を `max_len=96` で実行 → `Truncation error: Sequence to truncate too short`。
- **原因**: 96 が短すぎて `truncation="only_first"` が option(text_b) を残せなかった。**本番 512 では出ない**。
- **対処**: smoke の max_len を 256 以上にする。あるいは **GPU を使わないドライラン**（import + ロジックのみ）に留める。
- **教訓**: **縮めすぎた smoke のエラーは本番のバグとは限らない**。CLAUDE.md §3-bis に明記済み。

### P2. cascade v1 で CUDA OOM
- **症状**: m3 学習開始直後に `torch.OutOfMemoryError`（T4 16GB）。m1/m2 は完走していた。
- **原因**: 3 モデルの Trainer を**同時にメモリ保持**（`trained[role]=(trainer,tok)`）したまま次を学習 → DeBERTa-large×3 が GPU に乗って溢れた。
- **対処**: 「**1 モデル学習 → そのモデルの全 view 予測を取得 → `del`+`empty_cache()` で解放 → 次モデル**」に変更。予測（小 numpy）だけ保持。
- **教訓**: 複数モデルを順次使う時は **GPU に同時に乗るのは常に 1 つ**にする。f1 ensemble は元からこの形だった（cascade で保持に変えたのが事故）。

### P3. cascade のゲートが全く発火しない（v2 で発見）
- **症状**: `finalized-stage distribution: {4th: 40}`。全問が 4th まで素通り → cascade = flat（同値）。
- **原因A（実装バグ）**: ゲート判定を **weighted blend(mean+max)** の max で行っていた。スケールが閾値 0.95 等と噛み合わない。記事は **生 softmax の max** でゲートする。
- **対処A**: `cascade_blend` でゲート用に `stage_raw = mean(該当stageのslotのsoftmax)` を別計算し、その max を閾値と比較（v3 で修正）。
- **教訓**: 「確率に対する閾値」は**生 softmax**で評価する。weight や blend を掛けた値で判定しない。

### P4. ゲート修正後（v3）も発火しない（構造的）
- **症状**: v3 でも `{4th: 40}`、cascade 0.8750 = flat。
- **原因B（構造）**: 1st stage が `m1/A`(microsoft, val 0.41, raw softmax max≈0.4)。**0.95 を超える設問がゼロ**。記事は 1st に有能なモデルを置いていた。
- **対処**: 1st stage に強いモデル(m2)を置く / 閾値を下げる。ただし「記事忠実」を捨てる判断が要る（D7 参照、ユーザー判断領域）。
- **教訓**: cascade の早期 stage には**確信度が高く出る強モデル**を置かないとゲートが死ぬ。

### P5. 記事 weight 忠実コピーが弱モデル過大評価を生む
- **症状**: cascade 0.8750 < 最良単体 m2 0.9042（アンサンブルが構成最良を下回る = weight が逆）。
- **原因**: 記事の 8 DeBERTa は全部 val 0.78–0.88 で**実力が揃っていた**ため weight 差が破綻しない。我々は 0.41〜0.90 と差が大きく、忠実 weight が最弱 m1 に最大 4.25 を与えた。
- **対処**: weight を自分の val 実力順に再調整（D7）。
- **教訓**: **上位解法の「構造」は移植可、「ハイパラ(weight/閾値/stage配置)」は自分のモデル実力に合わせ再調整必須**。Cycle 02 最大の学び。

### P6. squad2(m3) が fp16 で学習不安定（run ごとに乱高下）
- **症状**: m3 の train_loss が 12.9 で固定（grad_norm=inf）、val 0.32。だが**別 run では val 0.90 と正常**（f1 run=0.32 / cascade v3 run=0.90）。
- **原因**: fp16 の勾配オーバーフロー（GradScaler が step を skip）。run ごとにランダムに発生。
- **対処候補**: grad clip 追加 / lr 下げ / max_len 抑制 / squad2 を外す。T4 は bf16 非対応なので fp16 回避は不可。
- **教訓**: **スコアの再現性に関わる**。同一コードでも m3 の val が 0.32〜0.90 と振れるので、cascade/ensemble の数値は「その run の値」と理解する。Cycle 03 で要対処（保留事項）。

---

## 3. 1 行まとめ（次回最初に読む用）

1. コーパスは `mbanaei/all-paraphs-parsed-expanded`、reader は m1/m2/m3 流用、context は**学習時にも注入**。
2. 学習・推論・配線確認は**全部 Kaggle push**（1日制限なし）。submit だけ温存。
3. cascade は記事忠実だと**弱モデル過大評価でゲート死亡** → 効かない。構造は移植可・**ハイパラは要再調整**。
4. squad2 は fp16 で**乱高下**するので数値は run 依存。

## 関連
- [[../../report/02_cycle02_implementation_review.md]] — 実装レビュー（図・全体像）
- [[cycle02_9_why_rag_ensemble_works]] — RAG がなぜ効くか（理論・実測）
- [[../../report/02_score_report.md]] — スコア正本 + cascade 診断
- `kaggle/02_{rag_ensemble,rag_m2_only,days_cascade}/` — 3 提出 Notebook
- `CLAUDE.md` §3-bis / §4-0 — Kaggle 学習徹底・push/submit 使い分け
