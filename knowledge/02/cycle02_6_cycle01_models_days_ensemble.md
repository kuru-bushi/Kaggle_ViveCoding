# Cycle 02 案②: Cycle 01 の 3 DeBERTa で「days 構成」の ensemble を組む（今すぐ出せる版）

> **位置付け**: 案①（[[cycle02_5_days_faithful_replica]]）の **LLM を外し、Cycle 01 で既に学習・提出済の 3 つの DeBERTa（m1/m2/m3）だけで記事の ensemble 構造（複数 context × weighted mean+max、必要なら cascade）を組む**実行版。**新規モデル学習が不要**なので Cycle 02 で最速に Cycle 01（Public 0.684）を超えに行ける。
>
> **このシリーズ（Cycle 02 の3案）**: 案① [[cycle02_5_days_faithful_replica]] / **案②（本ファイル）** / 案③ [[cycle02_7_rag_improved]]
>
> **ビルド順序**: 案③（retrieval）→ **案②（本ファイル）** → 案①（LLM 追加）。
> → 本案②は **案③の retrieval に依存**する（下記 §0 の 2 サブステージ参照）。

最終更新: 2026-05-30

---

## 0. 本案は 2 サブステージに分かれる（依存関係を明示）

記事の ensemble の多様性は「**モデル × 複数 context（4 検索ソース）**」から来ている。context が無ければ「モデルだけの ensemble」になり、Cycle 01 で既にやった mean+max とほぼ同じになる。そこで本案を 2 段に分ける:

| サブ | 内容 | 前提 | 状態 |
|---|---|---|---|
| **2a** | **今日でも動く版**: m1/m2/m3 を **単一 context（または closed-book）**で mean+max。closed-book mean+max は **Cycle 01 で実施済**（ens Public 0.684 / Private 0.715, ref 53157358） | retrieval 不要 | Cycle 01 で完了。これが本案の出発点 |
| **2b** | **本命**: m1/m2/m3 × **複数 context（案③で作る retrieval ソース）** で weighted mean+max（+ 必要なら cascade） | **案③ [[cycle02_7_rag_improved]] が landed していること** | Cycle 02 本体 |

→ **本案②の「新しさ」は 2b**。context 軸を足してモデル数を「3 モデル」から「3 モデル × N context」に増やし、記事と同じ「同一モデルを別 context で複数回使う」多様性を得る。

---

## 1. 使う 3 モデル（Cycle 01 実績）

| 我々の ID | base model | Cycle 01 単独 Public / Private | 記事構成での役割 |
|---|---|---|---|
| m1 | `microsoft/deberta-v3-large` (plain) | 0.388 / 0.378 | 記事 v1/v2/無印 に相当（plain microsoft）。**単独は弱いが ensemble の `max` 項で多様性に寄与** |
| **m2** | `OpenAssistant/reward-model-deberta-v3-large-v2` | **0.682 / 0.714** | **意図的逸脱**（下記）。我々の最強 single。記事の DeBERTa リストには無いが、reward DeBERTa として記事の "reward modeling" 思想の DeBERTa 版 |
| m3 | `deepset/deberta-v3-large-squad2` | 0.592 / 0.605 | 記事 v3 に一致（squad2） |

### ⚠️ 意図的逸脱: m2（OpenAssistant reward）について

- 記事の 8 DeBERTa は **microsoft×2 + squad2 + microsoft@1024** で、**OpenAssistant reward は含まれない**。
- 記事で reward modeling が使われるのは **LLM 側**（Mistral RM、単独 Public 0.888）。
- 我々の m2 は **reward-model DeBERTa** であり、記事の "reward modeling" 思想を **DeBERTa で先取りした形**。しかも Cycle 01 で**我々の最強 single（Public 0.682）**だった。
- → よって本案は「記事構造の忠実コピー」ではなく、**我々の最強資産（m2）を core に据えた days 派生**。これは弱点ではなく強み。**忠実さより実スコアを優先する**という設計判断として明記する。

---

## 2. context 軸（案③から供給）

2b で使う context ソース（案③ [[cycle02_7_rag_improved]] で構築）。最小 1、推奨 2–3:

| context | 由来 | 性質 |
|---|---|---|
| CtxA | Wikipedia-20230801 を dense（案③の embedder）で retrieve | semantic |
| CtxB | 同コーパスを BM25/TF-IDF で retrieve（sparse） | keyword/固有名詞に強い |
| （CtxC） | MB 270K など別コーパス（余力があれば） | コーパス多様性 |

→ 記事と同じく「**同じモデルを別 context で複数回推論**」して予測を増やす。例: m2×CtxA, m2×CtxB, m3×CtxA, ... 。

---

## 3. 集計（ensemble）

### 3-1. ベース: weighted mean + max（Cycle 01 の流用）

Cycle 01 の `groupby('id').mean() + groupby('id').max()`（[[ensemble_methods]] / `knowledge/01/ensemble_methods.md`）をそのまま拡張:

```python
# 各 (model, context) の softmax 確率 df を縦に積む（id, A..E 列）
# weight は記事に倣い「強いものに高 weight」。初期値は val map@3 で決める
weighted = df.assign(**{c: df[c]*df["weight"] for c in "ABCDE"})
agg = weighted.groupby("id")[list("ABCDE")].mean() + \
      weighted.groupby("id")[list("ABCDE")].max()
top3 = agg.apply(lambda r: " ".join(r.nlargest(3).index), axis=1)
```

- **weight 初期案**: m2=1.0, m3=0.6, m1=0.4（Cycle 01 単独スコア順）。context 間は等重みから開始し val で調整。
- mean = 安定性、max = 確信の高い予測を保持（Cycle 01 で max 項が plain m1 の引き下げを防いだ実績）。

### 3-2. cascade を入れるかの判断

- **原則: まず flat な weighted mean+max で十分**。記事の cascade は **9h 制約に LLM を収めるための時間最適化**であって精度装置ではない（[[cycle02_5_days_faithful_replica]] §0）。
- 本案は **DeBERTa だけ・3 モデル**なので推論は軽く（Cycle 01 実測 1 モデル ~38s/200 行）、9h 制約に当たらない → **cascade 不要**。
- cascade を試すのは「将来 LLM を足して 9h に近づいたとき」（案①へ接続）。その時の閾値は記事の max prob > 0.95 / 0.9 / 0.7 を初期値にする。

---

## 4. 評価・ablation

- **val**: Cycle 02 では Cycle 01 の val=40（80/20）に加え、可能なら **KFold or held-out 200 / GPT 生成追加** で安定化（[[cycle02_4_model_plan]] §4 の R1–R5 規約、記事も train 飽和 → GPT 3000 生成で解決した前例）。
- **必須 ablation（純効果の分離）**:
  1. closed-book mean+max（= 2a, Cycle 01 ens 再現, Public 0.684）↔ context 付き mean+max（2b）→ **context 軸の Δ**
  2. context 1 種 ↔ 2–3 種 → **context 多様性の Δ**
  3. weight 等重み ↔ val 最適化 weight → **weight チューニングの Δ**

---

## 5. 提出ファイル（Cycle 02 の本案ぶん）

| # | submit dir 案 | 説明 | 依存 |
|---|---|---|---|
| f1 | `submit/02_ens_ctx_meanmax/` | m1/m2/m3 × 1–3 context の weighted mean+max | 案③ retrieval |
| f2 | `submit/02_ens_noctx_ctrl/` | 対照: closed-book mean+max（= Cycle 01 ens 再現） | なし |

→ f1 − f2 = retrieval context を ensemble に足した純効果。

---

## 6. 期待効果と現実性

- **期待**: Cycle 01 ens（Public 0.684）に retrieval context を足し、m2 の open-book 化で **0.75–0.82 級**を狙う（retrieval 単体効果 +0.10 級は survey の定量根拠 `knowledge/search/02_rag_accuracy_quantitative_impact.md`）。記事の 0.931 には LLM が無いぶん届かないが、**Cycle 01 超えは堅い**。
- **現実性: 最も高い**。新規モデル学習ゼロ（m1/m2/m3 の重み流用）、追加実装は **retrieval 配線（案③）+ ensemble 集計の context 対応**のみ。RTX 3080 / T4 で軽々収まる。
- これが **Cycle 02 で最初に出すべき提出**。

## 7. 関連

- [[cycle02_5_days_faithful_replica]] — 記事の全 11 モデル構成（本案の上位・LLM 込み）
- [[cycle02_7_rag_improved]] — 本案 2b が依存する retrieval
- `knowledge/01/ensemble_methods.md` — mean+max の実装（流用元）
- `report/01_score_report.md` — m1/m2/m3 単独 + ens の実績スコア
- `knowledge/search/00_ensemble_pipeline_origin_validity.md` — 多様性軸の選び方
