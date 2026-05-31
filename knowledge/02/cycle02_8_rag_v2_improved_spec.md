# Cycle 02 案③-spec: 改善版 RAG の実装仕様（build-ready）

> **位置付け**: [[cycle02_7_rag_improved]] が掲げた改善方針（reranker / hybrid / embedder 更新）を、**そのまま Kaggle Notebook に起こせる粒度**まで具体化した実装仕様。コードは本 spec を確定後に着手する。
>
> **このシリーズ（Cycle 02）**: 案① [[cycle02_5_days_faithful_replica]] / 案② [[cycle02_6_cycle01_models_days_ensemble]] / 案③設計 [[cycle02_7_rag_improved]] / **案③実装spec（本ファイル）**
>
> **前提となる既存資産**:
> - 現行 baseline コード = `kaggle/02_rag_ensemble/02_rag_ensemble.py`（TF-IDF only retrieval + m1/m2/m3 mean+max。**dense も reranker も無い**）と `kaggle/02_rag_m2_only/`（reader を m2 単独に絞った版）
> - コーパス = `mbanaei/all-paraphs-parsed-expanded`（270K STEM 段落, cols: title/section/text。記事の "MB 270K" 系）
> - reader weights（Kaggle Dataset 化済）: `nags98/openassistantreward-model-deberta-v3-large-v2`（m2）, `radek1/deberta-v3-large-hf-weights`（m1）, `katwooo/deberta-v3-large-squad2`（m3）

最終更新: 2026-05-30

---

## 0. このサイクルで測りたい「純効果」と提出設計

現行 baseline（TF-IDF only）から **retrieval pipeline を 1 層ずつ足して**、各層の純効果を ablation で確定する。reader は **m2 単独に固定**して retrieval 改善だけを切り出す（3 モデル ensemble 化は効果確定後に案②へ回す。複数同時変更しない＝`knowledge/search/04` §7 原則5）。

| # | submit dir | retrieval 構成 | reader | 測れる純効果 | 状態 |
|---|---|---|---|---|---|
| **b0** | （Cycle 01）| **無し（closed-book）** | m2 単独 | — | ✅ ref 53113415 Public 0.682480 |
| **g0** | `kaggle/02_rag_m2_only/` | **TF-IDF only, top-5** | m2 単独 | g0−b0 = sparse retrieval の効果 | ⬜ 既存コード・未提出 |
| **g1** | `submit/02_rag_dense/` | **dense gte-small only, top-5** | m2 単独 | g1−g0 = sparse→dense の差 | 🔵 本spec で実装 |
| **g2** | `submit/02_rag_hybrid_rerank/` | **dense+TF-IDF → RRF → bge-reranker → top-10** | m2 単独 | g2−g1 = hybrid+reranker の効果 | 🔵 本spec で実装（本命）|

> reader を m2 単独に固定する理由: g1/g2 の差を「retrieval の差」だけにするため。最終的に最良 retrieval が決まったら、その context で **案② の 3 DeBERTa mean+max** を組んで Cycle 01 ens（Public 0.684）超えを狙う（= 案②本体）。
>
> **1 Notebook 1 提出**。g1 と g2 を別 kernel に分ける（混ぜると ablation が壊れる）。

---

## 1. 確定した設計判断（迷いどころを先に潰す）

| 論点 | 採用 | 理由 |
|---|---|---|
| コーパス | **`mbanaei/all-paraphs-parsed-expanded`（270K）を据え置き** | baseline(g0) と同一コーパスにしないと g1−g0 が「embedder の差」にならず「コーパスの差」と混ざる。6.67M Wikipedia への拡大は **別 ablation（後続）**。`knowledge/search/04` §7 原則5 |
| dense embedder | **`thenlper/gte-small`** を基準 | 本コンペ自前知見で最良級（Lizhecheng02: gte-small 0.851 > bge-small 0.822）。「最新へ盲信して替えない」（[[cycle02_7_rag_improved]] §1 humility note）。e5-large/bge-large は **g2 が効いた後の追加 ablation** |
| sparse | **TF-IDF（既存 baseline の実装を再利用）** | g0 と同じベクトライザ。BM25 への置換は別 ablation |
| fusion | **RRF（Reciprocal Rank Fusion）**, `k=60` | weight tuning 不要・堅牢（`knowledge/search/04` 原則2）。dense top-50 と sparse top-50 を rank だけで融合 |
| reranker | **`BAAI/bge-reranker-v2-m3`**（cross-encoder） | 上位 2nd/4th/6th が明示 reranker、記事 7位は不在＝伸びしろ（[[cycle02_7_rag_improved]] §1 改善A）|
| retriever top-k → reranker top-n | **fuse top-50 → rerank → top-10** | recall を上流で広く / precision を下流で（`knowledge/search/04` 原則1）|
| reader context 長 | **max_length 768**（infer/train 共通、まず）| Cycle 01 は 384、baseline は 512。4th place「512→1024→1280 で steady gain」を踏まえ 768 から。1024 は OOM 見て判断 |
| embedding 計算場所 | **g1/g2 ともに Notebook 内で gte-small を 270K に対し推論**（事前 Dataset 化しない） | 270K × gte-small(33M) embed は T4×2 fp16 で数分。事前 Dataset 化の運用コストを避ける。重くなったら（6.67M 化時）事前計算 Dataset へ |

---

## 2. g1 Notebook（dense gte-small only）— 最小改善

**目的**: baseline の TF-IDF を gte-small dense に差し替えるだけ。reranker・hybrid なし。`02_rag_m2_only.py` の `build_context()` だけ差し替える形。

### パイプライン
```
corpus 270K(text) ──gte-small embed(fp16,GPU,batch512)──► E (N,384) 正規化
query = "{prompt} {5択連結}"（gte は prefix 不要・下記注記参照）──gte-small embed──► q (1,384) 正規化
cos 類似度 = q @ E.T  ──► top-5 段落 ──► context 連結(max ~1800字)
context を train/test 両方に付与 ──► m2 fine-tune(with context) ──► top-3
```

### gte-small の使い方（重要な注意）
- gte 系は **query/passage prefix 不要**（e5 と違う）。ただし正規化（L2）して cos 類似。
- 文長上限 512 token。段落は 256 token 想定なので切り捨て少。
- `sentence-transformers` で `SentenceTransformer(model_dir).encode(..., normalize_embeddings=True, batch_size=512, device="cuda")`。internet OFF なので **gte-small を Kaggle Dataset 化して mount**（§4）。

### 依存（kernel-metadata.json dataset_sources）
```
nags98/openassistantreward-model-deberta-v3-large-v2   # m2 reader
mbanaei/all-paraphs-parsed-expanded                     # 270K corpus
<gte-small を入れた Kaggle Dataset>                      # §4 で用意
```

---

## 3. g2 Notebook（hybrid RRF + bge-reranker）— 本命

### パイプライン
```
corpus 270K
   ├─ dense:  gte-small embed → cos top-50            ┐
   └─ sparse: TF-IDF(1-2gram) → top-50                ┘
                 │ RRF(k=60) で rank 融合 → fused top-50
                 ▼
   bge-reranker-v2-m3 cross-encoder で (query, paragraph) を採点
                 │ score 降順
                 ▼  top-10
   context 連結(max ~2400字, 768token に収まる量) → m2 fine-tune(with context) → top-3
```

### RRF 実装（コア。これだけで fusion は済む）
```python
def rrf_fuse(dense_ranks, sparse_ranks, k=60, top=50):
    # dense_ranks/sparse_ranks: list[corpus_idx]（順位順）
    score = {}
    for r, idx in enumerate(dense_ranks):
        score[idx] = score.get(idx, 0.0) + 1.0 / (k + r)
    for r, idx in enumerate(sparse_ranks):
        score[idx] = score.get(idx, 0.0) + 1.0 / (k + r)
    return [i for i, _ in sorted(score.items(), key=lambda x: -x[1])[:top]]
```

### reranker 実装
```python
from sentence_transformers import CrossEncoder
ce = CrossEncoder(reranker_dir, max_length=512, device="cuda")  # bge-reranker-v2-m3
pairs = [(query, corpus_text[idx]) for idx in fused_top50]
scores = ce.predict(pairs, batch_size=64, show_progress_bar=False)
reranked = [idx for idx, _ in sorted(zip(fused_top50, scores), key=lambda x: -x[1])[:10]]
```
- bge-reranker-v2-m3 は ~568M、fp16 で T4 余裕。train+test 400 設問 × 50 ペア = 2万ペアのみ（context は train/test 両方に付与）→ 数分。
- `CrossEncoder` が無ければ `AutoModelForSequenceClassification` + sigmoid で代替（同 logits）。

### 依存（dataset_sources）
```
nags98/openassistantreward-model-deberta-v3-large-v2   # m2 reader
mbanaei/all-paraphs-parsed-expanded                     # 270K corpus
<gte-small Kaggle Dataset>
<bge-reranker-v2-m3 Kaggle Dataset>                     # §4 で用意
```

---

## 4. 事前準備：embedder / reranker を Kaggle Dataset 化（internet OFF 対策）

Notebook は internet OFF なので、gte-small と bge-reranker-v2-m3 の**重みを Kaggle Dataset として事前 upload** する。手順（`CLAUDE.md §6` + `scripts/prefetch_hf_model.py`）:

```bash
# 1) ローカルに HF から取得（prefetch スクリプト推奨）
~/.local/bin/uv run python scripts/prefetch_hf_model.py --repo thenlper/gte-small        --dest data/tmp/gte-small        --workers 8
~/.local/bin/uv run python scripts/prefetch_hf_model.py --repo BAAI/bge-reranker-v2-m3   --dest data/tmp/bge-reranker-v2-m3 --workers 8

# 2) Kaggle Dataset 化（既存の公開 Dataset があればそれを mount でも可。まず検索）
kaggle datasets list -s "gte-small"
kaggle datasets list -s "bge-reranker-v2-m3"
# 無ければ自前 upload: kaggle datasets create -p data/tmp/gte-small  (dataset-metadata.json 要)
```
- **まず公開 Dataset を検索**して使えれば upload 不要（DL 帯域も節約）。無い場合のみ自前 upload。
- `sentence-transformers` 本体は Kaggle 既定環境に入っている想定。無ければ wheel を Dataset 同梱 or `pip --no-index`。

---

## 5. 層別評価（提出前にローカルで取る指標）

| 層 | 指標 | 取り方 | 合格目安 |
|---|---|---|---|
| retriever | recall@50 | train 200 の正解 chunk が fused top-50 に入る率。gold は「answer 文字列 or 設問キーワードを含む段落」で近似 | ≥ 0.90 |
| reranker | recall@10（top-50→10 後）| 同 gold が top-10 に残る率 | retriever比で落ちない |
| E2E | val MAP@3 | 80/20 split（SEED=42, baseline と同分割）で m2 fine-tune | g0/Cycle01 を上回る |

- ローカルで回すのは **retrieval 部分（embed+RRF+rerank）と val MAP@3 の信号確認のみ**。学習・提出は Kaggle Notebook 側（ローカル GPU 長時間占有は避ける、`CLAUDE.md §3` / メモリ "No local training"）。
- gold 注釈が緩いので recall は目安。最終判断は LB の g2−g1。

---

## 6. 時間・メモリ見積（Kaggle T4×2, 9h 上限）

| 工程 | 見積 | 備考 |
|---|---|---|
| 270K corpus load | ~30s | arrow → pandas |
| gte-small embed 270K | ~3–6min | fp16, batch512, GPU |
| TF-IDF fit+transform | ~1–2min | baseline 実測同等 |
| RRF fuse 400設問 | <5s | 純 Python |
| bge-reranker 400×50ペア | ~2–4min | fp16 cross-encoder |
| m2 fine-tune (3ep, 512–768 len) | ~3–5min | Cycle 01 m2 実測 2.3min/256len ベース |
| m2 infer 200行 | ~40s | |
| **合計** | **~15–20min** | 9h に対し余裕大。1024 len や 3 モデル化の余地あり |

→ メモリ: gte-small embed E(270K×384×4byte≈410MB) + reranker 568M fp16 + DeBERTa large。**逐次実行**（embed→free→rerank→free→reader）で 16GB 収まる。

---

## 7. 実装の進め方（コード着手時の順序）

1. `kaggle/02_rag_dense/02_rag_dense.py` を `02_rag_m2_only.py` から複製し、`build_context()` を **gte-small dense top-5** に置換（= g1）。`_smoke_local.py` 流用で 5 行疎通。
2. `kaggle/02_rag_hybrid_rerank/02_rag_hybrid_rerank.py` を g1 から派生：dense top-50 + sparse top-50 → `rrf_fuse` → `bge-reranker` → top-10（= g2）。
3. §4 の Dataset を用意（公開検索 → 無ければ upload）し kernel-metadata.json に追記。
4. ローカル smoke（合成コーパス）で wiring 確認 → §5 の retrieval 指標をローカル取得。
5. **提出は `CLAUDE.md §4/§5` の手順**（GPU=T4 確認・提出予定表提示・承認待ち）。g1 と g2 を別々に push。
6. 結果を `report/02_score_report.md` に R1–R5 で記録、g2−g1 = hybrid+reranker 純効果を明示。

---

## 8. リスクと縮退

| リスク | 縮退策 |
|---|---|
| gte-small / bge-reranker の公開 Dataset が見つからず upload も帯域で詰む | g1（dense only）を先に出す。reranker は後続サイクルへ |
| reranker を足しても g2−g1 ≤ 0 | top-k(5/10/30) sweep、reranker max_length を 512→上げる、fusion を「RRF」→「別 context で後段 ensemble」（記事方式）に切替（[[cycle02_7_rag_improved]] §1 改善B 注） |
| 768 len で OOM | 512 に戻す（baseline 実績あり）。gradient_checkpointing は既に on |
| in-notebook embed が遅い | 6.67M に拡大する時のみ事前計算 embedding を Kaggle Dataset 化 |

---

## 9. 関連
- [[cycle02_7_rag_improved]] — 本spec の上位（改善方針 A/B/C/D/E）
- [[cycle02_6_cycle01_models_days_ensemble]] — 本spec で確定した最良 context を消費する reader/ensemble（案②本体）
- [[cycle02_5_days_faithful_replica]] — 記事の正確な原典
- `kaggle/02_rag_ensemble/` `kaggle/02_rag_m2_only/` — 流用元 baseline 実装
- `knowledge/search/01_rag_top_solutions_survey.md` — reranker/embedder ablation の根拠
- `knowledge/search/04_rag_build_and_iterate.md` — RAG 構築原則（recall上流/precision下流, RRF, 1変更1実験）
- `report/02_score_report.md` — 結果記録先
</content>
</invoke>
