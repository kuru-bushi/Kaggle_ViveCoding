# Cycle 03 / 実験 03_02 — 測定の地固め ＋ max_len(E2) ＋ chunk 再比較(B1決着)

> **目的（RAG の検討）**: ①以降の ablation が結論可能になるよう**測定器を強化**（val を二重化）し、その上で②**context 予算 max_len(E2)** と③**chunk 再比較（token256 vs paragraph を予算↑で再走 = 03_01 の交絡を閉じる）**を 1 サイクルに詰め込んで測る。reader=m2 単独固定。
> 設計＝[[../../knowledge/03/cycle03_2_rag_ablation_list]]（03_02 行）。push 記録＝[[../../knowledge/03/cycle03_5_0302_run]]。スコア index＝`report/03_score_report.md`。

最終更新: 2026-06-02（3本 COMPLETE・全 submit 済・a の LB 着地）

> **🚨 LB が val を覆した（2026-06-06 着地）— 最重要**:
> - **max_len 1024 > 512**（Public 0.847 vs 0.829 = **+0.018**、Private 0.863 vs 0.851 = +0.011、**Public/Private 一致**）。**しかし val は両方(公式 −0.004 / g-ronimo −0.008)で「無効〜微減」と判定 → 二重val が揃って max_len 効果を見落とした**。当初の「max_len 512 維持」結論は**LB により撤回**。
> - **chunk: token256 > paragraph を LB が確認**（@1024 で Public +0.009 / Private +0.009、一致）。公式40 の弱い示唆(+0.05/~1SE)と一致、g-ronimo のタイは誤り。
> - **最良 = token256 / max_len 1024**（Public 0.847 / Private 0.863）。closed-book 0.682/0.714 比 **+0.165/+0.149**。
> **教訓（方法論）**: 二重val でも ±0.01〜0.02 の効果（max_len）は検出できず、LB だけが正しかった。val=40 はノイズ大、g-ronimo は off-distribution で逆方向。**小効果 ablation は val 不能・LB が最終審**。
> ⚠️ **03_01(chunk@512) の 3 本 LB は COMPLETE だが publicScore 空欄のまま＝採点されず（遅延ではない）→ 取得不可扱い**。なお 03_02 の3本は正常に採点された。

---

## 0. なぜ 03_02 がこの形か（測定器の話）

03_01 で「val=40 では知りたい効果が見分けられない」と実証された。ただし**当初の『per-question std≈0.4 → SE±0.06』は誤り**で、`analysis_*.csv` から計算した**真の std は 0.17〜0.27**（MAP@3 は [0,1] 有界・平均0.9 なので std≤0.3）。補正後の実ノイズ:

| split | n | 実測 std | SE(MAP@3) |
|---|---|---|---|
| 公式 val (token256) | 40 | 0.168 | **±0.027** |
| 公式 val (pooled 3mode) | 40 | 0.231 | ±0.036 |
| g-ronimo 大val（想定）| 5389 | ~0.17-0.23 | **~±0.003** |

→ それでも結論は不変: chunk gap 0.033 は公式 val=40 で SE_diff≈0.05 の 0.66倍＝**区別不能**（03_01 の判定は正しい）。**二重 val で SE を下げてから max_len / chunk を測る**のが 03_02。

## 1. 測定器（infra）— 二重 validation

| val | 役割 | 分布 | n | SE | 使い方 |
|---|---|---|---|---|---|
| 公式 val=40 | **gold 分布アンカー** | 公式 STEM | 40 | ±0.027 | 方向の正しさを担保（ノイズ大）|
| g-ronimo 大val | **高解像ランキング** | 一般Wikipedia雑学（leak11除外）| 5389 | ~±0.003 | 相対順位を決める（トピックは雑学寄り）|

- **判定ルール**: g-ronimo で相対順位を読む → 公式40で方向一致を確認 → **最終採用のみ LB で転移を担保**。両者が食い違ったら off-distribution の警告として LB を信じる。
- reader 学習データは**公式160のみ**（g-ronimo は eval 専用＝Cycle03 の reader 固定方針を守る・Cycle04 のデータ拡張と混ぜない）。

## 2. 走らせる 3 本（CONFIG ブロックのみ可変・他は同一）

| dir | CHUNK_MODE | MAX_LEN | CONTEXT_MAX_CHARS | 役割 |
|---|---|---|---|---|
| `kaggle/03_02_token256_len512/` | token256 | 512 | 1843 | 03_01 token256 を二重 val で再確立（基準） |
| `kaggle/03_02_token256_len1024/` | token256 | 1024 | 3686 | **max_len 効果 = この − len512** |
| `kaggle/03_02_paragraph_len1024/` | paragraph | 1024 | 3686 | **chunk 効果@1024 = token256_len1024 − この**（03_01 交絡を閉じる）|

- 1024 は OOM 回避に micro-batch 1×accum16（effective batch 16 を維持＝最適化交絡なし）。CONTEXT_MAX_CHARS を max_len 連動で上げ、予算を実際に使う。

## 3. 実測（実行後に記入）

### 3-1. スコア表（reader / E2E）

| config | 公式val MAP@3 (SE) | g-ronimo MAP@3 (SE) | Top1(公式/gr) | Top3(公式/gr) | MRR(公式/gr) | submit | Public LB | Private LB |
|---|---|---|---|---|---|---|---|---|
| token256 / 512 | **0.9625** (±0.021) | **0.5583** (±0.0054) | 0.925 / 0.400 | 1.000 / 0.769 | 0.963 / 0.611 | 53258101 | 0.829 | 0.851 |
| **token256 / 1024** | 0.9583 (±0.024) | 0.5506 (±0.0054) | 0.925 / 0.391 | 1.000 / 0.766 | 0.958 / 0.604 | 53260673 | **0.847** | **0.863** |
| paragraph / 1024 | 0.9083 (±0.041) | 0.5523 (±0.0054) | 0.875 / 0.390 | 0.950 / 0.771 | 0.920 / 0.604 | 53262284 | 0.838 | 0.854 |

> **LB 順位（Public/Private 一致）= token256/1024 > paragraph/1024 > token256/512**。**最良 = token256 / max_len 1024**（Public 0.847 / Private 0.863）。

> wall: token256/512 = 55分、token256/1024 = **144分**（2.6×）。max_len を上げると計算コストが急増するのに、スコアは下がる（下記 §3-4）。

### 3-2. RAG 評価指標（retrieval recall@k・proxy）

**公式 val=40**

| config | recall@1 | @5 | @10 | @20 | @50 |
|---|---|---|---|---|---|
| token256 / 512 | 0.650 | 0.825 | 0.825 | 0.875 | 0.900 |
| token256 / 1024 | 0.650 | 0.825 | 0.825 | 0.875 | 0.900 |
| paragraph / 1024 | 0.650 | 0.825 | 0.850 | 0.875 | 0.925 |

> token256/512 と /1024 は retrieval が完全に同一（chunk が同じ＝検索結果は max_len に依存しない）。token256 と paragraph の recall@5 も**同値 0.825**（@50 は paragraph がやや上 0.925 vs 0.900）。chunk 粒度は公式 recall をほぼ動かさない。

**g-ronimo val=5389**（一般雑学・このコーパスでは根拠が乏しい＝retrieval headroom 大）

| config | recall@1 | @5 | @10 | @20 | @50 |
|---|---|---|---|---|---|
| token256 / 512 | 0.100 | 0.175 | 0.208 | 0.241 | 0.282 |
| token256 / 1024 | 0.100 | 0.175 | 0.208 | 0.241 | 0.282 |
| paragraph / 1024 | 0.105 | 0.178 | 0.214 | 0.248 | 0.297 |

### 3-3. 誤答 4 分類（公式 / g-ronimo 各々）

**公式 val=40**

| config | correct | reader-miss | rank-miss | retrieval-miss |
|---|---|---|---|---|
| token256 / 512 | 37 | 2 | 1 | 0 |
| token256 / 1024 | 37 | 2 | 1 | 0 |
| paragraph / 1024 | 35 | 4 | 1 | 0 |

**g-ronimo val=5389**

| config | correct | reader-miss | rank-miss | retrieval-miss |
|---|---|---|---|---|
| token256 / 512 | 2156 | 483 | 357 | **2393** (44%) |
| token256 / 1024 | 2109 | 486 | 372 | **2422** (45%) |
| paragraph / 1024 | 2103 | 506 | 423 | **2357** (44%) |

### 3-4. 効果量（Δ）

- **max_len 効果（E2）= val ではゼロ、しかし LB では +（LB が正）**:
  - val Δ: 公式 0.9583 − 0.9625 = **−0.004**（SE±0.024）/ g-ronimo 0.5506 − 0.5583 = **−0.008**（約1SE）→ val は「無効〜微減」。
  - **LB Δ: Public 0.847 − 0.829 = +0.018 / Private 0.863 − 0.851 = +0.011（Public/Private 一致）→ 1024 が明確に良い**。
  - → **val が +0.01〜0.02 の実効果を見落とした典型例**。val=40 はノイズ ±0.024 で検出不能、g-ronimo は off-distribution で逆符号。**結論は LB を採り「max_len 1024 採用（最終構成）」**。コストは wall 2.6×。
- **chunk 効果@1024（B1決着）= token256@1024 − paragraph@1024**:
  - 公式: 0.9583 − 0.9083 = **+0.050**（SE_diff≈0.047 → 約1.06SE・**有意とは言えない**）
  - g-ronimo: 0.5506 − 0.5523 = **−0.002 ＝ 実質タイ**（SE_diff≈0.0076）
  - **03_01 の予算交絡は外れた**: paragraph@512(03_01)=0.9042 → paragraph@1024=0.9083（ほぼ不変）、token256 も @512 0.9375→@1024 0.9583（ノイズ内）。**予算を上げても gap は閉じも開きもしない → 03_01 の差は truncate 由来ではない**。
  - **しかし token256 の優位は確証できない**: 公式40 では +0.05 だが常に ~1SE 内、高解像 g-ronimo では完全タイ。→ **「token256 > paragraph」は弱い STEM 限定効果 or 03_01 のノイズ**。chunk 粒度は recall@5 も同値(0.825)で動かさない。
  - ⚠️ **g-ronimo の限界（重要）**: g-ronimo は retrieval-miss 44%（コーパス被覆律速）。chunk 粒度の差は「引けた質問」内でしか出ないので、被覆律速の g-ronimo では chunk 効果が**マスクされる**。よって chunk/retrieval-粒度 ablation の判定は g-ronimo を過信せず公式40+LB に委ねる。一方 reader 側(top-k/max_len)や embedder（被覆を底上げする）には g-ronimo の高解像が活きる。

## 4. 所見（確定）

最終更新: 2026-06-02（3本 COMPLETE・全 submit 済。a の LB 着地、b/c LB は PENDING）

1. **🚨 max_len 1024 > 512（LB 確定・val は見落とし）**: LB Public 0.847 vs 0.829（+0.018）/ Private 0.863 vs 0.851（+0.011）、**Public/Private 一致**。だが val は公式−0.004 / g-ronimo−0.008 で「無効〜微減」。→ **当初結論「512 維持」を撤回、最終構成は max_len 1024 を採用**。コストは wall 55→144分(2.6×) だが LB +0.01〜0.02 に見合う。**ablation 反復は 512 で速く回し、最終候補のみ 1024 に上げて submit** が現実的。
2. **chunk: token256 > paragraph（LB 確認）**: @1024 で Public/Private とも +0.009。公式40 の弱い示唆(+0.05/~1SE)と一致、g-ronimo のタイは誤り。03_01 の予算交絡も外れた（paragraph は予算↑でも 0.90 台）。→ **token256 を既定確定**。
3. **最良 = token256 / max_len 1024**: Public 0.847 / Private 0.863（closed-book 0.682/0.714 比 **+0.165/+0.149**）。RAG が LB でも主因と再確認。
4. **測定器（infra）は半分成功・半分失敗**: 二重 val は chunk では LB と方向一致したが、**max_len では二重val 揃って LB と逆を出した**。val=40 はノイズ大（±0.027 で +0.018 を検出不能）、g-ronimo は off-distribution（LB 0.829 が公式40(0.96)寄り・g-ronimo(0.56)から遠いことで確認）。→ **±0.01〜0.02 の小効果は val では決められず、LB が最終審**。
5. **g-ronimo proxy の射程**: retrieval-miss 44%（被覆律速）→ **embedder/corpus（被覆 floor を動かす）にのみ信頼、chunk/top-k/max_len など小効果・粒度系は LB 主審**。

### 次への申し送り（LB 着地で更新）
- **03_03 top-k(E1)**: ⚠️ **val（公式40・g-ronimo とも）は top-k の小効果を解像できない公算大**（max_len で実証）。→ **公式40 で当たりを付け、最終候補を LB で判定**。g-ronimo は鈍い。max_len 知見（後半 chunk は希釈気味）と矛盾しない範囲で top-k を振る。
- **03_04 embedder(C1)**: g-ronimo の retrieval-miss 44% を dense でどれだけ救えるか＝**g-ronimo が最も活きる大効果 ablation**。ここは val で決められる見込み。
- **既定の更新**: chunk=**token256 確定**、max_len=**最終は 1024**（反復は 512 で時短）。
- **LB 枠の使い方**: val が小効果に無力と判明 → **submit(5/日) を「最終候補の決着」に温存**し、配線は push で確認（§4-0）。

## 5. 関連
- [[../../knowledge/03/cycle03_2_rag_ablation_list]] — 03_02 = E2 + B1決着
- [[../../knowledge/03/cycle03_5_0302_run]] — push/実行記録
- `report/03/03_01_chunk_size.md` — 本実験が閉じる交絡（予算）の出所
- `report/03_score_report.md` — Cycle 03 スコア正本
