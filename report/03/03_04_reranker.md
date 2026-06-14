# Cycle 03 / 実験 03_04 — reranker (D1) ablation（bge-reranker-v2-m3）

## この文書の概要（最初に読む）

**何をした実験か**: reader=m2・embedder=TF-IDF（03_03 で確定）固定のまま、**TF-IDF top-50 → cross-encoder reranker(bge-reranker-v2-m3) で再ランク → 上位5を reader へ**を入れて精度が上がるか測る。

**結論（2026-06-12 確定）**:
- **reranker(query=prompt) + max_len1024 が Cycle 03 全体の新記録 = Pub 0.855 / Pri 0.871**（ref 53593464）。旧最高 03_02 token256/len1024(no-reranker)=0.847/0.863 を両 LB で +0.008 更新。→ **reranker 採用確定**。
- **ただし context 長依存**: 同じ reranker(q=prompt) でも max_len**512** では 0.840＝no-reranker(0.847)に負ける。**max_len1024 とセットで初めて効く**。
- **rerank クエリ設計が決定的**: query=full(質問+5択全部)は逆効果(0.791/0.804, recall@5 0.825→0.525)。**query=prompt(質問のみ)が正解**。

設計＝[[../../knowledge/03/cycle03_6_rag_param_optimization]]（03_04 行）。

最終更新: 2026-06-12（**03_04b reranker q=prompt + max_len1024 = Pub 0.855/Pri 0.871 が Cycle 全体の新記録**。旧最高 03_02(0.847/0.863)を両 LB で +0.008 更新。reranker は max_len1024 とセットで効く＝採用確定。ref 53593464）

---

## 調整パラメータの表（§7-bis）

| NN | レバー | 調整パラメータ（変数・水準） | 仮説 | 証明したいこと |
|---|---|---|---|---|
| 03_04 | reranker (D1) | **reranker 有無 + rerank クエリ**: 無し(基準) / bge-reranker-v2-m3 (query=full / query=prompt), pool=50 | 本番は TF-IDF の pool recall@50=0.90 と広いのに recall@5=0.825＝上位5に入りきらない根拠がある。cross-encoder で上位へ押し上げれば recall@5↑・reader-miss↓ | reranker で公式40 の recall@5 / reader-miss / MAP@3 が改善するか。審判=公式40+LB。**悪化したら不採用** |

## 実測

| 構成 | official MAP@3 (SE) | recall@1 | recall@5 | g-ronimo | 4-class(公式) | wall | submit | LB |
|---|---|---|---|---|---|---|---|---|
| TF-IDF 基準(03_03) | 0.9625 (±0.021) | 0.650 | **0.825** | 0.5583 | 37/2/1/0 | 55分 | 53258101 | Pub 0.829 |
| reranker query=full | 0.9083 (±0.032) | 0.400 | **0.525** ⬇ | 0.5551 | 33/2/**4**/1 | 151分 | 53484350 | **Pub 0.791 / Pri 0.804** ⬇ |
| **reranker query=prompt** (len512) | **0.9875** (±0.013) | 0.625 | 0.800 | **0.5645** | **39/0/1/0** | 142分 | 53486702 | **Pub 0.840 / Pri 0.861** |
| **🏆 03_04b reranker q=prompt + max_len1024** | （未測） | — | — | — | — | 224分 | 53593464 | **Pub 0.855 / Pri 0.871** 🏆 |

> **LB が val を裏付け（reranker は本物）**: query=prompt は **Public 0.840 / Private 0.861**＝同 max_len512 の TF-IDF 基準(0.829/0.851)比 **+0.011 / +0.010**。query=full は **0.791/0.804** と LB でも大幅悪化（val の逆効果が LB でも再現）。→ **reranker(query=prompt) を採用確定**。embedder と違い val↔LB が一致＝信頼できる。
> **🏆 03_04b で予測的中＝reranker(q=prompt)+max_len1024 が両 LB で新記録**: **Public 0.855 / Private 0.871**（ref 53593464, 2026-06-12）。事前予測 ~0.858 Public とほぼ一致。**旧最高 03_02 token256/len1024(no-reranker)=0.847/0.863 を Pub +0.008 / Pri +0.008 で更新**。
> **重要な機序**: reranker は **max_len512 では効かず(0.840<0.847)、max_len1024 で初めて最高(0.855)になる**。reranker が上位へ運ぶ意味的に有用な passage は、reader が 1024 token で読み切れて初めて効く＝**reranker は十分な context 長とセットで効く**。len512 だけ見て「reranker は no-reranker に負ける」と判断していたら誤り。

- **query=full は明確に悪化**: recall@5 0.825→**0.525**、rank-miss 1→4。誤答4択が cross-encoder を誤誘導し gold を押し下げた。
- **query=prompt は明確に改善（両 val で）**: 公式 MAP@3 **0.9625→0.9875（+0.025 ≈ 2SE）**・**reader-miss 2→0**（39/40正解）、g-ronimo も **0.5583→0.5645（最高）**・rank-miss 357→309。**rerank クエリを質問のみにしただけで逆効果が反転**。
- ⚠️ **proxy recall@5 は 0.825→0.80 と僅かに下がるのに MAP@3 は上昇**: proxy は語彙一致ベースで、reranker が運んだ**意味的に有用な passage を過小評価**している（reranker の真価は proxy recall に出ない）。判定は MAP@3/reader-miss を見るべき。
- gronimo は被覆律速(recall@50 0.28)でも reranker で rank-miss が減り MAP@3 微増。
- wall 142分＝提出可能。

## 仮説の検証状況
- 「reranker で recall@5↑・reader-miss↓」→ **query=prompt で支持**（reader-miss 2→0、MAP@3 +0.025）。**ただし rerank クエリ設計が決定的**（query=full は逆効果）＝「reranker を入れるか」より「何をクエリにするか」が効く、が本段の最大の学び。

## 所見（暫定・LB で最終確認）
- **reranker(query=prompt) 採用が有力**: 公式・g-ronimo の**両 val が揃って改善**（embedder では両者が食い違ったのと対照的＝信頼度高い）。**LB で確認**（PENDING）。LB も上回れば **reranker を最終構成に採用**（query=prompt, pool=50, top-5）。
- **次サイクル引き継ぎ候補**: reranker(bge-reranker-v2-m3, query=prompt)。
- 確定後 03_05 hybrid へ（base: TF-IDF + reranker(q=prompt)）。pool=30/100 の微調整は余力で。

## 関連
- [[../../knowledge/03/cycle03_6_rag_param_optimization]] — 03_04 計画（5列表の出所）
- [[03_03_embedder]] — 前段（embedder=TF-IDF 確定、base retrieval）
- `report/03_score_report.md` — Cycle 03 スコア正本
