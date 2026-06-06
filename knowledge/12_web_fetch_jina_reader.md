# 12. Web 記事の取得 — JS レンダリングが要るページは r.jina.ai を使う

## 概要

- JS 描画 + Bot/ログインガードのページ（Kaggle Discussion / Writeup 等）でも `r.jina.ai` Reader 経由で**本文 Markdown（表含む）を取得できる**
- ログインも playwright も不要 — 第一手段にする（素の `WebFetch` / `curl` はタイトルしか返らず失敗する）
- 公開ページのレンダリング補助に限る（認証必須の真にプライベートなページには使わない）
- 取得後は必ず中身を検証する（`Title:` だけで本文が空のことがある）

## 結論（先に）

Kaggle の Discussion / Writeup ページ（例: 上位解法 writeup）は **JS 描画 + ログイン/Bot ガード**のため、素の `WebFetch` / `curl` では本文が取れない（ページタイトルしか返らない）。
**`r.jina.ai` の Reader プロキシ経由なら、ログインも playwright も不要で本文 Markdown が丸ごと取れる**。これを第一手段にする。

```bash
curl -sL --max-time 40 \
  "https://r.jina.ai/https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/days-7th-place-solution" \
  -o /tmp/page.txt
```

- 形式: `https://r.jina.ai/<取得したい完全 URL（https:// 込み）>`
- 返り: `Title:` / `URL Source:` / `Markdown Content:` の構造化テキスト。表（ensemble 重み表など）も Markdown table で取れる
- 画像は `![...](...)` のリンクとして残る（本文は取れるが画像自体は別途 DL）

> 実績: 2026-05-30、days 7th place writeup の全文（retrieval 4 ソース / DeBERTa 4 構成 / LLM 単独 LB 表 / cascade の max prob 閾値 / 最終 ensemble 重み表）を本手段で取得。`WebFetch`・素の `curl` はいずれもタイトルのみで失敗していた。

## なぜ素の取得は失敗するか

| 手段 | Kaggle writeup での挙動 |
|---|---|
| `WebFetch` ツール | ページの JS シェルしか見えず「タイトルだけ」を返す。本文は JS 描画後にしか存在しないため空 |
| 素の `curl` / `wget` | 同上 + Bot/ログインガードで HTML が 5-6KB の殻のみ |
| playwright でログイン取得 | 可能だが重い・Kaggle 認証情報が要る・壊れやすい。**まず r.jina.ai を試してから**最後の手段にする |
| **`r.jina.ai` Reader** | JS をサーバ側で描画してから Markdown 化して返す → **本文が取れる**（推奨） |

## 使い方の注意

- **タイムアウトは長め**に（`--max-time 40` 程度）。Reader 側で描画するぶん素の取得より遅い
- レート制限/混雑で空が返ることがある → 数秒おいて再試行。安定させたい・高頻度なら jina の API キー利用も可（現状の単発調査では不要）
- 取得後は必ず中身を検証する（`Title:` だけで本文が無いケースもある）:
  ```bash
  test -s /tmp/page.txt && wc -c /tmp/page.txt
  grep -ciE 'stage|ensemble|deberta|recall' /tmp/page.txt   # 期待語が入っているか
  ```
- 一次情報として保存する場合は `data/tmp/` に置く（gitignore 済）。docs に転記するときは出典 URL を必ず併記

## 適用範囲

- Kaggle Discussion / Writeup / Notebook 解説ページ（JS 描画が主因のもの）
- 一般の SPA / JS 重め記事ブログ
- **私的 / 認証必須の真にプライベートなページには使わない**（公開ページのレンダリング補助に限る）

## 関連

- `knowledge/10_kaggle_auth.md` — Kaggle CLI 認証（データ/提出系。記事本文取得とは別系統）
- `knowledge/search/01_rag_top_solutions_survey.md` — 以前は WebFetch 失敗で二次出典依存だった上位解法サーベイ。本手段で一次 writeup を再取得・補正できる
- `CLAUDE.md §6` — HF/モデル重みの DL 高速化（こちらは `prefetch_hf_model.py`。Web 記事取得とは別物）
