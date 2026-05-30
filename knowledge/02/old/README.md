# knowledge/02/old/ — 旧 Cycle 02 計画（参照のみ・採用しない前提を含む）

2026-05-30、days 7th place 記事を `r.jina.ai` 経由で全文再取得した結果、これらの文書が前提にしていた
**「コーパスを cirrussearch に切替える」という方針が記事の事実と食い違う**ことが判明した
（記事の実コーパスは **Wikipedia-20230801 (bwandowando)**。cirrussearch は記事に一切登場しない）。

そのため Cycle 02 は以下の 3 案に再編し、本フォルダの旧文書は **歴史的参照** に降格した。

| 現行 3 案 | ファイル |
|---|---|
| 案① 記事忠実レプリカ（全 11 モデル） | `../cycle02_5_days_faithful_replica.md` |
| 案② Cycle 01 の 3 DeBERTa で days 構成 ensemble | `../cycle02_6_cycle01_models_days_ensemble.md` |
| 案③ 記事 RAG の改善 | `../cycle02_7_rag_improved.md` |

## ここにある旧文書

- `cycle02_4_model_plan.md` — 旧 Cycle 02 全体方針（A+B+C+F、cirrussearch 前提）。RAG パイプラインの教材的解説は今も有用だが、コーパス/embedder 採用は案③が上書き
- `dataset_improvements.md` — cirrussearch dump 切替の詳細（**前提が誤り**。記事に cirrussearch は無い）
- `wikipedia_retrieval_plan.md` — 旧 retrieval 設計（cirrussearch + bge-base + FAISS 前提）。設計の比較表は参考になるが採用層は案③で再決定

> 旧文書内の `[[...]]` リンクや相対パスは移動により切れている場合がある。現行は上表の 3 案を参照。
