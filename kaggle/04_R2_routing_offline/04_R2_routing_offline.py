"""
Cycle 04 / 04_02 + 04_R2 — 希釈チェック ＆ routing 3手法 offline 比較（LOCAL・NO PUSH・NO SUBMIT）

[[knowledge/04/cycle04_2_routing_week_plan]] 04_02/04_R2。GPU 不要。R1 が出力した Qwen-long per-q と
  04_00b の m2-short per-q を **id で join** し、oracle / uniform / routing 3手法を比較する。

入力（同 cdeotte2000・id 0..1999 で整合）:
  - m2-short : data/tmp/04_00b_out/diag_cdeotte_hardval.csv
      列 id, correct, gold_reader_rank, gold_in_top5, gold_in_top50, top1_prob, margin, cls
  - Qwen-long: data/tmp/04_R1_out/qwen_long_cdeotte_hardval.csv
      列 id, qwen_correct, qwen_pred, qwen_rank, qwen_top1_prob, qwen_margin, answerable,
         gold_in_top5, gold_in_top50, p_A..p_E

指標: **MAP@3 = mean(1/rank if rank<=3 else 0)**（無次元 0〜1・大きいほど良い）。各アームの per-q rank
  （m2=gold_reader_rank, qwen=qwen_rank）から policy 別に算出。accuracy も併記。

routing policy（各問 m2-short か Qwen-long を選ぶ）:
  - all_m2 / all_qwen(uniform)            : 比較の床と天井候補
  - oracle                               : 各問 rank の良い方（routing 上限・配備不可）
  - adaptive_rag(τ)  [配備可]            : m2 margin < τ → qwen（m2 自信なしを long へ）。τ 掃引
  - self_route(θ)    [配備可]            : qwen answerable < θ → qwen-long（答えにくい問を深い文脈へ）
  - crag_gold        [配備不可・上限近似]: m2 gold_in_top5==0 → qwen（gold は test に無い→rerank-score 代理が必要）

相補性ゲート（gate-b, advisor）: 全体超えでなく「難問サブセットで Qwen が m2 と違う勝ち方をするか」。
  margin 低/高・gold_in_top5 有/無 で層別し各層の accuracy を比較。全層 m2 勝ち＝相補性ゼロ＝撤退。
Author: Claude Code (with kuru-bushi)
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# m2 per-q: 04_R2b（p_A..p_E 付き）があれば優先、無ければ 04_00b（probs 無し＝ensemble 不可）
_M2_PROBS = os.path.join(ROOT, "data/tmp/04_R2b_out/diag_cdeotte_hardval.csv")
M2_CSV = _M2_PROBS if os.path.exists(_M2_PROBS) else os.path.join(ROOT, "data/tmp/04_00b_out/diag_cdeotte_hardval.csv")
QWEN_CSV = os.path.join(ROOT, "data/tmp/04_R1_out/qwen_long_cdeotte_hardval.csv")
TAUS = [0.05, 0.089, 0.12, 0.15, 0.2, 0.35, 0.5, 0.65, 0.8]  # 低margin 領域を細かく
THETAS = [0.3, 0.5, 0.7]


def map3_from_rank(rank):
    """rank（1-based, gold の予測順位）→ MAP@3 寄与（1/rank if <=3 else 0）。"""
    r = np.asarray(rank, dtype=float)
    return np.where(r <= 3, 1.0 / r, 0.0)


def policy_map3(use_qwen_mask, m2_rank, qwen_rank):
    """use_qwen_mask=True の問は qwen rank、False は m2 rank で MAP@3。"""
    rank = np.where(use_qwen_mask, qwen_rank, m2_rank)
    return float(map3_from_rank(rank).mean())


def policy_acc(use_qwen_mask, m2_correct, qwen_correct):
    return float(np.where(use_qwen_mask, qwen_correct, m2_correct).mean())


def main():
    if not os.path.exists(QWEN_CSV):
        print(f"!! Qwen per-q がまだありません: {QWEN_CSV}\n   R1 完了後に再実行してください。", flush=True)
        return
    m2 = pd.read_csv(M2_CSV)
    qw = pd.read_csv(QWEN_CSV)
    print(f"m2 {m2.shape} / qwen {qw.shape}", flush=True)

    df = m2.merge(qw, on="id", suffixes=("_m2", "_qw"))
    n = len(df)
    print(f"joined on id: n={n}", flush=True)
    if n < min(len(m2), len(qw)) * 0.95:
        print(f"!! 警告: join 件数が想定より少ない（id 整合がズレている可能性）", flush=True)

    # ===== アラインメント検証（advisor・load-bearing） =====
    # 両アームは同一 retrieval(TF-IDF→bge-rerank) から gold_in_top5/50 を _supports で算出する。
    # id が正しく整合していれば両者は ~99-100% 一致するはず。<0.97 なら id ズレ or retrieval 非再現
    # ＝gate-b の層別判定は **無効**（m2 の margin/gold で Qwen を層別する前提が崩れる）。
    if "gold_in_top5_m2" in df and "gold_in_top5_qw" in df:
        agree5 = float((df["gold_in_top5_m2"] == df["gold_in_top5_qw"]).mean())
        agree50 = float((df["gold_in_top50_m2"] == df["gold_in_top50_qw"]).mean())
        print(f"\n[ALIGN CHECK] gold_in_top5 一致={agree5:.3f} / gold_in_top50 一致={agree50:.3f} "
              f"(期待 >~0.97)", flush=True)
        if min(agree5, agree50) < 0.97:
            print("!! ALIGNMENT INVALID: id 整合 or retrieval 再現性が崩れている。"
                  "以下の gate-b 層別判定は信頼できない（要調査）。", flush=True)
        else:
            print("   OK: id 整合・retrieval 再現性を確認。gate-b 判定は有効。", flush=True)
    else:
        print("\n[ALIGN CHECK] gold_in_top5 列が両アームに無く検証不可（要確認）", flush=True)

    m2_rank = df["gold_reader_rank"].to_numpy()
    qw_rank = df["qwen_rank"].to_numpy()
    m2_correct = df["correct"].to_numpy()
    qw_correct = df["qwen_correct"].to_numpy()
    m2_margin = df["margin"].to_numpy()
    has_answerable = "answerable" in df.columns  # v3 で削除（同 raw-prompt バグ・self_route は muddled で最弱）
    answerable = df["answerable"].to_numpy() if has_answerable else None
    # gold_in_top5 は m2 側（同一 retrieval なので qw 側と一致するはず）
    g5 = df["gold_in_top5_m2"].to_numpy() if "gold_in_top5_m2" in df else df["gold_in_top5"].to_numpy()

    false_mask = np.zeros(n, dtype=bool)
    true_mask = np.ones(n, dtype=bool)

    print("\n========== 全体比較（MAP@3 / accuracy） ==========", flush=True)
    rows = []
    rows.append(("all_m2 (現行)", policy_map3(false_mask, m2_rank, qw_rank),
                 policy_acc(false_mask, m2_correct, qw_correct), 0, "床/現行"))
    rows.append(("all_qwen (uniform)", policy_map3(true_mask, m2_rank, qw_rank),
                 policy_acc(true_mask, m2_correct, qw_correct), n, "全問 long"))
    # oracle: per-q で MAP@3 寄与の大きい方
    oracle_use_qw = map3_from_rank(qw_rank) > map3_from_rank(m2_rank)
    rows.append(("oracle (上限・配備不可)", policy_map3(oracle_use_qw, m2_rank, qw_rank),
                 policy_acc(oracle_use_qw, m2_correct, qw_correct), int(oracle_use_qw.sum()), "routing 上限"))
    # adaptive-rag: margin < tau -> qwen
    for tau in TAUS:
        mask = m2_margin < tau
        rows.append((f"adaptive_rag τ={tau} [配備可]", policy_map3(mask, m2_rank, qw_rank),
                     policy_acc(mask, m2_correct, qw_correct), int(mask.sum()), "m2低margin→qwen"))
    # self-route: answerable < theta -> qwen-long（v3 で answerable 削除時はスキップ）
    if has_answerable:
        for th in THETAS:
            mask = answerable < th
            rows.append((f"self_route θ={th} [配備可]", policy_map3(mask, m2_rank, qw_rank),
                         policy_acc(mask, m2_correct, qw_correct), int(mask.sum()), "低answerable→qwen"))
    # crag: gold not in top5 -> qwen (配備不可=gold 依存)
    mask = g5 == 0
    rows.append(("crag_gold [配備不可/上限近似]", policy_map3(mask, m2_rank, qw_rank),
                 policy_acc(mask, m2_correct, qw_correct), int(mask.sum()), "gold外→qwen"))
    # 複合信号 [配備可]: m2 低margin かつ Qwen 高信頼の問だけ qwen（genuine-win 層の分離狙い）
    if "qwen_top1_prob" in df.columns:
        qconf = df["qwen_top1_prob"].to_numpy()
        for tau, qth in [(0.12, 0.4), (0.12, 0.5), (0.2, 0.5), (0.089, 0.4)]:
            mask = (m2_margin < tau) & (qconf >= qth)
            rows.append((f"combo m2mgn<{tau}&qconf>={qth} [配備可]", policy_map3(mask, m2_rank, qw_rank),
                         policy_acc(mask, m2_correct, qw_correct), int(mask.sum()), "低m2margin&高qwen信頼→qwen"))

    print(f"{'policy':<32}{'MAP@3':>9}{'acc':>9}{'→qwen数':>9}  note", flush=True)
    base_m3 = rows[0][1]
    for name, m3, acc, nq, note in rows:
        flag = "  <== uniform/床超え" if m3 > max(base_m3, rows[1][1]) + 1e-9 else ""
        print(f"{name:<32}{m3:>9.4f}{acc:>9.4f}{nq:>9d}  {note}{flag}", flush=True)

    print("\n========== 相補性ゲート（gate-b: 層別 accuracy m2 vs qwen） ==========", flush=True)
    print("各層で qwen>m2 なら相補性あり（その難問を long に回す価値）。全層 m2 勝ち＝相補性ゼロ＝撤退。", flush=True)
    def strat(name, mask):
        if mask.sum() == 0:
            print(f"  {name:<28} n=0", flush=True); return
        a_m2 = m2_correct[mask].mean(); a_qw = qw_correct[mask].mean()
        win = "qwen WIN" if a_qw > a_m2 + 1e-9 else ("tie" if abs(a_qw - a_m2) <= 1e-9 else "m2 win")
        print(f"  {name:<28} n={int(mask.sum()):>5}  m2={a_m2:.3f}  qwen={a_qw:.3f}  -> {win}", flush=True)
    lo = np.quantile(m2_margin, 0.33)
    strat("全体", true_mask)
    strat(f"m2低margin(<= {lo:.3f})", m2_margin <= lo)
    strat("m2高margin(> 0.33q)", m2_margin > lo)
    strat("gold_in_top5=1", g5 == 1)
    strat("gold_in_top5=0(上位漏れ)", g5 == 0)
    strat("m2が誤答した問", m2_correct == 0)
    # m2 誤答のうち qwen が正答できた数（routing で救える上限）
    rescuable = int(((m2_correct == 0) & (qw_correct == 1)).sum())
    lost = int(((m2_correct == 1) & (qw_correct == 0)).sum())
    print(f"\n  m2誤答→qwen正答(救済可)= {rescuable} / m2正答→qwen誤答(失う)= {lost} "
          f"(差し引き {rescuable - lost:+d})", flush=True)
    if has_answerable:
        print(f"\n  answerable 分布: mean={answerable.mean():.3f} "
              f"std={answerable.std():.3f} [min={answerable.min():.3f} max={answerable.max():.3f}]"
              f"  ※全問同値なら Self-Route 信号は死", flush=True)
    # Qwen 自身の信頼度（method C の top1 prob）で Self-Route 風 routing（free・advisor）
    if "qwen_top1_prob" in df.columns:
        qconf = df["qwen_top1_prob"].to_numpy()
        for q in [0.4, 0.5, 0.6]:
            mask = qconf < q  # Qwen が自信ない問は…ここでは「m2 に委ねる」= NOT qwen（2アームで long=qwen なので逆向き）
            # 解釈: Qwen 低信頼→m2 に回す（high アームが自信ない問だけ low に戻す）
            use_qw = ~mask
            print(f"  qwen_conf-route q={q}: Qwen自信>={q}の問のみ qwen, 他は m2 -> "
                  f"MAP@3={policy_map3(use_qw, m2_rank, qw_rank):.4f} (→qwen {int(use_qw.sum())})", flush=True)

    # ===== 確率 ensemble（advisor・hard routing が捨てる情報を平均で捕捉） =====
    pm = [f"p_{l}_m2" for l in OPTIONS]; pq = [f"p_{l}_qw" for l in OPTIONS]
    if all(c in df.columns for c in pm) and all(c in df.columns for c in pq):
        print("\n========== 確率 ENSEMBLE（mean/加重・配備可） ==========", flush=True)
        m2p = df[pm].to_numpy(); qwp = df[pq].to_numpy()
        # gold_idx を m2 の順位から復元（m2 prob 降順の (rank-1) 番目）
        gold_idx = np.array([np.argsort(-m2p[i])[int(m2_rank[i]) - 1] for i in range(n)])

        def map3_probs(P):
            order = np.argsort(-P, axis=1)
            ranks = np.array([list(order[i]).index(gold_idx[i]) + 1 for i in range(n)])
            return float(map3_from_rank(ranks).mean())

        def acc_probs(P):
            return float((np.argmax(P, axis=1) == gold_idx).mean())

        # 健全性: 復元 gold で m2/qwen 単体 MAP@3 が policy 表と一致するはず
        chk_m2, chk_qw = map3_probs(m2p), map3_probs(qwp)
        print(f"  [sanity] gold復元で単体 m2 MAP@3={chk_m2:.4f}(≈{base_m3:.4f}) / qwen={chk_qw:.4f}"
              f"  {'OK' if abs(chk_m2-base_m3)<0.01 else '!!不一致=gold復元バグ'}", flush=True)
        se = float(np.std(map3_from_rank(np.array([list(np.argsort(-m2p[i])).index(gold_idx[i])+1
                    for i in range(n)]))) / np.sqrt(n))
        print(f"  baseline(all_m2) MAP@3={base_m3:.4f}  (≈1SE={se:.4f}, 採用bar=+2SE≈{2*se:.4f})", flush=True)
        for w in [0.5, 0.6, 0.4]:  # 主=等重み(0.5)。sweep して max は採らない（advisor）
            ens = w * m2p + (1 - w) * qwp
            m3 = map3_probs(ens); ac = acc_probs(ens); d = m3 - base_m3
            tag = "等重み" if w == 0.5 else f"m2重み{w}"
            flag = "  <== +2SE 超(submit候補)" if d >= 2 * se else ("  <== 床超(noise内)" if d > 0 else "")
            print(f"  ensemble({tag}: {w}*m2+{1-w:.1f}*qwen) MAP@3={m3:.4f} acc={ac:.4f} Δ={d:+.4f}{flag}", flush=True)
        print("  ※採用判断は等重みを主とする。Δ<+2SE は genuine null（reader 戦略へ）。", flush=True)
    else:
        print("\n[ENSEMBLE] m2 の p_A..p_E が無い（04_R2b 未完）→ ensemble スキップ。R2b 完了後に再実行。", flush=True)

    print("\n=== 判定の目安 ===", flush=True)
    print("  ・oracle が all_m2/all_qwen を明確に上回る → routing の伸びしろあり", flush=True)
    print("  ・配備可 policy(adaptive_rag/self_route) が uniform 両者を超える → 採用候補（最良を LB 確認=04_R4）", flush=True)
    print("  ・どの層でも qwen が m2 に勝てない & rescuable<=lost → 相補性ゼロ＝撤退（reader 戦略変更）", flush=True)


if __name__ == "__main__":
    main()
