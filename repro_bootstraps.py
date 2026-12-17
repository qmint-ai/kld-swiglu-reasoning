#!/usr/bin/env python3
"""Independent per-item McNemar and cluster-bootstrap verifier for:
  When Per-Token KL Divergence Misranks Low-Bit LLMs:
  SwiGLU Scaling and Reasoning Under Token Budgets
  (Thuat Nguyen, 2026; DOI: 10.5281/zenodo.25321243)

Recomputes directly from raw per-item outcomes in `results/per_item_outcomes.json.gz`
(102 evaluation logs, 24,818 rollouts):
  1. Exact two-sided McNemar (b, c, p) and `b - c == delta_correct` for E2 RTN3 & E3 MATH-500.
  2. GPQA-Diamond paired McNemar for R1-Distill-Llama-8B and R1-Distill-Qwen-7B.
  3. E4b 4-seed MATH-500@4K per-seed accuracy, pass@4, and B=10,000 (seed=42) cluster bootstraps.
  4. All 6 exploratory regime-shift contrasts (Run 1 & Run 2 vs. E4b, B=50,000, seed=20261217)
     with 6-contrast Holm-Bonferroni adjustment.
  5. Greedy 3K MATH-150 150-ID pooled cluster bootstraps (B=50,000, seed=20261217).
  6. HumanEval+ 164-ID pooled cluster bootstraps (B=50,000, seed=20261217).
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def exact_mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Return (b_better, c_worse, p_two_sided) where b_better = (a==0 & b==1)."""
    b_cnt = int(((a == 0) & (b == 1)).sum())
    c_cnt = int(((a == 1) & (b == 0)).sum())
    n = b_cnt + c_cnt
    if n == 0:
        return b_cnt, c_cnt, 1.0
    k = min(b_cnt, c_cnt)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))
    return b_cnt, c_cnt, p


def cluster_bootstrap_pp(
    diffs_pp: np.ndarray,
    B: int,
    seed: int,
    batch_size: int = 10_000,
) -> dict[str, object]:
    """Centered two-sided cluster bootstrap over item-level percentage-point differences."""
    n = len(diffs_pp)
    obs = float(diffs_pp.mean())
    rng = np.random.default_rng(seed)
    boot = np.empty(B, dtype=np.float64)
    for s in range(0, B, batch_size):
        e = min(s + batch_size, B)
        idx = rng.integers(0, n, size=(e - s, n))
        boot[s:e] = diffs_pp[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = float(np.mean(np.abs(boot - obs) >= abs(obs) - 1e-12))
    return {"n": n, "diff_pp": round(obs, 2), "ci95_pp": [round(float(lo), 2), round(float(hi), 2)], "p": round(p, 5)}


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def ok_vec(bundle: dict, name: str) -> np.ndarray:
    rows = sorted(bundle[name], key=lambda r: r["idx"])
    return np.array([int(r["ok"]) for r in rows], dtype=np.int64)


def seed_matrix(bundle: dict, name: str) -> tuple[list[int], np.ndarray]:
    """Return (sorted_seeds, matrix[n_seeds, n_items]) for multi-seed outcomes."""
    by_seed: dict[int, dict] = {}
    for r in bundle[name]:
        by_seed.setdefault(int(r["seed"]), {})[r["idx"]] = int(r["ok"])
    seeds = sorted(by_seed.keys())
    idxs = sorted(by_seed[seeds[0]].keys())
    mat = np.array([[by_seed[s][i] for i in idxs] for s in seeds], dtype=np.int64)
    return seeds, mat


def main() -> None:
    bundle = json.loads(gzip.decompress((RES / "per_item_outcomes.json.gz").read_bytes()))
    prov = json.loads((RES / "provenance_manifest.json").read_text())
    audits = prov["per_item_audits"]

    print("=== 1. Exact McNemar & Delta-Correct Cross-Check (E2 RTN3 & E3 MATH-500) ===")
    e2_base_m = ok_vec(bundle, "e2_pytorch_rtn3_qwen7b_math150_Base_PTQ")
    e2_base_h = ok_vec(bundle, "e2_pytorch_rtn3_qwen7b_heplus_Base_PTQ")
    for bench, base_v, prefix, key in [
        ("math150_vs_base", e2_base_m, "e2_pytorch_rtn3_qwen7b_math150_", "e2_rtn3_mcnemar"),
        ("heplus_vs_base",  e2_base_h, "e2_pytorch_rtn3_qwen7b_heplus_",  "e2_rtn3_mcnemar"),
    ]:
        for arm in ["All_VP", "Asym_VP_QKO", "Asym_VP_1015", "Asym_VP_103"]:
            v = ok_vec(bundle, prefix + arm)
            b, c, p = exact_mcnemar(base_v, v)
            delta = int(v.sum() - base_v.sum())
            assert b - c == delta, f"b-c mismatch on {bench} {arm}"
            ref = audits[key][bench][arm]
            assert (b, c) == (ref["b"], ref["c"]) and abs(p - ref["p"]) < 1e-4
            print(f"  E2 {bench:<15s} {arm:<13s} | b={b:2d}, c={c:2d}, b-c={delta:+3d} | p={p:.5f} [MATCH]")

    e3_stk = ok_vec(bundle, "e3_math500_loop_DeepSeek-R1-Distill-Qwen-7B_IQ3_S_stock")
    e3_all = ok_vec(bundle, "e3_math500_loop_DeepSeek-R1-Distill-Qwen-7B_IQ3_S_All_VP")
    e3_mlp = ok_vec(bundle, "e3_math500_loop_DeepSeek-R1-Distill-Qwen-7B_IQ3_S_MLP_VP")
    for cname, va, vb in [("MLP_vs_stock", e3_stk, e3_mlp), ("All_vs_stock", e3_stk, e3_all), ("MLP_vs_All", e3_all, e3_mlp)]:
        b, c, p = exact_mcnemar(va, vb)
        delta = int(vb.sum() - va.sum())
        assert b - c == delta
        ref = audits["e3_math500_mcnemar"][cname]
        assert (b, c) == (ref["b"], ref["c"]) and abs(p - ref["p"]) < 1e-4
        print(f"  E3 MATH-500         {cname:<13s} | b={b:2d}, c={c:2d}, b-c={delta:+3d} | p={p:.5f} [MATCH]")

    print("\n=== 2. GPQA-Diamond Paired McNemar (All-VP vs. Stock) ===")
    for tag in ["DeepSeek-R1-Distill-Llama-8B", "DeepSeek-R1-Distill-Qwen-7B"]:
        stk = ok_vec(bundle, f"gpqa_S3_{tag}_IQ3_S_stock")
        allv = ok_vec(bundle, f"gpqa_S3_{tag}_IQ3_S_All_VP")
        b, c, p = exact_mcnemar(stk, allv)
        diff_pp = (allv.mean() - stk.mean()) * 100.0
        print(f"  {tag:<29s} | {stk.mean()*100:5.2f}% -> {allv.mean()*100:5.2f}% ({diff_pp:+5.2f}pp, b={b:2d}, c={c:2d}, p={p:.4f})")

    print("\n=== 3. E4b 4-Seed MATH-500@4K Cluster Bootstraps (B=10,000, seed=42) ===")
    seeds_a, mat_all = seed_matrix(bundle, "e4b_math500_4seed_IQ3_S_All_VP")
    seeds_m, mat_mlp = seed_matrix(bundle, "e4b_math500_4seed_IQ3_S_MLP_VP")
    seeds_s, mat_stk = seed_matrix(bundle, "e4b_math500_4seed_IQ3_S_stock")
    assert seeds_a == seeds_m == seeds_s == [101, 102, 103, 104]
    for label, mat, mkey in [("All-VP", mat_all, "IQ3_S_All_VP"), ("MLP-VP", mat_mlp, "IQ3_S_MLP_VP"), ("stock", mat_stk, "IQ3_S_stock")]:
        pass4 = int((mat.sum(axis=0) > 0).sum())
        assert pass4 == audits["e4b_4seed"]["pass4_count"][mkey]
        print(f"  {label:<8s} | mean={mat.mean()*100:.2f}% | pass@4={pass4}/500 [MATCH]")
    for cname, ma, mb, mkey in [
        ("All_vs_MLP",   mat_all, mat_mlp, "All_vs_MLP_B10k_s42"),
        ("All_vs_stock", mat_all, mat_stk, "All_vs_stock_B10k_s42"),
        ("MLP_vs_stock", mat_mlp, mat_stk, "MLP_vs_stock_B10k_s42"),
    ]:
        r = cluster_bootstrap_pp((ma.mean(axis=0) - mb.mean(axis=0)) * 100.0, B=10_000, seed=42)
        ref = audits["e4b_4seed"][mkey]
        assert abs(r["diff_pp"] - ref["diff_pp"]) < 1e-6 and abs(r["p"] - ref["p"]) < 0.002
        print(f"  {cname:<14s} | diff={r['diff_pp']:+5.2f}pp, 95%CI={r['ci95_pp']}, p={r['p']:.4f} (manifest={ref['p']:.4f}) [MATCH]")

    print("\n=== 4. Exploratory Regime-Shift Bootstraps (B=50,000, seed=20261217) + 6-Contrast Holm ===")
    r1_stk = ok_vec(bundle, "preds_FULL500_DeepSeek-R1-Distill-Qwen-7B_IQ3_S_stock")
    r1_all = ok_vec(bundle, "preds_FULL500_DeepSeek-R1-Distill-Qwen-7B_IQ3_S_All_VP")
    r1_mlp = ok_vec(bundle, "preds_FULL500_DeepSeek-R1-Distill-Qwen-7B_IQ3_S_MLP_VP")
    e4_a, e4_m, e4_s = mat_all.mean(axis=0), mat_mlp.mean(axis=0), mat_stk.mean(axis=0)

    rs_items = [
        ("Run1 All-MLP",   ((e4_a - e4_m) - (r1_all - r1_mlp)) * 100.0, audits["regime_shifts_B50k_s20261217"]["run1_T4"]["All_minus_MLP"]),
        ("Run1 All-stock", ((e4_a - e4_s) - (r1_all - r1_stk)) * 100.0, audits["regime_shifts_B50k_s20261217"]["run1_T4"]["All_minus_stock"]),
        ("Run1 MLP-stock", ((e4_m - e4_s) - (r1_mlp - r1_stk)) * 100.0, audits["regime_shifts_B50k_s20261217"]["run1_T4"]["MLP_minus_stock"]),
        ("Run2 All-MLP",   ((e4_a - e4_m) - (e3_all - e3_mlp)) * 100.0, audits["regime_shifts_B50k_s20261217"]["run2_E3"]["All_minus_MLP"]),
        ("Run2 All-stock", ((e4_a - e4_s) - (e3_all - e3_stk)) * 100.0, audits["regime_shifts_B50k_s20261217"]["run2_E3"]["All_minus_stock"]),
        ("Run2 MLP-stock", ((e4_m - e4_s) - (e3_mlp - e3_stk)) * 100.0, audits["regime_shifts_B50k_s20261217"]["run2_E3"]["MLP_minus_stock"]),
    ]
    rs_res = [(name, cluster_bootstrap_pp(diff, B=50_000, seed=20261217), ref) for name, diff, ref in rs_items]
    rs_holm = holm_adjust([r["p"] for _, r, _ in rs_res])
    for (name, r, ref), ph in zip(rs_res, rs_holm):
        assert abs(r["diff_pp"] - ref["diff_pp"]) < 1e-6 and abs(r["p"] - ref["p"]) < 1e-4
        print(f"  {name:<15s} | diff={r['diff_pp']:+5.2f}pp, 95%CI={r['ci95_pp']}, p={r['p']:.5f}, p_Holm={ph:.5f} [MATCH]")

    print("\n=== 5. Greedy 3K MATH-150 150-ID Pooled Cluster Bootstraps (B=50,000, seed=20261217) ===")
    l_mlp = ok_vec(bundle, "preds_C_DeepSeek-R1-Distill-Llama-8B_IQ3_S_MLP_VP")
    l_rs  = ok_vec(bundle, "preds_C_DeepSeek-R1-Distill-Llama-8B_IQ3_S_RS_VP")
    l_all = ok_vec(bundle, "preds_C_DeepSeek-R1-Distill-Llama-8B_IQ3_S_All_VP")
    l_stk = ok_vec(bundle, "preds_C_DeepSeek-R1-Distill-Llama-8B_IQ3_S_stock")
    q_mlp = ok_vec(bundle, "preds_C_DeepSeek-R1-Distill-Qwen-7B_IQ3_S_MLP_VP")
    q_rs  = ok_vec(bundle, "preds_C_DeepSeek-R1-Distill-Qwen-7B_IQ3_S_RS_VP")
    q_all = ok_vec(bundle, "preds_C_DeepSeek-R1-Distill-Qwen-7B_IQ3_S_All_VP")
    q_stk = ok_vec(bundle, "preds_C_DeepSeek-R1-Distill-Qwen-7B_IQ3_S_stock")
    for cname, dl, dq in [
        ("MLP_vs_RS",    l_mlp - l_rs,  q_mlp - q_rs),
        ("MLP_vs_All",   l_mlp - l_all, q_mlp - q_all),
        ("MLP_vs_stock", l_mlp - l_stk, q_mlp - q_stk),
    ]:
        r = cluster_bootstrap_pp(0.5 * (dl + dq) * 100.0, B=50_000, seed=20261217)
        ref = audits["math150_cluster_150ID_B50k"][cname]
        assert abs(r["diff_pp"] - ref["diff_pp"]) < 0.02 and abs(r["p"] - ref["p"]) < 1e-4
        print(f"  {cname:<14s} | diff={r['diff_pp']:+5.2f}pp (+{int(dl.sum()+dq.sum())}/300), 95%CI={r['ci95_pp']}, p={r['p']:.5f} [MATCH]")

    print("\n=== 6. HumanEval+ 164-ID Pooled Cluster Bootstraps (B=50,000, seed=20261217) ===")
    qkvo = json.loads((RES / "v2_qk_vo_ablation.json").read_text())
    hl = qkvo["models"]["DeepSeek-R1-Distill-Llama-8B"]["humaneval_plus"]
    hq = qkvo["models"]["DeepSeek-R1-Distill-Qwen-7B"]["humaneval_plus"]
    hl_all = np.array(hl["IQ3_S_All_VP"]["plus_vec"], dtype=np.int64)
    hl_mlp = np.array(hl["IQ3_S_MLP_VP"]["plus_vec"], dtype=np.int64)
    hl_stk = np.array(hl["IQ3_S_stock"]["plus_vec"], dtype=np.int64)
    hq_all = np.array(hq["IQ3_S_All_VP"]["plus_vec"], dtype=np.int64)
    hq_mlp = np.array(hq["IQ3_S_MLP_VP"]["plus_vec"], dtype=np.int64)
    hq_stk = np.array(hq["IQ3_S_stock"]["plus_vec"], dtype=np.int64)
    for cname, dl, dq in [("All_vs_stock", hl_all - hl_stk, hq_all - hq_stk), ("All_vs_MLP", hl_all - hl_mlp, hq_all - hq_mlp)]:
        r = cluster_bootstrap_pp(0.5 * (dl + dq) * 100.0, B=50_000, seed=20261217)
        ref = prov["humaneval_plus_164ID_B50k"][cname]
        assert abs(r["diff_pp"] - ref["diff_pp"]) < 0.02 and abs(r["p"] - ref["p"]) < 1e-4
        print(f"  {cname:<14s} | diff={r['diff_pp']:+5.2f}pp, 95%CI={r['ci95_pp']}, p={r['p']:.5f} [MATCH]")

    print("\nALL PER-ITEM McNEMAR & CLUSTER BOOTSTRAP RECOMPUTATIONS MATCHED MANIFEST.")


if __name__ == "__main__":
    main()
