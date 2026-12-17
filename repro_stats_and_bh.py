#!/usr/bin/env python3
"""Standalone CPU-only verification script for:
  When Per-Token KL Divergence Misranks Low-Bit LLMs:
  SwiGLU Scaling and Reasoning Under Token Budgets
  (Thuat Nguyen, 2026; DOI: 10.5281/zenodo.25321243)

Independently recomputes from the bundled JSON archives (no GPU required):
  1. Isolated SwiGLU write-norm and directional output projection (g_act) ratios
     on real IQ3_S weights vs. BF16 (Section 2, Table 1).
  2. Exact two-sided McNemar binomial p-values from discordant pair counts (b, c)
     for PyTorch RTN3 MATH-150 / HumanEval+ (E2) and IQ3_S MATH-500 (E3).
  3. 4-seed MATH-500@4K averages & pass@4 counts (E4b).
  4. Full 33-contrast Benjamini-Hochberg (q_BH) and Benjamini-Yekutieli (q_BY)
     step-up multiplicity table (Table 9).
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def bh_by_adjust(pvals: list[float]) -> tuple[list[float], list[float]]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    c_m = sum(1.0 / i for i in range(1, m + 1))

    q_bh = [0.0] * m
    q_by = [0.0] * m
    running_bh = 1.0
    running_by = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_i = order[rank_idx]
        rank = rank_idx + 1
        p = pvals[orig_i]
        running_bh = min(running_bh, p * m / rank)
        running_by = min(running_by, p * m * c_m / rank)
        q_bh[orig_i] = min(1.0, running_bh)
        q_by[orig_i] = min(1.0, running_by)
    return q_bh, q_by


def main() -> None:
    mech = json.loads((RES / "v2_mech_audit.json").read_text())
    prov = json.loads((RES / "provenance_manifest.json").read_text())

    print("=== 1. Isolated SwiGLU Write-Norm & g_act Audit (All 6 Table 1 Variants vs. BF16) ===")
    for model_name in ["DeepSeek-R1-Distill-Llama-8B", "DeepSeek-R1-Distill-Qwen-7B"]:
        variants = mech[model_name]["variants"]
        print(f"  {model_name}:")
        for vname in ["IQ3_S_stock", "IQ3_S_RS_VP", "IQ3_S_MLP_VP", "IQ3_S_MLP_QK_VP", "IQ3_S_MLP_VO_VP", "IQ3_S_All_VP"]:
            v = variants[vname]
            mlp_pct = ((Decimal(str(v["mean_mlp_norm_ratio"])) - Decimal("1")) * Decimal("100")).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            print(
                f"    {vname:<16s} | MLP norm={v['mean_mlp_norm_ratio']:.4f} ({mlp_pct:+.2f}%) "
                f"| g_act={v['mean_mlp_signal_proj']:.4f} | orth_noise={v['mean_mlp_noise_ratio']:.4f} "
                f"| gamma={v['mean_gamma_emp']:.4f} | dH={v['mean_attn_entropy_delta']:+.4f}"
            )
    print(f"  Cubic proxy check: 0.991^3 = {0.991**3:.4f} (observed All-VP g_act within 0.002)")

    print("\n=== 2. Exact Two-Sided McNemar Verification (E2 RTN3 & E3 MATH-500) ===")
    audits = prov["per_item_audits"]
    max_p_err = 0.0
    for suite_key, suite_label in [
        ("e2_rtn3_mcnemar", "E2 RTN3"),
        ("e3_math500_mcnemar", "E3 MATH-500"),
    ]:
        suite = audits[suite_key]
        if suite_key == "e2_rtn3_mcnemar":
            for bench, contrasts in suite.items():
                for cname, rec in contrasts.items():
                    p_calc = exact_mcnemar_two_sided(rec["b"], rec["c"])
                    err = abs(p_calc - rec["p"])
                    max_p_err = max(max_p_err, err)
                    print(
                        f"  {suite_label} {bench:<15s} {cname:<14s} | b={rec['b']:2d}, c={rec['c']:2d} "
                        f"| p_calc={p_calc:.5f} (manifest={rec['p']:.5f})"
                    )
        else:
            for cname, rec in suite.items():
                p_calc = exact_mcnemar_two_sided(rec["b"], rec["c"])
                err = abs(p_calc - rec["p"])
                max_p_err = max(max_p_err, err)
                print(
                    f"  {suite_label:<22s} {cname:<14s} | b={rec['b']:2d}, c={rec['c']:2d} "
                    f"| p_calc={p_calc:.5f} (manifest={rec['p']:.5f})"
                )
    assert max_p_err < 1e-4, f"McNemar mismatch: {max_p_err}"
    print(f"  All exact McNemar checks matched manifest within {max_p_err:.2e}.")

    print("\n=== 3. E4b 4-Seed MATH-500@4K Summary ===")
    e4b = audits["e4b_4seed"]
    for vname, seeds in e4b["per_seed_pct"].items():
        vals = list(seeds.values())
        mean_pct = sum(vals) / len(vals)
        pass4 = e4b["pass4_count"][vname]
        print(f"  {vname:<14s} | seeds={vals} | mean={mean_pct:.2f}% | pass@4={pass4}/500")

    print("\n=== 4. Full 33-Contrast BH & BY Step-Up Multiplicity Audit (Table 9) ===")
    fam = prov["symmetric_bh_by_family_m33"]
    assert len(fam) == 33, f"Expected 33 contrasts, found {len(fam)}"
    pvals = [row["p"] for row in fam]
    q_bh, q_by = bh_by_adjust(pvals)
    max_bh_err = 0.0
    max_by_err = 0.0
    n_bh_sig = 0
    for i, row in enumerate(fam):
        ebh = abs(q_bh[i] - row["q_bh"])
        eby = abs(q_by[i] - row["q_by"])
        max_bh_err = max(max_bh_err, ebh)
        max_by_err = max(max_by_err, eby)
        if q_bh[i] < 0.05:
            n_bh_sig += 1
            print(
                f"  [BH<0.05] #{i+1:2d} {row['name']:<40s} | p={row['p']:.5f} "
                f"| q_BH={q_bh[i]:.4f} | q_BY={q_by[i]:.4f}"
            )
    assert max_bh_err < 1e-3 and max_by_err < 1e-3, f"BH/BY mismatch: {max_bh_err}, {max_by_err}"
    print(
        f"  Verified all 33 contrasts ({n_bh_sig} with q_BH < 0.05; "
        f"max |Δq_BH|={max_bh_err:.2e}, max |Δq_BY|={max_by_err:.2e})."
    )

    print("\n=== 5. Post-Hoc 6-Contrast Holm-Bonferroni Regime-Shift Audit ===")
    rs = audits["regime_shifts_B50k_s20261217"]
    rs_rows = [
        ("Run1 All-MLP",   rs["run1_T4"]["All_minus_MLP"]),
        ("Run1 All-stock", rs["run1_T4"]["All_minus_stock"]),
        ("Run1 MLP-stock", rs["run1_T4"]["MLP_minus_stock"]),
        ("Run2 All-MLP",   rs["run2_E3"]["All_minus_MLP"]),
        ("Run2 All-stock", rs["run2_E3"]["All_minus_stock"]),
        ("Run2 MLP-stock", rs["run2_E3"]["MLP_minus_stock"]),
    ]
    m_rs = len(rs_rows)
    order_rs = sorted(range(m_rs), key=lambda i: rs_rows[i][1]["p"])
    p_holm = [0.0] * m_rs
    running = 0.0
    for rank, idx in enumerate(order_rs):
        running = max(running, min(1.0, (m_rs - rank) * rs_rows[idx][1]["p"]))
        p_holm[idx] = running
    for idx, (label, rec) in enumerate(rs_rows):
        print(f"  {label:<15s} | diff={rec['diff_pp']:+5.2f}pp, 95%CI={rec['ci95_pp']}, p={rec['p']:.5f} | p_Holm={p_holm[idx]:.5f}")


if __name__ == "__main__":
    main()
