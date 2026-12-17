# When Per-Token KL Divergence Misranks Low-Bit LLMs: SwiGLU Scaling and Reasoning Under Token Budgets

Official reproducibility archive, Algorithm 1 offline VP patcher, per-item evaluation outcomes, cluster-bootstrap & multiplicity verifiers, and publication figure generator for:

> **Thuat Nguyen (2026).** *When Per-Token KL Divergence Misranks Low-Bit LLMs: SwiGLU Scaling and Reasoning Under Token Budgets.*  
> Zenodo Preprint v1 DOI: [`10.5281/zenodo.25321243`](https://doi.org/10.5281/zenodo.25321243) (Concept DOI: [`10.5281/zenodo.25321242`](https://doi.org/10.5281/zenodo.25321242))

---

## 1. Quick CPU-Only Verification

Install lightweight Python dependencies:

```bash
pip install -r requirements.txt
```

1. **Summary & Multiplicity Audit (Python standard library only):** verifies all 6 Table 1 isolated SwiGLU hook variants (`g_act`, MLP write norm, orthogonal noise, `gamma_emp`, `ΔH`), exact McNemar $p$-values (E2/E3), 4-seed E4b averages, all 33 Benjamini–Hochberg (`q_BH`) & Benjamini–Yekutieli (`q_BY`) contrasts (Table 9), and the 6-contrast Holm–Bonferroni regime-shift audit:

```bash
python3 repro_stats_and_bh.py
```

2. **Full Per-Item McNemar & Cluster-Bootstrap Recomputation (`numpy`):** independently recomputes every E2/E3/GPQA McNemar `(b, c, p)` (`b - c == delta_correct`), all E4b `B=10,000` (`seed=42`) bootstraps, all 6 regime-shift `B=50,000` (`seed=20261217`) bootstraps + Holm adjustments, all 3 MATH-150 `150-ID` pooled cluster bootstraps, and both HumanEval+ `164-ID` pooled cluster bootstraps directly from the bundled per-item outcomes (`results/per_item_outcomes.json.gz` — 102 logs, 24,818 rollouts + `results/v2_qk_vo_ablation.json`):

```bash
python3 repro_bootstraps.py
```

3. **Algorithm 1 Offline VP Patcher & Group-128 RTN3 SwiGLU Demo (`numpy`):**

```bash
python3 scripts/patch_gguf_vp.py --self-test
python3 scripts/rtn3_vp_demo.py
```

*(To patch a real GGUF checkpoint against its BF16 reference with zero extra bits, install `gguf` or pass `--ggml-bin-dir` pointing to a `llama.cpp` build containing `libggml-base`, then run `python3 scripts/patch_gguf_vp.py --bf16 ... --stock ... --out ... --codec IQ3_S --profile All-VP`.)*

4. **Regenerate all 7 publication figures (PDF + PNG) directly from `results/` into `figures/`:**

```bash
python3 scripts/generate_figures.py
```

*(Figure filename mapping: `fig1_kld_reasoning_inversion` = Fig. 1, `fig2_mech_audit_and_dual_pareto` = Fig. 2, `fig3_qwen4_causal_and_fair_aime` = Fig. 3, `fig2_moe_rank_and_specialization` = Fig. 4, `fig4_realquant_fullbench_and_aime` = Fig. 5, `fig5_generalization_q3ks_qwen3_sweep` = Fig. 6, `fig6_p1_pytorch_regime_bf16` = Fig. 7.)*

---

## 2. Repository Layout

- `repro_stats_and_bh.py` — Standalone Table 1, E2/E3 McNemar, Table 9 (33-contrast BH/BY), and 6-contrast Holm verifier (stdlib only)
- `repro_bootstraps.py` — Full per-item McNemar & cluster-bootstrap recomputer (`B=10,000` & `B=50,000`) directly from per-item outcomes
- `scripts/patch_gguf_vp.py` — Algorithm 1 offline, calibration-free per-superblock FP16 scale patcher for `IQ3_S`, `IQ3_XXS`, and `Q3_K` (`All-VP`, `MLP-VP`, `MLP+QK-VP`, `MLP+VO-VP`, `RS-VP`, `Asym-VP`)
- `scripts/rtn3_vp_demo.py` — Standalone group-128 3-bit RTN + SwiGLU near-cubic scaling demonstration
- `scripts/generate_figures.py` — Regenerates Figures 1–7 from `results/` (`numpy`, `matplotlib`)
- `results/` — Verified experimental JSON archives across all four model families (`Qwen4-35B-A3B` MoE, `DeepSeek-R1-Distill-Llama-8B`, `DeepSeek-R1-Distill-Qwen-7B`, `Qwen3-8B`), three 3-bit quantizers (`IQ3_S`, `Q3_K_S`, PyTorch group-128 RTN), `moe_baselines_and_table3.json`, `provenance_manifest.json`, and compact per-item outcomes (`per_item_outcomes.json.gz`, 102 evaluation logs / 24,818 rollouts, stripped of raw prose text to keep the repository lightweight).
- `paper/Nguyen2026_PerToken_KLD_SwiGLU_Scaling_Reasoning.pdf` — Exact byte-identical Zenodo v1 archival PDF (`MD5: 57d52f0e4e3f6fb5e566d9ef0d5a184c`)
- `requirements.txt`, `CITATION.cff`, `LICENSE` — Dependencies, CFF 1.2.0 metadata, and MIT license

---

## 3. Citation

```bibtex
@misc{nguyen2026kldswiglu,
  title     = {When Per-Token {KL} Divergence Misranks Low-Bit {LLMs}: {SwiGLU} Scaling and Reasoning Under Token Budgets},
  author    = {Nguyen, Thuat},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25321243},
  url       = {https://doi.org/10.5281/zenodo.25321243}
}
```
