# When Per-Token KL Divergence Misranks Low-Bit LLMs

Official reproducibility archive, Algorithm 1 offline VP patcher, compact per-item outcomes (`24,818` rollouts), cluster-bootstrap & multiplicity verifiers, and figure generator for:

> **Thuat Nguyen (2026).** *When Per-Token KL Divergence Misranks Low-Bit LLMs: SwiGLU Scaling and Reasoning Under Token Budgets.*  
> **Preprint (Zenodo v1 DOI):** [`10.5281/zenodo.25321243`](https://doi.org/10.5281/zenodo.25321243) (Concept DOI: [`10.5281/zenodo.25321242`](https://doi.org/10.5281/zenodo.25321242)) · **PDF:** [`paper/`](paper/Nguyen2026_PerToken_KLD_SwiGLU_Scaling_Reasoning.pdf)

### Key Findings
- **Near-Cubic SwiGLU Write-Norm Scaling:** Multiplicative scale bloat across `gate`/`up`/`down` inflates isolated MLP write norms by `+7.18–8.08%` (`g_act = 1.063–1.064`). Zero-extra-bit, calibration-free per-superblock Variance Preservation (**Algorithm 1**, `All-VP`) restores `g_act = 0.974–0.975` (`≈ cos³θ`) with zero runtime patches.
- **Decoding-Regime Alignment:** Under standard 4-seed stochastic decoding (`T=0.6`, 4K), lowest-KLD `All-VP` wins `4/4` seeds (`60.60%` vs `58.60%` `MLP-VP`, `p = 0.0091`, `q_BH = 0.0429`), and leads `GPQA` (`+9.09 pp`, `p = 0.0051`) and `HumanEval+` (`+4.88 pp`). Tight-budget greedy 3K evaluation can invert apparent rankings without surviving multiplicity control.
- **Transparent Multiplicity Audit:** Across all `m = 33` expanded contrasts (`7` survive BH-FDR at `q < 0.05`, `1` survives BY), plus `6` post-hoc Holm regime-shift contrasts and all `9` retrospective minimum-Wiki-KLD selection groups.

---

## Quickstart (CPU-Only, ~10 s)

```bash
pip install -r requirements.txt

# 1. Verify Table 1 (all 6 variants), E2/E3 McNemar, 33-contrast BH/BY (Table 9), & 6-contrast Holm (stdlib only)
python3 repro_stats_and_bh.py

# 2. Recompute all McNemar pairs & cluster bootstraps (B=10K/50K) directly from per-item outcomes
python3 repro_bootstraps.py

# 3. Self-test Algorithm 1 GGUF VP patcher (IQ3_S / IQ3_XXS / Q3_K) & group-128 RTN3 SwiGLU demo
python3 scripts/patch_gguf_vp.py --self-test
python3 scripts/rtn3_vp_demo.py

# 4. Regenerate all 7 publication figures (PDF + PNG) into figures/
python3 scripts/generate_figures.py
```

To patch a real GGUF checkpoint against its BF16 reference (`0` extra bits), install `gguf` or pass `--ggml-bin-dir` (directory containing `libggml-base`):
```bash
python3 scripts/patch_gguf_vp.py --bf16 model-BF16.gguf --stock model-IQ3_S.gguf --out model-All_VP.gguf --codec IQ3_S --profile All-VP
```

---

## Repository Layout

| Path | Description |
|---|---|
| `repro_stats_and_bh.py` | Stdlib-only verifier for Table 1, E2/E3 McNemar, Table 9 (`m=33` BH/BY), and 6-contrast Holm |
| `repro_bootstraps.py` | Full per-item McNemar & cluster-bootstrap recomputer (`B=10,000` & `B=50,000`) |
| `scripts/patch_gguf_vp.py` | Algorithm 1 offline FP16 superblock scale patcher (`IQ3_S`, `IQ3_XXS`, `Q3_K`; 6 profiles) |
| `scripts/rtn3_vp_demo.py` | Standalone CPU-only group-128 3-bit RTN + SwiGLU near-cubic scaling demo |
| `scripts/generate_figures.py` | Regenerates Figures 1–7 byte-identically from `results/` *(see mapping below)* |
| `results/` | Verified JSON archives across 4 model families (`Qwen4-35B-A3B`, `R1-Distill-Llama-8B`, `R1-Distill-Qwen-7B`, `Qwen3-8B`), `moe_baselines_and_table3.json`, `provenance_manifest.json`, and `per_item_outcomes.json.gz` (**102** logs / **24,818** rollouts, prose-stripped) |
| `paper/` | Exact byte-identical Zenodo v1 archival PDF (`MD5: 57d52f0e4e3f6fb5e566d9ef0d5a184c`) |

*Figure filename mapping:* `fig1_kld_reasoning_inversion` (Fig. 1), `fig2_mech_audit_and_dual_pareto` (Fig. 2), `fig3_qwen4_causal_and_fair_aime` (Fig. 3), `fig2_moe_rank_and_specialization` (Fig. 4), `fig4_realquant_fullbench_and_aime` (Fig. 5), `fig5_generalization_q3ks_qwen3_sweep` (Fig. 6), `fig6_p1_pytorch_regime_bf16` (Fig. 7).

---

## Citation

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
