#!/usr/bin/env python3
"""Generate all 7 print-scale vector PDF + PNG figures for When Per-Token KL Divergence Misranks Low-Bit LLMs.

Target print width: 6.81 in (A4 with 0.73 in margins, width=\\textwidth).
Canvases are sized at 8.8-9.5 in with >= 9.6-10.5 pt fonts so every rendered
text element in the paper PDF is >= 7.0 pt with zero label collisions.
"""

from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "font.size": 10.2,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.6,
    "ytick.labelsize": 9.6,
    "legend.fontsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444B54",
    "axes.linewidth": 0.9,
    "grid.color": "#D8DEE6",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.75,
    "figure.dpi": 180,
    "savefig.dpi": 240,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#1F4E79"
C_TEAL = "#0F8B6D"
C_AMBER = "#D98A16"
C_RED = "#C83E3B"
C_SLATE = "#6C7A89"
C_PURPLE = "#6A51A3"
C_BLUE = "#2E75B6"
C_CYAN = "#0E7490"
C_PINK = "#B83280"


def fmt1(x: float) -> str:
    return str(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def load_all() -> dict:
    return {
        "testA": json.loads((RES / "testA_qwen4_causal.json").read_text()),
        "aime": json.loads((RES / "aime_fair_avg4.json").read_text()),
        "testB_L": json.loads((RES / "testB_DeepSeek-R1-Distill-Llama-8B.json").read_text()),
        "testB_Q": json.loads((RES / "testB_DeepSeek-R1-Distill-Qwen-7B.json").read_text()),
        "testC_L": json.loads((RES / "testC_realquant_DeepSeek-R1-Distill-Llama-8B.json").read_text()),
        "testC_Q": json.loads((RES / "testC_realquant_DeepSeek-R1-Distill-Qwen-7B.json").read_text()),
        "mech": json.loads((RES / "v2_mech_audit.json").read_text()),
        "qkvo": json.loads((RES / "v2_qk_vo_ablation.json").read_text()),
        "rc_gu": json.loads((RES / "v2_stage2_qwen4_rowcoupled.json").read_text()),
        "urc": json.loads((RES / "v2_ultra_rowcoupled.json").read_text()),
        "s3": json.loads((RES / "v2_stage3_dense_full.json").read_text()),
        "q3ks": json.loads((RES / "v2_stage4a_q3ks.json").read_text()),
        "qwen3": json.loads((RES / "v2_stage4b_qwen3_8b.json").read_text()),
        "sweep": json.loads((RES / "v2_stage5_gamma_sweep.json").read_text()),
        "dense_aime": json.loads((RES / "v2_stage6_bonus_aime_qwen7b.json").read_text()),
        "p1": json.loads((RES / "v3_p1_results.json").read_text()),
        "full40": json.loads((RES / "h8_full40_results.json").read_text()),
        "bf16_pilot": json.loads((RES / "bf16_oproj_pilot.json").read_text()),
        "bf16_kill": json.loads((RES / "bf16_killtest.json").read_text()),
        "moe_diag": json.loads((RES / "moe_hessian_routing_diagnostics.json").read_text()),
        "moe_base": json.loads((RES / "moe_baselines_and_table3.json").read_text()),
    }


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print(f"Saved {OUT / name}.pdf & .png")


def make_fig1(data: dict) -> None:
    """Fig 1: KLD vs. Reasoning across 3 model families (iso-sweep Panel A; clean label offsets)."""
    tA = data["testA"]
    aime = data["aime"]
    urc = data["urc"]
    rc_gu = data["rc_gu"]
    tCL = data["testC_L"]["variants"]
    tCQ = data["testC_Q"]["variants"]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.7))
    fig.subplots_adjust(wspace=0.36)

    def macro5(pr, fa_avg4):
        return (
            pr["math500"]["acc_pct"]
            + pr["mmlu_pro_250"]["acc_pct"]
            + pr["gpqa_diamond"]["acc_pct"]
            + pr["humaneval_plus"]["plus_pct"]
            + fa_avg4
        ) / 5.0

    # --- Panel A: Qwen4-35B-A3B (6 Original-Sweep solid markers + 1 Paired-Sweep open marker) ---
    ax = axes[0]
    e4a = data["p1"]["E4a"]["qwen4_fair_aime_logged"]
    h7b = data["moe_base"]["qwen4_prestige_baselines"]["H7_Mac24"]
    h7u = data["moe_base"]["qwen4_prestige_baselines"]["H7_Mac24_Ultra"]
    # Explicit data-coord xytext + horizontal alignment so ZERO labels touch y-axis or neighbors
    orig_pts = [
        ("H7-Mac24", h7b["wiki_kld"], (h7b["math500_pct"] + h7b["mmlu_pro_250_pct"] + h7b["gpqa_198_pct"] + h7b["humaneval_plus_pct"] + aime["H7_Mac24"]["combined"]["avg4_pct"]) / 5.0, C_BLUE, "o", (0.1145, 76.05), "left"),
        ("RowCpl-GU", rc_gu["prestige"]["kld"]["ple_iq4_nl"]["wiki"]["kld"],
         macro5(rc_gu["prestige"]["prestige"], rc_gu["fair_aime"]["combined"]["avg4_pct"]), C_SLATE, "^", (0.1145, 74.55), "left"),
        ("Ultra-RowCpl", urc["prestige"]["kld"]["ple_iq4_nl"]["wiki"]["kld"],
         macro5(urc["prestige"]["prestige"], urc["fair_aime"]["combined"]["avg4_pct"]), C_CYAN, "P", (0.1112, 75.88), "left"),
        ("GateUp", tA["H8_Mac24_IQ3S_GateUp"]["kld"]["ple_iq4_nl"]["wiki"]["kld"],
         macro5(tA["H8_Mac24_IQ3S_GateUp"]["prestige"], aime["H8_IQ3S_GateUp"]["combined"]["avg4_pct"]), C_AMBER, "s", (0.1095, 75.20), "left"),
        ("DeFudged", tA["H8_Ultra_DeFudged"]["kld"]["ple_iq4_nl"]["wiki"]["kld"],
         macro5(tA["H8_Ultra_DeFudged"]["prestige"], aime["H8_Ultra_DeFudged"]["combined"]["avg4_pct"]), C_RED, "D", (0.1094, 73.68), "center"),
        ("PureDeFudge", tA["H8_Ultra_PureDeFudge"]["kld"]["ple_iq4_nl"]["wiki"]["kld"],
         macro5(tA["H8_Ultra_PureDeFudge"]["prestige"], aime["H8_Ultra_PureDeFudge"]["combined"]["avg4_pct"]), C_TEAL, "*", (0.1145, 77.15), "left"),
    ]
    # Fit dashed trend strictly on the 6 iso-sweep original-AIME points
    xs_o = [p[1] for p in orig_pts]
    ys_o = [p[2] for p in orig_pts]
    z = np.polyfit(xs_o, ys_o, 1)
    xl = np.linspace(min(xs_o) - 0.0003, max(xs_o) + 0.0003, 50)
    ax.plot(xl, np.polyval(z, xl), "--", color="#94A3B8", lw=1.0, zorder=1)

    for lbl, x, y, col, mk, xy_txt, ha_v in orig_pts:
        sz = 140 if mk == "*" else 56
        ax.scatter([x], [y], s=sz, color=col, marker=mk, edgecolor="white", linewidth=0.8, zorder=4)
        ax.annotate(
            f"{lbl}\n({y:.2f}%)", xy=(x, y), xytext=xy_txt, textcoords="data",
            ha=ha_v, va="center",
            fontsize=8.6, fontweight="bold" if mk in ("*", "D") else "normal",
            color=col if mk in ("*", "D") else "#2C3E50",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.65, shrinkA=2, shrinkB=5),
        )
    # Plot Ultra* (paired AIME only) as open marker so sweep separation is unmistakable
    h7u_m5 = (h7u["math500_pct"] + h7u["mmlu_pro_250_pct"] + h7u["gpqa_198_pct"] + h7u["humaneval_plus_pct"] + e4a["H7_Mac24_Ultra"]["combined"]["avg4_pct"]) / 5.0
    ax.scatter([h7u["wiki_kld"]], [h7u_m5], s=60, facecolor="white", edgecolor=C_PINK, marker="v", linewidth=1.6, zorder=5)
    ax.annotate(f"Ultra*\n({h7u_m5:.2f}%)", xy=(h7u["wiki_kld"], h7u_m5), xytext=(0.1135, 73.76), textcoords="data",
                ha="center", va="center", fontsize=8.6, color=C_PINK, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=C_PINK, lw=0.7, shrinkA=2, shrinkB=5))

    ax.invert_xaxis()
    ax.set_xlim(0.1149, 0.1074)
    ax.set_ylim(72.65, 78.1)
    ax.set_xlabel("Wiki KLD (Lower →)")
    ax.set_ylabel("5-Bench Fair Avg (%)")
    ax.set_title("A. Qwen4-35B MoE")
    ax.grid(True, linestyle="--")
    ax.text(0.03, 0.03, "*Paired AIME: Ultra 74.14%,\nDeFudged 74.73%, Pure 76.70%",
            transform=ax.transAxes, fontsize=8.3, color="#334155",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#CBD5E1", alpha=0.9))

    def plot_dense(ax, variants, qkvo_m, bf16_acc, title, ylim, offsets_map, bf_pos):
        all_v = dict(variants)
        all_v.update(qkvo_m["qk_vo_math150"])
        order = [
            ("IQ3_S_All_VP", "All-VP", C_PURPLE, "D"),
            ("IQ3_S_MLP_QK_VP", "MLP+QK", C_CYAN, "^"),
            ("IQ3_S_MLP_VO_VP", "MLP+VO", C_PINK, "v"),
            ("IQ3_S_stock", "Stock", C_SLATE, "o"),
            ("IQ3_S_RS_VP", "RS-VP", C_RED, "X"),
            ("IQ3_S_MLP_VP", "MLP-VP", C_TEAL, "*"),
        ]
        xs_d = []
        for vk, lbl, col, mk in order:
            x = all_v[vk]["kld"]["wiki"]["kld"]
            y = all_v[vk]["math150"]["acc_pct"]
            xs_d.append(x)
            sz = 155 if mk == "*" else 56
            ax.scatter([x], [y], s=sz, color=col, marker=mk, edgecolor="white", linewidth=0.8, zorder=4)
            offs = offsets_map[vk]
            ax.annotate(
                f"{lbl} ({y:.1f}%)", xy=(x, y), xytext=offs, textcoords="offset points",
                fontsize=9.2, fontweight="bold" if mk in ("*", "X", "D") else "normal",
                color=col if mk in ("*", "X", "D", "^") else "#2C3E50",
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6) if abs(offs[0]) > 14 or abs(offs[1]) > 12 else None,
            )
        mlp1_keys = ["IQ3_S_All_VP", "IQ3_S_MLP_QK_VP", "IQ3_S_MLP_VO_VP", "IQ3_S_MLP_VP"]
        xm = [all_v[k]["kld"]["wiki"]["kld"] for k in mlp1_keys]
        ym = [all_v[k]["math150"]["acc_pct"] for k in mlp1_keys]
        z = np.polyfit(xm, ym, 1)
        xl = np.linspace(min(xm) - 0.001, max(xm) + 0.001, 50)
        ax.plot(xl, np.polyval(z, xl), "--", color=C_TEAL, lw=1.1, alpha=0.75, zorder=2)

        ax.axhline(bf16_acc, color=C_NAVY, linestyle=":", lw=1.2, zorder=2)
        ax.text(bf_pos[0], bf_pos[1], f"BF16 ({bf16_acc:.1f}%)", fontsize=9.2, fontweight="bold", color=C_NAVY, ha=bf_pos[2])
        ax.invert_xaxis()
        pad = (max(xs_d) - min(xs_d)) * 0.28
        ax.set_xlim(max(xs_d) + pad, min(xs_d) - pad)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Wiki KLD (Lower →)")
        ax.set_ylabel("MATH-150 (%)")
        ax.set_title(title)
        ax.grid(True, linestyle="--")

    plot_dense(
        axes[1], tCL, data["qkvo"]["models"]["DeepSeek-R1-Distill-Llama-8B"],
        data["testB_L"]["math150"]["baseline_1.000"]["acc_pct"],
        "B. Llama-8B (Greedy 3K)", (43.8, 57.5),
        {
            "IQ3_S_All_VP": (-66, -26),
            "IQ3_S_MLP_QK_VP": (-6, 18),
            "IQ3_S_MLP_VO_VP": (-72, -16),
            "IQ3_S_stock": (10, 18),
            "IQ3_S_RS_VP": (-22, -18),
            "IQ3_S_MLP_VP": (8, -4),
        },
        (0.206, 55.1, "left"),
    )

    plot_dense(
        axes[2], tCQ, data["qkvo"]["models"]["DeepSeek-R1-Distill-Qwen-7B"],
        data["testB_Q"]["math150"]["baseline_1.000"]["acc_pct"],
        "C. Qwen-7B (Greedy 3K)", (50.0, 62.6),
        {
            "IQ3_S_All_VP": (-20, 26),
            "IQ3_S_MLP_QK_VP": (-8, 6),
            "IQ3_S_MLP_VO_VP": (12, -10),
            "IQ3_S_stock": (-58, 14),
            "IQ3_S_RS_VP": (-28, -22),
            "IQ3_S_MLP_VP": (-16, 12),
        },
        (0.105, 61.3, "right"),
    )

    save(fig, "fig1_kld_reasoning_inversion")


def make_fig2(data: dict) -> None:
    """Fig 2: BF16 Drift (both L0..8 & L0..9), Real-Quant Hidden-State Audit (0 overlap), Greedy 3K Trade-off."""
    tBL = data["testB_L"]["kld_drift"]
    tBQ = data["testB_Q"]["kld_drift"]
    mech = data["mech"]
    tCL = data["testC_L"]["variants"]
    tCQ = data["testC_Q"]["variants"]
    qkL = data["qkvo"]["models"]["DeepSeek-R1-Distill-Llama-8B"]
    qkQ = data["qkvo"]["models"]["DeepSeek-R1-Distill-Qwen-7B"]

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.8), gridspec_kw={"width_ratios": [1.0, 1.15, 1.0]})
    fig.subplots_adjust(wspace=0.68)

    # --- Panel A: BF16 Drift with both Qwen L0..8 and Llama L0..9 boundaries ---
    ax1 = axes[0]
    l_llama = np.arange(len(tBL["o_proj_1.060"]["layer_rel_drifts"]))
    l_qwen = np.arange(len(tBQ["o_proj_1.060"]["layer_rel_drifts"]))
    ax1.axvspan(0, 8, color="#E2E8F0", alpha=0.75, zorder=0)
    ax1.axvspan(8, 9, color="#F1F5F9", alpha=0.85, zorder=0)
    ax1.axvline(8, color=C_TEAL, linestyle="--", lw=0.9, zorder=1)
    ax1.axvline(9, color="#64748B", linestyle=":", lw=1.0, zorder=1)
    ax1.text(4.0, 25.8, "Q:0..8\nL:0..9", ha="center", va="top", fontsize=8.8, color="#334155")
    ax1.text(20.8, 25.8, "Untouched BF16", ha="center", va="top", fontsize=9.0, color="#475569")

    ax1.plot(l_llama, np.array(tBL["o_proj_1.060"]["layer_rel_drifts"]) * 100, color=C_RED, lw=2.0, label="L8 o_proj ×1.06 (2.94×)")
    ax1.plot(l_llama, np.array(tBL["gate_up_1.060"]["layer_rel_drifts"]) * 100, color=C_AMBER, lw=1.7, label="L8 gate_up ×1.06 (1.08×)")
    ax1.plot(l_llama, np.array(tBL["down_proj_1.060"]["layer_rel_drifts"]) * 100, color=C_BLUE, lw=1.5, label="L8 down ×1.06 (1.36×)")
    ax1.plot(l_qwen, np.array(tBQ["o_proj_1.060"]["layer_rel_drifts"]) * 100, color=C_RED, lw=1.4, ls="--", alpha=0.85, label="Q7 o_proj (0.60×)")
    ax1.plot(l_qwen, np.array(tBQ["gate_up_1.060"]["layer_rel_drifts"]) * 100, color=C_AMBER, lw=1.4, ls="--", alpha=0.85, label="Q7 gate_up (0.74×)")

    ax1.annotate("21.6% drift\nKLD .010 vs .021", xy=(31, 21.59), xytext=(11.5, 16.5),
                 fontsize=9.0, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFF5F5", edgecolor="#F2B8B5", lw=0.75),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9))
    ax1.set_xlim(0, 31.8)
    ax1.set_ylim(0, 27.0)
    ax1.set_xlabel(r"Layer Depth $\ell$")
    ax1.set_ylabel("Rel. Drift (%)")
    ax1.set_title("A. BF16 Residual Drift")
    ax1.grid(True, linestyle="--")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)

    # --- Panel B: Measured MLP ΔNorm & Softmax ΔH (clean non-overlapping labels) ---
    ax2 = axes[1]
    vars_m = ["IQ3_S_stock", "IQ3_S_RS_VP", "IQ3_S_All_VP", "IQ3_S_MLP_VO_VP", "IQ3_S_MLP_QK_VP", "IQ3_S_MLP_VP"]
    lbls_m = ["Stock", "RS-VP", "All-VP", "M+VO", "M+QK", "MLP-VP"]
    x2 = np.arange(len(vars_m))
    w2 = 0.36
    mlp_L = [(mech["DeepSeek-R1-Distill-Llama-8B"]["variants"][v]["mean_mlp_norm_ratio"] - 1.0) * 100 for v in vars_m]
    mlp_Q = [(mech["DeepSeek-R1-Distill-Qwen-7B"]["variants"][v]["mean_mlp_norm_ratio"] - 1.0) * 100 for v in vars_m]
    ent_L = [mech["DeepSeek-R1-Distill-Llama-8B"]["variants"][v]["mean_attn_entropy_delta"] for v in vars_m]
    ent_Q = [mech["DeepSeek-R1-Distill-Qwen-7B"]["variants"][v]["mean_attn_entropy_delta"] for v in vars_m]

    ax2.bar(x2 - w2 / 2, mlp_L, width=w2, color=C_NAVY, alpha=0.88, label="L8 MLP ΔNorm (%)", zorder=3)
    ax2.bar(x2 + w2 / 2, mlp_Q, width=w2, color=C_AMBER, alpha=0.88, label="Q7 MLP ΔNorm (%)", zorder=3)
    ax2.axhline(0.0, color="#334155", lw=0.9, zorder=2)

    # Only label distinct regimes cleanly above bars (zero collision across stock/RS/VP)
    ax2.text(0 - 0.22, mlp_L[0] + 0.45, "+8.1", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_NAVY)
    ax2.text(0 + 0.30, mlp_Q[0] + 0.45, "+7.2", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#9A5B00")
    ax2.text(1 - 0.22, mlp_L[1] + 0.45, "+4.7", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_NAVY)
    ax2.text(1 + 0.30, mlp_Q[1] + 0.45, "+3.4", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#9A5B00")
    ax2.text(3.5, -4.4, "MLP-patched: −1.1% / −1.7%", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#334155")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color(C_PURPLE)
    ax2_r.plot(x2 - 0.10, ent_L, marker="o", linestyle="None", color=C_PURPLE, ms=6.0, markeredgecolor="white", markeredgewidth=0.6, label="L8 Softmax ΔH", zorder=5)
    ax2_r.plot(x2 + 0.10, ent_Q, marker="s", linestyle="None", color=C_TEAL, ms=5.5, markeredgecolor="white", markeredgewidth=0.6, label="Q7 Softmax ΔH", zorder=5)
    ax2_r.set_ylim(-0.16, 0.224)
    ax2_r.set_yticks([-0.15, -0.05, 0.00, 0.10, 0.20])
    ax2_r.set_ylabel("Softmax ΔH (nats)", color=C_PURPLE)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(lbls_m, fontsize=9.0, rotation=20, ha="right")
    ax2.set_ylim(-7.5, 10.5)
    ax2.set_yticks([-6, -2, 0, 4, 8])
    ax2.set_ylabel("MLP ΔNorm (%)")
    ax2.set_title("B. MLP Write Norm & ΔH")
    ax2.grid(axis="y", linestyle="--")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=1,
               frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)

    # --- Panel C: Greedy 3K Math-vs-Code Trade-Off ---
    ax3 = axes[2]
    allL = dict(tCL); allL.update(qkL["qk_vo_math150"])
    allQ = dict(tCQ); allQ.update(qkQ["qk_vo_math150"])
    pareto_vars = [
        ("IQ3_S_stock", "Stock", C_SLATE, "o", (-6, -15)),
        ("IQ3_S_All_VP", "All-VP", C_PURPLE, "D", (-46, 3)),
        ("IQ3_S_MLP_VO_VP", "MLP+VO", C_PINK, "v", (-16, -18)),
        ("IQ3_S_MLP_QK_VP", "MLP+QK", C_CYAN, "^", (7, 5)),
        ("IQ3_S_MLP_VP", "MLP-VP", C_TEAL, "*", (8, -4)),
    ]
    bf_math = (
        data["testB_L"]["math150"]["baseline_1.000"]["correct"]
        + data["testB_Q"]["math150"]["baseline_1.000"]["correct"]
    )
    bf_he = qkL["humaneval_plus"]["BF16"]["plus_pass"] + qkQ["humaneval_plus"]["BF16"]["plus_pass"]
    pts_p = []
    for vk, lbl, col, mk, offs in pareto_vars:
        he_tot = qkL["humaneval_plus"][vk]["plus_pass"] + qkQ["humaneval_plus"][vk]["plus_pass"]
        ma_tot = allL[vk]["math150"]["correct"] + allQ[vk]["math150"]["correct"]
        x_code = 100.0 * he_tot / bf_he
        y_math = 100.0 * ma_tot / bf_math
        pts_p.append((vk, x_code, y_math))
        sz = 160 if mk == "*" else 66
        ax3.scatter([x_code], [y_math], s=sz, color=col, marker=mk, edgecolor="white", linewidth=0.8, zorder=5)
        ax3.annotate(
            f"{lbl}", xy=(x_code, y_math), xytext=offs, textcoords="offset points",
            fontsize=9.2, fontweight="bold" if mk in ("*", "D", "^") else "normal", color=col,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6) if abs(offs[0]) > 14 or abs(offs[1]) > 12 else None,
        )
    front_keys = ["IQ3_S_MLP_VP", "IQ3_S_MLP_QK_VP", "IQ3_S_All_VP"]
    fmap = {k: (x, y) for k, x, y in pts_p}
    ax3.plot([fmap[k][0] for k in front_keys], [fmap[k][1] for k in front_keys],
             "-", color=C_NAVY, lw=1.6, alpha=0.7, zorder=3, label="Evaluated quantized frontier")
    ax3.scatter([100.0], [100.0], s=76, color=C_NAVY, marker="P", edgecolor="white", lw=0.8, zorder=5)
    ax3.annotate("BF16", xy=(100.0, 100.0), xytext=(-9, -1), textcoords="offset points",
                 ha="right", va="center", fontsize=9.2, fontweight="bold", color=C_NAVY)
    ax3.set_xlim(87.5, 101.8)
    ax3.set_ylim(87.0, 101.8)
    ax3.set_xlabel("HE+ (% BF16, 2×164)")
    ax3.set_ylabel("MATH-150 (% BF16, 2×150)")
    ax3.set_title("C. Greedy 3K Trade-Off")
    ax3.grid(True, linestyle="--")
    ax3.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)

    save(fig, "fig2_mech_audit_and_dual_pareto")


def make_fig3(data: dict) -> None:
    """Fig 3: Qwen4-35B-A3B Prestige (honestly marking highest bar per bench) + Logged Fair AIME."""
    tA = data["testA"]
    rc_gu = data["rc_gu"]
    urc = data["urc"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.subplots_adjust(wspace=0.22)

    h7b = data["moe_base"]["qwen4_prestige_baselines"]["H7_Mac24"]
    benches = ["MATH-500", "MMLU-Pro", "GPQA", "HE+"]
    models_a = [
        (f"H7-Mac24 ({h7b['total_correct']})", [h7b["math500_pct"], h7b["mmlu_pro_250_pct"], h7b["gpqa_198_pct"], h7b["humaneval_plus_pct"]], C_BLUE),
        ("DeFudged (934)", [
            tA["H8_Ultra_DeFudged"]["prestige"]["math500"]["acc_pct"],
            tA["H8_Ultra_DeFudged"]["prestige"]["mmlu_pro_250"]["acc_pct"],
            tA["H8_Ultra_DeFudged"]["prestige"]["gpqa_diamond"]["acc_pct"],
            tA["H8_Ultra_DeFudged"]["prestige"]["humaneval_plus"]["plus_pct"],
        ], C_RED),
        ("RowCpl-GU (931)", [
            rc_gu["prestige"]["prestige"]["math500"]["acc_pct"],
            rc_gu["prestige"]["prestige"]["mmlu_pro_250"]["acc_pct"],
            rc_gu["prestige"]["prestige"]["gpqa_diamond"]["acc_pct"],
            rc_gu["prestige"]["prestige"]["humaneval_plus"]["plus_pct"],
        ], C_SLATE),
        ("Ultra-RowCpl (932)", [
            urc["prestige"]["prestige"]["math500"]["acc_pct"],
            urc["prestige"]["prestige"]["mmlu_pro_250"]["acc_pct"],
            urc["prestige"]["prestige"]["gpqa_diamond"]["acc_pct"],
            urc["prestige"]["prestige"]["humaneval_plus"]["plus_pct"],
        ], C_CYAN),
        ("PureDeFudge (951)", [
            tA["H8_Ultra_PureDeFudge"]["prestige"]["math500"]["acc_pct"],
            tA["H8_Ultra_PureDeFudge"]["prestige"]["mmlu_pro_250"]["acc_pct"],
            tA["H8_Ultra_PureDeFudge"]["prestige"]["gpqa_diamond"]["acc_pct"],
            tA["H8_Ultra_PureDeFudge"]["prestige"]["humaneval_plus"]["plus_pct"],
        ], C_TEAL),
    ]

    x = np.arange(len(benches))
    w = 0.155
    bar_groups = []
    for idx, (lbl, vals, col) in enumerate(models_a):
        offset = (idx - 2) * w
        bars = ax1.bar(x + offset, vals, width=w, color=col,
                       alpha=0.96 if idx == 4 else 0.85,
                       edgecolor="#0B5345" if idx == 4 else "white",
                       linewidth=1.0 if idx == 4 else 0.5, label=lbl, zorder=3)
        bar_groups.append((bars, vals, col))

    # Honestly label the top bar per benchmark (plus PureDeFudge if runner-up)
    for bi in range(len(benches)):
        best_v = max(g[1][bi] for g in bar_groups)
        best_idx = [i for i, g in enumerate(bar_groups) if g[1][bi] == best_v][0]
        b = bar_groups[best_idx][0][bi]
        ax1.text(b.get_x() + b.get_width() / 2, best_v + 0.6, fmt1(best_v),
                 ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=bar_groups[best_idx][2])

    ax1.set_xticks(x)
    ax1.set_xticklabels(benches)
    ax1.set_ylim(66, 105.5)
    ax1.set_ylabel("Accuracy / Pass@1 (%)")
    ax1.set_title("A. Qwen4 Prestige (Top Bar Labeled)")
    ax1.grid(axis="y", linestyle="--")
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)

    # Panel B: Fair AIME 2024+2025
    e4a_aime = data["p1"]["E4a"]["qwen4_fair_aime_logged"]
    full40 = data["full40"]
    metrics_b = ["AIME24\navg@4", "AIME25\navg@4", "Comb.\navg@4", "Comb.\nmaj@4"]
    models_b = [
        ("Full40 (p=.027)", full40, C_AMBER),
        ("Ultra (Paired)", e4a_aime["H7_Mac24_Ultra"], C_PINK),
        ("DeFudged (Paired)", e4a_aime["H8_Ultra_DeFudged"], C_RED),
        ("PureDeFudge (8L)", e4a_aime["H8_Ultra_PureDeFudge"], C_TEAL),
        ("RowCpl (Orig.)", urc["fair_aime"], C_CYAN),
    ]
    xb = np.arange(len(metrics_b)) * 1.12
    wb = 0.18
    for idx, (lbl, m, col) in enumerate(models_b):
        vals = [m["aime2024"]["avg4_pct"], m["aime2025"]["avg4_pct"], m["combined"]["avg4_pct"], m["combined"]["maj4_pct"]]
        offset = (idx - 2) * wb
        bars = ax2.bar(xb + offset, vals, width=wb, color=col,
                       alpha=0.96 if idx == 3 else 0.85,
                       edgecolor="#0B5345" if idx == 3 else "white",
                       linewidth=1.0 if idx == 3 else 0.5, label=lbl, zorder=3)
        if idx in (0, 3):
            for bi, (b, v) in enumerate(zip(bars, vals)):
                dx = (-0.09 if bi in (2, 3) else -0.06) if idx == 0 else 0.0
                ax2.text(b.get_x() + b.get_width() / 2 + dx, v + 0.85, fmt1(v),
                         ha="center", va="bottom", fontsize=7.8 if idx == 0 else 8.8, fontweight="bold",
                         color="#9A5B00" if idx == 0 else C_TEAL, zorder=10)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(metrics_b)
    ax2.set_ylim(28, 70.0)
    ax2.set_ylabel("Fair AIME (%)")
    ax2.set_title("B. Qwen4 Fair AIME (240 Rollouts)")
    ax2.grid(axis="y", linestyle="--")
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)

    save(fig, "fig3_qwen4_causal_and_fair_aime")


def make_fig4_moe(data: dict) -> None:
    """Fig 4 (fig2_moe_rank_and_specialization): Print-scale MoE Effective Rank & Code KLD Ablation."""
    diag = data["moe_diag"]
    eff_rank = diag["per_layer_hessian_eff_rank"]
    ge80 = diag["per_layer_experts_ge80_dom"]
    L = np.arange(len(eff_rank))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.6), gridspec_kw={"width_ratios": [1.1, 1.0]})
    fig.subplots_adjust(wspace=0.72)

    ax1.axvspan(-0.5, 7.5, color=C_TEAL, alpha=0.11, label="Scoped blk.0..7")
    ax1.axvspan(7.5, 39.5, color=C_RED, alpha=0.06, label="Deep blk.8..39")
    ax1.plot(L, eff_rank, color=C_NAVY, lw=2.0, marker="o", ms=3.0, label="Hessian Eff. Rank")
    ax1.set_xlabel("Layer Index (Qwen4-35B, 256 Exp.)")
    ax1.set_ylabel("Effective Rank (d=2048)", color=C_NAVY)
    ax1.tick_params(axis="y", labelcolor=C_NAVY)
    ax1.set_xlim(-0.5, 39.5)
    ax1.set_ylim(0, 930)
    ax1.grid(axis="y", linestyle="--")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(C_AMBER)
    ax1_r.bar(L, ge80, color=C_AMBER, alpha=0.30, width=0.72, label="Exp. ≥80% 1-Dom.")
    ax1_r.set_ylabel("Spec. Exp. / Layer", color="#9E6209")
    ax1_r.tick_params(axis="y", labelcolor="#9E6209")
    ax1_r.set_ylim(0, 145)

    ax1.annotate("blk.0: 73.9", xy=(0, 73.9), xytext=(2.5, 680),
                 fontsize=9.2, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))
    ax1.annotate("Peak: 762.1 (10.3×)", xy=(21, 762.1), xytext=(21.5, 830),
                 fontsize=9.2, fontweight="bold", color=C_RED,
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0))

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.22),
               ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.6)
    ax1.set_title("A. Effective-Rank Expansion")

    t3 = data["moe_base"]["table3_moe_rank_trap_kld_deltas"]
    regimes = t3["regimes"]
    code_deltas = t3["code_delta_pct"]
    wiki_deltas = t3["wiki_delta_pct"]
    y = np.arange(len(regimes))
    h = 0.36
    ax2.axvline(0.0, color="#222831", lw=1.0)
    b_code = ax2.barh(y - h / 2, code_deltas, height=h, color=C_RED, alpha=0.88, label="Code KLD Δ (%)")
    b_wiki = ax2.barh(y + h / 2, wiki_deltas, height=h, color=C_TEAL, alpha=0.90, label="Wiki KLD Δ (%)")
    ax2.invert_yaxis()
    ax2.set_yticks(y)
    ax2.set_yticklabels(regimes, fontsize=9.0)
    ax2.set_xlim(-12.5, 43.0)
    ax2.set_xlabel("KLD Δ vs. UD-IQ2_M (%)")
    ax2.set_title("B. Deep-MoE Code KLD Ablation")
    ax2.grid(axis="x", linestyle="--")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)

    for b, v in zip(b_code, code_deltas):
        ax2.text(v + 0.8, b.get_y() + b.get_height() / 2, f"+{fmt1(v)}%", va="center", ha="left", fontsize=8.8, fontweight="bold", color=C_RED)
    for b, v in zip(b_wiki, wiki_deltas):
        ax2.text(v - 0.6, b.get_y() + b.get_height() / 2, f"{fmt1(v)}%", va="center", ha="right", fontsize=8.8, color="#0B6E4F")

    save(fig, "fig2_moe_rank_and_specialization")


def make_fig5_dense(data: dict) -> None:
    """Fig 5 (fig4_realquant_fullbench_and_aime): Full MATH-500, GPQA, Dense 3.8K AIME (half-up 11.3)."""
    s3 = data["s3"]["models"]
    da = data["dense_aime"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.65), gridspec_kw={"width_ratios": [1.14, 1.06]})
    fig.subplots_adjust(wspace=0.22)

    groups = ["Q7\nMATH-500", "L8\nMATH-500", "Q7\nGPQA", "L8\nGPQA"]
    variants = [
        ("BF16", "BF16 Ref", C_NAVY),
        ("IQ3_S_stock", "Stock IQ3_S", C_SLATE),
        ("IQ3_S_All_VP", "All-VP (Def.)", C_PURPLE),
        ("IQ3_S_MLP_VP", "MLP-VP (Gr.)", C_TEAL),
    ]
    x = np.arange(len(groups)) * 1.08
    w = 0.21
    for idx, (vk, lbl, col) in enumerate(variants):
        vals = [
            s3["DeepSeek-R1-Distill-Qwen-7B"]["math500"][vk]["acc_pct"],
            s3["DeepSeek-R1-Distill-Llama-8B"]["math500"][vk]["acc_pct"],
            s3["DeepSeek-R1-Distill-Qwen-7B"]["gpqa"][vk]["acc_pct"],
            s3["DeepSeek-R1-Distill-Llama-8B"]["gpqa"][vk]["acc_pct"],
        ]
        offset = (idx - 1.5) * w
        bars = ax1.bar(x + offset, vals, width=w, color=col, alpha=0.92 if idx in (2, 3) else 0.82, edgecolor="white", lw=0.6, label=lbl, zorder=3)
        for bi, (b, v) in enumerate(zip(bars, vals)):
            cx = b.get_x() + b.get_width() / 2
            if bi == 0 and idx == 1:
                # Sandwiched between BF16 (55.0) & All-VP (51.8): place cleanly above with thin leader
                ax1.annotate(fmt1(v), xy=(cx, v + 0.3), xytext=(cx + 0.04, 59.5),
                             ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#475569",
                             arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.7), zorder=10)
            elif bi == 0 and idx == 3:
                ax1.text(cx + 0.02, v + 1.0, fmt1(v), ha="center", va="bottom",
                         fontsize=8.4, fontweight="bold", color=col, zorder=10)
            elif bi == 3 and idx == 1:
                # Sandwiched between BF16 (20.7) & All-VP (22.2): crisp white label inside bar or above-left
                ax1.annotate(fmt1(v), xy=(cx, v + 0.3), xytext=(cx - 0.14, 27.0),
                             ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#475569",
                             arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.7), zorder=10)
            elif bi == 3 and idx == 2:
                ax1.text(cx + 0.02, v + 1.0, fmt1(v), ha="center", va="bottom",
                         fontsize=8.4, fontweight="bold", color=col, zorder=10)

    ax1.annotate("+9.1 pp\n(p=.0051)", xy=(x[3] + 0.5 * w, 27.6), xytext=(x[3] - 0.12, 39.0),
                 fontsize=8.6, fontweight="bold", color=C_PURPLE, ha="center",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="#F5F3FF", edgecolor="#C4B5FD", lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.9), zorder=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylim(0, 68.5)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("A. MATH-500 (2×500) & GPQA (2×198)")
    ax1.grid(axis="y", linestyle="--")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.4)

    metrics_b = ["AIME24\navg@4", "AIME25\navg@4", "Comb.\navg@4", "Comb.\nmaj@4"]
    vars_b = [
        ("IQ3_S_stock", "Stock (24/240)", C_SLATE),
        ("IQ3_S_All_VP", "All-VP (27/240)", C_PURPLE),
        ("IQ3_S_MLP_VP", "MLP-VP (35/240)", C_TEAL),
    ]
    xb = np.arange(len(metrics_b)) * 1.12
    wb = 0.28
    for idx, (vk, lbl, col) in enumerate(vars_b):
        m = da[vk]
        vals = [m["aime2024"]["avg4_pct"], m["aime2025"]["avg4_pct"], m["combined"]["avg4_pct"], m["combined"]["maj4_pct"]]
        offset = (idx - 1) * wb
        bars = ax2.bar(xb + offset, vals, width=wb, color=col,
                       alpha=0.96 if idx == 2 else 0.85,
                       edgecolor="#0B5345" if idx == 2 else "white", lw=0.8, label=lbl, zorder=3)
        for bi, (b, v) in enumerate(zip(bars, vals)):
            cx = b.get_x() + b.get_width() / 2
            if idx == 2:
                ax2.text(cx, v + 0.6, fmt1(v), ha="center", va="bottom",
                         fontsize=8.2, fontweight="bold", color=col, zorder=10)
            else:
                ax2.text(cx, v - 0.8, fmt1(v), ha="center", va="top", rotation=90,
                         fontsize=7.6, fontweight="bold", color="white", zorder=10)

    ax2.annotate("+4.6 pp (+45.8% rel.)\n24 → 35/240 (3.8K)", xy=(xb[2] + wb, 17.0), xytext=(xb[2] + 0.55, 29.8),
                 fontsize=8.4, fontweight="bold", color=C_TEAL, ha="center",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="#ECFDF5", edgecolor="#6EE7B7", lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9), zorder=10)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(metrics_b)
    ax2.set_ylim(0, 36.5)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("B. Qwen-7B Fair AIME (3.8K)")
    ax2.grid(axis="y", linestyle="--")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.6)

    save(fig, "fig4_realquant_fullbench_and_aime")


def make_fig6_gen(data: dict) -> None:
    """Fig 6 (fig5_generalization_q3ks_qwen3_sweep): 5-point sweep (native MLP-VP ★), Q3_K_S, Qwen3-8B."""
    swQ = data["sweep"]["models"]["DeepSeek-R1-Distill-Qwen-7B"]
    swL = data["sweep"]["models"]["DeepSeek-R1-Distill-Llama-8B"]
    tCQ = data["testC_Q"]["variants"]
    tCL = data["testC_L"]["variants"]
    q3ks_Q = data["q3ks"]["models"]["DeepSeek-R1-Distill-Qwen-7B"]["variants"]
    q3ks_L = data["q3ks"]["models"]["DeepSeek-R1-Distill-Llama-8B"]["variants"]
    l8_asym = data["p1"]["E4a"]["llama8b_q3ks_asym_vp"]["math150"]["acc_pct"]
    q3 = data["qwen3"]["variants"]

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.65), gridspec_kw={"width_ratios": [1.10, 1.12, 1.08]})
    fig.subplots_adjust(wspace=0.54)

    ax1 = axes[0]
    rho_mlp_Q = data["moe_base"]["native_mlp_vp_stock_attn_rho"]["DeepSeek-R1-Distill-Qwen-7B"]
    rho_mlp_L = data["moe_base"]["native_mlp_vp_stock_attn_rho"]["DeepSeek-R1-Distill-Llama-8B"]
    rhos_Q = [0.97, 1.00, rho_mlp_Q, 1.06, 1.09]
    rhos_L = [0.97, 1.00, rho_mlp_L, 1.06, 1.09]
    acc_Q = [swQ["attn_0.97"]["math150"]["acc_pct"], tCQ["IQ3_S_All_VP"]["math150"]["acc_pct"],
             tCQ["IQ3_S_MLP_VP"]["math150"]["acc_pct"], swQ["attn_1.06"]["math150"]["acc_pct"], swQ["attn_1.09"]["math150"]["acc_pct"]]
    kld_Q = [swQ["attn_0.97"]["kld"]["wiki"]["kld"], tCQ["IQ3_S_All_VP"]["kld"]["wiki"]["kld"],
             tCQ["IQ3_S_MLP_VP"]["kld"]["wiki"]["kld"], swQ["attn_1.06"]["kld"]["wiki"]["kld"], swQ["attn_1.09"]["kld"]["wiki"]["kld"]]
    acc_L = [swL["attn_0.97"]["math150"]["acc_pct"], tCL["IQ3_S_All_VP"]["math150"]["acc_pct"],
             tCL["IQ3_S_MLP_VP"]["math150"]["acc_pct"], swL["attn_1.06"]["math150"]["acc_pct"], swL["attn_1.09"]["math150"]["acc_pct"]]

    ax1.plot(rhos_Q, acc_Q, "o-", color=C_TEAL, lw=2.0, ms=5.5, label="Q7 MATH-150 (%)", zorder=4)
    ax1.plot(rhos_L, acc_L, "s--", color=C_BLUE, lw=1.6, ms=5.0, alpha=0.85, label="L8 MATH-150 (%)", zorder=3)
    ax1.scatter([rho_mlp_Q], [acc_Q[2]], s=155, color=C_TEAL, marker="*", edgecolor="white", lw=0.8, zorder=5, label="★ Native MLP-VP")
    ax1.scatter([rho_mlp_L], [acc_L[2]], s=110, color=C_BLUE, marker="*", edgecolor="white", lw=0.8, zorder=5)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(C_RED)
    ax1_r.plot(rhos_Q, kld_Q, "D:", color=C_RED, lw=1.6, ms=4.8, label="Q7 Wiki KLD (↓)", zorder=4)
    ax1.set_xlim(0.96, 1.10)
    ax1.set_ylim(43.0, 63.5)
    ax1_r.set_ylim(0.055, 0.29)
    ax1.set_xlabel("Attn Scale (★=native)")
    ax1.set_ylabel("MATH-150 (%)", color=C_TEAL)
    ax1_r.set_ylabel("Wiki KLD", color=C_RED)
    ax1.set_title("A. 5-Point Attn Sweep")
    ax1.grid(True, linestyle="--")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1,
               frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.6)

    ax2 = axes[1]
    q3_lbls = ["Stock", "All-VP", "Asym-VP"]
    x2 = np.arange(3)
    w2 = 0.35
    accs_q = [q3ks_Q["Q3_K_S_stock"]["math150"]["acc_pct"], q3ks_Q["Q3_K_S_All_VP"]["math150"]["acc_pct"], q3ks_Q["Q3_K_S_Asym_VP"]["math150"]["acc_pct"]]
    accs_l = [q3ks_L["Q3_K_S_stock"]["math150"]["acc_pct"], q3ks_L["Q3_K_S_All_VP"]["math150"]["acc_pct"], l8_asym]
    bQ = ax2.bar(x2 - w2 / 2, accs_q, width=w2, color=C_TEAL, alpha=0.90, edgecolor="white", label="Qwen-7B", zorder=3)
    bL = ax2.bar(x2 + w2 / 2, accs_l, width=w2, color=C_BLUE, alpha=0.90, edgecolor="white", label="Llama-8B", zorder=3)
    for b, v in zip(bQ, accs_q):
        ax2.text(b.get_x() + b.get_width() / 2 - 0.03, v + 0.45, fmt1(v), ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_TEAL, zorder=10)
    for b, v in zip(bL, accs_l):
        ax2.text(b.get_x() + b.get_width() / 2 + 0.06, v + 0.45, fmt1(v), ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE, zorder=10)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(q3_lbls)
    ax2.set_ylim(45.0, 62.5)
    ax2.set_ylabel("MATH-150 (%)")
    ax2.set_title("B. 2nd Codec: Q3_K_S")
    ax2.grid(axis="y", linestyle="--")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)

    ax3 = axes[2]
    q3_8k = data["p1"]["E1"]["qwen3_8b_math150_8192"]
    b_lbls = ["3K Cap\n(51–57% t)", "8K Cap\n(19–22% t)"]
    x3 = np.array([0.0, 1.08])
    w3 = 0.27
    v_stk = [q3["IQ3_S_stock"]["math150"]["acc_pct"], q3_8k["IQ3_S_stock"]["math150"]["acc_pct"]]
    v_all = [q3["IQ3_S_All_VP"]["math150"]["acc_pct"], q3_8k["IQ3_S_All_VP"]["math150"]["acc_pct"]]
    v_mlp = [q3["IQ3_S_MLP_VP"]["math150"]["acc_pct"], q3_8k["IQ3_S_MLP_VP"]["math150"]["acc_pct"]]
    for idx, (vals, lbl, col) in enumerate([(v_stk, "Stock", C_SLATE), (v_all, "All-VP", C_PURPLE), (v_mlp, "MLP-VP", C_TEAL)]):
        bars = ax3.bar(x3 + (idx - 1) * w3, vals, width=w3, color=col, alpha=0.90, edgecolor="white", label=lbl, zorder=3)
        for bi, (b, v) in enumerate(zip(bars, vals)):
            cx = b.get_x() + b.get_width() / 2
            if idx == 1 and bi == 1:
                # Sandwiched between two 66.0 bars: crisp vertical white label inside top of purple bar
                ax3.text(cx, v - 1.2, fmt1(v), ha="center", va="top", rotation=90, fontsize=8.0, fontweight="bold", color="white", zorder=10)
            else:
                dx = -0.05 if idx == 0 else (0.05 if idx == 2 else 0.0)
                ax3.text(cx + dx, v + 0.7, fmt1(v), ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=col, zorder=10)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(b_lbls)
    ax3.set_ylim(38.0, 74.0)
    ax3.set_ylabel("MATH-150 (%)")
    ax3.set_title("C. Qwen3-8B (QK-Norm)")
    ax3.grid(axis="y", linestyle="--")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)

    save(fig, "fig5_generalization_q3ks_qwen3_sweep")


def make_fig7_p1(data: dict) -> None:
    """Fig 7 (fig6_p1_pytorch_regime_bf16): RTN3, Decoding-Regime (matching +3.20 pp E3 bars!), BF16."""
    e2 = data["p1"]["E2"]["R1-Distill-Qwen-7B_PyTorch_RTN3"]
    e4b = data["p1"]["E4b"]["qwen7b_math500_4seed_4096"]
    e1 = data["p1"]["E1"]["dense_qwen7b_aime_8192"]
    bfp = data["bf16_pilot"]["R1-Distill-Qwen-7B_BF16"]
    bfk = data["bf16_kill"]

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.7), gridspec_kw={"width_ratios": [1.08, 1.12, 1.05]})
    fig.subplots_adjust(wspace=0.62)

    # Panel A: 5-Clip + LS PyTorch RTN3
    ax1 = axes[0]
    keys = ["Base_PTQ", "All_VP", "Asym_VP_QKO", "Asym_VP_1015", "Asym_VP_103"]
    lbls = ["Base", "All-VP", "QKO", "1015", "103"]
    x1 = np.arange(len(keys))
    w1 = 0.36
    m_acc = [e2[k]["math150_acc_pct"] for k in keys]
    h_acc = [e2[k]["humaneval_plus_pct"] for k in keys]
    loops = [e2[k]["math150_loop"] for k in keys]
    ax1.bar(x1 - w1 / 2, m_acc, width=w1, color=C_TEAL, alpha=0.90, edgecolor="white", label="MATH-150 (%)", zorder=3)
    ax1.bar(x1 + w1 / 2, h_acc, width=w1, color=C_PURPLE, alpha=0.88, edgecolor="white", label="HE+ (%)", zorder=3)
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(C_RED)
    ax1_r.plot(x1, loops, "o--", color=C_RED, lw=1.6, ms=5.0, label="Loops (↓)", zorder=5)
    ax1_r.set_ylim(0, 68)
    ax1_r.set_ylabel("Loops", color=C_RED)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(lbls, fontsize=9.2)
    ax1.set_ylim(0, 62.0)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("A. PyTorch 5-Clip+LS RTN3")
    ax1.grid(axis="y", linestyle="--")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2,
               frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)

    # Panel B: Decoding-Regime Boundary (E3 greedy 3K bars match +3.20 pp shift!)
    ax2 = axes[1]
    regimes = ["Greedy 3K\n(E3)", "4-Seed 4K\nM500", "4-Seed 8K\nAIME"]
    x2 = np.arange(len(regimes)) * 1.28
    w2 = 0.25
    step2 = 0.28
    e3_loop = data["p1"]["E3"]["qwen7b_math500_loop_breakdown"]
    v_stk = [e3_loop["IQ3_S_stock"]["counts"]["correct"] / 5.0, e4b["IQ3_S_stock"]["avg4_pct"], e1["IQ3_S_stock"]["combined"]["avg4_pct"]]
    v_all = [e3_loop["IQ3_S_All_VP"]["counts"]["correct"] / 5.0, e4b["IQ3_S_All_VP"]["avg4_pct"], e1["IQ3_S_All_VP"]["combined"]["avg4_pct"]]
    v_mlp = [e3_loop["IQ3_S_MLP_VP"]["counts"]["correct"] / 5.0, e4b["IQ3_S_MLP_VP"]["avg4_pct"], e1["IQ3_S_MLP_VP"]["combined"]["avg4_pct"]]

    b1 = ax2.bar(x2 - step2, v_stk, width=w2, color=C_SLATE, alpha=0.85, edgecolor="white", label="Stock", zorder=3)
    b2 = ax2.bar(x2, v_all, width=w2, color=C_PURPLE, alpha=0.95, edgecolor="#3B0764", lw=0.8, label="All-VP", zorder=3)
    b3 = ax2.bar(x2 + step2, v_mlp, width=w2, color=C_TEAL, alpha=0.90, edgecolor="white", label="MLP-VP", zorder=3)
    for bidx, (bars, col) in enumerate([(b1, "#334155"), (b2, C_PURPLE), (b3, C_TEAL)]):
        for gidx, b in enumerate(bars):
            v = b.get_height()
            dx = -0.06 if bidx == 0 else (0.06 if bidx == 2 else 0.0)
            dy = 3.8 if (bidx == 1 and gidx == 0) else (2.4 if (bidx == 1 and gidx in (1, 2)) else 0.7)
            ax2.text(b.get_x() + b.get_width() / 2 + dx, v + dy, fmt1(v), ha="center", va="bottom",
                     fontsize=7.8 if bidx != 1 else 8.4, fontweight="bold" if col == C_PURPLE else "normal", color=col)

    ax2.annotate("4/4 seeds (p=.0091)\nShift vs E3: +3.2 pp",
                 xy=(x2[1], 67.2), xytext=(x2[1] + 0.32, 74.5), fontsize=8.5, fontweight="bold", color=C_PURPLE, ha="center",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="#F5F3FF", edgecolor="#C4B5FD", lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.9), zorder=10)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(regimes, fontsize=8.4)
    ax2.set_ylim(20, 84.0)
    ax2.set_ylabel("Accuracy / avg@4 (%)")
    ax2.set_title("B. Decoding Regime (Q7)")
    ax2.grid(axis="y", linestyle="--")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=3,
               frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.6)

    # Panel C: Noiseless BF16 o_proj x 1.033
    ax3 = axes[2]
    bf_lbls = ["Q7\nM500", "Q7\nHE+", "Q7 8K\nM150", "L8\nM150"]
    x3 = np.arange(len(bf_lbls))
    w3 = 0.35
    v1000 = [
        bfp["o_proj_1.000"]["math500"]["acc_pct"],
        bfk["gate1_qwen7b_bf16_humaneval_plus"]["o_proj_1.000"]["he_plus"]["plus_pct"],
        bfk["gate2_qwen7b_bf16_math150_8k"]["o_proj_1.000"]["math150_8k"]["acc_pct"],
        bfk["gate3_llama8b_bf16_math150_3k"]["o_proj_1.000"]["math150_3k"]["acc_pct"],
    ]
    v1033 = [
        bfp["o_proj_1.033"]["math500"]["acc_pct"],
        bfk["gate1_qwen7b_bf16_humaneval_plus"]["o_proj_1.033"]["he_plus"]["plus_pct"],
        bfk["gate2_qwen7b_bf16_math150_8k"]["o_proj_1.033"]["math150_8k"]["acc_pct"],
        bfk["gate3_llama8b_bf16_math150_3k"]["o_proj_1.033"]["math150_3k"]["acc_pct"],
    ]
    ax3.bar(x3 - w3 / 2, v1000, width=w3, color=C_NAVY, alpha=0.85, edgecolor="white", label="BF16 Base", zorder=3)
    b_scl = ax3.bar(x3 + w3 / 2, v1033, width=w3, color=C_AMBER, alpha=0.93, edgecolor="#92400E", lw=0.7, label="o_proj ×1.033", zorder=3)
    for b, v, v0 in zip(b_scl, v1033, v1000):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v-v0:+.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#9A5B00")
    ax3.text(0.52, 0.87, "Q7 M500: +3.0 pp (p=.036)\n664-ID Pool: +2.6 pp (p=.023)",
             transform=ax3.transAxes, ha="center", fontsize=8.0, fontweight="bold", color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFBEB", edgecolor="#FCD34D", lw=0.8))
    ax3.set_xticks(x3)
    ax3.set_xticklabels(bf_lbls, fontsize=9.0)
    ax3.set_ylim(42, 83.0)
    ax3.set_ylabel("Greedy Acc. (%)")
    ax3.set_title("C. BF16 o_proj ×1.033")
    ax3.grid(axis="y", linestyle="--")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=2,
               frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.6)

    save(fig, "fig6_p1_pytorch_regime_bf16")


def main() -> None:
    data = load_all()
    make_fig1(data)
    make_fig2(data)
    make_fig3(data)
    make_fig4_moe(data)
    make_fig5_dense(data)
    make_fig6_gen(data)
    make_fig7_p1(data)
    print("All 7 print-scale paper figures regenerated cleanly.")


if __name__ == "__main__":
    main()
