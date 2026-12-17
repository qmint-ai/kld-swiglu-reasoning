#!/usr/bin/env python3
"""Standalone CPU-only demonstration of group-128 3-bit RTN quantization (E2),
per-group Variance Preservation (VP), and near-cubic SwiGLU write-norm compounding.

Requires only `numpy` (no GPU or model checkpoint required).
"""

from __future__ import annotations

import numpy as np

CLIP_GRID = (0.75, 0.80, 0.85, 0.90, 1.00)


def quantize_rtn3_group128(w: np.ndarray, vp: bool = False, target_rho: float = 1.0) -> tuple[np.ndarray, float]:
    """Symmetric 3-bit group-128 RTN with 5-clip MSE search (q in {-3,-2,-1,0,1,2,3}).

    When vp=True, rescales each 128-element group's scale so ||w_hat_g||_2 = target_rho * ||w_g||_2
    with zero extra bits.
    """
    orig_shape = w.shape
    assert orig_shape[-1] % 128 == 0, "Inner dimension must be divisible by 128"
    g = w.reshape(-1, 128).astype(np.float64)
    amax = np.maximum(np.max(np.abs(g), axis=1, keepdims=True), 1e-12)

    best_err = np.full((g.shape[0], 1), np.inf)
    best_hat = np.zeros_like(g)
    for c in CLIP_GRID:
        s = (c * amax) / 3.0
        q = np.clip(np.round(g / s), -3.0, 3.0)
        hat = q * s
        err = np.sum((g - hat) ** 2, axis=1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_hat = np.where(better, hat, best_hat)

    if vp:
        nw = np.sqrt(np.sum(g * g, axis=1, keepdims=True))
        nh = np.maximum(np.sqrt(np.sum(best_hat * best_hat, axis=1, keepdims=True)), 1e-12)
        best_hat = best_hat * np.clip((target_rho * nw) / nh, 0.80, 1.25)

    rho = float(np.sqrt(np.sum(best_hat * best_hat) / np.sum(g * g)))
    return best_hat.reshape(orig_shape).astype(np.float32), rho


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def swiglu_forward(x: np.ndarray, wg: np.ndarray, wu: np.ndarray, wd: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64, copy=False)
    return (silu(x64 @ wg.astype(np.float64).T) * (x64 @ wu.astype(np.float64).T)) @ wd.astype(np.float64).T


def main() -> None:
    rng = np.random.default_rng(2026)
    n_tok, d_model, d_ff = 256, 256, 512
    x = rng.standard_normal((n_tok, d_model)).astype(np.float32) / np.sqrt(d_model)
    wg = rng.standard_normal((d_ff, d_model)).astype(np.float32) / np.sqrt(d_model)
    wu = rng.standard_normal((d_ff, d_model)).astype(np.float32) / np.sqrt(d_model)
    wd = rng.standard_normal((d_model, d_ff)).astype(np.float32) / np.sqrt(d_ff)

    y_ref = swiglu_forward(x, wg, wu, wd)
    ref_norm = float(np.linalg.norm(y_ref))

    print("=== Group-128 3-bit RTN + SwiGLU Near-Cubic Scaling Demo ===")
    for label, vp, rho_in in [
        ("Base-PTQ (MSE-optimal, shrinks norm)", False, 1.0),
        ("Stock-Fudge (+2.9% per proj, rho=1.029)", True, 1.029),
        ("All-VP (per-group Frobenius rho=1.000)", True, 1.000),
    ]:
        wg_q, r_g = quantize_rtn3_group128(wg, vp=vp, target_rho=rho_in)
        wu_q, r_u = quantize_rtn3_group128(wu, vp=vp, target_rho=rho_in)
        wd_q, r_d = quantize_rtn3_group128(wd, vp=vp, target_rho=rho_in)
        y_q = swiglu_forward(x, wg_q, wu_q, wd_q)

        write_norm_ratio = float(np.linalg.norm(y_q) / ref_norm)
        g_act = float(np.sum(y_q * y_ref) / np.sum(y_ref * y_ref))
        rho_bar = (r_g + r_u + r_d) / 3.0
        print(
            f"  {label:<42s} | rho_bar={rho_bar:.4f} (rho_bar^3={rho_bar**3:.4f}) "
            f"| write_norm={write_norm_ratio:.4f} | g_act={g_act:.4f}"
        )


if __name__ == "__main__":
    main()
