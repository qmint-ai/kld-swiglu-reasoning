#!/usr/bin/env python3
"""Algorithm 1: Calibration-Free, Zero-Extra-Bit Per-Superblock Variance Preservation (VP)
for GGUF 3-bit checkpoints (IQ3_S, IQ3_XXS, Q3_K).

Patches only the existing 2-byte FP16 superblock scale `d` inside each 256-weight superblock:
  - IQ3_S   : 110 bytes/superblock, FP16 `d` at bytes [0:2],   default clip [0.85, 1.15]
  - IQ3_XXS :  98 bytes/superblock, FP16 `d` at bytes [0:2],   default clip [0.85, 1.15]
  - Q3_K    : 110 bytes/superblock, FP16 `d` at bytes [108:110], default clip [0.80, 1.25]

Zero extra bits, zero GGUF schema changes, zero llama.cpp runtime patches.

Usage:
  # Self-test Algorithm 1 superblock FP16 patching math (CPU only, no GGUF needed):
  python3 scripts/patch_gguf_vp.py --self-test

  # Patch a quantized GGUF against its BF16 reference GGUF:
  python3 scripts/patch_gguf_vp.py \
    --bf16 model-BF16.gguf \
    --stock model-IQ3_S.gguf \
    --out model-IQ3_S-All_VP.gguf \
    --codec IQ3_S \
    --profile All-VP
"""

from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np

CODEC_SPECS: dict[str, dict] = {
    "IQ3_S":   {"ggml_id": 21, "block_bytes": 110, "d_slice": slice(0, 2),     "clip": (0.85, 1.15)},
    "IQ3_XXS": {"ggml_id": 18, "block_bytes": 98,  "d_slice": slice(0, 2),     "clip": (0.85, 1.15)},
    "Q3_K":    {"ggml_id": 11, "block_bytes": 110, "d_slice": slice(108, 110), "clip": (0.80, 1.25)},
}

PROFILE_REGEXES: dict[str, re.Pattern[str]] = {
    "All-VP":    re.compile(r"^blk\.\d+\.(ffn_gate|ffn_up|ffn_down|attn_q|attn_k|attn_v|attn_output)\.weight$"),
    "MLP-VP":    re.compile(r"^blk\.\d+\.(ffn_gate|ffn_up|ffn_down)\.weight$"),
    "MLP+QK-VP": re.compile(r"^blk\.\d+\.(ffn_gate|ffn_up|ffn_down|attn_q|attn_k)\.weight$"),
    "MLP+VO-VP": re.compile(r"^blk\.\d+\.(ffn_gate|ffn_up|ffn_down|attn_v|attn_output)\.weight$"),
    "RS-VP":     re.compile(r"^blk\.\d+\.(ffn_down|attn_output)\.weight$"),
    "Asym-VP":   re.compile(r"^blk\.\d+\.(ffn_gate|ffn_up|ffn_down|attn_q|attn_k|attn_v|attn_output)\.weight$"),
}

_TO_FLOAT_CPU = C.CFUNCTYPE(None, C.c_void_p, C.POINTER(C.c_float), C.c_int64)


class _GgmlTypeTraits(C.Structure):
    _fields_ = [
        ("type_name", C.c_char_p),
        ("blck_size", C.c_int64),
        ("blck_size_interleave", C.c_int64),
        ("type_size", C.c_size_t),
        ("is_quantized", C.c_bool),
        ("to_float", C.c_void_p),
        ("from_float_ref", C.c_void_p),
    ]


def bf16_to_f32_flat(raw_u8: np.ndarray) -> np.ndarray:
    u16 = raw_u8.view(np.uint16).astype(np.uint32)
    return (u16 << 16).view(np.float32)


def make_dequantizer(codec: str, ggml_bin_dir: Path | None):
    """Return a callable dequant(raw_u8, n_elems) -> float32 ndarray.

    Uses llama.cpp's libggml-base when --ggml-bin-dir / GGML_BIN_DIR is supplied;
    otherwise falls back to gguf.dequantize (if installed and codec is supported).
    """
    spec = CODEC_SPECS[codec]
    bin_dir = ggml_bin_dir or (Path(os.environ["GGML_BIN_DIR"]) if "GGML_BIN_DIR" in os.environ else None)
    if bin_dir is not None:
        lib = None
        for cand in ("libggml-base.so", "libggml-base.dylib", "ggml-base.dll"):
            p = bin_dir / cand
            if p.exists():
                lib = C.CDLL(str(p))
                break
        if lib is None:
            raise FileNotFoundError(f"libggml-base not found in {bin_dir}")
        lib.ggml_get_type_traits.argtypes = [C.c_int]
        lib.ggml_get_type_traits.restype = C.POINTER(_GgmlTypeTraits)
        traits = lib.ggml_get_type_traits(spec["ggml_id"]).contents
        fn = _TO_FLOAT_CPU(traits.to_float)

        def _deq_ctypes(raw_u8: np.ndarray, n_elems: int) -> np.ndarray:
            arr = np.ascontiguousarray(raw_u8, dtype=np.uint8)
            out = np.empty(n_elems, dtype=np.float32)
            fn(arr.ctypes.data, out.ctypes.data_as(C.POINTER(C.c_float)), n_elems)
            return out

        return _deq_ctypes

    import gguf

    qtype = getattr(gguf.GGMLQuantizationType, codec)

    def _deq_gguf(raw_u8: np.ndarray, n_elems: int) -> np.ndarray:
        return gguf.dequantize(np.ascontiguousarray(raw_u8, dtype=np.uint8), qtype).reshape(n_elems).astype(np.float32)

    return _deq_gguf


def compute_superblock_vp_alpha(
    w_bf: np.ndarray,
    w_hat: np.ndarray,
    target_rho: float,
    clip_lo: float,
    clip_hi: float,
) -> tuple[np.ndarray, dict[str, int]]:
    """Compute Algorithm 1 per-superblock scale multipliers alpha_b = clip(target * ||w|| / ||w_hat||, lo, hi)."""
    w64 = w_bf.astype(np.float64, copy=False)
    wh64 = w_hat.astype(np.float64, copy=False)
    norm_w = np.sqrt(np.sum(w64 * w64, axis=-1))
    norm_wh = np.sqrt(np.sum(wh64 * wh64, axis=-1))

    zero_w = int(np.sum(norm_w == 0.0))
    zero_wh = int(np.sum(norm_wh == 0.0))

    raw_alpha = np.where(norm_wh > 1e-12, (target_rho * norm_w) / np.maximum(norm_wh, 1e-12), 1.0)
    clip_lo_cnt = int(np.sum(raw_alpha < clip_lo))
    clip_hi_cnt = int(np.sum(raw_alpha > clip_hi))
    alpha = np.clip(raw_alpha, clip_lo, clip_hi)
    return alpha, {
        "superblocks": int(alpha.size),
        "zero_w": zero_w,
        "zero_wh": zero_wh,
        "clip_lo": clip_lo_cnt,
        "clip_hi": clip_hi_cnt,
    }


def apply_fp16_superblock_scales(
    raw_blocks: np.ndarray,
    alpha: np.ndarray,
    d_slice: slice,
) -> np.ndarray:
    """Multiply the 2-byte FP16 superblock scale `d` in-place on a copy of raw_blocks (..., bb)."""
    patched = raw_blocks.copy()
    d_old = patched[..., d_slice].copy().view(np.float16).reshape(alpha.shape).astype(np.float64)
    d_new = np.clip(d_old * alpha, -65504.0, 65504.0).astype(np.float16)
    patched[..., d_slice] = d_new.view(np.uint8).reshape(alpha.shape + (2,))
    return patched


def patch_gguf_vp(
    bf16_path: Path,
    stock_path: Path,
    out_path: Path,
    codec: str,
    profile: str,
    target_mlp: float = 1.0,
    target_attn: float = 1.0,
    clip_lo: float | None = None,
    clip_hi: float | None = None,
    ggml_bin_dir: Path | None = None,
) -> dict:
    """Apply Algorithm 1 offline calibration-free per-superblock VP to a GGUF checkpoint."""
    import gguf

    spec = CODEC_SPECS[codec]
    qt_id = getattr(gguf.GGMLQuantizationType, codec)
    bb = spec["block_bytes"]
    d_slice = spec["d_slice"]
    lo = spec["clip"][0] if clip_lo is None else clip_lo
    hi = spec["clip"][1] if clip_hi is None else clip_hi
    dequant = make_dequantizer(codec, ggml_bin_dir)

    t0 = time.time()
    shutil.copyfile(stock_path, out_path)
    r_bf = gguf.GGUFReader(str(bf16_path), "r")
    r_st = gguf.GGUFReader(str(stock_path), "r")
    bf_map = {t.name: t for t in r_bf.tensors}
    base_ptr = r_st.data.ctypes.data

    pat = PROFILE_REGEXES[profile]
    re_mlp = re.compile(r"^blk\.\d+\.(ffn_gate|ffn_up|ffn_down)\.weight$")

    stats = {
        "codec": codec,
        "profile": profile,
        "clip": [lo, hi],
        "tensors_patched": 0,
        "superblocks": 0,
        "zero_w": 0,
        "zero_wh": 0,
        "clip_lo": 0,
        "clip_hi": 0,
    }
    with open(out_path, "r+b") as fw:
        for t in r_st.tensors:
            if t.tensor_type != qt_id or not pat.match(t.name):
                continue
            tb = bf_map.get(t.name)
            if tb is None or tb.tensor_type != gguf.GGMLQuantizationType.BF16:
                continue
            D = int(t.shape[0])
            rows = int(np.prod(t.shape[1:])) if len(t.shape) > 1 else 1
            if D % 256 != 0:
                continue
            M = D // 256
            tgt = target_mlp if re_mlp.match(t.name) else target_attn

            raw = np.array(t.data, dtype=np.uint8).reshape(rows, M, bb)
            w_bf = bf16_to_f32_flat(np.array(tb.data, dtype=np.uint8)).reshape(rows, M, 256)
            w_hat = dequant(raw.reshape(-1), rows * D).reshape(rows, M, 256)

            alpha, s = compute_superblock_vp_alpha(w_bf, w_hat, tgt, lo, hi)
            patched = apply_fp16_superblock_scales(raw, alpha, d_slice)

            abs_off = int(t.data.ctypes.data - base_ptr)
            fw.seek(abs_off)
            fw.write(patched.tobytes())

            stats["tensors_patched"] += 1
            for k in ("superblocks", "zero_w", "zero_wh", "clip_lo", "clip_hi"):
                stats[k] += s[k]

    stats["elapsed_sec"] = round(time.time() - t0, 2)
    return stats


def run_self_test() -> None:
    """Verify Algorithm 1 superblock norm restoration and exact byte-layout preservation on synthetic data."""
    rng = np.random.default_rng(42)
    rows, M, B = 16, 8, 256
    for codec, spec in CODEC_SPECS.items():
        bb = spec["block_bytes"]
        d_slice = spec["d_slice"]
        lo, hi = spec["clip"]

        w_bf = rng.standard_normal((rows, M, B)).astype(np.float32)
        # Simulate +3.3% stock fudge norm inflation with additive quantization noise
        fudge = 1.033
        noise = 0.08 * rng.standard_normal((rows, M, B)).astype(np.float32)
        w_hat = (fudge * w_bf + noise).astype(np.float32)

        raw = rng.integers(0, 256, size=(rows, M, bb), dtype=np.uint8)
        d0 = np.full((rows, M), 0.125, dtype=np.float16)
        raw[:, :, d_slice] = d0.view(np.uint8).reshape(rows, M, 2)

        alpha, s = compute_superblock_vp_alpha(w_bf, w_hat, 1.0, lo, hi)
        patched = apply_fp16_superblock_scales(raw, alpha, d_slice)

        # Verify all non-scale codeword payload bytes are 100% bit-identical
        mask = np.ones(bb, dtype=bool)
        mask[d_slice] = False
        assert np.array_equal(raw[:, :, mask], patched[:, :, mask]), f"{codec}: codeword bytes modified!"

        # Verify restored norm ratio rho -> 1.000 within FP16 scale precision (< 0.1%)
        d_new = patched[:, :, d_slice].copy().view(np.float16).reshape(rows, M).astype(np.float64)
        eff_mult = d_new / d0.astype(np.float64)
        w_rescaled = w_hat.astype(np.float64) * eff_mult[:, :, None]
        rho_before = float(np.sqrt(np.sum(w_hat.astype(np.float64) ** 2) / np.sum(w_bf.astype(np.float64) ** 2)))
        rho_after = float(np.sqrt(np.sum(w_rescaled ** 2) / np.sum(w_bf.astype(np.float64) ** 2)))
        assert abs(rho_after - 1.0) < 1e-3, f"{codec}: rho_after={rho_after}"
        print(
            f"  [PASS] {codec:<7s} (bb={bb:3d}, d={d_slice.start}:{d_slice.stop}, clip=[{lo},{hi}]) "
            f"| rho: {rho_before:.4f} -> {rho_after:.5f} | payload diff=0 bytes | blocks={s['superblocks']}"
        )
    print("Algorithm 1 self-test passed across all 3 codecs.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Algorithm 1: Calibration-Free Per-Superblock GGUF VP Patcher")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic unit self-test (no GGUF files required)")
    ap.add_argument("--bf16", type=Path, help="Reference BF16 GGUF path")
    ap.add_argument("--stock", type=Path, help="Stock quantized GGUF path")
    ap.add_argument("--out", type=Path, help="Output patched GGUF path")
    ap.add_argument("--codec", choices=list(CODEC_SPECS.keys()), default="IQ3_S")
    ap.add_argument("--profile", choices=list(PROFILE_REGEXES.keys()), default="All-VP")
    ap.add_argument("--target-mlp", type=float, default=1.0, help="Target Frobenius norm ratio for MLP projections")
    ap.add_argument("--target-attn", type=float, default=1.0, help="Target Frobenius norm ratio for Attention projections")
    ap.add_argument("--clip-lo", type=float, default=None, help="Lower clip on per-superblock alpha")
    ap.add_argument("--clip-hi", type=float, default=None, help="Upper clip on per-superblock alpha")
    ap.add_argument("--ggml-bin-dir", type=Path, default=None, help="Directory containing libggml-base shared library")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not (args.bf16 and args.stock and args.out):
        ap.error("--bf16, --stock, and --out are required unless --self-test is set.")

    t_attn = 1.015 if (args.profile == "Asym-VP" and args.target_attn == 1.0) else args.target_attn
    res = patch_gguf_vp(
        bf16_path=args.bf16,
        stock_path=args.stock,
        out_path=args.out,
        codec=args.codec,
        profile=args.profile,
        target_mlp=args.target_mlp,
        target_attn=t_attn,
        clip_lo=args.clip_lo,
        clip_hi=args.clip_hi,
        ggml_bin_dir=args.ggml_bin_dir,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
