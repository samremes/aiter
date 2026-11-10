# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""prod=aiter: aiter's two-stage a4w4 MXFP4 MoE writing unreduced partials P[T, k, D].

Checks P (per slot and summed over slots) against an fp32 oracle (dequantized MXFP4
weights; X and h quantized to MXFP4 as the a4w4 kernels see them) and the slot sum
against stock ``fused_moe``. Times the producer against stock ``fused_moe`` (which
includes the top-k reduce) and the stage launches alone, in paired interleaved rounds.

    python op_tests/tp_sdma_producer_aiter_test.py -s 2047,256,8,7168,256 16384,256,8,7168,256
"""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import fused_moe, fused_topk
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.utility import fp4_utils

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950"]
REL_RMS_MAX = 2e-2  # plan 9.1: producer P vs the fp32 oracle at the a4w4 tolerance


def _quant(x):
    from aiter.ops.quant import per_1x32_f4_quant

    return per_1x32_f4_quant(x)


def _dq(q, s):
    """Dequantize MXFP4 [..., K/2] with e8m0 scales [prod(...), K/32] to f32 [..., K]."""
    v = fp4_utils.mxfp4_to_f32(q.view(torch.uint8))
    sc = fp4_utils.e8m0_to_f32(s.view(torch.uint8)).view(*v.shape[:-1], -1)
    return (v.view(*v.shape[:-1], -1, 32) * sc.unsqueeze(-1)).view(v.shape)


def make_case(T, E, topk, D, I, seed=0):
    torch.manual_seed(seed)
    x = torch.randn((T, D), dtype=dtypes.bf16)
    w1 = torch.randn((E, 2 * I, D), dtype=dtypes.bf16) / 10
    w2 = torch.randn((E, D, I), dtype=dtypes.bf16) / 10
    score = torch.randn((T, E), dtype=dtypes.bf16)
    topk_weights, topk_ids = fused_topk(x, score, topk, True)
    w1_q, w1_s = _quant(w1)
    w2_q, w2_s = _quant(w2)
    del w1, w2
    return {
        "x": x,
        "w1_q": w1_q,
        "w1_s": w1_s,
        "w2_q": w2_q,
        "w2_s": w2_s,
        "w1_sh": shuffle_weight(w1_q, (16, 16)),
        "w2_sh": shuffle_weight(w2_q, (16, 16)),
        "w1_ss": fp4_utils.e8m0_shuffle(w1_s),
        "w2_ss": fp4_utils.e8m0_shuffle(w2_s),
        "topk_weights": topk_weights,
        "topk_ids": topk_ids,
        "E": E,
        "I": I,
    }


def run_torch_p(c):
    """fp32 oracle P[T, k, D] = w[t, s] * (q(h) @ W2[e].T), h = silu(g) * u of q(X) @ W1[e].T."""
    T, D = c["x"].shape
    k, E, I = c["topk_ids"].shape[1], c["E"], c["I"]
    xq, xs = _quant(c["x"])
    x = _dq(xq, xs)
    p = torch.zeros((T, k, D), dtype=torch.float32)
    for e in range(E):
        tok, slot = torch.nonzero(c["topk_ids"] == e, as_tuple=True)
        if tok.numel() == 0:
            continue
        w1 = _dq(c["w1_q"][e], c["w1_s"].view(E, -1)[e])
        w2 = _dq(c["w2_q"][e], c["w2_s"].view(E, -1)[e])
        gu = x[tok] @ w1.t()
        h = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
        hq, hs = _quant(h)
        p[tok, slot] = (_dq(hq, hs) @ w2.t()) * c["topk_weights"][tok, slot, None]
    return p


def run_stock(c):
    return fused_moe(
        c["x"],
        c["w1_sh"],
        c["w2_sh"],
        c["topk_weights"],
        c["topk_ids"],
        w1_scale=c["w1_ss"],
        w2_scale=c["w2_ss"],
        quant_type=QuantType.per_1x32,
        activation=ActivationType.Silu,
    )


def run_producer(c, p_dtype="bf16", out=None, layout="token"):
    from aiter.ops.flydsl.tp_sdma.producer_aiter import produce_p_aiter

    return produce_p_aiter(
        c["x"],
        c["w1_sh"],
        c["w2_sh"],
        c["w1_ss"],
        c["w2_ss"],
        c["topk_ids"],
        c["topk_weights"],
        p_dtype=p_dtype,
        layout=layout,
        out=out,
    )


def capture_stages(fn):
    """The stage-1 / stage-2 launch callables of one fused_moe-style call."""
    calls = []
    aiter.fused_moe.kernel_bench_callable = calls
    try:
        fn()
    finally:
        aiter.fused_moe.kernel_bench_callable = None
    return dict(calls)


def rel_rms(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def time_paired(fns, rounds, iters, warmup=3):
    """Paired rounds, order reversed every other round; per-launch us medians."""
    for f in fns.values():
        for _ in range(warmup):
            f()
    torch.cuda.synchronize()
    res = {n: [] for n in fns}
    names = list(fns)
    for r in range(rounds):
        for n in names if r % 2 == 0 else names[::-1]:
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                fns[n]()
            e.record()
            e.synchronize()
            res[n].append(s.elapsed_time(e) * 1000 / iters)
    return {n: sorted(v)[len(v) // 2] for n, v in res.items()}


@benchmark()
def test_producer_aiter(T, E, topk, D, I, p_dtype, layout, rounds, iters):
    from aiter.ops.flydsl.moe_kernels import _run_moe_reduction
    from aiter.ops.flydsl.tp_sdma.producer_aiter import (
        alloc_p,
        last_selection,
        launch_gemm2,
        p_to_token_f32,
    )

    c = make_case(T, E, topk, D, I)
    ret = {"gfx": get_gfx()}
    try:
        p_buf = alloc_p(T, topk, D, p_dtype, layout=layout, num_experts=E)
        p = run_producer(c, p_dtype, out=p_buf, layout=layout)
    except NotImplementedError as e:
        ret["status"] = f"n/a: {e}"
        ret["accuracy ok"] = True
        return ret
    torch.cuda.synchronize()

    p_ref = run_torch_p(c)
    o_ref = p_ref.sum(dim=1)
    o_stock = run_stock(c).float()
    ret["stock vs oracle relRMS"] = rel_rms(o_stock, o_ref)

    ret["stage1"] = last_selection["stage1"]
    ret["stage2 tuned"] = last_selection["stage2_tuned"]
    ret["stage2 P"] = last_selection["stage2_p"]

    p32 = p_to_token_f32(p, c["topk_weights"])
    if p_dtype == "fp8_1x32":
        # Same buffer through aiter's own fp8 route-out reduce: pins our reading
        # of the row layout (values, e8m0 scales, deferred weights).
        o_aiter_red = torch.empty((T, D), dtype=dtypes.bf16)
        _run_moe_reduction(
            p.raw,
            o_aiter_red,
            T,
            topk,
            D,
            is_fp8=True,
            topk_weights=c["topk_weights"],
            fp8_scale_blk=32,
            fp8_pitch_align=64,
        )
        ret["P sum vs aiter fp8 reduce relRMS"] = rel_rms(p32.sum(1), o_aiter_red)
    assert torch.isfinite(p32).all(), "non-finite P"
    o_p = p32.sum(dim=1)
    ret["P slot vs oracle relRMS"] = rel_rms(p32, p_ref)
    ret["P sum vs oracle relRMS"] = rel_rms(o_p, o_ref)
    ret["P sum vs stock relRMS"] = rel_rms(o_p, o_stock)
    ret["P sum vs stock err"] = checkAllclose(
        o_stock, o_p, rtol=1e-2, atol=1e-2, msg=f"P sum vs fused_moe ({p_dtype})"
    )
    ret["P sum vs oracle err"] = checkAllclose(
        o_ref, o_p, rtol=1e-2, atol=1e-2, msg=f"P sum vs fp32 oracle ({p_dtype})"
    )
    ret["accuracy ok"] = (
        ret["P slot vs oracle relRMS"] <= REL_RMS_MAX
        and ret["P sum vs oracle relRMS"] <= REL_RMS_MAX
    )
    del p_ref, o_ref, p32

    # Launch callables: stock (stage 2 includes the top-k reduce) and ours.
    stock_st = capture_stages(lambda: run_stock(c))
    prod_st = capture_stages(lambda: run_producer(c, p_dtype, p_buf, layout))
    candidates = {
        "producer": lambda: run_producer(c, p_dtype, p_buf, layout),
        "fused_moe": lambda: run_stock(c),
        "stock s1": stock_st["stage1"],
        "stock s2+reduce": stock_st["stage2"],
        "prod s1": prod_st["stage1"],
        "prod s2 P": prod_st["stage2"],
    }
    s2 = stock_st["stage2"]
    if "_scatter" in ret["stage2 tuned"] and layout == "token":
        # Stock stage-2 GEMM alone: unweighted sorted-order rows, no reduce.
        scratch = torch.empty((s2.args[0].shape[0], D), dtype=dtypes.bf16)
        candidates["stock s2 scatter-GEMM"] = lambda: launch_gemm2(
            ret["stage2 tuned"], s2.args, s2.keywords, scratch
        )

    flops = 2 * T * topk * 3 * I * D
    nbytes = p_buf.numel() * p_buf.element_size()
    for name, fn in candidates.items():
        _, us = run_perftest(fn, num_iters=10, num_warmup=2)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
    med = time_paired(candidates, rounds, iters)
    for name, us in med.items():
        ret[f"{name} paired us"] = us
    ret["s1+s2 P paired us"] = med["prod s1"] + med["prod s2 P"]
    ret["s1+s2 stock paired us"] = med["stock s1"] + med["stock s2+reduce"]
    aiter.logger.info(
        "[tp_sdma prod=aiter] %s",
        {k: (round(v, 5) if isinstance(v, float) else v) for k, v in ret.items()},
    )
    return ret


SHAPES = {
    "ds_odd": (2047, 256, 8, 7168, 256),
    "ds_8k": (8192, 256, 8, 7168, 256),
    "ds_16k": (16384, 256, 8, 7168, 256),
    "q38_16k": (16384, 512, 10, 8192, 256),
}


def main():
    if get_gfx() not in SUPPORTED_GFX:
        aiter.logger.warning("prod=aiter unsupported on %s; skipping", get_gfx())
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="prod=aiter partials producer (T E topk D I)",
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[SHAPES[n] for n in ("ds_odd", "ds_8k", "ds_16k", "q38_16k")],
        help="T,E,topk,model_dim,inter_dim; e.g. -s 16384,256,8,7168,256",
    )
    parser.add_argument(
        "-p", "--p_dtype", nargs="*", default=["bf16"], choices=["bf16", "fp8_1x32"]
    )
    parser.add_argument(
        "-l", "--layout", nargs="*", default=["token"], choices=["token", "sorted"]
    )
    parser.add_argument("-r", "--rounds", type=int, nargs="*", default=[11])
    parser.add_argument("-i", "--iters", type=int, nargs="*", default=[10])
    args = parser.parse_args()

    df = []
    for p_dtype, layout, shape, rounds, iters in itertools.product(
        args.p_dtype, args.layout, args.shape, args.rounds, args.iters
    ):
        df.append(test_producer_aiter(*shape, p_dtype, layout, rounds, iters))
    df = pd.DataFrame(df)
    aiter.logger.info("prod=aiter summary (markdown):\n%s", df.to_markdown(index=False))
    bad = df[~df["accuracy ok"]]
    if len(bad):
        raise SystemExit(f"{len(bad)} rows exceed relRMS {REL_RMS_MAX}")


if __name__ == "__main__":
    main()
