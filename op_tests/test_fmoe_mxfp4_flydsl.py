# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""FlyDSL fused MXFP4 (a4w4) g1u1 silu MoE vs aiter's tuned 2-stage fused_moe and a torch reference."""

import argparse

import torch

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import fused_moe, fused_topk, moe_sorting
from aiter.ops.quant import fused_dynamic_mxfp4_quant_moe_sort, per_1x32_f4_quant
from aiter.ops.shuffle import shuffle_weight
from aiter.utility import fp4_utils

torch.set_default_device("cuda")


def _dq(q, s):
    """Dequantize MXFP4 [..., K/2] with e8m0 scales [prod(...), K/32] to f32 [..., K]."""
    v = fp4_utils.mxfp4_to_f32(q.view(torch.uint8))
    sc = fp4_utils.e8m0_to_f32(s.view(torch.uint8)).view(*v.shape[:-1], -1)
    return (v.view(*v.shape[:-1], -1, 32) * sc.unsqueeze(-1)).view(v.shape)


def make_case(token, E, topk, model_dim, inter_dim, seed=0):
    torch.manual_seed(seed)
    dtype = dtypes.bf16
    x = torch.randn((token, model_dim), dtype=dtype)
    w1 = torch.randn((E, 2 * inter_dim, model_dim), dtype=dtype) / 10
    w2 = torch.randn((E, model_dim, inter_dim), dtype=dtype) / 10
    score = torch.randn((token, E), dtype=dtype)
    topk_weights, topk_ids = fused_topk(x, score, topk, True)
    w1_q, w1_s = per_1x32_f4_quant(w1)  # [E, 2I, D/2], [E*2I, D/32]
    w2_q, w2_s = per_1x32_f4_quant(w2)  # [E, D, I/2], [E*D, I/32]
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
        "topk": topk,
        "model_dim": model_dim,
        "inter_dim": inter_dim,
    }


def torch_ref(c):
    """f32 reference with MXFP4-quantized X and h (as the a4w4 kernels see them)."""
    T_, D = c["x"].shape
    E, I = c["E"], c["inter_dim"]
    xq, xs = per_1x32_f4_quant(c["x"])
    x = _dq(xq, xs)
    out = torch.zeros((T_, D), dtype=torch.float32)
    for e in range(E):
        tok, slot = torch.nonzero(c["topk_ids"] == e, as_tuple=True)
        if tok.numel() == 0:
            continue
        w1 = _dq(c["w1_q"][e], c["w1_s"].view(E, -1)[e])
        w2 = _dq(c["w2_q"][e], c["w2_s"].view(E, -1)[e])
        gu = x[tok] @ w1.t()
        h = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
        hq, hs = per_1x32_f4_quant(h)
        h = _dq(hq, hs)
        out.index_add_(
            0, tok, (h @ w2.t()) * c["topk_weights"][tok, slot].unsqueeze(-1)
        )
    return out.to(dtypes.bf16)


def run_aiter(c):
    """The whole op as aiter dispatches it: sort, X quant + scale sort, stage1, stage2."""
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


def aiter_kernels(c):
    """Per-stage launch callables captured from one fused_moe call (stage1, stage2 only)."""
    calls = []
    aiter.fused_moe.kernel_bench_callable = calls
    try:
        run_aiter(c)
    finally:
        aiter.fused_moe.kernel_bench_callable = None
    return calls


def sq_rows(sq):
    """The sorting block of a sort_quant result."""
    return sq[0].shape[0] // sq[2].shape[0]


def sort_quant(c, block_m=64):
    """Our front end: moe_sorting (zeroes the output), then the X quant with the
    sorted scale shuffle, as fused_moe runs it."""
    sti, sw, sei, nvi, out = moe_sorting(
        c["topk_ids"], c["topk_weights"], c["E"], c["model_dim"], dtypes.bf16, block_m
    )
    xq, xs = fused_dynamic_mxfp4_quant_moe_sort(
        c["x"],
        sorted_ids=sti,
        num_valid_ids=nvi,
        token_num=c["x"].shape[0],
        topk=c["topk"],
        block_size=block_m,
        sorted_weights=sw,
        num_experts_upper_bound=c["E"],
    )
    return sti, sw, sei, nvi, out, xq, xs


def run_kernel(c, sq, slices=None, admit=0, **kw):
    """The fused kernel alone, on a prepared sort + quant (``out`` re-zeroed)."""
    from aiter.ops.flydsl.fmoe_mxfp4 import fmoe_mxfp4_g1u1_flydsl

    sti, sw, sei, nvi, out, xq, xs = sq
    out.zero_()
    kw.setdefault("rows", sq_rows(sq))
    kw.setdefault("topk", c["topk"])
    return fmoe_mxfp4_g1u1_flydsl(
        out,
        xq,
        c["w1_sh"],
        c["w2_sh"],
        sti,
        sw,
        sei,
        nvi,
        xs,
        c["w1_ss"],
        c["w2_ss"],
        slices=slices,
        admit=admit,
        **kw,
    )


def run_flydsl(c, slices=None, admit=0, **kw):
    """End to end: sort, quant + scale sort, fused kernel."""
    from aiter.ops.flydsl.fmoe_mxfp4 import fmoe_mxfp4_g1u1_flydsl

    sti, sw, sei, nvi, out, xq, xs = sort_quant(c, kw.get("rows", 64))
    kw.setdefault("topk", c["topk"])
    return fmoe_mxfp4_g1u1_flydsl(
        out,
        xq,
        c["w1_sh"],
        c["w2_sh"],
        sti,
        sw,
        sei,
        nvi,
        xs,
        c["w1_ss"],
        c["w2_ss"],
        slices=slices,
        admit=admit,
        **kw,
    )


def report(name, out, ref):
    """rel-RMS and max error in bf16 ULPs of the reference absmax."""
    out, ref = out.float(), ref.float()
    ulp = 2.0 ** (torch.floor(torch.log2(ref.abs().max())).item() - 7)
    err = (out - ref).abs().max().item()
    rel = ((out - ref).norm() / ref.norm()).item()
    ok = rel <= 2e-2 and torch.isfinite(out).all().item()
    print(
        f"[check] {name}: rel-RMS {rel:.4e}, max err {err:.4g} = {err / ulp:.2f} ULPs {'ok' if ok else 'FAILED'}"
    )
    return ok


def time_pair(fns, rounds=21, iters=20, warmup=3):
    """Paired alternating rounds with CUDA events; returns per-fn list of per-launch us."""
    for f in fns:
        for _ in range(warmup):
            f()
    torch.cuda.synchronize()
    res = [[] for _ in fns]
    for r in range(rounds):
        order = list(range(len(fns)))
        if r % 2:
            order.reverse()
        for i in order:
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            s.record()
            for _ in range(iters):
                fns[i]()
            e.record()
            e.synchronize()
            res[i].append(s.elapsed_time(e) * 1000 / iters)
    return res


def med(x):
    return sorted(x)[len(x) // 2]


# (T, E, topk, model_dim, inter_dim); a4w4 Silu rows tuned in aiter/configs/model_configs
ROWS = {
    "small": (128, 8, 2, 1024, 256),
    "ds_4k": (4096, 256, 8, 7168, 256),  # dsv3_fp4 (DeepSeek-R1 MXFP4, TP8)
    "ds_8k": (8192, 256, 8, 7168, 256),
    "ds_16k": (16384, 256, 8, 7168, 256),
    "ds_shared_16k": (16384, 257, 9, 7168, 256),
    "ds_tp4_16k": (16384, 256, 8, 7168, 512),
    "ds_ep8_16k": (16384, 33, 8, 7168, 2048),
    "kimik2_16k": (16384, 384, 8, 7168, 256),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", nargs="*", default=["small"])
    p.add_argument("--shape", type=int, nargs=5, help="T E topk model_dim inter_dim")
    p.add_argument("--mode", choices=["check", "bench", "baseline"], default="check")
    p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--slices", type=int, help="column slices per tile")
    p.add_argument("--admit", type=int, default=0, help="down admission, grid/16")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tile-rows", type=int, default=64, choices=[64, 128])
    p.add_argument("--turn-n", type=int, choices=[128, 256])
    p.add_argument("--ring", type=int, choices=[2, 4])
    p.add_argument(
        "--stored", type=int, default=0, help="slots stored to partials, then reduced"
    )
    p.add_argument("--occ", type=int, default=1, choices=[1, 2], help="WGs per CU")
    p.add_argument(
        "--ws",
        type=int,
        default=0,
        choices=[0, 1, 2],
        help="1 output waves, 2 ping-pong",
    )
    a = p.parse_args()
    kw = {
        "rows": a.tile_rows,
        "turn_n": a.turn_n,
        "ring": a.ring,
        "stored": a.stored,
        "occ": a.occ,
        "ws": a.ws,
    }
    rows = {"custom": tuple(a.shape)} if a.shape else {r: ROWS[r] for r in a.rows}
    for name, shape in rows.items():
        c = make_case(*shape, seed=a.seed)
        ref = torch_ref(c) if shape[0] * shape[2] <= 4096 * 8 else None
        o_ai = run_aiter(c).clone()
        if ref is not None:
            report(f"{name} aiter vs ref", o_ai, ref)
        if a.mode == "baseline":
            calls = aiter_kernels(c)
            fns = [lambda c=c: run_aiter(c)] + [f for _, f in calls]
            t = time_pair(fns, rounds=a.rounds)
            parts = ", ".join(f"{n} {med(x):.1f}" for (n, _), x in zip(calls, t[1:]))
            print(
                f"[baseline] {name} {shape}: fused_moe end-to-end {med(t[0]):.1f} us ({parts} us)"
            )
            continue
        o_fly = run_flydsl(c, a.slices, a.admit, **kw).clone()
        if ref is not None:
            report(f"{name} flydsl vs ref", o_fly, ref)
        report(f"{name} flydsl vs aiter", o_fly, o_ai)
        if a.mode == "bench":
            sq = sort_quant(c, a.tile_rows)
            calls = aiter_kernels(c)
            fns = [
                lambda c=c: run_aiter(c),
                lambda c=c: run_flydsl(c, a.slices, a.admit, **kw),
                lambda c=c, sq=sq: run_kernel(c, sq, a.slices, a.admit, **kw),
            ] + [f for _, f in calls]
            t = time_pair(fns, rounds=a.rounds)
            ratios = sorted(f / s for f, s in zip(t[1], t[0]))
            wins = sum(r < 1 for r in ratios)
            stages = sum(med(x) for x in t[3:])
            print(
                f"[bench] {name} {shape}: aiter {med(t[0]):.1f} us, flydsl {med(t[1]):.1f} us, "
                f"paired median {100 * (ratios[len(ratios) // 2] - 1):+.2f}% "
                f"(flydsl faster {wins}/{len(ratios)}); kernel {med(t[2]):.1f} us "
                f"vs aiter stages {stages:.1f} us"
            )


if __name__ == "__main__":
    main()
