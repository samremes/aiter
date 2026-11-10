# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Runtime correctness of the TP combine (``aiter.ops.flydsl.tp_sdma.combine``).

``python3`` this file:

1. single GPU: the wire codec round trip (``kernels/tp_sdma/codec.py``) vs a
   replica of the stock QuickReduce INT4 codec, SQNR >= stock - 0.5 dB;
2. TP2/TP4/TP8 (spawn per rank): synthetic stored partials with realistic
   magnitudes and outliers, for an all-pairs subset of the knob values. Each
   case is checked against an fp32 oracle (fp32 top-k sum, fp32 rank sum,
   fp32 add + RMSNorm) with the plan section 9.1 bound: relRMS(ours - oracle)
   <= 1.25 x relRMS(stock - oracle) for ``out``, ``residual_out`` and the
   dequantized MXFP4, no NaN/Inf, 99.99th-percentile |err| <= 4 x stock. Stock
   is bf16(fp32 top-k sum) -> FlyDSL ``QuickAllReduceInt4`` (+ its fused
   RMSNorm at hidden 8192, else a bf16 add + RMSNorm) -> ``per_1x32_f4_quant_hip``.
   MXFP4 bytes are also compared bit for bit with ``per_1x32_f4_quant_hip`` of
   our own bf16 ``out``. Inboxes start NaN-filled; each case runs twice so
   both epoch parities are used.

Lossy inputs (``p_dtype=fp8_1x32``, ``out=int16_atomic``) are made from the
same partials, so the oracle and stock are unchanged.
"""

import argparse
import itertools
import json
import os
import random
import sys
from multiprocessing import Pool, freeze_support, set_start_method

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

import aiter
from aiter.dist.utils import (
    get_distributed_init_method,
    get_ip,
    get_open_port,
)
from aiter.jit.utils.chip_info import get_gfx_runtime

set_start_method("spawn", force=True)

try:
    ARCH = get_gfx_runtime()
except (KeyError, RuntimeError):
    ARCH = None
SUPPORTED_ARCHS = ("gfx950",)
BOUND = 1.25
P9999_RATIO = 4.0
CODEC_SLACK_DB = 0.5
EPS = 1e-6

# --------------------------------------------------------------------------
# codec round trip (single GPU)


def _make_codec_kernel(wire):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import gpu
    from flydsl.expr.typing import Int32, Int64, Stream, T

    from aiter.ops.flydsl.kernels.tp_sdma import codec
    from aiter.ops.flydsl.kernels.tp_sdma.xport import rsrc

    BB = codec.block_bytes(wire)

    @flyc.kernel(known_block_size=[256, 1, 1])
    def tp_codec_roundtrip(x_ptr: Int64, buf_ptr: Int64, y_ptr: Int64, nblk: Int32):
        tid = fx.Int32(gpu.thread_id("x"))
        bid = fx.Int32(gpu.block_id("x"))
        xr, yr = rsrc(x_ptr), rsrc(y_ptr)
        # Exact size: masked lanes store to an out-of-range offset.
        br = rsrc(buf_ptr, fx.Int64(nblk) * fx.Int64(BB))
        so = bid * fx.Int32(2048 * 4)
        v0 = fx.Vector(codec._ld(xr, tid * fx.Int32(32), so, T.vec(4, T.f32)))
        v1 = fx.Vector(
            codec._ld(xr, tid * fx.Int32(32) + fx.Int32(16), so, T.vec(4, T.f32))
        )
        pkt = codec.encode(wire, fx.Vector(v0.shuffle(v1, list(range(8)))))
        codec.store(wire, pkt, br, bid * fx.Int32(BB), tid)
        fx.rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        y = codec.decode(wire, codec.load(wire, br, bid * fx.Int32(BB), tid))
        codec._st(y.shuffle(y, [0, 1, 2, 3]), yr, tid * fx.Int32(32), so)
        codec._st(y.shuffle(y, [4, 5, 6, 7]), yr, tid * fx.Int32(32) + fx.Int32(16), so)

    @flyc.jit
    def launch(
        x_ptr: Int64,
        buf_ptr: Int64,
        y_ptr: Int64,
        nblk: Int32,
        stream: Stream = Stream(None),  # noqa: B008
    ):
        tp_codec_roundtrip(x_ptr, buf_ptr, y_ptr, nblk).launch(
            grid=(nblk, 1, 1), block=(256, 1, 1), stream=stream
        )

    launch.func.__name__ = f"tp_codec_roundtrip_{wire}"
    return launch


def stock_qr_codec(x: torch.Tensor) -> torch.Tensor:
    """Replica of the FlyDSL QR INT4 codec (fp16 math, signed E4M3, bias 7)."""
    g = x.view(-1, 16).to(torch.float16)
    mx, mn = g.max(1).values, g.min(1).values
    ext = torch.where(mx.abs() > mn.abs(), mx, mn).float()
    bits = ext.abs().view(torch.int32)
    e = ((bits >> 23) & 255) - 127
    m3 = ((bits & 0x7FFFFF) + (1 << 19)) >> 20
    carry = m3 == 8
    e = e + carry.int()
    m3 = torch.where(carry, 0, m3)
    e4 = e + 7
    ovf = e4 > 15
    m3 = torch.where(ovf, 7, m3)
    e4 = torch.where(e4 < 0, 0, torch.where(ovf, 15, e4))
    mag = (((e4 + 120) << 23) | (m3 << 20)).view(torch.float32)
    dec = torch.where(ext == 0, 0.0, torch.where(ext < 0, -mag, mag))
    d = dec * -0.125
    enc = (1.0 / (d + 1e-7)).to(torch.float16)
    q = torch.clamp(torch.round((g * enc[:, None]).float()), -8, 7).to(torch.float16)
    return (q * d.to(torch.float16)[:, None]).float().view_as(x)


def sqnr_db(got, ref):
    return float(10 * torch.log10((ref * ref).mean() / ((got - ref) ** 2).mean()))


def run_codec_check():
    from flydsl.expr.typing import Int32, Int64, Stream

    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
    from aiter.ops.flydsl.kernels.tp_sdma import codec

    nblk = 2048
    gen = torch.Generator().manual_seed(7)
    n = nblk * 2048
    fills = {
        "normal": torch.randn(n, generator=gen) * 0.1,
        "small": torch.randn(n, generator=gen) * 1e-3,
        "outlier": torch.randn(n, generator=gen)
        * 0.1
        * torch.where(torch.rand(n, generator=gen) < 1e-3, 300.0, 1.0),
        "large": torch.randn(n, generator=gen) * 200.0,
    }
    rows, fails = [], []
    for wire in codec.WIRES:
        launch = _make_codec_kernel(wire)
        for name, x in fills.items():
            xd = x.bfloat16().float().cuda()
            buf = torch.full(
                (nblk * codec.block_bytes(wire),),
                0xFF,
                dtype=torch.uint8,
                device="cuda",
            )
            y = torch.empty_like(xd)
            _run_compiled(
                launch,
                Int64(xd.data_ptr()),
                Int64(buf.data_ptr()),
                Int64(y.data_ptr()),
                Int32(nblk),
                Stream(torch.cuda.current_stream()),
            )
            torch.cuda.synchronize()
            ours = sqnr_db(y, xd)
            if wire == "int4":
                stock = sqnr_db(stock_qr_codec(xd), xd)
                if not ours >= stock - CODEC_SLACK_DB:
                    fails.append(
                        f"{wire}/{name}: {ours:.2f} dB < stock {stock:.2f} - 0.5"
                    )
            else:
                stock = float("inf")
                if not torch.equal(y, xd):
                    fails.append(f"bf16/{name}: passthrough not exact")
            rows.append(
                {"wire": wire, "fill": name, "sqnr_db": ours, "stock_db": stock}
            )
    return rows, fails


# --------------------------------------------------------------------------
# multi-rank cases


def make_partials(T, k, D, rank, fill, device):
    """Per-(token, slot) partials with routing weights folded in (fp32)."""
    gen = torch.Generator(device=device).manual_seed(4242 + 97 * rank + T + k + D)
    colg = torch.Generator(device=device).manual_seed(11 + D)
    col = torch.exp(0.5 * torch.randn(D, generator=colg, device=device))
    col[torch.randint(0, D, (4,), generator=colg, device=device)] *= 30.0
    wts = torch.softmax(torch.randn(T, k, 1, generator=gen, device=device), dim=1)
    y = torch.randn(T, k, D, generator=gen, device=device) * col * 0.3
    if fill == "outlier":
        spike = torch.rand(T, k, D, generator=gen, device=device) < 1e-4
        y = torch.where(spike, y * 50.0, y)
    elif fill == "small":
        y = y * 1e-2
    return (y * wts).to(torch.bfloat16)


def make_residual(T, D, device):
    gen = torch.Generator(device=device).manual_seed(99 + T + D)
    r = torch.randn(T, D, generator=gen, device=device) * 0.5
    r[:, :2] *= 20.0
    w = 1.0 + 0.2 * torch.randn(D, generator=gen, device=device)
    return r.to(torch.bfloat16), w.to(torch.bfloat16)


def to_fp8_1x32(p):
    T, k, D = p.shape
    x = p.float().view(T, k, D // 32, 32)
    amax = x.abs().amax(-1, keepdim=True).clamp_min(2.0**-120)
    e = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
    q = (x / torch.exp2(e)).to(torch.float8_e4m3fn)
    return q.view(T, k, D), (e.squeeze(-1) + 127).to(torch.uint8)


def to_int16_pairs(p):
    k = p.shape[1]
    x = p.float()
    sc = (x.sum(1).abs().amax(0) * 1.5 + x.abs().amax((0, 1)) * k) / 32000.0
    sc = sc.clamp_min(1e-30)
    q = torch.round(x / sc).sum(1).to(torch.int64)  # [T, D], |q| < 32768
    u = q[:, 1::2] * 65536 + q[:, 0::2]
    u = ((u + 2**31) % 2**32 - 2**31).to(torch.int32)
    return u.contiguous(), sc.contiguous()


def rmsnorm(x, w, gemma):
    wf = w.float() + (1.0 if gemma else 0.0)
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * wf


def mx_unshuffle_index(T, D, device):
    """Flat index of (row, group) in the shuffled e8m0 buffer (``[T, D/32]``)."""
    from aiter.ops.flydsl.kernels.tp_sdma.combine import mxfp4_scale_shape

    sn = mxfp4_scale_shape(1, D)[1]
    x = torch.arange(T, device=device)[:, None]
    g = torch.arange(D // 32, device=device)[None, :]
    return (
        (x // 32) * 32 * sn
        + (x % 16) * 4
        + (x % 32) // 16
        + (g // 8) * 256
        + (g % 4) * 64
        + ((g % 8) // 4) * 2
    )


def mx_dequant(xq, xs, T, D):
    from aiter.utility.fp4_utils import mxfp4_to_f32

    vals = mxfp4_to_f32(xq.view(torch.uint8)[:T]).view(T, D // 32, 32)
    e = (
        xs.view(torch.uint8)
        .view(-1)[mx_unshuffle_index(T, D, xq.device)]
        .to(torch.int32)
    )
    scale = torch.exp2((e - 127).float())
    return (vals * scale[..., None]).view(T, D)


def decode_wire(packed, wire, nelem):
    """Torch decoder of the combine wire format (independent of the kernel)."""
    from aiter.ops.flydsl.kernels.tp_sdma import codec

    bb = codec.block_bytes(wire)
    nblk = packed.numel() // bb
    if nblk * 2048 < nelem:
        raise ValueError("packed buffer shorter than the payload")
    blk = packed[: nblk * bb].view(nblk, bb)
    if wire == "bf16":
        return blk.contiguous().view(torch.bfloat16).float().view(-1)
    words = blk[:, :1024].contiguous().view(torch.int32).view(nblk, 256)
    gb = blk[:, 1024:1152].to(torch.int32)
    ew = blk[:, 1152:1168].contiguous().view(torch.int32)
    e = (gb >> 3) & 15
    m = gb & 7
    mag = (((e + ew.repeat_interleave(32, 1) - 18) << 23) | (m << 20)).view(
        torch.float32
    )
    d = torch.where((gb & 0x80) != 0, mag, -mag)  # [nblk, 128]
    sh = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
    nib = (words[..., None] >> sh) & 15  # [nblk, 256, 8]
    q = (nib - 8).float().view(nblk, 128, 16)
    return (q * d[..., None]).view(-1)


def rel(a, ref):
    return float((a.float() - ref).norm() / ref.norm())


def p9999(a, ref):
    err = (a.float() - ref).abs().view(-1)
    n = err.numel()
    kth = max(1, round(n * 0.9999))
    return float(err.kthvalue(min(kth, n)).values)


def _run_rank(rank, tp, init_method, cases, nan_fill):
    import torch.distributed as dist

    from aiter.ops.flydsl.quick_allreduce_int4 import QuickAllReduceInt4
    from aiter.ops.flydsl.tp_sdma.combine import tp_combine
    from aiter.ops.flydsl.tp_sdma.context import TpCombineContext
    from aiter.ops.flydsl.tp_sdma.knobs import TpMoeKnobs

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        world_size=tp,
        rank=rank,
        device_id=device,
    )
    gloo = dist.new_group(backend="gloo")
    qr = QuickAllReduceInt4(group=gloo, device=device, rank=rank, world_size=tp)
    rows = []
    ctxs = {}
    try:
        for case in cases:
            T, D, k = case["T"], case["D"], case["k"]
            key = (D, max(c["T"] for c in cases if c["D"] == D))
            ctx = ctxs.get(key)
            if ctx is None:
                sdma = sorted(
                    {
                        c["knobs"]["xport"]
                        for c in cases
                        if c["knobs"]["xport"] in ("own_pkt", "host_gated")
                    }
                )
                qpp = max([c["knobs"].get("q_per_peer", 1) for c in cases] + [1])
                ctx = TpCombineContext(
                    group=gloo,
                    device=device,
                    max_rows=key[1],
                    model_dim=D,
                    sdma=tuple(sdma),
                    q_per_peer=qpp,
                )
                ctxs[key] = ctx
            if nan_fill:
                # Every byte a call reads must have been written by it.
                for par in (0, 1):
                    ctx.ag_inbox(par).fill_(0xFF)
                torch.cuda.synchronize()
                dist.barrier(group=gloo)
            knobs = TpMoeKnobs(**case["knobs"])
            gemma = case["gemma"]
            p0 = make_partials(T, k, D, rank, case["fill"], device)
            res, w = make_residual(T, D, device)
            # Two calls (both epoch parities) on different data, so a stale
            # inbox or send buffer from the first call cannot pass the second.
            for it in range(2):
                p = p0 if it == 0 else (p0.float() * -0.5).to(torch.bfloat16)
                # Oracle (fp32 all the way).
                x32 = p.float().sum(1)
                dist.all_reduce(x32)
                xr = x32 + res.float()
                ref = rmsnorm(xr, w, gemma)
                # Stock: bf16 MoE output -> QR INT4 (+ fused RMSNorm at 8192).
                o_bf = p.float().sum(1).to(torch.bfloat16)
                if D == 8192:
                    s_out = torch.empty_like(res)
                    s_res = torch.empty_like(res)
                    qr.allreduce_rmsnorm(
                        o_bf, res, w, EPS, s_out, s_res, gemma_norm=gemma
                    )
                else:
                    ar = torch.empty_like(o_bf)
                    qr.allreduce(o_bf, ar)
                    s_res = (ar.float() + res.float()).to(torch.bfloat16)
                    s_out = rmsnorm(s_res.float(), w, gemma).to(torch.bfloat16)
                s_xq, s_xs = aiter.per_1x32_f4_quant_hip(s_out, shuffle=True)
                s_mx = mx_dequant(s_xq, s_xs, T, D)
                # Our inputs.
                src_kw = {"topk": k}
                pin = p
                if case["src"] == "P+O":
                    m = case["stored"]
                    pin = p[:, :m].contiguous()
                    src_kw.update(
                        stored=m, o=p[:, m:].float().sum(1).to(torch.bfloat16)
                    )
                elif case["src"] == "P8":
                    pin, s8 = to_fp8_1x32(p)
                    src_kw["s8"] = s8
                elif case["src"] == "O32":
                    o32, sc = to_int16_pairs(p)
                    pin = None
                    src_kw.update(o=o32, sc=sc)
                r_io = res.clone()
                outs = tp_combine(
                    pin,
                    r_io,
                    w,
                    EPS,
                    knobs,
                    ctx,
                    gemma=gemma,
                    mx_keep_bf16=case.get("keep", True),
                    **src_kw,
                )
                torch.cuda.synchronize()
                row = {"case": case["id"], "it": it, "rank": rank}
                try:
                    ctx.check_error()
                except RuntimeError as exc:
                    # Record and go on: every rank still runs every call, so
                    # later cases stay in step (a timeout costs the budget).
                    row["error"] = str(exc)
                    rows.append(row)
                    ctx.err.zero_()
                    for tr in ctx.transports.values():
                        if hasattr(tr, "clear_err"):
                            tr.clear_err()
                    continue
                if knobs.epi == "none":
                    xd = decode_wire(outs[0], knobs.wire, T * D)[: T * D].view(T, D)
                    sx = torch.empty_like(o_bf)
                    qr.allreduce(o_bf, sx)
                    row.update(
                        x_rel=rel(xd, x32),
                        x_stock=rel(sx, x32),
                        x_nan=bool(torch.isnan(xd).any()),
                    )
                else:
                    out, r_out = outs[0], outs[1]
                    row.update(
                        res_rel=rel(r_out, xr),
                        res_stock=rel(s_res, xr),
                        res_p=p9999(r_out, xr),
                        res_p_stock=p9999(s_res, xr),
                        nan=bool(
                            not torch.isfinite(r_out.float()).all()
                            or (
                                out is not None
                                and not torch.isfinite(out.float()).all()
                            )
                        ),
                    )
                    if out is not None:
                        row.update(
                            out_rel=rel(out, ref),
                            out_stock=rel(s_out, ref),
                            out_p=p9999(out, ref),
                            out_p_stock=p9999(s_out, ref),
                        )
                    if knobs.epi_out == "mxfp4":
                        xq, xs = outs[2], outs[3]
                        mx = mx_dequant(xq, xs, T, D)
                        row.update(
                            mx_rel=rel(mx, ref),
                            mx_stock=rel(s_mx, ref),
                            mx_nan=bool(not torch.isfinite(mx).all()),
                        )
                        if out is not None:
                            a_q, a_s = aiter.per_1x32_f4_quant_hip(out, shuffle=True)
                            idx = mx_unshuffle_index(T, D, device).view(-1)
                            row["mx_bits"] = bool(
                                torch.equal(a_q.view(torch.uint8)[:T], xq[:T])
                                and torch.equal(
                                    a_s.view(torch.uint8).view(-1)[idx],
                                    xs.view(-1)[idx],
                                )
                            )
                rows.append(row)
            del p, pin, res, x32, xr, ref
            torch.cuda.empty_cache()
    finally:
        for ctx in ctxs.values():
            ctx.close()
        qr.close()
        dist.destroy_process_group()
    return rows


def check_rows(rows, cases):
    by_id = {c["id"]: c for c in cases}
    fails = []
    for r in rows:
        c = by_id[r["case"]]
        where = f"case {r['case']} {c['label']} rank {r['rank']} it {r['it']}"
        if "error" in r:
            fails.append(f"{where}: {r['error']}")
            continue
        if "x_rel" in r:
            if r["x_nan"] or r["x_rel"] > BOUND * r["x_stock"]:
                fails.append(
                    f"{where}: packed X relRMS {r['x_rel']:.4g} vs stock {r['x_stock']:.4g}"
                )
            continue
        if r["nan"]:
            fails.append(f"{where}: NaN/Inf")
        for name in ("res", "out", "mx"):
            if f"{name}_rel" in r and r[f"{name}_rel"] > BOUND * r[f"{name}_stock"]:
                fails.append(
                    f"{where}: {name} relRMS {r[f'{name}_rel']:.4g} > {BOUND} x stock "
                    f"{r[f'{name}_stock']:.4g}"
                )
        for name in ("res", "out"):
            if f"{name}_p" in r and r[f"{name}_p"] > P9999_RATIO * max(
                r[f"{name}_p_stock"], 1e-6
            ):
                fails.append(
                    f"{where}: {name} p99.99 |err| {r[f'{name}_p']:.4g} > 4 x stock "
                    f"{r[f'{name}_p_stock']:.4g}"
                )
        if r.get("mx_nan"):
            fails.append(f"{where}: MXFP4 NaN")
        if r.get("mx_bits") is False:
            fails.append(f"{where}: MXFP4 differs from per_1x32_f4_quant_hip(out)")
    return fails


def summarize(rows, cases):
    """One row per case: worst relRMS (ours, stock, ratio) over ranks and
    iterations per output, the p99.99 ratio, and pass/fail per section 9.1."""
    fails = check_rows(rows, cases)
    out = []
    for c in cases:
        rs = [r for r in rows if r["case"] == c["id"]]
        s = {"id": c["id"], "label": c["label"], "n_rows": len(rs)}
        for name in ("out", "res", "mx", "x"):
            have = [r for r in rs if f"{name}_rel" in r]
            if not have:
                continue
            w = max(
                have, key=lambda r: r[f"{name}_rel"] / max(r[f"{name}_stock"], 1e-12)
            )
            s[f"{name}_rel"] = w[f"{name}_rel"]
            s[f"{name}_stock"] = w[f"{name}_stock"]
            s[f"{name}_ratio"] = w[f"{name}_rel"] / max(w[f"{name}_stock"], 1e-12)
        p = [
            r[f"{n}_p"] / max(r[f"{n}_p_stock"], 1e-6)
            for r in rs
            for n in ("res", "out")
            if f"{n}_p" in r
        ]
        if p:
            s["p9999_ratio"] = max(p)
        s["nan"] = any(r.get("nan") or r.get("mx_nan") or r.get("x_nan") for r in rs)
        if any("mx_bits" in r for r in rs):
            s["mx_bits"] = all(r.get("mx_bits", True) for r in rs)
        tag = f"case {c['id']} "
        s["fails"] = [f for f in fails if f.startswith(tag)]
        s["pass"] = bool(rs) and not s["fails"]
        out.append(s)
    return out


def print_table(tp, summary):
    print(f"\n### TP{tp}: {sum(s['pass'] for s in summary)}/{len(summary)} cases pass")
    print(
        "| id | case | out ours/stock (ratio) | res ratio | mx ratio | x ratio | p99.99 | pass |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for s in summary:

        def f(n, s=s):
            return f"{s[f'{n}_ratio']:.3f}" if f"{n}_ratio" in s else "-"

        o = (
            f"{s['out_rel']:.4f}/{s['out_stock']:.4f} ({s['out_ratio']:.3f})"
            if "out_rel" in s
            else "-"
        )
        p = f"{s['p9999_ratio']:.2f}" if "p9999_ratio" in s else "-"
        ok = "PASS" if s["pass"] else "FAIL"
        print(
            f"| {s['id']} | {s['label']} | {o} | {f('res')} | {f('mx')} | {f('x')} | {p} | {ok} |"
        )
    for s in summary:
        for msg in s["fails"][:2]:
            print(f"  FAIL {msg}")
    sys.stdout.flush()


def _die_with_parent():
    """Pool workers get SIGKILL when the launching process dies (timeouts)."""
    import ctypes
    import signal

    ctypes.CDLL("libc.so.6", use_errno=True).prctl(
        1, int(signal.SIGKILL)
    )  # PR_SET_PDEATHSIG


def spawn(tp, cases, nan_fill=True):
    init = get_distributed_init_method(get_ip(), get_open_port())
    timeout = float(os.environ.get("TP_COMBINE_TIMEOUT", "600"))
    pool = Pool(processes=tp, initializer=_die_with_parent)
    try:
        futs = [
            pool.apply_async(_run_rank, (r, tp, init, cases, nan_fill))
            for r in range(tp)
        ]
        ranks = [f.get(timeout=timeout) for f in futs]
    except Exception:
        pool.terminate()
        raise
    else:
        pool.close()
    finally:
        pool.join()
    return [row for rows in ranks for row in rows]


# --------------------------------------------------------------------------
# all-pairs knob cases

FACTORS = {
    "seg_split": ("u1", "u2", "u4", "d3", "d4", "d5", "d6"),
    "cmb_ctas": ("all", 4, 8, 16, 32),
    "xport": ("cu_direct", "cu_push"),
    "issuer": ("last_arriver", "one_wave"),
    "epi": ("separate", "inline_seg", "none"),
    "epi_out": ("bf16", "mxfp4"),
    "wire": ("int4", "bf16"),
    "src": ("P", "P+O", "P8", "O32", "k1"),
    "D": (8192, 7168),
    "gemma": (False, True),
    "epi_rows": (1, 2, 4),
    "e_unroll": (1, 2, 3, 4),
}


def _valid(c):
    return not (c.get("epi") == "none" and c.get("epi_out") == "mxfp4")


def all_pairs(seed=0, factors=FACTORS):
    """Greedy all-pairs cover (each value pair of any two knobs in some case)."""
    rng = random.Random(seed)
    names = list(factors)
    need = set()
    for a, b in itertools.combinations(names, 2):
        for va in factors[a]:
            for vb in factors[b]:
                if _valid({a: va, b: vb}):
                    need.add((a, va, b, vb))
    out = []
    while need:
        best, best_cov = None, -1
        # Sorted, not set order: string hashes vary per process (PYTHONHASHSEED).
        first = min(need, key=str)
        for _ in range(300):
            c = {n: rng.choice(factors[n]) for n in names}
            a, va, b, vb = first
            c[a], c[b] = va, vb
            if not _valid(c):
                continue
            cov = sum(
                1
                for x, y in itertools.combinations(names, 2)
                if (x, c[x], y, c[y]) in need
            )
            if cov > best_cov:
                best, best_cov = c, cov
        if best is None:
            need.discard(first)
            continue
        for x, y in itertools.combinations(names, 2):
            need.discard((x, best[x], y, best[y]))
        out.append(best)
    return out


SEG_SPLITS_N = {
    "u1": (1,),
    "u2": (1, 1),
    "u4": (1, 1, 1, 1),
    "d3": (3, 2, 1),
    "d4": (4, 3, 2, 1),
    "d5": (5, 4, 3, 2, 1),
    "d6": (6, 5, 4, 3, 2, 1),
}

# The production shapes, run on every TP size on top of the all-pairs set.
MAIN = [
    {
        "seg_split": "d4",
        "cmb_ctas": "all",
        "xport": "cu_direct",
        "issuer": "last_arriver",
        "epi": "separate",
        "epi_out": "bf16",
        "wire": "int4",
        "src": "P",
        "D": 7168,
        "gemma": False,
    },
    {
        "seg_split": "d4",
        "cmb_ctas": "all",
        "xport": "cu_direct",
        "issuer": "last_arriver",
        "epi": "inline_seg",
        "epi_out": "mxfp4",
        "wire": "int4",
        "src": "P",
        "D": 8192,
        "gemma": False,
    },
    {
        "seg_split": "d4",
        "cmb_ctas": "all",
        "xport": "cu_push",
        "issuer": "last_arriver",
        "epi": "separate",
        "epi_out": "mxfp4",
        "wire": "int4",
        "src": "P",
        "D": 7168,
        "gemma": True,
    },
]


def final_cases():
    """Production shapes (ds_16k, q38_16k) for the plan default (d4) and the
    tuned combine (u2), own_pkt, inline epilogue; bf16 / fp8 / int16 inputs."""
    cases = []
    for D, k in ((7168, 8), (8192, 10)):
        rows = [
            ("P", "d4", "bf16", {}),
            ("P", "u2", "bf16", {}),
            ("P", "u2", "mxfp4", {}),
            ("P8", "u2", "bf16", {"p_dtype": "fp8_1x32"}),
            ("O32", "u2", "bf16", {"out": "int16_atomic", "overlap": "none"}),
        ]
        for src, ss, eo, extra in rows:
            knobs = dict(
                seg_split=ss,
                cmb_ctas="all",
                xport="own_pkt",
                issuer="last_arriver",
                epi="inline_seg",
                epi_out=eo,
                wire="int4",
                signal="flag_copy",
                **extra,
            )
            i = len(cases)
            case = {
                "id": i,
                "T": 16384,
                "D": D,
                "k": k,
                "src": src,
                "stored": 4,
                "gemma": False,
                "fill": "normal",
                "knobs": knobs,
                "keep": True,
            }
            case["label"] = f"T16384 D{D} {src} k{k} " + " ".join(
                f"{a}={b}" for a, b in knobs.items()
            )
            cases.append(case)
    return cases


def build_cases(tp, tokens, seed=0, extra=MAIN, xports=None, q_per_peer=1):
    factors = dict(FACTORS)
    if xports:
        factors["xport"] = tuple(xports)
    cases = []
    for i, c in enumerate(list(extra) + list(all_pairs(seed, factors))):
        T = tokens[i % len(tokens)] if i >= len(extra) else 16384
        if c["cmb_ctas"] in (4, 8):
            T = min(T, 4097)
        src = c["src"]
        k = {"P": 8, "P+O": 8, "P8": 10, "O32": 8, "k1": 1}[src]
        if src == "P" and i % 2:
            k = 10
        knobs = {
            "seg_split": c["seg_split"],
            "cmb_ctas": c["cmb_ctas"],
            "xport": c["xport"],
            "issuer": c["issuer"],
            "epi": c["epi"],
            "epi_out": c["epi_out"],
            "wire": c["wire"],
        }
        if c.get("epi_rows", 1) != 1:
            knobs["epi_rows"] = c["epi_rows"]
        if c.get("e_unroll", 1) != 1:
            knobs["e_unroll"] = c["e_unroll"]
        if src == "P8":
            knobs["p_dtype"] = "fp8_1x32"
        if src == "O32":
            knobs.update(out="int16_atomic", overlap="none")
        if c["xport"] == "own_pkt":
            knobs["signal"] = ("atomic_pkt", "flag_copy")[i % 2]
            knobs["q_per_peer"] = q_per_peer
        if c["xport"] == "host_gated" and len(SEG_SPLITS_N[c["seg_split"]]) > 4:
            # 8 gates per peer: at most 4 segments.
            knobs["seg_split"] = "d4" if c["seg_split"] in ("d5", "d6") else "u4"

        case = {
            "id": i,
            "T": T,
            "D": c["D"],
            "k": k,
            "src": "P" if src == "k1" else src,
            "stored": 4,
            "gemma": c["gemma"],
            "fill": ("normal", "outlier", "small")[i % 3],
            "knobs": knobs,
            "keep": i % 4 != 3,
        }
        case["label"] = (
            f"T{T} D{c['D']} {src} k{k} "
            + " ".join(f"{a}={b}" for a, b in knobs.items())
            + f" gemma={c['gemma']} fill={case['fill']}"
        )
        cases.append(case)
    return cases


def main():
    if ARCH not in SUPPORTED_ARCHS:
        aiter.logger.warning("TP combine needs gfx950, got %s; skipping", ARCH)
        return
    parser = argparse.ArgumentParser(description="TP combine correctness")
    parser.add_argument("--tp", type=int, nargs="*", default=[2, 4, 8])
    parser.add_argument(
        "-t", "--tokens", type=int, nargs="*", default=[8192, 16384, 4097, 1001]
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument(
        "--ids", type=int, nargs="*", default=None, help="case ids to run"
    )
    parser.add_argument(
        "--xports",
        nargs="*",
        default=None,
        help="xport values of the all-pairs set (default: cu_direct cu_push)",
    )
    parser.add_argument("--main-only", action="store_true", help="only the MAIN cases")
    parser.add_argument(
        "--final",
        action="store_true",
        help="production-shape default/tuned configs only",
    )
    parser.add_argument(
        "--main-xport", default=None, help="override xport of the MAIN cases"
    )
    parser.add_argument(
        "--q-per-peer", type=int, default=1, help="own_pkt queues per peer"
    )
    parser.add_argument("--skip-codec", action="store_true")
    parser.add_argument("-o", "--out", default=None, help="JSON rows")
    args = parser.parse_args()
    report = {"codec": None, "tp": {}}
    fails = []
    if not args.skip_codec:
        rows, f = run_codec_check()
        report["codec"] = rows
        for r in rows:
            aiter.logger.info("codec %s", r)
        fails += f
    n_gpu = torch.cuda.device_count()
    for tp in args.tp:
        if n_gpu < tp:
            aiter.logger.warning("TP%s needs %s GPUs, have %s; skipping", tp, tp, n_gpu)
            continue
        extra = MAIN
        if args.main_xport:
            extra = [dict(m, xport=args.main_xport) for m in MAIN]
        cases = build_cases(
            tp,
            args.tokens,
            seed=args.seed + tp,
            extra=extra,
            xports=args.xports,
            q_per_peer=args.q_per_peer,
        )
        if args.final:
            cases = final_cases()
        if args.main_only:
            cases = cases[: len(MAIN)]
        if args.ids is not None:
            cases = [c for c in cases if c["id"] in args.ids]
        if args.max_cases:
            cases = cases[: args.max_cases]
        aiter.logger.info("TP%s: %s cases", tp, len(cases))
        rows = spawn(tp, cases)
        summary = summarize(rows, cases)
        report["tp"][tp] = {"cases": cases, "rows": rows, "summary": summary}
        print_table(tp, summary)
        f = check_rows(rows, cases)
        fails += [f"tp{tp} {x}" for x in f]
        worst = {}
        for r in rows:
            for name in ("out", "res", "mx", "x"):
                if f"{name}_rel" in r:
                    ratio = r[f"{name}_rel"] / max(r[f"{name}_stock"], 1e-12)
                    worst[name] = max(worst.get(name, 0.0), ratio)
        aiter.logger.info("TP%s worst relRMS ratio vs stock: %s", tp, worst)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=1, default=str)
    if fails:
        raise AssertionError(f"{len(fails)} failures:\n" + "\n".join(fails[:50]))
    aiter.logger.info("TP combine: all checks passed")


if __name__ == "__main__":
    freeze_support()
    main()
