# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""End-to-end correctness of the TP MXFP4 MoE layer (``tp_sdma.layer``).

Every rank runs the real layer (``tp_moe_layer``: a producer, then the
standalone SDMA combine) on its own I shard of random MXFP4 weights at
realistic scales, on replicated activations, routing and residual. The final
output (``out``, ``residual_out``, the dequantized MXFP4 when
``epi_out=mxfp4``) is checked against an independent fp32 oracle (plan section
9.1): dequantized MXFP4 weights, X and h quantized to MXFP4 as the a4w4
kernels see them, fp32 GEMMs, an fp32 top-k sum, an fp32 sum over ranks
(NCCL), fp32 residual add and (Gemma)RMSNorm. The bound is relative to the
stock chain on the same inputs (aiter ``fused_moe`` -> FlyDSL
``QuickAllReduceInt4`` (+ its fused RMSNorm at hidden 8192, else a bf16 add +
RMSNorm) -> ``per_1x32_f4_quant_hip``): relRMS(ours - oracle) <= 1.25 x
relRMS(stock - oracle), no NaN/Inf, 99.99th-percentile |err| <= 4 x stock.
The bound is never widened.

Each case runs twice, on two different data sets, so a stale inbox, send or P
buffer from the previous call fails the second. Inboxes start NaN-filled.

Modes (spawn per rank; run each inside its own gpu-launch lease):

- default: an all-pairs cover of the legal knob space (+ ``--main``), on the
  shapes ds (E 256, k 8, D 7168) and q38 (E 512, k 10, D 8192), I = 2048 / TP;
- ``--graph``: CUDA-graph capture of the layer (prod aiter and ours,
  ``xport=own_pkt``), replayed on changed inputs, every replay checked;
- ``--precompile`` (one GPU): compiles every producer and combine kernel of
  the selected cases into the FlyDSL cache, so the multi-GPU lease does not.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
for _p in (_REPO_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# aiter has no tuned a4w4 Silu rows for the TP2/TP4 shards of the test
# shapes (I 1024 / 512 except ds I 512); its untuned default stage 2 has no
# per-slot output, so prod=aiter could not run there (and aiter's mxmoe stage 1
# does not cover I 1024). Add rows with the kernels of aiter's q38 TP8 16K row
# (FlyDSL moe1 stage 1, layout GEMM2 with the reduce epilogue, sort block 64).
# Stock uses the same rows. TP8 shapes keep aiter's own tuned rows.
EXTRA_FMOE_CSV = os.path.expanduser("~/dev/artifacts/tp-sdma/layer-test-fmoe.csv")
_EXTRA_SHAPES = [(7168, 1024, 256, 8), (8192, 1024, 512, 10), (8192, 512, 512, 10)]


def _install_extra_fmoe_rows():
    import glob

    head = (
        "cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,"
        "q_dtype_w,q_type,use_g1u1,doweight_stage1,block_m,ksplit,us1,kernelName1,"
        "err1,us2,kernelName2,err2,us,run_1stage,tflops,bw,_tag"
    )
    rows = []
    for D, I, E, k in _EXTRA_SHAPES:
        for tok in (1024, 2048, 4096, 8192, 16384, 32768):
            rows.append(
                f"256,{tok},{D},{I},{E},{k},ActivationType.Silu,torch.bfloat16,"
                "torch.float4_e2m1fn_x2,torch.float4_e2m1fn_x2,QuantType.per_1x32,1,0,"
                "64,0,1.0,flydsl_moe1_afp4_wfp4_bf16_t64x128x256_w3_bnt0_xcd4_fp4,"
                "0.0%,1.0,flydsl_moe2_layout_afp4_wfp4_bf16_t64x256x128_reduce_sbm64,0.0%,"
                "2.0,0,0,0,tp_layer_test"
            )
    os.makedirs(os.path.dirname(EXTRA_FMOE_CSV), exist_ok=True)
    tmp = EXTRA_FMOE_CSV + f".{os.getpid()}"
    with open(tmp, "w") as fh:
        fh.write(head + "\n" + "\n".join(rows) + "\n")
    os.replace(tmp, EXTRA_FMOE_CSV)
    cfg = os.path.join(_REPO_ROOT, "aiter", "configs")
    files = [os.path.join(cfg, "tuned_fmoe.csv")] + sorted(
        p
        for p in glob.glob(os.path.join(cfg, "model_configs", "*tuned_fmoe*.csv"))
        if "untuned" not in os.path.basename(p)
    )
    os.environ["AITER_CONFIG_FMOE"] = os.pathsep.join(files + [EXTRA_FMOE_CSV])


if not os.environ.get("AITER_CONFIG_FMOE"):
    _install_extra_fmoe_rows()

import torch

BOUND = 1.25
P9999_RATIO = 4.0
EPS = 1e-6
SHAPES = {"ds": (256, 8, 7168), "q38": (512, 10, 8192)}  # E, k, D
I_FULL = 2048


def inter_dim(tp: int) -> int:
    return I_FULL // tp


# --------------------------------------------------------------------------
# data


def _dq(q, s):
    """Dequantize MXFP4 ``[..., K/2]`` with e8m0 scales ``[prod(...), K/32]``."""
    from aiter.utility import fp4_utils

    v = fp4_utils.mxfp4_to_f32(q.view(torch.uint8))
    sc = fp4_utils.e8m0_to_f32(s.view(torch.uint8)).view(*v.shape[:-1], -1)
    return (v.view(*v.shape[:-1], -1, 32) * sc.unsqueeze(-1)).view(v.shape)


def make_weights(shape: str, tp: int, rank: int, device):
    """This rank's I shard: w1 ``[E, 2I, D]`` ~ N(0, 1/D), w2 ``[E, D, I]`` ~
    N(0, 1/I_full) with a few heavy output channels, quantized to MXFP4."""
    from aiter.ops.quant import per_1x32_f4_quant
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility import fp4_utils

    E, k, D = SHAPES[shape]
    I = inter_dim(tp)
    gen = torch.Generator(device=device).manual_seed(1000 + 31 * rank + D)
    hot = torch.ones(D, device=device)
    hot[torch.randint(0, D, (8,), generator=gen, device=device)] = 8.0
    w1q, w1s, w2q, w2s = [], [], [], []
    step = 16
    for e0 in range(0, E, step):
        n = min(step, E - e0)
        w1 = torch.randn(n, 2 * I, D, generator=gen, device=device) * D**-0.5
        q, s = per_1x32_f4_quant(w1.to(torch.bfloat16))
        w1q.append(q)
        w1s.append(s.view(n, -1))
        w2 = torch.randn(n, D, I, generator=gen, device=device) * I_FULL**-0.5
        w2 = w2 * hot.view(1, D, 1)
        q, s = per_1x32_f4_quant(w2.to(torch.bfloat16))
        w2q.append(q)
        w2s.append(s.view(n, -1))
        del w1, w2
    w1_q = torch.cat(w1q)
    w2_q = torch.cat(w2q)
    w1_s = torch.cat(w1s).view(E * 2 * I, D // 32)
    w2_s = torch.cat(w2s).view(E * D, I // 32)
    return {
        "E": E,
        "k": k,
        "D": D,
        "I": I,
        "w1_q": w1_q,
        "w1_s": w1_s,
        "w2_q": w2_q,
        "w2_s": w2_s,
        "w1": shuffle_weight(w1_q, (16, 16)),
        "w2": shuffle_weight(w2_q, (16, 16)),
        "w1_ss": fp4_utils.e8m0_shuffle(w1_s),
        "w2_ss": fp4_utils.e8m0_shuffle(w2_s),
    }


def make_inputs(shape: str, T: int, seed: int, device):
    """Replicated (same on every rank) activations, routing and residual."""
    from aiter.fused_moe import fused_topk

    E, k, D = SHAPES[shape]
    gen = torch.Generator(device=device).manual_seed(77 + 1009 * seed + T + D)
    x = torch.randn(T, D, generator=gen, device=device).to(torch.bfloat16)
    score = torch.randn(T, E, generator=gen, device=device).to(torch.bfloat16)
    topk_weights, topk_ids = fused_topk(x, score, k, True)
    r = torch.randn(T, D, generator=gen, device=device) * 0.5
    r[:, :2] *= 20.0
    w = 1.0 + 0.2 * torch.randn(D, generator=gen, device=device)
    return {
        "x": x,
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
        "residual": r.to(torch.bfloat16),
        "norm_weight": w.to(torch.bfloat16),
    }


def oracle_local(wt, inp):
    """fp32 ``[T, D]``: this rank's MoE output (fp32 top-k sum)."""
    from aiter.ops.quant import per_1x32_f4_quant

    E, I = wt["E"], wt["I"]
    x = inp["x"]
    T, D = x.shape
    xq, xs = per_1x32_f4_quant(x)
    xf = _dq(xq, xs)
    out = torch.zeros(T, D, dtype=torch.float32, device=x.device)
    ids = inp["topk_ids"].reshape(-1).long()
    order = torch.argsort(ids, stable=True)
    counts = torch.bincount(ids, minlength=E).tolist()
    tok_all = order // inp["topk_ids"].shape[1]
    wts = inp["topk_weights"].reshape(-1).float()[order]
    w1s = wt["w1_s"].view(E, -1)
    w2s = wt["w2_s"].view(E, -1)
    pos = 0
    for e in range(E):
        n = counts[e]
        if n == 0:
            continue
        tok = tok_all[pos : pos + n]
        rw = wts[pos : pos + n]
        pos += n
        w1 = _dq(wt["w1_q"][e], w1s[e])
        w2 = _dq(wt["w2_q"][e], w2s[e])
        gu = xf[tok] @ w1.t()
        h = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
        hq, hs = per_1x32_f4_quant(h)
        h = _dq(hq, hs)
        out.index_add_(0, tok, (h @ w2.t()) * rw.unsqueeze(-1))
    return out


def rmsnorm(x, w, gemma):
    wf = w.float() + (1.0 if gemma else 0.0)
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * wf


def fused_moe_stock(wt, inp):
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe

    return fused_moe(
        inp["x"],
        wt["w1"],
        wt["w2"],
        inp["topk_weights"],
        inp["topk_ids"],
        w1_scale=wt["w1_ss"],
        w2_scale=wt["w2_ss"],
        quant_type=QuantType.per_1x32,
        activation=ActivationType.Silu,
    )


def stock_chain(qr, wt, inp, gemma):
    """aiter fused_moe -> QR INT4 (+ fused RMSNorm at 8192) -> MXFP4."""
    import aiter

    o = fused_moe_stock(wt, inp)
    res, w = inp["residual"], inp["norm_weight"]
    _T, D = res.shape
    if D == 8192:
        s_out = torch.empty_like(res)
        s_res = torch.empty_like(res)
        qr.allreduce_rmsnorm(o, res, w, EPS, s_out, s_res, gemma_norm=gemma)
    else:
        ar = torch.empty_like(o)
        qr.allreduce(o, ar)
        s_res = (ar.float() + res.float()).to(torch.bfloat16)
        s_out = rmsnorm(s_res.float(), w, gemma).to(torch.bfloat16)
    s_xq, s_xs = aiter.per_1x32_f4_quant_hip(s_out, shuffle=True)
    return s_out, s_res, s_xq, s_xs, o


def mx_dequant(xq, xs, T, D):
    from test_combine import mx_dequant as f

    return f(xq, xs, T, D)


def rel(a, ref):
    return float((a.float() - ref).norm() / ref.norm())


def p9999(a, ref):
    err = (a.float() - ref).abs().view(-1)
    n = err.numel()
    kth = max(1, round(n * 0.9999))
    return float(err.kthvalue(min(kth, n)).values)


def make_call(wt, inp, gemma, col_scales=None):
    from aiter.ops.flydsl.tp_sdma.types import TpMoeCall

    return TpMoeCall(
        x=inp["x"],
        topk_ids=inp["topk_ids"],
        topk_weights=inp["topk_weights"],
        w1=wt["w1"],
        w2=wt["w2"],
        w1_scale=wt["w1_ss"],
        w2_scale=wt["w2_ss"],
        residual=inp["residual"],
        norm_weight=inp["norm_weight"],
        eps=EPS,
        gemma=gemma,
        col_scales=col_scales,
    )


# int16 calibration headroom over the calibration batch's per-column max|P|.
# Headroom 2 (the producer's default) let a different 16K batch trip the
# overflow counter (|q| > 32767 // k) on 1-60 of ~1e8 contributions at TP4
# (test_tp4_*.log); 4 costs one bit of the 15.
INT16_HEADROOM = 4.0


def calibrate_scales(wt, inp, gemma):
    """int16 column scales from our producer's bf16 P on a calibration batch."""
    from aiter.ops.flydsl.fmoe_mxfp4 import calibrate_int16_scales
    from aiter.ops.flydsl.tp_sdma.knobs import TpMoeKnobs
    from aiter.ops.flydsl.tp_sdma.layer import produce_ours

    kw, _ = produce_ours(make_call(wt, inp, gemma), TpMoeKnobs(prod="ours"))
    return calibrate_int16_scales(kw["p"], wt["k"], headroom=INT16_HEADROOM)


def local_from_prod(ctx, kw_last, call):
    """fp32 ``[T, D]`` local sum decoded from the producer's output (for the
    component accuracy of P / O32)."""
    from aiter.ops.flydsl.fmoe_mxfp4 import decode_fp8_partials, decode_int16

    lp = ctx.last_prod
    if lp is None:
        return ctx.p_aiter[: call.tokens].float().sum(1)
    if lp.o32 is not None:
        return decode_int16(lp.o32, call.col_scales)
    if lp.p8 is not None:
        return decode_fp8_partials(lp.p8, lp.s8).sum(1)
    o = lp.p.float().sum(1)
    if lp.o is not None:
        o = o + lp.o.float()
    return o


# --------------------------------------------------------------------------
# cases

FACTORS = {
    "data": ("ds_8192", "q38_8192", "ds_4093", "q38_4093", "ds_16384", "q38_16384"),
    "prod": ("ours", "aiter"),
    "pk": ("bf16", "fp8", "int16", "hybrid"),
    "overlap": ("none", "rowseg", "colwin"),
    "seg_split": ("u2", "d3", "d4"),
    "xport": ("own_pkt", "host_gated", "cu_direct"),
    "signal": ("flag_copy", "atomic_pkt"),
    "q_per_peer": (1, 2),
    "issuer": ("last_arriver", "one_wave"),
    "epi": ("inline_seg", "separate"),
    "epi_out": ("bf16", "mxfp4"),
    "wire": ("int4", "bf16"),
    "pub": ("wg", "tile"),
    "gemma": (False, True),
    "fuse": (2, 1),
    "cmb_start": ("after_barrier", "idle_wg", "idle_a"),
    "epi_rows": (1, 2, 4),
}


def case_knobs(c, tp=8):
    """``(knob kwargs, stored)`` of an all-pairs assignment, or None if illegal
    (including no producer geometry for this TP's I shard)."""
    from aiter.ops.flydsl.tp_sdma.knobs import TpMoeKnobs
    from aiter.ops.flydsl.tp_sdma.layer import check_layer_knobs

    shape = c["data"].split("_")[0]
    k = SHAPES[shape][1]
    kn = {
        f: c[f]
        for f in (
            "prod",
            "overlap",
            "seg_split",
            "xport",
            "signal",
            "q_per_peer",
            "issuer",
            "epi",
            "epi_out",
            "wire",
            "pub",
            "fuse",
            "cmb_start",
            "epi_rows",
        )
        if f in c
    }
    stored = None
    pk = c.get("pk", "bf16")
    if pk == "fp8":
        kn["p_dtype"] = "fp8_1x32"
    elif pk == "int16":
        kn["out"] = "int16_atomic"
    elif pk == "hybrid":
        stored = k - 2
    for f in ("p_dtype", "out"):
        if f in c:
            kn[f] = c[f]
    try:
        knobs = TpMoeKnobs(**kn)
        check_layer_knobs(
            knobs,
            model_dim=SHAPES[shape][2],
            inter_dim=inter_dim(tp),
            topk=k,
            stored=stored,
        )
    except ValueError:
        return None
    if kn.get("xport") == "host_gated" and kn.get("seg_split") not in (
        "u2",
        "d3",
        "d4",
    ):
        return None
    return kn, stored


def all_pairs(seed=0, factors=FACTORS, tp=8):
    """Greedy all-pairs cover over legal cases."""
    rng = random.Random(seed)
    names = list(factors)
    memo = {}

    def legal(c):
        full = tuple((n, c.get(n, factors[n][0])) for n in names)
        if full not in memo:
            memo[full] = case_knobs(dict(full), tp) is not None
        return memo[full]

    need = set()
    for a, b in itertools.combinations(names, 2):
        for va in factors[a]:
            for vb in factors[b]:
                if any(
                    legal({**{n: rng.choice(factors[n]) for n in names}, a: va, b: vb})
                    for _ in range(200)
                ):
                    need.add((a, str(va), b, str(vb)))
    out = []
    while need:
        best, best_cov = None, -1
        first = min(need, key=str)
        a, va, b, vb = first
        for _ in range(600):
            c = {n: rng.choice(factors[n]) for n in names}
            c[a] = next(v for v in factors[a] if str(v) == va)
            c[b] = next(v for v in factors[b] if str(v) == vb)
            if not legal(c):
                continue
            cov = sum(
                1
                for x, y in itertools.combinations(names, 2)
                if (x, str(c[x]), y, str(c[y])) in need
            )
            if cov > best_cov:
                best, best_cov = c, cov
        if best is None:
            need.discard(first)
            continue
        for x, y in itertools.combinations(names, 2):
            need.discard((x, str(best[x]), y, str(best[y])))
        out.append(best)
    return out


def to_case(i, c, tp):
    kn, stored = case_knobs(c, tp)
    shape, T = c["data"].split("_")
    label = ",".join(f"{k}={v}" for k, v in sorted(kn.items()))
    if stored is not None:
        label += f",stored={stored}"
    if c.get("gemma"):
        label += ",gemma"
    return {
        "id": i,
        "shape": shape,
        "T": int(T),
        "knobs": kn,
        "stored": stored,
        "gemma": bool(c.get("gemma", False)),
        "label": f"{shape} T{T} {label}",
        "tp": tp,
    }


def main_cases(tp, tokens=(16384,)):
    """The default config and the best configs per shape (and the lossy ones)."""
    base = {"prod": "ours", "xport": "own_pkt", "epi": "inline_seg"}
    out = []
    for shape in ("ds", "q38"):
        k = SHAPES[shape][1]
        for T in tokens:
            for kn, st in (
                ({}, None),
                ({"prod": "aiter"}, None),
                ({"p_dtype": "fp8_1x32"}, None),
                ({"out": "int16_atomic"}, None),
                ({"epi_out": "mxfp4"}, None),
                ({"p_dtype": "fp8_1x32", "epi_out": "mxfp4"}, None),
                ({"p_dtype": "fp8_1x32", "fuse": 1, "cmb_start": "idle_wg"}, None),
                ({"seg_split": "d3"}, k - 4),
                # CLIMB tuned fuse=1 configs (climb-notes.md).
                (
                    {
                        "p_dtype": "fp8_1x32",
                        "fuse": 1,
                        "prio": "b",
                        "e_unroll": 2,
                        "cmb_waves": 8,
                    },
                    None,
                ),
                ({"fuse": 1, "prio": "bmma", "tail": "split2", "e_unroll": 3}, None),
            ):
                out.append({"data": f"{shape}_{T}", "kn": {**base, **kn}, "stored": st})
    cases = []
    for i, c in enumerate(out):
        shape, T = c["data"].split("_")
        if case_knobs({"data": c["data"], **c["kn"]}, tp) is None:
            print(f"[skip] {c['data']} {c['kn']}: no legal layer config at TP{tp}")
            continue
        label = ",".join(f"{k}={v}" for k, v in sorted(c["kn"].items()))
        cases.append(
            {
                "id": 1000 + i,
                "shape": shape,
                "T": int(T),
                "knobs": c["kn"],
                "stored": c["stored"],
                "gemma": False,
                "label": f"{shape} T{T} {label}",
                "tp": tp,
            }
        )
    return cases


# --------------------------------------------------------------------------
# per rank


def _die_with_parent():
    import ctypes
    import signal

    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGKILL))


def _init(rank, tp, init_method):
    import torch.distributed as dist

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
    return device, gloo


class RankState:
    """Weights, data sets (with oracle and stock) and contexts of one rank."""

    def __init__(self, rank, tp, device, gloo, qr, cases):
        self.rank, self.tp, self.device, self.gloo, self.qr = rank, tp, device, gloo, qr
        self.cases = cases
        self.wts = {}
        self.data = {}
        self.ctxs = {}
        self.scales = {}

    def weights(self, shape):
        if shape not in self.wts:
            for s in list(self.wts):
                del self.wts[s]
            self.data.clear()
            self.scales.clear()
            for c in list(self.ctxs):
                self.ctxs.pop(c).close()
            torch.cuda.empty_cache()
            self.wts[shape] = make_weights(shape, self.tp, self.rank, self.device)
        return self.wts[shape]

    def dataset(self, shape, T, it, gemma):
        import torch.distributed as dist

        key = (shape, T, it, gemma)
        d = self.data.get(key)
        if d is not None:
            return d
        for kk in [kk for kk in self.data if kk[:2] != (shape, T)]:
            del self.data[kk]
        wt = self.weights(shape)
        inp = make_inputs(shape, T, seed=it, device=self.device)
        x32 = oracle_local(wt, inp)
        loc = x32.clone()
        dist.all_reduce(x32)
        xr = x32 + inp["residual"].float()
        ref = rmsnorm(xr, inp["norm_weight"], gemma)
        s_out, s_res, s_xq, s_xs, s_o = stock_chain(self.qr, wt, inp, gemma)
        d = {
            "inp": inp,
            "loc": loc,
            "xr": xr,
            "ref": ref,
            "s_out": s_out,
            "s_res": s_res,
            "s_mx": mx_dequant(s_xq, s_xs, T, inp["x"].shape[1]),
            "s_loc_rel": rel(s_o, loc),
        }
        self.data[key] = d
        return d

    def col_scales(self, shape, T):
        key = (shape, T)
        if key not in self.scales:
            wt = self.weights(shape)
            inp = make_inputs(shape, T, seed=99, device=self.device)
            self.scales[key] = calibrate_scales(wt, inp, False)
        return self.scales[key]

    def context(self, shape, q_per_peer):
        from aiter.ops.flydsl.tp_sdma.layer import TpMoeContext

        key = (shape, q_per_peer)
        ctx = self.ctxs.get(key)
        if ctx is None:
            E, k, D = SHAPES[shape]
            Tmax = max(c["T"] for c in self.cases if c["shape"] == shape)
            sdma = sorted(
                {
                    c["knobs"].get("xport", "own_pkt")
                    for c in self.cases
                    if c["knobs"].get("xport", "own_pkt") in ("own_pkt", "host_gated")
                }
            )
            wires = sorted({c["knobs"].get("wire", "int4") for c in self.cases})
            ctx = TpMoeContext(
                group=self.gloo,
                device=self.device,
                max_tokens=Tmax,
                model_dim=D,
                topk=k,
                num_experts=E,
                inter_dim=inter_dim(self.tp),
                sdma=tuple(sdma),
                q_per_peer=q_per_peer,
                wires=tuple(wires),
            )
            for par in (0, 1):
                ctx.cmb.ag_inbox(par).fill_(0xFF)
            torch.cuda.synchronize()
            self.ctxs[key] = ctx
        return ctx


def check_one(row, d, res, knobs, T, D):
    out, r_out = res.out, res.residual_out
    row.update(
        res_rel=rel(r_out, d["xr"]),
        res_stock=rel(d["s_res"], d["xr"]),
        res_p=p9999(r_out, d["xr"]),
        res_p_stock=p9999(d["s_res"], d["xr"]),
        nan=bool(
            not torch.isfinite(r_out.float()).all()
            or (out is not None and not torch.isfinite(out.float()).all())
        ),
    )
    if out is not None:
        row.update(
            out_rel=rel(out, d["ref"]),
            out_stock=rel(d["s_out"], d["ref"]),
            out_p=p9999(out, d["ref"]),
            out_p_stock=p9999(d["s_out"], d["ref"]),
        )
    if knobs.epi_out == "mxfp4":
        mx = mx_dequant(res.x_q, res.x_s, T, D)
        row.update(
            mx_rel=rel(mx, d["ref"]),
            mx_stock=rel(d["s_mx"], d["ref"]),
            mx_nan=bool(not torch.isfinite(mx).all()),
        )


def _run_rank(rank, tp, init_method, cases):
    import torch.distributed as dist

    from aiter.ops.flydsl.quick_allreduce_int4 import QuickAllReduceInt4
    from aiter.ops.flydsl.tp_sdma.knobs import TpMoeKnobs
    from aiter.ops.flydsl.tp_sdma.layer import tp_moe_layer

    device, gloo = _init(rank, tp, init_method)
    qr = QuickAllReduceInt4(group=gloo, device=device, rank=rank, world_size=tp)
    st = RankState(rank, tp, device, gloo, qr, cases)
    rows = []
    try:
        for case in sorted(cases, key=lambda c: (c["shape"], c["T"], c["id"])):
            t0 = time.time()
            shape, T = case["shape"], case["T"]
            _E, _k, D = SHAPES[shape]
            knobs = TpMoeKnobs(**case["knobs"])
            wt = st.weights(shape)
            ctx = st.context(shape, knobs.q_per_peer)
            sc = st.col_scales(shape, T) if knobs.out == "int16_atomic" else None
            for it in range(2):
                d = st.dataset(shape, T, it, case["gemma"])
                call = make_call(wt, d["inp"], case["gemma"], sc)
                row = {"case": case["id"], "it": it, "rank": rank}
                try:
                    res = tp_moe_layer(
                        call, knobs, ctx, stored=case["stored"], mx_keep_bf16=True
                    )
                    torch.cuda.synchronize()
                except (ValueError, NotImplementedError, RuntimeError) as exc:
                    # Deterministic host-side refusals happen on every rank
                    # before any cross-rank wait.
                    row["error"] = f"{type(exc).__name__}: {exc}"[:400]
                    rows.append(row)
                    continue
                try:
                    ctx.check_error()
                except RuntimeError as exc:
                    row["error"] = str(exc)
                    rows.append(row)
                    ctx.cmb.err.zero_()
                    for tr in ctx.cmb.transports.values():
                        if hasattr(tr, "clear_err"):
                            tr.clear_err()
                    continue
                check_one(row, d, res, knobs, T, D)
                if it == 0 and knobs.fuse == 2:
                    row["p_rel"] = rel(local_from_prod(ctx, None, call), d["loc"])
                    row["p_stock"] = d["s_loc_rel"]
                rows.append(row)
                del res
            if rank == 0:
                print(
                    f"[rank0] case {case['id']} {case['label']} {time.time() - t0:.1f}s",
                    flush=True,
                )
            dist.barrier(group=gloo)
    finally:
        for ctx in st.ctxs.values():
            ctx.close()
        qr.close()
        dist.destroy_process_group()
    return rows


# --------------------------------------------------------------------------
# graph mode


def _run_rank_graph(rank, tp, init_method, cfg):
    import torch.distributed as dist

    from aiter.ops.flydsl.quick_allreduce_int4 import QuickAllReduceInt4
    from aiter.ops.flydsl.tp_sdma.knobs import TpMoeKnobs
    from aiter.ops.flydsl.tp_sdma.layer import TpMoeContext, tp_moe_layer

    device, gloo = _init(rank, tp, init_method)
    qr = QuickAllReduceInt4(group=gloo, device=device, rank=rank, world_size=tp)
    shape, T, replays = cfg["shape"], cfg["T"], cfg["replays"]
    E, k, D = SHAPES[shape]
    st = RankState(rank, tp, device, gloo, qr, [])
    wt = st.weights(shape)
    ctx = TpMoeContext(
        group=gloo,
        device=device,
        max_tokens=T,
        model_dim=D,
        topk=k,
        num_experts=E,
        inter_dim=inter_dim(tp),
        sdma=("own_pkt", "host_gated"),
    )
    rows = []
    try:
        for prod in cfg["prods"]:
            knobs = TpMoeKnobs(prod=prod, **cfg.get("knobs", {}))
            # Static inputs; replays copy new data into them.
            d0 = make_inputs(shape, T, seed=500, device=device)
            static = {kk: v.clone() for kk, v in d0.items()}
            call = make_call(wt, static, False)
            for _ in range(2):  # compile + grow scratch, outside capture
                tp_moe_layer(call, knobs, ctx)
            torch.cuda.synchronize()
            dist.barrier(group=gloo)
            # host_gated must refuse capture.
            g_bad = torch.cuda.CUDAGraph()
            refused = False
            try:
                with torch.cuda.graph(g_bad):
                    tp_moe_layer(call, TpMoeKnobs(prod=prod, xport="host_gated"), ctx)
            except (ValueError, RuntimeError) as exc:
                refused = "host_gated" in str(exc)
            del g_bad
            torch.cuda.synchronize()
            dist.barrier(group=gloo)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                gout = tp_moe_layer(call, knobs, ctx)
            torch.cuda.synchronize()
            dist.barrier(group=gloo)
            for rep in range(replays):
                inp = make_inputs(shape, T, seed=600 + rep, device=device)
                for kk, buf in static.items():
                    buf.copy_(inp[kk])
                st.data.clear()
                d = st.dataset(shape, T, 600 + rep, False)
                torch.cuda.synchronize()
                dist.barrier(group=gloo)
                g.replay()
                torch.cuda.synchronize()
                row = {"prod": prod, "rep": rep, "rank": rank, "refused": refused}
                try:
                    ctx.check_error()
                except RuntimeError as exc:
                    row["error"] = str(exc)
                    rows.append(row)
                    ctx.cmb.err.zero_()
                    continue
                check_one(row, d, gout, knobs, T, D)
                rows.append(row)
            # A burst of back-to-back replays (device epochs only), then one check.
            for _ in range(cfg.get("burst", 50)):
                g.replay()
            torch.cuda.synchronize()
            d = st.dataset(shape, T, 600 + replays - 1, False)
            row = {"prod": prod, "rep": "burst", "rank": rank, "refused": refused}
            try:
                ctx.check_error()
                check_one(row, d, gout, knobs, T, D)
            except RuntimeError as exc:
                row["error"] = str(exc)
            rows.append(row)
            del g, gout
            dist.barrier(group=gloo)
    finally:
        ctx.close()
        qr.close()
        dist.destroy_process_group()
    return rows


# --------------------------------------------------------------------------
# precompile (one GPU)


def precompile(cases, tps):
    """Run every producer variant of ``cases`` once (compiles it) and compile
    every combine kernel for ``tps`` without dispatching it."""
    from flydsl.expr.typing import Int32, Int64, Stream

    from aiter.ops.flydsl.kernels.tp_sdma.combine import CombineCfg
    from aiter.ops.flydsl.tp_sdma.combine import combine_grid, get_combine_launch
    from aiter.ops.flydsl.tp_sdma.knobs import TpMoeKnobs
    from aiter.ops.flydsl.tp_sdma.layer import (
        combine_knobs,
        produce_aiter,
        produce_ours,
    )

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    t0 = time.time()
    done_c = set()
    for tp in tps:
        prods = {}
        for c in cases:
            kn = TpMoeKnobs(**c["knobs"])
            _E, k, D = SHAPES[c["shape"]]
            ck = combine_knobs(kn)
            stored = c["stored"]
            cfg = CombineCfg.from_knobs(
                ck,
                world=tp,
                model_dim=D,
                topk=k,
                stored=stored,
                gemma=c["gemma"],
                eps=EPS,
                mx_keep_bf16=True,
            )
            grid = combine_grid(cfg, dev)
            if (cfg, grid) not in done_c:
                done_c.add((cfg, grid))
                launch = get_combine_launch(cfg, grid)
                z = Int64(0)
                launch._compile_only(
                    Int32(0),
                    Int32(1),
                    Int32(0),
                    *([z] * 17),
                    Stream(torch.cuda.current_stream(dev)),
                )
            pkey = (
                c["shape"],
                kn.prod,
                kn.p_dtype,
                kn.out,
                stored,
                kn.overlap in ("colwin", "both"),
                kn.colwin_n,
                kn.colwin_mode,
                kn.pub,
            )
            prods.setdefault(pkey, (c, kn))
        wts = {}
        for pkey, (c, kn) in sorted(prods.items(), key=lambda x: str(x[0])):
            if c["shape"] not in wts:
                wts.clear()
                torch.cuda.empty_cache()
                wts[c["shape"]] = make_weights(c["shape"], tp, 0, dev)
            wt = wts[c["shape"]]
            inp = make_inputs(c["shape"], c["T"], 0, dev)
            sc = None
            if kn.out == "int16_atomic":
                sc = torch.ones(SHAPES[c["shape"]][2], device=dev)
            call = make_call(wt, inp, False, sc)
            if kn.prod == "ours":
                produce_ours(call, kn, c["stored"])
            else:

                class _C:
                    p_aiter = None

                from aiter.ops.flydsl.tp_sdma.producer_aiter import alloc_p

                _C.p_aiter = alloc_p(c["T"], wt["k"], wt["D"], device=dev)
                produce_aiter(call, kn, _C)
                fused_moe_stock(wt, inp)
            torch.cuda.synchronize()
            print(f"[precompile] tp{tp} {pkey} {time.time() - t0:.0f}s", flush=True)
            del inp, call
    print(
        f"[precompile] {len(done_c)} combine kernels, done in {time.time() - t0:.0f}s"
    )


# --------------------------------------------------------------------------
# single-GPU producer component check


def component(tp, shape, T, variants):
    """Our/aiter producer's local sum (decoded P / O / O32) vs the fp32 oracle
    for this rank's shard (relRMS <= 2e-2, the a4w4 tolerance), one GPU."""
    from aiter.ops.flydsl.tp_sdma.knobs import TpMoeKnobs
    from aiter.ops.flydsl.tp_sdma.layer import produce_aiter, produce_ours

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    wt = make_weights(shape, tp, 0, dev)
    inp = make_inputs(shape, T, 0, dev)
    loc = oracle_local(wt, inp)
    ok = True
    for v in variants:
        kv = dict(item.split("=") for item in v.split(",") if item)
        stored = int(kv.pop("stored")) if "stored" in kv else None
        kn = TpMoeKnobs(**kv)
        sc = None
        if kn.out == "int16_atomic":
            sc = calibrate_scales(wt, make_inputs(shape, T, 99, dev), False)
        call = make_call(wt, inp, False, sc)
        try:
            if kn.prod == "ours":
                _, lp = produce_ours(call, kn, stored)
            else:

                class _C:
                    p_aiter = None

                from aiter.ops.flydsl.tp_sdma.producer_aiter import alloc_p

                _C.p_aiter = alloc_p(T, wt["k"], wt["D"], device=dev)
                produce_aiter(call, kn, _C)
                lp = None

                class _Ctx:
                    last_prod = None
                    p_aiter = _C.p_aiter

            ctx = _Ctx if lp is None else type("X", (), {"last_prod": lp})
            got = local_from_prod(ctx, None, call)
            torch.cuda.synchronize()
            r = rel(got, loc)
            fin = bool(torch.isfinite(got).all())
            good = fin and r <= 2e-2
            ovf = (
                int(lp.ctrl[15].item()) if lp is not None and lp.o32 is not None else 0
            )
            print(
                f"[component] tp{tp} {shape} T{T} {v}: relRMS {r:.3e} finite {fin} "
                f"ovf {ovf} {'ok' if good else 'FAILED'}",
                flush=True,
            )
        except (ValueError, NotImplementedError, RuntimeError) as exc:
            print(
                f"[component] tp{tp} {shape} T{T} {v}: {type(exc).__name__}: {str(exc)[:300]}"
            )
            good = False
        ok &= good
    s_o = fused_moe_stock(wt, inp)
    print(
        f"[component] tp{tp} {shape} T{T} stock fused_moe: relRMS {rel(s_o, loc):.3e}"
    )
    return ok


# --------------------------------------------------------------------------
# driver


def spawn(tp, fn, *args, timeout=None):
    """One process per rank (spawn); every child dies with the parent."""
    import multiprocessing as mp

    from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

    init = get_distributed_init_method(get_ip(), get_open_port())
    ctxm = mp.get_context("spawn")
    timeout = timeout or float(os.environ.get("TP_LAYER_TIMEOUT", "900"))
    pool = ctxm.Pool(processes=tp, initializer=_die_with_parent)
    try:
        futs = [pool.apply_async(fn, (r, tp, init, *args)) for r in range(tp)]
        deadline = time.time() + timeout
        out = []
        for f in futs:
            out.append(f.get(timeout=max(1.0, deadline - time.time())))
        return out
    finally:
        pool.terminate()
        pool.join()


def check_rows(rows):
    fails = []
    for r in rows:
        where = f"case {r.get('case', r.get('prod'))} rank {r['rank']} it {r.get('it', r.get('rep'))}"
        if "error" in r:
            fails.append(f"{where}: {r['error']}")
            continue
        if r["nan"] or r.get("mx_nan"):
            fails.append(f"{where}: NaN/Inf")
        for n in ("res", "out", "mx"):
            if f"{n}_rel" in r and r[f"{n}_rel"] > BOUND * r[f"{n}_stock"]:
                fails.append(
                    f"{where}: {n} relRMS {r[f'{n}_rel']:.4g} > {BOUND} x stock "
                    f"{r[f'{n}_stock']:.4g}"
                )
        for n in ("res", "out"):
            if f"{n}_p" in r and r[f"{n}_p"] > P9999_RATIO * max(
                r[f"{n}_p_stock"], 1e-6
            ):
                fails.append(
                    f"{where}: {n} p99.99 |err| {r[f'{n}_p']:.4g} > 4 x stock "
                    f"{r[f'{n}_p_stock']:.4g}"
                )
        if r.get("refused") is False:
            fails.append(f"{where}: host_gated was not refused under capture")
    return fails


def summarize(rows, cases):
    fails = check_rows(rows)
    out = []
    for c in cases:
        rs = [r for r in rows if r.get("case") == c["id"]]
        s = {"id": c["id"], "label": c["label"], "n": len(rs)}
        for n in ("out", "res", "mx"):
            have = [r for r in rs if f"{n}_rel" in r]
            if have:
                w = max(have, key=lambda r: r[f"{n}_rel"] / max(r[f"{n}_stock"], 1e-12))
                s[f"{n}_rel"], s[f"{n}_stock"] = w[f"{n}_rel"], w[f"{n}_stock"]
                s[f"{n}_ratio"] = w[f"{n}_rel"] / max(w[f"{n}_stock"], 1e-12)
        pr = [r for r in rs if "p_rel" in r]
        if pr:
            s["p_rel"] = max(r["p_rel"] for r in pr)
            s["p_stock"] = max(r["p_stock"] for r in pr)
        pp = [
            r[f"{n}_p"] / max(r[f"{n}_p_stock"], 1e-6)
            for r in rs
            for n in ("res", "out")
            if f"{n}_p" in r
        ]
        if pp:
            s["p9999_ratio"] = max(pp)
        tag = f"case {c['id']} "
        s["fails"] = [f for f in fails if f.startswith(tag)]
        s["pass"] = bool(rs) and not s["fails"] and len(rs) == 2 * c["tp"]
        out.append(s)
    return out


def print_table(tp, summary):
    print(f"\n### TP{tp}: {sum(s['pass'] for s in summary)}/{len(summary)} cases pass")
    print(
        "| id | case | out ours/stock (ratio) | res ratio | mx ratio | p99.99 | "
        "local P/O relRMS (stock) | pass |"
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
        pl = f"{s['p_rel']:.2e} ({s['p_stock']:.2e})" if "p_rel" in s else "-"
        p = f"{s['p9999_ratio']:.2f}" if "p9999_ratio" in s else "-"
        print(
            f"| {s['id']} | {s['label']} | {o} | {f('res')} | {f('mx')} | {p} | {pl} | "
            f"{'PASS' if s['pass'] else 'FAIL'} |"
        )
    for s in summary:
        for msg in s["fails"][:2]:
            print(f"  FAIL {msg}")
    sys.stdout.flush()


def build_cases(args):
    cases = []
    if not args.main_only:
        ap = all_pairs(seed=args.seed, tp=args.tp)
        if args.data:
            ap = [c for c in ap if c["data"] in args.data]
        cases = [to_case(i, c, args.tp) for i, c in enumerate(ap)]
    if args.main or args.main_only:
        cases += main_cases(args.tp, tuple(args.main_tokens))
    if args.ids:
        cases = [c for c in cases if c["id"] in args.ids]
    if args.max_cases:
        cases = cases[: args.max_cases]
    return cases


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ids", type=int, nargs="*")
    ap.add_argument("--data", nargs="*", help="restrict all-pairs to these data keys")
    ap.add_argument("--max-cases", type=int, default=0)
    ap.add_argument("--main", action="store_true", help="add the main cases")
    ap.add_argument("--main-only", action="store_true")
    ap.add_argument("--main-tokens", type=int, nargs="*", default=[16384])
    ap.add_argument("--list", action="store_true", help="print the cases and exit")
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--graph-shape", default="ds")
    ap.add_argument("--graph-T", type=int, default=4096)
    ap.add_argument("--replays", type=int, default=4)
    ap.add_argument("--prods", nargs="*", default=["aiter", "ours"])
    ap.add_argument("--precompile", action="store_true")
    ap.add_argument("--precompile-tps", type=int, nargs="*", default=None)
    ap.add_argument("--component", nargs="*", help="one GPU: producer variants")
    ap.add_argument("--shape", default="ds")
    ap.add_argument("-T", type=int, default=4093)
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args()

    if args.component is not None:
        ok = component(args.tp, args.shape, args.T, args.component or ["prod=ours"])
        sys.exit(0 if ok else 1)

    if args.graph:
        cfg = {
            "shape": args.graph_shape,
            "T": args.graph_T,
            "replays": args.replays,
            "prods": args.prods,
        }
        rows = spawn(args.tp, _run_rank_graph, cfg)
        rows = [r for rr in rows for r in rr]
        fails = check_rows(rows)
        print(f"\n### graph TP{args.tp} {cfg}")
        print(
            "| prod | replay | out ratio (worst rank) | res ratio | refused host_gated |"
        )
        print("|---|---|---|---|---|")
        for prod in args.prods:
            for rep in [*range(args.replays), "burst"]:
                rs = [r for r in rows if r["prod"] == prod and r["rep"] == rep]
                if not rs:
                    continue
                if any("error" in r for r in rs):
                    print(f"| {prod} | {rep} | error | | |")
                    continue
                o = max(r["out_rel"] / r["out_stock"] for r in rs)
                rr = max(r["res_rel"] / r["res_stock"] for r in rs)
                print(f"| {prod} | {rep} | {o:.3f} | {rr:.3f} | {rs[0]['refused']} |")
        for f in fails:
            print("  FAIL", f)
        print("GRAPH", "PASS" if not fails else "FAIL")
        if args.out:
            with open(args.out, "w") as fh:
                json.dump({"args": vars(args), "rows": rows}, fh, indent=1)
        sys.exit(1 if fails else 0)

    cases = build_cases(args)
    if args.list:
        for c in cases:
            print(c["id"], c["label"])
        print(len(cases), "cases")
        return
    if args.precompile:
        precompile(cases, args.precompile_tps or [args.tp])
        return
    print(f"TP{args.tp}: {len(cases)} cases", flush=True)
    rows = spawn(args.tp, _run_rank, cases)
    rows = [r for rr in rows for r in rr]
    summary = summarize(rows, cases)
    print_table(args.tp, summary)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(
                {"args": vars(args), "cases": cases, "summary": summary, "rows": rows},
                fh,
                indent=1,
            )
    sys.exit(0 if all(s["pass"] for s in summary) else 1)


if __name__ == "__main__":
    main()
