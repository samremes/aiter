# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Runtime correctness of the one-launch TP MXFP4 MoE layer (``fuse=1``,
``aiter.ops.flydsl.tp_sdma.fused.tp_moe_fused``).

Spawns one process per rank (TP2/TP4/TP8). Every rank holds its own I shard of
random MXFP4 weights (rank-seeded) and the replicated X / routing / residual.
Each case is checked against an independent fp32 oracle (plan section 9.1):
dequantized weights, the a4w4 contract for X and h (as
``op_tests/test_fmoe_mxfp4_flydsl.py``), fp32 top-k sum, fp32 sum over ranks,
fp32 residual add and (Gemma)RMSNorm. The bound: relRMS(ours - oracle) <=
1.25 x relRMS(stock - oracle) for ``out``, ``residual_out`` and the dequantized
MXFP4, no NaN/Inf, p99.99 |err| <= 4 x stock. Stock is aiter two-stage
``fused_moe`` (bf16 O_r) -> FlyDSL ``QuickAllReduceInt4`` (+ its fused RMSNorm
at hidden 8192, else a bf16 add + RMSNorm) -> ``per_1x32_f4_quant_hip``.

AG inboxes start NaN-filled; each case runs ``--iters`` times (default 2) on
different X (x, then -0.5 x), so both epoch parities are used and a stale
inbox, send buffer or idle_a mark cannot pass the second call.

``python3 op_tests/multigpu_tests/tp_sdma/test_fused.py --tp 2 --set dev``
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool, freeze_support

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
for _p in (_REPO_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
from test_combine import (
    ARCH,
    EPS,
    SUPPORTED_ARCHS,
    _die_with_parent,
    check_rows,
    make_residual,
    mx_dequant,
    mx_unshuffle_index,
    p9999,
    print_table,
    rel,
    rmsnorm,
    summarize,
)

import aiter
from aiter.dist.utils import (
    get_distributed_init_method,
    get_ip,
    get_open_port,
)

# name: (E, k, D, I) per rank
SHAPES = {
    "ds": (256, 8, 7168, 256),
    "q38": (512, 10, 8192, 256),
    "s4k": (33, 6, 4096, 256),
}
BASE = {
    "prod": "ours",
    "fuse": 1,
    "xport": "own_pkt",
    "epi": "inline_seg",
    "wire": "int4",
    "overlap": "rowseg",
    "seg_split": "u2",
    "cmb_start": "after_barrier",
}
# Knob variants (merged into BASE).
V_MAIN = [
    {},
    {"p_dtype": "fp8_1x32", "epi_out": "mxfp4"},
    {"out": "int16_atomic", "overlap": "none"},
    {"overlap": "none", "epi_out": "mxfp4"},
    {"seg_split": "d3", "gemma": True},
]
V_IDLE = [
    {"cmb_start": "idle_a"},
    {"cmb_start": "idle_wg", "epi_out": "mxfp4"},
    {"cmb_start": "idle_a", "p_dtype": "fp8_1x32", "seg_split": "d3"},
    {"cmb_start": "idle_a", "overlap": "none", "epi_out": "mxfp4"},
]
V_COLWIN = [
    {"overlap": "colwin", "colwin_n": 2048, "colwin_mode": "two_phase"},
    {"overlap": "colwin", "colwin_n": 4096, "colwin_mode": "pp_first"},
    {
        "overlap": "both",
        "colwin_n": 2048,
        "colwin_mode": "two_phase",
        "seg_split": "u2",
    },
    {"overlap": "both", "colwin_n": 4096, "colwin_mode": "pp_first", "seg_split": "d3"},
    {"overlap": "colwin", "colwin_n": 2048, "out": "int16_atomic"},
    {"overlap": "colwin", "colwin_n": 4096, "p_dtype": "fp8_1x32", "epi_out": "mxfp4"},
]
# FUSED-PERF levers (fused-perf-notes.md).
V_PERF = [
    {"epi_rows": 2},
    {"epi_rows": 4, "epi_out": "mxfp4"},
    {"epi_rows": 4, "p_dtype": "fp8_1x32", "seg_split": "d3", "gemma": True},
    {"epi_rows": 4, "cmb_start": "idle_wg", "overlap": "none"},
    {"e_unroll": 3, "p_dtype": "fp8_1x32", "epi_rows": 2},
    {"e_unroll": 2, "cmb_start": "idle_wg", "overlap": "none", "p_dtype": "fp8_1x32"},
    {"e_unroll": 4, "seg_split": "d3", "epi_out": "mxfp4"},
    {"e_unroll": 3, "prio": "b", "tail": "split2", "p_dtype": "fp8_1x32"},
    {"prio": "bmma", "tail": "split2", "cmb_start": "idle_wg", "overlap": "none"},
    {"prio": "bmma_merge", "tail": "split2", "e_unroll": 2, "epi_rows": 4},
    {"cmb_waves": 8, "e_unroll": 3, "prio": "b", "p_dtype": "fp8_1x32"},
    {"cmb_waves": 8, "e_unroll": 2, "overlap": "none", "epi_out": "mxfp4"},
    {"cmb_waves": 8, "e_unroll": 4, "tail": "split2", "prio": "bmma", "gemma": True},
]
# CLIMB tuned fused configs (climb-notes.md).
V_CLIMB = [
    {"p_dtype": "fp8_1x32", "prio": "b", "e_unroll": 2, "cmb_waves": 8},
    {"prio": "bmma", "tail": "split2", "e_unroll": 3},
    {"prio": "b", "e_unroll": 3, "epi_out": "mxfp4"},
]
SETS = {
    # (shape, T) x variants
    "dev": [("s4k", 517, V_MAIN)],
    "dev_idle": [("s4k", 517, V_IDLE), ("s4k", 4093, V_IDLE[:1])],
    "dev_colwin": [("s4k", 517, V_COLWIN)],
    "odd": [("ds", 4093, V_MAIN + V_IDLE[:1] + V_COLWIN[:3])],
    "main": [("ds", 16384, V_MAIN), ("q38", 16384, V_MAIN)],
    "main_idle": [("ds", 16384, V_IDLE), ("q38", 16384, V_IDLE[:1])],
    "main_colwin": [("ds", 16384, V_COLWIN), ("q38", 16384, V_COLWIN[:3])],
    "tp8": [
        ("ds", 16384, [V_MAIN[0], V_MAIN[1], V_IDLE[0], V_IDLE[1], V_COLWIN[1]]),
        ("q38", 16384, [V_MAIN[0], V_IDLE[1], V_COLWIN[2]]),
    ],
    "q38_odd": [("q38", 1001, V_MAIN[:2] + V_IDLE[:1] + V_COLWIN[2:3])],
    "dev_perf": [("s4k", 517, V_PERF), ("ds", 4093, V_PERF[1:3] + V_PERF[7:])],
    "main_perf": [("ds", 16384, V_PERF), ("q38", 16384, V_PERF[:3])],
    "climb": [("ds", 16384, V_CLIMB[:2]), ("q38", 16384, V_CLIMB[::2])],
}


def build_cases(set_names):
    cases = []
    for name in set_names:
        for shape, T, variants in SETS[name]:
            for v in variants:
                v = dict(v)
                gemma = bool(v.pop("gemma", False))
                kn = dict(BASE, **v)
                diff = {k: x for k, x in kn.items() if BASE.get(k) != x}
                label = f"{shape} T{T} " + " ".join(f"{k}={x}" for k, x in diff.items())
                cases.append(
                    {
                        "id": len(cases),
                        "label": label + (" gemma" if gemma else ""),
                        "shape": shape,
                        "T": T,
                        "knobs": kn,
                        "gemma": gemma,
                    }
                )
    return cases


# --------------------------------------------------------------------------
# per-rank problem, oracle and stock


def _dq(q, s):
    from aiter.utility import fp4_utils

    v = fp4_utils.mxfp4_to_f32(q.view(torch.uint8))
    sc = fp4_utils.e8m0_to_f32(s.view(torch.uint8)).view(*v.shape[:-1], -1)
    return (v.view(*v.shape[:-1], -1, 32) * sc.unsqueeze(-1)).view(v.shape)


def make_moe(T, E, k, D, I, rank, device, seed=7):
    """Replicated X / routing (seed), this rank's weights (seed, rank)."""
    from aiter.fused_moe import fused_topk
    from aiter.ops.quant import per_1x32_f4_quant
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility import fp4_utils

    g = torch.Generator(device=device).manual_seed(seed * 1009 + T + D)
    x = torch.randn((T, D), generator=g, device=device).to(torch.bfloat16)
    score = torch.randn((T, E), generator=g, device=device).to(torch.bfloat16)
    tw, ti = fused_topk(x, score, k, True)
    gw = torch.Generator(device=device).manual_seed(seed * 7919 + 101 * rank + E + D)
    w1 = (torch.randn((E, 2 * I, D), generator=gw, device=device) / 10).to(
        torch.bfloat16
    )
    w1q, w1s = per_1x32_f4_quant(w1)
    del w1
    w2 = (torch.randn((E, D, I), generator=gw, device=device) / 10).to(torch.bfloat16)
    w2q, w2s = per_1x32_f4_quant(w2)
    del w2
    return {
        "x": x,
        "tw": tw,
        "ti": ti,
        "w1q": w1q,
        "w1s": w1s,
        "w2q": w2q,
        "w2s": w2s,
        "w1_sh": shuffle_weight(w1q, (16, 16)),
        "w2_sh": shuffle_weight(w2q, (16, 16)),
        "w1_ss": fp4_utils.e8m0_shuffle(w1s),
        "w2_ss": fp4_utils.e8m0_shuffle(w2s),
        "E": E,
        "k": k,
        "D": D,
        "I": I,
    }


def oracle_moe(m, x):
    """fp32 MoE output of this rank's shard: a4w4 contract for X and h."""
    from aiter.ops.quant import per_1x32_f4_quant

    T, D = x.shape
    E, I = m["E"], m["I"]
    xq, xs = per_1x32_f4_quant(x)
    xd = _dq(xq, xs)
    out = torch.zeros((T, D), dtype=torch.float32, device=x.device)
    w1s = m["w1s"].view(E, -1)
    w2s = m["w2s"].view(E, -1)
    for e in range(E):
        tok, slot = torch.nonzero(m["ti"] == e, as_tuple=True)
        if tok.numel() == 0:
            continue
        w1 = _dq(m["w1q"][e], w1s[e])
        w2 = _dq(m["w2q"][e], w2s[e])
        gu = xd[tok] @ w1.t()
        h = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
        hq, hs = per_1x32_f4_quant(h)
        h = _dq(hq, hs)
        out.index_add_(0, tok, (h @ w2.t()) * m["tw"][tok, slot].unsqueeze(-1))
    return out


def stock_moe(m, x):
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe

    return fused_moe(
        x,
        m["w1_sh"],
        m["w2_sh"],
        m["tw"],
        m["ti"],
        w1_scale=m["w1_ss"],
        w2_scale=m["w2_ss"],
        quant_type=QuantType.per_1x32,
        activation=ActivationType.Silu,
    )


def call_of(m, x, residual, weight, gemma, col_scales=None):
    from aiter.ops.flydsl.tp_sdma.types import TpMoeCall

    return TpMoeCall(
        x=x,
        topk_ids=m["ti"],
        topk_weights=m["tw"],
        w1=m["w1_sh"],
        w2=m["w2_sh"],
        w1_scale=m["w1_ss"],
        w2_scale=m["w2_ss"],
        residual=residual,
        norm_weight=weight,
        eps=EPS,
        gemma=gemma,
        col_scales=col_scales,
    )


def int16_scales(m, x, k):
    """Per-rank int16 column scales from our TP bf16 stored-k producer."""
    from aiter.ops.flydsl.fmoe_mxfp4 import (
        calibrate_int16_scales,
        fmoe_mxfp4_g1u1_flydsl,
    )
    from aiter.ops.flydsl.tp_sdma.fused import _front_end

    call = call_of(m, x, x, x[0], False)
    sti, sw, sei, nvi, o, xq, xs = _front_end(call, m["E"], zero_o=False)
    res = fmoe_mxfp4_g1u1_flydsl(
        o,
        xq,
        m["w1_sh"],
        m["w2_sh"],
        sti,
        sw,
        sei,
        nvi,
        xs,
        m["w1_ss"],
        m["w2_ss"],
        rows=64,
        stored=k,
        topk=k,
        ws=2,
        tp=True,
    )
    return calibrate_int16_scales(res.p, k)


def _run_rank(rank, tp, init_method, cases, iters):
    import torch.distributed as dist

    from aiter.ops.flydsl.quick_allreduce_int4 import QuickAllReduceInt4
    from aiter.ops.flydsl.tp_sdma.context import TpCombineContext
    from aiter.ops.flydsl.tp_sdma.fused import tp_moe_fused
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
    rows, ctxs, moes, memo = [], {}, {}, {}
    try:
        for case in cases:
            E, k, D, I = SHAPES[case["shape"]]
            T = case["T"]
            ctx = ctxs.get(D)
            if ctx is None:
                maxT = max(c["T"] for c in cases if SHAPES[c["shape"]][2] == D)
                # Head room for the column-window row unit.
                ctx = ctxs[D] = TpCombineContext(
                    group=gloo,
                    device=device,
                    max_rows=maxT + 64,
                    model_dim=D,
                    wires=("int4",),
                    sdma=("own_pkt",),
                )
            key = (case["shape"], T)
            if key not in moes:
                moes.clear()
                memo.clear()
                torch.cuda.empty_cache()
                moes[key] = make_moe(T, E, k, D, I, rank, device)
            m = moes[key]
            for par in (0, 1):
                ctx.ag_inbox(par).fill_(0xFF)
            torch.cuda.synchronize()
            dist.barrier(group=gloo)
            knobs = TpMoeKnobs(**case["knobs"])
            gemma = case["gemma"]
            res, w = make_residual(T, D, device)
            for it in range(iters):
                x = m["x"] if it == 0 else (m["x"].float() * -0.5).to(torch.bfloat16)
                if it not in memo:
                    x32 = oracle_moe(m, x)
                    dist.all_reduce(x32)
                    memo[it] = (x32, stock_moe(m, x))
                x32, o_bf = memo[it]
                xr = x32 + res.float()
                ref = rmsnorm(xr, w, gemma)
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
                sc = int16_scales(m, x, k) if knobs.out == "int16_atomic" else None
                torch.cuda.synchronize()
                dist.barrier(group=gloo)
                outs = tp_moe_fused(call_of(m, x, res, w, gemma, sc), knobs, ctx)
                torch.cuda.synchronize()
                row = {"case": case["id"], "it": it, "rank": rank}
                try:
                    ctx.check_error()
                except RuntimeError as exc:
                    row["error"] = str(exc)
                    rows.append(row)
                    ctx.err.zero_()
                    for tr in ctx.transports.values():
                        if hasattr(tr, "clear_err"):
                            tr.clear_err()
                    continue
                if knobs.cmb_start != "after_barrier":
                    # Diagnostic: segment-0 blocks pre-encoded by idle_a.
                    ws = ctx._fused_ws
                    row["pre_blocks"] = int((ws[T:] == ctx.host_epoch).sum())
                    if os.environ.get("TP_FUSED_COUNTS") == "1":
                        row["dbg"] = ctx.ctrl[48:54].tolist()
                        print(
                            f"rank {rank} case {case['id']} it {it} ctrl[48:54]",
                            row["dbg"],
                        )
                out, r_out = outs.out, outs.residual_out
                row.update(
                    res_rel=rel(r_out, xr),
                    res_stock=rel(s_res, xr),
                    res_p=p9999(r_out, xr),
                    res_p_stock=p9999(s_res, xr),
                    nan=bool(
                        not torch.isfinite(r_out.float()).all()
                        or (out is not None and not torch.isfinite(out.float()).all())
                    ),
                )
                # Diagnostics (not gated): the all-reduced MoE part alone, and
                # the worst per-row out error ratio vs stock.
                row["ar_rel"] = rel(r_out.float() - res.float(), x32)
                row["ar_stock"] = rel(s_res.float() - res.float(), x32)
                if out is not None:
                    eo = (out.float() - ref).norm(dim=1)
                    es = (s_out.float() - ref).norm(dim=1).clamp_min(1e-12)
                    row["row_ratio_max"] = float((eo / es).max())
                    row["row_ratio_argmax"] = int((eo / es).argmax())
                    dump = os.environ.get("TP_FUSED_DUMP")
                    if dump and rank == 0 and it == 0:
                        torch.save(
                            {
                                "out": out.cpu(),
                                "s_out": s_out.cpu(),
                                "ref": ref.cpu(),
                                "r_out": r_out.cpu(),
                                "s_res": s_res.cpu(),
                                "xr": xr.cpu(),
                                "res": res.cpu(),
                                "w": w.cpu(),
                            },
                            f"{dump}_case{case['id']}.pt",
                        )
                if out is not None:
                    row.update(
                        out_rel=rel(out, ref),
                        out_stock=rel(s_out, ref),
                        out_p=p9999(out, ref),
                        out_p_stock=p9999(s_out, ref),
                    )
                if knobs.epi_out == "mxfp4":
                    mx = mx_dequant(outs.x_q, outs.x_s, T, D)
                    row.update(
                        mx_rel=rel(mx, ref),
                        mx_stock=rel(s_mx, ref),
                        mx_nan=bool(not torch.isfinite(mx).all()),
                    )
                    if out is not None:
                        a_q, a_s = aiter.per_1x32_f4_quant_hip(out, shuffle=True)
                        idx = mx_unshuffle_index(T, D, device).view(-1)
                        row["mx_bits"] = bool(
                            torch.equal(a_q.view(torch.uint8)[:T], outs.x_q[:T])
                            and torch.equal(
                                a_s.view(torch.uint8).view(-1)[idx],
                                outs.x_s.view(-1)[idx],
                            )
                        )
                rows.append(row)
                del x32, xr, ref, o_bf, s_out, s_res, outs
    finally:
        for ctx in ctxs.values():
            ctx.close()
        qr.close()
        dist.destroy_process_group()
    return rows


def spawn(tp, cases, iters):
    init = get_distributed_init_method(get_ip(), get_open_port())
    timeout = float(os.environ.get("TP_FUSED_TIMEOUT", "900"))
    pool = Pool(processes=tp, initializer=_die_with_parent)
    try:
        futs = [
            pool.apply_async(_run_rank, (r, tp, init, cases, iters)) for r in range(tp)
        ]
        ranks = [f.get(timeout=timeout) for f in futs]
    except Exception:
        pool.terminate()
        raise
    else:
        pool.close()
    finally:
        pool.join()
    return [r for rk in ranks for r in rk]


def main():
    if ARCH not in SUPPORTED_ARCHS:
        aiter.logger.warning("fused TP MoE needs gfx950, got %s; skipping", ARCH)
        return
    try:
        import flydsl  # noqa: F401
    except ImportError:
        aiter.logger.warning("FlyDSL is not installed; skipping")
        return
    ap = argparse.ArgumentParser(description="fuse=1 TP MoE layer correctness")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--set", nargs="*", default=["dev"], choices=sorted(SETS))
    ap.add_argument("--ids", type=int, nargs="*", default=None)
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("-o", "--out", default=None, help="JSON rows")
    args = ap.parse_args()
    if torch.cuda.device_count() < args.tp:
        aiter.logger.warning("TP%s needs %s GPUs; skipping", args.tp, args.tp)
        return
    cases = build_cases(args.set)
    if args.ids is not None:
        cases = [c for c in cases if c["id"] in args.ids]
    aiter.logger.info("TP%s: %s cases", args.tp, len(cases))
    rows = spawn(args.tp, cases, args.iters)
    summary = summarize(rows, cases)
    print_table(args.tp, summary)
    pre = [
        (r["case"], r["rank"], r["it"], r["pre_blocks"])
        for r in rows
        if "pre_blocks" in r
    ]
    if pre:
        print("idle_a pre-encoded blocks (case, rank, it, n):", pre)
    for c in cases:
        rs = [r for r in rows if r["case"] == c["id"] and "ar_rel" in r]
        if rs:
            w = max(rs, key=lambda r: r["ar_rel"] / max(r["ar_stock"], 1e-12))
            print(
                f"case {c['id']}: AR relRMS ours {w['ar_rel']:.4f} stock "
                f"{w['ar_stock']:.4f}; worst row out ratio "
                f"{max(r.get('row_ratio_max', 0) for r in rs):.2f}"
            )
    fails = check_rows(rows, cases)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"cases": cases, "rows": rows, "summary": summary}, f, indent=1)
    if fails:
        print(f"{len(fails)} failures")
        sys.exit(1)
    print("all cases pass")


if __name__ == "__main__":
    freeze_support()
    main()
