# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""End-to-end time of the TP MXFP4 MoE layer vs the stock chain.

``python3`` this file ``--tp N --shape ds|q38 -T 16384 --arms ...`` (spawn per
rank; run inside one gpu-launch lease). Every arm runs the whole layer on the
same inputs, including sort, quant, producer, combine and epilogue:

- ``stock``: aiter ``fused_moe`` -> FlyDSL ``QuickAllReduceInt4`` (+ its fused
  add + RMSNorm at D 8192, else ``rmsnorm2d_fwd_with_add``);
- ``stock_mx``: ``stock`` + ``per_1x32_f4_quant_hip``;
- ``stock_moe``: ``fused_moe`` alone; ``stock_ar``: the QR + norm alone;
- ``ours:k=v,...``: ``tp_moe_layer`` with those knobs (``stored=m`` for the
  hybrid; defaults from ``TpMoeKnobs``);
- ``prod:k=v,...``: the producer alone (sort + quant + producer), for the
  producer A/B (plan K5).

Protocol (plan section 8.3): every arm is compiled and warmed before timing
(``--graph``: then captured once into a CUDA graph and timed as replays, so
host load does not enter; arms that refuse capture stay eager and are marked);
rounds are interleaved with a rotating arm order; each (round, arm) sample is
``iters`` back-to-back calls timed with CUDA events after a barrier, and the
sample of a round is the max over ranks. Reported: median, p95, min, and the
paired median ratio vs ``stock`` (per-round ratios).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import test_layer as tl
import torch


def parse_arm(spec: str):
    """``(kind, knob kwargs, stored)``."""
    kind, _, rest = spec.partition(":")
    kv, stored = {}, None
    for item in filter(None, rest.split(",")):
        k, v = item.split("=")
        if k == "stored":
            stored = int(v)
            continue
        kv[k] = int(v) if v.isdigit() else v
    return kind, kv, stored


def _run_rank(rank, tp, init, cfg):
    import torch.distributed as dist

    import aiter
    from aiter.ops.flydsl.quick_allreduce_int4 import QuickAllReduceInt4
    from aiter.ops.flydsl.tp_sdma.knobs import TpMoeKnobs
    from aiter.ops.flydsl.tp_sdma.layer import (
        TpMoeContext,
        produce_aiter,
        produce_ours,
        tp_moe_layer,
    )

    shape, T, arms = cfg["shape"], cfg["T"], cfg["arms"]
    rounds, iters = cfg["rounds"], cfg["iters"]
    dev, gloo = tl._init(rank, tp, init)
    E, k, D = tl.SHAPES[shape]
    wt = tl.make_weights(shape, tp, rank, dev)
    inp = tl.make_inputs(shape, T, seed=0, device=dev)
    parsed = {a: parse_arm(a) for a in arms}
    knobs = {
        a: TpMoeKnobs(**kv)
        for a, (kind, kv, _) in parsed.items()
        if not kind.startswith("stock")
    }
    sdma = sorted(
        {kn.xport for kn in knobs.values() if kn.xport in ("own_pkt", "host_gated")}
    ) or ["own_pkt"]
    wires = sorted({kn.wire for kn in knobs.values()} | {"int4"})
    ctxs = {}
    for q in sorted({kn.q_per_peer for kn in knobs.values()}):
        ctxs[q] = TpMoeContext(
            group=gloo,
            device=dev,
            max_tokens=T,
            model_dim=D,
            topk=k,
            num_experts=E,
            inter_dim=tl.inter_dim(tp),
            sdma=tuple(sdma),
            q_per_peer=q,
            wires=tuple(wires),
        )
    qr = QuickAllReduceInt4(group=gloo, device=dev, rank=rank, world_size=tp)
    sc = None
    if any(kn.out == "int16_atomic" for kn in knobs.values()):
        sc = tl.calibrate_scales(wt, tl.make_inputs(shape, T, 99, dev), False)
    call = tl.make_call(wt, inp, False, sc)
    res = inp["residual"]
    w = inp["norm_weight"]
    out = torch.empty_like(res)
    r_out = torch.empty_like(res)
    arbuf = torch.empty_like(res)

    def stock_moe():
        return tl.fused_moe_stock(wt, inp)

    def stock_ar(o):
        if D == 8192:
            qr.allreduce_rmsnorm(o, res, w, tl.EPS, out, r_out)
        else:
            qr.allreduce(o, arbuf)
            aiter.rmsnorm2d_fwd_with_add(out, arbuf, res, r_out, w, tl.EPS)

    o_fixed = stock_moe()
    fns = {}
    for a, (kind, kv, stored) in parsed.items():
        if kind.startswith("stock"):
            fns[a] = {
                "stock": lambda: stock_ar(stock_moe()),
                "stock_mx": lambda: (
                    stock_ar(stock_moe()),
                    aiter.per_1x32_f4_quant_hip(out, shuffle=True),
                ),
                "stock_moe": stock_moe,
                "stock_ar": lambda: stock_ar(o_fixed),
            }[a]
            continue
        kn = knobs[a]
        ctx = ctxs[kn.q_per_peer]
        if kind == "prod":
            if kn.prod == "ours":
                fns[a] = lambda kn=kn, st=stored: produce_ours(call, kn, st)
            else:
                fns[a] = lambda kn=kn, ctx=ctx: produce_aiter(call, kn, ctx)
        else:
            fns[a] = lambda kn=kn, ctx=ctx, st=stored: tp_moe_layer(
                call, kn, ctx, stored=st, out=out
            )
    # Compile and warm every arm, then check for timeouts.
    t0 = time.time()
    bad = {}
    for a, fn in fns.items():
        try:
            for _ in range(2):
                fn()
            torch.cuda.synchronize()
        except (ValueError, NotImplementedError, RuntimeError) as exc:
            bad[a] = f"{type(exc).__name__}: {exc}"[:300]
        dist.barrier(group=gloo)
    for ctx in ctxs.values():
        ctx.check_error()
    if rank == 0:
        print(f"[rank0] warm {len(fns)} arms in {time.time() - t0:.0f}s", flush=True)
    names = [a for a in fns if a not in bad]
    eager = {}
    graphs = []
    if cfg.get("graph"):
        # One captured call per arm, replayed: no host work in the timing.
        for a in names:
            g = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g):
                    fns[a]()
            except (ValueError, NotImplementedError, RuntimeError) as exc:
                eager[a] = f"{type(exc).__name__}: {exc}"[:200]
                torch.cuda.synchronize()
                dist.barrier(group=gloo)
                continue
            graphs.append(g)
            fns[a] = g.replay
            torch.cuda.synchronize()
            dist.barrier(group=gloo)
        for a in names:
            if a not in eager:
                fns[a]()
        torch.cuda.synchronize()
        dist.barrier(group=gloo)
        for ctx in ctxs.values():
            ctx.check_error()
    samples = {a: [] for a in names}
    for r in range(rounds):
        order = names[r % len(names) :] + names[: r % len(names)]
        for a in order:
            torch.cuda.synchronize()
            dist.barrier(group=gloo)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(iters):
                fns[a]()
            e1.record()
            torch.cuda.synchronize()
            samples[a].append(e0.elapsed_time(e1) * 1000.0 / iters)
    errs = []
    for ctx in ctxs.values():
        try:
            ctx.check_error()
        except RuntimeError as exc:
            errs.append(str(exc))
    for ctx in ctxs.values():
        ctx.close()
    qr.close()
    dist.destroy_process_group()
    del graphs
    return {"samples": samples, "bad": bad, "errors": errs, "eager": eager}


def pctl(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, round(q * (len(s) - 1)))]


def summarize(ranks, arms, rounds, base="stock"):
    rows = []
    bad = {}
    eager = {}
    for r in ranks:
        bad.update(r["bad"])
        eager.update(r.get("eager", {}))
    per = {}
    for a in arms:
        if a in bad:
            rows.append({"arm": a, "error": bad[a]})
            continue
        per[a] = [max(r["samples"][a][i] for r in ranks) for i in range(rounds)]
    for a in arms:
        if a not in per:
            continue
        xs = per[a]
        row = {
            "arm": a,
            "rank_median_us": [statistics.median(r["samples"][a]) for r in ranks],
            "median_us": statistics.median(xs),
            "p95_us": pctl(xs, 0.95),
            "min_us": min(xs),
        }
        if a in eager:
            row["eager_only"] = eager[a]
        if base in per and a != base:
            ratios = [x / b for x, b in zip(xs, per[base])]
            row["vs_stock"] = statistics.median(ratios) - 1.0
        rows.append(row)
    return rows


def print_rows(title, rows):
    print(
        f"\n| arm ({title}) | median us | p95 us | min us | vs stock (paired) "
        "| per-rank medians |"
    )
    print("|---|---|---|---|---|---|")
    for r in rows:
        if "error" in r:
            print(f"| {r['arm']} | error: {r['error'][:120]} | | | |")
            continue
        vs = f"{100 * r['vs_stock']:+.1f}%" if "vs_stock" in r else "-"
        if "eager_only" in r:
            vs += " (eager)"
        print(
            f"| {r['arm']} | {r['median_us']:.1f} | {r['p95_us']:.1f} | "
            f"{r['min_us']:.1f} | {vs} | "
            + " ".join(f"{x:.0f}" for x in r["rank_median_us"])
            + " |"
        )
    sys.stdout.flush()


def run(tp, shape, T, arms, rounds=9, iters=5, graph=False):
    """Run one bench (spawn per rank) and return the summary rows."""
    cfg = {
        "shape": shape,
        "T": T,
        "arms": arms,
        "rounds": rounds,
        "iters": iters,
        "graph": graph,
    }
    ranks = tl.spawn(tp, _run_rank, cfg)
    errs = [e for r in ranks for e in r["errors"]]
    rows = summarize(ranks, arms, rounds)
    return rows, errs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--shape", choices=list(tl.SHAPES), default="ds")
    ap.add_argument("-T", type=int, default=16384)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument(
        "--arms",
        nargs="*",
        default=["stock", "ours:prod=ours", "ours:prod=aiter"],
    )
    ap.add_argument(
        "--graph", action="store_true", help="time CUDA-graph replays of each arm"
    )
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args()
    rows, errs = run(
        args.tp, args.shape, args.T, args.arms, args.rounds, args.iters, args.graph
    )
    mode = "graph" if args.graph else "eager"
    print_rows(f"{args.shape} T{args.T}, TP{args.tp}, {mode}", rows)
    for e in errs:
        print("ERROR", e)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"args": vars(args), "rows": rows, "errors": errs}, fh, indent=1)
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
