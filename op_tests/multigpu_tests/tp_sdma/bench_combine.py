# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Layer time of the TP combine alone vs the stock chain, on the same partials.

Per rank: bf16 ``P[T, k, D]`` stored partials, residual and RMSNorm weight.
Arms (each a full layer from P to the normed output):

- ``ours <knobs>``: ``tp_combine`` (top-k sum + INT4/bf16 wire RS + owner
  reduce + AG + add + RMSNorm (+MXFP4)), one launch plus the ctrl memset;
- ``stock``: ``torch.sum(P, 1)`` (bf16 out, fp32 accumulate) then FlyDSL
  ``QuickAllReduceInt4`` with its fused add + RMSNorm (hidden 8192) or plain
  all-reduce + aiter ``rmsnorm2d_fwd_with_add`` (other hidden sizes);
  ``stock_ksum`` / ``stock_ar`` time the two halves; ``stock_mx`` adds
  ``per_1x32_f4_quant_hip`` of the normed output (compare with
  ``epi_out=mxfp4``).

Timing: rounds of interleaved arms (arm order rotates per round); every arm in
a round is preceded by a barrier and timed with CUDA events over ``iters``
back-to-back calls. Reported: median over rounds of the per-call time, max
over ranks, and the p90. Use a fresh ``FLYDSL_RUNTIME_CACHE_DIR`` for claimed
numbers; every arm is compiled and warmed before the first timed round.
"""

import argparse
import json
import os
import statistics
import sys
from multiprocessing import Pool, freeze_support, set_start_method

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from aiter.dist.utils import (
    get_distributed_init_method,
    get_ip,
    get_open_port,
)

set_start_method("spawn", force=True)

SHAPES = {"ds_16k": (16384, 8, 7168), "q38_16k": (16384, 10, 8192)}


def parse_arm(spec):
    """``ours:key=val,key=val`` or ``stock`` / ``stock_mx`` / ``stock_ksum`` / ``stock_ar``."""
    if not spec.startswith("ours"):
        return spec, None
    kv = {}
    if ":" in spec:
        for item in spec.split(":", 1)[1].split(","):
            k, v = item.split("=")
            kv[k] = int(v) if v.isdigit() else v
    return spec, kv


def _run_rank(rank, tp, init, shape, arms, rounds, iters):
    import torch.distributed as dist

    import aiter
    from aiter.ops.flydsl.quick_allreduce_int4 import QuickAllReduceInt4
    from aiter.ops.flydsl.tp_sdma.combine import tp_combine
    from aiter.ops.flydsl.tp_sdma.context import TpCombineContext
    from aiter.ops.flydsl.tp_sdma.knobs import TpMoeKnobs

    dev = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(dev)
    dist.init_process_group(
        "nccl", init_method=init, world_size=tp, rank=rank, device_id=dev
    )
    gloo = dist.new_group(backend="gloo")
    T, k, D = SHAPES[shape]
    gen = torch.Generator(device=dev).manual_seed(rank + 1)
    p = (torch.randn(T, k, D, generator=gen, device=dev) * 0.05).to(torch.bfloat16)
    res0 = torch.randn(T, D, generator=gen, device=dev).to(torch.bfloat16)
    w = (1 + 0.1 * torch.randn(D, generator=gen, device=dev)).to(torch.bfloat16)
    res = res0.clone()
    out = torch.empty_like(res)
    obuf = torch.empty_like(res)
    arbuf = torch.empty_like(res)
    rbuf = torch.empty_like(res)
    sdma = sorted(
        {
            kv.get("xport")
            for _, kv in arms
            if kv and kv.get("xport") in ("own_pkt", "host_gated")
        }
    )
    qpp = max([kv.get("q_per_peer", 1) for _, kv in arms if kv] + [1])
    ctx = TpCombineContext(
        group=gloo,
        device=dev,
        max_rows=T,
        model_dim=D,
        sdma=tuple(sdma),
        q_per_peer=qpp,
    )
    qr = QuickAllReduceInt4(group=gloo, device=dev, rank=rank, world_size=tp)

    def stock_ksum():
        torch.sum(p, dim=1, out=obuf)

    def stock_ar():
        if D == 8192:
            qr.allreduce_rmsnorm(obuf, res, w, 1e-6, out, rbuf)
        else:
            qr.allreduce(obuf, arbuf)
            aiter.rmsnorm2d_fwd_with_add(out, arbuf, res, rbuf, w, 1e-6)

    def stock():
        stock_ksum()
        stock_ar()

    def stock_mx():
        stock()
        aiter.per_1x32_f4_quant_hip(out, shuffle=True)

    fns = {}
    for spec, kv in arms:
        if kv is None:
            fns[spec] = {
                "stock": stock,
                "stock_mx": stock_mx,
                "stock_ksum": stock_ksum,
                "stock_ar": stock_ar,
            }[spec]
            continue
        kv = dict(kv)
        ech = kv.pop("ech", None)
        knobs = TpMoeKnobs(**kv)

        def fn(knobs=knobs, ech=ech):
            tp_combine(p, res, w, 1e-6, knobs, ctx, topk=k, out=out, e_chunk=ech)

        fns[spec] = fn
    # Compile and warm every arm.
    for name, fn in fns.items():
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        dist.barrier(group=gloo)
    ctx.check_error()
    samples = {name: [] for name in fns}
    names = list(fns)
    for r in range(rounds):
        order = names[r % len(names) :] + names[: r % len(names)]
        for name in order:
            res.copy_(res0)
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(iters):
                fns[name]()
            e1.record()
            torch.cuda.synchronize()
            samples[name].append(e0.elapsed_time(e1) * 1000.0 / iters)
    ctx.check_error()
    ctx.close()
    qr.close()
    dist.destroy_process_group()
    return samples


def _die_with_parent():
    import ctypes
    import signal

    ctypes.CDLL("libc.so.6", use_errno=True).prctl(
        1, int(signal.SIGKILL)
    )  # PR_SET_PDEATHSIG


def default_arms(shape):
    epi = "inline_seg"
    arms = ["stock", "stock_mx", "stock_ksum", "stock_ar"]
    for xp in ("cu_direct", "own_pkt"):
        base = f"ours:xport={xp},epi={epi}"
        arms += [f"{base},seg_split={s}" for s in ("u1", "u2", "d3", "d4", "d6")]
    base = f"ours:xport=cu_direct,epi={epi},seg_split=d4"
    arms += [f"{base},cmb_ctas={c}" for c in (16, 32)]
    arms += [f"{base},wire=bf16", f"{base},epi_out=mxfp4", f"{base},issuer=one_wave"]
    arms += [f"ours:xport=cu_push,epi={epi},seg_split=d4"]
    arms += [f"ours:xport=own_pkt,epi={epi},seg_split=d4,signal=atomic_pkt"]
    arms += [f"ours:xport=own_pkt,epi={epi},seg_split=d4,cmb_ctas=32"]
    arms += [f"ours:xport=own_pkt,epi={epi},seg_split=d4,wire=bf16"]
    arms += ["ours:xport=own_pkt,epi=separate,seg_split=d4"]
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--shape", choices=list(SHAPES), default="ds_16k")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument("-o", "--out", default=None)
    args = parser.parse_args()
    if args.arms is None:
        args.arms = default_arms(args.shape)
    arms = [parse_arm(a) for a in args.arms]
    init = get_distributed_init_method(get_ip(), get_open_port())
    pool = Pool(args.tp, initializer=_die_with_parent)
    try:
        futs = [
            pool.apply_async(
                _run_rank, (r, args.tp, init, args.shape, arms, args.rounds, args.iters)
            )
            for r in range(args.tp)
        ]
        ranks = [
            f.get(timeout=float(os.environ.get("TP_COMBINE_TIMEOUT", "900")))
            for f in futs
        ]
    finally:
        pool.terminate()
        pool.join()
    rows = []
    for spec, _ in arms:
        per_round = [max(r[spec][i] for r in ranks) for i in range(args.rounds)]
        rows.append(
            {
                "arm": spec,
                "median_us": statistics.median(per_round),
                "p90_us": sorted(per_round)[int(0.9 * (len(per_round) - 1))],
                "min_us": min(per_round),
            }
        )
    print(f"| arm ({args.shape}, TP{args.tp}) | median us | p90 us | min us |")
    print("|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['arm']} | {r['median_us']:.1f} | {r['p90_us']:.1f} | {r['min_us']:.1f} |"
        )
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"args": vars(args), "rows": rows}, fh, indent=1)


if __name__ == "__main__":
    freeze_support()
    main()
