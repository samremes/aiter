# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Layer time of the one-launch TP MXFP4 MoE (``fuse=1``) vs two launches
(``fuse=2``: our producer, then the standalone combine) on the same knobs.

Per rank: random MXFP4 weights of this rank's I shard, replicated X / routing
/ residual. Every arm is a full ``tp_moe_layer`` call (sort, X quant, ctrl
memset(s), the kernel(s)); ``fuse=1`` arms dispatch to ``tp_moe_fused``.

Timing: rounds of interleaved arms (the order rotates per round); every arm
in a round is preceded by a barrier and timed with CUDA events over ``iters``
back-to-back calls. Reported per arm: median over rounds of the per-call time
(max over ranks), p90; per overlap mode the paired per-round difference
``fuse=2 - fuse=1`` (median): K6 of the plan keeps one launch only if it saves
>= 20 us. Use a fresh ``FLYDSL_RUNTIME_CACHE_DIR``; every arm is compiled and
warmed before the first timed round.

``bench_fused.py --tp 4 --shape ds_16k --modes rowseg none colwin2p``
"""

import argparse
import json
import os
import statistics
import sys
from multiprocessing import Pool, freeze_support

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
for _p in (_REPO_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from aiter.dist.utils import (
    get_distributed_init_method,
    get_ip,
    get_open_port,
)

SHAPES = {
    "ds_16k": (16384, 256, 8, 7168, 256),
    "q38_16k": (16384, 512, 10, 8192, 256),
    "ds_4k": (4093, 256, 8, 7168, 256),
}
BASE = {
    "prod": "ours",
    "xport": "own_pkt",
    "epi": "inline_seg",
    "wire": "int4",
    "issuer": "last_arriver",
    "signal": "flag_copy",
}
# Overlap modes: knob deltas shared by both arms (fuse added per arm).
MODES = {
    "none": {"overlap": "none", "seg_split": "u1"},
    "rowseg": {"overlap": "rowseg"},  # seg_split from --seg
    "idle_a": {"overlap": "rowseg", "cmb_start": "idle_a"},
    "idle_wg": {"overlap": "rowseg", "cmb_start": "idle_wg"},
    "colwin2p": {"overlap": "colwin", "colwin_n": 2048, "colwin_mode": "two_phase"},
    "colwin4pp": {"overlap": "colwin", "colwin_n": 4096, "colwin_mode": "pp_first"},
    "both2p": {"overlap": "both", "colwin_n": 2048, "colwin_mode": "two_phase"},
    "both4pp": {"overlap": "both", "colwin_n": 4096, "colwin_mode": "pp_first"},
}


def _mode_knobs(spec):
    """``k=v,k=v`` knob overrides of one mode (``mode:k=v,...``)."""
    kv = {}
    for it in filter(None, spec.split(",")):
        k, v = it.split("=")
        kv[k] = int(v) if v.isdigit() else v
    return kv


def arms_for(modes, seg, extra):
    """``mode``, ``mode:k=v,...`` (per-mode knobs, e.g. ``rowseg:epi_rows=4``)
    or ``idle_a@<parts>`` (debug: TP_FUSED_IDLE_PARTS per arm)."""
    arms = []
    for m in modes:
        m_kn, _, own = m.partition(":")
        base_m, _, parts = m_kn.partition("@")
        kn = dict(BASE, **MODES[base_m], **extra, **_mode_knobs(own))
        if parts:
            kn["_parts"] = parts
        if kn["overlap"] in ("rowseg", "both"):
            kn.setdefault("seg_split", seg)
        if base_m.startswith("both"):
            # windows x row segments <= 8: u2 (2048-col windows), d3 (4096).
            kn["seg_split"] = "u2" if kn["colwin_n"] == 2048 else "d3"
        for fuse in (1, 2):
            if fuse == 2 and kn.get("cmb_start", "after_barrier") != "after_barrier":
                continue  # idle_a is fuse=1 only; its pair is rowseg fuse=2
            arms.append((f"{m}/fu{fuse}", dict(kn, fuse=fuse)))
    return arms


def _run_rank(rank, tp, init, shape, arms, rounds, iters, warm):
    import torch.distributed as dist
    from test_fused import call_of, make_moe

    from aiter.ops.flydsl.tp_sdma.knobs import TpMoeKnobs
    from aiter.ops.flydsl.tp_sdma.layer import TpMoeContext, tp_moe_layer

    dev = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(dev)
    dist.init_process_group(
        "nccl", init_method=init, world_size=tp, rank=rank, device_id=dev
    )
    gloo = dist.new_group(backend="gloo")
    T, E, k, D, I = SHAPES[shape]
    m = make_moe(T, E, k, D, I, rank, dev)
    g = torch.Generator(device=dev).manual_seed(5)
    res = torch.randn(T, D, generator=g, device=dev).to(torch.bfloat16)
    w = (1 + 0.1 * torch.randn(D, generator=g, device=dev)).to(torch.bfloat16)
    call = call_of(m, m["x"], res, w, False)
    ctx = TpMoeContext(
        group=gloo,
        device=dev,
        max_tokens=T + 64,
        model_dim=D,
        topk=k,
        num_experts=E,
        inter_dim=I,
        prods=("ours",),
        sdma=("own_pkt",),
    )
    fns = {}
    for name, kn in arms:
        kn = dict(kn)
        parts = kn.pop("_parts", "aes")
        knobs = TpMoeKnobs(**kn)

        def fn(kb=knobs, parts=parts):
            os.environ["TP_FUSED_IDLE_PARTS"] = parts
            return tp_moe_layer(call, kb, ctx)

        fns[name] = fn
    errs = []
    try:
        for name, fn in fns.items():
            for _ in range(warm):
                fn()
            torch.cuda.synchronize()
            try:
                ctx.check_error()
            except RuntimeError as exc:
                errs.append(f"{name}: {exc}")
                ctx.cmb.err.zero_()
            dist.barrier(group=gloo)
        times = {n: [] for n in fns}
        names = list(fns)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        for rd in range(rounds):
            order = names[rd % len(names) :] + names[: rd % len(names)]
            for n in order:
                torch.cuda.synchronize()
                dist.barrier(group=gloo)
                ev0.record()
                for _ in range(iters):
                    fns[n]()
                ev1.record()
                ev1.synchronize()
                times[n].append(ev0.elapsed_time(ev1) * 1000.0 / iters)
        torch.cuda.synchronize()
        try:
            ctx.check_error()
        except RuntimeError as exc:
            errs.append(f"timed: {exc}")
    finally:
        ctx.close()
        dist.destroy_process_group()
    return {"rank": rank, "times": times, "errs": errs}


def main():
    ap = argparse.ArgumentParser(description="fuse=1 vs fuse=2 layer time")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--shape", default="ds_16k", choices=sorted(SHAPES))
    ap.add_argument("--modes", nargs="*", default=["none", "rowseg", "idle_a"])
    ap.add_argument("--seg", default="u2", help="seg_split of rowseg/both")
    ap.add_argument(
        "--knob", nargs="*", default=[], help="extra knob=value for every arm"
    )
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()
    extra = {}
    for kv in a.knob:
        kk, v = kv.split("=")
        extra[kk] = int(v) if v.isdigit() else v
    arms = arms_for(a.modes, a.seg, extra)
    from aiter.ops.flydsl.tp_sdma.knobs import TpMoeKnobs

    for _, kn in arms:  # fail before leasing time on compiles
        kn = {k: v for k, v in kn.items() if not k.startswith("_")}
        TpMoeKnobs(**kn).validate(SHAPES[a.shape][3])
    init = get_distributed_init_method(get_ip(), get_open_port())
    from test_combine import _die_with_parent

    pool = Pool(processes=a.tp, initializer=_die_with_parent)
    try:
        futs = [
            pool.apply_async(
                _run_rank, (r, a.tp, init, a.shape, arms, a.rounds, a.iters, a.warm)
            )
            for r in range(a.tp)
        ]
        res = [
            f.get(timeout=float(os.environ.get("TP_FUSED_TIMEOUT", "900")))
            for f in futs
        ]
    except Exception:
        pool.terminate()
        raise
    else:
        pool.close()
    finally:
        pool.join()
    names = [n for n, _ in arms]
    # Per round: max over ranks.
    per = {
        n: [max(r["times"][n][i] for r in res) for i in range(a.rounds)] for n in names
    }
    print(
        f"\n### {a.shape} TP{a.tp}: {a.rounds} rounds x {a.iters} iters, "
        f"seg {a.seg}, extra {extra}"
    )
    print("| arm | median us | p90 us |")
    print("|---|---|---|")
    summ = {}
    for n in names:
        v = sorted(per[n])
        med = statistics.median(v)
        p90 = v[min(len(v) - 1, round(0.9 * (len(v) - 1)))]
        summ[n] = {"median": med, "p90": p90}
        print(f"| {n} | {med:.1f} | {p90:.1f} |")
    print("\n| mode | fuse=2 - fuse=1, paired median us | K6 (>= 20 us) |")
    print("|---|---|---|")
    k6 = {}
    for mode in dict.fromkeys(n.split("/")[0] for n in names):
        f1 = f"{mode}/fu1"
        f2 = f"{mode}/fu2" if f"{mode}/fu2" in per else "rowseg/fu2"
        if f1 not in per or f2 not in per:
            continue
        d = statistics.median(per[f2][i] - per[f1][i] for i in range(a.rounds))
        k6[mode] = d
        print(
            f"| {mode} (vs {f2}) | {d:+.1f} | {'keep fuse=1' if d >= 20 else 'keep fuse=2'} |"
        )
    for r in res:
        for e in r["errs"]:
            print(f"rank {r['rank']} ERROR {e}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(
                {
                    "args": vars(a),
                    "arms": arms,
                    "per_round": per,
                    "summary": summ,
                    "k6": k6,
                },
                f,
                indent=1,
            )


if __name__ == "__main__":
    freeze_support()
    main()
