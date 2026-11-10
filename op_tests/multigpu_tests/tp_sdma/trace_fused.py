# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Debug: per-phase timeline of ``fuse=1`` vs ``fuse=2`` on the same knobs.

``fuse=1``: the fused kernel's ``s_memrealtime`` trace (``CombineCfg.trace``):
per WG its start (slot 58), its producer end (combine slot 0), the producer
complete (63), every combine step, the end (62). ``fuse=2``: CUDA events
around the producer launch and the combine launch, plus the combine's own
stage trace. Times in us from the arm's first WG start (fuse=1) or from the
producer launch's event (fuse=2; the combine trace is shifted by the event
time of the producer). Prints rank 0's table and every rank's totals.

``trace_fused.py --tp 2 --shape ds_16k --arms rowseg``
"""

import argparse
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

from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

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
    "overlap": "rowseg",
}
SLOT_NAMES = {58: "wg_start", 0: "cmb_start", 63: "prod_all", 61: "pre_fin", 62: "end"}


def _slot_name(c, nseg):
    if c in SLOT_NAMES:
        return SLOT_NAMES[c]
    if 1 <= c <= 30:
        j, w = (c - 1) // 3, (c - 1) % 3
        return f"step{j}_" + ("E" if w == 0 else "R" if w == 1 else "G")
    if 32 <= c < 32 + nseg:
        return f"R{c - 32}_inputs"
    if 44 <= c < 44 + nseg:
        return f"G{c - 44}_ag_in"
    if 26 <= c < 26 + nseg:
        return f"RS{c - 26}_issue"
    if 38 <= c < 38 + nseg:
        return f"AG{c - 38}_issue"
    return f"s{c}"


def _summ(rel, nseg):
    """Per slot: (name, min, median, max) over WGs that stamped it."""
    rows = []
    for c in range(rel.shape[1]):
        v = rel[:, c]
        v = v[~torch.isnan(v)]
        if v.numel() == 0:
            continue
        v = v.sort().values
        rows.append(
            (
                c,
                _slot_name(c, nseg),
                v[0].item(),
                v[v.numel() // 2].item(),
                v[-1].item(),
            )
        )
    return rows


def _run_rank(rank, tp, init, shape, arms, iters, batch):
    import torch.distributed as dist
    from test_fused import call_of, make_moe

    from aiter.ops.flydsl.tp_sdma.combine import tp_combine
    from aiter.ops.flydsl.tp_sdma.fused import tp_moe_fused
    from aiter.ops.flydsl.tp_sdma.knobs import SEG_SPLITS, TpMoeKnobs
    from aiter.ops.flydsl.tp_sdma.layer import (
        TpMoeContext,
        combine_knobs,
        produce_ours,
    )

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
    out = {}
    tr = torch.zeros((1024, 64), dtype=torch.int64, device=dev)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    try:
        for name, kn in arms:
            kn = dict(kn)
            parts = kn.pop("_parts", "aes")
            os.environ["TP_FUSED_IDLE_PARTS"] = parts
            knobs = TpMoeKnobs(**kn)
            nseg = len(SEG_SPLITS[knobs.seg_split]) if knobs.overlap == "rowseg" else 1
            res_runs = []
            for it in range(iters):
                torch.cuda.synchronize()
                dist.barrier(group=gloo)
                tr.zero_()
                if "wtrace" in os.environ.get("FMOE_KO", ""):
                    from aiter.ops.flydsl.fmoe_mxfp4 import _semaphore
                    from aiter.ops.flydsl.kernels.fmoe_mxfp4.config import WT_BASE

                    _semaphore(dev)[WT_BASE:].zero_()
                # ``batch`` back-to-back calls (steady state, ranks in step);
                # the trace keeps the last call's stamps.
                res_o = torch.empty_like(call.residual)

                def one(knobs=knobs, res_o=res_o):
                    if knobs.fuse == 1:
                        tp_moe_fused(call, knobs, ctx, trace=tr)
                        return
                    kw, _ = produce_ours(call, knobs)
                    p = kw.pop("p")
                    tp_combine(
                        p,
                        call.residual,
                        call.norm_weight,
                        call.eps,
                        combine_knobs(knobs),
                        ctx.cmb,
                        topk=k,
                        residual_out=res_o,
                        trace=tr,
                        **kw,
                    )

                ev[0].record()
                for _ in range(batch - 1):
                    one()
                ev[1].record()
                one()
                ev[2].record()
                torch.cuda.synchronize()
                t = tr.cpu()
                used = (t != 0).any(dim=1).nonzero().view(-1)
                t = t[used]
                tot = ev[0].elapsed_time(ev[2]) * 1000.0 / batch
                prod_ev = ev[1].elapsed_time(ev[2]) * 1000.0
                # KO=wtrace (FMOE_KO): the producer's per-WG start / end clocks
                # (low 32 bits) give one time base for both arms.
                wt = None
                if "wtrace" in os.environ.get("FMOE_KO", ""):
                    from aiter.ops.flydsl.fmoe_mxfp4 import _semaphore
                    from aiter.ops.flydsl.kernels.fmoe_mxfp4.config import (
                        WT_BASE,
                        WT_WORDS,
                    )

                    sem = _semaphore(dev)[WT_BASE : WT_BASE + 256 * WT_WORDS]
                    wt = sem.view(256, WT_WORDS).cpu().long() & 0xFFFFFFFF
                    if not (wt[:, 0] > 0).any():
                        print(f"rank {rank} {name}: no wtrace stamps", flush=True)
                        wt = None
                if wt is not None:
                    t0 = wt[:, 0][wt[:, 0] > 0].min()
                else:
                    t0 = t[:, 58] if knobs.fuse == 1 else t[:, 0]
                    t0 = t0[t0 > 0].min() & 0xFFFFFFFF
                rel = (((t & 0xFFFFFFFF) - t0) % (1 << 32)).double() / 100.0
                rel[t == 0] = float("nan")
                rows = _summ(rel, nseg)
                if wt is not None:
                    pw = ((wt - t0) % (1 << 32)).double() / 100.0
                    pw[wt == 0] = float("nan")
                    for c, nm in ((0, "wt_prod_start"), (15, "wt_prod_end")):
                        rows += [
                            (64 + c // 15, nm, *x[2:])
                            for x in _summ(pw[:, c : c + 1], nseg)
                        ]
                res_runs.append({"tot": tot, "prod_ev": prod_ev, "rows": rows})
            ctx.check_error()
            out[name] = res_runs
    finally:
        ctx.close()
        dist.destroy_process_group()
    return {"rank": rank, "out": out}


def main():
    ap = argparse.ArgumentParser(description="fuse=1 / fuse=2 phase timeline")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--shape", default="ds_16k", choices=sorted(SHAPES))
    ap.add_argument("--seg", default="u2")
    ap.add_argument("--knob", nargs="*", default=[])
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--fuses", nargs="*", type=int, default=[1, 2])
    a = ap.parse_args()
    extra = {}
    for kv in a.knob:
        kk, v = kv.split("=")
        extra[kk] = int(v) if v.isdigit() else v
    arms = []
    for fu in a.fuses:
        kn = dict(BASE, seg_split=a.seg, fuse=fu, **extra)
        if fu == 2:
            kn.pop("cmb_start", None)
        arms.append((f"fu{fu}", kn))
    init = get_distributed_init_method(get_ip(), get_open_port())
    from test_combine import _die_with_parent

    pool = Pool(processes=a.tp, initializer=_die_with_parent)
    try:
        futs = [
            pool.apply_async(
                _run_rank, (r, a.tp, init, a.shape, arms, a.iters, a.batch)
            )
            for r in range(a.tp)
        ]
        res = [f.get(timeout=900) for f in futs]
    except Exception:
        pool.terminate()
        raise
    else:
        pool.close()
    finally:
        pool.join()
    print(f"\n### {a.shape} TP{a.tp} seg {a.seg} extra {extra}")
    for name, _ in arms:
        tots = [statistics.median(x["tot"] for x in r["out"][name][1:]) for r in res]
        pe = [statistics.median(x["prod_ev"] for x in r["out"][name][1:]) for r in res]
        print(
            f"\n{name}: total per rank (median of iters 1..) "
            + " ".join(f"{v:.0f}" for v in tots)
            + "; last call alone "
            + " ".join(f"{v:.0f}" for v in pe)
        )
        last = res[0]["out"][name][-1]
        print("| slot | name | min | median | max |")
        print("|---|---|---|---|---|")
        for c, nm, lo, md, hi in last["rows"]:
            print(f"| {c} | {nm} | {lo:.1f} | {md:.1f} | {hi:.1f} |")


if __name__ == "__main__":
    freeze_support()
    main()
