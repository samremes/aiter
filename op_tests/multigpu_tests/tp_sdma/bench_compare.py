# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Competitor arms vs the stock chain of the TP MXFP4 MoE layer.

``python3`` this file ``--tp N --shape ds|q38 -T 16384 --arms ...`` (spawn per
rank; run inside one gpu-launch lease). It reuses ``test_layer``'s weights,
inputs and fp32 oracle and ``bench_layer``'s timing protocol (graph replays
where an arm captures, interleaved rounds with a rotating order, max over ranks
per round, median / p95 / min, paired ratio vs ``stock``). Arms:

- ``stock``: aiter ``fused_moe`` -> FlyDSL QR INT4 (+ its fused add + RMSNorm at
  D 8192, else ``rmsnorm2d_fwd_with_add``), as in ``bench_layer``;
- ``stock_fp8``: the same with ``AITER_FLYDSL_STAGE2_FP8=1`` around
  ``fused_moe`` (fp8 route rows + fp8 reduce; only a ``reduce`` stage 2 has it);
- ``stock_r`` / ``stock_fp8r``: stage 2 forced to the reduce-epilogue layout
  GEMM2 (``producer_aiter.p_stage2_kernel``), bf16 / fp8;
- ``ours:k=v,...``: ``tp_moe_layer`` (as ``bench_layer``);
- ``mm:mode=ag_rs|ar,eng=small|big|auto,tail=0|1,comm=fp8|bf16,lb_*=N``:
  MegaMoE TP (``aiter.ops.flydsl.mega_moe_tp``) + add + RMSNorm (``tail=1``:
  its fused tail: residual add + RMSNorm + FP8 rows, ag_rs only);
- ``ep:impl=mega|mori``: EP8 MegaMoEV2 A8W4 (``--ep``) or MORI dispatch ->
  aiter ``fused_moe`` A8W4 -> MORI combine, + add + RMSNorm of the owner's rows.

Sequence-parallel arms (ag_rs, EP) own T / tp rows per rank; their accuracy is
over all ranks' rows. ``--route skew`` adds a bias to the first E / 8 experts;
``--route perm`` a Zipf-like bias (``--zipf-s``) over randomly permuted experts.
The accuracy ratio is relRMS(arm out - oracle) / relRMS(stock out - oracle) on
the timed inputs, for the a4w4 oracle of plan 9.1 (``ratio``) and for an
oracle with unquantized activations (``ratio_nq``).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time

import torch

import aiter  # (before test_layer, which puts this worktree on sys.path)

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import bench_layer as bl
import test_layer as tl

# test_layer puts this worktree first on sys.path; spawned ranks inherit it. Keep
# the aiter tree this process imported (PYTHONPATH) first instead.
_AITER_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(aiter.__file__)))
if os.path.abspath(tl._REPO_ROOT) != _AITER_ROOT:
    sys.path[:] = [p for p in sys.path if os.path.abspath(p) != tl._REPO_ROOT]
    sys.path.insert(0, _AITER_ROOT)

SKEW_BIAS = 1.0


def parse_arm(spec: str):
    kind, _, rest = spec.partition(":")
    kv = {}
    for item in filter(None, rest.split(",")):
        k, v = item.split("=")
        kv[k] = int(v) if v.lstrip("-").isdigit() else v
    return kind, kv


@contextlib.contextmanager
def _env(name, value):
    old = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


def make_inputs(shape, T, seed, dev, route, zipf_s=0.1):
    from aiter.fused_moe import fused_topk

    inp = tl.make_inputs(shape, T, seed=seed, device=dev)
    if route in ("skew", "perm"):
        E, k, _D = tl.SHAPES[shape]
        gen = torch.Generator(device=dev).manual_seed(4242 + seed)
        score = torch.randn(T, E, generator=gen, device=dev)
        if route == "skew":
            score[:, : E // 8] += SKEW_BIAS
        else:
            # Zipf-like popularity -s * ln(rank + 1) over a random permutation of
            # the expert ids, so hot experts are scattered across EP ranks.
            pgen = torch.Generator().manual_seed(7 + seed)
            perm = torch.randperm(E, generator=pgen).to(dev)
            bias = torch.empty(E, device=dev)
            bias[perm] = -zipf_s * torch.log(
                torch.arange(E, device=dev, dtype=torch.float32) + 1
            )
            score += bias
        tw, ids = fused_topk(inp["x"], score.to(torch.bfloat16), k, True)
        inp["topk_weights"], inp["topk_ids"] = tw, ids
    return inp


def oracle_noq(wt, inp):
    """fp32 ``[T, D]`` local MoE output with unquantized X and h (dequantized
    MXFP4 weights, fp32 GEMMs)."""
    E, I = wt["E"], wt["I"]
    x = inp["x"].float()
    T, D = x.shape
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
        w1 = tl._dq(wt["w1_q"][e], w1s[e])
        w2 = tl._dq(wt["w2_q"][e], w2s[e])
        gu = x[tok] @ w1.t()
        h = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
        out.index_add_(0, tok, (h @ w2.t()) * rw.unsqueeze(-1))
    return out


_LAYOUT_PFX = "flydsl_moe2_layout_afp4_wfp4_bf16_"


def _stage2_name_key_l(stage2):
    kw = getattr(stage2, "keywords", None) or {}
    return "kernelName2" if "kernelName2" in kw else "kernelName"


def _p_stage2_kernel_l(name, _layout="token"):
    """producer_aiter.p_stage2_kernel's rule (token layout): the preferred ds
    reduce tile, else the tuned tile with its epilogue swapped to reduce."""
    import re

    pref = {
        _LAYOUT_PFX
        + "t128x256x256_scatter_sbm128": _LAYOUT_PFX
        + "t128x256x128_reduce_sbm128"
    }
    if name in pref:
        return pref[name]
    return re.sub(r"_(atomic|reduce|scatter)(?=_|$)", "_reduce", name, count=1)


def stock_moe(wt, inp, fp8=False, reduce=False):
    """aiter ``fused_moe`` (tuned row); ``reduce``: its stage 2 swapped for the
    reduce-epilogue layout GEMM2; ``fp8``: ``AITER_FLYDSL_STAGE2_FP8=1``."""
    from aiter import ActivationType, QuantType

    with _env("AITER_FLYDSL_STAGE2_FP8", "1" if fp8 else "0"):
        if not reduce:
            return tl.fused_moe_stock(wt, inp)
        import functools
        from dataclasses import replace

        from aiter.fused_moe import _fused_moe_impl

        try:
            from aiter.ops.flydsl.tp_sdma.producer_aiter import (
                _stage2_name_key,
                p_stage2_kernel,
            )
        except ImportError:  # a tree without tp_sdma (aiter main): same rule
            _stage2_name_key, p_stage2_kernel = _stage2_name_key_l, _p_stage2_kernel_l

        def swap(md):
            key = _stage2_name_key(md.stage2)
            tuned = str(md.stage2.keywords.get(key, ""))
            name = p_stage2_kernel(tuned, "token")
            if name == tuned:
                return md
            s2 = functools.partial(
                md.stage2.func, *md.stage2.args, **{**md.stage2.keywords, key: name}
            )
            return replace(md, stage2=s2)

        return _fused_moe_impl(
            hidden_states=inp["x"],
            w1=wt["w1"],
            w2=wt["w2"],
            topk_weight=inp["topk_weights"],
            topk_ids=inp["topk_ids"],
            activation=ActivationType.Silu.value,
            quant_type=QuantType.per_1x32.value,
            w1_scale=wt["w1_ss"],
            w2_scale=wt["w2_ss"],
            _metadata_transform=swap,
        )


def ep_weights(wt, tp, rank, dev):
    """This rank's E / tp whole experts (full I), gathered from every rank's I
    shard of ``test_layer.make_weights`` (exactly the same quantized model), in
    MegaMoEV2's a16w4 layout. Returns (kernel tensors, raw)."""
    import torch.distributed as dist

    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    E, I, D = wt["E"], wt["I"], wt["D"]
    El = E // tp
    w1q = wt["w1_q"].view(torch.uint8).view(E, 2 * I, D // 2)
    w1s = wt["w1_s"].view(torch.uint8).view(E, 2 * I, D // 32)
    w2q = wt["w2_q"].view(torch.uint8).view(E, D, I // 2)
    w2s = wt["w2_s"].view(torch.uint8).view(E, D, I // 32)

    def a2a(t):
        send = [t[o * El : (o + 1) * El].contiguous() for o in range(tp)]
        recv = [torch.empty_like(send[0]) for _ in range(tp)]
        dist.all_to_all(recv, send)
        return recv  # recv[r]: TP rank r's shard of my experts

    p1q, p1s, p2q, p2s = a2a(w1q), a2a(w1s), a2a(w2q), a2a(w2s)
    gate_q = torch.cat([p[:, :I] for p in p1q], 1)
    up_q = torch.cat([p[:, I:] for p in p1q], 1)
    gate_s = torch.cat([p[:, :I] for p in p1s], 1)
    up_s = torch.cat([p[:, I:] for p in p1s], 1)
    w1_q = torch.cat([gate_q, up_q], 1).contiguous()  # [El, 2 I tp, D/2]
    w1_s = torch.cat([gate_s, up_s], 1).contiguous()
    w2_q = torch.cat(p2q, 2).contiguous()  # [El, D, I tp / 2]
    w2_s = torch.cat(p2s, 2).contiguous()
    del p1q, p1s, p2q, p2s
    fp4 = torch.float4_e2m1fn_x2
    k1 = shuffle_weight_a16w4(w1_q.view(fp4), 16, True).contiguous()
    k1s = shuffle_scale_a16w4(
        w1_s.view(torch.float8_e8m0fnu).view(-1, D // 32), El, True
    ).contiguous()
    k2 = shuffle_weight_a16w4(w2_q.view(fp4), 16, False).contiguous()
    k2s = shuffle_scale_a16w4(
        w2_s.view(torch.float8_e8m0fnu).view(-1, I * tp // 32), El, False
    ).contiguous()
    return (k1, k1s, k2, k2s), (w1_q, w1_s, w2_q, w2_s)


def _init_ep(rank, tp, init):
    import mori.shmem as ms
    import torch._C._distributed_c10d as c10d
    import torch.distributed as dist

    dev = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(dev)
    dist.init_process_group(
        "cpu:gloo,cuda:nccl", init_method=init, world_size=tp, rank=rank, device_id=dev
    )
    c10d._register_process_group("default", dist.group.WORLD)
    ms.shmem_torch_process_group_init("default")
    gloo = dist.new_group(backend="gloo")
    return dev, gloo


def _run_rank(rank, tp, init, cfg):
    import torch.distributed as dist

    import aiter as ai
    from aiter.ops.flydsl.quick_allreduce_int4 import QuickAllReduceInt4

    os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", str(16 << 30))
    shape, T, arms = cfg["shape"], cfg["T"], cfg["arms"]
    rounds, iters, route = cfg["rounds"], cfg["iters"], cfg["route"]
    ep_mode = any(a.startswith("ep:") for a in arms)
    if ep_mode:
        dev, gloo = _init_ep(rank, tp, init)
    else:
        dev, gloo = tl._init(rank, tp, init)
    t0 = time.time()
    E, k, D = tl.SHAPES[shape]
    wt = tl.make_weights(shape, tp, rank, dev)
    inp = make_inputs(shape, T, 0, dev, route, cfg.get("zipf_s", 0.1))
    res, w = inp["residual"], inp["norm_weight"]
    m = T // tp
    own = slice(rank * m, (rank + 1) * m)
    # oracle (a4w4, plan 9.1) and an unquantized-activation oracle
    refs = {}
    for name, fn in (("q", tl.oracle_local), ("nq", oracle_noq)):
        x32 = fn(wt, inp)
        dist.all_reduce(x32)
        refs[name] = tl.rmsnorm(x32 + res.float(), w, False)
        del x32
    ids_all = inp["topk_ids"].long().view(-1)
    share = torch.bincount(ids_all // (E // tp), minlength=tp).float()
    share = (share / share.sum()).tolist()
    if rank == 0:
        import flydsl

        print(f"[rank0] aiter {ai.__file__} flydsl {flydsl.__version__}", flush=True)
        print(
            f"[rank0] data+oracle {time.time() - t0:.0f}s; EP route share per rank "
            + " ".join(f"{s:.3f}" for s in share),
            flush=True,
        )

    qr = QuickAllReduceInt4(group=gloo, device=dev, rank=rank, world_size=tp)
    out = torch.empty_like(res)
    r_out = torch.empty_like(res)
    arbuf = torch.empty_like(res)
    # sequence-parallel (own rows) inputs and buffers
    loc = {
        "x": inp["x"][own].contiguous(),
        "tw": inp["topk_weights"][own].float().contiguous(),
        "ids": inp["topk_ids"][own].to(torch.int32).contiguous(),
        "res": res[own].contiguous(),
    }
    out_l = torch.empty_like(loc["res"])
    r_out_l = torch.empty_like(loc["res"])
    y_l = torch.empty_like(loc["res"])
    y_full = torch.empty_like(res)
    tw_full = inp["topk_weights"].float().contiguous()
    ids_full = inp["topk_ids"].to(torch.int32).contiguous()

    def stock_ar(o):
        if D == 8192:
            qr.allreduce_rmsnorm(o, res, w, tl.EPS, out, r_out)
        else:
            qr.allreduce(o, arbuf)
            ai.rmsnorm2d_fwd_with_add(out, arbuf, res, r_out, w, tl.EPS)

    def norm_local(y):
        ai.rmsnorm2d_fwd_with_add(out_l, y, loc["res"], r_out_l, w, tl.EPS)

    fns, outs, info, closers, no_graph = {}, {}, {}, [], set()
    full_out = (lambda: out, slice(None))
    local_out = (lambda: out_l, own)
    bad = {}
    for a in arms:
        kind, kv = parse_arm(a)
        try:
            if kind in ("stock", "stock_fp8", "stock_r", "stock_fp8r"):
                fp8 = "fp8" in kind
                red = kind.endswith("r")
                fns[a] = lambda fp8=fp8, red=red: stock_ar(
                    stock_moe(wt, inp, fp8=fp8, reduce=red)
                )
                outs[a] = full_out
            elif kind in ("stock_moe", "stock_fp8_moe"):
                # fused_moe alone (time only; its output is not the layer's)
                fp8 = "fp8" in kind
                fns[a] = lambda fp8=fp8: stock_moe(wt, inp, fp8=fp8)
            elif kind == "stock_ar":
                # QR INT4 + add + RMSNorm alone, on a fixed fused_moe output
                o_fixed = stock_moe(wt, inp)
                fns[a] = lambda o=o_fixed: stock_ar(o)
                outs[a] = full_out
            elif kind == "ours":
                from aiter.ops.flydsl.tp_sdma.knobs import TpMoeKnobs
                from aiter.ops.flydsl.tp_sdma.layer import TpMoeContext, tp_moe_layer

                kn = TpMoeKnobs(**kv)
                ctx = TpMoeContext(
                    group=gloo,
                    device=dev,
                    max_tokens=T,
                    model_dim=D,
                    topk=k,
                    num_experts=E,
                    inter_dim=tl.inter_dim(tp),
                    sdma=("own_pkt",),
                    q_per_peer=kn.q_per_peer,
                    wires=tuple(sorted({kn.wire, "int4"})),
                )
                closers.append(ctx.close)
                call = tl.make_call(wt, inp, False, None)
                # fuse=1 returns its own buffers and ignores out=: check the tensor
                # the layer returns (graph replays rewrite the captured one).
                held = {}

                def ours_fn(kn=kn, ctx=ctx, call=call, held=held):
                    held["r"] = tp_moe_layer(call, kn, ctx, out=out)

                fns[a] = ours_fn
                outs[a] = (lambda held=held: held["r"].out, slice(None))
                info[a] = {"check": ctx.check_error}
            elif kind == "mm":
                fns[a], outs[a], info[a] = _mega_tp_arm(
                    kv,
                    tp,
                    rank,
                    dev,
                    wt,
                    T,
                    inp,
                    loc,
                    own,
                    (y_full, tw_full, ids_full, y_l, out, r_out, out_l, r_out_l),
                    (res, w),
                    norm_local,
                )
                closers.append(info[a]["layer"].close)
                if info[a]["big"]:
                    no_graph.add(a)
            elif kind == "ep":
                fns[a], outs[a], info[a] = _ep_arm(
                    kv, tp, rank, dev, wt, loc, norm_local, m
                )
                outs[a] = local_out
            else:
                raise ValueError(f"unknown arm kind {kind!r}")
        except (ValueError, NotImplementedError, RuntimeError, TypeError) as exc:
            bad[a] = f"setup {type(exc).__name__}: {exc}"[:400]
            fns.pop(a, None)
        dist.barrier(group=gloo)

    # warm, then accuracy on the timed inputs (eager)
    acc = {}
    for a in list(fns):
        try:
            for _ in range(2):
                fns[a]()
            torch.cuda.synchronize()
            if "check" in info.get(a, {}):
                info[a]["check"]()
            if a in outs:
                get, rows = outs[a]
                o = get().float()
                ok = bool(torch.isfinite(o).all())
                st = {}
                for name, ref in refs.items():
                    r = ref[rows]
                    st[name] = [float((o - r).pow(2).sum()), float(r.pow(2).sum())]
                acc[a] = {"finite": ok, "sums": st, "rows": rows != slice(None)}
        except (ValueError, NotImplementedError, RuntimeError, TypeError) as exc:
            bad[a] = f"run {type(exc).__name__}: {exc}"[:400]
            fns.pop(a, None)
        torch.cuda.synchronize()
        dist.barrier(group=gloo)
    # stock_fp8 really ran fp8 (output differs from bf16 stock)?
    for a in list(fns):
        if a.startswith("stock_fp8"):
            base = "stock_r" if a == "stock_fp8r" else "stock"
            if base not in fns:
                continue
            fns[base]()
            ob = out.clone()
            fns[a]()
            torch.cuda.synchronize()
            info.setdefault(a, {})["fp8_engaged"] = not torch.equal(ob, out)
    if rank == 0:
        print(f"[rank0] warm+accuracy {time.time() - t0:.0f}s", flush=True)

    names = [a for a in fns if a not in bad]
    eager, graphs = {}, []
    if cfg.get("graph"):
        for a in names:
            if a in no_graph:
                eager[a] = "not capturable (big-M)"
                continue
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
            fns[a]()
        torch.cuda.synchronize()
        dist.barrier(group=gloo)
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
    for a in names:
        lay = info.get(a, {}).get("layer")
        if lay is not None and lay.poll_errors():
            errs.append(f"{a}: watchdog error {lay.poll_errors()}")
        if "check" in info.get(a, {}):
            try:
                info[a]["check"]()
            except RuntimeError as exc:
                errs.append(f"{a}: {exc}")
    torch.cuda.synchronize()
    dist.barrier(group=gloo)
    del graphs
    for c in closers:
        with contextlib.suppress(Exception):
            c()
    qr.close()
    meta = {
        a: {kk: v for kk, v in d.items() if kk not in ("layer", "check", "keep")}
        for a, d in info.items()
    }
    if ep_mode:
        import mori.shmem as ms

        ms.shmem_finalize()
    dist.destroy_process_group()
    return {
        "samples": samples,
        "bad": bad,
        "errors": errs,
        "eager": eager,
        "acc": acc,
        "meta": meta,
        "share": share,
    }


def _mega_tp_arm(kv, tp, rank, dev, wt, T, inp, loc, own, bufs, rw, norm_local):
    """MegaMoE TP: (fn, (get_out, rows), info)."""
    import aiter as ai
    from aiter import ActivationType
    from aiter.ops.flydsl.mega_moe_tp import MegaMoeTP, MegaMoeTPConfig

    y_full, tw_full, ids_full, y_l, out, r_out, out_l, r_out_l = bufs
    res, w = rw
    E, k, D = wt["E"], wt["k"], wt["D"]
    mode = kv.get("mode", "ag_rs")
    eng = kv.get("eng", "auto")
    tail = bool(kv.get("tail", 0))
    m = T // tp
    bmin = {"small": 0, "big": 64 * tp, "auto": None}[eng]
    lb = {
        f: kv[f]
        for f in ("lb_min", "lb_mt", "lb_mt_small", "lb_small_max", "lb_npp", "lb_q")
        if f in kv
    }
    cfg = MegaMoeTPConfig(
        rank=rank,
        world_size=tp,
        model_dim=D,
        inter_dim=wt["I"],
        experts=E,
        topk=k,
        max_local_tokens=m,
        activation=ActivationType.Silu,
        comm_mode=mode,
        comm_dtype=kv.get("comm", "fp8"),
        tail_eps=tl.EPS,
        tail_gemma=False,
        bigm_min_tokens=bmin,
        **lb,
    )
    layer = MegaMoeTP(
        cfg,
        w1=wt["w1"],
        w1_scale=wt["w1_ss"],
        w2=wt["w2"],
        w2_scale=wt["w2_ss"],
        device=dev,
    )
    big = layer._big(m)
    if tail and not layer.tail_ok(m):
        layer.close()
        raise ValueError("MegaMoE TP: no fused tail at this size / mode")
    layer.prepare(m, tail=tail)
    if big:
        plan = layer.bigm_plan(m)
        desc = f"big-M chunks {plan[0]} opts {dict(plan[1])}"
    else:
        c = layer.launch_config(m)
        desc = f"small mt{c.mt}{' lb' if c.lb else ''} npp{c.npp} q{c.q}"
    info = {"layer": layer, "big": big, "cfg": desc}
    if mode == "ar":
        x = inp["x"]

        def fn():
            layer(x, tw_full, ids_full, out=y_full)
            ai.rmsnorm2d_fwd_with_add(out, y_full, res, r_out, w, tl.EPS)

        return fn, (lambda: out, slice(None)), info
    if not tail:

        def fn():
            layer(loc["x"], loc["tw"], loc["ids"], out=y_l)
            norm_local(y_l)

        return fn, (lambda: out_l, own), info
    holder = {}

    def fn():
        holder["r"] = layer(
            loc["x"], loc["tw"], loc["ids"], out=y_l, tail=(loc["res"], r_out_l, w)
        )

    def get():
        _y, q, s = holder["r"][:3]
        q = q[rank * m : (rank + 1) * m].view(torch.float8_e4m3fn).float()
        return q * s[rank * m : (rank + 1) * m].float().view(-1, 1)

    return fn, (get, own), info


def _ep_arm(kv, tp, rank, dev, wt, loc, norm_local, m):
    """EP8: MegaMoEV2 A8W4 (impl=mega) or MORI dispatch/combine around aiter
    fused_moe A8W4 (impl=mori), + add + RMSNorm of this rank's rows."""
    impl = kv.get("impl", "mega")
    E, k, D = wt["E"], wt["k"], wt["D"]
    I_full = wt["I"] * tp
    El = E // tp
    (k1, k1s, k2, k2s), _raw = ep_weights(wt, tp, rank, dev)
    info = {}
    if impl == "mega":
        from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2

        mega = MegaMoEV2(
            rank=rank,
            world_size=tp,
            model_dim=D,
            inter_dim=I_full,
            experts=E,
            topk=k,
            quant=kv.get("quant", "a8w4"),
            w1=k1,
            w1_scale=k1s,
            w2=k2,
            w2_scale=k2s,
            max_tok_per_rank=kv.get("mtpr", m),
            swiglu_limit=0.0,
        )
        info["paths"] = (
            f"large_m={getattr(mega, 'large_m_available', None)} "
            f"small_m_mtpr={getattr(mega, 'small_m_mtpr', None)}"
        )

        def fn():
            y = mega(loc["x"], loc["tw"], loc["ids"])
            norm_local(y)

        info["keep"] = mega
        return fn, None, info
    import mori

    from aiter.fused_moe import fused_moe
    from aiter.ops.flydsl.moe_common import GateMode

    os.environ["MORI_EP_LAUNCH_CONFIG_MODE"] = "MANUAL"
    os.environ["AITER_BF16_FP8_MOE_BOUND"] = "0"
    mcfg = mori.ops.EpDispatchCombineConfig(
        data_type=torch.bfloat16,
        rank=rank,
        world_size=tp,
        hidden_dim=D,
        scale_dim=0,
        scale_type_size=torch.float32.itemsize,
        max_token_type_size=torch.bfloat16.itemsize,
        max_num_inp_token_per_rank=m,
        num_experts_per_rank=El,
        num_experts_per_token=k,
        warp_num_per_block=16,
        block_num=80,
        rdma_block_num=0,
        kernel_type=mori.ops.EpDispatchCombineKernelType.IntraNode,
        gpu_per_node=tp,
    )
    op = mori.ops.EpDispatchCombineOp(mcfg)
    mask = torch.zeros(E + 1, dtype=torch.int32, device=dev)
    mask[rank * El : (rank + 1) * El] = 1
    nb, wpb = min(128, torch.cuda.get_device_properties(dev).multi_processor_count), 16

    def fn():
        d, rw, _rs, rid, rt = op.dispatch(
            loc["x"], loc["tw"], None, loc["ids"], block_num=nb, warp_per_block=wpb
        )
        lo = fused_moe(
            d,
            k1,
            k2,
            rw,
            rid,
            mask,
            quant_type=aiter.QuantType.per_1x32,
            num_local_tokens=rt,
            w1_scale=k1s,
            w2_scale=k2s,
            a1_scale=None,
            dtype=torch.bfloat16,
            gate_mode=GateMode.INTERLEAVE.value,
        )
        y = op.combine(lo, None, loc["ids"], block_num=nb, warp_per_block=wpb)[0][:m]
        norm_local(y)

    info["keep"] = op
    return fn, None, info


def summarize(ranks, arms, rounds):
    rows = bl.summarize(ranks, arms, rounds)
    acc = {}
    for a in arms:
        per = [r["acc"].get(a) for r in ranks]
        if any(p is None for p in per):
            continue
        res = {"finite": all(p["finite"] for p in per)}
        for name in per[0]["sums"]:
            if per[0]["rows"]:  # each rank holds its own rows: sum over ranks
                e = sum(p["sums"][name][0] for p in per)
                n = sum(p["sums"][name][1] for p in per)
                res[name] = (e / n) ** 0.5
            else:
                res[name] = max(
                    (p["sums"][name][0] / p["sums"][name][1]) ** 0.5 for p in per
                )
        acc[a] = res
    base = acc.get("stock")
    for row in rows:
        a = row["arm"]
        if a in acc:
            row["acc"] = acc[a]
            if base:
                row["ratio"] = acc[a]["q"] / base["q"]
                row["ratio_nq"] = acc[a]["nq"] / base["nq"]
        meta = {}
        for r in ranks:
            meta.update(r["meta"].get(a, {}))
        if meta:
            row["meta"] = meta
    return rows


def print_rows(title, rows):
    bl.print_rows(title, rows)
    print(
        "\n| arm | relRMS a4w4 oracle | ratio | relRMS no-act-quant oracle | "
        "ratio_nq | finite | info |"
    )
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        if "acc" not in r:
            continue
        a = r["acc"]
        print(
            f"| {r['arm']} | {a['q']:.4e} | {r.get('ratio', float('nan')):.3f} | "
            f"{a['nq']:.4e} | {r.get('ratio_nq', float('nan')):.3f} | "
            f"{a['finite']} | {r.get('meta', '')} |"
        )
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--shape", choices=list(tl.SHAPES), default="ds")
    ap.add_argument("-T", type=int, default=16384)
    ap.add_argument("--route", choices=("uniform", "skew", "perm"), default="uniform")
    ap.add_argument(
        "--zipf-s",
        type=float,
        default=0.1,
        help="perm route: popularity -s*ln(rank+1) over randomly permuted experts",
    )
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--arms", nargs="*", default=["stock", "stock_fp8"])
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args()
    cfg = {
        "shape": args.shape,
        "T": args.T,
        "arms": args.arms,
        "rounds": args.rounds,
        "iters": args.iters,
        "graph": args.graph,
        "route": args.route,
        "zipf_s": args.zipf_s,
    }
    t0 = time.time()
    ranks = tl.spawn(args.tp, _run_rank, cfg)
    rows = summarize(ranks, args.arms, args.rounds)
    errs = [e for r in ranks for e in r["errors"]]
    mode = "graph" if args.graph else "eager"
    print(f"EP route share per rank: {ranks[0]['share']}")
    rname = f"perm s={args.zipf_s}" if args.route == "perm" else args.route
    print_rows(f"{args.shape} T{args.T} {rname}, TP{args.tp}, {mode}", rows)
    for e in errs:
        print("ERROR", e)
    print(f"wall {time.time() - t0:.0f}s")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"args": vars(args), "rows": rows, "errors": errs}, fh, indent=1)
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
