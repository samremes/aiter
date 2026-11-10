# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch of the standalone TP combine (``fuse=2``).

``tp_combine(p, residual, weight, eps, knobs, ctx, topk=...)`` reduces this
rank's stored MoE partials over the TP group and applies the residual add +
(Gemma)RMSNorm (+MXFP4) epilogue. See ``kernels/tp_sdma/combine.py``.
"""

from __future__ import annotations

import os

import torch
from flydsl.expr.typing import Int32, Int64, Stream

from ..kernels.tensor_shim import _run_compiled
from ..kernels.tp_sdma.combine import (
    FLAG_BYTES,
    PH_AG,
    PH_RS,
    CombineCfg,
    host_flag_off,
    host_seg_geom,
    make_combine_kernel,
    mxfp4_scale_shape,
)
from .knobs import TpMoeKnobs

# Workgroups per CU of cmb_ctas="all". The combine spins on flags and counters,
# so every WG must be resident (<= 128 VGPRs at 4; the kernel uses < 100).
WGS_PER_CU = int(os.environ.get("TP_COMBINE_WGS_PER_CU", "2"))

_KERNELS: dict = {}


def combine_grid(cfg: CombineCfg, device) -> int:
    if cfg.cmb_ctas != "all":
        return int(cfg.cmb_ctas)
    cu = torch.cuda.get_device_properties(device).multi_processor_count
    return int(cu) * WGS_PER_CU


def get_combine_launch(cfg: CombineCfg, grid: int):
    key = (cfg, int(grid))
    fn = _KERNELS.get(key)
    if fn is None:
        # cmb_ctas=all: WGS_PER_CU WGs of 4 waves share a CU, so cap the
        # registers at that occupancy (every WG must be resident).
        wpe = WGS_PER_CU if cfg.cmb_ctas == "all" else 0
        fn = make_combine_kernel(cfg, int(grid), waves_per_eu=wpe)
        _KERNELS[key] = fn
    return fn


_RESIDENT: dict = {}


def check_residency(launch, args, cfg: CombineCfg, grid: int, device) -> int:
    """Fail loudly if the combine grid cannot be co-resident.

    Every combine WG spins on peers and local counters, so a WG that waits for
    a CU slot deadlocks the call into the flag timeout (``TP_COMBINE_WGS_PER_CU
    =4`` above the 3/CU VGPR limit did, combine-notes section 5). The compiled
    kernel's occupancy (``max_blocks_per_cu``, from its VGPR/SGPR/LDS use) must
    cover ``ceil(grid / CUs)``. Checked once per (kernel, grid, device),
    before the first dispatch; returns the occupancy.
    Kernels of other streams that hold CUs are not accounted for.
    """
    key = (launch, int(grid), torch.device(device).index)
    blocks = _RESIDENT.get(key)
    if blocks is not None:
        return blocks
    # Compile (or load from the disk cache) without dispatching, then query
    # the HIP occupancy of the code object.
    launch._compile_only(*args)
    arts = list(launch._mem_cache.values())
    if len(arts) != 1:
        raise RuntimeError(f"expected one compiled combine artifact, got {len(arts)}")
    blocks = int(arts[0].max_blocks_per_cu())
    cus = int(torch.cuda.get_device_properties(device).multi_processor_count)
    need = -(-int(grid) // cus)
    if need > blocks:
        raise RuntimeError(
            f"TP combine grid {grid} needs {need} resident WGs per CU on {cus} CUs, "
            f"but the compiled kernel ({cfg.name()}) fits {blocks}; it would "
            "deadlock. Lower TP_COMBINE_WGS_PER_CU or cmb_ctas."
        )
    _RESIDENT[key] = blocks
    return blocks


def _ptr(t) -> int:
    return 0 if t is None else int(t.data_ptr())


def _arm_host_gated(ctx, cfg: CombineCfg, rows: int, epoch: int) -> None:
    """Pre-arm the ROCr copies of every (phase, segment, peer) of the next call
    (``xport=host_gated``, eager only): gate ``phase * nseg + s`` of peer ``p``.

    A peer's copies run in order on one engine, so they are armed in the order
    the kernel releases them (step ``j``: RS(j), then AG(j - 1)). Arming all RS
    gates first would park AG(0) behind RS(nseg - 1), which the kernel releases
    only after it has waited for AG(0) with ``epi=inline_seg``.
    """
    tr = ctx.transports["host_gated"]
    W, me = ctx.world, ctx.rank
    par = epoch & 1
    rs_off = FLAG_BYTES + par * ctx.inbox_bytes
    ag_off = FLAG_BYTES + (par + 2) * ctx.inbox_bytes
    geom = host_seg_geom(cfg, rows)
    ns = len(geom)
    order = []
    for j in range(ns + 1):
        if j < ns:
            order.append((PH_RS, j))
        if j >= 1:
            order.append((PH_AG, j - 1))
    for phase, s in order:
        off, own = geom[s]
        plan = {}
        for p in range(W):
            if p == me:
                continue
            pb = ctx.peer_bases[p]
            if phase == PH_RS:
                src = ctx.send_ptr + off + p * own
                dst = pb + rs_off + off + me * own
            else:
                src = ctx.ipc_base + ag_off + off + me * own
                dst = pb + ag_off + off + me * own
            copies = [(src, dst, own)] if own else []
            plan[p] = (copies, pb + host_flag_off(phase, s, me), epoch)
        tr.arm(phase * cfg.nseg + s, plan)


def tp_combine(
    p,
    residual,
    weight,
    eps: float,
    knobs: TpMoeKnobs,
    ctx,
    *,
    topk: int,
    stored: int | None = None,
    o=None,
    s8=None,
    sc=None,
    gemma: bool = False,
    out=None,
    residual_out=None,
    mx_keep_bf16: bool = False,
    budget: int | None = None,
    e_chunk: int | None = None,
    trace=None,
    stream=None,
):
    """Top-k sum + TP all-reduce (RS / owner reduce / AG) + add + RMSNorm.

    Inputs (plan section 9.4), selected by ``knobs`` and ``stored``:

    - ``knobs.out="stored"``, ``p_dtype="bf16"``: ``p`` bf16 ``[T, k, D]``
      (``topk=1``: ``[T, D]`` O); with ``stored=m < k`` also ``o`` bf16 ``[T, D]``
      and ``p`` holds ``[T, m, D]``.
    - ``p_dtype="fp8_1x32"``: ``p`` fp8 e4m3fn ``[T, k, D]`` and ``s8`` uint8
      e8m0 ``[T, k, D // 32]``.
    - ``out="int16_atomic"``: ``o`` uint32 ``[T, D // 2]`` int16 pairs and ``sc``
      fp32 ``[D]`` column scales (``p`` unused).

    ``residual`` bf16 ``[T, D]`` is updated in place unless ``residual_out``
    is given. Returns ``(out, residual_out)`` for ``epi_out="bf16"``,
    ``(out, residual_out, x_q, x_s)`` for ``"mxfp4"`` (``out`` is ``None``
    unless ``mx_keep_bf16``); ``x_q``/``x_s`` follow
    ``per_1x32_f4_quant_hip(shuffle=True)``. With ``epi="none"`` returns the
    packed gathered X (uint8 view of the AG inbox, valid until the call after
    next).

    ``trace``: debug int64 tensor ``[grid, 64]`` that receives per-WG
    ``s_memrealtime`` stamps (100 MHz) at the stage boundaries.
    """
    T, D = residual.shape
    knobs.validate(D)
    if knobs.fuse != 2 or knobs.cmb_start != "after_barrier":
        raise ValueError("the standalone combine is fuse=2, cmb_start=after_barrier")
    if knobs.wire not in ctx.wires:
        raise ValueError(f"context has no inbox for wire={knobs.wire}")
    if T > ctx.max_rows or D != ctx.model_dim:
        raise ValueError(
            f"shape {(T, D)} exceeds the context ({ctx.max_rows}, {ctx.model_dim})"
        )
    kw = {"gemma": bool(gemma), "eps": float(eps), "mx_keep_bf16": bool(mx_keep_bf16)}
    if budget is not None:
        kw["budget"] = int(budget)
    if e_chunk is not None:
        kw["e_chunk"] = int(e_chunk)
    if trace is not None:
        kw["trace"] = True
    cfg = CombineCfg.from_knobs(
        knobs, world=ctx.world, model_dim=D, topk=topk, stored=stored, **kw
    )
    if cfg.src in ("P", "P8", "P+O") and cfg.slots and p is None:
        raise ValueError("p is required")
    if cfg.src in ("P+O", "O32") and o is None:
        raise ValueError("o is required")
    dev = residual.device
    grid = combine_grid(cfg, dev)
    launch = get_combine_launch(cfg, grid)
    if residual_out is None:
        residual_out = residual
    xq = xs = None
    if knobs.epi != "none":
        if out is None and (knobs.epi_out == "bf16" or mx_keep_bf16):
            out = torch.empty_like(residual)
        if knobs.epi_out == "mxfp4":
            xq = torch.empty((T, D // 2), dtype=torch.uint8, device=dev)
            xs = torch.empty(mxfp4_scale_shape(T, D), dtype=torch.uint8, device=dev)
    if stream is None:
        stream = torch.cuda.current_stream(dev)
    xh = ctx.xh_for(knobs.xport)
    if knobs.xport == "own_pkt" and knobs.q_per_peer != ctx.q_per_peer:
        raise ValueError(
            f"q_per_peer={knobs.q_per_peer} but the context has {ctx.q_per_peer} queues per peer"
        )
    if knobs.xport == "host_gated":
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("xport=host_gated cannot be graph-captured")
        # Graph replays (or other knobs' calls) on this context advance only
        # the device epoch; arm the gates for the epoch the kernel will use.
        ctx.host_epoch = int(ctx.epoch.item())
        _arm_host_gated(ctx, cfg, T, ctx.next_epoch())
    with torch.cuda.device(dev), torch.cuda.stream(stream):
        args = (
            Int32(ctx.rank),
            Int32(T),
            Int32(ctx.inbox_bytes),
            Int64(_ptr(p)),
            Int64(_ptr(o)),
            Int64(_ptr(s8)),
            Int64(_ptr(sc)),
            Int64(_ptr(residual)),
            Int64(_ptr(residual_out)),
            Int64(_ptr(weight)),
            Int64(_ptr(out)),
            Int64(_ptr(xq)),
            Int64(_ptr(xs)),
            Int64(_ptr(ctx.peer_tab)),
            Int64(ctx.send_ptr),
            Int64(_ptr(ctx.ctrl)),
            Int64(_ptr(ctx.err)),
            Int64(_ptr(ctx.epoch)),
            Int64(xh),
            Int64(_ptr(trace)),
            Stream(stream),
        )
        check_residency(launch, args, cfg, grid, dev)
        ctx.ctrl.zero_()
        _run_compiled(launch, *args)
    ctx.host_epoch = ctx.next_epoch()
    if knobs.epi == "none":
        nbytes = -(-T // cfg.row_unit) * cfg.row_unit * D // 2048 * cfg.block_bytes
        return (ctx.ag_inbox(ctx.host_epoch & 1, nbytes),)
    if knobs.epi_out == "mxfp4":
        return out, residual_out, xq, xs
    return out, residual_out
