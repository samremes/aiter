# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One-launch TP MXFP4 MoE layer (``fuse=1``): host side of
``kernels/tp_sdma/fused_tp.py``.

``tp_moe_fused(call, knobs, ctx) -> TpMoeOut`` runs, on the current stream:
``moe_sorting`` (zeroes O), the MXFP4 X quant with the sorted scale shuffle,
a 256-byte ``ctrl`` memset, and one persistent kernel (our ws=2 producer, then
the TP combine: k-sum + encode, SDMA reduce-scatter, owner reduce, SDMA
all-gather, residual add + (Gemma)RMSNorm (+MXFP4)).

What it needs from ``ctx`` (the layer's context): a ``TpCombineContext``
(``tp_sdma/context.py``), either ``ctx`` itself or one of its attributes
``cmb`` (``layer.TpMoeContext``) / ``combine_ctx`` / ``cctx`` / ``combine``. It reads ``rank``, ``world``,
``max_rows``, ``model_dim``, ``wires``, ``q_per_peer``, ``inbox_bytes``,
``peer_tab``, ``send_ptr``, ``ctrl`` (64 int32: producer words 0-15, combine
16-47, fused 48-49), ``err``, ``epoch``, ``xh_for(xport)``, ``next_epoch()``
and advances ``host_epoch``. It stores its own workspace (``idle_a`` marks)
as ``_fused_ws`` on that context, allocated on the first call (outside graph
capture), so epoch-valued words never mix two contexts' epochs.
"""

from __future__ import annotations

import dataclasses
import os

import torch

from ..fmoe_mxfp4 import (
    COLS,
    _partial,
    _scratch,
    _semaphore,
    fmoe_grid,
    fmoe_mxfp4_config,
)
from ..kernels.fmoe_mxfp4.config import LDS_BYTES, FmoeCfg
from ..kernels.kernels_common import set_slp_vectorize_once_used
from ..kernels.tensor_shim import _run_compiled
from ..kernels.tp_sdma import codec
from ..kernels.tp_sdma.combine import (
    EPI_ROWS_MAX,
    WAVES,
    CombineCfg,
    mxfp4_scale_shape,
)
from ..kernels.tp_sdma.fused_tp import make_fused_kernel
from .knobs import TpMoeKnobs
from .types import TpMoeCall, TpMoeOut

ROWS = 64


# Debug (profiling only): parts of idle_a / idle_wg kept, "a" last-round
# gate/up waves (idle_a only), "e" early WGs, "s" E(0) skips pre-encoded
# blocks. Every subset is correct.
def _idle_parts() -> str:
    return os.environ.get("TP_FUSED_IDLE_PARTS", "aes")


_KERNELS: dict = {}


def combine_context(ctx):
    """The ``TpCombineContext`` inside the layer's ``ctx`` (see the module doc)."""
    for name in ("cmb", "combine_ctx", "cctx", "combine"):
        c = ctx.__dict__.get(name) if hasattr(ctx, "__dict__") else None
        if c is not None and hasattr(c, "peer_tab"):
            return c
    if hasattr(ctx, "peer_tab"):
        return ctx
    raise TypeError(
        "tp_moe_fused needs a TpCombineContext (ctx itself, or ctx.combine_ctx)"
    )


def _kind(knobs: TpMoeKnobs) -> str:
    if knobs.out == "int16_atomic":
        return "int16_atomic"
    return "fp8_1x32" if knobs.p_dtype == "fp8_1x32" else "bf16"


def fused_configs(
    knobs: TpMoeKnobs,
    *,
    world: int,
    model_dim: int,
    inter_dim: int,
    topk: int,
    device,
    stored: int | None = None,
    gemma: bool = False,
    eps: float = 1e-6,
    **ckw,
):
    """``(FmoeCfg, CombineCfg)`` of the fused kernel for ``knobs`` and a shape."""
    knobs.validate(model_dim)
    if knobs.fuse != 1:
        raise ValueError("tp_moe_fused is fuse=1")
    kind = _kind(knobs)
    if kind == "int16_atomic":
        stored = 0
    elif kind == "fp8_1x32" or stored is None:
        stored = topk
    slices, turn_n = _geometry(knobs, model_dim, inter_dim, topk, stored)
    colwin = knobs.overlap in ("colwin", "both")
    grid = fmoe_grid(device, inter_dim, slices, 1)
    fcfg = FmoeCfg(
        model_dim,
        inter_dim,
        COLS,
        slices,
        grid,
        0,
        2,
        ROWS,
        turn_n,
        2,
        stored,
        1,
        2,
        kind,
        topk,
        1,
        "colwin" if colwin else "none",
        knobs.colwin_n if colwin else 0,
        knobs.colwin_mode,
        knobs.pub,
        getattr(knobs, "prio", "none"),
        getattr(knobs, "tail", "none"),
    )
    seg = knobs.seg_split if knobs.overlap in ("rowseg", "both") else "u1"
    if colwin:
        ckw["windows"] = tuple(fcfg.TURN_N * n for n in fcfg.windows)
        ckw["prod_wait"] = "window"
    else:
        ckw["prod_wait"] = "all"
    if knobs.cmb_start != "after_barrier" and "s" in _idle_parts():
        ckw["pre_done"] = True
    ckw.setdefault("halves", getattr(knobs, "cmb_waves", 4) // 4)
    ccfg = CombineCfg.from_knobs(
        dataclasses.replace(knobs, seg_split=seg, fuse=2),
        world=world,
        model_dim=model_dim,
        topk=topk,
        stored=stored if kind == "bf16" else None,
        gemma=bool(gemma),
        eps=float(eps),
        **ckw,
    )
    return fcfg, ccfg


def _geometry(knobs, model_dim, inter_dim, topk, stored):
    """``(slices, turn_n)``: the layer's ``ours_geometry`` (fuse=2 uses the
    same), else the producer default."""
    try:
        from .layer import ours_geometry
    except ImportError:
        slices, turn_n, _ = fmoe_mxfp4_config(inter_dim, ROWS)
        return slices, turn_n
    colwin = knobs.overlap in ("colwin", "both")
    slices, turn_n, _, _ = ours_geometry(
        model_dim,
        inter_dim,
        topk=topk,
        p_dtype=knobs.p_dtype,
        out=knobs.out,
        stored=stored,
        overlap="colwin" if colwin else "none",
        colwin_n=knobs.colwin_n,
        colwin_mode=knobs.colwin_mode,
        pub=knobs.pub,
    )
    return slices, turn_n


def get_fused_launch(fcfg, ccfg, start, counts=False, parts="ae"):
    key = (fcfg, ccfg, start, counts, parts)
    fn = _KERNELS.get(key)
    if fn is None:
        fn = make_fused_kernel(fcfg, ccfg, start, counts, parts)
        set_slp_vectorize_once_used(fn, False)
        _KERNELS[key] = fn
    return fn


def check_residency(fcfg: FmoeCfg, device, halves: int = 1) -> None:
    """Every WG must be resident (the combine spins on peers and counters):
    one 8-wave WG a CU (waves_per_eu 2 caps the VGPRs at 256) and the LDS of
    the producer arena + the combine's 2.4 KB."""
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    if fcfg.grid > cus:
        raise ValueError(f"fused grid {fcfg.grid} exceeds {cus} CUs")
    lds = (
        fcfg.lm["end"]
        + 2 * WAVES * EPI_ROWS_MAX * 4
        + 8 * 4
        + 2 * codec.BLOCK_I32 * 4 * halves
    )
    if lds > LDS_BYTES:
        raise ValueError(f"fused LDS {lds} B exceeds {LDS_BYTES}")


def _ptr(t) -> int:
    return 0 if t is None else int(t.data_ptr())


def _front_end(call: TpMoeCall, experts: int, zero_o: bool):
    """moe_sorting (block 64) + the X MXFP4 quant with the sorted scale shuffle,
    as ``fused_moe`` runs them. ``zero_o``: allocate and zero the [T, D] O buffer
    (only the int16 accumulator and the hybrid's atomic slots read it)."""
    from aiter import dtypes
    from aiter.fused_moe import moe_sorting
    from aiter.ops.quant import fused_dynamic_mxfp4_quant_moe_sort

    sti, sw, sei, nvi, o = moe_sorting(
        call.topk_ids,
        call.topk_weights,
        experts,
        call.model_dim,
        dtypes.bf16,
        ROWS,
        accumulate=zero_o,
    )
    xq, xs = fused_dynamic_mxfp4_quant_moe_sort(
        call.x,
        sorted_ids=sti,
        num_valid_ids=nvi,
        token_num=call.tokens,
        topk=call.topk,
        block_size=ROWS,
        sorted_weights=sw,
        num_experts_upper_bound=experts,
    )
    return sti, sw, sei, nvi, o, xq, xs


def _fused_ws(cctx, start: str, ccfg: CombineCfg):
    """int32 ``[max_rows late marks | segment-0 done words]`` for idle_a."""
    if start != "idle_a":
        return None, 0
    rows_pad = -(-cctx.max_rows // ccfg.row_unit) * ccfg.row_unit
    n_done = rows_pad * cctx.model_dim // codec.BLOCK_ELEMS
    ws = getattr(cctx, "_fused_ws", None)
    if ws is None or ws.numel() < cctx.max_rows + n_done:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("call tp_moe_fused once eagerly before graph capture")
        ws = torch.zeros(cctx.max_rows + n_done, dtype=torch.int32, device=cctx.device)
        cctx._fused_ws = ws
    return ws, n_done


def tp_moe_fused(call: TpMoeCall, knobs: TpMoeKnobs, ctx, *, trace=None) -> TpMoeOut:
    """The ``fuse=1`` layer (module docstring). ``trace``: debug int64
    ``[grid, 64]`` stage clocks of the combine part (``combine.TRACE_SLOTS``)."""
    cctx = combine_context(ctx)
    T, D, k = call.tokens, call.model_dim, call.topk
    E = call.w2.shape[0]
    I = call.w2.shape[2] * 2
    dev = call.x.device
    stored = getattr(knobs, "stored", None)
    ckw = {}
    if trace is not None:
        ckw["trace"] = True
    fcfg, ccfg = fused_configs(
        knobs,
        world=cctx.world,
        model_dim=D,
        inter_dim=I,
        topk=k,
        device=dev,
        stored=stored,
        gemma=call.gemma,
        eps=call.eps,
        **ckw,
    )
    if knobs.xport == "host_gated":
        raise ValueError("fuse=1 does not arm host_gated copies; use own_pkt")
    if knobs.wire not in cctx.wires:
        raise ValueError(f"context has no inbox for wire={knobs.wire}")
    if T > cctx.max_rows or D != cctx.model_dim:
        raise ValueError(f"shape {(T, D)} exceeds the context")
    rows_pad = -(-T // ccfg.row_unit) * ccfg.row_unit
    if rows_pad * D // codec.BLOCK_ELEMS * ccfg.block_bytes > cctx.inbox_bytes:
        raise ValueError(
            f"T={T} pads to {rows_pad} rows (unit {ccfg.row_unit}): build the "
            "context with a larger max_rows"
        )
    if knobs.xport == "own_pkt" and knobs.q_per_peer != cctx.q_per_peer:
        raise ValueError("q_per_peer differs from the context's")
    check_residency(fcfg, dev, ccfg.halves)
    start = knobs.cmb_start
    # Debug: idle_a block counters in ctrl[50..53] (fused_tp.CTRL_DBG).
    counts = os.environ.get("TP_FUSED_COUNTS", "0") == "1"
    parts = "".join(c for c in _idle_parts() if c in "ae")
    if start == "idle_wg":
        start, parts = "idle_a", parts.replace("a", "")
    launch = get_fused_launch(fcfg, ccfg, start, counts, parts)

    kind = fcfg.out
    stored_n = fcfg.stored
    sti, sw, sei, nvi, o, xq, xs = _front_end(
        call, E, zero_o=kind == "int16_atomic" or stored_n < k
    )
    aux = hws = _semaphore(dev)
    partial = o
    if stored_n:
        partial = _partial(dev, max(T * stored_n, sti.numel()) * D)
    if kind == "fp8_1x32":
        aux = _scratch("s8", dev, T * k * D // 32, torch.uint8)
    elif kind == "int16_atomic":
        if call.col_scales is None or call.col_scales.numel() != D:
            raise ValueError("out=int16_atomic needs call.col_scales [D]")
        aux = call.col_scales.float().contiguous()
    if fcfg.colwin:
        n_items = -(-sti.numel() // ROWS)
        hws = _scratch("hws", dev, n_items * fcfg.h_tile_bytes, torch.uint8)
    pre_ws, pre_n = _fused_ws(cctx, start, ccfg)

    res_out = torch.empty_like(call.residual)
    out = xq_o = xs_o = None
    if knobs.epi_out == "bf16" or ccfg.mx_keep_bf16:
        out = torch.empty_like(call.residual)
    if knobs.epi_out == "mxfp4":
        xq_o = torch.empty((T, D // 2), dtype=torch.uint8, device=dev)
        xs_o = torch.empty(mxfp4_scale_shape(T, D), dtype=torch.uint8, device=dev)
    from flydsl.expr.typing import Int32, Int64, Stream

    stream = torch.cuda.current_stream(dev)
    I64 = Int64
    cctx.ctrl.zero_()
    _run_compiled(
        launch,
        I64(_ptr(o)),
        I64(_ptr(xq)),
        I64(_ptr(call.w1)),
        I64(_ptr(call.w2)),
        I64(_ptr(sti)),
        I64(_ptr(sw)),
        I64(_ptr(sei)),
        I64(_ptr(nvi)),
        I64(_ptr(xs)),
        I64(_ptr(call.w1_scale)),
        I64(_ptr(call.w2_scale)),
        I64(_ptr(_semaphore(dev))),
        I64(_ptr(partial)),
        Int32(T),
        Int32(E),
        I64(_ptr(cctx.ctrl)),
        I64(_ptr(aux)),
        I64(_ptr(hws)),
        Int32(cctx.rank),
        Int32(cctx.inbox_bytes),
        I64(_ptr(call.residual)),
        I64(_ptr(res_out)),
        I64(_ptr(call.norm_weight)),
        I64(_ptr(out)),
        I64(_ptr(xq_o)),
        I64(_ptr(xs_o)),
        I64(_ptr(cctx.peer_tab)),
        I64(cctx.send_ptr),
        I64(_ptr(cctx.err)),
        I64(_ptr(cctx.epoch)),
        I64(cctx.xh_for(knobs.xport)),
        I64(_ptr(trace)),
        I64(_ptr(pre_ws)),
        Int32(pre_n),
        Stream(stream),
    )
    cctx.host_epoch = cctx.next_epoch()
    return TpMoeOut(out=out, residual_out=res_out, x_q=xq_o, x_s=xs_o)


__all__ = ["combine_context", "fused_configs", "tp_moe_fused"]
