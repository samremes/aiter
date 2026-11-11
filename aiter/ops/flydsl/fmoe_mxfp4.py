# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host wrapper for the FlyDSL fused MXFP4 (a4w4) g1u1 silu MoE (gfx950)."""

from __future__ import annotations

import math
from typing import NamedTuple

import flydsl.compiler as flyc
import torch
from torch import Tensor

from .kernels.fmoe_mxfp4.config import (
    P2_CTRL_WORDS,
    P2_MAX_ITEMS,
    P2_SCRATCH_OFF,
    colwin_turns,
)
from .kernels.fmoe_mxfp4_gfx950 import (
    ROW_TILES,
    WT_BASE,
    WT_WORDS,
    check_config,
    h_kq,
    launch_fmoe_mxfp4,
    lds_bytes,
)
from .kernels.kernels_common import set_slp_vectorize_once_used
from .kernels.moe_reduce import compile_moe_reduction
from .kernels.tensor_shim import _compile_and_run, _run_compiled, ptr_arg

set_slp_vectorize_once_used(launch_fmoe_mxfp4, False)

COLS = 256

# Compiled launchers by their Constexprs (D, I, cols, slices, grid, admit,
# dn_depth, rows, turn_n, ring, stored, occ, ws, out, topk, tp, overlap,
# colwin_n, colwin_mode, pub, prio, tail).
_COMPILED: dict[tuple, flyc.CompiledFunction] = {}
_SEM: dict[torch.device, Tensor] = {}


def _semaphore(device: torch.device) -> Tensor:
    """The down-phase admission counter; every launch leaves it at zero."""
    sem = _SEM.get(device)
    if sem is None:
        # Past the counter: KO=trace's per-tile clocks (16 tiles x 4 a WG),
        # then KO=wtrace's WT_WORDS clocks a WG (WT_BASE..).
        sem = _SEM[device] = torch.zeros(
            WT_BASE + 1024 * WT_WORDS, dtype=torch.int32, device=device
        )
    return sem


def fmoe_mxfp4_slices(inter_dim: int, rows: int = 64, turn_n: int = 256) -> int:
    """Column slices one tile runs: all of them up to eight (one routed
    partial per expert and token), else the largest divisor that fits LDS."""
    n = inter_dim // COLS
    return next(
        s
        for s in range(min(n, 8), 0, -1)
        if n % s == 0 and lds_bytes(COLS, s, rows, turn_n) <= 160 * 1024
    )


def fmoe_mxfp4_config(inter_dim: int, rows: int = 64):
    """Default (slices, turn_n, ring) for a row tile: wide down turns while
    the relay fits, and at 128 rows a two-phase weight ring (the accumulators
    take half the register file)."""
    ring = 4 if rows == 64 else 2
    for turn_n in (256, 128):
        slices = fmoe_mxfp4_slices(inter_dim, rows, turn_n)
        if slices * COLS == inter_dim or turn_n == 128:
            return slices, turn_n, ring


def fmoe_grid(device: torch.device, inter_dim: int, slices: int, occ: int = 1) -> int:
    """``occ`` workgroups per CU, rounded down so the grid splits evenly into
    XCDs and column tiles."""
    ps_deno = inter_dim // (COLS * slices)
    step = math.lcm(ps_deno, 16)
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    return cus * occ // step * step


class TpOutput(NamedTuple):
    """What the TP output mode produced (section 9.4 of the plan), all on the
    launch's stream; ``ctrl`` words are released as tiles finish.

    - ``p``: bf16 ``[T, stored, D]`` partials (``p_dtype`` bf16, stored > 0);
    - ``o``: bf16 ``[T, D]`` (hybrid ``stored < topk``: the atomic slots;
      the caller zeroed it);
    - ``p8`` / ``s8``: ``[T, topk, D]`` float8_e4m3fn and ``[T, topk, D/32]``
      uint8 e8m0 (``p_dtype`` fp8_1x32): value = fp8 * 2^(e - 127);
    - ``o32``: ``[T, D/2]`` int32 packed int16 pairs (``out`` int16_atomic,
      a view of the zeroed ``out``), decode with ``decode_int16``;
    - ``ctrl``: int32 control words (ctrl[0] tiles done, ctrl[1 + w] tiles
      done for column window w, ctrl[8] the tile target, ctrl[15] int16
      contributions past the headroom).
    """

    p: Tensor | None
    o: Tensor | None
    p8: Tensor | None
    s8: Tensor | None
    o32: Tensor | None
    ctrl: Tensor


def fmoe_mxfp4_g1u1_flydsl(
    out: Tensor,
    x_q: Tensor,
    w1: Tensor,
    w2: Tensor,
    sorted_ids: Tensor,
    sorted_weights: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    x_scale: Tensor,
    w1_scale: Tensor,
    w2_scale: Tensor,
    slices: int | None = None,
    admit: int = 0,
    dn_depth: int = 2,
    rows: int = 64,
    turn_n: int | None = None,
    ring: int | None = None,
    stored: int = 0,
    topk: int | None = None,
    occ: int = 1,
    ws: int = 0,
    tp: bool = False,
    p_dtype: str = "bf16",
    out_mode: str = "stored",
    col_scales: Tensor | None = None,
    ctrl: Tensor | None = None,
    overlap: str = "none",
    colwin_n: int = 2048,
    colwin_mode: str = "two_phase",
    pub: str = "wg",
    reduce: bool = True,
    prio: str = "none",
    tail: str = "none",
    colwin_cols: str = "",
    p2: str = "none",
    p2_steal: str = "static",
    p2_aux: int = 0,
    p2_unroll: int = 3,
) -> Tensor | TpOutput:
    """``out[t] += sum_k w_k * down(silu(gate(x_t)) * up(x_t))`` for sorted
    ``rows``-row blocks; ``out`` must be zeroed by the caller.

    ``x_q`` ``[T, D/2]`` fp4x2 and ``x_scale`` ``[pad32(S), pad8(D/32)]`` e8m0
    are ``fused_dynamic_mxfp4_quant_moe_sort`` over the ``moe_sorting`` (block
    ``rows``) outputs; ``w1`` ``[E, 2I, D/2]`` and ``w2`` ``[E, D, I/2]`` fp4x2
    preshuffled (16, 16), ``w1_scale`` / ``w2_scale`` ``e8m0_shuffle``d.
    ``admit``: down-phase workgroups at once in grid / 16 (0: default).
    ``dn_depth``: down weight buffers (units in flight + 1).
    ``turn_n``: down output columns per turn; ``ring``: gate/up weight phases
    buffered (both default per ``fmoe_mxfp4_config``).
    ``stored``: routing slots (of ``topk``) whose rows the kernel stores into a
    ``[T, stored, D]`` bf16 partial buffer instead of adding them atomically;
    a reduce pass then adds them into ``out``. It moves output work from the
    L2 atomic units (one bf16 pair per clock and channel) to HBM bandwidth.
    With ``stored == topk`` the reduce writes ``out``, which then needs no
    zeroing. ``occ``: workgroups per CU (2 needs ring 2 and half the LDS).
    ``ws``: eight waves (256 VGPRs a wave: ring 2). 1: four output waves
    merge the relay, so stores and atomics stay out of the compute waves'
    vmcnt. 2: ping-pong; waves 0-3 run gate/up of tile i while waves 4-7 run
    down and the output of tile i - 1, so the output spreads over the tile.

    ``tp``: the TP output mode (ws 0 or 2). No reduce runs: the kernel leaves
    P (and O for the hybrid) for a combine, releases ``ctrl[0]`` per finished
    tile and writes the tile target to ``ctrl[8]``; returns ``TpOutput``.
    ``ctrl`` (int32, >= 16 words) is zeroed here unless given (then the caller
    zeroes it). In this mode only:
    ``p_dtype`` "fp8_1x32" stores every slot (``stored == topk``) as fp8 with
    an e8m0 scale per 32 columns; ``out_mode`` "int16_atomic" adds every slot
    as packed int16 pairs, ``round(x / col_scales[col])``, into ``out`` viewed
    as int32 ``[T, D/2]`` (zeroed by the caller); ``ctrl[15]`` counts
    contributions past ``32767 // topk`` (zero: no lane can have wrapped).
    ``overlap`` "colwin" (ws 2): h goes to an HBM workspace and down runs
    window-outer over ``colwin_n`` columns, releasing ``ctrl[1 + w]`` per
    tile-window; ``colwin_mode`` "two_phase" (all gate/up first) or
    "pp_first" (window 0 under the ping-pong).
    ``pub``: "wg" releases ctrl[0] (and ctrl[1 + w]) once a workgroup, by its
    tile count, when its last tile (of the window) is out; "tile" once a
    tile (finer, ~+9% kernel time at DeepSeek 16k stored 8).
    ``reduce`` False skips the standalone reduce (benchmarks of the kernel).
    ``prio`` (ws 2): s_setprio 1 for the down/output waves, ``PRIOS``.
    ``tail`` (ws 2, no colwin): "split2" runs a last round that fills at most
    half the grid as half-tiles on two workgroups each (``TAILS``); the TP
    release target ``ctrl[8]`` then counts the halves.
    ``colwin_cols`` ("3584x2560x1024"), ``p2``, ``p2_steal``, ``p2_aux``,
    ``p2_unroll``: the decoupled Phase-2 knockouts of design doc 11 (KO-1 /
    KO-2), see ``kernels/fmoe_mxfp4/phase2.py``; ``ctrl`` then needs
    ``P2_CTRL_WORDS`` words.
    """
    tokens = x_q.shape[0]
    model_dim = x_q.shape[1] * 2
    experts = w2.shape[0]
    inter_dim = w2.shape[2] * 2
    assert w1.shape[1] == 2 * inter_dim and w1.shape[2] * 2 == model_dim
    assert x_scale.shape[1] == model_dim // 32  # D % 1024 == 0: no pad8
    d_slices, d_turn, d_ring = fmoe_mxfp4_config(inter_dim, rows)
    turn_n = turn_n or d_turn
    ring = ring or (2 if ws else d_ring)
    if slices is None:
        slices = (
            d_slices if turn_n == d_turn else fmoe_mxfp4_slices(inter_dim, rows, turn_n)
        )
    assert p_dtype in ("bf16", "fp8_1x32") and out_mode in ("stored", "int16_atomic")
    kind = (
        "int16_atomic"
        if out_mode == "int16_atomic"
        else "fp8_1x32" if p_dtype == "fp8_1x32" else "bf16"
    )
    if tp:
        assert ws in (0, 2), "the TP output mode publishes per tile under ws 0 or 2"
        assert topk is not None
    tp_k = topk if tp else 0
    check_config(
        model_dim,
        inter_dim,
        COLS,
        slices,
        dn_depth,
        rows,
        turn_n,
        ring,
        ws,
        kind,
        stored,
        tp_k,
        overlap,
        colwin_n if overlap == "colwin" else 0,
        colwin_mode,
        int(tp),
        pub,
        prio,
        tail,
        colwin_cols,
        p2,
        p2_steal,
        p2_aux,
        p2_unroll,
    )
    dev = x_q.device
    p8 = s8 = o32 = None
    aux = hws = _semaphore(dev)
    if stored:
        assert topk is not None and 0 < stored <= topk, "stored needs topk"
        # A stored row must be one tile's whole sum: no column split.
        assert slices * COLS == inter_dim, "stored needs slices * 256 == inter_dim"
        partial = _partial(dev, max(tokens * stored, sorted_ids.numel()) * model_dim)
    else:
        partial = out
    if kind == "fp8_1x32":
        p8 = partial.view(torch.uint8)[: tokens * topk * model_dim]
        p8 = p8.view(torch.float8_e4m3fn).view(tokens, topk, model_dim)
        s8 = aux = _scratch("s8", dev, tokens * topk * model_dim // 32, torch.uint8)
        s8 = s8.view(tokens, topk, model_dim // 32)
    elif kind == "int16_atomic":
        assert col_scales is not None and col_scales.numel() == model_dim
        aux = col_scales.float().contiguous()
        o32 = out.view(torch.int32).view(tokens, model_dim // 2)
    if overlap == "colwin":
        n_items = -(-sorted_ids.numel() // rows)
        h_tile = slices * (COLS // 256) * rows * 128 + h_kq(COLS, slices) * rows * 16
        n_hws = n_items * h_tile
        if p2 != "none":
            from .kernels.fmoe_mxfp4.phase2 import p2_scratch_bytes

            assert n_hws <= P2_SCRATCH_OFF and n_items <= P2_MAX_ITEMS
            wins = colwin_turns(model_dim, turn_n, colwin_n, colwin_cols)
            n_hws = P2_SCRATCH_OFF + p2_scratch_bytes(
                model_dim, topk, turn_n, wins, tokens
            )
        hws = _scratch("hws", dev, n_hws, torch.uint8)
    if tp and ctrl is None:
        ctrl = _scratch("ctrl", dev, P2_CTRL_WORDS if p2 != "none" else 64, torch.int32)
        ctrl.zero_()
    if not tp:
        ctrl = _semaphore(dev)
    grid = fmoe_grid(x_q.device, inter_dim, slices, occ)
    constexprs = (
        model_dim,
        inter_dim,
        COLS,
        slices,
        grid,
        admit,
        dn_depth,
        rows,
        turn_n,
        ring,
        stored,
        occ,
        ws,
        kind,
        tp_k,
        int(tp),
        overlap,
        colwin_n if overlap == "colwin" else 0,
        colwin_mode,
        pub,
        prio,
        tail,
        colwin_cols,
        p2,
        p2_steal,
        p2_aux,
        p2_unroll,
    )
    tensors = (
        out,
        x_q,
        w1,
        w2,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        x_scale,
        w1_scale,
        w2_scale,
        _semaphore(dev),
        partial,
    )
    stream = torch.cuda.current_stream(dev)
    args = (
        *map(ptr_arg, tensors),
        tokens,
        experts,
        *map(ptr_arg, (ctrl, aux, hws)),
        stream,
        *constexprs,
    )
    compiled = _COMPILED.get(constexprs)
    if compiled is not None:
        compiled(*args)
    else:
        compiled = _compile_and_run(launch_fmoe_mxfp4, *args)
        if compiled is not None:
            _COMPILED[constexprs] = compiled
    if tp:
        p = None
        if kind == "bf16" and stored:
            p = partial[: tokens * stored * model_dim].view(tokens, stored, model_dim)
        o = out if kind == "bf16" and stored < topk else None
        return TpOutput(p, o, p8, s8, o32, ctrl)
    if stored and reduce:
        fmoe_reduce(partial, out, tokens, stored, accumulate=stored < topk)
    return out


def colwin_windows(model_dim: int, colwin_n: int, colwin_cols: str = "") -> int:
    """Column windows (ctrl[1 + w] counters) of ``overlap`` colwin."""
    if colwin_cols:
        return len(colwin_cols.split("x"))
    return -(-model_dim // colwin_n)


def decode_fp8_partials(p8: Tensor, s8: Tensor) -> Tensor:
    """f32 ``[T, k, D]`` of fp8 partials with e8m0 scales per 32 columns."""
    T_, k, D = p8.shape
    v = p8.float().view(T_, k, D // 32, 32)
    sc = torch.exp2(s8.float() - 127.0).unsqueeze(-1)
    return (v * sc).view(T_, k, D)


def decode_int16(o32: Tensor, col_scales: Tensor) -> Tensor:
    """f32 ``[T, D]`` of packed int16 pair sums: lo = sext16(u), hi = (u - lo) >> 16."""
    u = o32.to(torch.int64)
    lo = ((u & 0xFFFF) ^ 0x8000) - 0x8000
    hi = (u - lo) >> 16
    hi = ((hi & 0xFFFF) ^ 0x8000) - 0x8000
    q = torch.stack((lo, hi), dim=-1).view(o32.shape[0], -1).float()
    return q * col_scales.float().view(1, -1)


def calibrate_int16_scales(
    p: Tensor, topk: int, headroom: float = 2.0, floor: float = 1e-30
) -> Tensor:
    """Per-column f32 scales for ``out_mode`` int16_atomic from a sample of
    every contribution (``p`` ``[T, k, D]``: a TP run with ``stored == topk``
    bf16): ``headroom * topk * max|contribution| / 32767``, so no sum of
    ``topk`` contributions leaves int16 and no contribution trips the
    ``ctrl[15]`` overflow count (it counts |q| > 32767 // topk)."""
    amax = p.float().abs().amax(dim=(0, 1))
    return (amax * (headroom * topk / 32767.0)).clamp_min(floor).contiguous()


def fmoe_reduce(
    partial: Tensor, out: Tensor, tokens: int, stored: int, accumulate: bool
) -> None:
    """``out (+)= partial[T, stored, D].sum(1)`` with aiter's FlyDSL topk reduce."""
    model_dim = out.shape[-1]
    exe = compile_moe_reduction(
        topk=stored, model_dim=model_dim, dtype_str="bf16", accumulate=accumulate
    )
    empty = _EMPTY_I32.get(out.device)
    if empty is None:
        empty = _EMPTY_I32[out.device] = torch.empty(
            0, dtype=torch.int32, device=out.device
        )
    stream = torch.cuda.current_stream(out.device)
    _run_compiled(
        exe,
        ptr_arg(partial),
        ptr_arg(out),
        ptr_arg(empty),
        ptr_arg(empty),
        ptr_arg(empty),
        tokens,
        stream,
    )


_EMPTY_I32: dict[torch.device, Tensor] = {}
_PARTIAL: dict[torch.device, Tensor] = {}
_SCRATCH: dict[tuple, Tensor] = {}


def _scratch(name: str, device: torch.device, numel: int, dtype) -> Tensor:
    """A named scratch buffer, grown on demand (never zeroed here)."""
    buf = _SCRATCH.get((name, device))
    if buf is None or buf.numel() < numel or buf.dtype != dtype:
        buf = _SCRATCH[(name, device)] = torch.empty(numel, dtype=dtype, device=device)
    return buf[:numel]


def _partial(device: torch.device, numel: int) -> Tensor:
    """The stored-partials scratch (bf16), grown on demand; every element the
    reduce reads is written by the kernel, so it is never zeroed."""
    buf = _PARTIAL.get(device)
    if buf is None or buf.numel() < numel:
        buf = _PARTIAL[device] = torch.empty(numel, dtype=torch.bfloat16, device=device)
    return buf


__all__ = [
    "ROW_TILES",
    "TpOutput",
    "calibrate_int16_scales",
    "colwin_windows",
    "decode_fp8_partials",
    "decode_int16",
    "fmoe_grid",
    "fmoe_mxfp4_config",
    "fmoe_mxfp4_g1u1_flydsl",
    "fmoe_mxfp4_slices",
    "fmoe_reduce",
]
