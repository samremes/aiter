# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host wrapper for the FlyDSL fused MXFP4 (a4w4) g1u1 silu MoE (gfx950)."""

from __future__ import annotations

import math

import flydsl.compiler as flyc
import torch
from torch import Tensor

from .kernels.fmoe_mxfp4_gfx950 import (
    ROW_TILES,
    check_config,
    launch_fmoe_mxfp4,
    lds_bytes,
)
from .kernels.kernels_common import set_slp_vectorize_once_used
from .kernels.moe_reduce import compile_moe_reduction
from .kernels.tensor_shim import _compile_and_run, _run_compiled, ptr_arg

set_slp_vectorize_once_used(launch_fmoe_mxfp4, False)

COLS = 256

# Compiled launchers by their Constexprs
# (D, I, cols, slices, grid, admit, dn_depth, rows, turn_n, ring, stored, occ, ws).
_COMPILED: dict[tuple, flyc.CompiledFunction] = {}
_SEM: dict[torch.device, Tensor] = {}


def _semaphore(device: torch.device) -> Tensor:
    """The down-phase admission counter; every launch leaves it at zero."""
    sem = _SEM.get(device)
    if sem is None:
        # Past the counter: KO=trace's per-tile clocks (16 tiles x 4 a WG).
        sem = _SEM[device] = torch.zeros(
            16 + 4096 * 64, dtype=torch.int32, device=device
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
) -> Tensor:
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
    check_config(model_dim, inter_dim, COLS, slices, dn_depth, rows, turn_n, ring, ws)
    if stored:
        assert topk is not None and 0 < stored <= topk, "stored needs topk"
        # A stored row must be one tile's whole sum: no column split.
        assert slices * COLS == inter_dim, "stored needs slices * 256 == inter_dim"
        partial = _partial(
            out.device, max(tokens * stored, sorted_ids.numel()) * model_dim
        )
    else:
        partial = out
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
        _semaphore(x_q.device),
        partial,
    )
    stream = torch.cuda.current_stream(x_q.device)
    args = (*map(ptr_arg, tensors), tokens, experts, stream, *constexprs)
    compiled = _COMPILED.get(constexprs)
    if compiled is not None:
        compiled(*args)
    else:
        compiled = _compile_and_run(launch_fmoe_mxfp4, *args)
        if compiled is not None:
            _COMPILED[constexprs] = compiled
    if stored:
        fmoe_reduce(partial, out, tokens, stored, accumulate=stored < topk)
    return out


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


def _partial(device: torch.device, numel: int) -> Tensor:
    """The stored-partials scratch (bf16), grown on demand; every element the
    reduce reads is written by the kernel, so it is never zeroed."""
    buf = _PARTIAL.get(device)
    if buf is None or buf.numel() < numel:
        buf = _PARTIAL[device] = torch.empty(numel, dtype=torch.bfloat16, device=device)
    return buf


__all__ = [
    "ROW_TILES",
    "fmoe_grid",
    "fmoe_mxfp4_config",
    "fmoe_mxfp4_g1u1_flydsl",
    "fmoe_mxfp4_slices",
    "fmoe_reduce",
]
