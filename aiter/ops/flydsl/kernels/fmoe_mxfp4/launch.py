# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The ``@flyc.jit`` launcher of the fused MXFP4 MoE: a thin ``@flyc.kernel``
around ``setup`` + ``run_producer``. A fused kernel (producer + TP combine)
is the same shape: build ``FmoeCfg`` / ``FmoeArgs``, call ``setup`` with an
arena of at least ``cfg.lm["end"]`` bytes, ``run_producer``, then its own
stages."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import Constexpr, Int8

from aiter.ops.flydsl.kernels.kernels_common import format_kernel_name

from .config import FmoeCfg
from .res import FmoeArgs, setup
from .sched import run_producer


@flyc.jit
def launch_fmoe_mxfp4(
    arg_o: fx.Pointer,
    arg_x: fx.Pointer,
    arg_gu: fx.Pointer,
    arg_dw: fx.Pointer,
    arg_ids: fx.Pointer,
    arg_rw: fx.Pointer,
    arg_eids: fx.Pointer,
    arg_nvalid: fx.Pointer,
    arg_xs: fx.Pointer,
    arg_gs: fx.Pointer,
    arg_ds: fx.Pointer,
    arg_sem: fx.Pointer,
    arg_p: fx.Pointer,
    i32_tokens: fx.Int32,
    i32_experts: fx.Int32,
    arg_ctrl: fx.Pointer,
    arg_aux: fx.Pointer,
    arg_hws: fx.Pointer,
    stream: fx.Stream,
    D: Constexpr[int],
    I: Constexpr[int],
    cols: Constexpr[int],
    slices: Constexpr[int],
    grid: Constexpr[int],
    admit: Constexpr[int],
    dn_depth: Constexpr[int],
    ROWS: Constexpr[int],
    TURN_N: Constexpr[int],
    ring: Constexpr[int],
    stored: Constexpr[int],
    occ: Constexpr[int],
    ws: Constexpr[int],
    out: Constexpr[str],
    topk: Constexpr[int],
    tp: Constexpr[int],
    overlap: Constexpr[str],
    colwin_n: Constexpr[int],
    colwin_mode: Constexpr[str],
    pub: Constexpr[str],
    prio: Constexpr[str] = "none",
    tail: Constexpr[str] = "none",
    colwin_cols: Constexpr[str] = "",
    p2: Constexpr[str] = "none",
    p2_steal: Constexpr[str] = "static",
    p2_aux: Constexpr[int] = 0,
    p2_unroll: Constexpr[int] = 3,
):
    cfg = FmoeCfg(
        D,
        I,
        cols,
        slices,
        grid,
        admit,
        dn_depth,
        ROWS,
        TURN_N,
        ring,
        stored,
        occ,
        ws,
        out,
        topk,
        tp,
        overlap,
        colwin_n,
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
    threads = cfg.threads
    ARENA = cfg.lm["end"]

    @fx.struct
    class Arena:
        data: fx.Array[Int8, ARENA, 16]

    @flyc.kernel(
        name=format_kernel_name(cfg.kernel_name), known_block_size=[threads, 1, 1]
    )
    def kernel_fmoe(
        arg_o: fx.Int64,
        arg_x: fx.Int64,
        arg_gu: fx.Int64,
        arg_dw: fx.Int64,
        arg_ids: fx.Int64,
        arg_rw: fx.Int64,
        arg_eids: fx.Int64,
        arg_nvalid: fx.Int64,
        arg_xs: fx.Int64,
        arg_gs: fx.Int64,
        arg_ds: fx.Int64,
        arg_sem: fx.Int64,
        arg_p: fx.Int64,
        i32_tokens: fx.Int32,
        i32_experts: fx.Int32,
        arg_ctrl: fx.Int64,
        arg_aux: fx.Int64,
        arg_hws: fx.Int64,
    ):
        a = FmoeArgs(
            arg_o,
            arg_x,
            arg_gu,
            arg_dw,
            arg_ids,
            arg_rw,
            arg_eids,
            arg_nvalid,
            arg_xs,
            arg_gs,
            arg_ds,
            arg_sem,
            arg_p,
            i32_tokens,
            i32_experts,
            arg_ctrl,
            arg_aux,
            arg_hws,
        )
        r = setup(cfg, a, Arena)
        run_producer(cfg, r)

    kernel_fmoe(
        fx.Int64(fx.ptrtoint(arg_o)),
        fx.Int64(fx.ptrtoint(arg_x)),
        fx.Int64(fx.ptrtoint(arg_gu)),
        fx.Int64(fx.ptrtoint(arg_dw)),
        fx.Int64(fx.ptrtoint(arg_ids)),
        fx.Int64(fx.ptrtoint(arg_rw)),
        fx.Int64(fx.ptrtoint(arg_eids)),
        fx.Int64(fx.ptrtoint(arg_nvalid)),
        fx.Int64(fx.ptrtoint(arg_xs)),
        fx.Int64(fx.ptrtoint(arg_gs)),
        fx.Int64(fx.ptrtoint(arg_ds)),
        fx.Int64(fx.ptrtoint(arg_sem)),
        fx.Int64(fx.ptrtoint(arg_p)),
        i32_tokens,
        i32_experts,
        fx.Int64(fx.ptrtoint(arg_ctrl)),
        fx.Int64(fx.ptrtoint(arg_aux)),
        fx.Int64(fx.ptrtoint(arg_hws)),
        value_attrs={"rocdl.waves_per_eu": occ * (2 if ws else 1)},
    ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)
