# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Work Package E: Grand MoE unified preamble, dispatch, and execution pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import gpu, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

import aiter
from aiter import dtypes
from aiter.ops.flydsl.kernels import tensor_shim as _ts
from aiter.ops.flydsl.kernels.grand_moe import combine_epi as ce
from aiter.ops.flydsl.kernels.grand_moe import common_isa as isa
from aiter.ops.flydsl.kernels.grand_moe import ctrl_layout as cl
from aiter.ops.flydsl.kernels.grand_moe import gemm1_8w as g1
from aiter.ops.flydsl.kernels.grand_moe import gemm2_8w as g2
from aiter.ops.flydsl.kernels.grand_moe import sdma_device as sdma

_DEFAULT_STREAM = fx.Stream(None)


@dataclass(frozen=True)
class PipelineKey:
    model_dim: int
    inter_dim_loc: int
    num_experts_total: int
    ep_size: int
    tp_size: int
    topk: int
    a_dtype: str
    w1_dtype: str
    h_dtype: str
    w2_dtype: str
    p_dtype: str
    wire_format: str
    act: str
    epi_mode: str
    out_dtype: str
    unit_offset_norm: bool
    input_sp: bool
    output_sp: bool
    small_t_fused: bool
    small_t_fused_lds_h: bool
    dense_mode: bool
    dense_combine: bool
    g_exp: int
    tp2_relays: int
    disp_slot0_off: int
    disp_slot_bytes: int
    comb_slot0_off: int
    comb_slot_bytes: int
    ag_slot0_off: int
    ag_slot_bytes: int
    compress_ag_int4: bool = False
    fuse_w0_on_p1: bool = False


_PIPELINE_CACHE: dict[PipelineKey, dict] = {}
_TP2_RELAY_CACHE: dict[tuple, object] = {}


def _compile_wait_ipc_kernel(
    world: int,
    phase: int,
    sub_idx: int,
    include_self: bool = False,
    epoch_delta: int = 0,
):
    kname = f"gm_wait_ipc_W{world}_P{phase}_S{sub_idx}_self{int(include_self)}" + (
        f"_edm{-epoch_delta}"
        if epoch_delta < 0
        else (f"_ed{epoch_delta}" if epoch_delta > 0 else "")
    )

    @flyc.kernel(name=kname, known_block_size=[64, 1, 1])
    def _wait_kernel(
        ipc_me_va: fx.Int64,
        err_va: fx.Int64,
        epoch_va: fx.Int64,
        rank_i32: fx.Int32,
    ):
        lane = fx.Int32(gpu.thread_id("x"))
        epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va)) + fx.Int32(epoch_delta)
        sdma.wait_ipc_flags_sys(
            ipc_me_va,
            phase,
            sub_idx,
            rank_i32,
            epoch_i32,
            world,
            lane,
            err_va,
            include_self=include_self,
        )

    @flyc.jit
    def _launch(
        ipc_me_va: fx.Int64,
        err_va: fx.Int64,
        epoch_va: fx.Int64,
        rank_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _wait_kernel(ipc_me_va, err_va, epoch_va, rank_i32).launch(
            grid=(1, 1, 1), block=(64, 1, 1), stream=stream
        )

    return isa.fast_launcher(_launch)


def _compile_dispatch_ag_kernel(
    world: int,
    disp_slot0_off: int,
    disp_slot_bytes: int,
):
    """Zero-host-sync Input AllGather: stage self to disp_inbox[slot] + SDMA put to peers."""
    kname = f"gm_disp_ag_W{world}"

    @flyc.kernel(name=kname, known_block_size=[256, 1, 1])
    def _disp_ag_stage_kernel(
        xq_va: fx.Int64,
        xs_va: fx.Int64,
        topk_ids_va: fx.Int64,
        topk_w_va: fx.Int64,
        ipc_me_va: fx.Int64,
        epoch_va: fx.Int64,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        ids_b: fx.Int32,
        w_b: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wg_x = fx.Int32(gpu.block_id("x"))
        grid_x = fx.Int32(gpu.grid_dim.x)
        g_tid = wg_x * fx.Int32(256) + tid
        g_stride = grid_x * fx.Int32(256)

        epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
        slot = epoch_i32 & fx.Int32(1)
        disp_slot_va = (
            ipc_me_va
            + fx.Int64(disp_slot0_off)
            + fx.Int64(slot) * fx.Int64(disp_slot_bytes)
        )
        w_l_rows = fx.Int64(world) * fx.Int64(l_rows_i32)
        xs_base_off = w_l_rows * fx.Int64(xq_b)
        ids_base_off = xs_base_off + w_l_rows * fx.Int64(xs_b)
        w_base_off = ids_base_off + w_l_rows * fx.Int64(ids_b)
        rank_row_off = fx.Int64(rank_i32) * fx.Int64(l_rows_i32)

        def _copy_dwords(src_base: fx.Int64, dst_base: fx.Int64, nbytes: fx.Int32):
            ndw = nbytes.shrui(fx.Int32(2))
            idx = g_tid
            while idx < ndw:
                val = isa.agent_ld_u32(src_base + fx.Int64(idx) * fx.Int64(4))
                isa.sys_st_u32(dst_base + fx.Int64(idx) * fx.Int64(4), val)
                idx = idx + g_stride

        if valid_owner_rows_i32 > fx.Int32(0):
            _copy_dwords(
                xq_va,
                disp_slot_va + rank_row_off * fx.Int64(xq_b),
                valid_owner_rows_i32 * xq_b,
            )
            _copy_dwords(
                xs_va,
                disp_slot_va + xs_base_off + rank_row_off * fx.Int64(xs_b),
                valid_owner_rows_i32 * xs_b,
            )
            _copy_dwords(
                topk_ids_va,
                disp_slot_va + ids_base_off + rank_row_off * fx.Int64(ids_b),
                valid_owner_rows_i32 * ids_b,
            )
            _copy_dwords(
                topk_w_va,
                disp_slot_va + w_base_off + rank_row_off * fx.Int64(w_b),
                valid_owner_rows_i32 * w_b,
            )
        isa.wait_vmcnt(0)

    @flyc.kernel(name=f"{kname}_send", known_block_size=[64, 1, 1])
    def _disp_ag_send_kernel(
        xq_va: fx.Int64,
        xs_va: fx.Int64,
        topk_ids_va: fx.Int64,
        topk_w_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        handles_va: fx.Int64,
        epoch_va: fx.Int64,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        ids_b: fx.Int32,
        w_b: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wg_x = fx.Int32(gpu.block_id("x"))
        if (wg_x < fx.Int32(world)) & (tid == fx.Int32(0)):
            peer = wg_x
            if peer != rank_i32:
                epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
                slot = epoch_i32 & fx.Int32(1)
                epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
                peer_ipc_va = isa.agent_ld_u64(
                    peer_ipc_tab_va + fx.Int64(peer) * fx.Int64(8)
                )
                flag_meta_va = (
                    peer_ipc_va
                    + fx.Int64(cl.flag_byte_offset(cl.PH_DISP_CNT, 2, 0))
                    + fx.Int64(rank_i32) * fx.Int64(8)
                )
                flag_data_va = (
                    peer_ipc_va
                    + fx.Int64(cl.flag_byte_offset(cl.PH_DISP_DATA, 0, 0))
                    + fx.Int64(rank_i32) * fx.Int64(8)
                )
                if valid_owner_rows_i32 > fx.Int32(0):
                    disp_slot_va = (
                        peer_ipc_va
                        + fx.Int64(disp_slot0_off)
                        + fx.Int64(slot) * fx.Int64(disp_slot_bytes)
                    )
                    w_l_rows = fx.Int64(world) * fx.Int64(l_rows_i32)
                    xs_base_off = w_l_rows * fx.Int64(xq_b)
                    ids_base_off = xs_base_off + w_l_rows * fx.Int64(xs_b)
                    w_base_off = ids_base_off + w_l_rows * fx.Int64(ids_b)
                    rank_row_off = fx.Int64(rank_i32) * fx.Int64(l_rows_i32)
                    # 1. Send tiny metadata (ids, weights) first -> PH_DISP_CNT(2)
                    meta_copies = [
                        (
                            topk_ids_va,
                            disp_slot_va
                            + ids_base_off
                            + rank_row_off * fx.Int64(ids_b),
                            valid_owner_rows_i32 * ids_b,
                        ),
                        (
                            topk_w_va,
                            disp_slot_va + w_base_off + rank_row_off * fx.Int64(w_b),
                            valid_owner_rows_i32 * w_b,
                        ),
                    ]
                    sdma.sdma_put_batched_1d(
                        handles_va,
                        peer,
                        meta_copies,
                        flag_meta_va,
                        epoch_u64,
                        mp=False,
                    )
                    # 2. Immediately enqueue bulk payload (xq, xs) on same queue -> PH_DISP_DATA(0)
                    data_copies = [
                        (
                            xq_va,
                            disp_slot_va + rank_row_off * fx.Int64(xq_b),
                            valid_owner_rows_i32 * xq_b,
                        ),
                        (
                            xs_va,
                            disp_slot_va + xs_base_off + rank_row_off * fx.Int64(xs_b),
                            valid_owner_rows_i32 * xs_b,
                        ),
                    ]
                    sdma.sdma_put_batched_1d(
                        handles_va,
                        peer,
                        data_copies,
                        flag_data_va,
                        epoch_u64,
                        mp=False,
                    )
                else:
                    isa.sys_st_u64(flag_meta_va, epoch_u64)
                    isa.sys_st_u64(flag_data_va, epoch_u64)
                    isa.wait_vmcnt(0)

    @flyc.jit
    def _launch(
        xq_va: fx.Int64,
        xs_va: fx.Int64,
        topk_ids_va: fx.Int64,
        topk_w_va: fx.Int64,
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        handles_va: fx.Int64,
        epoch_va: fx.Int64,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        ids_b: fx.Int32,
        w_b: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _disp_ag_stage_kernel(
            xq_va,
            xs_va,
            topk_ids_va,
            topk_w_va,
            ipc_me_va,
            epoch_va,
            xq_b,
            xs_b,
            ids_b,
            w_b,
            l_rows_i32,
            valid_owner_rows_i32,
            rank_i32,
        ).launch(grid=(64, 1, 1), block=(256, 1, 1), stream=stream)
        _disp_ag_send_kernel(
            xq_va,
            xs_va,
            topk_ids_va,
            topk_w_va,
            peer_ipc_tab_va,
            handles_va,
            epoch_va,
            xq_b,
            xs_b,
            ids_b,
            w_b,
            l_rows_i32,
            valid_owner_rows_i32,
            rank_i32,
        ).launch(grid=(world, 1, 1), block=(64, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


def _compile_disp_unpack_meta_kernel(
    world: int,
    topk: int,
    disp_slot0_off: int,
    disp_slot_bytes: int,
    mode: str = "all",
    wait_phase: int | None = None,
    wait_sub_idx: int = 0,
):
    """Unpack (xq, xs, ids, weights) from disp_inbox[slot] -> cached recv bufs + mask padding."""
    if mode not in ("all", "meta_only", "xq_xs_only"):
        raise ValueError(f"Unsupported disp_unpack mode={mode!r}")
    do_xq_xs = mode in ("all", "xq_xs_only")
    do_meta = mode in ("all", "meta_only")
    wp_tag = f"_w{wait_phase}_{wait_sub_idx}" if wait_phase is not None else ""
    kname = f"gm_disp_unpack_meta_W{world}_k{topk}_{mode}{wp_tag}"

    @flyc.kernel(name=kname, known_block_size=[cl.BLOCK_THREADS, 1, 1])
    def _unpack_kernel(
        ipc_me_va: fx.Int64,
        disp_peer_counts_va: fx.Int64,
        disp_recv_order_va: fx.Int64,
        xq_out_va: fx.Int64,
        xs_out_va: fx.Int64,
        ids_out_va: fx.Int64,
        w_out_va: fx.Int64,
        err_va: fx.Int64,
        epoch_va: fx.Int64,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        rank_i32: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wg_x = fx.Int32(gpu.block_id("x"))
        grid_x = fx.Int32(gpu.grid_dim.x)
        g_tid = wg_x * fx.Int32(cl.BLOCK_THREADS) + tid
        g_stride = grid_x * fx.Int32(cl.BLOCK_THREADS)

        epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
        if fx.const_expr(wait_phase is not None and world > 1):
            wave_in_wg = tid // fx.Int32(64)
            lane = tid % fx.Int32(64)
            if wave_in_wg == fx.Int32(0):
                sdma.wait_ipc_flags_sys(
                    ipc_me_va,
                    wait_phase,
                    wait_sub_idx,
                    rank_i32,
                    epoch_i32,
                    world,
                    lane,
                    err_va,
                    include_self=False,
                )
            isa.s_barrier()
        slot = epoch_i32 & fx.Int32(1)
        disp_slot_va = (
            ipc_me_va
            + fx.Int64(disp_slot0_off)
            + fx.Int64(slot) * fx.Int64(disp_slot_bytes)
        )
        ids_b = fx.Int32(topk * 4)
        w_b = fx.Int32(topk * 4)
        total_rows = fx.Int32(world) * l_rows_i32
        w_l_rows = fx.Int64(total_rows)
        xs_src_base = disp_slot_va + w_l_rows * fx.Int64(xq_b)
        ids_src_base = xs_src_base + w_l_rows * fx.Int64(xs_b)
        w_src_base = ids_src_base + w_l_rows * fx.Int64(ids_b)
        ro_src_base = w_src_base + w_l_rows * fx.Int64(w_b)

        # Copy XQ and XS from uncached disp_inbox -> cached MALL-resident recv buffers (AUX_SC1)
        if fx.const_expr(do_xq_xs):
            xq_v4 = xq_b >> fx.Int32(4)
            total_xq_v4 = total_rows * xq_v4
            xq_src_rsrc = isa.buf_rsrc(disp_slot_va, w_l_rows * fx.Int64(xq_b))
            xq_dst_rsrc = isa.buf_rsrc(xq_out_va, w_l_rows * fx.Int64(xq_b))
            k_xq = g_tid
            while k_xq < total_xq_v4:
                row_xq = k_xq // xq_v4
                b_xq = row_xq // l_rows_i32
                r_xq = row_xq % l_rows_i32
                lim_xq = valid_rows_per_rank_i32
                if disp_peer_counts_va != fx.Int64(0):
                    lim_xq = isa.agent_ld_u32(
                        disp_peer_counts_va + fx.Int64(b_xq) * fx.Int64(4)
                    )
                if r_xq < lim_xq:
                    v4_xq = isa.buf_load_v4i32(
                        xq_src_rsrc, k_xq * fx.Int32(16), 0, aux=isa.AUX_SYS
                    )
                    isa.buf_store_v4i32(
                        v4_xq, xq_dst_rsrc, k_xq * fx.Int32(16), 0, aux=isa.AUX_SC1
                    )
                k_xq = k_xq + g_stride

            xs_v4 = xs_b >> fx.Int32(4)
            total_xs_v4 = total_rows * xs_v4
            xs_src_rsrc = isa.buf_rsrc(xs_src_base, w_l_rows * fx.Int64(xs_b))
            xs_dst_rsrc = isa.buf_rsrc(xs_out_va, w_l_rows * fx.Int64(xs_b))
            k_xs = g_tid
            while k_xs < total_xs_v4:
                row_xs = k_xs // xs_v4
                b_xs = row_xs // l_rows_i32
                r_xs = row_xs % l_rows_i32
                lim_xs = valid_rows_per_rank_i32
                if disp_peer_counts_va != fx.Int64(0):
                    lim_xs = isa.agent_ld_u32(
                        disp_peer_counts_va + fx.Int64(b_xs) * fx.Int64(4)
                    )
                if r_xs < lim_xs:
                    v4_xs = isa.buf_load_v4i32(
                        xs_src_rsrc, k_xs * fx.Int32(16), 0, aux=isa.AUX_SYS
                    )
                    isa.buf_store_v4i32(
                        v4_xs, xs_dst_rsrc, k_xs * fx.Int32(16), 0, aux=isa.AUX_SC1
                    )
                k_xs = k_xs + g_stride

        if fx.const_expr(do_meta):
            row = g_tid
            while row < total_rows:
                b = row // l_rows_i32
                r_in_b = row % l_rows_i32
                lim = valid_rows_per_rank_i32
                if disp_peer_counts_va != fx.Int64(0):
                    lim = isa.agent_ld_u32(
                        disp_peer_counts_va + fx.Int64(b) * fx.Int64(4)
                    )
                    ro_loc = isa.sys_ld_u32(ro_src_base + fx.Int64(row) * fx.Int64(4))
                    isa.agent_st_u32(
                        disp_recv_order_va + fx.Int64(row) * fx.Int64(4),
                        b * l_rows_i32 + ro_loc,
                    )
                is_valid = r_in_b < lim
                for s in fx.range_constexpr(topk):
                    elem_off = (
                        fx.Int64(row) * fx.Int64(topk) + fx.Int64(s)
                    ) * fx.Int64(4)
                    id_val = (
                        isa.sys_ld_u32(ids_src_base + elem_off)
                        if is_valid
                        else fx.Int32(-1)
                    )
                    w_val = (
                        isa.sys_ld_u32(w_src_base + elem_off)
                        if is_valid
                        else fx.Int32(0)
                    )
                    isa.agent_st_u32(ids_out_va + elem_off, id_val)
                    isa.agent_st_u32(w_out_va + elem_off, w_val)
                row = row + g_stride
        isa.wait_vmcnt(0)

    @flyc.jit
    def _launch(
        ipc_me_va: fx.Int64,
        disp_peer_counts_va: fx.Int64,
        disp_recv_order_va: fx.Int64,
        xq_out_va: fx.Int64,
        xs_out_va: fx.Int64,
        ids_out_va: fx.Int64,
        w_out_va: fx.Int64,
        err_va: fx.Int64,
        epoch_va: fx.Int64,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        rank_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _unpack_kernel(
            ipc_me_va,
            disp_peer_counts_va,
            disp_recv_order_va,
            xq_out_va,
            xs_out_va,
            ids_out_va,
            w_out_va,
            err_va,
            epoch_va,
            xq_b,
            xs_b,
            l_rows_i32,
            valid_rows_per_rank_i32,
            rank_i32,
        ).launch(grid=(cl.NUM_CUS, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


def _compile_ep_count_exchange_kernel(world: int, g_exp: int):
    """Exchange per-group send_grp_cnts[world, g_exp] across peers via IPC header + PH_DISP_CNT."""
    kname = f"gm_ep_cnt_exch_W{world}_G{g_exp}"

    @flyc.kernel(name=kname, known_block_size=[64, 1, 1])
    def _cnt_exch_kernel(
        send_grp_cnts_va: fx.Int64,
        disp_peer_counts_va: fx.Int64,
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        err_va: fx.Int64,
        epoch_va: fx.Int64,
        rank_i32: fx.Int32,
    ):
        lane = fx.Int32(gpu.thread_id("x"))
        epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
        slot = epoch_i32 & fx.Int32(1)
        epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))

        if lane < fx.Int32(world):
            peer_ipc_va = isa.agent_ld_u64(
                peer_ipc_tab_va + fx.Int64(lane) * fx.Int64(8)
            )
            for g in fx.range_constexpr(g_exp):
                cnt_pg = isa.agent_ld_u32(
                    send_grp_cnts_va
                    + (fx.Int64(lane) * fx.Int64(16) + fx.Int64(g)) * fx.Int64(4)
                )
                cnt_dst_va = (
                    peer_ipc_va
                    + fx.Int64(cl.IPC_DISP_COUNTS_BASE)
                    + (
                        (fx.Int64(slot) * fx.Int64(8) + fx.Int64(rank_i32))
                        * fx.Int64(16)
                        + fx.Int64(g)
                    )
                    * fx.Int64(4)
                )
                isa.sys_st_u32(cnt_dst_va, cnt_pg)
            isa.wait_vmcnt(0)
            flag_dst_va = (
                peer_ipc_va
                + fx.Int64(cl.flag_byte_offset(cl.PH_DISP_CNT, 0, 0))
                + fx.Int64(rank_i32) * fx.Int64(8)
            )
            isa.sys_st_u64(flag_dst_va, epoch_u64)

        sdma.wait_ipc_flags_sys(
            ipc_me_va,
            cl.PH_DISP_CNT,
            0,
            rank_i32,
            epoch_i32,
            world,
            lane,
            err_va,
            include_self=True,
        )

        if lane < fx.Int32(world):
            total_b = fx.Int32(0)
            for g in fx.range_constexpr(g_exp):
                cnt_from_peer = isa.sys_ld_u32(
                    ipc_me_va
                    + fx.Int64(cl.IPC_DISP_COUNTS_BASE)
                    + (
                        (fx.Int64(slot) * fx.Int64(8) + fx.Int64(lane)) * fx.Int64(16)
                        + fx.Int64(g)
                    )
                    * fx.Int64(4)
                )
                total_b = total_b + cnt_from_peer
            isa.agent_st_u32(
                disp_peer_counts_va + fx.Int64(lane) * fx.Int64(4), total_b
            )

    @flyc.jit
    def _launch(
        send_grp_cnts_va: fx.Int64,
        disp_peer_counts_va: fx.Int64,
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        err_va: fx.Int64,
        epoch_va: fx.Int64,
        rank_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _cnt_exch_kernel(
            send_grp_cnts_va,
            disp_peer_counts_va,
            ipc_me_va,
            peer_ipc_tab_va,
            err_va,
            epoch_va,
            rank_i32,
        ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


def _compile_ep_send_sdma_kernel(
    world: int,
    g_exp: int,
    disp_slot0_off: int,
    disp_slot_bytes: int,
):
    """Sparse EP dispatch: stage self + send (ids,w) meta + per-group (xq,xs) SDMA."""
    kname = f"gm_ep_send_sdma_W{world}_G{g_exp}"

    @flyc.kernel(name=f"{kname}_self", known_block_size=[256, 1, 1])
    def _ep_stage_self_kernel(
        send_buf_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        ipc_me_va: fx.Int64,
        epoch_va: fx.Int64,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        ids_b: fx.Int32,
        w_b: fx.Int32,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wg_x = fx.Int32(gpu.block_id("x"))
        grid_x = fx.Int32(gpu.grid_dim.x)
        g_tid = wg_x * fx.Int32(256) + tid
        g_stride = grid_x * fx.Int32(256)

        cnt_self = isa.agent_ld_u32(
            disp_send_cnts_va + fx.Int64(rank_i32) * fx.Int64(4)
        )
        if cnt_self > fx.Int32(0):
            epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
            slot = epoch_i32 & fx.Int32(1)
            disp_slot_va = (
                ipc_me_va
                + fx.Int64(disp_slot0_off)
                + fx.Int64(slot) * fx.Int64(disp_slot_bytes)
            )
            w_l_rows = fx.Int64(world) * fx.Int64(l_rows_i32)
            xs_base_off = w_l_rows * fx.Int64(xq_b)
            ids_base_off = xs_base_off + w_l_rows * fx.Int64(xs_b)
            w_base_off = ids_base_off + w_l_rows * fx.Int64(ids_b)
            ro_base_off = w_base_off + w_l_rows * fx.Int64(w_b)
            rank_row_off = fx.Int64(rank_i32) * fx.Int64(l_rows_i32)

            def _cp_dw(src_base: fx.Int64, dst_base: fx.Int64, nbytes: fx.Int32):
                ndw = nbytes.shrui(fx.Int32(2))
                idx = g_tid
                while idx < ndw:
                    v = isa.agent_ld_u32(src_base + fx.Int64(idx) * fx.Int64(4))
                    isa.sys_st_u32(dst_base + fx.Int64(idx) * fx.Int64(4), v)
                    idx = idx + g_stride

            _cp_dw(
                send_buf_va + rank_row_off * fx.Int64(xq_b),
                disp_slot_va + rank_row_off * fx.Int64(xq_b),
                cnt_self * xq_b,
            )
            _cp_dw(
                send_buf_va + xs_base_off + rank_row_off * fx.Int64(xs_b),
                disp_slot_va + xs_base_off + rank_row_off * fx.Int64(xs_b),
                cnt_self * xs_b,
            )
            _cp_dw(
                send_buf_va + ids_base_off + rank_row_off * fx.Int64(ids_b),
                disp_slot_va + ids_base_off + rank_row_off * fx.Int64(ids_b),
                cnt_self * ids_b,
            )
            _cp_dw(
                send_buf_va + w_base_off + rank_row_off * fx.Int64(w_b),
                disp_slot_va + w_base_off + rank_row_off * fx.Int64(w_b),
                cnt_self * w_b,
            )
            _cp_dw(
                send_buf_va + ro_base_off + rank_row_off * fx.Int64(4),
                disp_slot_va + ro_base_off + rank_row_off * fx.Int64(4),
                cnt_self * fx.Int32(4),
            )
            isa.wait_vmcnt(0)

    @flyc.kernel(name=kname, known_block_size=[64, 1, 1])
    def _ep_send_kernel(
        send_buf_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        send_grp_cnts_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        handles_va: fx.Int64,
        epoch_va: fx.Int64,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        ids_b: fx.Int32,
        w_b: fx.Int32,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wg_x = fx.Int32(gpu.block_id("x"))
        if (wg_x < fx.Int32(world)) & (tid == fx.Int32(0)):
            peer = wg_x
            if peer != rank_i32:
                epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
                slot = epoch_i32 & fx.Int32(1)
                epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
                cnt_tot = isa.agent_ld_u32(
                    disp_send_cnts_va + fx.Int64(peer) * fx.Int64(4)
                )
                peer_ipc_va = isa.agent_ld_u64(
                    peer_ipc_tab_va + fx.Int64(peer) * fx.Int64(8)
                )
                disp_slot_va = (
                    peer_ipc_va
                    + fx.Int64(disp_slot0_off)
                    + fx.Int64(slot) * fx.Int64(disp_slot_bytes)
                )
                w_l_rows = fx.Int64(world) * fx.Int64(l_rows_i32)
                xs_base_off = w_l_rows * fx.Int64(xq_b)
                ids_base_off = xs_base_off + w_l_rows * fx.Int64(xs_b)
                w_base_off = ids_base_off + w_l_rows * fx.Int64(ids_b)
                ro_base_off = w_base_off + w_l_rows * fx.Int64(w_b)
                rank_row_off = fx.Int64(rank_i32) * fx.Int64(l_rows_i32)
                peer_row_off = fx.Int64(peer) * fx.Int64(l_rows_i32)

                # 1. Send (ids, weights, recv_order) metadata on sub_idx = g_exp FIRST on q_row = peer
                meta_flag_va = (
                    peer_ipc_va
                    + fx.Int64(cl.flag_byte_offset(cl.PH_DISP_DATA, g_exp, 0))
                    + fx.Int64(rank_i32) * fx.Int64(8)
                )
                if cnt_tot > fx.Int32(0):
                    sdma.sdma_put_batched_1d(
                        handles_va,
                        peer,
                        [
                            (
                                send_buf_va
                                + ids_base_off
                                + peer_row_off * fx.Int64(ids_b),
                                disp_slot_va
                                + ids_base_off
                                + rank_row_off * fx.Int64(ids_b),
                                cnt_tot * ids_b,
                            ),
                            (
                                send_buf_va + w_base_off + peer_row_off * fx.Int64(w_b),
                                disp_slot_va
                                + w_base_off
                                + rank_row_off * fx.Int64(w_b),
                                cnt_tot * w_b,
                            ),
                            (
                                send_buf_va + ro_base_off + peer_row_off * fx.Int64(4),
                                disp_slot_va + ro_base_off + rank_row_off * fx.Int64(4),
                                cnt_tot * fx.Int32(4),
                            ),
                        ],
                        meta_flag_va,
                        epoch_u64,
                        mp=False,
                    )
                else:
                    sdma.sdma_signal_only(
                        handles_va,
                        peer,
                        meta_flag_va,
                        epoch_u64,
                        mp=False,
                    )

                # 2. Send (xq, xs) per expert group g = 0 .. g_exp - 1 AFTER meta on q_row = peer
                row_off = fx.Int32(0)
                for g in fx.range_constexpr(g_exp):
                    cnt_pg = isa.agent_ld_u32(
                        send_grp_cnts_va
                        + (fx.Int64(peer) * fx.Int64(16) + fx.Int64(g)) * fx.Int64(4)
                    )
                    grp_flag_va = (
                        peer_ipc_va
                        + fx.Int64(cl.flag_byte_offset(cl.PH_DISP_DATA, g, 0))
                        + fx.Int64(rank_i32) * fx.Int64(8)
                    )
                    if cnt_pg > fx.Int32(0):
                        src_r = peer_row_off + fx.Int64(row_off)
                        dst_r = rank_row_off + fx.Int64(row_off)
                        sdma.sdma_put_batched_1d(
                            handles_va,
                            peer,
                            [
                                (
                                    send_buf_va + src_r * fx.Int64(xq_b),
                                    disp_slot_va + dst_r * fx.Int64(xq_b),
                                    cnt_pg * xq_b,
                                ),
                                (
                                    send_buf_va + xs_base_off + src_r * fx.Int64(xs_b),
                                    disp_slot_va + xs_base_off + dst_r * fx.Int64(xs_b),
                                    cnt_pg * xs_b,
                                ),
                            ],
                            grp_flag_va,
                            epoch_u64,
                            mp=False,
                        )
                    else:
                        sdma.sdma_signal_only(
                            handles_va,
                            peer,
                            grp_flag_va,
                            epoch_u64,
                            mp=False,
                        )
                    row_off = row_off + cnt_pg

    @flyc.jit
    def _launch(
        send_buf_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        send_grp_cnts_va: fx.Int64,
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        handles_va: fx.Int64,
        epoch_va: fx.Int64,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        ids_b: fx.Int32,
        w_b: fx.Int32,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _ep_stage_self_kernel(
            send_buf_va,
            disp_send_cnts_va,
            ipc_me_va,
            epoch_va,
            xq_b,
            xs_b,
            ids_b,
            w_b,
            l_rows_i32,
            rank_i32,
        ).launch(grid=(64, 1, 1), block=(256, 1, 1), stream=stream)
        _ep_send_kernel(
            send_buf_va,
            disp_send_cnts_va,
            send_grp_cnts_va,
            peer_ipc_tab_va,
            handles_va,
            epoch_va,
            xq_b,
            xs_b,
            ids_b,
            w_b,
            l_rows_i32,
            rank_i32,
        ).launch(grid=(world, 1, 1), block=(64, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


def _compile_tp2_relay_prepost_kernel(
    tp2_relays: int,
    n_win: int,
    bd_win: int,
    model_dim: int,
    wire_format: str,
    comb_slot0_off: int,
    comb_slot_bytes: int,
):
    """Pre-post [POLL_REGMEM + COPY_LARGE_SUB_WINDOW + ATOMIC_SWAP64] onto relay IOD SDMA rings."""
    kname = f"gm_tp2_relay_prepost_R{tp2_relays}_NW{n_win}_B{bd_win}_{wire_format}"
    wire_unit_rows = 4 if wire_format == "int4" else 1
    wire_unit_bytes = (
        cl.INT4_BLOCK_BYTES
        if wire_format == "int4"
        else (cl.MXFP8_CHUNK_BYTES if wire_format == "mxfp8" else 1024)
    )
    rect_x = (bd_win // 512) * wire_unit_bytes
    d_wire_pitch = (model_dim // 512) * wire_unit_bytes
    n_stripes = 1 + tp2_relays

    @flyc.kernel(name=kname, known_block_size=[64, 1, 1])
    def _prepost_kernel(
        relay_handles_va: fx.Int64,
        relay_bounce_tab_va: fx.Int64,
        relay_poll_tab_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        epoch_va: fx.Int64,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        r_idx_i32: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        if tid == fx.Int32(0):
            epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
            slot = epoch_i32 & fx.Int32(1)
            peer = fx.Int32(1) - rank_i32
            peer_ipc_va = isa.agent_ld_u64(
                peer_ipc_tab_va + fx.Int64(peer) * fx.Int64(8)
            )
            l_rows_unit = l_rows_i32 // fx.Int32(wire_unit_rows)
            stripe_rows = (l_rows_unit + fx.Int32(n_stripes - 1)) // fx.Int32(n_stripes)
            comb_inbox_slot_off = fx.Int64(comb_slot0_off) + fx.Int64(slot) * fx.Int64(
                comb_slot_bytes
            )
            stripe_id = r_idx_i32 + fx.Int32(1)
            row_start = stripe_id * stripe_rows
            rem = l_rows_unit - row_start
            sr = (rem > fx.Int32(0)).select(
                (rem < stripe_rows).select(rem, stripe_rows), fx.Int32(0)
            )
            if sr > fx.Int32(0):
                bounce_base_va = isa.agent_ld_u64(
                    relay_bounce_tab_va + fx.Int64(r_idx_i32) * fx.Int64(8)
                )
                poll_base_va = isa.agent_ld_u64(
                    relay_poll_tab_va + fx.Int64(r_idx_i32) * fx.Int64(8)
                )
                for w_idx in fx.range_constexpr(n_win):
                    slot_idx = (
                        fx.Int64(slot) * fx.Int64(2) + fx.Int64(rank_i32)
                    ) * fx.Int64(n_win) + fx.Int64(w_idx)
                    slot_off = slot_idx * fx.Int64(stripe_rows) * fx.Int64(rect_x)
                    poll_off = slot_idx * fx.Int64(8)
                    col_off = w_idx * bd_win
                    dst_va = (
                        peer_ipc_va
                        + comb_inbox_slot_off
                        + fx.Int64(rank_i32)
                        * fx.Int64(l_rows_unit)
                        * fx.Int64(d_wire_pitch)
                        + fx.Int64(col_off // 512) * fx.Int64(wire_unit_bytes)
                        + fx.Int64(row_start) * fx.Int64(d_wire_pitch)
                    )
                    hop2_flag_va = (
                        peer_ipc_va
                        + (
                            fx.Int64(cl.PH_TP2_HOP2) * fx.Int64(cl.MAX_IPC_SUB_IDX)
                            + fx.Int64(w_idx * 8)
                            + fx.Int64(stripe_id)
                        )
                        * fx.Int64(cl.MAX_WORLD_RANKS * 8)
                        + fx.Int64(rank_i32) * fx.Int64(8)
                    )
                    sdma.sdma_prepost_poll_2d_subwin(
                        relay_handles_va,
                        r_idx_i32,
                        poll_base_va + poll_off,
                        bounce_base_va + slot_off,
                        fx.Int32(rect_x),
                        dst_va,
                        fx.Int32(d_wire_pitch),
                        fx.Int32(rect_x),
                        sr,
                        hop2_flag_va,
                        epoch_i32,
                        mp=False,
                    )

    @flyc.jit
    def _launch(
        relay_handles_va: fx.Int64,
        relay_bounce_tab_va: fx.Int64,
        relay_poll_tab_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        epoch_va: fx.Int64,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        r_idx_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _prepost_kernel(
            relay_handles_va,
            relay_bounce_tab_va,
            relay_poll_tab_va,
            peer_ipc_tab_va,
            epoch_va,
            l_rows_i32,
            rank_i32,
            r_idx_i32,
        ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


def _compile_gemm1_wrapper(
    cfg: g1.Gemm1Config,
    *,
    use_disp_inbox: bool = False,
    disp_slot0_off: int = cl.FLAG_REGION_BYTES,
    disp_slot_bytes: int = 0,
):
    lds_bytes = g1.compute_gemm1_lds_bytes(cfg)
    grid_cus = (
        cl.NUM_CUS * 2 if lds_bytes <= (cl.MAX_LDS_BYTES // 2) else cl.NUM_CUS
    )
    kname = (
        f"gm_pipe_g1_{cfg.a_dtype}_{cfg.w1_dtype}_{cfg.h_dtype}_{cfg.act}_"
        f"{g1.resolve_tile_params(cfg)['tile_mode']}_D{cfg.model_dim}_I{cfg.inter_dim_loc}"
        f"_E{cfg.num_experts_loc}_di{int(use_disp_inbox)}_gs{int(cfg.disp_group_sync)}"
    )
    xq_b = cfg.model_dim if cfg.a_dtype == "fp8" else cfg.model_dim // 2

    @fx.struct
    class SharedStorage:
        __annotations__ = {"arena": fx.Array[fx.Int8, lds_bytes, 16]}

    @flyc.kernel(name=kname, known_block_size=[cl.BLOCK_THREADS, 1, 1])
    def _g1_kernel(
        xq_va: fx.Int64,
        xs_va: fx.Int64,
        w1_va: fx.Int64,
        w1s_va: fx.Int64,
        sorted_ids_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        mgroup_tab_va: fx.Int64,
        total_m_tiles_va: fx.Int64,
        hq_va: fx.Int64,
        hss_va: fx.Int64,
        ctrl_va: fx.Int64,
        ipc_me_va: fx.Int64,
        err_va: fx.Int64,
        epoch_va: fx.Int64,
        t_in_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        max_tiles_i32: fx.Int32,
        rank_i32: fx.Int32,
        situ_beta1: fx.Float32,
        situ_beta2: fx.Float32,
        clamp_limit: fx.Float32,
    ):
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_base_i32 = fx.Int32(fx.ptrtoint(lds.arena.ptr))
        epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
        if fx.const_expr(use_disp_inbox):
            slot = epoch_i32 & fx.Int32(1)
            disp_slot_va = (
                ipc_me_va
                + fx.Int64(disp_slot0_off)
                + fx.Int64(slot) * fx.Int64(disp_slot_bytes)
            )
            eff_xq_va = disp_slot_va
            eff_xs_va = disp_slot_va + fx.Int64(cfg.world) * fx.Int64(
                l_rows_i32
            ) * fx.Int64(xq_b)
        else:
            eff_xq_va = xq_va
            eff_xs_va = xs_va
        g1.emit_gemm1_8w_body(
            lds_base_i32,
            eff_xq_va,
            eff_xs_va,
            w1_va,
            w1s_va,
            sorted_ids_va,
            sorted_eids_va,
            mgroup_tab_va,
            total_m_tiles_va,
            hq_va,
            hss_va,
            ctrl_va,
            ipc_me_va,
            err_va,
            t_in_i32,
            max_tiles_i32,
            rank_i32,
            epoch_i32,
            situ_beta1,
            situ_beta2,
            clamp_limit,
            cfg=cfg,
        )

    @flyc.jit
    def _launch(
        xq_va: fx.Int64,
        xs_va: fx.Int64,
        w1_va: fx.Int64,
        w1s_va: fx.Int64,
        sorted_ids_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        mgroup_tab_va: fx.Int64,
        total_m_tiles_va: fx.Int64,
        hq_va: fx.Int64,
        hss_va: fx.Int64,
        ctrl_va: fx.Int64,
        ipc_me_va: fx.Int64,
        err_va: fx.Int64,
        epoch_va: fx.Int64,
        t_in_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        max_tiles_i32: fx.Int32,
        rank_i32: fx.Int32,
        situ_beta1: fx.Float32,
        situ_beta2: fx.Float32,
        clamp_limit: fx.Float32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _g1_kernel(
            xq_va,
            xs_va,
            w1_va,
            w1s_va,
            sorted_ids_va,
            sorted_eids_va,
            mgroup_tab_va,
            total_m_tiles_va,
            hq_va,
            hss_va,
            ctrl_va,
            ipc_me_va,
            err_va,
            epoch_va,
            t_in_i32,
            l_rows_i32,
            max_tiles_i32,
            rank_i32,
            situ_beta1,
            situ_beta2,
            clamp_limit,
        ).launch(grid=(grid_cus, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


def _compute_fused_lds_h_layout(
    g1_cfg: g1.Gemm1Config, g2_cfg: g2.Gemm2Config
) -> tuple[int, int, int, int]:
    """Return (total_lds_bytes, scratch_bytes, h_bytes, hss_bytes) for fused LDS-H."""
    g1_no_h = g1.Gemm1Config(
        model_dim=g1_cfg.model_dim,
        inter_dim_loc=g1_cfg.inter_dim_loc,
        num_experts_loc=g1_cfg.num_experts_loc,
        a_dtype=g1_cfg.a_dtype,
        w1_dtype=g1_cfg.w1_dtype,
        h_dtype=g1_cfg.h_dtype,
        act=g1_cfg.act,
        tile_mode=g1_cfg.tile_mode,
        mfma_shape=g1_cfg.mfma_shape,
        is_guinterleave=g1_cfg.is_guinterleave,
        keep_h_in_lds=False,
        hss_preshuffled=g1_cfg.hss_preshuffled,
    )
    g1_scratch = g1.compute_gemm1_lds_bytes(g1_no_h)
    g2_scratch = g2.compute_lds_bytes(g2_cfg, h_from_lds=True)
    scratch_bytes = ((max(g1_scratch, g2_scratch) + 255) // 256) * 256
    bm = g1.resolve_tile_params(g1_cfg)["bm_total"]
    h_row_bytes = (
        g1_cfg.inter_dim_loc if g1_cfg.h_dtype == "fp8" else g1_cfg.inter_dim_loc // 2
    )
    h_bytes = bm * h_row_bytes
    sn8_d = ((g1_cfg.inter_dim_loc // 32) + 7) // 8
    hss_bytes = ((bm + 31) // 32) * sn8_d * 256
    total_bytes = scratch_bytes + h_bytes + hss_bytes + 64
    return total_bytes, scratch_bytes, h_bytes, hss_bytes


def _compile_fused_g1_g2_lds_h_wrapper(
    g1_cfg: g1.Gemm1Config,
    g2_cfg: g2.Gemm2Config,
    *,
    use_disp_inbox: bool = False,
    disp_slot0_off: int = cl.FLAG_REGION_BYTES,
    disp_slot_bytes: int = 0,
    also_write_global_h: bool = False,
):
    """Single-launch fused GEMM1 -> LDS H -> GEMM2 kernel (optionally also storing global hq/hss)."""
    total_lds_bytes, scratch_bytes, h_bytes, hss_bytes = _compute_fused_lds_h_layout(
        g1_cfg, g2_cfg
    )
    lds_dwords = total_lds_bytes // 4
    bm_fused = g1.resolve_tile_params(g1_cfg)["bm_total"]
    xq_b = g1_cfg.model_dim if g1_cfg.a_dtype == "fp8" else g1_cfg.model_dim // 2
    kname = (
        f"gm_pipe_fused_g1g2_D{g1_cfg.model_dim}_I{g1_cfg.inter_dim_loc}"
        f"_E{g1_cfg.num_experts_loc}_bm{bm_fused}_{g1_cfg.a_dtype}{g1_cfg.w1_dtype}_{g1_cfg.h_dtype}"
        f"_{g1_cfg.act}_{g2_cfg.p_dtype}_di{int(use_disp_inbox)}_gs{int(g1_cfg.disp_group_sync)}"
        f"_gh{int(also_write_global_h)}"
    )

    @flyc.kernel(name=kname, known_block_size=[cl.BLOCK_THREADS, 1, 1])
    def _fused_kernel(
        ctx_ptrs_va: fx.Int64,
        xq_va: fx.Int64,
        xs_va: fx.Int64,
        w1_va: fx.Int64,
        w1s_va: fx.Int64,
        w2_va: fx.Int64,
        w2s_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        ctrl_va: fx.Int64,
        ipc_me_va: fx.Int64,
        epoch_va: fx.Int64,
        t_in_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        m_partial_rows_i32: fx.Int32,
        max_tiles_i32: fx.Int32,
        rank_i32: fx.Int32,
        use_route_i32: fx.Int32,
        use_s8_i32: fx.Int32,
        situ_beta1: fx.Float32,
        situ_beta2: fx.Float32,
        clamp_limit: fx.Float32,
    ):
        @fx.struct
        class SharedFused:
            buf: fx.Array[fx.Int32, lds_dwords]

        lds = (
            fx.SharedAllocator()
            .allocate(SharedFused)
            .buf.peek()
            .view(fx.make_layout(lds_dwords, 1))
        )
        lds_base = fx.Int32(fx.ptrtoint(fx.get_iter(lds)))
        h_lds_off = lds_base + fx.Int32(scratch_bytes)
        hss_lds_off = h_lds_off + fx.Int32(h_bytes)
        lds_claim_addr = lds_base + fx.Int32(total_lds_bytes - 64)

        def _cptr(idx: int) -> fx.Int64:
            return isa._uni_i64(isa.agent_ld_u64(ctx_ptrs_va + fx.Int64(idx * 8)))

        sorted_ids_va = _cptr(2)
        num_valid_ids_va = _cptr(4)
        err_va = _cptr(16)

        tid = fx.Int32(gpu.thread_id("x"))
        wave = tid.shrui(fx.Int32(6))
        lane = tid & fx.Int32(63)
        xcd = isa.hw_xcc_id()

        epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
        slot = epoch_i32 & fx.Int32(1)
        ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(cl.CTRL_WORDS_PER_SLOT * 4)

        if fx.const_expr(use_disp_inbox):
            disp_slot_va = (
                ipc_me_va
                + fx.Int64(disp_slot0_off)
                + fx.Int64(slot) * fx.Int64(disp_slot_bytes)
            )
            eff_xq_va = disp_slot_va
            eff_xs_va = disp_slot_va + fx.Int64(g1_cfg.world) * fx.Int64(
                l_rows_i32
            ) * fx.Int64(xq_b)
        else:
            eff_xq_va = xq_va
            eff_xs_va = xs_va

        n_valid_ids = isa._uni_i32(isa.agent_ld_u32(num_valid_ids_va))
        n_tiles = (n_valid_ids + fx.Int32(bm_fused - 1)) // fx.Int32(bm_fused)
        n_tiles = (n_tiles < max_tiles_i32).select(n_tiles, max_tiles_i32)
        tiles_per_xcd = (n_tiles + fx.Int32(7)).shrui(fx.Int32(3))

        def _claim_tile() -> fx.Int32:
            if (wave == fx.Int32(0)) & (lane == fx.Int32(0)):
                claimed = fx.Int32(-1)
                d = fx.Int32(0)
                while (d < fx.Int32(8)) & (claimed < fx.Int32(0)):
                    home = (xcd + d) & fx.Int32(7)
                    cur_va = ctrl_slot_va + fx.Int64(
                        (cl.CTRL_GEMM1_XCD_CUR_BASE + home * fx.Int32(32)) * 4
                    )
                    k = isa.agent_atomic_add_i32(cur_va, fx.Int32(1))
                    if k < tiles_per_xcd:
                        cand = home * tiles_per_xcd + k
                        if cand < n_tiles:
                            claimed = cand
                    d = d + fx.Int32(1)
                g2._lds_store_i32(lds_claim_addr, claimed)
            isa.s_barrier()
            return isa._uni_i32(g2._lds_load_i32(lds_claim_addr))

        seids_ptr = fx.inttoptr(
            fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4),
            sorted_eids_va,
        )
        s_tile = _claim_tile()
        while s_tile >= fx.Int32(0):
            eid = isa._uni_i32(fx.Int32(seids_ptr[s_tile]))
            if (eid >= fx.Int32(0)) & (eid < fx.Int32(g1_cfg.num_experts_loc)):
                if fx.const_expr(g1_cfg.disp_group_sync and g1_cfg.world > 1):
                    disp_grp = eid // fx.Int32(g1_cfg.experts_per_disp_group)
                    if wave == fx.Int32(0):
                        sdma.wait_ipc_flags_sys(
                            ipc_me_va,
                            cl.PH_DISP_DATA,
                            disp_grp,
                            rank_i32,
                            epoch_i32,
                            g1_cfg.world,
                            lane,
                            err_va,
                        )
                    isa.s_barrier()

                g1.emit_gemm1_single_tile_lds_8w(
                    lds_base,
                    h_lds_off,
                    hss_lds_off,
                    eff_xq_va,
                    eff_xs_va,
                    w1_va,
                    w1s_va,
                    sorted_ids_va,
                    sorted_eids_va,
                    s_tile,
                    t_in_i32,
                    situ_beta1,
                    situ_beta2,
                    clamp_limit,
                    cfg=g1_cfg,
                )
                isa.s_barrier()
                if fx.const_expr(also_write_global_h):
                    hq_g_va = _cptr(0)
                    hss_g_va = _cptr(1)
                    hq_rsrc_g = isa.buf_rsrc(
                        hq_g_va + fx.Int64(s_tile) * fx.Int64(h_bytes), h_bytes
                    )
                    hss_rsrc_g = isa.buf_rsrc(
                        hss_g_va + fx.Int64(s_tile) * fx.Int64(hss_bytes), hss_bytes
                    )
                    b_off = tid * fx.Int32(16)
                    while b_off < fx.Int32(h_bytes):
                        v4_h = g2._lds_load_v4i32(h_lds_off + b_off)
                        isa.wait_lgkmcnt(0)
                        isa.buf_store_v4i32(v4_h, hq_rsrc_g, b_off, 0, aux=isa.AUX_SC1)
                        b_off = b_off + fx.Int32(cl.BLOCK_THREADS * 16)
                    s_off = tid * fx.Int32(4)
                    if s_off < fx.Int32(hss_bytes):
                        v_s = g2._lds_load_i32(hss_lds_off + s_off)
                        isa.wait_lgkmcnt(0)
                        isa.buf_store_i32(v_s, hss_rsrc_g, s_off, 0, aux=isa.AUX_SC1)
                sorted_weights_va = _cptr(3)
                route_dst_row_va = (
                    _cptr(5) if use_route_i32 != fx.Int32(0) else fx.Int64(0)
                )
                p_out_va = _cptr(6)
                s8_out_va = _cptr(8) if use_s8_i32 != fx.Int32(0) else fx.Int64(0)
                g2.emit_gemm2_single_tile_lds_8w(
                    lds_base,
                    h_lds_off,
                    hss_lds_off,
                    w2_va,
                    w2s_va,
                    sorted_ids_va,
                    sorted_weights_va,
                    route_dst_row_va,
                    p_out_va,
                    s8_out_va,
                    s_tile,
                    eid,
                    m_partial_rows_i32,
                    t_in_i32,
                    cfg=g2_cfg,
                    col_off_i32=0,
                )
                isa.wait_vmcnt_barrier(0)
            s_tile = _claim_tile()
        if fx.const_expr(also_write_global_h):  # noqa: SIM102
            if tid == fx.Int32(0):
                win_rdy0_va = ctrl_slot_va + fx.Int64(cl.CTRL_WIN_READY_BASE * 4)
                isa.agent_atomic_add_i32(win_rdy0_va, fx.Int32(1))

    @flyc.jit
    def _launch(
        ctx_ptrs_va: fx.Int64,
        xq_va: fx.Int64,
        xs_va: fx.Int64,
        w1_va: fx.Int64,
        w1s_va: fx.Int64,
        w2_va: fx.Int64,
        w2s_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        ctrl_va: fx.Int64,
        ipc_me_va: fx.Int64,
        epoch_va: fx.Int64,
        t_in_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        m_partial_rows_i32: fx.Int32,
        max_tiles_i32: fx.Int32,
        rank_i32: fx.Int32,
        use_route_i32: fx.Int32,
        use_s8_i32: fx.Int32,
        situ_beta1: fx.Float32,
        situ_beta2: fx.Float32,
        clamp_limit: fx.Float32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _fused_kernel(
            ctx_ptrs_va,
            xq_va,
            xs_va,
            w1_va,
            w1s_va,
            w2_va,
            w2s_va,
            sorted_eids_va,
            ctrl_va,
            ipc_me_va,
            epoch_va,
            t_in_i32,
            l_rows_i32,
            m_partial_rows_i32,
            max_tiles_i32,
            rank_i32,
            use_route_i32,
            use_s8_i32,
            situ_beta1,
            situ_beta2,
            clamp_limit,
        ).launch(grid=(cl.NUM_CUS, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


def _compile_gemm2_win_wrapper(cfg: g2.Gemm2Config):
    lds_bytes = g2.compute_lds_bytes(cfg)
    lds_dwords = lds_bytes // 4
    mode = g2.resolve_gemm2_mode(cfg)
    kname = (
        f"gm_pipe_g2_{mode}_D{cfg.model_dim}_I{cfg.inter_dim_loc}_BD{cfg.bd_win}_"
        f"{cfg.h_dtype}{cfg.w2_dtype}_{cfg.p_dtype}_bm{cfg.bm_total}_cp{int(cfg.compact_partials)}"
    )

    @flyc.kernel(name=kname, known_block_size=[cl.BLOCK_THREADS, 1, 1])
    def _g2_kernel(
        hq_va: fx.Int64,
        hss_va: fx.Int64,
        w2_va: fx.Int64,
        w2s_va: fx.Int64,
        sorted_ids_va: fx.Int64,
        sorted_weights_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        exp_tile_offs_va: fx.Int64,
        active_exps_va: fx.Int64,
        num_active_exps_va: fx.Int64,
        g2_mgroup_tab_va: fx.Int64,
        total_g2_tiles_va: fx.Int64,
        route_dst_row_va: fx.Int64,
        p_out_va: fx.Int64,
        s8_out_va: fx.Int64,
        ctrl_va: fx.Int64,
        epoch_va: fx.Int64,
        win_idx: fx.Int32,
        col_off: fx.Int32,
        bd_win_i32: fx.Int32,
        m_partial_rows: fx.Int32,
        t_valid: fx.Int32,
    ):
        @fx.struct
        class SharedArena:
            buf: fx.Array[fx.Int32, lds_dwords]

        lds = (
            fx.SharedAllocator()
            .allocate(SharedArena)
            .buf.peek()
            .view(fx.make_layout(lds_dwords, 1))
        )
        lds_base = fx.Int32(fx.ptrtoint(fx.get_iter(lds)))
        epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
        slot = epoch_i32 & fx.Int32(1)
        ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(cl.CTRL_WORDS_PER_SLOT * 4)
        g2.emit_gemm2_win_8w_body(
            lds_base,
            hq_va,
            hss_va,
            w2_va,
            w2s_va,
            sorted_ids_va,
            sorted_weights_va,
            sorted_eids_va,
            exp_tile_offs_va,
            active_exps_va,
            num_active_exps_va,
            route_dst_row_va,
            p_out_va,
            s8_out_va,
            ctrl_slot_va,
            win_idx,
            col_off,
            m_partial_rows,
            t_valid,
            cfg=cfg,
            publish_win_ready=True,
            use_g2_mgroup_tab=True,
            g2_mgroup_tab_va=g2_mgroup_tab_va,
            total_g2_tiles_va=total_g2_tiles_va,
            bd_win_i32=bd_win_i32,
            h_aux=isa.AUX_NONE,
        )

    @flyc.jit
    def _launch(
        hq_va: fx.Int64,
        hss_va: fx.Int64,
        w2_va: fx.Int64,
        w2s_va: fx.Int64,
        sorted_ids_va: fx.Int64,
        sorted_weights_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        exp_tile_offs_va: fx.Int64,
        active_exps_va: fx.Int64,
        num_active_exps_va: fx.Int64,
        g2_mgroup_tab_va: fx.Int64,
        total_g2_tiles_va: fx.Int64,
        route_dst_row_va: fx.Int64,
        p_out_va: fx.Int64,
        s8_out_va: fx.Int64,
        ctrl_va: fx.Int64,
        epoch_va: fx.Int64,
        win_idx: fx.Int32,
        col_off: fx.Int32,
        bd_win_i32: fx.Int32,
        m_partial_rows: fx.Int32,
        t_valid: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _g2_kernel(
            hq_va,
            hss_va,
            w2_va,
            w2s_va,
            sorted_ids_va,
            sorted_weights_va,
            sorted_eids_va,
            exp_tile_offs_va,
            active_exps_va,
            num_active_exps_va,
            g2_mgroup_tab_va,
            total_g2_tiles_va,
            route_dst_row_va,
            p_out_va,
            s8_out_va,
            ctrl_va,
            epoch_va,
            win_idx,
            col_off,
            bd_win_i32,
            m_partial_rows,
            t_valid,
        ).launch(grid=(cl.NUM_CUS, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


def _compile_ksum_win_wrapper(
    cfg: ce.CombineEpiConfig,
    comb_slot0_off: int,
    comb_slot_bytes: int,
):
    lds_bytes = max(
        16,
        cl.WAVES_PER_WG * ce._INT4_LDS_STRIDE_PER_WAVE
        if cfg.wire_format == "int4"
        else 0,
    )
    lds_words = (lds_bytes + 3) // 4
    kname = (
        f"gm_pipe_ksum_D{cfg.model_dim}_B{cfg.bd_win}_W{cfg.world}_k{cfg.topk}_"
        f"{cfg.p_dtype}_{cfg.wire_format}_dense{int(cfg.dense_combine)}"
        f"_isp{int(cfg.input_sp)}_r{cfg.tp2_relays}"
    )

    @flyc.kernel(name=kname, known_block_size=[cl.BLOCK_THREADS, 1, 1])
    def _ksum_kernel(
        p_in_va: fx.Int64,
        s8_in_va: fx.Int64,
        tok_part_off_va: fx.Int64,
        disp_recv_order_va: fx.Int64,
        disp_peer_counts_va: fx.Int64,
        send_buf_va: fx.Int64,
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        handles_va: fx.Int64,
        ctrl_va: fx.Int64,
        err_va: fx.Int64,
        epoch_va: fx.Int64,
        relay_bounce_tab_va: fx.Int64,
        relay_poll_tab_va: fx.Int64,
        win_idx_i32: fx.Int32,
        col_off_i32: fx.Int32,
        bd_win_i32: fx.Int32,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        rank_i32: fx.Int32,
    ):
        @fx.struct
        class SharedBuf:
            buf: fx.Array[fx.Int32, lds_words]

        lds = (
            fx.SharedAllocator()
            .allocate(SharedBuf)
            .buf.peek()
            .view(fx.make_layout(lds_words, 1))
        )
        lds_base = fx.Int32(fx.ptrtoint(fx.get_iter(lds)))
        epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
        ce.emit_ksum_and_send_win_8w(
            lds_base,
            p_in_va,
            s8_in_va,
            tok_part_off_va,
            disp_recv_order_va,
            disp_peer_counts_va,
            send_buf_va,
            ipc_me_va,
            peer_ipc_tab_va,
            handles_va,
            ctrl_va,
            err_va,
            win_idx_i32,
            col_off_i32,
            t_global_i32,
            l_rows_i32,
            rank_i32,
            epoch_i32,
            cfg=cfg,
            comb_slot0_off=comb_slot0_off,
            comb_slot_bytes=comb_slot_bytes,
            valid_rows_per_rank_i32=valid_rows_per_rank_i32,
            relay_bounce_tab_va=relay_bounce_tab_va,
            relay_poll_tab_va=relay_poll_tab_va,
            bd_win_i32=bd_win_i32,
        )

    @flyc.jit
    def _launch(
        p_in_va: fx.Int64,
        s8_in_va: fx.Int64,
        tok_part_off_va: fx.Int64,
        disp_recv_order_va: fx.Int64,
        disp_peer_counts_va: fx.Int64,
        send_buf_va: fx.Int64,
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        handles_va: fx.Int64,
        ctrl_va: fx.Int64,
        err_va: fx.Int64,
        epoch_va: fx.Int64,
        relay_bounce_tab_va: fx.Int64,
        relay_poll_tab_va: fx.Int64,
        win_idx_i32: fx.Int32,
        col_off_i32: fx.Int32,
        bd_win_i32: fx.Int32,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        rank_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _ksum_kernel(
            p_in_va,
            s8_in_va,
            tok_part_off_va,
            disp_recv_order_va,
            disp_peer_counts_va,
            send_buf_va,
            ipc_me_va,
            peer_ipc_tab_va,
            handles_va,
            ctrl_va,
            err_va,
            epoch_va,
            relay_bounce_tab_va,
            relay_poll_tab_va,
            win_idx_i32,
            col_off_i32,
            bd_win_i32,
            t_global_i32,
            l_rows_i32,
            valid_rows_per_rank_i32,
            rank_i32,
        ).launch(
            grid=(cl.NUM_CUS * 2, 1, 1),
            block=(cl.BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return isa.fast_launcher(_launch)


def _compile_persistent_phase2_wrapper(
    gemm2_cfg: g2.Gemm2Config,
    comb_cfg: ce.CombineEpiConfig,
    comb_slot0_off: int,
    comb_slot_bytes: int,
    ag_slot0_off: int = 0,
    ag_slot_bytes: int = 0,
    *,
    k_gemm2: int = 28,
    fuse_w0_on_p1: bool = False,
    pipelined_owner_reduce: bool = False,
):
    """Single-launch persistent Phase-2: GEMM2 (producer WGs) || ksum+SDMA+owner-reduce (consumer WGs)."""
    lds_bytes = max(g2.compute_lds_bytes(gemm2_cfg), ce.combine_epi_lds_bytes(comb_cfg))
    lds_dwords = (lds_bytes + 3) // 4
    mode = g2.resolve_gemm2_mode(gemm2_cfg)
    kname = (
        f"gm_pipe_p2_{mode}_D{gemm2_cfg.model_dim}_I{gemm2_cfg.inter_dim_loc}"
        f"_BD{gemm2_cfg.bd_win}_W{comb_cfg.world}_{gemm2_cfg.h_dtype}{gemm2_cfg.w2_dtype}"
        f"_{gemm2_cfg.p_dtype}_{comb_cfg.wire_format}_bm{gemm2_cfg.bm_total}"
        f"_k{k_gemm2}_cp{int(gemm2_cfg.compact_partials)}_isp{int(comb_cfg.input_sp)}_r{comb_cfg.tp2_relays}"
        f"_fw0{int(fuse_w0_on_p1)}_por{int(pipelined_owner_reduce)}"
        f"_{comb_cfg.epi_mode}_{comb_cfg.out_dtype}_osp{int(comb_cfg.output_sp)}"
    )
    n_prod = k_gemm2 * cl.XCD_COUNT
    n_cons = (cl.CUS_PER_XCD - k_gemm2) * cl.XCD_COUNT

    @flyc.kernel(name=kname, known_block_size=[cl.BLOCK_THREADS, 1, 1])
    def _p2_kernel(
        ctx_ptrs_va: fx.Int64,
        w2_va: fx.Int64,
        w2s_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        exp_tile_offs_va: fx.Int64,
        active_exps_va: fx.Int64,
        num_active_exps_va: fx.Int64,
        ctrl_va: fx.Int64,
        ipc_me_va: fx.Int64,
        epoch_va: fx.Int64,
        out_va: fx.Int64,
        residual_va: fx.Int64,
        residual_out_va: fx.Int64,
        m_partial_rows_i32: fx.Int32,
        t_in_i32: fx.Int32,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        rank_i32: fx.Int32,
        use_route_i32: fx.Int32,
        use_s8_i32: fx.Int32,
    ):
        @fx.struct
        class SharedP2:
            buf: fx.Array[fx.Int32, lds_dwords]

        lds = (
            fx.SharedAllocator()
            .allocate(SharedP2)
            .buf.peek()
            .view(fx.make_layout(lds_dwords, 1))
        )
        lds_base = fx.Int32(fx.ptrtoint(fx.get_iter(lds)))
        tid = fx.Int32(gpu.thread_id("x"))
        wg_x = fx.Int32(gpu.block_id("x"))
        slot_in_xcd = wg_x // fx.Int32(cl.XCD_COUNT)
        epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
        slot = epoch_i32 & fx.Int32(1)
        ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(cl.CTRL_WORDS_PER_SLOT * 4)

        def _cptr(idx: int) -> fx.Int64:
            return isa._uni_i64(isa.agent_ld_u64(ctx_ptrs_va + fx.Int64(idx * 8)))

        p_out_0_va = _cptr(6)
        p_out_1_va = _cptr(7)
        s8_out_0_va = _cptr(8) if use_s8_i32 != fx.Int32(0) else fx.Int64(0)
        s8_out_1_va = _cptr(9) if use_s8_i32 != fx.Int32(0) else fx.Int64(0)

        tok_part_off_va = _cptr(10) if use_route_i32 != fx.Int32(0) else fx.Int64(0)
        disp_recv_order_va = _cptr(11)
        disp_peer_counts_va = _cptr(12)
        send_buf_va = _cptr(13)
        peer_ipc_tab_va = _cptr(14)
        handles_va = _cptr(15)
        err_va = _cptr(16)
        relay_bounce_tab_va = _cptr(17)
        relay_poll_tab_va = _cptr(18)
        l_rows_u = l_rows_i32 // fx.Int32(comb_cfg.wire_unit_rows)
        win_widths = (
            comb_cfg.windows
            if comb_cfg.windows is not None
            else (comb_cfg.bd_win,) * comb_cfg.n_win
        )

        def _win_col_off_and_bd(w_idx: fx.Int32) -> tuple[fx.Int32, fx.Int32]:
            if fx.const_expr(len(set(win_widths)) == 1):
                return w_idx * fx.Int32(win_widths[0]), fx.Int32(win_widths[0])
            col_off = fx.Int32(0)
            bd_w = fx.Int32(win_widths[0])
            cur_off = 0
            for wi, w_val in enumerate(win_widths):
                is_w = w_idx == fx.Int32(wi)
                col_off = is_w.select(fx.Int32(cur_off), col_off)
                bd_w = is_w.select(fx.Int32(w_val), bd_w)
                cur_off += w_val
            return col_off, bd_w

        if slot_in_xcd < fx.Int32(k_gemm2):
            g2.emit_gemm2_persistent_wins_8w(
                lds_base,
                _cptr(0),
                _cptr(1),
                w2_va,
                w2s_va,
                _cptr(2),
                _cptr(3),
                sorted_eids_va,
                exp_tile_offs_va,
                active_exps_va,
                num_active_exps_va,
                _cptr(5) if use_route_i32 != fx.Int32(0) else fx.Int64(0),
                p_out_0_va,
                p_out_1_va,
                s8_out_0_va,
                s8_out_1_va,
                ctrl_slot_va,
                fx.Int32(comb_cfg.n_win),
                m_partial_rows_i32,
                t_in_i32,
                fx.Int32(k_gemm2),
                cfg=gemm2_cfg,
                use_g2_mgroup_tab=True,
                g2_mgroup_tab_va=_cptr(19),
                total_g2_tiles_va=_cptr(20),
                win_widths=win_widths,
                start_win=1 if fuse_w0_on_p1 else 0,
                h_aux=isa.AUX_NONE,
            )
            # Final-window producer drain: all 256 WGs participate in ksum+SDMA on w = n_win - 1
            w_fin = fx.Int32(comb_cfg.n_win - 1)
            need_rdy_fin = fx.Int32(cl.NUM_CUS if comb_cfg.n_win == 1 else n_prod)
            if tid == fx.Int32(0):
                win_rdy_fin_va = ctrl_slot_va + fx.Int64(
                    (cl.CTRL_WIN_READY_BASE + comb_cfg.n_win - 1) * 4
                )
                while isa.agent_ld_u32(win_rdy_fin_va) < need_rdy_fin:
                    rocdl.s_sleep(1)
            isa.s_barrier()
            is_even_fin = (w_fin & fx.Int32(1)) == fx.Int32(0)
            p_win_fin_va = is_even_fin.select(p_out_0_va, p_out_1_va)
            s8_win_fin_va = is_even_fin.select(s8_out_0_va, s8_out_1_va)
            col_off_fin, bd_fin = _win_col_off_and_bd(w_fin)
            send_buf_fin_va = send_buf_va + fx.Int64(w_fin) * fx.Int64(
                comb_cfg.world
            ) * fx.Int64(l_rows_u) * fx.Int64(comb_cfg.rect_x)
            ce.emit_ksum_and_send_win_8w(
                lds_base,
                p_win_fin_va,
                s8_win_fin_va,
                tok_part_off_va,
                disp_recv_order_va,
                disp_peer_counts_va,
                send_buf_fin_va,
                ipc_me_va,
                peer_ipc_tab_va,
                handles_va,
                ctrl_va,
                err_va,
                w_fin,
                col_off_fin,
                t_global_i32,
                l_rows_i32,
                rank_i32,
                epoch_i32,
                cfg=comb_cfg,
                comb_slot0_off=comb_slot0_off,
                comb_slot_bytes=comb_slot_bytes,
                valid_rows_per_rank_i32=valid_rows_per_rank_i32,
                relay_bounce_tab_va=relay_bounce_tab_va,
                relay_poll_tab_va=relay_poll_tab_va,
                bd_win_i32=bd_fin,
                active_wg_id_i32=wg_x,
                active_num_wgs_i32=fx.Int32(cl.NUM_CUS),
            )
            isa.wait_vmcnt_barrier(0)
        else:
            if fx.const_expr(not fuse_w0_on_p1):
                # Window-0 consumer work-stealing: all 256 CUs participate in GEMM2(w=0)
                g2.emit_gemm2_win_8w_body(
                    lds_base,
                    _cptr(0),
                    _cptr(1),
                    w2_va,
                    w2s_va,
                    _cptr(2),
                    _cptr(3),
                    sorted_eids_va,
                    exp_tile_offs_va,
                    active_exps_va,
                    num_active_exps_va,
                    _cptr(5) if use_route_i32 != fx.Int32(0) else fx.Int64(0),
                    p_out_0_va,
                    s8_out_0_va,
                    ctrl_slot_va,
                    fx.Int32(0),
                    fx.Int32(0),
                    m_partial_rows_i32,
                    t_in_i32,
                    cfg=gemm2_cfg,
                    publish_win_ready=True,
                    use_g2_mgroup_tab=True,
                    g2_mgroup_tab_va=_cptr(19),
                    total_g2_tiles_va=_cptr(20),
                    bd_win_i32=fx.Int32(win_widths[0]),
                    active_wgs_per_xcd=fx.Int32(cl.CUS_PER_XCD),
                )
            w = fx.Int32(0)
            while w < fx.Int32(comb_cfg.n_win):
                need_rdy = (w == fx.Int32(0)).select(
                    fx.Int32(cl.NUM_CUS), fx.Int32(n_prod)
                )
                if tid == fx.Int32(0):
                    win_rdy_va = ctrl_slot_va + fx.Int64(
                        (cl.CTRL_WIN_READY_BASE + w) * 4
                    )
                    while isa.agent_ld_u32(win_rdy_va) < need_rdy:
                        rocdl.s_sleep(1)
                isa.s_barrier()
                is_even = (w & fx.Int32(1)) == fx.Int32(0)
                p_win_va = is_even.select(p_out_0_va, p_out_1_va)
                s8_win_va = is_even.select(s8_out_0_va, s8_out_1_va)
                col_off_w, bd_w = _win_col_off_and_bd(w)
                send_buf_w_va = send_buf_va + fx.Int64(w) * fx.Int64(
                    comb_cfg.world
                ) * fx.Int64(l_rows_u) * fx.Int64(comb_cfg.rect_x)
                is_fin = w == fx.Int32(comb_cfg.n_win - 1)
                cons_wg = (slot_in_xcd - fx.Int32(k_gemm2)) * fx.Int32(
                    cl.XCD_COUNT
                ) + (wg_x & fx.Int32(7))
                ce.emit_ksum_and_send_win_8w(
                    lds_base,
                    p_win_va,
                    s8_win_va,
                    tok_part_off_va,
                    disp_recv_order_va,
                    disp_peer_counts_va,
                    send_buf_w_va,
                    ipc_me_va,
                    peer_ipc_tab_va,
                    handles_va,
                    ctrl_va,
                    err_va,
                    w,
                    col_off_w,
                    t_global_i32,
                    l_rows_i32,
                    rank_i32,
                    epoch_i32,
                    cfg=comb_cfg,
                    comb_slot0_off=comb_slot0_off,
                    comb_slot_bytes=comb_slot_bytes,
                    valid_rows_per_rank_i32=valid_rows_per_rank_i32,
                    relay_bounce_tab_va=relay_bounce_tab_va,
                    relay_poll_tab_va=relay_poll_tab_va,
                    bd_win_i32=bd_w,
                    active_wg_id_i32=is_fin.select(wg_x, cons_wg),
                    active_num_wgs_i32=is_fin.select(
                        fx.Int32(cl.NUM_CUS), fx.Int32(n_cons)
                    ),
                )
                isa.wait_vmcnt_barrier(0)
                if tid == fx.Int32(0):
                    enc_done_va = ctrl_slot_va + fx.Int64(
                        (cl.CTRL_ENC_DONE_BASE + w) * 4
                    )
                    prev = isa.agent_atomic_add_i32(enc_done_va, fx.Int32(1))
                    if (prev + fx.Int32(1)) == fx.Int32(n_cons):
                        cred_slot = w & fx.Int32(1)
                        cred_va = ctrl_slot_va + fx.Int64(
                            (cl.CTRL_SLOT_CREDITS_BASE + cred_slot * fx.Int32(32)) * 4
                        )
                        isa.agent_atomic_add_i32(cred_va, fx.Int32(1))

                if fx.const_expr(pipelined_owner_reduce):
                    if w >= fx.Int32(1):
                        w_prev = w - fx.Int32(1)
                        wave_in_wg = tid // fx.Int32(64)
                        lane = tid % fx.Int32(64)
                        if wave_in_wg == fx.Int32(0):
                            sdma.wait_ipc_flags_sys(
                                ipc_me_va,
                                cl.PH_COMB_1HOP,
                                w_prev,
                                rank_i32,
                                epoch_i32,
                                comb_cfg.world,
                                lane,
                                err_va,
                            )
                        isa.s_barrier()
                        col_off_prev, bd_prev = _win_col_off_and_bd(w_prev)
                        comb_inbox_slot_va = (
                            ipc_me_va
                            + fx.Int64(comb_slot0_off)
                            + fx.Int64(slot) * fx.Int64(comb_slot_bytes)
                        )
                        eff_valid_per_rank = (
                            (valid_rows_per_rank_i32 >= fx.Int32(0)).select(
                                valid_rows_per_rank_i32, l_rows_i32
                            )
                            if comb_cfg.input_sp
                            else l_rows_i32
                        )
                        self_out_row_start = (
                            rank_i32 * eff_valid_per_rank
                            if comb_cfg.input_sp
                            else rank_i32 * l_rows_i32
                        )
                        owner_out_va = (
                            out_va
                            if comb_cfg.output_sp
                            else out_va
                            + fx.Int64(self_out_row_start)
                            * fx.Int64(comb_cfg.out_row_bytes)
                        )
                        owner_residual_va = (
                            residual_va
                            if comb_cfg.input_sp
                            else residual_va
                            + fx.Int64(self_out_row_start)
                            * fx.Int64(comb_cfg.model_dim * 2)
                        )
                        owner_residual_out_va = (
                            residual_out_va
                            if comb_cfg.output_sp
                            else residual_out_va
                            + fx.Int64(self_out_row_start)
                            * fx.Int64(comb_cfg.model_dim * 2)
                        )
                        need_ag_p2 = (comb_cfg.world > 1) and (not comb_cfg.output_sp)
                        ag_inbox_slot_va = (
                            ipc_me_va
                            + fx.Int64(ag_slot0_off)
                            + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
                        )
                        ag_self_va = ag_inbox_slot_va + fx.Int64(rank_i32) * fx.Int64(
                            l_rows_i32
                        ) * fx.Int64(comb_cfg.out_row_bytes)
                        scale_row_bytes_p2 = (
                            comb_cfg.model_dim // 32
                            if comb_cfg.out_dtype in ("fp8", "fp4")
                            else 0
                        )
                        ag_res_base_off_p2 = fx.Int64(comb_cfg.world) * fx.Int64(
                            l_rows_i32
                        ) * fx.Int64(comb_cfg.out_row_bytes + scale_row_bytes_p2)
                        ag_self_res_va = (
                            ag_inbox_slot_va
                            + ag_res_base_off_p2
                            + fx.Int64(rank_i32)
                            * fx.Int64(l_rows_i32)
                            * fx.Int64(comb_cfg.model_dim * 2)
                        )
                        red_claim_va = ctrl_slot_va + (
                            fx.Int64(cl.CTRL_RED_CLAIM_BASE)
                            + w_prev * fx.Int64(32)
                        ) * fx.Int64(4)
                        ce.emit_owner_reduce_win_8w(
                            comb_inbox_slot_va,
                            _cptr(21),
                            _cptr(22),
                            owner_out_va,
                            ag_self_va,
                            owner_residual_va,
                            owner_residual_out_va,
                            ag_self_res_va,
                            red_claim_va,
                            w_prev,
                            col_off_prev,
                            bd_prev,
                            l_rows_i32,
                            valid_owner_rows_i32,
                            cfg=comb_cfg,
                        )
                        if fx.const_expr(
                            need_ag_p2
                            and (comb_cfg.epi_mode == "raw_bf16")
                            and (comb_cfg.out_dtype == "bf16")
                        ):
                            red_done_va = ctrl_slot_va + fx.Int64(
                                (cl.CTRL_RED_DONE_BASE + w_prev) * 4
                            )
                            red_prev = ce._wave_atomic_add_i32(
                                red_done_va, fx.Int32(1), lane
                            )
                            if (red_prev + fx.Int32(1)) == fx.Int32(n_cons * 8):
                                if lane == fx.Int32(0):
                                    epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
                                    row_pitch_b = fx.Int32(comb_cfg.model_dim * 2)
                                    win_col_b = col_off_prev * fx.Int32(2)
                                    win_w_b = bd_prev * fx.Int32(2)
                                    src_sub_va = ag_self_va + fx.Int64(win_col_b)
                                    for p in fx.range_constexpr(comb_cfg.world):
                                        p_i32 = fx.Int32(p)
                                        if p_i32 != rank_i32:
                                            p_ipc_va = isa.agent_ld_u64(
                                                peer_ipc_tab_va
                                                + fx.Int64(p_i32) * fx.Int64(8)
                                            )
                                            p_slot_va = (
                                                p_ipc_va
                                                + fx.Int64(ag_slot0_off)
                                                + fx.Int64(slot)
                                                * fx.Int64(ag_slot_bytes)
                                            )
                                            p_dst_va = (
                                                p_slot_va
                                                + fx.Int64(rank_i32)
                                                * fx.Int64(l_rows_i32)
                                                * fx.Int64(comb_cfg.out_row_bytes)
                                                + fx.Int64(win_col_b)
                                            )
                                            p_flag_va = (
                                                p_ipc_va
                                                + (
                                                    fx.Int64(cl.PH_COMB_AG)
                                                    * fx.Int64(cl.MAX_IPC_SUB_IDX)
                                                    + fx.Int64(w_prev)
                                                )
                                                * fx.Int64(cl.MAX_WORLD_RANKS * 8)
                                                + fx.Int64(rank_i32) * fx.Int64(8)
                                            )
                                            if valid_owner_rows_i32 > fx.Int32(0):
                                                sdma.sdma_put_2d_subwin(
                                                    handles_va,
                                                    p_i32,
                                                    src_sub_va,
                                                    row_pitch_b,
                                                    p_dst_va,
                                                    row_pitch_b,
                                                    win_w_b,
                                                    valid_owner_rows_i32,
                                                    p_flag_va,
                                                    epoch_u64,
                                                )
                                            else:
                                                isa.sys_st_u64(p_flag_va, epoch_u64)
                                                isa.wait_vmcnt(0)
                w = w + fx.Int32(1)

    @flyc.jit
    def _launch(
        ctx_ptrs_va: fx.Int64,
        w2_va: fx.Int64,
        w2s_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        exp_tile_offs_va: fx.Int64,
        active_exps_va: fx.Int64,
        num_active_exps_va: fx.Int64,
        ctrl_va: fx.Int64,
        ipc_me_va: fx.Int64,
        epoch_va: fx.Int64,
        out_va: fx.Int64,
        residual_va: fx.Int64,
        residual_out_va: fx.Int64,
        m_partial_rows_i32: fx.Int32,
        t_in_i32: fx.Int32,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        rank_i32: fx.Int32,
        use_route_i32: fx.Int32,
        use_s8_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _p2_kernel(
            ctx_ptrs_va,
            w2_va,
            w2s_va,
            sorted_eids_va,
            exp_tile_offs_va,
            active_exps_va,
            num_active_exps_va,
            ctrl_va,
            ipc_me_va,
            epoch_va,
            out_va,
            residual_va,
            residual_out_va,
            m_partial_rows_i32,
            t_in_i32,
            t_global_i32,
            l_rows_i32,
            valid_owner_rows_i32,
            valid_rows_per_rank_i32,
            rank_i32,
            use_route_i32,
            use_s8_i32,
        ).launch(grid=(cl.NUM_CUS, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


def _fence_release_l2() -> None:
    """Flush L2 dirty lines to coherent memory and wait for completion (gfx950)."""
    _llvm.inline_asm(
        None,
        [],
        "buffer_wbl2 sc0 sc1\ns_waitcnt vmcnt(0)",
        "",
        has_side_effects=True,
    )


def _fence_acquire_l1_l2() -> None:
    """Invalidate L1v and L2 caches so subsequent loads see cross-XCD writes (gfx950)."""
    _llvm.inline_asm(
        None,
        [],
        "buffer_inv sc0 sc1",
        "",
        has_side_effects=True,
    )


@flyc.jit
def _grid_barrier_256(
    ctrl_slot_va: fx.Int64,
    tid: fx.Int32,
    *,
    word_offset: int,
    flush_l2: bool = False,
) -> None:
    """256-WG device-scope barrier (with optional per-CU L2 writeback + L2/L1v invalidate)."""
    isa.wait_vmcnt_barrier(0)
    if tid == fx.Int32(0):
        if fx.const_expr(flush_l2):
            _fence_release_l2()
        bar_va = ctrl_slot_va + fx.Int64(word_offset * 4)
        isa.agent_atomic_add_i32(bar_va, fx.Int32(1))
        while isa.agent_ld_u32(bar_va) < fx.Int32(cl.NUM_CUS):
            rocdl.s_sleep(1)
        if fx.const_expr(flush_l2):
            _fence_acquire_l1_l2()
    isa.s_barrier()
    if fx.const_expr(flush_l2):
        _llvm.inline_asm(None, [], "buffer_inv", "", has_side_effects=True)


@flyc.jit
def _emit_clear_next_ctrl_and_inc_epoch(
    ctrl_va: fx.Int64,
    ctrl_slot_va: fx.Int64,
    epoch_va: fx.Int64,
    epoch_i32: fx.Int32,
    peer_ipc_tab_va: fx.Int64,
    rank_i32: fx.Int32,
    tid: fx.Int32,
    wg_x: fx.Int32,
    grid_x: fx.Int32,
    *,
    world: int,
    output_sp: bool,
    done_word_offset: int,
) -> None:
    """Clear next epoch's ctrl slot across grid and increment *epoch_va on last arriving WG."""
    next_slot = (epoch_i32 + fx.Int32(1)) & fx.Int32(1)
    next_ctrl_va = ctrl_va + fx.Int64(next_slot) * fx.Int64(
        cl.CTRL_WORDS_PER_SLOT * 4
    )
    clear_vecs = cl.CTRL_FULL_CLEAR_WORDS // 4
    next_ctrl_rsrc = isa.buf_rsrc(next_ctrl_va, cl.CTRL_FULL_CLEAR_WORDS * 4)
    z4 = fx.full(4, 0, fx.Int32)
    g_tid = wg_x * fx.Int32(cl.BLOCK_THREADS) + tid
    g_stride = grid_x * fx.Int32(cl.BLOCK_THREADS)
    idx = g_tid
    while idx < fx.Int32(clear_vecs):
        isa.buf_store_v4i32(z4, next_ctrl_rsrc, idx * fx.Int32(16), 0, aux=isa.AUX_SC1)
        idx = idx + g_stride
    isa.wait_vmcnt(0)
    if tid == fx.Int32(0):
        wg_done = isa.agent_atomic_add_i32(
            ctrl_slot_va + fx.Int64(done_word_offset * 4), fx.Int32(1)
        )
        if (wg_done + fx.Int32(1)) == grid_x:
            if fx.const_expr(output_sp and world > 1):
                epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
                flag_off = fx.Int64(
                    cl.flag_byte_offset(cl.PH_DISP_CNT, 1, 0)
                ) + fx.Int64(rank_i32) * fx.Int64(8)
                for p in fx.range_constexpr(world):
                    if fx.Int32(p) != rank_i32:
                        p_ipc_va = isa.agent_ld_u64(
                            peer_ipc_tab_va + fx.Int64(p) * fx.Int64(8)
                        )
                        isa.sys_st_u64(p_ipc_va + flag_off, epoch_u64)
            isa.agent_st_u32(epoch_va, epoch_i32 + fx.Int32(1))
            isa.wait_vmcnt(0)


@flyc.jit
def _emit_band_pipelined_final_win_and_ag(
    lds_base: fx.Int32,
    p_win_fin_va: fx.Int64,
    s8_win_fin_va: fx.Int64,
    tok_part_off_va: fx.Int64,
    disp_recv_order_va: fx.Int64,
    disp_peer_counts_va: fx.Int64,
    send_buf_fin_va: fx.Int64,
    ipc_me_va: fx.Int64,
    peer_ipc_tab_va: fx.Int64,
    handles_va: fx.Int64,
    disp_send_idx_va: fx.Int64,
    disp_send_cnts_va: fx.Int64,
    residual_va: fx.Int64,
    residual_out_va: fx.Int64,
    norm_weight_va: fx.Int64,
    out_va: fx.Int64,
    out_scale_va: fx.Int64,
    u_owner_va: fx.Int64,
    owner_sq_va: fx.Int64,
    ctrl_va: fx.Int64,
    err_va: fx.Int64,
    epoch_va: fx.Int64,
    relay_bounce_tab_va: fx.Int64,
    relay_poll_tab_va: fx.Int64,
    w_fin: fx.Int32,
    col_off_fin: fx.Int32,
    bd_fin: fx.Int32,
    t_global_i32: fx.Int32,
    l_rows_i32: fx.Int32,
    valid_owner_rows_i32: fx.Int32,
    valid_rows_per_rank_i32: fx.Int32,
    rank_i32: fx.Int32,
    epoch_i32: fx.Int32,
    eps_f32: fx.Float32,
    *,
    cfg: ce.CombineEpiConfig,
    comb_slot0_off: int,
    comb_slot_bytes: int,
    ag_slot0_off: int,
    ag_slot_bytes: int,
) -> None:
    """Final-window token-band pipelined ksum/RS -> RMSNorm -> 2nd-hop Output-AG -> peer unpack."""
    tid = fx.Int32(gpu.thread_id("x"))
    wg_x = fx.Int32(gpu.block_id("x"))
    grid_x = fx.Int32(gpu.grid_dim.x)
    wave_in_wg = tid // fx.Int32(64)
    lane = tid % fx.Int32(64)
    slot = epoch_i32 & fx.Int32(1)
    ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(cl.CTRL_WORDS_PER_SLOT * 4)

    ksum_lds_aligned = ((cl.WAVES_PER_WG * ce._INT4_LDS_STRIDE_PER_WAVE + 15) // 16) * 16
    lds_wt_base = lds_base + fx.Int32(ksum_lds_aligned)

    if fx.const_expr(cfg.epi_mode != "raw_bf16"):
        wt_bytes = cfg.model_dim * 2
        wt_rsrc = isa.buf_rsrc(norm_weight_va, wt_bytes)
        step_bytes = cl.BLOCK_THREADS * 16
        wt_loads = []
        for off_base in fx.range_constexpr(0, wt_bytes, step_bytes):
            byte_off = fx.Int32(off_base) + tid * fx.Int32(16)
            wt_voff = (byte_off < fx.Int32(wt_bytes)).select(
                byte_off, fx.Int32(cl.DROP_OFF)
            )
            wt_loads.append(
                (byte_off, isa.buf_load_v4i32(wt_rsrc, wt_voff, 0, aux=isa.AUX_NONE))
            )
        isa.wait_vmcnt(0)
        for byte_off, v4_wt in wt_loads:
            if byte_off < fx.Int32(wt_bytes):
                ce._lds_store_v4i32(lds_wt_base + byte_off, v4_wt)
        isa.s_barrier()

    band_rows = (
        ((l_rows_i32 + fx.Int32(3)) // fx.Int32(4) + fx.Int32(31)) // fx.Int32(32)
    ) * fx.Int32(32)
    scale_row_bytes = cfg.model_dim // 32 if cfg.out_dtype in ("fp8", "fp4") else 0
    n_chunks = cfg.model_dim // 512
    ag_d_pitch = n_chunks * cl.INT4_BLOCK_BYTES
    l_rows_u = (l_rows_i32 + fx.Int32(3)) // fx.Int32(4)
    ag_row_bytes_eff = ag_d_pitch if cfg.compress_ag_int4 else cfg.out_row_bytes
    ag_rows_eff = l_rows_u if cfg.compress_ag_int4 else l_rows_i32

    ag_inbox_slot_va = (
        ipc_me_va
        + fx.Int64(ag_slot0_off)
        + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
    )
    ag_self_va = ag_inbox_slot_va + fx.Int64(rank_i32) * fx.Int64(
        ag_rows_eff
    ) * fx.Int64(ag_row_bytes_eff)
    ag_scale_base_off = (
        fx.Int64(cfg.world) * fx.Int64(l_rows_i32) * fx.Int64(cfg.out_row_bytes)
    )
    ag_self_scale_va = (
        ag_inbox_slot_va
        + ag_scale_base_off
        + fx.Int64(rank_i32) * fx.Int64(l_rows_i32) * fx.Int64(scale_row_bytes)
    )
    ag_res_base_off = ag_scale_base_off + fx.Int64(cfg.world) * fx.Int64(
        l_rows_i32
    ) * fx.Int64(scale_row_bytes)
    ag_self_res_va = (
        ag_inbox_slot_va
        + ag_res_base_off
        + fx.Int64(rank_i32) * fx.Int64(l_rows_i32) * fx.Int64(cfg.model_dim * 2)
    )

    def _emit_ag_send_band(b_idx_i32: fx.Int32) -> None:
        b_start_o = ce._i32_min(b_idx_i32 * band_rows, valid_owner_rows_i32)
        b_end_o = ce._i32_min(
            (b_idx_i32 + fx.Int32(1)) * band_rows, valid_owner_rows_i32
        )
        b_rows_o = b_end_o - b_start_o
        isa.wait_vmcnt_barrier(0)
        if tid == fx.Int32(0):
            wg_done_b = isa.agent_atomic_add_i32(
                ctrl_slot_va
                + (fx.Int64(cl.CTRL_AG_BAND_DONE_BASE) + fx.Int64(b_idx_i32))
                * fx.Int64(4),
                fx.Int32(1),
            )
            if (wg_done_b + fx.Int32(1)) == grid_x:
                epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
                for p in fx.range_constexpr(cfg.world):
                    p_i32 = fx.Int32(p)
                    if p_i32 != rank_i32:
                        p_ipc_va = isa.agent_ld_u64(
                            peer_ipc_tab_va + fx.Int64(p_i32) * fx.Int64(8)
                        )
                        p_slot_va = (
                            p_ipc_va
                            + fx.Int64(ag_slot0_off)
                            + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
                        )
                        p_dst_va = p_slot_va + fx.Int64(rank_i32) * fx.Int64(
                            ag_rows_eff
                        ) * fx.Int64(ag_row_bytes_eff)
                        p_flag_va = (
                            p_ipc_va
                            + (
                                fx.Int64(cl.PH_COMB_AG)
                                * fx.Int64(cl.MAX_IPC_SUB_IDX)
                                + fx.Int64(b_idx_i32)
                            )
                            * fx.Int64(cl.MAX_WORLD_RANKS * 8)
                            + fx.Int64(rank_i32) * fx.Int64(8)
                        )
                        if b_rows_o > fx.Int32(0):
                            if fx.const_expr(cfg.compress_ag_int4):
                                b_start_u_o = b_start_o // fx.Int32(4)
                                b_rows_u_o = (b_rows_o + fx.Int32(3)) // fx.Int32(4)
                                src_b_va = ag_self_va + fx.Int64(
                                    b_start_u_o
                                ) * fx.Int64(ag_d_pitch)
                                dst_b_va = p_dst_va + fx.Int64(
                                    b_start_u_o
                                ) * fx.Int64(ag_d_pitch)
                                b_out_bytes = b_rows_u_o * fx.Int32(ag_d_pitch)
                            else:
                                src_b_va = ag_self_va + fx.Int64(b_start_o) * fx.Int64(
                                    cfg.out_row_bytes
                                )
                                dst_b_va = p_dst_va + fx.Int64(b_start_o) * fx.Int64(
                                    cfg.out_row_bytes
                                )
                                b_out_bytes = b_rows_o * fx.Int32(cfg.out_row_bytes)
                            if fx.const_expr(
                                scale_row_bytes > 0 or cfg.epi_mode == "add_rmsnorm"
                            ):
                                copies: list[tuple[fx.Int64, fx.Int64, fx.Int32]] = [
                                    (src_b_va, dst_b_va, b_out_bytes),
                                ]
                                if fx.const_expr(scale_row_bytes > 0):
                                    src_sc_b = ag_self_scale_va + fx.Int64(
                                        b_start_o
                                    ) * fx.Int64(scale_row_bytes)
                                    dst_sc_b = (
                                        p_slot_va
                                        + ag_scale_base_off
                                        + fx.Int64(rank_i32)
                                        * fx.Int64(l_rows_i32)
                                        * fx.Int64(scale_row_bytes)
                                        + fx.Int64(b_start_o)
                                        * fx.Int64(scale_row_bytes)
                                    )
                                    copies.append(
                                        (
                                            src_sc_b,
                                            dst_sc_b,
                                            b_rows_o * fx.Int32(scale_row_bytes),
                                        )
                                    )
                                if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
                                    src_rs_b = ag_self_res_va + fx.Int64(
                                        b_start_o
                                    ) * fx.Int64(cfg.model_dim * 2)
                                    dst_rs_b = (
                                        p_slot_va
                                        + ag_res_base_off
                                        + fx.Int64(rank_i32)
                                        * fx.Int64(l_rows_i32)
                                        * fx.Int64(cfg.model_dim * 2)
                                        + fx.Int64(b_start_o)
                                        * fx.Int64(cfg.model_dim * 2)
                                    )
                                    copies.append(
                                        (
                                            src_rs_b,
                                            dst_rs_b,
                                            b_rows_o * fx.Int32(cfg.model_dim * 2),
                                        )
                                    )
                                sdma.sdma_put_batched_1d(
                                    handles_va,
                                    p_i32,
                                    copies,
                                    p_flag_va,
                                    epoch_u64,
                                )
                            else:
                                cond_va = ipc_me_va + (
                                    fx.Int64(cl.IPC_COND_FLAGS_BASE)
                                    + (
                                        (
                                            fx.Int64(slot) * fx.Int64(8)
                                            + fx.Int64(p_i32)
                                        )
                                        * fx.Int64(cl.MAX_IPC_SUB_IDX)
                                        + fx.Int64(24)
                                        + fx.Int64(b_idx_i32)
                                    )
                                    * fx.Int64(4)
                                )
                                sdma.sdma_put_1d(
                                    handles_va,
                                    p_i32,
                                    src_b_va,
                                    dst_b_va,
                                    b_out_bytes,
                                    p_flag_va,
                                    epoch_u64,
                                    cond_flag_va=cond_va,
                                )
                        else:
                            isa.sys_st_u64(p_flag_va, epoch_u64)
                            isa.wait_vmcnt(0)

    def _emit_epi_band(b_idx_i32: fx.Int32) -> None:
        if wave_in_wg == fx.Int32(0):
            sdma.wait_ipc_flags_sys(
                ipc_me_va,
                cl.PH_COMB_1HOP,
                fx.Int32(cl.PH_COMB_1HOP_BAND_BASE) + b_idx_i32,
                rank_i32,
                epoch_i32,
                cfg.world,
                lane,
                err_va,
            )
            self_ksum_va = ctrl_slot_va + (
                fx.Int64(cl.CTRL_AG_BAND_DONE_BASE + 4) + fx.Int64(b_idx_i32)
            ) * fx.Int64(4)
            while isa.agent_ld_u32(self_ksum_va) < grid_x:
                rocdl.s_sleep(1)
        isa.s_barrier()
        b_start_o = ce._i32_min(b_idx_i32 * band_rows, valid_owner_rows_i32)
        b_end_o = ce._i32_min(
            (b_idx_i32 + fx.Int32(1)) * band_rows, valid_owner_rows_i32
        )
        ce.emit_combine_and_epilogue_8w(
            lds_base,
            ipc_me_va,
            peer_ipc_tab_va,
            handles_va,
            disp_send_idx_va,
            disp_send_cnts_va,
            residual_va,
            residual_out_va,
            norm_weight_va,
            out_va,
            out_scale_va,
            ctrl_va,
            err_va,
            t_global_i32,
            l_rows_i32,
            valid_owner_rows_i32,
            rank_i32,
            epoch_i32,
            eps_f32,
            cfg=cfg,
            comb_slot0_off=comb_slot0_off,
            comb_slot_bytes=comb_slot_bytes,
            ag_slot0_off=ag_slot0_off,
            ag_slot_bytes=ag_slot_bytes,
            valid_rows_per_rank_i32=valid_rows_per_rank_i32,
            pipelined_owner_reduce=True,
            u_owner_va=u_owner_va,
            owner_sq_va=owner_sq_va,
            row_start_i32=b_start_o,
            row_end_i32=b_end_o,
            wait_1hop_flags=False,
            preload_norm_weight=False,
            lds_wt_base_i32=lds_wt_base,
        )
        _emit_ag_send_band(b_idx_i32)

    # Software-pipelined band loop: ksum/RS(b) overlaps with RS(b-1) + RMSNorm(b-1) + AG(b-1)
    b_idx = fx.Int32(0)
    while b_idx < fx.Int32(cl.N_AG_BANDS):
        b_start_s = ce._i32_min(b_idx * band_rows, l_rows_i32)
        b_end_s = ce._i32_min((b_idx + fx.Int32(1)) * band_rows, l_rows_i32)
        ce.emit_ksum_and_send_win_8w(
            lds_base,
            p_win_fin_va,
            s8_win_fin_va,
            tok_part_off_va,
            disp_recv_order_va,
            disp_peer_counts_va,
            send_buf_fin_va,
            ipc_me_va,
            peer_ipc_tab_va,
            handles_va,
            ctrl_va,
            err_va,
            w_fin,
            col_off_fin,
            t_global_i32,
            l_rows_i32,
            rank_i32,
            epoch_i32,
            cfg=cfg,
            comb_slot0_off=comb_slot0_off,
            comb_slot_bytes=comb_slot_bytes,
            valid_rows_per_rank_i32=valid_rows_per_rank_i32,
            relay_bounce_tab_va=relay_bounce_tab_va,
            relay_poll_tab_va=relay_poll_tab_va,
            bd_win_i32=bd_fin,
            active_wg_id_i32=wg_x,
            active_num_wgs_i32=fx.Int32(cl.NUM_CUS),
            row_start_i32=b_start_s,
            row_end_i32=b_end_s,
            band_idx_i32=b_idx,
        )
        isa.wait_vmcnt_barrier(0)
        if tid == fx.Int32(0):
            isa.agent_atomic_add_i32(
                ctrl_slot_va
                + (fx.Int64(cl.CTRL_AG_BAND_DONE_BASE + 4) + fx.Int64(b_idx))
                * fx.Int64(4),
                fx.Int32(1),
            )
        if b_idx >= fx.Int32(1):
            _emit_epi_band(b_idx - fx.Int32(1))
        b_idx = b_idx + fx.Int32(1)
    _emit_epi_band(fx.Int32(cl.N_AG_BANDS - 1))

    # Peer unpack per band as PH_COMB_AG(b_idx) arrives
    eff_valid_per_rank = (
        (valid_rows_per_rank_i32 >= fx.Int32(0)).select(
            valid_rows_per_rank_i32, l_rows_i32
        )
        if cfg.input_sp
        else l_rows_i32
    )
    stride_b = grid_x * fx.Int32(cl.BLOCK_THREADS * 16)
    stride_b4 = stride_b * fx.Int32(4)
    base_off_b = (wg_x * fx.Int32(cl.BLOCK_THREADS) + tid) * fx.Int32(16)
    b_unp = fx.Int32(0)
    while b_unp < fx.Int32(cl.N_AG_BANDS):
        if wave_in_wg == fx.Int32(0):
            sdma.wait_ipc_flags_sys(
                ipc_me_va,
                cl.PH_COMB_AG,
                b_unp,
                rank_i32,
                epoch_i32,
                cfg.world,
                lane,
                err_va,
            )
            if fx.const_expr(cfg.compress_ag_int4):
                self_done_va = ctrl_slot_va + (
                    fx.Int64(cl.CTRL_AG_BAND_DONE_BASE) + fx.Int64(b_unp)
                ) * fx.Int64(4)
                while isa.agent_ld_u32(self_done_va) < grid_x:
                    rocdl.s_sleep(1)
        isa.s_barrier()

        if fx.const_expr(cfg.compress_ag_int4):
            out_rsrc = isa.buf_rsrc(
                out_va, t_global_i32 * fx.Int32(cfg.out_row_bytes)
            )
            for p_owner in fx.range_constexpr(cfg.world):
                p_i32 = fx.Int32(p_owner)
                if fx.const_expr(cfg.input_sp):
                    p_row_start = p_i32 * eff_valid_per_rank
                    valid_p = eff_valid_per_rank
                else:
                    p_row_start = p_i32 * l_rows_i32
                    rem_p = t_global_i32 - p_row_start
                    valid_p = (rem_p > fx.Int32(0)).select(
                        (rem_p < l_rows_i32).select(rem_p, l_rows_i32), fx.Int32(0)
                    )
                b_start_p = ce._i32_min(b_unp * band_rows, valid_p)
                b_end_p = ce._i32_min((b_unp + fx.Int32(1)) * band_rows, valid_p)
                r_loc = b_start_p + wg_x * fx.Int32(8) + wave_in_wg
                while r_loc < b_end_p:
                    row_u = r_loc >> fx.Int32(2)
                    row_in_blk = r_loc & fx.Int32(3)
                    src_blk_va = (
                        ag_inbox_slot_va
                        + fx.Int64(p_owner) * fx.Int64(l_rows_u) * fx.Int64(ag_d_pitch)
                        + fx.Int64(row_u) * fx.Int64(ag_d_pitch)
                    )
                    src_rsrc = isa.buf_rsrc(src_blk_va, ag_d_pitch)
                    v_row: list[fx.Float32] = []
                    for c in fx.range_constexpr(n_chunks):
                        dec = ce._decode_wire_8_elems(
                            src_rsrc,
                            fx.Int32(c * cl.INT4_BLOCK_BYTES),
                            row_in_blk,
                            lane,
                            wire_format="int4",
                        )
                        for e_i in fx.range_constexpr(8):
                            v_row.append(dec[e_i])
                    if fx.const_expr(cfg.epi_mode != "raw_bf16"):
                        sq_sum = fx.Float32(0.0)
                        for idx in fx.range_constexpr(n_chunks * 8):
                            sq_sum = sq_sum + v_row[idx] * v_row[idx]
                        total_sq = ce._wave_sum_f32(sq_sum)
                        rstd = fx.Float32(
                            fmath.rsqrt(
                                total_sq * fx.Float32(1.0 / float(cfg.model_dim))
                                + eps_f32
                            )
                        )
                        for c in fx.range_constexpr(n_chunks):
                            v4_wt = ce._lds_load_v4i32(
                                lds_wt_base + fx.Int32(c * 1024) + lane * fx.Int32(16)
                            )
                            isa.wait_lgkmcnt(0)
                            for w_i in fx.range_constexpr(4):
                                w_lo, w_hi = ce._unpack_bf16x2(fx.Int32(v4_wt[w_i]))
                                if fx.const_expr(cfg.unit_offset_norm):
                                    w_lo = isa.v_add_f32_scalar(fx.Float32(1.0), w_lo)
                                    w_hi = isa.v_add_f32_scalar(fx.Float32(1.0), w_hi)
                                v_row[c * 8 + 2 * w_i] = isa.v_mul_f32_scalar(
                                    isa.v_mul_f32_scalar(v_row[c * 8 + 2 * w_i], rstd),
                                    w_lo,
                                )
                                v_row[c * 8 + 2 * w_i + 1] = isa.v_mul_f32_scalar(
                                    isa.v_mul_f32_scalar(
                                        v_row[c * 8 + 2 * w_i + 1], rstd
                                    ),
                                    w_hi,
                                )
                    out_row_soff = (p_row_start + r_loc) * fx.Int32(cfg.out_row_bytes)
                    for c in fx.range_constexpr(n_chunks):
                        words = [
                            ce._pack_bf16x2(v_row[c * 8 + 0], v_row[c * 8 + 1]),
                            ce._pack_bf16x2(v_row[c * 8 + 2], v_row[c * 8 + 3]),
                            ce._pack_bf16x2(v_row[c * 8 + 4], v_row[c * 8 + 5]),
                            ce._pack_bf16x2(v_row[c * 8 + 6], v_row[c * 8 + 7]),
                        ]
                        isa.buf_store_v4i32(
                            fx.Vector.from_elements(words, fx.Int32),
                            out_rsrc,
                            fx.Int32(c * 1024) + lane * fx.Int32(16),
                            out_row_soff,
                            aux=isa.AUX_SC1,
                        )
                    r_loc = r_loc + grid_x * fx.Int32(8)
        else:
            for p in fx.range_constexpr(cfg.world):
                p_i32 = fx.Int32(p)
                if p_i32 != rank_i32:
                    if fx.const_expr(cfg.input_sp):
                        p_row_start = p_i32 * eff_valid_per_rank
                        valid_p = eff_valid_per_rank
                    else:
                        p_row_start = p_i32 * l_rows_i32
                        rem_p = t_global_i32 - p_row_start
                        valid_p = (rem_p > fx.Int32(0)).select(
                            (rem_p < l_rows_i32).select(rem_p, l_rows_i32), fx.Int32(0)
                        )
                    b_start_p = ce._i32_min(b_unp * band_rows, valid_p)
                    b_end_p = ce._i32_min((b_unp + fx.Int32(1)) * band_rows, valid_p)
                    b_rows_p = b_end_p - b_start_p
                    p_bytes = b_rows_p * fx.Int32(cfg.out_row_bytes)
                    if p_bytes > fx.Int32(0):
                        src_p_va = (
                            ag_inbox_slot_va
                            + fx.Int64(p) * fx.Int64(l_rows_i32) * fx.Int64(cfg.out_row_bytes)
                            + fx.Int64(b_start_p) * fx.Int64(cfg.out_row_bytes)
                        )
                        dst_p_va = out_va + fx.Int64(p_row_start + b_start_p) * fx.Int64(
                            cfg.out_row_bytes
                        )
                        src_p_rsrc = isa.buf_rsrc(src_p_va, p_bytes)
                        dst_p_rsrc = isa.buf_rsrc(dst_p_va, p_bytes)
                        off_b = base_off_b
                        while off_b + stride_b * fx.Int32(3) < p_bytes:
                            v0 = isa.buf_load_v4i32(src_p_rsrc, off_b, 0, aux=isa.AUX_SYS)
                            v1 = isa.buf_load_v4i32(
                                src_p_rsrc, off_b + stride_b, 0, aux=isa.AUX_SYS
                            )
                            v2 = isa.buf_load_v4i32(
                                src_p_rsrc,
                                off_b + stride_b * fx.Int32(2),
                                0,
                                aux=isa.AUX_SYS,
                            )
                            v3 = isa.buf_load_v4i32(
                                src_p_rsrc,
                                off_b + stride_b * fx.Int32(3),
                                0,
                                aux=isa.AUX_SYS,
                            )
                            isa.wait_vmcnt(0)
                            isa.buf_store_v4i32(v0, dst_p_rsrc, off_b, 0, aux=isa.AUX_SC1)
                            isa.buf_store_v4i32(
                                v1, dst_p_rsrc, off_b + stride_b, 0, aux=isa.AUX_SC1
                            )
                            isa.buf_store_v4i32(
                                v2,
                                dst_p_rsrc,
                                off_b + stride_b * fx.Int32(2),
                                0,
                                aux=isa.AUX_SC1,
                            )
                            isa.buf_store_v4i32(
                                v3,
                                dst_p_rsrc,
                                off_b + stride_b * fx.Int32(3),
                                0,
                                aux=isa.AUX_SC1,
                            )
                            off_b = off_b + stride_b4
                        while off_b < p_bytes:
                            v4_ag = isa.buf_load_v4i32(
                                src_p_rsrc, off_b, 0, aux=isa.AUX_SYS
                            )
                            isa.wait_vmcnt(0)
                            isa.buf_store_v4i32(
                                v4_ag, dst_p_rsrc, off_b, 0, aux=isa.AUX_SC1
                            )
                            off_b = off_b + stride_b
                        if fx.const_expr(scale_row_bytes > 0):
                            p_sc_bytes = b_rows_p * fx.Int32(scale_row_bytes)
                            src_sc_va = (
                                ag_inbox_slot_va
                                + ag_scale_base_off
                                + fx.Int64(p)
                                * fx.Int64(l_rows_i32)
                                * fx.Int64(scale_row_bytes)
                                + fx.Int64(b_start_p) * fx.Int64(scale_row_bytes)
                            )
                            dst_sc_va = out_scale_va + fx.Int64(
                                p_row_start + b_start_p
                            ) * fx.Int64(scale_row_bytes)
                            src_sc_rsrc = isa.buf_rsrc(src_sc_va, p_sc_bytes)
                            dst_sc_rsrc = isa.buf_rsrc(dst_sc_va, p_sc_bytes)
                            off_s = base_off_b
                            while off_s < p_sc_bytes:
                                v4_sc = isa.buf_load_v4i32(
                                    src_sc_rsrc, off_s, 0, aux=isa.AUX_SYS
                                )
                                isa.wait_vmcnt(0)
                                isa.buf_store_v4i32(
                                    v4_sc, dst_sc_rsrc, off_s, 0, aux=isa.AUX_SC1
                                )
                                off_s = off_s + stride_b
                        if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
                            p_res_bytes = b_rows_p * fx.Int32(cfg.model_dim * 2)
                            src_res_va = (
                                ag_inbox_slot_va
                                + ag_res_base_off
                                + fx.Int64(p)
                                * fx.Int64(l_rows_i32)
                                * fx.Int64(cfg.model_dim * 2)
                                + fx.Int64(b_start_p) * fx.Int64(cfg.model_dim * 2)
                            )
                            dst_res_va = residual_out_va + fx.Int64(
                                p_row_start + b_start_p
                            ) * fx.Int64(cfg.model_dim * 2)
                            src_res_rsrc = isa.buf_rsrc(src_res_va, p_res_bytes)
                            dst_res_rsrc = isa.buf_rsrc(dst_res_va, p_res_bytes)
                            off_r = base_off_b
                            while off_r + stride_b * fx.Int32(3) < p_res_bytes:
                                r0 = isa.buf_load_v4i32(
                                    src_res_rsrc, off_r, 0, aux=isa.AUX_SYS
                                )
                                r1 = isa.buf_load_v4i32(
                                    src_res_rsrc, off_r + stride_b, 0, aux=isa.AUX_SYS
                                )
                                r2 = isa.buf_load_v4i32(
                                    src_res_rsrc,
                                    off_r + stride_b * fx.Int32(2),
                                    0,
                                    aux=isa.AUX_SYS,
                                )
                                r3 = isa.buf_load_v4i32(
                                    src_res_rsrc,
                                    off_r + stride_b * fx.Int32(3),
                                    0,
                                    aux=isa.AUX_SYS,
                                )
                                isa.wait_vmcnt(0)
                                isa.buf_store_v4i32(
                                    r0, dst_res_rsrc, off_r, 0, aux=isa.AUX_SC1
                                )
                                isa.buf_store_v4i32(
                                    r1, dst_res_rsrc, off_r + stride_b, 0, aux=isa.AUX_SC1
                                )
                                isa.buf_store_v4i32(
                                    r2,
                                    dst_res_rsrc,
                                    off_r + stride_b * fx.Int32(2),
                                    0,
                                    aux=isa.AUX_SC1,
                                )
                                isa.buf_store_v4i32(
                                    r3,
                                    dst_res_rsrc,
                                    off_r + stride_b * fx.Int32(3),
                                    0,
                                    aux=isa.AUX_SC1,
                                )
                                off_r = off_r + stride_b4
                            while off_r < p_res_bytes:
                                v4_r = isa.buf_load_v4i32(
                                    src_res_rsrc, off_r, 0, aux=isa.AUX_SYS
                                )
                                isa.wait_vmcnt(0)
                                isa.buf_store_v4i32(
                                    v4_r, dst_res_rsrc, off_r, 0, aux=isa.AUX_SC1
                                )
                                off_r = off_r + stride_b
        b_unp = b_unp + fx.Int32(1)

    _emit_clear_next_ctrl_and_inc_epoch(
        ctrl_va,
        ctrl_slot_va,
        epoch_va,
        epoch_i32,
        peer_ipc_tab_va,
        rank_i32,
        tid,
        wg_x,
        grid_x,
        world=cfg.world,
        output_sp=cfg.output_sp,
        done_word_offset=cl.CTRL_P1_WGS_DONE,
    )


def _compile_combine_epi_wrapper(
    cfg: ce.CombineEpiConfig,
    comb_slot0_off: int,
    comb_slot_bytes: int,
    ag_slot0_off: int,
    ag_slot_bytes: int,
    *,
    pipelined_owner_reduce: bool = False,
):
    lds_bytes = ce.combine_epi_lds_bytes(cfg)
    lds_words = (lds_bytes + 3) // 4
    fuse_ag = (cfg.world > 1) and (not cfg.output_sp) and (not cfg.compress_ag_int4)
    direct_raw_bf16_pipe = (
        pipelined_owner_reduce
        and (cfg.epi_mode == "raw_bf16")
        and (cfg.out_dtype == "bf16")
    )
    scale_row_bytes = cfg.model_dim // 32 if cfg.out_dtype in ("fp8", "fp4") else 0
    kname = (
        f"gm_pipe_epi_D{cfg.model_dim}_B{cfg.bd_win}_W{cfg.world}_"
        f"{cfg.wire_format}_dense{int(cfg.dense_combine)}_isp{int(cfg.input_sp)}"
        f"_sp{int(cfg.output_sp)}_{cfg.epi_mode}_{cfg.out_dtype}"
        f"_uoff{int(cfg.unit_offset_norm)}_r{cfg.tp2_relays}"
        f"_por{int(pipelined_owner_reduce)}_fag{int(fuse_ag)}"
    )

    @flyc.kernel(name=kname, known_block_size=[cl.BLOCK_THREADS, 1, 1])
    def _epi_kernel(
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        handles_va: fx.Int64,
        disp_send_idx_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        residual_va: fx.Int64,
        residual_out_va: fx.Int64,
        norm_weight_va: fx.Int64,
        out_va: fx.Int64,
        out_scale_va: fx.Int64,
        u_owner_va: fx.Int64,
        owner_sq_va: fx.Int64,
        ctrl_va: fx.Int64,
        err_va: fx.Int64,
        epoch_va: fx.Int64,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        rank_i32: fx.Int32,
        eps_f32: fx.Float32,
    ):
        @fx.struct
        class SharedBuf:
            buf: fx.Array[fx.Int32, lds_words]

        lds = (
            fx.SharedAllocator()
            .allocate(SharedBuf)
            .buf.peek()
            .view(fx.make_layout(lds_words, 1))
        )
        lds_base = fx.Int32(fx.ptrtoint(fx.get_iter(lds)))
        epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))

        ce.emit_combine_and_epilogue_8w(
            lds_base,
            ipc_me_va,
            peer_ipc_tab_va,
            handles_va,
            disp_send_idx_va,
            disp_send_cnts_va,
            residual_va,
            residual_out_va,
            norm_weight_va,
            out_va,
            out_scale_va,
            ctrl_va,
            err_va,
            t_global_i32,
            l_rows_i32,
            valid_owner_rows_i32,
            rank_i32,
            epoch_i32,
            eps_f32,
            cfg=cfg,
            comb_slot0_off=comb_slot0_off,
            comb_slot_bytes=comb_slot_bytes,
            ag_slot0_off=ag_slot0_off,
            ag_slot_bytes=ag_slot_bytes,
            valid_rows_per_rank_i32=valid_rows_per_rank_i32,
            pipelined_owner_reduce=pipelined_owner_reduce,
            u_owner_va=u_owner_va,
            owner_sq_va=owner_sq_va,
        )

        # Fused 2nd-hop Output AG (when not output_sp, world > 1, not compress_ag_int4)
        if fx.const_expr(fuse_ag):
            tid = fx.Int32(gpu.thread_id("x"))
            wg_x = fx.Int32(gpu.block_id("x"))
            grid_x = fx.Int32(gpu.grid_dim.x)
            wave_in_wg = tid // fx.Int32(64)
            lane = tid % fx.Int32(64)
            slot = epoch_i32 & fx.Int32(1)
            ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(
                cl.CTRL_WORDS_PER_SLOT * 4
            )
            ag_inbox_slot_va = (
                ipc_me_va
                + fx.Int64(ag_slot0_off)
                + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
            )
            ag_self_va = ag_inbox_slot_va + fx.Int64(rank_i32) * fx.Int64(
                l_rows_i32
            ) * fx.Int64(cfg.out_row_bytes)
            ag_scale_base_off = (
                fx.Int64(cfg.world)
                * fx.Int64(l_rows_i32)
                * fx.Int64(cfg.out_row_bytes)
            )
            ag_self_scale_va = (
                ag_inbox_slot_va
                + ag_scale_base_off
                + fx.Int64(rank_i32) * fx.Int64(l_rows_i32) * fx.Int64(scale_row_bytes)
            )
            ag_res_base_off = ag_scale_base_off + fx.Int64(cfg.world) * fx.Int64(
                l_rows_i32
            ) * fx.Int64(scale_row_bytes)
            ag_self_res_va = (
                ag_inbox_slot_va
                + ag_res_base_off
                + fx.Int64(rank_i32)
                * fx.Int64(l_rows_i32)
                * fx.Int64(cfg.model_dim * 2)
            )
            owner_out_bytes = valid_owner_rows_i32 * fx.Int32(cfg.out_row_bytes)
            owner_scale_bytes = valid_owner_rows_i32 * fx.Int32(scale_row_bytes)
            owner_res_bytes = valid_owner_rows_i32 * fx.Int32(cfg.model_dim * 2)

            isa.wait_vmcnt(0)
            isa.s_barrier()
            if tid == fx.Int32(0):
                wg_done = isa.agent_atomic_add_i32(
                    ctrl_slot_va + fx.Int64(cl.CTRL_ALL_DONE * 4), fx.Int32(1)
                )
                if (wg_done + fx.Int32(1)) == grid_x:
                    epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
                    for p in fx.range_constexpr(cfg.world):
                        p_i32 = fx.Int32(p)
                        if p_i32 != rank_i32:
                            p_ipc_va = isa.agent_ld_u64(
                                peer_ipc_tab_va + fx.Int64(p_i32) * fx.Int64(8)
                            )
                            p_slot_va = (
                                p_ipc_va
                                + fx.Int64(ag_slot0_off)
                                + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
                            )
                            p_dst_va = p_slot_va + fx.Int64(rank_i32) * fx.Int64(
                                l_rows_i32
                            ) * fx.Int64(cfg.out_row_bytes)
                            if fx.const_expr(direct_raw_bf16_pipe):
                                win_widths = (
                                    cfg.windows
                                    if cfg.windows is not None
                                    else (cfg.bd_win,) * cfg.n_win
                                )
                                bd_fin = win_widths[-1]
                                col_off_fin = cfg.model_dim - bd_fin
                                win_col_b = col_off_fin * 2
                                win_w_b = bd_fin * 2
                                row_pitch_b = cfg.model_dim * 2
                                p_flag_va = (
                                    p_ipc_va
                                    + fx.Int64(
                                        cl.flag_byte_offset(
                                            cl.PH_COMB_AG, cfg.n_win - 1, 0
                                        )
                                    )
                                    + fx.Int64(rank_i32) * fx.Int64(8)
                                )
                                if valid_owner_rows_i32 > fx.Int32(0):
                                    sdma.sdma_put_2d_subwin(
                                        handles_va,
                                        p_i32,
                                        ag_self_va + fx.Int64(win_col_b),
                                        fx.Int32(row_pitch_b),
                                        p_dst_va + fx.Int64(win_col_b),
                                        fx.Int32(row_pitch_b),
                                        fx.Int32(win_w_b),
                                        valid_owner_rows_i32,
                                        p_flag_va,
                                        epoch_u64,
                                    )
                                else:
                                    isa.sys_st_u64(p_flag_va, epoch_u64)
                                    isa.wait_vmcnt(0)
                            else:
                                p_flag_va = (
                                    p_ipc_va
                                    + fx.Int64(cl.flag_byte_offset(cl.PH_COMB_AG, 0, 0))
                                    + fx.Int64(rank_i32) * fx.Int64(8)
                                )
                                if fx.const_expr(
                                    scale_row_bytes > 0
                                    or cfg.epi_mode == "add_rmsnorm"
                                ):
                                    if owner_out_bytes > fx.Int32(0):
                                        copies: list[
                                            tuple[fx.Int64, fx.Int64, fx.Int32]
                                        ] = [
                                            (ag_self_va, p_dst_va, owner_out_bytes),
                                        ]
                                        if fx.const_expr(scale_row_bytes > 0):
                                            p_dst_scale_va = (
                                                p_slot_va
                                                + ag_scale_base_off
                                                + fx.Int64(rank_i32)
                                                * fx.Int64(l_rows_i32)
                                                * fx.Int64(scale_row_bytes)
                                            )
                                            copies.append(
                                                (
                                                    ag_self_scale_va,
                                                    p_dst_scale_va,
                                                    owner_scale_bytes,
                                                )
                                            )
                                        if fx.const_expr(
                                            cfg.epi_mode == "add_rmsnorm"
                                        ):
                                            p_dst_res_va = (
                                                p_slot_va
                                                + ag_res_base_off
                                                + fx.Int64(rank_i32)
                                                * fx.Int64(l_rows_i32)
                                                * fx.Int64(cfg.model_dim * 2)
                                            )
                                            copies.append(
                                                (
                                                    ag_self_res_va,
                                                    p_dst_res_va,
                                                    owner_res_bytes,
                                                )
                                            )
                                        sdma.sdma_put_batched_1d(
                                            handles_va,
                                            p_i32,
                                            copies,
                                            p_flag_va,
                                            epoch_u64,
                                        )
                                    else:
                                        isa.sys_st_u64(p_flag_va, epoch_u64)
                                        isa.wait_vmcnt(0)
                                else:
                                    cond_va = ipc_me_va + fx.Int64(
                                        cl.IPC_COND_FLAGS_BASE
                                        + (
                                            (slot * fx.Int32(8) + p_i32)
                                            * fx.Int32(cl.MAX_IPC_SUB_IDX)
                                            + fx.Int32(31)
                                        )
                                        * fx.Int32(4)
                                    )
                                    sdma.sdma_put_1d(
                                        handles_va,
                                        p_i32,
                                        ag_self_va,
                                        p_dst_va,
                                        owner_out_bytes,
                                        p_flag_va,
                                        epoch_u64,
                                        cond_flag_va=cond_va,
                                    )
                    isa.wait_vmcnt(0)
                    isa.agent_st_u32(
                        ctrl_slot_va + fx.Int64(cl.CTRL_M_LOCAL * 4), fx.Int32(1)
                    )
                else:
                    while (
                        isa.agent_ld_u32(ctrl_slot_va + fx.Int64(cl.CTRL_M_LOCAL * 4))
                        == fx.Int32(0)
                    ):
                        rocdl.s_sleep(1)
            isa.s_barrier()

            if wave_in_wg == fx.Int32(0):
                if fx.const_expr(direct_raw_bf16_pipe):
                    w_ag = fx.Int32(0)
                    while w_ag < fx.Int32(cfg.n_win):
                        sdma.wait_ipc_flags_sys(
                            ipc_me_va,
                            cl.PH_COMB_AG,
                            w_ag,
                            rank_i32,
                            epoch_i32,
                            cfg.world,
                            lane,
                            err_va,
                        )
                        w_ag = w_ag + fx.Int32(1)
                else:
                    sdma.wait_ipc_flags_sys(
                        ipc_me_va,
                        cl.PH_COMB_AG,
                        0,
                        rank_i32,
                        epoch_i32,
                        cfg.world,
                        lane,
                        err_va,
                    )
            isa.s_barrier()

            eff_valid_per_rank = (
                (valid_rows_per_rank_i32 >= fx.Int32(0)).select(
                    valid_rows_per_rank_i32, l_rows_i32
                )
                if cfg.input_sp
                else l_rows_i32
            )
            stride_b = grid_x * fx.Int32(cl.BLOCK_THREADS * 16)
            stride_b4 = stride_b * fx.Int32(4)
            base_off_b = (wg_x * fx.Int32(cl.BLOCK_THREADS) + tid) * fx.Int32(16)
            for p in fx.range_constexpr(cfg.world):
                p_i32 = fx.Int32(p)
                if p_i32 != rank_i32:
                    if fx.const_expr(cfg.input_sp):
                        p_row_start = p_i32 * eff_valid_per_rank
                        valid_p = eff_valid_per_rank
                    else:
                        p_row_start = p_i32 * l_rows_i32
                        rem_p = t_global_i32 - p_row_start
                        valid_p = (rem_p > fx.Int32(0)).select(
                            (rem_p < l_rows_i32).select(rem_p, l_rows_i32),
                            fx.Int32(0),
                        )
                    p_bytes = valid_p * fx.Int32(cfg.out_row_bytes)
                    if p_bytes > fx.Int32(0):
                        src_p_va = ag_inbox_slot_va + fx.Int64(p) * fx.Int64(
                            l_rows_i32
                        ) * fx.Int64(cfg.out_row_bytes)
                        dst_p_va = out_va + fx.Int64(p_row_start) * fx.Int64(
                            cfg.out_row_bytes
                        )
                        src_p_rsrc = isa.buf_rsrc(src_p_va, p_bytes)
                        dst_p_rsrc = isa.buf_rsrc(dst_p_va, p_bytes)
                        off_b = base_off_b
                        while off_b + stride_b * fx.Int32(3) < p_bytes:
                            v0 = isa.buf_load_v4i32(
                                src_p_rsrc, off_b, 0, aux=isa.AUX_SYS
                            )
                            v1 = isa.buf_load_v4i32(
                                src_p_rsrc, off_b + stride_b, 0, aux=isa.AUX_SYS
                            )
                            v2 = isa.buf_load_v4i32(
                                src_p_rsrc,
                                off_b + stride_b * fx.Int32(2),
                                0,
                                aux=isa.AUX_SYS,
                            )
                            v3 = isa.buf_load_v4i32(
                                src_p_rsrc,
                                off_b + stride_b * fx.Int32(3),
                                0,
                                aux=isa.AUX_SYS,
                            )
                            isa.wait_vmcnt(0)
                            isa.buf_store_v4i32(
                                v0, dst_p_rsrc, off_b, 0, aux=isa.AUX_SC1
                            )
                            isa.buf_store_v4i32(
                                v1, dst_p_rsrc, off_b + stride_b, 0, aux=isa.AUX_SC1
                            )
                            isa.buf_store_v4i32(
                                v2,
                                dst_p_rsrc,
                                off_b + stride_b * fx.Int32(2),
                                0,
                                aux=isa.AUX_SC1,
                            )
                            isa.buf_store_v4i32(
                                v3,
                                dst_p_rsrc,
                                off_b + stride_b * fx.Int32(3),
                                0,
                                aux=isa.AUX_SC1,
                            )
                            off_b = off_b + stride_b4
                        while off_b < p_bytes:
                            v4_ag = isa.buf_load_v4i32(
                                src_p_rsrc, off_b, 0, aux=isa.AUX_SYS
                            )
                            isa.wait_vmcnt(0)
                            isa.buf_store_v4i32(
                                v4_ag, dst_p_rsrc, off_b, 0, aux=isa.AUX_SC1
                            )
                            off_b = off_b + stride_b
                        if fx.const_expr(scale_row_bytes > 0):
                            p_sc_bytes = valid_p * fx.Int32(scale_row_bytes)
                            src_sc_va = (
                                ag_inbox_slot_va
                                + ag_scale_base_off
                                + fx.Int64(p)
                                * fx.Int64(l_rows_i32)
                                * fx.Int64(scale_row_bytes)
                            )
                            dst_sc_va = out_scale_va + fx.Int64(p_row_start) * fx.Int64(
                                scale_row_bytes
                            )
                            src_sc_rsrc = isa.buf_rsrc(src_sc_va, p_sc_bytes)
                            dst_sc_rsrc = isa.buf_rsrc(dst_sc_va, p_sc_bytes)
                            off_s = base_off_b
                            while off_s < p_sc_bytes:
                                v4_sc = isa.buf_load_v4i32(
                                    src_sc_rsrc, off_s, 0, aux=isa.AUX_SYS
                                )
                                isa.wait_vmcnt(0)
                                isa.buf_store_v4i32(
                                    v4_sc, dst_sc_rsrc, off_s, 0, aux=isa.AUX_SC1
                                )
                                off_s = off_s + stride_b
                        if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
                            p_res_bytes = valid_p * fx.Int32(cfg.model_dim * 2)
                            src_res_va = (
                                ag_inbox_slot_va
                                + ag_res_base_off
                                + fx.Int64(p)
                                * fx.Int64(l_rows_i32)
                                * fx.Int64(cfg.model_dim * 2)
                            )
                            dst_res_va = residual_out_va + fx.Int64(
                                p_row_start
                            ) * fx.Int64(cfg.model_dim * 2)
                            src_res_rsrc = isa.buf_rsrc(src_res_va, p_res_bytes)
                            dst_res_rsrc = isa.buf_rsrc(dst_res_va, p_res_bytes)
                            off_r = base_off_b
                            while off_r + stride_b * fx.Int32(3) < p_res_bytes:
                                r0 = isa.buf_load_v4i32(
                                    src_res_rsrc, off_r, 0, aux=isa.AUX_SYS
                                )
                                r1 = isa.buf_load_v4i32(
                                    src_res_rsrc,
                                    off_r + stride_b,
                                    0,
                                    aux=isa.AUX_SYS,
                                )
                                r2 = isa.buf_load_v4i32(
                                    src_res_rsrc,
                                    off_r + stride_b * fx.Int32(2),
                                    0,
                                    aux=isa.AUX_SYS,
                                )
                                r3 = isa.buf_load_v4i32(
                                    src_res_rsrc,
                                    off_r + stride_b * fx.Int32(3),
                                    0,
                                    aux=isa.AUX_SYS,
                                )
                                isa.wait_vmcnt(0)
                                isa.buf_store_v4i32(
                                    r0, dst_res_rsrc, off_r, 0, aux=isa.AUX_SC1
                                )
                                isa.buf_store_v4i32(
                                    r1,
                                    dst_res_rsrc,
                                    off_r + stride_b,
                                    0,
                                    aux=isa.AUX_SC1,
                                )
                                isa.buf_store_v4i32(
                                    r2,
                                    dst_res_rsrc,
                                    off_r + stride_b * fx.Int32(2),
                                    0,
                                    aux=isa.AUX_SC1,
                                )
                                isa.buf_store_v4i32(
                                    r3,
                                    dst_res_rsrc,
                                    off_r + stride_b * fx.Int32(3),
                                    0,
                                    aux=isa.AUX_SC1,
                                )
                                off_r = off_r + stride_b4
                            while off_r < p_res_bytes:
                                v4_r = isa.buf_load_v4i32(
                                    src_res_rsrc, off_r, 0, aux=isa.AUX_SYS
                                )
                                isa.wait_vmcnt(0)
                                isa.buf_store_v4i32(
                                    v4_r, dst_res_rsrc, off_r, 0, aux=isa.AUX_SC1
                                )
                                off_r = off_r + stride_b

            next_slot = (epoch_i32 + fx.Int32(1)) & fx.Int32(1)
            next_ctrl_va = ctrl_va + fx.Int64(next_slot) * fx.Int64(
                cl.CTRL_WORDS_PER_SLOT * 4
            )
            clear_vecs = cl.CTRL_FULL_CLEAR_WORDS // 4
            next_ctrl_rsrc = isa.buf_rsrc(next_ctrl_va, cl.CTRL_FULL_CLEAR_WORDS * 4)
            z4 = fx.full(4, 0, fx.Int32)
            g_tid = wg_x * fx.Int32(cl.BLOCK_THREADS) + tid
            g_stride = grid_x * fx.Int32(cl.BLOCK_THREADS)
            idx = g_tid
            while idx < fx.Int32(clear_vecs):
                isa.buf_store_v4i32(
                    z4, next_ctrl_rsrc, idx * fx.Int32(16), 0, aux=isa.AUX_SC1
                )
                idx = idx + g_stride
            isa.wait_vmcnt(0)
            if tid == fx.Int32(0):
                wg_done2 = isa.agent_atomic_add_i32(
                    ctrl_slot_va + fx.Int64(cl.CTRL_P1_WGS_DONE * 4), fx.Int32(1)
                )
                if (wg_done2 + fx.Int32(1)) == grid_x:
                    isa.agent_st_u32(epoch_va, epoch_i32 + fx.Int32(1))
                    isa.wait_vmcnt(0)

        # When no 2nd-hop output_ag runs, clear next ctrl slot & increment *epoch_va on last WG
        if fx.const_expr(cfg.output_sp or cfg.world == 1):
            tid = fx.Int32(gpu.thread_id("x"))
            wg_x = fx.Int32(gpu.block_id("x"))
            grid_x = fx.Int32(gpu.grid_dim.x)
            slot = epoch_i32 & fx.Int32(1)
            ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(
                cl.CTRL_WORDS_PER_SLOT * 4
            )
            next_slot = (epoch_i32 + fx.Int32(1)) & fx.Int32(1)
            next_ctrl_va = ctrl_va + fx.Int64(next_slot) * fx.Int64(
                cl.CTRL_WORDS_PER_SLOT * 4
            )
            clear_vecs = cl.CTRL_FULL_CLEAR_WORDS // 4
            next_ctrl_rsrc = isa.buf_rsrc(next_ctrl_va, cl.CTRL_FULL_CLEAR_WORDS * 4)
            z4 = fx.full(4, 0, fx.Int32)
            g_tid = wg_x * fx.Int32(cl.BLOCK_THREADS) + tid
            g_stride = grid_x * fx.Int32(cl.BLOCK_THREADS)
            idx = g_tid
            while idx < fx.Int32(clear_vecs):
                isa.buf_store_v4i32(
                    z4, next_ctrl_rsrc, idx * fx.Int32(16), 0, aux=isa.AUX_SC1
                )
                idx = idx + g_stride

            isa.wait_vmcnt(0)
            if tid == fx.Int32(0):
                wg_done = isa.agent_atomic_add_i32(
                    ctrl_slot_va + fx.Int64(cl.CTRL_ALL_DONE * 4), fx.Int32(1)
                )
                if (wg_done + fx.Int32(1)) == grid_x:
                    if fx.const_expr(cfg.world > 1):
                        epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
                        flag_off = fx.Int64(
                            cl.flag_byte_offset(cl.PH_DISP_CNT, 1, 0)
                        ) + fx.Int64(rank_i32) * fx.Int64(8)
                        for p in fx.range_constexpr(cfg.world):
                            if fx.Int32(p) != rank_i32:
                                p_ipc_va = isa.agent_ld_u64(
                                    peer_ipc_tab_va + fx.Int64(p) * fx.Int64(8)
                                )
                                isa.sys_st_u64(p_ipc_va + flag_off, epoch_u64)
                    isa.agent_st_u32(epoch_va, epoch_i32 + fx.Int32(1))
                    isa.wait_vmcnt(0)

    @flyc.jit
    def _launch(
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        handles_va: fx.Int64,
        disp_send_idx_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        residual_va: fx.Int64,
        residual_out_va: fx.Int64,
        norm_weight_va: fx.Int64,
        out_va: fx.Int64,
        out_scale_va: fx.Int64,
        u_owner_va: fx.Int64,
        owner_sq_va: fx.Int64,
        ctrl_va: fx.Int64,
        err_va: fx.Int64,
        epoch_va: fx.Int64,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        rank_i32: fx.Int32,
        eps_f32: fx.Float32,
        grid_x_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _epi_kernel(
            ipc_me_va,
            peer_ipc_tab_va,
            handles_va,
            disp_send_idx_va,
            disp_send_cnts_va,
            residual_va,
            residual_out_va,
            norm_weight_va,
            out_va,
            out_scale_va,
            u_owner_va,
            owner_sq_va,
            ctrl_va,
            err_va,
            epoch_va,
            t_global_i32,
            l_rows_i32,
            valid_owner_rows_i32,
            valid_rows_per_rank_i32,
            rank_i32,
            eps_f32,
        ).launch(grid=(grid_x_i32, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


def _compile_output_ag_wrapper(
    cfg: ce.CombineEpiConfig,
    ag_slot0_off: int,
    ag_slot_bytes: int,
):
    """2nd-hop Output AllGather (out + out_scale, or INT4-compressed decode+RMSNorm) + next-ctrl clear + *epoch_va++."""
    kname = (
        f"gm_pipe_out_ag_D{cfg.model_dim}_W{cfg.world}"
        f"_{cfg.out_dtype}_isp{int(cfg.input_sp)}_c4_{int(cfg.compress_ag_int4)}"
        f"_{cfg.epi_mode}_uo{int(cfg.unit_offset_norm)}"
    )
    scale_row_bytes = cfg.model_dim // 32 if cfg.out_dtype in ("fp8", "fp4") else 0
    n_chunks = cfg.model_dim // 512
    ag_d_pitch = n_chunks * cl.INT4_BLOCK_BYTES
    lds_bytes = (
        cfg.model_dim * 2
        if (cfg.compress_ag_int4 and cfg.epi_mode != "raw_bf16")
        else 16
    )

    @fx.struct
    class SharedAgStorage:
        __annotations__ = {"arena": fx.Array[fx.Int8, lds_bytes, 16]}

    @flyc.kernel(name=kname, known_block_size=[cl.BLOCK_THREADS, 1, 1])
    def _ag_kernel(
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        handles_va: fx.Int64,
        norm_weight_va: fx.Int64,
        out_va: fx.Int64,
        out_scale_va: fx.Int64,
        residual_out_va: fx.Int64,
        ctrl_va: fx.Int64,
        err_va: fx.Int64,
        epoch_va: fx.Int64,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        rank_i32: fx.Int32,
        eps_f32: fx.Float32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wg_x = fx.Int32(gpu.block_id("x"))
        grid_x = fx.Int32(gpu.grid_dim.x)
        wave_in_wg = tid // fx.Int32(64)
        lane = tid % fx.Int32(64)

        epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
        slot = epoch_i32 & fx.Int32(1)
        ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(cl.CTRL_WORDS_PER_SLOT * 4)

        ag_inbox_slot_va = (
            ipc_me_va
            + fx.Int64(ag_slot0_off)
            + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
        )
        l_rows_u = (l_rows_i32 + fx.Int32(3)) // fx.Int32(4)
        ag_row_bytes_eff = ag_d_pitch if cfg.compress_ag_int4 else cfg.out_row_bytes
        ag_rows_eff = l_rows_u if cfg.compress_ag_int4 else l_rows_i32
        ag_self_va = ag_inbox_slot_va + fx.Int64(rank_i32) * fx.Int64(
            ag_rows_eff
        ) * fx.Int64(ag_row_bytes_eff)
        ag_scale_base_off = (
            fx.Int64(cfg.world) * fx.Int64(l_rows_i32) * fx.Int64(cfg.out_row_bytes)
        )
        ag_self_scale_va = (
            ag_inbox_slot_va
            + ag_scale_base_off
            + fx.Int64(rank_i32) * fx.Int64(l_rows_i32) * fx.Int64(scale_row_bytes)
        )
        ag_res_base_off = ag_scale_base_off + fx.Int64(cfg.world) * fx.Int64(
            l_rows_i32
        ) * fx.Int64(scale_row_bytes)
        ag_self_res_va = (
            ag_inbox_slot_va
            + ag_res_base_off
            + fx.Int64(rank_i32) * fx.Int64(l_rows_i32) * fx.Int64(cfg.model_dim * 2)
        )

        if fx.const_expr(cfg.compress_ag_int4):
            owner_out_bytes = (
                (valid_owner_rows_i32 + fx.Int32(3)) // fx.Int32(4)
            ) * fx.Int32(ag_d_pitch)
        else:
            owner_out_bytes = valid_owner_rows_i32 * fx.Int32(cfg.out_row_bytes)
        owner_scale_bytes = valid_owner_rows_i32 * fx.Int32(scale_row_bytes)
        owner_res_bytes = valid_owner_rows_i32 * fx.Int32(cfg.model_dim * 2)

        if fx.const_expr(cfg.world > 1):
            # Parallel SDMA submission across wg_x = 0 .. world - 1 (one queue per peer)
            if (wg_x < fx.Int32(cfg.world)) & (tid == fx.Int32(0)):
                p_i32 = wg_x
                if p_i32 != rank_i32:
                    epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
                    p_ipc_va = isa.agent_ld_u64(
                        peer_ipc_tab_va + fx.Int64(p_i32) * fx.Int64(8)
                    )
                    p_slot_va = (
                        p_ipc_va
                        + fx.Int64(ag_slot0_off)
                        + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
                    )
                    p_dst_va = p_slot_va + fx.Int64(rank_i32) * fx.Int64(
                        ag_rows_eff
                    ) * fx.Int64(ag_row_bytes_eff)
                    p_flag_va = (
                        p_ipc_va
                        + fx.Int64(cl.flag_byte_offset(cl.PH_COMB_AG, 0, 0))
                        + fx.Int64(rank_i32) * fx.Int64(8)
                    )
                    if fx.const_expr(
                        scale_row_bytes > 0 or cfg.epi_mode == "add_rmsnorm"
                    ):
                        if owner_out_bytes > fx.Int32(0):
                            copies: list[tuple[fx.Int64, fx.Int64, fx.Int32]] = [
                                (ag_self_va, p_dst_va, owner_out_bytes),
                            ]
                            if fx.const_expr(scale_row_bytes > 0):
                                p_dst_scale_va = (
                                    p_slot_va
                                    + ag_scale_base_off
                                    + fx.Int64(rank_i32)
                                    * fx.Int64(l_rows_i32)
                                    * fx.Int64(scale_row_bytes)
                                )
                                copies.append(
                                    (
                                        ag_self_scale_va,
                                        p_dst_scale_va,
                                        owner_scale_bytes,
                                    )
                                )
                            if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
                                p_dst_res_va = (
                                    p_slot_va
                                    + ag_res_base_off
                                    + fx.Int64(rank_i32)
                                    * fx.Int64(l_rows_i32)
                                    * fx.Int64(cfg.model_dim * 2)
                                )
                                copies.append(
                                    (ag_self_res_va, p_dst_res_va, owner_res_bytes)
                                )
                            sdma.sdma_put_batched_1d(
                                handles_va,
                                p_i32,
                                copies,
                                p_flag_va,
                                epoch_u64,
                            )
                        else:
                            isa.sys_st_u64(p_flag_va, epoch_u64)
                            isa.wait_vmcnt(0)
                    else:
                        cond_va = ipc_me_va + fx.Int64(
                            cl.IPC_COND_FLAGS_BASE
                            + (
                                (slot * fx.Int32(8) + p_i32)
                                * fx.Int32(cl.MAX_IPC_SUB_IDX)
                                + fx.Int32(31)
                            )
                            * fx.Int32(4)
                        )
                        sdma.sdma_put_1d(
                            handles_va,
                            p_i32,
                            ag_self_va,
                            p_dst_va,
                            owner_out_bytes,
                            p_flag_va,
                            epoch_u64,
                            cond_flag_va=cond_va,
                        )

            if wave_in_wg == fx.Int32(0):
                sdma.wait_ipc_flags_sys(
                    ipc_me_va,
                    cl.PH_COMB_AG,
                    0,
                    rank_i32,
                    epoch_i32,
                    cfg.world,
                    lane,
                    err_va,
                )
            isa.s_barrier()

            eff_valid_per_rank = (
                (valid_rows_per_rank_i32 >= fx.Int32(0)).select(
                    valid_rows_per_rank_i32, l_rows_i32
                )
                if cfg.input_sp
                else l_rows_i32
            )

            if fx.const_expr(cfg.compress_ag_int4):
                lds_base_i32 = fx.Int32(0)
                if fx.const_expr(cfg.epi_mode != "raw_bf16"):
                    lds_ag = fx.SharedAllocator().allocate(SharedAgStorage).peek()
                    lds_base_i32 = fx.Int32(fx.ptrtoint(lds_ag.arena.ptr))
                    wt_bytes = cfg.model_dim * 2
                    wt_rsrc = isa.buf_rsrc(norm_weight_va, wt_bytes)
                    step_wt = cl.BLOCK_THREADS * 16
                    for off_base in fx.range_constexpr(0, wt_bytes, step_wt):
                        byte_off = fx.Int32(off_base) + tid * fx.Int32(16)
                        if byte_off < fx.Int32(wt_bytes):
                            v4_wt = isa.buf_load_v4i32(
                                wt_rsrc, byte_off, 0, aux=isa.AUX_NONE
                            )
                            isa.wait_vmcnt(0)
                            ce._lds_store_v4i32(lds_base_i32 + byte_off, v4_wt)
                    isa.s_barrier()

                row_step = grid_x * fx.Int32(8)
                r_glob = wg_x * fx.Int32(8) + wave_in_wg
                out_rsrc = isa.buf_rsrc(
                    out_va, t_global_i32 * fx.Int32(cfg.out_row_bytes)
                )
                row_div = eff_valid_per_rank if cfg.input_sp else l_rows_i32
                while r_glob < t_global_i32:
                    p_owner = r_glob // row_div
                    r_loc = r_glob % row_div
                    row_u = r_loc >> fx.Int32(2)
                    row_in_blk = r_loc & fx.Int32(3)
                    src_blk_va = (
                        ag_inbox_slot_va
                        + fx.Int64(p_owner) * fx.Int64(l_rows_u) * fx.Int64(ag_d_pitch)
                        + fx.Int64(row_u) * fx.Int64(ag_d_pitch)
                    )
                    src_rsrc = isa.buf_rsrc(src_blk_va, ag_d_pitch)
                    v_row: list[fx.Float32] = []
                    for c in fx.range_constexpr(n_chunks):
                        dec = ce._decode_wire_8_elems(
                            src_rsrc,
                            fx.Int32(c * cl.INT4_BLOCK_BYTES),
                            row_in_blk,
                            lane,
                            wire_format="int4",
                        )
                        for e_i in fx.range_constexpr(8):
                            v_row.append(dec[e_i])

                    if fx.const_expr(cfg.epi_mode != "raw_bf16"):
                        sq_sum = fx.Float32(0.0)
                        for idx in fx.range_constexpr(n_chunks * 8):
                            sq_sum = sq_sum + v_row[idx] * v_row[idx]
                        total_sq = ce._wave_sum_f32(sq_sum)
                        rstd = fx.Float32(
                            fmath.rsqrt(
                                total_sq * fx.Float32(1.0 / float(cfg.model_dim))
                                + eps_f32
                            )
                        )
                        for c in fx.range_constexpr(n_chunks):
                            v4_wt = ce._lds_load_v4i32(
                                lds_base_i32 + fx.Int32(c * 1024) + lane * fx.Int32(16)
                            )
                            isa.wait_lgkmcnt(0)
                            for w_i in fx.range_constexpr(4):
                                w_lo, w_hi = ce._unpack_bf16x2(fx.Int32(v4_wt[w_i]))
                                if fx.const_expr(cfg.unit_offset_norm):
                                    w_lo = isa.v_add_f32_scalar(fx.Float32(1.0), w_lo)
                                    w_hi = isa.v_add_f32_scalar(fx.Float32(1.0), w_hi)
                                v_row[c * 8 + 2 * w_i] = isa.v_mul_f32_scalar(
                                    isa.v_mul_f32_scalar(v_row[c * 8 + 2 * w_i], rstd),
                                    w_lo,
                                )
                                v_row[c * 8 + 2 * w_i + 1] = isa.v_mul_f32_scalar(
                                    isa.v_mul_f32_scalar(
                                        v_row[c * 8 + 2 * w_i + 1], rstd
                                    ),
                                    w_hi,
                                )

                    out_row_soff = r_glob * fx.Int32(cfg.out_row_bytes)
                    for c in fx.range_constexpr(n_chunks):
                        words = [
                            ce._pack_bf16x2(v_row[c * 8 + 0], v_row[c * 8 + 1]),
                            ce._pack_bf16x2(v_row[c * 8 + 2], v_row[c * 8 + 3]),
                            ce._pack_bf16x2(v_row[c * 8 + 4], v_row[c * 8 + 5]),
                            ce._pack_bf16x2(v_row[c * 8 + 6], v_row[c * 8 + 7]),
                        ]
                        isa.buf_store_v4i32(
                            fx.Vector.from_elements(words, fx.Int32),
                            out_rsrc,
                            fx.Int32(c * 1024) + lane * fx.Int32(16),
                            out_row_soff,
                            aux=isa.AUX_SC1,
                        )
                    r_glob = r_glob + row_step
            else:
                stride_b = grid_x * fx.Int32(cl.BLOCK_THREADS * 16)
                stride_b4 = stride_b * fx.Int32(4)
                base_off_b = (wg_x * fx.Int32(cl.BLOCK_THREADS) + tid) * fx.Int32(16)
                for p in fx.range_constexpr(cfg.world):
                    p_i32 = fx.Int32(p)
                    if p_i32 != rank_i32:
                        if fx.const_expr(cfg.input_sp):
                            p_row_start = p_i32 * eff_valid_per_rank
                            valid_p = eff_valid_per_rank
                        else:
                            p_row_start = p_i32 * l_rows_i32
                            rem_p = t_global_i32 - p_row_start
                            valid_p = (rem_p > fx.Int32(0)).select(
                                (rem_p < l_rows_i32).select(rem_p, l_rows_i32),
                                fx.Int32(0),
                            )
                        p_bytes = valid_p * fx.Int32(cfg.out_row_bytes)
                        if p_bytes > fx.Int32(0):
                            src_p_va = ag_inbox_slot_va + fx.Int64(p) * fx.Int64(
                                l_rows_i32
                            ) * fx.Int64(cfg.out_row_bytes)
                            dst_p_va = out_va + fx.Int64(p_row_start) * fx.Int64(
                                cfg.out_row_bytes
                            )
                            src_p_rsrc = isa.buf_rsrc(src_p_va, p_bytes)
                            dst_p_rsrc = isa.buf_rsrc(dst_p_va, p_bytes)
                            off_b = base_off_b
                            while off_b + stride_b * fx.Int32(3) < p_bytes:
                                v0 = isa.buf_load_v4i32(
                                    src_p_rsrc, off_b, 0, aux=isa.AUX_SYS
                                )
                                v1 = isa.buf_load_v4i32(
                                    src_p_rsrc, off_b + stride_b, 0, aux=isa.AUX_SYS
                                )
                                v2 = isa.buf_load_v4i32(
                                    src_p_rsrc,
                                    off_b + stride_b * fx.Int32(2),
                                    0,
                                    aux=isa.AUX_SYS,
                                )
                                v3 = isa.buf_load_v4i32(
                                    src_p_rsrc,
                                    off_b + stride_b * fx.Int32(3),
                                    0,
                                    aux=isa.AUX_SYS,
                                )
                                isa.wait_vmcnt(0)
                                isa.buf_store_v4i32(
                                    v0, dst_p_rsrc, off_b, 0, aux=isa.AUX_SC1
                                )
                                isa.buf_store_v4i32(
                                    v1, dst_p_rsrc, off_b + stride_b, 0, aux=isa.AUX_SC1
                                )
                                isa.buf_store_v4i32(
                                    v2,
                                    dst_p_rsrc,
                                    off_b + stride_b * fx.Int32(2),
                                    0,
                                    aux=isa.AUX_SC1,
                                )
                                isa.buf_store_v4i32(
                                    v3,
                                    dst_p_rsrc,
                                    off_b + stride_b * fx.Int32(3),
                                    0,
                                    aux=isa.AUX_SC1,
                                )
                                off_b = off_b + stride_b4
                            while off_b < p_bytes:
                                v4_ag = isa.buf_load_v4i32(
                                    src_p_rsrc, off_b, 0, aux=isa.AUX_SYS
                                )
                                isa.wait_vmcnt(0)
                                isa.buf_store_v4i32(
                                    v4_ag, dst_p_rsrc, off_b, 0, aux=isa.AUX_SC1
                                )
                                off_b = off_b + stride_b
                            if fx.const_expr(scale_row_bytes > 0):
                                p_sc_bytes = valid_p * fx.Int32(scale_row_bytes)
                                src_sc_va = (
                                    ag_inbox_slot_va
                                    + ag_scale_base_off
                                    + fx.Int64(p)
                                    * fx.Int64(l_rows_i32)
                                    * fx.Int64(scale_row_bytes)
                                )
                                dst_sc_va = out_scale_va + fx.Int64(
                                    p_row_start
                                ) * fx.Int64(scale_row_bytes)
                                src_sc_rsrc = isa.buf_rsrc(src_sc_va, p_sc_bytes)
                                dst_sc_rsrc = isa.buf_rsrc(dst_sc_va, p_sc_bytes)
                                off_s = base_off_b
                                while off_s < p_sc_bytes:
                                    v4_sc = isa.buf_load_v4i32(
                                        src_sc_rsrc, off_s, 0, aux=isa.AUX_SYS
                                    )
                                    isa.wait_vmcnt(0)
                                    isa.buf_store_v4i32(
                                        v4_sc, dst_sc_rsrc, off_s, 0, aux=isa.AUX_SC1
                                    )
                                    off_s = off_s + stride_b
                            if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
                                p_res_bytes = valid_p * fx.Int32(cfg.model_dim * 2)
                                src_res_va = (
                                    ag_inbox_slot_va
                                    + ag_res_base_off
                                    + fx.Int64(p)
                                    * fx.Int64(l_rows_i32)
                                    * fx.Int64(cfg.model_dim * 2)
                                )
                                dst_res_va = residual_out_va + fx.Int64(
                                    p_row_start
                                ) * fx.Int64(cfg.model_dim * 2)
                                src_res_rsrc = isa.buf_rsrc(src_res_va, p_res_bytes)
                                dst_res_rsrc = isa.buf_rsrc(dst_res_va, p_res_bytes)
                                off_r = base_off_b
                                while off_r + stride_b * fx.Int32(3) < p_res_bytes:
                                    r0 = isa.buf_load_v4i32(
                                        src_res_rsrc, off_r, 0, aux=isa.AUX_SYS
                                    )
                                    r1 = isa.buf_load_v4i32(
                                        src_res_rsrc,
                                        off_r + stride_b,
                                        0,
                                        aux=isa.AUX_SYS,
                                    )
                                    r2 = isa.buf_load_v4i32(
                                        src_res_rsrc,
                                        off_r + stride_b * fx.Int32(2),
                                        0,
                                        aux=isa.AUX_SYS,
                                    )
                                    r3 = isa.buf_load_v4i32(
                                        src_res_rsrc,
                                        off_r + stride_b * fx.Int32(3),
                                        0,
                                        aux=isa.AUX_SYS,
                                    )
                                    isa.wait_vmcnt(0)
                                    isa.buf_store_v4i32(
                                        r0, dst_res_rsrc, off_r, 0, aux=isa.AUX_SC1
                                    )
                                    isa.buf_store_v4i32(
                                        r1,
                                        dst_res_rsrc,
                                        off_r + stride_b,
                                        0,
                                        aux=isa.AUX_SC1,
                                    )
                                    isa.buf_store_v4i32(
                                        r2,
                                        dst_res_rsrc,
                                        off_r + stride_b * fx.Int32(2),
                                        0,
                                        aux=isa.AUX_SC1,
                                    )
                                    isa.buf_store_v4i32(
                                        r3,
                                        dst_res_rsrc,
                                        off_r + stride_b * fx.Int32(3),
                                        0,
                                        aux=isa.AUX_SC1,
                                    )
                                    off_r = off_r + stride_b4
                                while off_r < p_res_bytes:
                                    v4_r = isa.buf_load_v4i32(
                                        src_res_rsrc, off_r, 0, aux=isa.AUX_SYS
                                    )
                                    isa.wait_vmcnt(0)
                                    isa.buf_store_v4i32(
                                        v4_r, dst_res_rsrc, off_r, 0, aux=isa.AUX_SC1
                                    )
                                    off_r = off_r + stride_b

        next_slot = (epoch_i32 + fx.Int32(1)) & fx.Int32(1)
        next_ctrl_va = ctrl_va + fx.Int64(next_slot) * fx.Int64(
            cl.CTRL_WORDS_PER_SLOT * 4
        )
        clear_vecs = cl.CTRL_FULL_CLEAR_WORDS // 4
        next_ctrl_rsrc = isa.buf_rsrc(next_ctrl_va, cl.CTRL_FULL_CLEAR_WORDS * 4)
        z4 = fx.full(4, 0, fx.Int32)
        g_tid = wg_x * fx.Int32(cl.BLOCK_THREADS) + tid
        g_stride = grid_x * fx.Int32(cl.BLOCK_THREADS)
        idx = g_tid
        while idx < fx.Int32(clear_vecs):
            isa.buf_store_v4i32(
                z4, next_ctrl_rsrc, idx * fx.Int32(16), 0, aux=isa.AUX_SC1
            )
            idx = idx + g_stride

        isa.wait_vmcnt(0)
        if tid == fx.Int32(0):
            wg_done = isa.agent_atomic_add_i32(
                ctrl_slot_va + fx.Int64(cl.CTRL_ALL_DONE * 4), fx.Int32(1)
            )
            if (wg_done + fx.Int32(1)) == grid_x:
                isa.agent_st_u32(epoch_va, epoch_i32 + fx.Int32(1))
                isa.wait_vmcnt(0)

    @flyc.jit
    def _launch(
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        handles_va: fx.Int64,
        norm_weight_va: fx.Int64,
        out_va: fx.Int64,
        out_scale_va: fx.Int64,
        residual_out_va: fx.Int64,
        ctrl_va: fx.Int64,
        err_va: fx.Int64,
        epoch_va: fx.Int64,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        rank_i32: fx.Int32,
        eps_f32: fx.Float32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _ag_kernel(
            ipc_me_va,
            peer_ipc_tab_va,
            handles_va,
            norm_weight_va,
            out_va,
            out_scale_va,
            residual_out_va,
            ctrl_va,
            err_va,
            epoch_va,
            t_global_i32,
            l_rows_i32,
            valid_owner_rows_i32,
            valid_rows_per_rank_i32,
            rank_i32,
            eps_f32,
        ).launch(grid=(cl.NUM_CUS, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


_WAVE_SCAN_DPP = (
    (0x111, 0xF, True),
    (0x112, 0xF, True),
    (0x114, 0xF, True),
    (0x118, 0xF, True),
    (0x142, 0xA, False),
    (0x143, 0xC, False),
)


@flyc.jit
def _wave_incl_scan_i32(x: fx.Int32) -> fx.Int32:
    zero = fx.Int32(0).ir_value()
    cur = fx.Int32(x)
    for ctrl, row_mask, bound in _WAVE_SCAN_DPP:
        t = rocdl.update_dpp(T.i32, zero, cur.ir_value(), ctrl, row_mask, 0xF, bound)
        cur = cur + fx.Int32(t)
    return cur


@flyc.jit
def _lds_atomic_add_i32(lds_byte_addr_i32: fx.Int32, val_i32: fx.Int32) -> fx.Int32:
    ptr = fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 4), lds_byte_addr_i32
    )
    return fx.Int32(
        _llvm.AtomicRMWOp(
            _llvm.AtomicBinOp.add,
            fx.to_llvm_ptr(ptr),
            fx.Int32(val_i32).ir_value(),
            _llvm.AtomicOrdering.monotonic,
            syncscope="workgroup",
            alignment=4,
        ).result
    )


def _compile_build_tile_meta_kernel(
    e_loc: int,
    block_m_sort: int,
    bm_gemm1: int,
    gemm2_bm: int,
):
    """1-WG (512-thread) FlyDSL kernel building mgroup_tab, total_m_tiles, and GEMM2 metadata."""
    kname = f"gm_build_tile_meta_E{e_loc}_bs{block_m_sort}_g1{bm_gemm1}_g2{gemm2_bm}"
    mg_rep = max(1, bm_gemm1 // block_m_sort)
    mg_per_sort = max(1, block_m_sort // bm_gemm1)
    g2_rep = max(1, gemm2_bm // block_m_sort)
    g2_per_sort = max(1, block_m_sort // gemm2_bm)
    e_chunks = (e_loc + 511) // 512

    off_counts = 0
    off_offs = e_loc * 4
    off_offs_g1 = off_offs + (e_loc + 1) * 4
    off_offs_g2 = off_offs_g1 + (e_loc + 1) * 4
    off_act = off_offs_g2 + (e_loc + 1) * 4
    off_scan_w = off_act + e_loc * 4
    off_scan_a = off_scan_w + 32
    off_scan_g1 = off_scan_a + 32
    off_scan_g2 = off_scan_g1 + 32
    off_tot_c = off_scan_g2 + 32
    off_tot_a = off_tot_c + 4
    off_tot_g1 = off_tot_a + 4
    off_tot_g2 = off_tot_g1 + 4
    lds_bytes = off_tot_g2 + 16

    @fx.struct
    class SharedTileMeta:
        __annotations__ = {"arena": fx.Array[fx.Int8, lds_bytes, 16]}

    @flyc.kernel(name=kname, known_block_size=[cl.BLOCK_THREADS, 1, 1])
    def _meta_kernel(
        sorted_eids_va: fx.Int64,
        num_valid_ids_va: fx.Int64,
        mgroup_tab_va: fx.Int64,
        total_m_tiles_va: fx.Int64,
        exp_tile_offs_g2_va: fx.Int64,
        active_exps_g2_va: fx.Int64,
        num_active_exps_g2_va: fx.Int64,
        g2_mgroup_tab_va: fx.Int64,
        total_g2_tiles_va: fx.Int64,
        hit_bits_va: fx.Int64,
        t_in_i32: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(SharedTileMeta).peek()
        lds_base = fx.Int32(fx.ptrtoint(lds.arena.ptr))
        tid = fx.Int32(gpu.thread_id("x"))
        wave = tid >> fx.Int32(6)
        lane = tid & fx.Int32(63)

        # 0. Pre-zero ep_hit_mask[0..t_in_i32-1] when EP > 1 (fuses compact_ep_route zero launch)
        if (hit_bits_va != fx.Int64(0)) & (t_in_i32 > fx.Int32(0)):
            n_v4 = t_in_i32 >> fx.Int32(2)
            hb_rsrc = isa.buf_rsrc(hit_bits_va, t_in_i32 * fx.Int32(4))
            zero_v4 = fx.Vector.from_elements(
                [fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)], fx.Int32
            )
            z_v4 = tid
            while z_v4 < n_v4:
                isa.buf_store_v4i32(
                    zero_v4, hb_rsrc, z_v4 * fx.Int32(16), 0, aux=isa.AUX_NONE
                )
                z_v4 = z_v4 + fx.Int32(cl.BLOCK_THREADS)
            rem_t = (n_v4 << fx.Int32(2)) + tid
            if rem_t < t_in_i32:
                isa.agent_st_u32(
                    hit_bits_va + fx.Int64(rem_t) * fx.Int64(4), fx.Int32(0)
                )

        # 1. Zero counts[0..e_loc-1]
        idx = tid
        while idx < fx.Int32(e_loc):
            ce._lds_store_i32(
                lds_base + fx.Int32(off_counts) + idx * fx.Int32(4), fx.Int32(0)
            )
            idx = idx + fx.Int32(cl.BLOCK_THREADS)
        isa.s_barrier()

        # 2. Histogram sorted_eids[0..valid_sort_tiles-1]
        n_valid = isa._uni_i32(isa.agent_ld_u32(num_valid_ids_va))
        valid_sort_tiles = (n_valid + fx.Int32(block_m_sort - 1)) // fx.Int32(
            block_m_sort
        )
        t_i = tid
        while t_i < valid_sort_tiles:
            e = isa.agent_ld_u32(sorted_eids_va + fx.Int64(t_i) * fx.Int64(4))
            if (e >= fx.Int32(0)) & (e < fx.Int32(e_loc)):
                _lds_atomic_add_i32(
                    lds_base + fx.Int32(off_counts) + e * fx.Int32(4), fx.Int32(1)
                )
            t_i = t_i + fx.Int32(cl.BLOCK_THREADS)
        isa.s_barrier()

        # 3. Exclusive prefix sum of counts & active-expert compaction
        carry_c = fx.Int32(0)
        carry_a = fx.Int32(0)
        carry_g1 = fx.Int32(0)
        carry_g2 = fx.Int32(0)
        for ch in fx.range_constexpr(e_chunks):
            e_idx = fx.Int32(ch * cl.BLOCK_THREADS) + tid
            in_e = e_idx < fx.Int32(e_loc)
            c_val = (
                ce._lds_load_i32(lds_base + fx.Int32(off_counts) + e_idx * fx.Int32(4))
                if in_e
                else fx.Int32(0)
            )
            a_val = (c_val > fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
            g1_val = (
                ((c_val + fx.Int32(mg_rep - 1)) // fx.Int32(mg_rep))
                if fx.const_expr(bm_gemm1 > block_m_sort)
                else (c_val * fx.Int32(mg_per_sort))
            )
            g2_val = (
                ((c_val + fx.Int32(g2_rep - 1)) // fx.Int32(g2_rep))
                if fx.const_expr(gemm2_bm > block_m_sort)
                else (c_val * fx.Int32(g2_per_sort))
            )
            c_incl = _wave_incl_scan_i32(c_val)
            a_incl = _wave_incl_scan_i32(a_val)
            g1_incl = _wave_incl_scan_i32(g1_val)
            g2_incl = _wave_incl_scan_i32(g2_val)
            if lane == fx.Int32(63):
                ce._lds_store_i32(
                    lds_base + fx.Int32(off_scan_w) + wave * fx.Int32(4), c_incl
                )
                ce._lds_store_i32(
                    lds_base + fx.Int32(off_scan_a) + wave * fx.Int32(4), a_incl
                )
                ce._lds_store_i32(
                    lds_base + fx.Int32(off_scan_g1) + wave * fx.Int32(4), g1_incl
                )
                ce._lds_store_i32(
                    lds_base + fx.Int32(off_scan_g2) + wave * fx.Int32(4), g2_incl
                )
            isa.s_barrier()
            if wave == fx.Int32(0):
                wc = (
                    ce._lds_load_i32(
                        lds_base + fx.Int32(off_scan_w) + lane * fx.Int32(4)
                    )
                    if lane < fx.Int32(8)
                    else fx.Int32(0)
                )
                wa = (
                    ce._lds_load_i32(
                        lds_base + fx.Int32(off_scan_a) + lane * fx.Int32(4)
                    )
                    if lane < fx.Int32(8)
                    else fx.Int32(0)
                )
                wg1 = (
                    ce._lds_load_i32(
                        lds_base + fx.Int32(off_scan_g1) + lane * fx.Int32(4)
                    )
                    if lane < fx.Int32(8)
                    else fx.Int32(0)
                )
                wg2 = (
                    ce._lds_load_i32(
                        lds_base + fx.Int32(off_scan_g2) + lane * fx.Int32(4)
                    )
                    if lane < fx.Int32(8)
                    else fx.Int32(0)
                )
                wc_i = _wave_incl_scan_i32(wc)
                wa_i = _wave_incl_scan_i32(wa)
                wg1_i = _wave_incl_scan_i32(wg1)
                wg2_i = _wave_incl_scan_i32(wg2)
                if lane < fx.Int32(8):
                    ce._lds_store_i32(
                        lds_base + fx.Int32(off_scan_w) + lane * fx.Int32(4), wc_i - wc
                    )
                    ce._lds_store_i32(
                        lds_base + fx.Int32(off_scan_a) + lane * fx.Int32(4), wa_i - wa
                    )
                    ce._lds_store_i32(
                        lds_base + fx.Int32(off_scan_g1) + lane * fx.Int32(4),
                        wg1_i - wg1,
                    )
                    ce._lds_store_i32(
                        lds_base + fx.Int32(off_scan_g2) + lane * fx.Int32(4),
                        wg2_i - wg2,
                    )
                if lane == fx.Int32(7):
                    ce._lds_store_i32(lds_base + fx.Int32(off_tot_c), wc_i)
                    ce._lds_store_i32(lds_base + fx.Int32(off_tot_a), wa_i)
                    ce._lds_store_i32(lds_base + fx.Int32(off_tot_g1), wg1_i)
                    ce._lds_store_i32(lds_base + fx.Int32(off_tot_g2), wg2_i)
            isa.s_barrier()
            w_off_c = ce._lds_load_i32(
                lds_base + fx.Int32(off_scan_w) + wave * fx.Int32(4)
            )
            w_off_a = ce._lds_load_i32(
                lds_base + fx.Int32(off_scan_a) + wave * fx.Int32(4)
            )
            w_off_g1 = ce._lds_load_i32(
                lds_base + fx.Int32(off_scan_g1) + wave * fx.Int32(4)
            )
            w_off_g2 = ce._lds_load_i32(
                lds_base + fx.Int32(off_scan_g2) + wave * fx.Int32(4)
            )
            c_excl = (c_incl - c_val) + w_off_c + carry_c
            a_excl = (a_incl - a_val) + w_off_a + carry_a
            g1_excl = (g1_incl - g1_val) + w_off_g1 + carry_g1
            g2_excl = (g2_incl - g2_val) + w_off_g2 + carry_g2
            if in_e:
                ce._lds_store_i32(
                    lds_base + fx.Int32(off_offs) + e_idx * fx.Int32(4), c_excl
                )
                ce._lds_store_i32(
                    lds_base + fx.Int32(off_offs_g1) + e_idx * fx.Int32(4), g1_excl
                )
                ce._lds_store_i32(
                    lds_base + fx.Int32(off_offs_g2) + e_idx * fx.Int32(4), g2_excl
                )
                if a_val != fx.Int32(0):
                    ce._lds_store_i32(
                        lds_base + fx.Int32(off_act) + a_excl * fx.Int32(4), e_idx
                    )
            carry_c = carry_c + ce._lds_load_i32(lds_base + fx.Int32(off_tot_c))
            carry_a = carry_a + ce._lds_load_i32(lds_base + fx.Int32(off_tot_a))
            carry_g1 = carry_g1 + ce._lds_load_i32(lds_base + fx.Int32(off_tot_g1))
            carry_g2 = carry_g2 + ce._lds_load_i32(lds_base + fx.Int32(off_tot_g2))
            isa.s_barrier()

        if tid == fx.Int32(0):
            ce._lds_store_i32(
                lds_base + fx.Int32(off_offs) + fx.Int32(e_loc * 4), carry_c
            )
            ce._lds_store_i32(
                lds_base + fx.Int32(off_offs_g1) + fx.Int32(e_loc * 4), carry_g1
            )
            ce._lds_store_i32(
                lds_base + fx.Int32(off_offs_g2) + fx.Int32(e_loc * 4), carry_g2
            )
            isa.agent_st_u32(num_active_exps_g2_va, carry_a)
            isa.agent_st_u32(total_m_tiles_va, carry_g1)
            isa.agent_st_u32(total_g2_tiles_va, carry_g2)
        isa.s_barrier()

        # 4. Write exp_tile_offs_g2[0..e_loc] and active_exps_g2[0..carry_a-1]
        idx = tid
        while idx <= fx.Int32(e_loc):
            o_val = ce._lds_load_i32(
                lds_base + fx.Int32(off_offs_g2) + idx * fx.Int32(4)
            )
            isa.agent_st_u32(exp_tile_offs_g2_va + fx.Int64(idx) * fx.Int64(4), o_val)
            idx = idx + fx.Int32(cl.BLOCK_THREADS)

        idx = tid
        while idx < carry_a:
            ae = ce._lds_load_i32(lds_base + fx.Int32(off_act) + idx * fx.Int32(4))
            isa.agent_st_u32(active_exps_g2_va + fx.Int64(idx) * fx.Int64(4), ae)
            idx = idx + fx.Int32(cl.BLOCK_THREADS)

        # 5. Write flat mgroup_tab[0..total_mg-1, 4] and g2_mgroup_tab[0..total_g2-1, 4]
        mg_rsrc = isa.buf_rsrc(mgroup_tab_va, 0x7FFFF000)
        g2_mg_rsrc = isa.buf_rsrc(g2_mgroup_tab_va, 0x7FFFF000)
        a_i = tid
        while a_i < carry_a:
            e = ce._lds_load_i32(lds_base + fx.Int32(off_act) + a_i * fx.Int32(4))
            t0 = ce._lds_load_i32(lds_base + fx.Int32(off_offs) + e * fx.Int32(4))
            t1 = ce._lds_load_i32(
                lds_base + fx.Int32(off_offs) + (e + fx.Int32(1)) * fx.Int32(4)
            )
            m_row_start = t0 * fx.Int32(block_m_sort)
            row_end = t1 * fx.Int32(block_m_sort)
            mg0 = ce._lds_load_i32(lds_base + fx.Int32(off_offs_g1) + e * fx.Int32(4))
            mg1 = ce._lds_load_i32(
                lds_base + fx.Int32(off_offs_g1) + (e + fx.Int32(1)) * fx.Int32(4)
            )
            n_mg = mg1 - mg0
            g_loc = fx.Int32(0)
            while g_loc < n_mg:
                v4 = fx.Vector.from_elements(
                    [
                        e,
                        m_row_start + g_loc * fx.Int32(bm_gemm1),
                        row_end,
                        fx.Int32(0),
                    ],
                    fx.Int32,
                )
                isa.buf_store_v4i32(
                    v4, mg_rsrc, (mg0 + g_loc) * fx.Int32(16), 0, aux=isa.AUX_SC1
                )
                g_loc = g_loc + fx.Int32(1)

            g2_0 = ce._lds_load_i32(lds_base + fx.Int32(off_offs_g2) + e * fx.Int32(4))
            g2_1 = ce._lds_load_i32(
                lds_base + fx.Int32(off_offs_g2) + (e + fx.Int32(1)) * fx.Int32(4)
            )
            n_g2 = g2_1 - g2_0
            g2_loc = fx.Int32(0)
            while g2_loc < n_g2:
                v4_g2 = fx.Vector.from_elements(
                    [
                        e,
                        m_row_start + g2_loc * fx.Int32(gemm2_bm),
                        row_end,
                        fx.Int32(0),
                    ],
                    fx.Int32,
                )
                isa.buf_store_v4i32(
                    v4_g2,
                    g2_mg_rsrc,
                    (g2_0 + g2_loc) * fx.Int32(16),
                    0,
                    aux=isa.AUX_SC1,
                )
                g2_loc = g2_loc + fx.Int32(1)
            a_i = a_i + fx.Int32(cl.BLOCK_THREADS)

    @flyc.jit
    def _launch(
        sorted_eids_va: fx.Int64,
        num_valid_ids_va: fx.Int64,
        mgroup_tab_va: fx.Int64,
        total_m_tiles_va: fx.Int64,
        exp_tile_offs_g2_va: fx.Int64,
        active_exps_g2_va: fx.Int64,
        num_active_exps_g2_va: fx.Int64,
        g2_mgroup_tab_va: fx.Int64,
        total_g2_tiles_va: fx.Int64,
        hit_bits_va: fx.Int64,
        t_in_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _meta_kernel(
            sorted_eids_va,
            num_valid_ids_va,
            mgroup_tab_va,
            total_m_tiles_va,
            exp_tile_offs_g2_va,
            active_exps_g2_va,
            num_active_exps_g2_va,
            g2_mgroup_tab_va,
            total_g2_tiles_va,
            hit_bits_va,
            t_in_i32,
        ).launch(grid=(1, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


def _compile_compact_ep_route_kernels(topk: int):
    """Compile zero-alloc FlyDSL bitmask+ctpop kernels for (tok_part_off, route_dst_row)."""
    if topk > 32:
        raise ValueError(f"Bitmask compact_ep_route requires topk <= 32, got {topk}")

    @flyc.kernel(
        name=f"gm_ep_route_mark_k{topk}", known_block_size=[cl.BLOCK_THREADS, 1, 1]
    )
    def _mark_kernel(
        sorted_ids_va: fx.Int64,
        num_valid_ids_va: fx.Int64,
        hit_bits_va: fx.Int64,
        t_in_i32: fx.Int32,
    ):
        g_tid = fx.Int32(gpu.block_id("x")) * fx.Int32(cl.BLOCK_THREADS) + fx.Int32(
            gpu.thread_id("x")
        )
        g_stride = fx.Int32(gpu.grid_dim.x) * fx.Int32(cl.BLOCK_THREADS)
        n_valid = isa._uni_i32(isa.agent_ld_u32(num_valid_ids_va))
        idx = g_tid
        while idx < n_valid:
            sid = isa.agent_ld_u32(sorted_ids_va + fx.Int64(idx) * fx.Int64(4))
            tok = sid & fx.Int32(0xFFFFFF)
            slot = (sid >> fx.Int32(24)) & fx.Int32(0xFF)
            if (
                (tok >= fx.Int32(0))
                & (tok < t_in_i32)
                & (slot >= fx.Int32(0))
                & (slot < fx.Int32(topk))
            ):
                isa.agent_atomic_or_i32(
                    hit_bits_va + fx.Int64(tok) * fx.Int64(4),
                    fx.Int32(1) << slot,
                )
            idx = idx + g_stride

    @flyc.jit
    def _launch_mark(
        sorted_ids_va: fx.Int64,
        num_valid_ids_va: fx.Int64,
        hit_bits_va: fx.Int64,
        t_in_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _mark_kernel(sorted_ids_va, num_valid_ids_va, hit_bits_va, t_in_i32).launch(
            grid=(cl.NUM_CUS, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream
        )

    @fx.struct
    class SharedScan:
        __annotations__ = {"arena": fx.Array[fx.Int8, 64, 16]}

    @flyc.kernel(
        name=f"gm_ep_route_scan_k{topk}", known_block_size=[cl.BLOCK_THREADS, 1, 1]
    )
    def _scan_kernel(
        hit_bits_va: fx.Int64,
        tok_part_off_va: fx.Int64,
        t_in_i32: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(SharedScan).peek()
        lds_base = fx.Int32(fx.ptrtoint(lds.arena.ptr))
        tid = fx.Int32(gpu.thread_id("x"))
        wave = tid >> fx.Int32(6)
        lane = tid & fx.Int32(63)
        if tid == fx.Int32(0):
            isa.agent_st_u32(tok_part_off_va, fx.Int32(0))
        hb_rsrc = isa.buf_rsrc(hit_bits_va, t_in_i32 * fx.Int32(4))
        running = fx.Int32(0)
        base_t = fx.Int32(0)
        while base_t < t_in_i32:
            t4 = base_t + tid * fx.Int32(4)
            c0 = fx.Int32(0)
            c1 = fx.Int32(0)
            c2 = fx.Int32(0)
            c3 = fx.Int32(0)
            if t4 + fx.Int32(4) <= t_in_i32:
                v4_m = isa.buf_load_v4i32(hb_rsrc, t4 * fx.Int32(4), 0, aux=isa.AUX_NONE)
                isa.wait_vmcnt(0)
                c0 = isa.ctpop_i32(fx.Int32(v4_m[0]))
                c1 = isa.ctpop_i32(fx.Int32(v4_m[1]))
                c2 = isa.ctpop_i32(fx.Int32(v4_m[2]))
                c3 = isa.ctpop_i32(fx.Int32(v4_m[3]))
            else:
                if t4 < t_in_i32:
                    c0 = isa.ctpop_i32(
                        isa.agent_ld_u32(hit_bits_va + fx.Int64(t4) * fx.Int64(4))
                    )
                if (t4 + fx.Int32(1)) < t_in_i32:
                    c1 = isa.ctpop_i32(
                        isa.agent_ld_u32(
                            hit_bits_va + fx.Int64(t4 + fx.Int32(1)) * fx.Int64(4)
                        )
                    )
                if (t4 + fx.Int32(2)) < t_in_i32:
                    c2 = isa.ctpop_i32(
                        isa.agent_ld_u32(
                            hit_bits_va + fx.Int64(t4 + fx.Int32(2)) * fx.Int64(4)
                        )
                    )
                if (t4 + fx.Int32(3)) < t_in_i32:
                    c3 = isa.ctpop_i32(
                        isa.agent_ld_u32(
                            hit_bits_va + fx.Int64(t4 + fx.Int32(3)) * fx.Int64(4)
                        )
                    )
            c_tot = c0 + c1 + c2 + c3
            c_incl = _wave_incl_scan_i32(c_tot)
            if lane == fx.Int32(63):
                ce._lds_store_i32(lds_base + wave * fx.Int32(4), c_incl)
            isa.s_barrier()
            if wave == fx.Int32(0):
                wc = (
                    ce._lds_load_i32(lds_base + lane * fx.Int32(4))
                    if lane < fx.Int32(8)
                    else fx.Int32(0)
                )
                wc_i = _wave_incl_scan_i32(wc)
                if lane < fx.Int32(8):
                    ce._lds_store_i32(lds_base + lane * fx.Int32(4), wc_i - wc)
                if lane == fx.Int32(7):
                    ce._lds_store_i32(lds_base + fx.Int32(32), wc_i)
            isa.s_barrier()
            w_off = ce._lds_load_i32(lds_base + wave * fx.Int32(4))
            p0 = running + w_off + (c_incl - c_tot)
            s0 = p0 + c0
            s1 = s0 + c1
            s2 = s1 + c2
            s3 = s2 + c3
            if t4 < t_in_i32:
                isa.agent_st_u32(
                    tok_part_off_va + fx.Int64(t4 + fx.Int32(1)) * fx.Int64(4), s0
                )
            if (t4 + fx.Int32(1)) < t_in_i32:
                isa.agent_st_u32(
                    tok_part_off_va + fx.Int64(t4 + fx.Int32(2)) * fx.Int64(4), s1
                )
            if (t4 + fx.Int32(2)) < t_in_i32:
                isa.agent_st_u32(
                    tok_part_off_va + fx.Int64(t4 + fx.Int32(3)) * fx.Int64(4), s2
                )
            if (t4 + fx.Int32(3)) < t_in_i32:
                isa.agent_st_u32(
                    tok_part_off_va + fx.Int64(t4 + fx.Int32(4)) * fx.Int64(4), s3
                )
            running = running + ce._lds_load_i32(lds_base + fx.Int32(32))
            isa.s_barrier()
            base_t = base_t + fx.Int32(cl.BLOCK_THREADS * 4)

    @flyc.jit
    def _launch_scan(
        hit_bits_va: fx.Int64,
        tok_part_off_va: fx.Int64,
        t_in_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _scan_kernel(hit_bits_va, tok_part_off_va, t_in_i32).launch(
            grid=(1, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream
        )

    @flyc.kernel(
        name=f"gm_ep_route_write_k{topk}", known_block_size=[cl.BLOCK_THREADS, 1, 1]
    )
    def _write_kernel(
        sorted_ids_va: fx.Int64,
        num_valid_ids_va: fx.Int64,
        hit_bits_va: fx.Int64,
        tok_part_off_va: fx.Int64,
        route_dst_row_va: fx.Int64,
        t_in_i32: fx.Int32,
        block_m_sort_i32: fx.Int32,
    ):
        g_tid = fx.Int32(gpu.block_id("x")) * fx.Int32(cl.BLOCK_THREADS) + fx.Int32(
            gpu.thread_id("x")
        )
        g_stride = fx.Int32(gpu.grid_dim.x) * fx.Int32(cl.BLOCK_THREADS)
        n_valid = isa._uni_i32(isa.agent_ld_u32(num_valid_ids_va))
        n_pad = (
            (n_valid + block_m_sort_i32 - fx.Int32(1)) // block_m_sort_i32
        ) * block_m_sort_i32
        idx = g_tid
        while idx < n_pad:
            dst = fx.Int32(-1)
            if idx < n_valid:
                sid = isa.agent_ld_u32(sorted_ids_va + fx.Int64(idx) * fx.Int64(4))
                tok = sid & fx.Int32(0xFFFFFF)
                slot = (sid >> fx.Int32(24)) & fx.Int32(0xFF)
                if (
                    (tok >= fx.Int32(0))
                    & (tok < t_in_i32)
                    & (slot >= fx.Int32(0))
                    & (slot < fx.Int32(topk))
                ):
                    base_r = isa.agent_ld_u32(
                        tok_part_off_va + fx.Int64(tok) * fx.Int64(4)
                    )
                    mask = isa.agent_ld_u32(hit_bits_va + fx.Int64(tok) * fx.Int64(4))
                    slot_mask = (fx.Int32(1) << slot) - fx.Int32(1)
                    loc_r = isa.ctpop_i32(mask & slot_mask)
                    dst = base_r + loc_r
            isa.agent_st_u32(route_dst_row_va + fx.Int64(idx) * fx.Int64(4), dst)
            idx = idx + g_stride

    @flyc.jit
    def _launch_write(
        sorted_ids_va: fx.Int64,
        num_valid_ids_va: fx.Int64,
        hit_bits_va: fx.Int64,
        tok_part_off_va: fx.Int64,
        route_dst_row_va: fx.Int64,
        t_in_i32: fx.Int32,
        block_m_sort_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _write_kernel(
            sorted_ids_va,
            num_valid_ids_va,
            hit_bits_va,
            tok_part_off_va,
            route_dst_row_va,
            t_in_i32,
            block_m_sort_i32,
        ).launch(grid=(cl.NUM_CUS, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream)

    f_mark = isa.fast_launcher(_launch_mark)
    f_scan = isa.fast_launcher(_launch_scan)
    f_write = isa.fast_launcher(_launch_write)

    def _run_compact_ep_route(
        sorted_ids_va: int,
        num_valid_ids_va: int,
        hit_bits_va: int,
        tok_part_off_va: int,
        route_dst_row_va: int,
        t_in: int,
        block_m_sort: int,
        stream,
    ) -> None:
        f_mark(sorted_ids_va, num_valid_ids_va, hit_bits_va, t_in, stream=stream)
        f_scan(hit_bits_va, tok_part_off_va, t_in, stream=stream)
        f_write(
            sorted_ids_va,
            num_valid_ids_va,
            hit_bits_va,
            tok_part_off_va,
            route_dst_row_va,
            t_in,
            block_m_sort,
            stream=stream,
        )

    return _run_compact_ep_route


def _can_use_fused_lds_h(
    model_dim: int,
    inter_dim_loc: int,
    e_loc: int,
    a_dtype: str,
    w1_dtype: str,
    h_dtype: str,
    w2_dtype: str,
    p_dtype: str,
    act: str,
    world: int,
) -> bool:
    if inter_dim_loc > 384:
        return False
    g1_cfg = g1.Gemm1Config(
        model_dim=model_dim,
        inter_dim_loc=inter_dim_loc,
        num_experts_loc=e_loc,
        a_dtype=a_dtype,
        w1_dtype=w1_dtype,
        h_dtype=h_dtype,
        act=act,
        tile_mode="small_m",
        world=world,
    )
    g2_cfg = g2.Gemm2Config(
        model_dim=model_dim,
        inter_dim_loc=inter_dim_loc,
        num_experts_loc=e_loc,
        topk=1,
        bd_win=model_dim,
        h_dtype=h_dtype,
        w2_dtype=w2_dtype,
        p_dtype=p_dtype,
        mode="long_k_pingpong",
        bm_total=32,
    )
    total_lds, _, _, _ = _compute_fused_lds_h_layout(g1_cfg, g2_cfg)
    return total_lds <= cl.MAX_LDS_BYTES


def _can_use_fuse_w0_on_p1(
    model_dim: int,
    inter_dim_loc: int,
    e_loc: int,
    a_dtype: str,
    w1_dtype: str,
    h_dtype: str,
    w2_dtype: str,
    p_dtype: str,
    act: str,
    world: int,
    bd_w0: int,
    ep_size: int,
) -> bool:
    if inter_dim_loc > 384 or e_loc > 64:
        return False
    g1_cfg = g1.Gemm1Config(
        model_dim=model_dim,
        inter_dim_loc=inter_dim_loc,
        num_experts_loc=e_loc,
        a_dtype=a_dtype,
        w1_dtype=w1_dtype,
        h_dtype=h_dtype,
        act=act,
        tile_mode=("auto" if inter_dim_loc >= 768 else "l2_sweep"),
        world=world,
    )
    bm_gemm1 = g1.resolve_tile_params(g1_cfg)["bm_total"]
    g2_w0_cfg = g2.Gemm2Config(
        model_dim=model_dim,
        inter_dim_loc=inter_dim_loc,
        num_experts_loc=e_loc,
        topk=1,
        bd_win=bd_w0,
        h_dtype=h_dtype,
        w2_dtype=w2_dtype,
        p_dtype=p_dtype,
        mode="long_k_pingpong",
        bm_total=bm_gemm1,
        compact_partials=(ep_size > 1),
    )
    total_lds, _, _, _ = _compute_fused_lds_h_layout(g1_cfg, g2_w0_cfg)
    return total_lds <= cl.MAX_LDS_BYTES


def _compile_grandpipe_persistent_wrapper(
    gemm1_cfg: g1.Gemm1Config,
    gemm2_cfg: g2.Gemm2Config,
    comb_cfg: ce.CombineEpiConfig,
    disp_slot0_off: int,
    disp_slot_bytes: int,
    comb_slot0_off: int,
    comb_slot_bytes: int,
    ag_slot0_off: int,
    ag_slot_bytes: int,
    *,
    k_gemm2: int,
    dense_mode: bool,
    g_exp: int,
    pipelined_owner_reduce: bool,
    band_pipelined_ag: bool,
    prenorm_win_int4_ag: bool = False,
):
    """Single-launch persistent GrandPipe (Phase 0 unpack -> Phase 1 G1 -> Phase 2 P2 -> Phase 3 Epi+AG)."""
    g1_lds = g1.compute_gemm1_lds_bytes(gemm1_cfg)
    g2_lds = g2.compute_lds_bytes(gemm2_cfg)
    epi_lds = ce.combine_epi_lds_bytes(comb_cfg) + (
        ((cl.WAVES_PER_WG * ce._INT4_LDS_STRIDE_PER_WAVE + 15) // 16) * 16
        if band_pipelined_ag
        else 0
    )
    lds_bytes = max(g1_lds, g2_lds, epi_lds)
    lds_dwords = (lds_bytes + 3) // 4
    mode = g2.resolve_gemm2_mode(gemm2_cfg)
    fuse_ag = (
        (comb_cfg.world > 1)
        and (not comb_cfg.output_sp)
        and (not comb_cfg.compress_ag_int4)
        and (not band_pipelined_ag)
        and (not prenorm_win_int4_ag)
    )
    direct_raw_bf16_pipe = (
        pipelined_owner_reduce
        and (comb_cfg.epi_mode == "raw_bf16")
        and (comb_cfg.out_dtype == "bf16")
    )
    scale_row_bytes = (
        comb_cfg.model_dim // 32 if comb_cfg.out_dtype in ("fp8", "fp4") else 0
    )
    n_prod = k_gemm2 * cl.XCD_COUNT
    n_cons = (cl.CUS_PER_XCD - k_gemm2) * cl.XCD_COUNT
    win_widths = (
        comb_cfg.windows
        if comb_cfg.windows is not None
        else (comb_cfg.bd_win,) * comb_cfg.n_win
    )
    kname = (
        f"gm_grandpipe_{mode}_D{gemm1_cfg.model_dim}_I{gemm1_cfg.inter_dim_loc}"
        f"_E{gemm1_cfg.num_experts_loc}_W{comb_cfg.world}_{gemm1_cfg.a_dtype}{gemm1_cfg.w1_dtype}"
        f"_{gemm1_cfg.h_dtype}{gemm2_cfg.w2_dtype}_{gemm2_cfg.p_dtype}_{comb_cfg.wire_format}"
        f"_k{k_gemm2}_dm{int(dense_mode)}_g{g_exp}_por{int(pipelined_owner_reduce)}"
        f"_bpag{int(band_pipelined_ag)}_pw4{int(prenorm_win_int4_ag)}_{comb_cfg.epi_mode}_{comb_cfg.out_dtype}"
        f"_isp{int(comb_cfg.input_sp)}_osp{int(comb_cfg.output_sp)}_c4{int(comb_cfg.compress_ag_int4)}"
    )

    @flyc.kernel(name=kname, known_block_size=[cl.BLOCK_THREADS, 1, 1])
    def _grandpipe_kernel(
        ctx_ptrs_va: fx.Int64,
        xq_va: fx.Int64,
        xs_va: fx.Int64,
        w1_va: fx.Int64,
        w1s_va: fx.Int64,
        w2_va: fx.Int64,
        w2s_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        mgroup_tab_va: fx.Int64,
        total_m_tiles_va: fx.Int64,
        exp_tile_offs_va: fx.Int64,
        active_exps_va: fx.Int64,
        num_active_exps_va: fx.Int64,
        disp_send_idx_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        ctrl_va: fx.Int64,
        ipc_me_va: fx.Int64,
        epoch_va: fx.Int64,
        out_va: fx.Int64,
        out_scale_va: fx.Int64,
        residual_va: fx.Int64,
        residual_out_va: fx.Int64,
        norm_weight_va: fx.Int64,
        t_in_i32: fx.Int32,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        m_partial_rows_i32: fx.Int32,
        max_tiles_g1_i32: fx.Int32,
        xq_b_i32: fx.Int32,
        xs_b_i32: fx.Int32,
        rank_i32: fx.Int32,
        use_route_i32: fx.Int32,
        use_s8_i32: fx.Int32,
        situ_beta1: fx.Float32,
        situ_beta2: fx.Float32,
        clamp_limit: fx.Float32,
        eps_f32: fx.Float32,
    ):
        @fx.struct
        class SharedGP:
            buf: fx.Array[fx.Int32, lds_dwords]

        lds = (
            fx.SharedAllocator()
            .allocate(SharedGP)
            .buf.peek()
            .view(fx.make_layout(lds_dwords, 1))
        )
        lds_base = fx.Int32(fx.ptrtoint(fx.get_iter(lds)))

        def _cptr(idx: int) -> fx.Int64:
            return isa._uni_i64(isa.agent_ld_u64(ctx_ptrs_va + fx.Int64(idx * 8)))

        def _win_col_off_and_bd(w_idx: fx.Int32) -> tuple[fx.Int32, fx.Int32]:
            if fx.const_expr(len(set(win_widths)) == 1):
                return w_idx * fx.Int32(win_widths[0]), fx.Int32(win_widths[0])
            col_off = fx.Int32(0)
            bd_w = fx.Int32(win_widths[0])
            cur_off = 0
            for wi, w_val in enumerate(win_widths):
                is_w = w_idx == fx.Int32(wi)
                col_off = is_w.select(fx.Int32(cur_off), col_off)
                bd_w = is_w.select(fx.Int32(w_val), bd_w)
                cur_off += w_val
            return col_off, bd_w

        tid = fx.Int32(gpu.thread_id("x"))
        wg_x = fx.Int32(gpu.block_id("x"))
        grid_x = fx.Int32(gpu.grid_dim.x)
        epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
        slot = epoch_i32 & fx.Int32(1)
        ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(cl.CTRL_WORDS_PER_SLOT * 4)

        # Sequential opaque phases (no back-edge -> zero cross-phase register live ranges)
        if isa.opaque_vgpr_i32(fx.Int32(0), side_effects=True) == fx.Int32(0):
            # Phase 0: Input (xq, xs) unpack from disp_inbox -> cached recv bufs
                if fx.const_expr(comb_cfg.world > 1 and comb_cfg.input_sp):
                    wave_in_wg = tid // fx.Int32(64)
                    lane = tid % fx.Int32(64)
                    err_va = _cptr(16)
                    wait_sub = 0 if dense_mode else (g_exp - 1)
                    if wave_in_wg == fx.Int32(0):
                        sdma.wait_ipc_flags_sys(
                            ipc_me_va,
                            cl.PH_DISP_DATA,
                            wait_sub,
                            rank_i32,
                            epoch_i32,
                            comb_cfg.world,
                            lane,
                            err_va,
                            include_self=False,
                        )
                    isa.s_barrier()
                    disp_slot_va = (
                        ipc_me_va
                        + fx.Int64(disp_slot0_off)
                        + fx.Int64(slot) * fx.Int64(disp_slot_bytes)
                    )
                    total_rows = fx.Int32(comb_cfg.world) * l_rows_i32
                    w_l_rows = fx.Int64(total_rows)
                    xs_src_base = disp_slot_va + w_l_rows * fx.Int64(xq_b_i32)
                    disp_peer_counts_va = (
                        fx.Int64(0) if dense_mode else _cptr(12)
                    )
                    eff_lim_base = (
                        valid_rows_per_rank_i32 if dense_mode else l_rows_i32
                    )
                    g_tid = wg_x * fx.Int32(cl.BLOCK_THREADS) + tid
                    g_stride = grid_x * fx.Int32(cl.BLOCK_THREADS)

                    xq_v4 = xq_b_i32 >> fx.Int32(4)
                    total_xq_v4 = total_rows * xq_v4
                    xq_src_rsrc = isa.buf_rsrc(disp_slot_va, w_l_rows * fx.Int64(xq_b_i32))
                    xq_dst_rsrc = isa.buf_rsrc(xq_va, w_l_rows * fx.Int64(xq_b_i32))
                    k_xq = g_tid
                    while k_xq < total_xq_v4:
                        row_xq = k_xq // xq_v4
                        b_xq = row_xq // l_rows_i32
                        r_xq = row_xq % l_rows_i32
                        lim_xq = eff_lim_base
                        if disp_peer_counts_va != fx.Int64(0):
                            lim_xq = isa.agent_ld_u32(
                                disp_peer_counts_va + fx.Int64(b_xq) * fx.Int64(4)
                            )
                        if r_xq < lim_xq:
                            v4_xq = isa.buf_load_v4i32(
                                xq_src_rsrc, k_xq * fx.Int32(16), 0, aux=isa.AUX_SYS
                            )
                            isa.buf_store_v4i32(
                                v4_xq, xq_dst_rsrc, k_xq * fx.Int32(16), 0, aux=isa.AUX_SC1
                            )
                        k_xq = k_xq + g_stride

                    xs_v4 = xs_b_i32 >> fx.Int32(4)
                    total_xs_v4 = total_rows * xs_v4
                    xs_src_rsrc = isa.buf_rsrc(xs_src_base, w_l_rows * fx.Int64(xs_b_i32))
                    xs_dst_rsrc = isa.buf_rsrc(xs_va, w_l_rows * fx.Int64(xs_b_i32))
                    k_xs = g_tid
                    while k_xs < total_xs_v4:
                        row_xs = k_xs // xs_v4
                        b_xs = row_xs // l_rows_i32
                        r_xs = row_xs % l_rows_i32
                        lim_xs = eff_lim_base
                        if disp_peer_counts_va != fx.Int64(0):
                            lim_xs = isa.agent_ld_u32(
                                disp_peer_counts_va + fx.Int64(b_xs) * fx.Int64(4)
                            )
                        if r_xs < lim_xs:
                            v4_xs = isa.buf_load_v4i32(
                                xs_src_rsrc, k_xs * fx.Int32(16), 0, aux=isa.AUX_SYS
                            )
                            isa.buf_store_v4i32(
                                v4_xs, xs_dst_rsrc, k_xs * fx.Int32(16), 0, aux=isa.AUX_SC1
                            )
                        k_xs = k_xs + g_stride
                    _grid_barrier_256(ctrl_slot_va, tid, word_offset=cl.CTRL_UNPACK_DONE)

        rocdl.sched_barrier(0)
        # Phase 1: GEMM1 + Act + H Quant -> L2 flush + grid barrier + L1/L2 inv
        if isa.opaque_vgpr_i32(fx.Int32(1), side_effects=True) == fx.Int32(1):
                g1.emit_gemm1_8w_body(
                    lds_base,
                    xq_va,
                    xs_va,
                    w1_va,
                    w1s_va,
                    _cptr(2),
                    sorted_eids_va,
                    mgroup_tab_va,
                    total_m_tiles_va,
                    _cptr(0),
                    _cptr(1),
                    ctrl_va,
                    ipc_me_va,
                    _cptr(16),
                    t_in_i32,
                    max_tiles_g1_i32,
                    rank_i32,
                    epoch_i32,
                    situ_beta1,
                    situ_beta2,
                    clamp_limit,
                    cfg=gemm1_cfg,
                )
                _grid_barrier_256(
                    ctrl_slot_va, tid, word_offset=cl.CTRL_G1_DONE, flush_l2=False
                )

        rocdl.sched_barrier(0)
        # Phase 2: Persistent Windowed GEMM2 || ksum/RS (+ owner_reduce for w < n_win - 1)
        if isa.opaque_vgpr_i32(fx.Int32(2), side_effects=True) == fx.Int32(2):
                slot_in_xcd = wg_x // fx.Int32(cl.XCD_COUNT)
                p_out_0_va = _cptr(6)
                p_out_1_va = _cptr(7)
                s8_out_0_va = _cptr(8) if use_s8_i32 != fx.Int32(0) else fx.Int64(0)
                s8_out_1_va = _cptr(9) if use_s8_i32 != fx.Int32(0) else fx.Int64(0)
                tok_part_off_va = (
                    _cptr(10) if use_route_i32 != fx.Int32(0) else fx.Int64(0)
                )
                disp_recv_order_va = _cptr(11)
                disp_peer_counts_va = _cptr(12)
                send_buf_va = _cptr(13)
                peer_ipc_tab_va = _cptr(14)
                handles_va = _cptr(15)
                err_va = _cptr(16)
                relay_bounce_tab_va = _cptr(17)
                relay_poll_tab_va = _cptr(18)
                l_rows_u = l_rows_i32 // fx.Int32(comb_cfg.wire_unit_rows)

                if slot_in_xcd < fx.Int32(k_gemm2):
                    g2.emit_gemm2_persistent_wins_8w(
                        lds_base,
                        _cptr(0),
                        _cptr(1),
                        w2_va,
                        w2s_va,
                        _cptr(2),
                        _cptr(3),
                        sorted_eids_va,
                        exp_tile_offs_va,
                        active_exps_va,
                        num_active_exps_va,
                        _cptr(5) if use_route_i32 != fx.Int32(0) else fx.Int64(0),
                        p_out_0_va,
                        p_out_1_va,
                        s8_out_0_va,
                        s8_out_1_va,
                        ctrl_slot_va,
                        fx.Int32(comb_cfg.n_win),
                        m_partial_rows_i32,
                        t_in_i32,
                        fx.Int32(k_gemm2),
                        cfg=gemm2_cfg,
                        use_g2_mgroup_tab=True,
                        g2_mgroup_tab_va=_cptr(19),
                        total_g2_tiles_va=_cptr(20),
                        win_widths=win_widths,
                        start_win=0,
                        h_aux=isa.AUX_SC1,
                    )
                    if fx.const_expr(not (band_pipelined_ag or prenorm_win_int4_ag)):
                        w_fin = fx.Int32(comb_cfg.n_win - 1)
                        need_rdy_fin = fx.Int32(
                            cl.NUM_CUS if comb_cfg.n_win == 1 else n_prod
                        )
                        if tid == fx.Int32(0):
                            win_rdy_fin_va = ctrl_slot_va + fx.Int64(
                                (cl.CTRL_WIN_READY_BASE + comb_cfg.n_win - 1) * 4
                            )
                            while isa.agent_ld_u32(win_rdy_fin_va) < need_rdy_fin:
                                rocdl.s_sleep(1)
                        isa.s_barrier()
                        is_even_fin = (w_fin & fx.Int32(1)) == fx.Int32(0)
                        p_win_fin_va = is_even_fin.select(p_out_0_va, p_out_1_va)
                        s8_win_fin_va = is_even_fin.select(s8_out_0_va, s8_out_1_va)
                        col_off_fin_p2, bd_fin_p2 = _win_col_off_and_bd(w_fin)
                        send_buf_fin_va = send_buf_va + fx.Int64(w_fin) * fx.Int64(
                            comb_cfg.world
                        ) * fx.Int64(l_rows_u) * fx.Int64(comb_cfg.rect_x)
                        ce.emit_ksum_and_send_win_8w(
                            lds_base,
                            p_win_fin_va,
                            s8_win_fin_va,
                            tok_part_off_va,
                            disp_recv_order_va,
                            disp_peer_counts_va,
                            send_buf_fin_va,
                            ipc_me_va,
                            peer_ipc_tab_va,
                            handles_va,
                            ctrl_va,
                            err_va,
                            w_fin,
                            col_off_fin_p2,
                            t_global_i32,
                            l_rows_i32,
                            rank_i32,
                            epoch_i32,
                            cfg=comb_cfg,
                            comb_slot0_off=comb_slot0_off,
                            comb_slot_bytes=comb_slot_bytes,
                            valid_rows_per_rank_i32=valid_rows_per_rank_i32,
                            relay_bounce_tab_va=relay_bounce_tab_va,
                            relay_poll_tab_va=relay_poll_tab_va,
                            bd_win_i32=bd_fin_p2,
                            active_wg_id_i32=wg_x,
                            active_num_wgs_i32=fx.Int32(cl.NUM_CUS),
                        )
                        isa.wait_vmcnt_barrier(0)
                else:
                    g2.emit_gemm2_win_8w_body(
                        lds_base,
                        _cptr(0),
                        _cptr(1),
                        w2_va,
                        w2s_va,
                        _cptr(2),
                        _cptr(3),
                        sorted_eids_va,
                        exp_tile_offs_va,
                        active_exps_va,
                        num_active_exps_va,
                        _cptr(5) if use_route_i32 != fx.Int32(0) else fx.Int64(0),
                        p_out_0_va,
                        s8_out_0_va,
                        ctrl_slot_va,
                        fx.Int32(0),
                        fx.Int32(0),
                        m_partial_rows_i32,
                        t_in_i32,
                        cfg=gemm2_cfg,
                        publish_win_ready=True,
                        use_g2_mgroup_tab=True,
                        g2_mgroup_tab_va=_cptr(19),
                        total_g2_tiles_va=_cptr(20),
                        bd_win_i32=fx.Int32(win_widths[0]),
                        active_wgs_per_xcd=fx.Int32(cl.CUS_PER_XCD),
                    )
                    n_ksum_wins = (
                        comb_cfg.n_win - 1
                        if (band_pipelined_ag or prenorm_win_int4_ag)
                        else comb_cfg.n_win
                    )
                    w = fx.Int32(0)
                    while w < fx.Int32(n_ksum_wins):
                        need_rdy = (w == fx.Int32(0)).select(
                            fx.Int32(cl.NUM_CUS), fx.Int32(n_prod)
                        )
                        if tid == fx.Int32(0):
                            win_rdy_va = ctrl_slot_va + fx.Int64(
                                (cl.CTRL_WIN_READY_BASE + w) * 4
                            )
                            while isa.agent_ld_u32(win_rdy_va) < need_rdy:
                                rocdl.s_sleep(1)
                        isa.s_barrier()
                        is_even = (w & fx.Int32(1)) == fx.Int32(0)
                        p_win_va = is_even.select(p_out_0_va, p_out_1_va)
                        s8_win_va = is_even.select(s8_out_0_va, s8_out_1_va)
                        col_off_w, bd_w = _win_col_off_and_bd(w)
                        send_buf_w_va = send_buf_va + fx.Int64(w) * fx.Int64(
                            comb_cfg.world
                        ) * fx.Int64(l_rows_u) * fx.Int64(comb_cfg.rect_x)
                        is_fin = (
                            (w == fx.Int32(comb_cfg.n_win - 1))
                            if not (band_pipelined_ag or prenorm_win_int4_ag)
                            else (fx.Int32(0) != fx.Int32(0))
                        )
                        cons_wg = (slot_in_xcd - fx.Int32(k_gemm2)) * fx.Int32(
                            cl.XCD_COUNT
                        ) + (wg_x & fx.Int32(7))
                        ce.emit_ksum_and_send_win_8w(
                            lds_base,
                            p_win_va,
                            s8_win_va,
                            tok_part_off_va,
                            disp_recv_order_va,
                            disp_peer_counts_va,
                            send_buf_w_va,
                            ipc_me_va,
                            peer_ipc_tab_va,
                            handles_va,
                            ctrl_va,
                            err_va,
                            w,
                            col_off_w,
                            t_global_i32,
                            l_rows_i32,
                            rank_i32,
                            epoch_i32,
                            cfg=comb_cfg,
                            comb_slot0_off=comb_slot0_off,
                            comb_slot_bytes=comb_slot_bytes,
                            valid_rows_per_rank_i32=valid_rows_per_rank_i32,
                            relay_bounce_tab_va=relay_bounce_tab_va,
                            relay_poll_tab_va=relay_poll_tab_va,
                            bd_win_i32=bd_w,
                            active_wg_id_i32=is_fin.select(wg_x, cons_wg),
                            active_num_wgs_i32=is_fin.select(
                                fx.Int32(cl.NUM_CUS), fx.Int32(n_cons)
                            ),
                        )
                        isa.wait_vmcnt_barrier(0)
                        if tid == fx.Int32(0):
                            enc_done_va = ctrl_slot_va + fx.Int64(
                                (cl.CTRL_ENC_DONE_BASE + w) * 4
                            )
                            prev = isa.agent_atomic_add_i32(enc_done_va, fx.Int32(1))
                            if (prev + fx.Int32(1)) == fx.Int32(n_cons):
                                cred_slot = w & fx.Int32(1)
                                cred_va = ctrl_slot_va + fx.Int64(
                                    (cl.CTRL_SLOT_CREDITS_BASE + cred_slot * fx.Int32(32))
                                    * 4
                                )
                                isa.agent_atomic_add_i32(cred_va, fx.Int32(1))

                        if fx.const_expr(prenorm_win_int4_ag):
                            if w < fx.Int32(comb_cfg.n_win - 1):
                                wave_in_wg = tid // fx.Int32(64)
                                lane = tid % fx.Int32(64)
                                if wave_in_wg == fx.Int32(0):
                                    if lane == fx.Int32(0):
                                        enc_done_wait_va = ctrl_slot_va + fx.Int64(
                                            (cl.CTRL_ENC_DONE_BASE + w) * 4
                                        )
                                        while isa.agent_ld_u32(
                                            enc_done_wait_va
                                        ) < fx.Int32(n_cons):
                                            rocdl.s_sleep(1)
                                    sdma.wait_ipc_flags_sys(
                                        ipc_me_va,
                                        cl.PH_COMB_1HOP,
                                        w,
                                        rank_i32,
                                        epoch_i32,
                                        comb_cfg.world,
                                        lane,
                                        err_va,
                                    )
                                isa.s_barrier()
                                col_off_prev, bd_prev = _win_col_off_and_bd(w)
                                comb_inbox_slot_va = (
                                    ipc_me_va
                                    + fx.Int64(comb_slot0_off)
                                    + fx.Int64(slot) * fx.Int64(comb_slot_bytes)
                                )
                                ag_inbox_slot_va = (
                                    ipc_me_va
                                    + fx.Int64(ag_slot0_off)
                                    + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
                                )
                                l_rows_u_ag = (l_rows_i32 + fx.Int32(3)) // fx.Int32(4)
                                n_chunks_all = comb_cfg.model_dim // 512
                                ag_self_va = ag_inbox_slot_va + fx.Int64(
                                    rank_i32
                                ) * fx.Int64(l_rows_u_ag) * fx.Int64(
                                    n_chunks_all
                                ) * fx.Int64(
                                    cl.INT4_BLOCK_BYTES
                                )
                                cons_wave_id = (
                                    cons_wg * fx.Int32(cl.WAVES_PER_WG) + wave_in_wg
                                )
                                ce.emit_prenorm_win_int4_ag_reduce_win_8w(
                                    lds_base,
                                    comb_inbox_slot_va,
                                    ag_self_va,
                                    ctrl_slot_va,
                                    peer_ipc_tab_va,
                                    handles_va,
                                    w,
                                    col_off_prev,
                                    bd_prev,
                                    l_rows_i32,
                                    valid_owner_rows_i32,
                                    rank_i32,
                                    epoch_i32,
                                    cons_wave_id,
                                    n_cons * cl.WAVES_PER_WG,
                                    cfg=comb_cfg,
                                    ag_slot0_off=ag_slot0_off,
                                    ag_slot_bytes=ag_slot_bytes,
                                )

                        if fx.const_expr(pipelined_owner_reduce):
                            w_red = w if band_pipelined_ag else (w - fx.Int32(1))
                            do_red = (
                                (w < fx.Int32(comb_cfg.n_win - 1))
                                if band_pipelined_ag
                                else (w >= fx.Int32(1))
                            )
                            if do_red:
                                wave_in_wg = tid // fx.Int32(64)
                                lane = tid % fx.Int32(64)
                                if wave_in_wg == fx.Int32(0):
                                    if fx.const_expr(band_pipelined_ag):
                                        if lane == fx.Int32(0):
                                            enc_done_wait_va = ctrl_slot_va + fx.Int64(
                                                (cl.CTRL_ENC_DONE_BASE + w_red) * 4
                                            )
                                            while isa.agent_ld_u32(
                                                enc_done_wait_va
                                            ) < fx.Int32(n_cons):
                                                rocdl.s_sleep(1)
                                    sdma.wait_ipc_flags_sys(
                                        ipc_me_va,
                                        cl.PH_COMB_1HOP,
                                        w_red,
                                        rank_i32,
                                        epoch_i32,
                                        comb_cfg.world,
                                        lane,
                                        err_va,
                                    )
                                isa.s_barrier()
                                col_off_prev, bd_prev = _win_col_off_and_bd(w_red)
                                comb_inbox_slot_va = (
                                    ipc_me_va
                                    + fx.Int64(comb_slot0_off)
                                    + fx.Int64(slot) * fx.Int64(comb_slot_bytes)
                                )
                                eff_valid_per_rank = (
                                    (valid_rows_per_rank_i32 >= fx.Int32(0)).select(
                                        valid_rows_per_rank_i32, l_rows_i32
                                    )
                                    if comb_cfg.input_sp
                                    else l_rows_i32
                                )
                                self_out_row_start = (
                                    rank_i32 * eff_valid_per_rank
                                    if comb_cfg.input_sp
                                    else rank_i32 * l_rows_i32
                                )
                                owner_out_va = (
                                    out_va
                                    if comb_cfg.output_sp
                                    else out_va
                                    + fx.Int64(self_out_row_start)
                                    * fx.Int64(comb_cfg.out_row_bytes)
                                )
                                owner_residual_va = (
                                    residual_va
                                    if comb_cfg.input_sp
                                    else residual_va
                                    + fx.Int64(self_out_row_start)
                                    * fx.Int64(comb_cfg.model_dim * 2)
                                )
                                owner_residual_out_va = (
                                    residual_out_va
                                    if comb_cfg.output_sp
                                    else residual_out_va
                                    + fx.Int64(self_out_row_start)
                                    * fx.Int64(comb_cfg.model_dim * 2)
                                )
                                need_ag_p2 = (comb_cfg.world > 1) and (
                                    not comb_cfg.output_sp
                                )
                                ag_inbox_slot_va = (
                                    ipc_me_va
                                    + fx.Int64(ag_slot0_off)
                                    + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
                                )
                                ag_self_va = ag_inbox_slot_va + fx.Int64(
                                    rank_i32
                                ) * fx.Int64(l_rows_i32) * fx.Int64(
                                    comb_cfg.out_row_bytes
                                )
                                ag_res_base_off_p2 = fx.Int64(comb_cfg.world) * fx.Int64(
                                    l_rows_i32
                                ) * fx.Int64(comb_cfg.out_row_bytes + scale_row_bytes)
                                ag_self_res_va = (
                                    ag_inbox_slot_va
                                    + ag_res_base_off_p2
                                    + fx.Int64(rank_i32)
                                    * fx.Int64(l_rows_i32)
                                    * fx.Int64(comb_cfg.model_dim * 2)
                                )
                                red_claim_va = ctrl_slot_va + (
                                    fx.Int64(cl.CTRL_RED_CLAIM_BASE)
                                    + w_red * fx.Int64(32)
                                ) * fx.Int64(4)
                                ce.emit_owner_reduce_win_8w(
                                    comb_inbox_slot_va,
                                    _cptr(21),
                                    _cptr(22),
                                    owner_out_va,
                                    ag_self_va,
                                    owner_residual_va,
                                    owner_residual_out_va,
                                    ag_self_res_va,
                                    red_claim_va,
                                    w_red,
                                    col_off_prev,
                                    bd_prev,
                                    l_rows_i32,
                                    valid_owner_rows_i32,
                                    cfg=comb_cfg,
                                )
                                if fx.const_expr(
                                    need_ag_p2
                                    and (comb_cfg.epi_mode == "raw_bf16")
                                    and (comb_cfg.out_dtype == "bf16")
                                ):
                                    red_done_va = ctrl_slot_va + fx.Int64(
                                        (cl.CTRL_RED_DONE_BASE + w_red) * 4
                                    )
                                    red_prev = ce._wave_atomic_add_i32(
                                        red_done_va, fx.Int32(1), lane
                                    )
                                    if (red_prev + fx.Int32(1)) == fx.Int32(n_cons * 8):
                                        if lane == fx.Int32(0):
                                            epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
                                            row_pitch_b = fx.Int32(
                                                comb_cfg.model_dim * 2
                                            )
                                            win_col_b = col_off_prev * fx.Int32(2)
                                            win_w_b = bd_prev * fx.Int32(2)
                                            src_sub_va = ag_self_va + fx.Int64(
                                                win_col_b
                                            )
                                            for p in fx.range_constexpr(comb_cfg.world):
                                                p_i32 = fx.Int32(p)
                                                if p_i32 != rank_i32:
                                                    p_ipc_va = isa.agent_ld_u64(
                                                        peer_ipc_tab_va
                                                        + fx.Int64(p_i32) * fx.Int64(8)
                                                    )
                                                    p_slot_va = (
                                                        p_ipc_va
                                                        + fx.Int64(ag_slot0_off)
                                                        + fx.Int64(slot)
                                                        * fx.Int64(ag_slot_bytes)
                                                    )
                                                    p_dst_va = (
                                                        p_slot_va
                                                        + fx.Int64(rank_i32)
                                                        * fx.Int64(l_rows_i32)
                                                        * fx.Int64(
                                                            comb_cfg.out_row_bytes
                                                        )
                                                        + fx.Int64(win_col_b)
                                                    )
                                                    p_flag_va = (
                                                        p_ipc_va
                                                        + (
                                                            fx.Int64(cl.PH_COMB_AG)
                                                            * fx.Int64(
                                                                cl.MAX_IPC_SUB_IDX
                                                            )
                                                            + fx.Int64(w_red)
                                                        )
                                                        * fx.Int64(
                                                            cl.MAX_WORLD_RANKS * 8
                                                        )
                                                        + fx.Int64(rank_i32)
                                                        * fx.Int64(8)
                                                    )
                                                    if valid_owner_rows_i32 > fx.Int32(
                                                        0
                                                    ):
                                                        sdma.sdma_put_2d_subwin(
                                                            handles_va,
                                                            p_i32,
                                                            src_sub_va,
                                                            row_pitch_b,
                                                            p_dst_va,
                                                            row_pitch_b,
                                                            win_w_b,
                                                            valid_owner_rows_i32,
                                                            p_flag_va,
                                                            epoch_u64,
                                                        )
                                                    else:
                                                        isa.sys_st_u64(
                                                            p_flag_va, epoch_u64
                                                        )
                                                        isa.wait_vmcnt(0)
                        w = w + fx.Int32(1)
                _grid_barrier_256(ctrl_slot_va, tid, word_offset=cl.CTRL_P2_DONE)

        rocdl.sched_barrier(0)
        # Phase 3: Final-window combine + epilogue + AG + peer unpack + ctrl clear + epoch++
        if isa.opaque_vgpr_i32(fx.Int32(3), side_effects=True) == fx.Int32(3):
                p_out_0_va = _cptr(6)
                p_out_1_va = _cptr(7)
                s8_out_0_va = _cptr(8) if use_s8_i32 != fx.Int32(0) else fx.Int64(0)
                s8_out_1_va = _cptr(9) if use_s8_i32 != fx.Int32(0) else fx.Int64(0)
                tok_part_off_va = (
                    _cptr(10) if use_route_i32 != fx.Int32(0) else fx.Int64(0)
                )
                disp_recv_order_va = _cptr(11)
                disp_peer_counts_va = _cptr(12)
                send_buf_va = _cptr(13)
                peer_ipc_tab_va = _cptr(14)
                handles_va = _cptr(15)
                err_va = _cptr(16)
                relay_bounce_tab_va = _cptr(17)
                relay_poll_tab_va = _cptr(18)
                u_owner_va = _cptr(21)
                owner_sq_va = _cptr(22)

                if fx.const_expr(band_pipelined_ag):
                    w_fin = fx.Int32(comb_cfg.n_win - 1)
                    is_even_fin = (w_fin & fx.Int32(1)) == fx.Int32(0)
                    p_win_fin_va = is_even_fin.select(p_out_0_va, p_out_1_va)
                    s8_win_fin_va = is_even_fin.select(s8_out_0_va, s8_out_1_va)
                    col_off_fin, bd_fin = _win_col_off_and_bd(w_fin)
                    l_rows_u = l_rows_i32 // fx.Int32(comb_cfg.wire_unit_rows)
                    send_buf_fin_va = send_buf_va + fx.Int64(w_fin) * fx.Int64(
                        comb_cfg.world
                    ) * fx.Int64(l_rows_u) * fx.Int64(comb_cfg.rect_x)
                    _emit_band_pipelined_final_win_and_ag(
                        lds_base,
                        p_win_fin_va,
                        s8_win_fin_va,
                        tok_part_off_va,
                        disp_recv_order_va,
                        disp_peer_counts_va,
                        send_buf_fin_va,
                        ipc_me_va,
                        peer_ipc_tab_va,
                        handles_va,
                        disp_send_idx_va,
                        disp_send_cnts_va,
                        residual_va,
                        residual_out_va,
                        norm_weight_va,
                        out_va,
                        out_scale_va,
                        u_owner_va,
                        owner_sq_va,
                        ctrl_va,
                        err_va,
                        epoch_va,
                        relay_bounce_tab_va,
                        relay_poll_tab_va,
                        w_fin,
                        col_off_fin,
                        bd_fin,
                        t_global_i32,
                        l_rows_i32,
                        valid_owner_rows_i32,
                        valid_rows_per_rank_i32,
                        rank_i32,
                        epoch_i32,
                        eps_f32,
                        cfg=comb_cfg,
                        comb_slot0_off=comb_slot0_off,
                        comb_slot_bytes=comb_slot_bytes,
                        ag_slot0_off=ag_slot0_off,
                        ag_slot_bytes=ag_slot_bytes,
                    )
                elif fx.const_expr(prenorm_win_int4_ag):
                    w_fin = fx.Int32(comb_cfg.n_win - 1)
                    is_even_fin = (w_fin & fx.Int32(1)) == fx.Int32(0)
                    p_win_fin_va = is_even_fin.select(p_out_0_va, p_out_1_va)
                    s8_win_fin_va = is_even_fin.select(s8_out_0_va, s8_out_1_va)
                    col_off_fin, bd_fin = _win_col_off_and_bd(w_fin)
                    l_rows_u = l_rows_i32 // fx.Int32(comb_cfg.wire_unit_rows)
                    send_buf_fin_va = send_buf_va + fx.Int64(w_fin) * fx.Int64(
                        comb_cfg.world
                    ) * fx.Int64(l_rows_u) * fx.Int64(comb_cfg.rect_x)
                    ce.emit_ksum_and_send_win_8w(
                        lds_base,
                        p_win_fin_va,
                        s8_win_fin_va,
                        tok_part_off_va,
                        disp_recv_order_va,
                        disp_peer_counts_va,
                        send_buf_fin_va,
                        ipc_me_va,
                        peer_ipc_tab_va,
                        handles_va,
                        ctrl_va,
                        err_va,
                        w_fin,
                        col_off_fin,
                        t_global_i32,
                        l_rows_i32,
                        rank_i32,
                        epoch_i32,
                        cfg=comb_cfg,
                        comb_slot0_off=comb_slot0_off,
                        comb_slot_bytes=comb_slot_bytes,
                        valid_rows_per_rank_i32=valid_rows_per_rank_i32,
                        relay_bounce_tab_va=relay_bounce_tab_va,
                        relay_poll_tab_va=relay_poll_tab_va,
                        bd_win_i32=bd_fin,
                        active_wg_id_i32=wg_x,
                        active_num_wgs_i32=fx.Int32(cl.NUM_CUS),
                    )
                    isa.wait_vmcnt_barrier(0)
                    wave_in_wg = tid // fx.Int32(64)
                    lane = tid % fx.Int32(64)
                    if wave_in_wg == fx.Int32(0):
                        sdma.wait_ipc_flags_sys(
                            ipc_me_va,
                            cl.PH_COMB_1HOP,
                            w_fin,
                            rank_i32,
                            epoch_i32,
                            comb_cfg.world,
                            lane,
                            err_va,
                        )
                    _grid_barrier_256(
                        ctrl_slot_va,
                        tid,
                        word_offset=cl.CTRL_AG_BAND_DONE_BASE + 4,
                    )
                    comb_inbox_slot_va = (
                        ipc_me_va
                        + fx.Int64(comb_slot0_off)
                        + fx.Int64(slot) * fx.Int64(comb_slot_bytes)
                    )
                    ag_inbox_slot_va = (
                        ipc_me_va
                        + fx.Int64(ag_slot0_off)
                        + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
                    )
                    n_chunks_all = comb_cfg.model_dim // 512
                    ag_self_va = ag_inbox_slot_va + fx.Int64(rank_i32) * fx.Int64(
                        l_rows_u
                    ) * fx.Int64(n_chunks_all) * fx.Int64(cl.INT4_BLOCK_BYTES)
                    wg_wave_id = wg_x * fx.Int32(cl.WAVES_PER_WG) + wave_in_wg
                    ce.emit_prenorm_win_int4_ag_reduce_win_8w(
                        lds_base,
                        comb_inbox_slot_va,
                        ag_self_va,
                        ctrl_slot_va,
                        peer_ipc_tab_va,
                        handles_va,
                        w_fin,
                        col_off_fin,
                        bd_fin,
                        l_rows_i32,
                        valid_owner_rows_i32,
                        rank_i32,
                        epoch_i32,
                        wg_wave_id,
                        cl.NUM_CUS * cl.WAVES_PER_WG,
                        cfg=comb_cfg,
                        ag_slot0_off=ag_slot0_off,
                        ag_slot_bytes=ag_slot_bytes,
                    )
                    isa.s_barrier()
                    ce.emit_prenorm_win_int4_ag_coop8_epi_8w(
                        lds_base,
                        ag_inbox_slot_va,
                        ctrl_slot_va,
                        ipc_me_va,
                        residual_va,
                        residual_out_va,
                        norm_weight_va,
                        out_va,
                        err_va,
                        t_global_i32,
                        l_rows_i32,
                        valid_rows_per_rank_i32,
                        rank_i32,
                        epoch_i32,
                        eps_f32,
                        cfg=comb_cfg,
                        num_wgs=cl.NUM_CUS,
                    )
                    _emit_clear_next_ctrl_and_inc_epoch(
                        ctrl_va,
                        ctrl_slot_va,
                        epoch_va,
                        epoch_i32,
                        peer_ipc_tab_va,
                        rank_i32,
                        tid,
                        wg_x,
                        grid_x,
                        world=comb_cfg.world,
                        output_sp=comb_cfg.output_sp,
                        done_word_offset=cl.CTRL_ALL_DONE,
                    )
                else:
                    ce.emit_combine_and_epilogue_8w(
                        lds_base,
                        ipc_me_va,
                        peer_ipc_tab_va,
                        handles_va,
                        disp_send_idx_va,
                        disp_send_cnts_va,
                        residual_va,
                        residual_out_va,
                        norm_weight_va,
                        out_va,
                        out_scale_va,
                        ctrl_va,
                        err_va,
                        t_global_i32,
                        l_rows_i32,
                        valid_owner_rows_i32,
                        rank_i32,
                        epoch_i32,
                        eps_f32,
                        cfg=comb_cfg,
                        comb_slot0_off=comb_slot0_off,
                        comb_slot_bytes=comb_slot_bytes,
                        ag_slot0_off=ag_slot0_off,
                        ag_slot_bytes=ag_slot_bytes,
                        valid_rows_per_rank_i32=valid_rows_per_rank_i32,
                        pipelined_owner_reduce=pipelined_owner_reduce,
                        u_owner_va=u_owner_va,
                        owner_sq_va=owner_sq_va,
                    )
                    if fx.const_expr(fuse_ag):
                        wave_in_wg = tid // fx.Int32(64)
                        lane = tid % fx.Int32(64)
                        ag_inbox_slot_va = (
                            ipc_me_va
                            + fx.Int64(ag_slot0_off)
                            + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
                        )
                        ag_self_va = ag_inbox_slot_va + fx.Int64(rank_i32) * fx.Int64(
                            l_rows_i32
                        ) * fx.Int64(comb_cfg.out_row_bytes)
                        ag_scale_base_off = (
                            fx.Int64(comb_cfg.world)
                            * fx.Int64(l_rows_i32)
                            * fx.Int64(comb_cfg.out_row_bytes)
                        )
                        ag_self_scale_va = (
                            ag_inbox_slot_va
                            + ag_scale_base_off
                            + fx.Int64(rank_i32)
                            * fx.Int64(l_rows_i32)
                            * fx.Int64(scale_row_bytes)
                        )
                        ag_res_base_off = ag_scale_base_off + fx.Int64(
                            comb_cfg.world
                        ) * fx.Int64(l_rows_i32) * fx.Int64(scale_row_bytes)
                        ag_self_res_va = (
                            ag_inbox_slot_va
                            + ag_res_base_off
                            + fx.Int64(rank_i32)
                            * fx.Int64(l_rows_i32)
                            * fx.Int64(comb_cfg.model_dim * 2)
                        )
                        owner_out_bytes = valid_owner_rows_i32 * fx.Int32(
                            comb_cfg.out_row_bytes
                        )
                        owner_scale_bytes = valid_owner_rows_i32 * fx.Int32(
                            scale_row_bytes
                        )
                        owner_res_bytes = valid_owner_rows_i32 * fx.Int32(
                            comb_cfg.model_dim * 2
                        )
                        isa.wait_vmcnt_barrier(0)
                        if tid == fx.Int32(0):
                            wg_done = isa.agent_atomic_add_i32(
                                ctrl_slot_va + fx.Int64(cl.CTRL_ALL_DONE * 4),
                                fx.Int32(1),
                            )
                            if (wg_done + fx.Int32(1)) == grid_x:
                                epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
                                for p in fx.range_constexpr(comb_cfg.world):
                                    p_i32 = fx.Int32(p)
                                    if p_i32 != rank_i32:
                                        p_ipc_va = isa.agent_ld_u64(
                                            peer_ipc_tab_va
                                            + fx.Int64(p_i32) * fx.Int64(8)
                                        )
                                        p_slot_va = (
                                            p_ipc_va
                                            + fx.Int64(ag_slot0_off)
                                            + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
                                        )
                                        p_dst_va = p_slot_va + fx.Int64(
                                            rank_i32
                                        ) * fx.Int64(l_rows_i32) * fx.Int64(
                                            comb_cfg.out_row_bytes
                                        )
                                        if fx.const_expr(direct_raw_bf16_pipe):
                                            bd_fin_ag = win_widths[-1]
                                            col_off_fin_ag = comb_cfg.model_dim - bd_fin_ag
                                            win_col_b = col_off_fin_ag * 2
                                            win_w_b = bd_fin_ag * 2
                                            row_pitch_b = comb_cfg.model_dim * 2
                                            p_flag_va = (
                                                p_ipc_va
                                                + fx.Int64(
                                                    cl.flag_byte_offset(
                                                        cl.PH_COMB_AG,
                                                        comb_cfg.n_win - 1,
                                                        0,
                                                    )
                                                )
                                                + fx.Int64(rank_i32) * fx.Int64(8)
                                            )
                                            if valid_owner_rows_i32 > fx.Int32(0):
                                                sdma.sdma_put_2d_subwin(
                                                    handles_va,
                                                    p_i32,
                                                    ag_self_va + fx.Int64(win_col_b),
                                                    fx.Int32(row_pitch_b),
                                                    p_dst_va + fx.Int64(win_col_b),
                                                    fx.Int32(row_pitch_b),
                                                    fx.Int32(win_w_b),
                                                    valid_owner_rows_i32,
                                                    p_flag_va,
                                                    epoch_u64,
                                                )
                                            else:
                                                isa.sys_st_u64(p_flag_va, epoch_u64)
                                                isa.wait_vmcnt(0)
                                        else:
                                            p_flag_va = (
                                                p_ipc_va
                                                + fx.Int64(
                                                    cl.flag_byte_offset(
                                                        cl.PH_COMB_AG, 0, 0
                                                    )
                                                )
                                                + fx.Int64(rank_i32) * fx.Int64(8)
                                            )
                                            if fx.const_expr(
                                                scale_row_bytes > 0
                                                or comb_cfg.epi_mode == "add_rmsnorm"
                                            ):
                                                if owner_out_bytes > fx.Int32(0):
                                                    copies: list[
                                                        tuple[
                                                            fx.Int64, fx.Int64, fx.Int32
                                                        ]
                                                    ] = [
                                                        (
                                                            ag_self_va,
                                                            p_dst_va,
                                                            owner_out_bytes,
                                                        ),
                                                    ]
                                                    if fx.const_expr(
                                                        scale_row_bytes > 0
                                                    ):
                                                        p_dst_scale_va = (
                                                            p_slot_va
                                                            + ag_scale_base_off
                                                            + fx.Int64(rank_i32)
                                                            * fx.Int64(l_rows_i32)
                                                            * fx.Int64(scale_row_bytes)
                                                        )
                                                        copies.append(
                                                            (
                                                                ag_self_scale_va,
                                                                p_dst_scale_va,
                                                                owner_scale_bytes,
                                                            )
                                                        )
                                                    if fx.const_expr(
                                                        comb_cfg.epi_mode
                                                        == "add_rmsnorm"
                                                    ):
                                                        p_dst_res_va = (
                                                            p_slot_va
                                                            + ag_res_base_off
                                                            + fx.Int64(rank_i32)
                                                            * fx.Int64(l_rows_i32)
                                                            * fx.Int64(
                                                                comb_cfg.model_dim * 2
                                                            )
                                                        )
                                                        copies.append(
                                                            (
                                                                ag_self_res_va,
                                                                p_dst_res_va,
                                                                owner_res_bytes,
                                                            )
                                                        )
                                                    sdma.sdma_put_batched_1d(
                                                        handles_va,
                                                        p_i32,
                                                        copies,
                                                        p_flag_va,
                                                        epoch_u64,
                                                    )
                                                else:
                                                    isa.sys_st_u64(p_flag_va, epoch_u64)
                                                    isa.wait_vmcnt(0)
                                            else:
                                                cond_va = ipc_me_va + fx.Int64(
                                                    cl.IPC_COND_FLAGS_BASE
                                                    + (
                                                        (slot * fx.Int32(8) + p_i32)
                                                        * fx.Int32(32)
                                                        + fx.Int32(31)
                                                    )
                                                    * fx.Int32(4)
                                                )
                                                sdma.sdma_put_1d(
                                                    handles_va,
                                                    p_i32,
                                                    ag_self_va,
                                                    p_dst_va,
                                                    owner_out_bytes,
                                                    p_flag_va,
                                                    epoch_u64,
                                                    cond_flag_va=cond_va,
                                                )
                                isa.wait_vmcnt(0)
                                isa.agent_st_u32(
                                    ctrl_slot_va + fx.Int64(cl.CTRL_M_LOCAL * 4),
                                    fx.Int32(1),
                                )
                            else:
                                while (
                                    isa.agent_ld_u32(
                                        ctrl_slot_va + fx.Int64(cl.CTRL_M_LOCAL * 4)
                                    )
                                    == fx.Int32(0)
                                ):
                                    rocdl.s_sleep(1)
                        isa.s_barrier()
                        if wave_in_wg == fx.Int32(0):
                            if fx.const_expr(direct_raw_bf16_pipe):
                                w_ag = fx.Int32(0)
                                while w_ag < fx.Int32(comb_cfg.n_win):
                                    sdma.wait_ipc_flags_sys(
                                        ipc_me_va,
                                        cl.PH_COMB_AG,
                                        w_ag,
                                        rank_i32,
                                        epoch_i32,
                                        comb_cfg.world,
                                        lane,
                                        err_va,
                                    )
                                    w_ag = w_ag + fx.Int32(1)
                            else:
                                sdma.wait_ipc_flags_sys(
                                    ipc_me_va,
                                    cl.PH_COMB_AG,
                                    0,
                                    rank_i32,
                                    epoch_i32,
                                    comb_cfg.world,
                                    lane,
                                    err_va,
                                )
                        isa.s_barrier()
                        eff_valid_per_rank = (
                            (valid_rows_per_rank_i32 >= fx.Int32(0)).select(
                                valid_rows_per_rank_i32, l_rows_i32
                            )
                            if comb_cfg.input_sp
                            else l_rows_i32
                        )
                        stride_b = grid_x * fx.Int32(cl.BLOCK_THREADS * 16)
                        stride_b4 = stride_b * fx.Int32(4)
                        base_off_b = (
                            wg_x * fx.Int32(cl.BLOCK_THREADS) + tid
                        ) * fx.Int32(16)
                        for p in fx.range_constexpr(comb_cfg.world):
                            p_i32 = fx.Int32(p)
                            if p_i32 != rank_i32:
                                if fx.const_expr(comb_cfg.input_sp):
                                    p_row_start = p_i32 * eff_valid_per_rank
                                    valid_p = eff_valid_per_rank
                                else:
                                    p_row_start = p_i32 * l_rows_i32
                                    rem_p = t_global_i32 - p_row_start
                                    valid_p = (rem_p > fx.Int32(0)).select(
                                        (rem_p < l_rows_i32).select(
                                            rem_p, l_rows_i32
                                        ),
                                        fx.Int32(0),
                                    )
                                p_bytes = valid_p * fx.Int32(comb_cfg.out_row_bytes)
                                if p_bytes > fx.Int32(0):
                                    src_p_va = ag_inbox_slot_va + fx.Int64(
                                        p
                                    ) * fx.Int64(l_rows_i32) * fx.Int64(
                                        comb_cfg.out_row_bytes
                                    )
                                    dst_p_va = out_va + fx.Int64(
                                        p_row_start
                                    ) * fx.Int64(comb_cfg.out_row_bytes)
                                    src_p_rsrc = isa.buf_rsrc(src_p_va, p_bytes)
                                    dst_p_rsrc = isa.buf_rsrc(dst_p_va, p_bytes)
                                    off_b = base_off_b
                                    while off_b + stride_b * fx.Int32(3) < p_bytes:
                                        v0 = isa.buf_load_v4i32(
                                            src_p_rsrc, off_b, 0, aux=isa.AUX_SYS
                                        )
                                        v1 = isa.buf_load_v4i32(
                                            src_p_rsrc,
                                            off_b + stride_b,
                                            0,
                                            aux=isa.AUX_SYS,
                                        )
                                        v2 = isa.buf_load_v4i32(
                                            src_p_rsrc,
                                            off_b + stride_b * fx.Int32(2),
                                            0,
                                            aux=isa.AUX_SYS,
                                        )
                                        v3 = isa.buf_load_v4i32(
                                            src_p_rsrc,
                                            off_b + stride_b * fx.Int32(3),
                                            0,
                                            aux=isa.AUX_SYS,
                                        )
                                        isa.wait_vmcnt(0)
                                        isa.buf_store_v4i32(
                                            v0, dst_p_rsrc, off_b, 0, aux=isa.AUX_SC1
                                        )
                                        isa.buf_store_v4i32(
                                            v1,
                                            dst_p_rsrc,
                                            off_b + stride_b,
                                            0,
                                            aux=isa.AUX_SC1,
                                        )
                                        isa.buf_store_v4i32(
                                            v2,
                                            dst_p_rsrc,
                                            off_b + stride_b * fx.Int32(2),
                                            0,
                                            aux=isa.AUX_SC1,
                                        )
                                        isa.buf_store_v4i32(
                                            v3,
                                            dst_p_rsrc,
                                            off_b + stride_b * fx.Int32(3),
                                            0,
                                            aux=isa.AUX_SC1,
                                        )
                                        off_b = off_b + stride_b4
                                    while off_b < p_bytes:
                                        v4_ag = isa.buf_load_v4i32(
                                            src_p_rsrc, off_b, 0, aux=isa.AUX_SYS
                                        )
                                        isa.wait_vmcnt(0)
                                        isa.buf_store_v4i32(
                                            v4_ag, dst_p_rsrc, off_b, 0, aux=isa.AUX_SC1
                                        )
                                        off_b = off_b + stride_b
                                    if fx.const_expr(scale_row_bytes > 0):
                                        p_sc_bytes = valid_p * fx.Int32(scale_row_bytes)
                                        src_sc_va = (
                                            ag_inbox_slot_va
                                            + ag_scale_base_off
                                            + fx.Int64(p)
                                            * fx.Int64(l_rows_i32)
                                            * fx.Int64(scale_row_bytes)
                                        )
                                        dst_sc_va = out_scale_va + fx.Int64(
                                            p_row_start
                                        ) * fx.Int64(scale_row_bytes)
                                        src_sc_rsrc = isa.buf_rsrc(
                                            src_sc_va, p_sc_bytes
                                        )
                                        dst_sc_rsrc = isa.buf_rsrc(
                                            dst_sc_va, p_sc_bytes
                                        )
                                        off_s = base_off_b
                                        while off_s < p_sc_bytes:
                                            v4_sc = isa.buf_load_v4i32(
                                                src_sc_rsrc, off_s, 0, aux=isa.AUX_SYS
                                            )
                                            isa.wait_vmcnt(0)
                                            isa.buf_store_v4i32(
                                                v4_sc,
                                                dst_sc_rsrc,
                                                off_s,
                                                0,
                                                aux=isa.AUX_SC1,
                                            )
                                            off_s = off_s + stride_b
                                    if fx.const_expr(comb_cfg.epi_mode == "add_rmsnorm"):
                                        p_res_bytes = valid_p * fx.Int32(
                                            comb_cfg.model_dim * 2
                                        )
                                        src_res_va = (
                                            ag_inbox_slot_va
                                            + ag_res_base_off
                                            + fx.Int64(p)
                                            * fx.Int64(l_rows_i32)
                                            * fx.Int64(comb_cfg.model_dim * 2)
                                        )
                                        dst_res_va = residual_out_va + fx.Int64(
                                            p_row_start
                                        ) * fx.Int64(comb_cfg.model_dim * 2)
                                        src_res_rsrc = isa.buf_rsrc(
                                            src_res_va, p_res_bytes
                                        )
                                        dst_res_rsrc = isa.buf_rsrc(
                                            dst_res_va, p_res_bytes
                                        )
                                        off_r = base_off_b
                                        while off_r < p_res_bytes:
                                            v4_r = isa.buf_load_v4i32(
                                                src_res_rsrc, off_r, 0, aux=isa.AUX_SYS
                                            )
                                            isa.wait_vmcnt(0)
                                            isa.buf_store_v4i32(
                                                v4_r,
                                                dst_res_rsrc,
                                                off_r,
                                                0,
                                                aux=isa.AUX_SC1,
                                            )
                                            off_r = off_r + stride_b
                        _emit_clear_next_ctrl_and_inc_epoch(
                            ctrl_va,
                            ctrl_slot_va,
                            epoch_va,
                            epoch_i32,
                            peer_ipc_tab_va,
                            rank_i32,
                            tid,
                            wg_x,
                            grid_x,
                            world=comb_cfg.world,
                            output_sp=comb_cfg.output_sp,
                            done_word_offset=cl.CTRL_P1_WGS_DONE,
                        )
                    elif fx.const_expr(comb_cfg.output_sp or comb_cfg.world == 1):
                        _emit_clear_next_ctrl_and_inc_epoch(
                            ctrl_va,
                            ctrl_slot_va,
                            epoch_va,
                            epoch_i32,
                            peer_ipc_tab_va,
                            rank_i32,
                            tid,
                            wg_x,
                            grid_x,
                            world=comb_cfg.world,
                            output_sp=comb_cfg.output_sp,
                            done_word_offset=cl.CTRL_ALL_DONE,
                        )

        rocdl.sched_barrier(0)

    @flyc.jit
    def _launch(
        ctx_ptrs_va: fx.Int64,
        xq_va: fx.Int64,
        xs_va: fx.Int64,
        w1_va: fx.Int64,
        w1s_va: fx.Int64,
        w2_va: fx.Int64,
        w2s_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        mgroup_tab_va: fx.Int64,
        total_m_tiles_va: fx.Int64,
        exp_tile_offs_va: fx.Int64,
        active_exps_va: fx.Int64,
        num_active_exps_va: fx.Int64,
        disp_send_idx_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        ctrl_va: fx.Int64,
        ipc_me_va: fx.Int64,
        epoch_va: fx.Int64,
        out_va: fx.Int64,
        out_scale_va: fx.Int64,
        residual_va: fx.Int64,
        residual_out_va: fx.Int64,
        norm_weight_va: fx.Int64,
        t_in_i32: fx.Int32,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        m_partial_rows_i32: fx.Int32,
        max_tiles_g1_i32: fx.Int32,
        xq_b_i32: fx.Int32,
        xs_b_i32: fx.Int32,
        rank_i32: fx.Int32,
        use_route_i32: fx.Int32,
        use_s8_i32: fx.Int32,
        situ_beta1: fx.Float32,
        situ_beta2: fx.Float32,
        clamp_limit: fx.Float32,
        eps_f32: fx.Float32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _grandpipe_kernel(
            ctx_ptrs_va,
            xq_va,
            xs_va,
            w1_va,
            w1s_va,
            w2_va,
            w2s_va,
            sorted_eids_va,
            mgroup_tab_va,
            total_m_tiles_va,
            exp_tile_offs_va,
            active_exps_va,
            num_active_exps_va,
            disp_send_idx_va,
            disp_send_cnts_va,
            ctrl_va,
            ipc_me_va,
            epoch_va,
            out_va,
            out_scale_va,
            residual_va,
            residual_out_va,
            norm_weight_va,
            t_in_i32,
            t_global_i32,
            l_rows_i32,
            valid_owner_rows_i32,
            valid_rows_per_rank_i32,
            m_partial_rows_i32,
            max_tiles_g1_i32,
            xq_b_i32,
            xs_b_i32,
            rank_i32,
            use_route_i32,
            use_s8_i32,
            situ_beta1,
            situ_beta2,
            clamp_limit,
            eps_f32,
        ).launch(grid=(cl.NUM_CUS, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


def _compile_small_t_grandpipe_wrapper(
    g1_cfg: g1.Gemm1Config,
    g2_cfg: g2.Gemm2Config,
    comb_cfg: ce.CombineEpiConfig,
    disp_slot0_off: int,
    disp_slot_bytes: int,
    comb_slot0_off: int,
    comb_slot_bytes: int,
    ag_slot0_off: int,
    ag_slot_bytes: int,
    *,
    dense_mode: bool,
    g_exp: int,
):
    """Single-launch small-T GrandPipe: Phase 0 unpack -> Phase 1 fused G1+G2 -> Phase 2 ksum+CU push -> Phase 3 epi+AG."""
    total_lds_bytes, scratch_bytes, h_bytes, hss_bytes = _compute_fused_lds_h_layout(
        g1_cfg, g2_cfg
    )
    epi_lds_bytes = ce.combine_epi_lds_bytes(comb_cfg)
    lds_bytes = max(total_lds_bytes, epi_lds_bytes)
    lds_dwords = (lds_bytes + 3) // 4
    bm_fused = g1.resolve_tile_params(g1_cfg)["bm_total"]
    fuse_ag = (
        (comb_cfg.world > 1)
        and (not comb_cfg.output_sp)
        and (not comb_cfg.compress_ag_int4)
    )
    scale_row_bytes = (
        comb_cfg.model_dim // 32 if comb_cfg.out_dtype in ("fp8", "fp4") else 0
    )
    kname = (
        f"gm_smallt_grandpipe_D{g1_cfg.model_dim}_I{g1_cfg.inter_dim_loc}"
        f"_E{g1_cfg.num_experts_loc}_W{comb_cfg.world}_bm{bm_fused}"
        f"_{g1_cfg.a_dtype}{g1_cfg.w1_dtype}_{g1_cfg.h_dtype}_{g1_cfg.act}"
        f"_{g2_cfg.p_dtype}_{comb_cfg.wire_format}_dm{int(dense_mode)}_g{g_exp}"
        f"_{comb_cfg.epi_mode}_{comb_cfg.out_dtype}_isp{int(comb_cfg.input_sp)}_osp{int(comb_cfg.output_sp)}"
    )

    @flyc.kernel(name=kname, known_block_size=[cl.BLOCK_THREADS, 1, 1])
    def _smallt_kernel(
        ctx_ptrs_va: fx.Int64,
        xq_va: fx.Int64,
        xs_va: fx.Int64,
        w1_va: fx.Int64,
        w1s_va: fx.Int64,
        w2_va: fx.Int64,
        w2s_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        disp_send_idx_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        ctrl_va: fx.Int64,
        ipc_me_va: fx.Int64,
        epoch_va: fx.Int64,
        out_va: fx.Int64,
        out_scale_va: fx.Int64,
        residual_va: fx.Int64,
        residual_out_va: fx.Int64,
        norm_weight_va: fx.Int64,
        t_in_i32: fx.Int32,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        m_partial_rows_i32: fx.Int32,
        max_tiles_i32: fx.Int32,
        xq_b_i32: fx.Int32,
        xs_b_i32: fx.Int32,
        rank_i32: fx.Int32,
        use_route_i32: fx.Int32,
        use_s8_i32: fx.Int32,
        situ_beta1: fx.Float32,
        situ_beta2: fx.Float32,
        clamp_limit: fx.Float32,
        eps_f32: fx.Float32,
    ):
        @fx.struct
        class SharedST:
            buf: fx.Array[fx.Int32, lds_dwords]

        lds = (
            fx.SharedAllocator()
            .allocate(SharedST)
            .buf.peek()
            .view(fx.make_layout(lds_dwords, 1))
        )
        lds_base = fx.Int32(fx.ptrtoint(fx.get_iter(lds)))

        def _cptr(idx: int) -> fx.Int64:
            return isa._uni_i64(isa.agent_ld_u64(ctx_ptrs_va + fx.Int64(idx * 8)))

        tid = fx.Int32(gpu.thread_id("x"))
        wg_x = fx.Int32(gpu.block_id("x"))
        grid_x = fx.Int32(gpu.grid_dim.x)
        epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
        slot = epoch_i32 & fx.Int32(1)
        ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(cl.CTRL_WORDS_PER_SLOT * 4)

        rocdl.sched_barrier(0)
        if isa.opaque_vgpr_i32(fx.Int32(0), side_effects=True) == fx.Int32(0):
                if fx.const_expr(comb_cfg.world > 1 and comb_cfg.input_sp):
                    wave_in_wg = tid // fx.Int32(64)
                    lane = tid % fx.Int32(64)
                    err_va = _cptr(16)
                    wait_sub = 0 if dense_mode else (g_exp - 1)
                    if wave_in_wg == fx.Int32(0):
                        sdma.wait_ipc_flags_sys(
                            ipc_me_va,
                            cl.PH_DISP_DATA,
                            wait_sub,
                            rank_i32,
                            epoch_i32,
                            comb_cfg.world,
                            lane,
                            err_va,
                            include_self=False,
                        )
                    isa.s_barrier()
                    disp_slot_va = (
                        ipc_me_va
                        + fx.Int64(disp_slot0_off)
                        + fx.Int64(slot) * fx.Int64(disp_slot_bytes)
                    )
                    total_rows = fx.Int32(comb_cfg.world) * l_rows_i32
                    w_l_rows = fx.Int64(total_rows)
                    xs_src_base = disp_slot_va + w_l_rows * fx.Int64(xq_b_i32)
                    disp_peer_counts_va = fx.Int64(0) if dense_mode else _cptr(12)
                    eff_lim_base = valid_rows_per_rank_i32 if dense_mode else l_rows_i32
                    g_tid = wg_x * fx.Int32(cl.BLOCK_THREADS) + tid
                    g_stride = grid_x * fx.Int32(cl.BLOCK_THREADS)

                    xq_v4 = xq_b_i32 >> fx.Int32(4)
                    total_xq_v4 = total_rows * xq_v4
                    xq_src_rsrc = isa.buf_rsrc(disp_slot_va, w_l_rows * fx.Int64(xq_b_i32))
                    xq_dst_rsrc = isa.buf_rsrc(xq_va, w_l_rows * fx.Int64(xq_b_i32))
                    k_xq = g_tid
                    while k_xq < total_xq_v4:
                        row_xq = k_xq // xq_v4
                        b_xq = row_xq // l_rows_i32
                        r_xq = row_xq % l_rows_i32
                        lim_xq = eff_lim_base
                        if disp_peer_counts_va != fx.Int64(0):
                            lim_xq = isa.agent_ld_u32(
                                disp_peer_counts_va + fx.Int64(b_xq) * fx.Int64(4)
                            )
                        if r_xq < lim_xq:
                            v4_xq = isa.buf_load_v4i32(
                                xq_src_rsrc, k_xq * fx.Int32(16), 0, aux=isa.AUX_SYS
                            )
                            isa.buf_store_v4i32(
                                v4_xq, xq_dst_rsrc, k_xq * fx.Int32(16), 0, aux=isa.AUX_SC1
                            )
                        k_xq = k_xq + g_stride

                    xs_v4 = xs_b_i32 >> fx.Int32(4)
                    total_xs_v4 = total_rows * xs_v4
                    xs_src_rsrc = isa.buf_rsrc(xs_src_base, w_l_rows * fx.Int64(xs_b_i32))
                    xs_dst_rsrc = isa.buf_rsrc(xs_va, w_l_rows * fx.Int64(xs_b_i32))
                    k_xs = g_tid
                    while k_xs < total_xs_v4:
                        row_xs = k_xs // xs_v4
                        b_xs = row_xs // l_rows_i32
                        r_xs = row_xs % l_rows_i32
                        lim_xs = eff_lim_base
                        if disp_peer_counts_va != fx.Int64(0):
                            lim_xs = isa.agent_ld_u32(
                                disp_peer_counts_va + fx.Int64(b_xs) * fx.Int64(4)
                            )
                        if r_xs < lim_xs:
                            v4_xs = isa.buf_load_v4i32(
                                xs_src_rsrc, k_xs * fx.Int32(16), 0, aux=isa.AUX_SYS
                            )
                            isa.buf_store_v4i32(
                                v4_xs, xs_dst_rsrc, k_xs * fx.Int32(16), 0, aux=isa.AUX_SC1
                            )
                        k_xs = k_xs + g_stride
                    _grid_barrier_256(ctrl_slot_va, tid, word_offset=cl.CTRL_UNPACK_DONE)

        rocdl.sched_barrier(0)
        if isa.opaque_vgpr_i32(fx.Int32(1), side_effects=True) == fx.Int32(1):
                h_lds_off = lds_base + fx.Int32(scratch_bytes)
                hss_lds_off = h_lds_off + fx.Int32(h_bytes)
                lds_claim_addr = lds_base + fx.Int32(total_lds_bytes - 64)
                sorted_ids_va = _cptr(2)
                num_valid_ids_va = _cptr(4)
                wave = tid.shrui(fx.Int32(6))
                lane = tid & fx.Int32(63)
                xcd = isa.hw_xcc_id()
                n_valid_ids = isa._uni_i32(isa.agent_ld_u32(num_valid_ids_va))
                n_tiles = (n_valid_ids + fx.Int32(bm_fused - 1)) // fx.Int32(bm_fused)
                n_tiles = (n_tiles < max_tiles_i32).select(n_tiles, max_tiles_i32)
                tiles_per_xcd = (n_tiles + fx.Int32(7)).shrui(fx.Int32(3))

                def _claim_tile() -> fx.Int32:
                    if (wave == fx.Int32(0)) & (lane == fx.Int32(0)):
                        claimed = fx.Int32(-1)
                        d = fx.Int32(0)
                        while (d < fx.Int32(8)) & (claimed < fx.Int32(0)):
                            home = (xcd + d) & fx.Int32(7)
                            cur_va = ctrl_slot_va + fx.Int64(
                                (cl.CTRL_GEMM1_XCD_CUR_BASE + home * fx.Int32(32)) * 4
                            )
                            k = isa.agent_atomic_add_i32(cur_va, fx.Int32(1))
                            if k < tiles_per_xcd:
                                cand = home * tiles_per_xcd + k
                                if cand < n_tiles:
                                    claimed = cand
                            d = d + fx.Int32(1)
                        g2._lds_store_i32(lds_claim_addr, claimed)
                    isa.s_barrier()
                    return isa._uni_i32(g2._lds_load_i32(lds_claim_addr))

                seids_ptr = fx.inttoptr(
                    fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4),
                    sorted_eids_va,
                )
                s_tile = _claim_tile()
                while s_tile >= fx.Int32(0):
                    eid = isa._uni_i32(fx.Int32(seids_ptr[s_tile]))
                    if (eid >= fx.Int32(0)) & (eid < fx.Int32(g1_cfg.num_experts_loc)):
                        g1.emit_gemm1_single_tile_lds_8w(
                            lds_base,
                            h_lds_off,
                            hss_lds_off,
                            xq_va,
                            xs_va,
                            w1_va,
                            w1s_va,
                            sorted_ids_va,
                            sorted_eids_va,
                            s_tile,
                            t_in_i32,
                            situ_beta1,
                            situ_beta2,
                            clamp_limit,
                            cfg=g1_cfg,
                        )
                        isa.s_barrier()
                        sorted_weights_va = _cptr(3)
                        route_dst_row_va = (
                            _cptr(5) if use_route_i32 != fx.Int32(0) else fx.Int64(0)
                        )
                        p_out_va = _cptr(6)
                        s8_out_va = (
                            _cptr(8) if use_s8_i32 != fx.Int32(0) else fx.Int64(0)
                        )
                        g2.emit_gemm2_single_tile_lds_8w(
                            lds_base,
                            h_lds_off,
                            hss_lds_off,
                            w2_va,
                            w2s_va,
                            sorted_ids_va,
                            sorted_weights_va,
                            route_dst_row_va,
                            p_out_va,
                            s8_out_va,
                            s_tile,
                            eid,
                            m_partial_rows_i32,
                            t_in_i32,
                            cfg=g2_cfg,
                            col_off_i32=0,
                        )
                        isa.wait_vmcnt_barrier(0)
                    s_tile = _claim_tile()
                _grid_barrier_256(
                    ctrl_slot_va, tid, word_offset=cl.CTRL_G1_DONE, flush_l2=False
                )

        rocdl.sched_barrier(0)
        if isa.opaque_vgpr_i32(fx.Int32(2), side_effects=True) == fx.Int32(2):
                p_win_va = _cptr(6)
                s8_win_va = _cptr(8) if use_s8_i32 != fx.Int32(0) else fx.Int64(0)
                tok_part_off_va = (
                    _cptr(10) if use_route_i32 != fx.Int32(0) else fx.Int64(0)
                )
                ce.emit_ksum_and_send_win_8w(
                    lds_base,
                    p_win_va,
                    s8_win_va,
                    tok_part_off_va,
                    _cptr(11),
                    _cptr(12),
                    _cptr(13),
                    ipc_me_va,
                    _cptr(14),
                    _cptr(15),
                    ctrl_va,
                    _cptr(16),
                    fx.Int32(0),
                    fx.Int32(0),
                    t_global_i32,
                    l_rows_i32,
                    rank_i32,
                    epoch_i32,
                    cfg=comb_cfg,
                    comb_slot0_off=comb_slot0_off,
                    comb_slot_bytes=comb_slot_bytes,
                    valid_rows_per_rank_i32=valid_rows_per_rank_i32,
                    relay_bounce_tab_va=_cptr(17),
                    relay_poll_tab_va=_cptr(18),
                    bd_win_i32=fx.Int32(comb_cfg.model_dim),
                    active_wg_id_i32=wg_x,
                    active_num_wgs_i32=fx.Int32(cl.NUM_CUS),
                )
                if fx.const_expr(comb_cfg.world == 1):
                    _grid_barrier_256(ctrl_slot_va, tid, word_offset=cl.CTRL_P2_DONE)
                else:
                    isa.wait_vmcnt_barrier(0)

        rocdl.sched_barrier(0)
        if isa.opaque_vgpr_i32(fx.Int32(3), side_effects=True) == fx.Int32(3):
                peer_ipc_tab_va = _cptr(14)
                handles_va = _cptr(15)
                err_va = _cptr(16)
                ce.emit_combine_and_epilogue_8w(
                    lds_base,
                    ipc_me_va,
                    peer_ipc_tab_va,
                    handles_va,
                    disp_send_idx_va,
                    disp_send_cnts_va,
                    residual_va,
                    residual_out_va,
                    norm_weight_va,
                    out_va,
                    out_scale_va,
                    ctrl_va,
                    err_va,
                    t_global_i32,
                    l_rows_i32,
                    valid_owner_rows_i32,
                    rank_i32,
                    epoch_i32,
                    eps_f32,
                    cfg=comb_cfg,
                    comb_slot0_off=comb_slot0_off,
                    comb_slot_bytes=comb_slot_bytes,
                    ag_slot0_off=ag_slot0_off,
                    ag_slot_bytes=ag_slot_bytes,
                    valid_rows_per_rank_i32=valid_rows_per_rank_i32,
                )
                if fx.const_expr(fuse_ag):
                    wave_in_wg = tid // fx.Int32(64)
                    lane = tid % fx.Int32(64)
                    ag_inbox_slot_va = (
                        ipc_me_va
                        + fx.Int64(ag_slot0_off)
                        + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
                    )
                    ag_self_va = ag_inbox_slot_va + fx.Int64(rank_i32) * fx.Int64(
                        l_rows_i32
                    ) * fx.Int64(comb_cfg.out_row_bytes)
                    ag_scale_base_off = (
                        fx.Int64(comb_cfg.world)
                        * fx.Int64(l_rows_i32)
                        * fx.Int64(comb_cfg.out_row_bytes)
                    )
                    ag_self_scale_va = (
                        ag_inbox_slot_va
                        + ag_scale_base_off
                        + fx.Int64(rank_i32)
                        * fx.Int64(l_rows_i32)
                        * fx.Int64(scale_row_bytes)
                    )
                    ag_res_base_off = ag_scale_base_off + fx.Int64(
                        comb_cfg.world
                    ) * fx.Int64(l_rows_i32) * fx.Int64(scale_row_bytes)
                    ag_self_res_va = (
                        ag_inbox_slot_va
                        + ag_res_base_off
                        + fx.Int64(rank_i32)
                        * fx.Int64(l_rows_i32)
                        * fx.Int64(comb_cfg.model_dim * 2)
                    )
                    owner_out_bytes = valid_owner_rows_i32 * fx.Int32(
                        comb_cfg.out_row_bytes
                    )
                    owner_scale_bytes = valid_owner_rows_i32 * fx.Int32(scale_row_bytes)
                    owner_res_bytes = valid_owner_rows_i32 * fx.Int32(
                        comb_cfg.model_dim * 2
                    )
                    max_cu_ag_bytes = cl.CU_PUSH_MAX_PHASE_BYTES // (
                        comb_cfg.world - 1
                    )
                    use_cu_ag = (
                        (scale_row_bytes == 0)
                        and (comb_cfg.epi_mode != "add_rmsnorm")
                    ) and (owner_out_bytes <= fx.Int32(max_cu_ag_bytes))

                    isa.wait_vmcnt_barrier(0)
                    if use_cu_ag:
                        if tid == fx.Int32(0):
                            ag_rdy_va = ctrl_slot_va + fx.Int64(cl.CTRL_P2_DONE * 4)
                            isa.agent_atomic_add_i32(ag_rdy_va, fx.Int32(1))
                            while isa.agent_ld_u32(ag_rdy_va) < grid_x:
                                rocdl.s_sleep(1)
                        isa.s_barrier()
                        # Direct CU AUX_SYS push to peers' ag_inbox (bypasses SDMA ring overhead)
                        if owner_out_bytes > fx.Int32(0):
                            src_rsrc = isa.buf_rsrc(ag_self_va, owner_out_bytes)
                            stride_cu = grid_x * fx.Int32(cl.BLOCK_THREADS * 16)
                            base_cu = (
                                wg_x * fx.Int32(cl.BLOCK_THREADS) + tid
                            ) * fx.Int32(16)
                            for p in fx.range_constexpr(comb_cfg.world):
                                p_i32 = fx.Int32(p)
                                if p_i32 != rank_i32:
                                    p_ipc_va = isa.agent_ld_u64(
                                        peer_ipc_tab_va + fx.Int64(p_i32) * fx.Int64(8)
                                    )
                                    p_dst_va = (
                                        p_ipc_va
                                        + fx.Int64(ag_slot0_off)
                                        + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
                                        + fx.Int64(rank_i32)
                                        * fx.Int64(l_rows_i32)
                                        * fx.Int64(comb_cfg.out_row_bytes)
                                    )
                                    dst_rsrc = isa.buf_rsrc(p_dst_va, owner_out_bytes)
                                    off_c = base_cu
                                    while off_c < owner_out_bytes:
                                        v4_c = isa.buf_load_v4i32(
                                            src_rsrc, off_c, 0, aux=isa.AUX_SYS
                                        )
                                        isa.wait_vmcnt(0)
                                        isa.buf_store_v4i32(
                                            v4_c, dst_rsrc, off_c, 0, aux=isa.AUX_SYS
                                        )
                                        off_c = off_c + stride_cu
                        isa.wait_vmcnt_barrier(0)
                        if tid == fx.Int32(0):
                            wg_done = isa.agent_atomic_add_i32(
                                ctrl_slot_va + fx.Int64(cl.CTRL_ALL_DONE * 4),
                                fx.Int32(1),
                            )
                            if (wg_done + fx.Int32(1)) == grid_x:
                                epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
                                for p in fx.range_constexpr(comb_cfg.world):
                                    p_i32 = fx.Int32(p)
                                    if p_i32 != rank_i32:
                                        p_ipc_va = isa.agent_ld_u64(
                                            peer_ipc_tab_va
                                            + fx.Int64(p_i32) * fx.Int64(8)
                                        )
                                        p_flag_va = (
                                            p_ipc_va
                                            + fx.Int64(
                                                cl.flag_byte_offset(cl.PH_COMB_AG, 0, 0)
                                            )
                                            + fx.Int64(rank_i32) * fx.Int64(8)
                                        )
                                        isa.sys_st_u64(p_flag_va, epoch_u64)
                                isa.wait_vmcnt(0)
                                isa.agent_st_u32(
                                    ctrl_slot_va + fx.Int64(cl.CTRL_M_LOCAL * 4),
                                    fx.Int32(1),
                                )
                            else:
                                while (
                                    isa.agent_ld_u32(
                                        ctrl_slot_va + fx.Int64(cl.CTRL_M_LOCAL * 4)
                                    )
                                    == fx.Int32(0)
                                ):
                                    rocdl.s_sleep(1)
                    else:
                        if tid == fx.Int32(0):
                            wg_done = isa.agent_atomic_add_i32(
                                ctrl_slot_va + fx.Int64(cl.CTRL_ALL_DONE * 4),
                                fx.Int32(1),
                            )
                            if (wg_done + fx.Int32(1)) == grid_x:
                                epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
                                for p in fx.range_constexpr(comb_cfg.world):
                                    p_i32 = fx.Int32(p)
                                    if p_i32 != rank_i32:
                                        p_ipc_va = isa.agent_ld_u64(
                                            peer_ipc_tab_va
                                            + fx.Int64(p_i32) * fx.Int64(8)
                                        )
                                        p_slot_va = (
                                            p_ipc_va
                                            + fx.Int64(ag_slot0_off)
                                            + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
                                        )
                                        p_dst_va = p_slot_va + fx.Int64(
                                            rank_i32
                                        ) * fx.Int64(l_rows_i32) * fx.Int64(
                                            comb_cfg.out_row_bytes
                                        )
                                        p_flag_va = (
                                            p_ipc_va
                                            + fx.Int64(
                                                cl.flag_byte_offset(cl.PH_COMB_AG, 0, 0)
                                            )
                                            + fx.Int64(rank_i32) * fx.Int64(8)
                                        )
                                        if fx.const_expr(
                                            scale_row_bytes > 0
                                            or comb_cfg.epi_mode == "add_rmsnorm"
                                        ):
                                            if owner_out_bytes > fx.Int32(0):
                                                copies: list[
                                                    tuple[fx.Int64, fx.Int64, fx.Int32]
                                                ] = [
                                                    (
                                                        ag_self_va,
                                                        p_dst_va,
                                                        owner_out_bytes,
                                                    ),
                                                ]
                                                if fx.const_expr(scale_row_bytes > 0):
                                                    p_dst_scale_va = (
                                                        p_slot_va
                                                        + ag_scale_base_off
                                                        + fx.Int64(rank_i32)
                                                        * fx.Int64(l_rows_i32)
                                                        * fx.Int64(scale_row_bytes)
                                                    )
                                                    copies.append(
                                                        (
                                                            ag_self_scale_va,
                                                            p_dst_scale_va,
                                                            owner_scale_bytes,
                                                        )
                                                    )
                                                if fx.const_expr(
                                                    comb_cfg.epi_mode == "add_rmsnorm"
                                                ):
                                                    p_dst_res_va = (
                                                        p_slot_va
                                                        + ag_res_base_off
                                                        + fx.Int64(rank_i32)
                                                        * fx.Int64(l_rows_i32)
                                                        * fx.Int64(
                                                            comb_cfg.model_dim * 2
                                                        )
                                                    )
                                                    copies.append(
                                                        (
                                                            ag_self_res_va,
                                                            p_dst_res_va,
                                                            owner_res_bytes,
                                                        )
                                                    )
                                                sdma.sdma_put_batched_1d(
                                                    handles_va,
                                                    p_i32,
                                                    copies,
                                                    p_flag_va,
                                                    epoch_u64,
                                                )
                                            else:
                                                isa.sys_st_u64(p_flag_va, epoch_u64)
                                                isa.wait_vmcnt(0)
                                        else:
                                            cond_va = ipc_me_va + fx.Int64(
                                                cl.IPC_COND_FLAGS_BASE
                                                + (
                                                    (slot * fx.Int32(8) + p_i32)
                                                    * fx.Int32(32)
                                                    + fx.Int32(31)
                                                )
                                                * fx.Int32(4)
                                            )
                                            sdma.sdma_put_1d(
                                                handles_va,
                                                p_i32,
                                                ag_self_va,
                                                p_dst_va,
                                                owner_out_bytes,
                                                p_flag_va,
                                                epoch_u64,
                                                cond_flag_va=cond_va,
                                            )
                                isa.wait_vmcnt(0)
                                isa.agent_st_u32(
                                    ctrl_slot_va + fx.Int64(cl.CTRL_M_LOCAL * 4),
                                    fx.Int32(1),
                                )
                            else:
                                while (
                                    isa.agent_ld_u32(
                                        ctrl_slot_va + fx.Int64(cl.CTRL_M_LOCAL * 4)
                                    )
                                    == fx.Int32(0)
                                ):
                                    rocdl.s_sleep(1)
                    isa.s_barrier()
                    if wave_in_wg == fx.Int32(0):
                        sdma.wait_ipc_flags_sys(
                            ipc_me_va,
                            cl.PH_COMB_AG,
                            0,
                            rank_i32,
                            epoch_i32,
                            comb_cfg.world,
                            lane,
                            err_va,
                        )
                    isa.s_barrier()
                    eff_valid_per_rank = (
                        (valid_rows_per_rank_i32 >= fx.Int32(0)).select(
                            valid_rows_per_rank_i32, l_rows_i32
                        )
                        if comb_cfg.input_sp
                        else l_rows_i32
                    )
                    stride_b = grid_x * fx.Int32(cl.BLOCK_THREADS * 16)
                    base_off_b = (wg_x * fx.Int32(cl.BLOCK_THREADS) + tid) * fx.Int32(
                        16
                    )
                    for p in fx.range_constexpr(comb_cfg.world):
                        p_i32 = fx.Int32(p)
                        if p_i32 != rank_i32:
                            if fx.const_expr(comb_cfg.input_sp):
                                p_row_start = p_i32 * eff_valid_per_rank
                                valid_p = eff_valid_per_rank
                            else:
                                p_row_start = p_i32 * l_rows_i32
                                rem_p = t_global_i32 - p_row_start
                                valid_p = (rem_p > fx.Int32(0)).select(
                                    (rem_p < l_rows_i32).select(rem_p, l_rows_i32),
                                    fx.Int32(0),
                                )
                            p_bytes = valid_p * fx.Int32(comb_cfg.out_row_bytes)
                            if p_bytes > fx.Int32(0):
                                src_p_va = ag_inbox_slot_va + fx.Int64(p) * fx.Int64(
                                    l_rows_i32
                                ) * fx.Int64(comb_cfg.out_row_bytes)
                                dst_p_va = out_va + fx.Int64(p_row_start) * fx.Int64(
                                    comb_cfg.out_row_bytes
                                )
                                src_p_rsrc = isa.buf_rsrc(src_p_va, p_bytes)
                                dst_p_rsrc = isa.buf_rsrc(dst_p_va, p_bytes)
                                off_b = base_off_b
                                while off_b < p_bytes:
                                    v4_ag = isa.buf_load_v4i32(
                                        src_p_rsrc, off_b, 0, aux=isa.AUX_SYS
                                    )
                                    isa.wait_vmcnt(0)
                                    isa.buf_store_v4i32(
                                        v4_ag, dst_p_rsrc, off_b, 0, aux=isa.AUX_SC1
                                    )
                                    off_b = off_b + stride_b
                                if fx.const_expr(scale_row_bytes > 0):
                                    p_sc_bytes = valid_p * fx.Int32(scale_row_bytes)
                                    src_sc_va = (
                                        ag_inbox_slot_va
                                        + ag_scale_base_off
                                        + fx.Int64(p)
                                        * fx.Int64(l_rows_i32)
                                        * fx.Int64(scale_row_bytes)
                                    )
                                    dst_sc_va = out_scale_va + fx.Int64(
                                        p_row_start
                                    ) * fx.Int64(scale_row_bytes)
                                    src_sc_rsrc = isa.buf_rsrc(src_sc_va, p_sc_bytes)
                                    dst_sc_rsrc = isa.buf_rsrc(dst_sc_va, p_sc_bytes)
                                    off_s = base_off_b
                                    while off_s < p_sc_bytes:
                                        v4_sc = isa.buf_load_v4i32(
                                            src_sc_rsrc, off_s, 0, aux=isa.AUX_SYS
                                        )
                                        isa.wait_vmcnt(0)
                                        isa.buf_store_v4i32(
                                            v4_sc,
                                            dst_sc_rsrc,
                                            off_s,
                                            0,
                                            aux=isa.AUX_SC1,
                                        )
                                        off_s = off_s + stride_b
                                if fx.const_expr(comb_cfg.epi_mode == "add_rmsnorm"):
                                    p_res_bytes = valid_p * fx.Int32(
                                        comb_cfg.model_dim * 2
                                    )
                                    src_res_va = (
                                        ag_inbox_slot_va
                                        + ag_res_base_off
                                        + fx.Int64(p)
                                        * fx.Int64(l_rows_i32)
                                        * fx.Int64(comb_cfg.model_dim * 2)
                                    )
                                    dst_res_va = residual_out_va + fx.Int64(
                                        p_row_start
                                    ) * fx.Int64(comb_cfg.model_dim * 2)
                                    src_res_rsrc = isa.buf_rsrc(
                                        src_res_va, p_res_bytes
                                    )
                                    dst_res_rsrc = isa.buf_rsrc(
                                        dst_res_va, p_res_bytes
                                    )
                                    off_r = base_off_b
                                    while off_r < p_res_bytes:
                                        v4_r = isa.buf_load_v4i32(
                                            src_res_rsrc, off_r, 0, aux=isa.AUX_SYS
                                        )
                                        isa.wait_vmcnt(0)
                                        isa.buf_store_v4i32(
                                            v4_r,
                                            dst_res_rsrc,
                                            off_r,
                                            0,
                                            aux=isa.AUX_SC1,
                                        )
                                        off_r = off_r + stride_b
                    _emit_clear_next_ctrl_and_inc_epoch(
                        ctrl_va,
                        ctrl_slot_va,
                        epoch_va,
                        epoch_i32,
                        peer_ipc_tab_va,
                        rank_i32,
                        tid,
                        wg_x,
                        grid_x,
                        world=comb_cfg.world,
                        output_sp=comb_cfg.output_sp,
                        done_word_offset=cl.CTRL_P1_WGS_DONE,
                    )
                elif fx.const_expr(comb_cfg.output_sp or comb_cfg.world == 1):
                    _emit_clear_next_ctrl_and_inc_epoch(
                        ctrl_va,
                        ctrl_slot_va,
                        epoch_va,
                        epoch_i32,
                        peer_ipc_tab_va,
                        rank_i32,
                        tid,
                        wg_x,
                        grid_x,
                        world=comb_cfg.world,
                        output_sp=comb_cfg.output_sp,
                        done_word_offset=cl.CTRL_ALL_DONE,
                    )

        rocdl.sched_barrier(0)

    @flyc.jit
    def _launch(
        ctx_ptrs_va: fx.Int64,
        xq_va: fx.Int64,
        xs_va: fx.Int64,
        w1_va: fx.Int64,
        w1s_va: fx.Int64,
        w2_va: fx.Int64,
        w2s_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        disp_send_idx_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        ctrl_va: fx.Int64,
        ipc_me_va: fx.Int64,
        epoch_va: fx.Int64,
        out_va: fx.Int64,
        out_scale_va: fx.Int64,
        residual_va: fx.Int64,
        residual_out_va: fx.Int64,
        norm_weight_va: fx.Int64,
        t_in_i32: fx.Int32,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        m_partial_rows_i32: fx.Int32,
        max_tiles_i32: fx.Int32,
        xq_b_i32: fx.Int32,
        xs_b_i32: fx.Int32,
        rank_i32: fx.Int32,
        use_route_i32: fx.Int32,
        use_s8_i32: fx.Int32,
        situ_beta1: fx.Float32,
        situ_beta2: fx.Float32,
        clamp_limit: fx.Float32,
        eps_f32: fx.Float32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _smallt_kernel(
            ctx_ptrs_va,
            xq_va,
            xs_va,
            w1_va,
            w1s_va,
            w2_va,
            w2s_va,
            sorted_eids_va,
            disp_send_idx_va,
            disp_send_cnts_va,
            ctrl_va,
            ipc_me_va,
            epoch_va,
            out_va,
            out_scale_va,
            residual_va,
            residual_out_va,
            norm_weight_va,
            t_in_i32,
            t_global_i32,
            l_rows_i32,
            valid_owner_rows_i32,
            valid_rows_per_rank_i32,
            m_partial_rows_i32,
            max_tiles_i32,
            xq_b_i32,
            xs_b_i32,
            rank_i32,
            use_route_i32,
            use_s8_i32,
            situ_beta1,
            situ_beta2,
            clamp_limit,
            eps_f32,
        ).launch(grid=(cl.NUM_CUS, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


def get_compiled_pipeline(key: PipelineKey) -> dict:
    """Compile and cache all kernels for a PipelineKey."""
    cached = _PIPELINE_CACHE.get(key)
    if cached is not None:
        return cached

    world = key.tp_size * key.ep_size
    e_loc = key.num_experts_total // key.ep_size
    bd_win, n_win, win_widths = cl.select_bd_windows(
        key.model_dim,
        1024 if key.small_t_fused else 2048,
        small_t_fused=key.small_t_fused,
        inter_dim_loc=key.inter_dim_loc,
        ep_size=key.ep_size,
    )

    disp_group_sync = False
    experts_per_disp_group = (e_loc + key.g_exp - 1) // key.g_exp
    use_disp_inbox = False

    gemm1_cfg = g1.Gemm1Config(
        model_dim=key.model_dim,
        inter_dim_loc=key.inter_dim_loc,
        num_experts_loc=e_loc,
        a_dtype=key.a_dtype,
        w1_dtype=key.w1_dtype,
        h_dtype=key.h_dtype,
        act=key.act,
        tile_mode=(
            "small_m"
            if key.small_t_fused
            else ("auto" if key.inter_dim_loc >= 768 else "l2_sweep")
        ),
        disp_group_sync=disp_group_sync,
        experts_per_disp_group=experts_per_disp_group,
        world=world,
    )
    tp1 = g1.resolve_tile_params(gemm1_cfg)
    bm_gemm1 = tp1["bm_total"]
    block_m_sort = 32 if key.small_t_fused else 64
    gemm2_bm = 32 if key.small_t_fused else (128 if key.inter_dim_loc >= 640 else 64)

    gemm2_cfg = g2.Gemm2Config(
        model_dim=key.model_dim,
        inter_dim_loc=key.inter_dim_loc,
        num_experts_loc=e_loc,
        topk=key.topk,
        bd_win=bd_win,
        h_dtype=key.h_dtype,
        w2_dtype=key.w2_dtype,
        p_dtype=key.p_dtype,
        mode="long_k_pingpong" if key.small_t_fused_lds_h else "auto",
        bm_total=gemm2_bm,
        compact_partials=(key.ep_size > 1),
        p_streaming_nt=(
            (n_win >= 3)
            or (world > 1 and not key.small_t_fused)
            or (key.ep_size <= 2 and not key.small_t_fused)
            or (key.small_t_fused_lds_h and world > 1)
        ),
    )

    comb_cfg = ce.CombineEpiConfig(
        model_dim=key.model_dim,
        bd_win=bd_win,
        world=world,
        tp_size=key.tp_size,
        ep_size=key.ep_size,
        topk=key.topk,
        p_dtype=key.p_dtype,
        wire_format=key.wire_format,
        dense_combine=key.dense_combine,
        output_sp=key.output_sp,
        epi_mode=key.epi_mode,
        out_dtype=key.out_dtype,
        unit_offset_norm=key.unit_offset_norm,
        tp2_relays=key.tp2_relays,
        input_sp=key.input_sp,
        compress_ag_int4=key.compress_ag_int4,
        p_streaming_nt=gemm2_cfg.p_streaming_nt,
        windows=win_widths,
    )

    prenorm_win_int4_ag = False
    band_pipelined_ag = False
    pipelined_owner_reduce = band_pipelined_ag or (
        (not key.small_t_fused)
        and (world > 1)
        and comb_cfg.dense_combine
        and (not comb_cfg.output_sp)
        and (key.epi_mode == "raw_bf16")
        and (key.out_dtype == "bf16")
        and (not comb_cfg.compress_ag_int4)
        and (not (world == 2 and key.tp2_relays > 0))
        and (n_win >= 2)
    )

    if key.ep_size >= 4:
        k_g2 = 26
    elif key.ep_size == 2:
        k_g2 = 24
    elif key.topk >= 12:
        k_g2 = 20
    else:
        k_g2 = 22

    gemm1_lds_bytes = g1.compute_gemm1_lds_bytes(gemm1_cfg)
    use_grandpipe = (
        (not key.small_t_fused)
        and (world > 1)
        and (not comb_cfg.output_sp)
        and (key.epi_mode == "raw_bf16")
        and (not key.fuse_w0_on_p1)
        and (gemm1_lds_bytes > (cl.MAX_LDS_BYTES // 2))
        and (not comb_cfg.compress_ag_int4)
    )
    use_small_t_grandpipe = False

    bundle = {
        "bd_win": bd_win,
        "n_win": n_win,
        "win_widths": win_widths,
        "bm_gemm1": bm_gemm1,
        "block_m_sort": block_m_sort,
        "experts_per_disp_group": experts_per_disp_group,
        "gemm1_cfg": gemm1_cfg,
        "gemm2_cfg": gemm2_cfg,
        "comb_cfg": comb_cfg,
        "build_tile_meta": _compile_build_tile_meta_kernel(
            e_loc, block_m_sort, bm_gemm1, gemm2_bm
        ),
        "pipelined_owner_reduce": pipelined_owner_reduce,
        "band_pipelined_ag": band_pipelined_ag,
        "prenorm_win_int4_ag": prenorm_win_int4_ag,
    }

    if key.ep_size > 1:
        bundle["compact_ep_route"] = _compile_compact_ep_route_kernels(key.topk)

    if use_small_t_grandpipe:
        bundle["small_t_grandpipe"] = _compile_small_t_grandpipe_wrapper(
            gemm1_cfg,
            gemm2_cfg,
            comb_cfg,
            key.disp_slot0_off,
            key.disp_slot_bytes,
            key.comb_slot0_off,
            key.comb_slot_bytes,
            key.ag_slot0_off,
            key.ag_slot_bytes,
            dense_mode=key.dense_mode,
            g_exp=key.g_exp,
        )
    elif use_grandpipe:
        bundle["grandpipe"] = _compile_grandpipe_persistent_wrapper(
            gemm1_cfg,
            gemm2_cfg,
            comb_cfg,
            key.disp_slot0_off,
            key.disp_slot_bytes,
            key.comb_slot0_off,
            key.comb_slot_bytes,
            key.ag_slot0_off,
            key.ag_slot_bytes,
            k_gemm2=k_g2,
            dense_mode=key.dense_mode,
            g_exp=key.g_exp,
            pipelined_owner_reduce=pipelined_owner_reduce,
            band_pipelined_ag=band_pipelined_ag,
            prenorm_win_int4_ag=prenorm_win_int4_ag,
        )
    else:
        bundle["ksum_win"] = _compile_ksum_win_wrapper(
            comb_cfg, key.comb_slot0_off, key.comb_slot_bytes
        )
        bundle["combine_epi"] = _compile_combine_epi_wrapper(
            comb_cfg,
            key.comb_slot0_off,
            key.comb_slot_bytes,
            key.ag_slot0_off,
            key.ag_slot_bytes,
            pipelined_owner_reduce=pipelined_owner_reduce,
        )
        if key.small_t_fused_lds_h:
            bundle["fused_g1_g2"] = _compile_fused_g1_g2_lds_h_wrapper(
                gemm1_cfg,
                gemm2_cfg,
                use_disp_inbox=use_disp_inbox,
                disp_slot0_off=key.disp_slot0_off,
                disp_slot_bytes=key.disp_slot_bytes,
            )
        else:
            if key.fuse_w0_on_p1:
                g2_w0_cfg = g2.Gemm2Config(
                    model_dim=key.model_dim,
                    inter_dim_loc=key.inter_dim_loc,
                    num_experts_loc=e_loc,
                    topk=key.topk,
                    bd_win=win_widths[0],
                    h_dtype=key.h_dtype,
                    w2_dtype=key.w2_dtype,
                    p_dtype=key.p_dtype,
                    mode="long_k_pingpong",
                    bm_total=bm_gemm1,
                    compact_partials=(key.ep_size > 1),
                    p_streaming_nt=gemm2_cfg.p_streaming_nt,
                )
                bundle["gemm1_plus_w0"] = _compile_fused_g1_g2_lds_h_wrapper(
                    gemm1_cfg,
                    g2_w0_cfg,
                    use_disp_inbox=use_disp_inbox,
                    disp_slot0_off=key.disp_slot0_off,
                    disp_slot_bytes=key.disp_slot_bytes,
                    also_write_global_h=True,
                )
            else:
                bundle["gemm1"] = _compile_gemm1_wrapper(
                    gemm1_cfg,
                    use_disp_inbox=use_disp_inbox,
                    disp_slot0_off=key.disp_slot0_off,
                    disp_slot_bytes=key.disp_slot_bytes,
                )
            if (not key.small_t_fused) and world > 1:
                bundle["persistent_p2"] = _compile_persistent_phase2_wrapper(
                    gemm2_cfg,
                    comb_cfg,
                    key.comb_slot0_off,
                    key.comb_slot_bytes,
                    key.ag_slot0_off,
                    key.ag_slot_bytes,
                    k_gemm2=k_g2,
                    fuse_w0_on_p1=key.fuse_w0_on_p1,
                    pipelined_owner_reduce=pipelined_owner_reduce,
                )
            else:
                bundle["gemm2_win"] = _compile_gemm2_win_wrapper(gemm2_cfg)

        if world > 1 and (not key.output_sp) and key.compress_ag_int4:
            bundle["output_ag"] = _compile_output_ag_wrapper(
                comb_cfg, key.ag_slot0_off, key.ag_slot_bytes
            )

    if world > 1 and key.input_sp:
        if key.output_sp:
            bundle["wait_prev_epoch"] = _compile_wait_ipc_kernel(
                world, cl.PH_DISP_CNT, 1, include_self=False, epoch_delta=-1
            )
        if key.dense_mode:
            bundle["disp_unpack_meta"] = _compile_disp_unpack_meta_kernel(
                world,
                key.topk,
                key.disp_slot0_off,
                key.disp_slot_bytes,
                mode="meta_only",
                wait_phase=cl.PH_DISP_CNT,
                wait_sub_idx=2,
            )
            bundle["disp_unpack_xq_xs"] = _compile_disp_unpack_meta_kernel(
                world,
                key.topk,
                key.disp_slot0_off,
                key.disp_slot_bytes,
                mode="xq_xs_only",
                wait_phase=cl.PH_DISP_DATA,
                wait_sub_idx=0,
            )
            bundle["disp_ag"] = _compile_dispatch_ag_kernel(
                world, key.disp_slot0_off, key.disp_slot_bytes
            )
        else:
            bundle["disp_unpack_meta"] = _compile_disp_unpack_meta_kernel(
                world,
                key.topk,
                key.disp_slot0_off,
                key.disp_slot_bytes,
                mode="meta_only",
                wait_phase=cl.PH_DISP_DATA,
                wait_sub_idx=key.g_exp,
            )
            bundle["disp_unpack_xq_xs"] = _compile_disp_unpack_meta_kernel(
                world,
                key.topk,
                key.disp_slot0_off,
                key.disp_slot_bytes,
                mode="xq_xs_only",
                wait_phase=cl.PH_DISP_DATA,
                wait_sub_idx=key.g_exp - 1,
            )
            bundle["ep_pack"] = _compile_sparse_ep_pack_kernel(
                world, key.g_exp, key.topk, experts_per_disp_group, key.tp_size, e_loc
            )
            bundle["ep_cnt_exch"] = _compile_ep_count_exchange_kernel(world, key.g_exp)
            bundle["ep_send_sdma"] = _compile_ep_send_sdma_kernel(
                world, key.g_exp, key.disp_slot0_off, key.disp_slot_bytes
            )

    if world == 2 and key.tp2_relays > 0:
        bundle["tp2_relay_prepost_key"] = (
            key.tp2_relays,
            n_win,
            bd_win,
            key.model_dim,
            key.wire_format,
            key.comb_slot0_off,
            key.comb_slot_bytes,
        )

    _PIPELINE_CACHE[key] = bundle
    return bundle


def quantize_input_mx(
    x: torch.Tensor,
    a_dtype: str,
    x_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 input to MXFP8/MXFP4, or validate pre-quantized (x, x_scale)."""
    if x.shape[0] == 0:
        d = x.shape[1]
        q_cols = d // 2 if a_dtype == "fp4" else d
        return (
            torch.empty((0, q_cols), dtype=torch.uint8, device=x.device),
            torch.empty((0, d // 32), dtype=torch.uint8, device=x.device),
        )
    if x.dtype == torch.bfloat16:
        if a_dtype == "fp8":
            xq, xs = aiter.per_1x32_mx_quant_hip(
                x, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
            )
        elif a_dtype == "fp4":
            xq, xs = aiter.per_1x32_mx_quant_hip(x, quant_dtype=dtypes.fp4x2)
        else:
            raise ValueError(f"Unsupported a_dtype={a_dtype!r}")
        return xq.view(torch.uint8).contiguous(), xs.view(torch.uint8).contiguous()

    if x_scale is None:
        raise ValueError("x_scale must be provided when x is pre-quantized")
    return x.view(torch.uint8).contiguous(), x_scale.view(torch.uint8).contiguous()


def build_compact_ep_route_index(
    sorted_ids: torch.Tensor,
    t_in: int,
    topk: int,
    m_padded: int,
    tok_part_off: torch.Tensor,
    route_dst_row: torch.Tensor,
) -> None:
    """Build (tok_part_off, route_dst_row) ordered by slot 0 < 1 < ... < k-1 (zero host sync)."""
    sids = sorted_ids[:m_padded]
    tok = sids & 0xFFFFFF
    slot = (sids >> 24) & 0xFF
    valid = (tok >= 0) & (tok < t_in) & (slot >= 0) & (slot < topk)

    dev = sorted_ids.device
    hit_mask = torch.zeros((t_in, topk), dtype=torch.int32, device=dev)
    safe_tok = torch.where(valid, tok, 0).long()
    safe_slot = torch.where(valid, slot, 0).long()
    ones = valid.to(torch.int32)
    hit_mask.index_put_((safe_tok, safe_slot), ones, accumulate=True)
    hit_mask = (hit_mask > 0).to(torch.int32)

    tok_counts = hit_mask.sum(dim=1, dtype=torch.int32)
    tok_part_off[0].zero_()
    torch.cumsum(tok_counts, dim=0, dtype=torch.int32, out=tok_part_off[1 : t_in + 1])

    slot_local_rank = torch.cumsum(hit_mask, dim=1, dtype=torch.int32) - 1
    dst_rows = torch.where(
        valid,
        tok_part_off[safe_tok] + slot_local_rank[safe_tok, safe_slot],
        torch.full_like(sids, -1),
    )
    route_dst_row[:m_padded].copy_(dst_rows)


def _compile_sparse_ep_pack_kernel(
    world: int,
    g_exp: int,
    topk: int,
    experts_per_disp_group: int,
    tp_size: int,
    e_loc: int,
):
    """Compile zero-alloc 2-kernel sparse EP dispatch packer: plan (grid=world) + copy (grid=256)."""
    off_hist = 0
    off_base = (g_exp + 1) * 4
    off_scan_hit = off_base + (g_exp + 1) * 4
    off_tot_hit = off_scan_hit + 32
    off_scan_grp = off_tot_hit + 4
    off_tot_grp = off_scan_grp + 32
    lds_bytes = ((off_tot_grp + 19) // 16) * 16

    @fx.struct
    class SharedEpPack:
        __annotations__ = {"arena": fx.Array[fx.Int8, lds_bytes, 16]}

    @flyc.kernel(
        name=f"gm_ep_pack_plan_w{world}_g{g_exp}_k{topk}_e{e_loc}",
        known_block_size=[cl.BLOCK_THREADS, 1, 1],
    )
    def _plan_kernel(
        topk_ids_va: fx.Int64,
        first_grp_va: fx.Int64,
        send_grp_cnts_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        disp_send_idx_va: fx.Int64,
        pack_src_row_va: fx.Int64,
        ro_send_va: fx.Int64,
        valid_rows_i32: fx.Int32,
        l_rows_i32: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(SharedEpPack).peek()
        lds_base = fx.Int32(fx.ptrtoint(lds.arena.ptr))
        tid = fx.Int32(gpu.thread_id("x"))
        wave = tid >> fx.Int32(6)
        lane = tid & fx.Int32(63)
        p = fx.Int32(gpu.block_id("x"))
        dst_ep = p // fx.Int32(tp_size)

        if tid <= fx.Int32(g_exp):
            ce._lds_store_i32(
                lds_base + fx.Int32(off_hist) + tid * fx.Int32(4), fx.Int32(0)
            )
        isa.s_barrier()

        # Pass 1: find first hit group per (peer, row) and build LDS group histogram
        r = tid
        while r < valid_rows_i32:
            fg = fx.Int32(g_exp)
            for k in fx.range_constexpr(topk):
                eid = isa.agent_ld_u32(
                    topk_ids_va
                    + (fx.Int64(r) * fx.Int64(topk) + fx.Int64(k)) * fx.Int64(4)
                )
                if eid >= fx.Int32(0):
                    ep_id = eid // fx.Int32(e_loc)
                    if ep_id == dst_ep:
                        grp = (eid % fx.Int32(e_loc)) // fx.Int32(
                            experts_per_disp_group
                        )
                        fg = (grp < fg).select(grp, fg)
            isa.agent_st_u32(
                first_grp_va
                + (fx.Int64(p) * fx.Int64(l_rows_i32) + fx.Int64(r)) * fx.Int64(4),
                fg,
            )
            _lds_atomic_add_i32(
                lds_base + fx.Int32(off_hist) + fg * fx.Int32(4), fx.Int32(1)
            )
            r = r + fx.Int32(cl.BLOCK_THREADS)
        isa.s_barrier()

        # Exclusive prefix sum of grp_hist[0..g_exp-1] -> send_grp_cnts & disp_send_cnts
        if tid == fx.Int32(0):
            acc = fx.Int32(0)
            for g in fx.range_constexpr(g_exp):
                ce._lds_store_i32(lds_base + fx.Int32(off_base + g * 4), acc)
                cnt = ce._lds_load_i32(lds_base + fx.Int32(off_hist + g * 4))
                isa.agent_st_u32(
                    send_grp_cnts_va
                    + (fx.Int64(p) * fx.Int64(16) + fx.Int64(g)) * fx.Int64(4),
                    cnt,
                )
                acc = acc + cnt
            isa.agent_st_u32(disp_send_cnts_va + fx.Int64(p) * fx.Int64(4), acc)
            for g in fx.range_constexpr(g_exp, 16):
                isa.agent_st_u32(
                    send_grp_cnts_va
                    + (fx.Int64(p) * fx.Int64(16) + fx.Int64(g)) * fx.Int64(4),
                    fx.Int32(0),
                )
        isa.s_barrier()

        # Pass 2: deterministic ascending token order across 512-row chunks
        running_hit = fx.Int32(0)
        base_r = fx.Int32(0)
        while base_r < valid_rows_i32:
            r_c = base_r + tid
            in_r = r_c < valid_rows_i32
            fg = (
                isa.agent_ld_u32(
                    first_grp_va
                    + (fx.Int64(p) * fx.Int64(l_rows_i32) + fx.Int64(r_c)) * fx.Int64(4)
                )
                if in_r
                else fx.Int32(g_exp)
            )
            hit = (fg < fx.Int32(g_exp)).select(fx.Int32(1), fx.Int32(0))
            h_incl = _wave_incl_scan_i32(hit)
            if lane == fx.Int32(63):
                ce._lds_store_i32(
                    lds_base + fx.Int32(off_scan_hit) + wave * fx.Int32(4), h_incl
                )
            isa.s_barrier()
            if wave == fx.Int32(0):
                wh = (
                    ce._lds_load_i32(
                        lds_base + fx.Int32(off_scan_hit) + lane * fx.Int32(4)
                    )
                    if lane < fx.Int32(8)
                    else fx.Int32(0)
                )
                wh_i = _wave_incl_scan_i32(wh)
                if lane < fx.Int32(8):
                    ce._lds_store_i32(
                        lds_base + fx.Int32(off_scan_hit) + lane * fx.Int32(4),
                        wh_i - wh,
                    )
                if lane == fx.Int32(7):
                    ce._lds_store_i32(lds_base + fx.Int32(off_tot_hit), wh_i)
            isa.s_barrier()
            w_off_h = ce._lds_load_i32(
                lds_base + fx.Int32(off_scan_hit) + wave * fx.Int32(4)
            )
            hit_pos = running_hit + w_off_h + (h_incl - hit)
            if hit != fx.Int32(0):
                isa.agent_st_u32(
                    disp_send_idx_va
                    + (fx.Int64(p) * fx.Int64(l_rows_i32) + fx.Int64(hit_pos))
                    * fx.Int64(4),
                    r_c,
                )
            running_hit = running_hit + ce._lds_load_i32(
                lds_base + fx.Int32(off_tot_hit)
            )

            for g in fx.range_constexpr(g_exp):
                in_g = (fg == fx.Int32(g)).select(fx.Int32(1), fx.Int32(0))
                g_incl = _wave_incl_scan_i32(in_g)
                if lane == fx.Int32(63):
                    ce._lds_store_i32(
                        lds_base + fx.Int32(off_scan_grp) + wave * fx.Int32(4), g_incl
                    )
                isa.s_barrier()
                if wave == fx.Int32(0):
                    wg = (
                        ce._lds_load_i32(
                            lds_base + fx.Int32(off_scan_grp) + lane * fx.Int32(4)
                        )
                        if lane < fx.Int32(8)
                        else fx.Int32(0)
                    )
                    wg_i = _wave_incl_scan_i32(wg)
                    if lane < fx.Int32(8):
                        ce._lds_store_i32(
                            lds_base + fx.Int32(off_scan_grp) + lane * fx.Int32(4),
                            wg_i - wg,
                        )
                    if lane == fx.Int32(7):
                        ce._lds_store_i32(lds_base + fx.Int32(off_tot_grp), wg_i)
                isa.s_barrier()
                w_off_g = ce._lds_load_i32(
                    lds_base + fx.Int32(off_scan_grp) + wave * fx.Int32(4)
                )
                g_cur = ce._lds_load_i32(lds_base + fx.Int32(off_base + g * 4))
                if in_g != fx.Int32(0):
                    dst_slot = g_cur + w_off_g + (g_incl - in_g)
                    isa.agent_st_u32(
                        pack_src_row_va
                        + (fx.Int64(p) * fx.Int64(l_rows_i32) + fx.Int64(dst_slot))
                        * fx.Int64(4),
                        r_c,
                    )
                    isa.agent_st_u32(
                        ro_send_va
                        + (fx.Int64(p) * fx.Int64(l_rows_i32) + fx.Int64(hit_pos))
                        * fx.Int64(4),
                        dst_slot,
                    )
                isa.s_barrier()
                if tid == fx.Int32(0):
                    ce._lds_store_i32(
                        lds_base + fx.Int32(off_base + g * 4),
                        g_cur + ce._lds_load_i32(lds_base + fx.Int32(off_tot_grp)),
                    )
                isa.s_barrier()
            base_r = base_r + fx.Int32(cl.BLOCK_THREADS)

    @flyc.kernel(
        name=f"gm_ep_pack_copy_w{world}_k{topk}",
        known_block_size=[256, 1, 1],
    )
    def _copy_kernel(
        xq_local_va: fx.Int64,
        xs_local_va: fx.Int64,
        topk_ids_va: fx.Int64,
        topk_w_va: fx.Int64,
        send_buf_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        pack_src_row_va: fx.Int64,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        ids_b: fx.Int32,
        w_b: fx.Int32,
        l_rows_i32: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wg = fx.Int32(gpu.block_id("x"))
        n_wgs = fx.Int32(gpu.grid_dim.x)
        w_l_rows = fx.Int64(world) * fx.Int64(l_rows_i32)
        xs_base_off = w_l_rows * fx.Int64(xq_b)
        ids_base_off = xs_base_off + w_l_rows * fx.Int64(xs_b)
        w_base_off = ids_base_off + w_l_rows * fx.Int64(ids_b)

        xq_rsrc = isa.buf_rsrc(xq_local_va, 0x7FFFF000)
        send_xq_rsrc = isa.buf_rsrc(send_buf_va, 0x7FFFF000)
        xq_v4s = xq_b // fx.Int32(16)
        xs_dws = xs_b // fx.Int32(4)
        ids_dws = ids_b // fx.Int32(4)
        w_dws = w_b // fx.Int32(4)

        for p in fx.range_constexpr(world):
            cnt_tot = isa._uni_i32(
                isa.agent_ld_u32(disp_send_cnts_va + fx.Int64(p) * fx.Int64(4))
            )
            dst_slot = wg
            while dst_slot < cnt_tot:
                p_off = fx.Int64(p) * fx.Int64(l_rows_i32) + fx.Int64(dst_slot)
                src_r = isa._uni_i32(
                    isa.agent_ld_u32(pack_src_row_va + p_off * fx.Int64(4))
                )
                # Coalesced dwordx4 copy for xq
                i_v4 = tid
                src_xq_b = src_r * xq_b
                dst_xq_b = (fx.Int32(p) * l_rows_i32 + dst_slot) * xq_b
                while i_v4 < xq_v4s:
                    v4 = isa.buf_load_v4i32(xq_rsrc, src_xq_b + i_v4 * fx.Int32(16), 0)
                    isa.buf_store_v4i32(
                        v4, send_xq_rsrc, dst_xq_b + i_v4 * fx.Int32(16), 0
                    )
                    i_v4 = i_v4 + fx.Int32(256)

                # Coalesced dword copy for xs, ids, w
                if tid < xs_dws:
                    v_xs = isa.agent_ld_u32(
                        xs_local_va
                        + (fx.Int64(src_r) * fx.Int64(xs_b))
                        + fx.Int64(tid) * fx.Int64(4)
                    )
                    isa.agent_st_u32(
                        send_buf_va
                        + xs_base_off
                        + p_off * fx.Int64(xs_b)
                        + fx.Int64(tid) * fx.Int64(4),
                        v_xs,
                    )
                if tid < ids_dws:
                    v_id = isa.agent_ld_u32(
                        topk_ids_va
                        + (fx.Int64(src_r) * fx.Int64(ids_b))
                        + fx.Int64(tid) * fx.Int64(4)
                    )
                    isa.agent_st_u32(
                        send_buf_va
                        + ids_base_off
                        + p_off * fx.Int64(ids_b)
                        + fx.Int64(tid) * fx.Int64(4),
                        v_id,
                    )
                if tid < w_dws:
                    v_w = isa.agent_ld_u32(
                        topk_w_va
                        + (fx.Int64(src_r) * fx.Int64(w_b))
                        + fx.Int64(tid) * fx.Int64(4)
                    )
                    isa.agent_st_u32(
                        send_buf_va
                        + w_base_off
                        + p_off * fx.Int64(w_b)
                        + fx.Int64(tid) * fx.Int64(4),
                        v_w,
                    )
                dst_slot = dst_slot + n_wgs

    @flyc.jit
    def _launch(
        xq_local_va: fx.Int64,
        xs_local_va: fx.Int64,
        topk_ids_va: fx.Int64,
        topk_w_va: fx.Int64,
        first_grp_va: fx.Int64,
        send_grp_cnts_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        disp_send_idx_va: fx.Int64,
        pack_src_row_va: fx.Int64,
        send_buf_va: fx.Int64,
        ro_send_va: fx.Int64,
        valid_rows_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        ids_b: fx.Int32,
        w_b: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _plan_kernel(
            topk_ids_va,
            first_grp_va,
            send_grp_cnts_va,
            disp_send_cnts_va,
            disp_send_idx_va,
            pack_src_row_va,
            ro_send_va,
            valid_rows_i32,
            l_rows_i32,
        ).launch(grid=(world, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream)
        _copy_kernel(
            xq_local_va,
            xs_local_va,
            topk_ids_va,
            topk_w_va,
            send_buf_va,
            disp_send_cnts_va,
            pack_src_row_va,
            xq_b,
            xs_b,
            ids_b,
            w_b,
            l_rows_i32,
        ).launch(grid=(cl.NUM_CUS, 1, 1), block=(256, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


def _prepare_sparse_ep_dispatch(
    ctx,
    bundle: dict,
    xq_local: torch.Tensor,
    xs_local: torch.Tensor,
    topk_ids_local: torch.Tensor,
    topk_w_local: torch.Tensor,
    valid_rows: int,
    l_rows: int,
    g_exp: int,
    experts_per_disp_group: int,
    cur_stream: fx.Stream,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Zero-sync sparse EP dispatch: group-ordered pack, count exchange, and SDMA."""
    world = ctx.world
    rank = ctx.rank
    topk = ctx.topk

    xq_b = xq_local.shape[1]
    xs_b = xs_local.shape[1]
    ids_b = topk * 4
    w_b = topk * 4

    w_l_rows = world * l_rows
    ro_off = w_l_rows * (xq_b + xs_b + ids_b + w_b)

    bundle["ep_pack"](
        xq_local.data_ptr(),
        xs_local.data_ptr(),
        topk_ids_local.data_ptr(),
        topk_w_local.data_ptr(),
        ctx.ep_first_grp.data_ptr(),
        ctx.send_grp_cnts.data_ptr(),
        ctx.disp_send_cnts.data_ptr(),
        ctx.disp_send_idx.data_ptr(),
        ctx.ep_pack_src_row.data_ptr(),
        ctx.send_buf.data_ptr(),
        ctx.send_buf.data_ptr() + ro_off,
        valid_rows,
        l_rows,
        xq_b,
        xs_b,
        ids_b,
        w_b,
        stream=cur_stream,
    )

    bundle["ep_cnt_exch"](
        ctx.send_grp_cnts.data_ptr(),
        ctx.disp_peer_counts.data_ptr(),
        ctx.ipc_me_va,
        ctx.peer_ipc_tab.data_ptr(),
        ctx.err_va,
        ctx.epoch_buf.data_ptr(),
        rank,
        stream=cur_stream,
    )

    bundle["ep_send_sdma"](
        ctx.send_buf.data_ptr(),
        ctx.disp_send_cnts.data_ptr(),
        ctx.send_grp_cnts.data_ptr(),
        ctx.ipc_me_va,
        ctx.peer_ipc_tab.data_ptr(),
        ctx.sdma_handles_va,
        ctx.epoch_buf.data_ptr(),
        xq_b,
        xs_b,
        ids_b,
        w_b,
        l_rows,
        rank,
        stream=cur_stream,
    )
    ids_recv = ctx.ids_recv_buf[:w_l_rows]
    w_recv = ctx.w_recv_buf[:w_l_rows]
    bundle["disp_unpack_meta"](
        ctx.ipc_me_va,
        ctx.disp_peer_counts.data_ptr(),
        ctx.disp_recv_order.data_ptr(),
        ctx.xq_recv_buf.data_ptr(),
        ctx.xs_recv_buf.data_ptr(),
        ids_recv.data_ptr(),
        w_recv.data_ptr(),
        ctx.err_va,
        ctx.epoch_buf.data_ptr(),
        xq_b,
        xs_b,
        l_rows,
        l_rows,
        rank,
        stream=cur_stream,
    )
    return ids_recv, w_recv, w_l_rows


def run_grand_moe_pipeline(
    ctx,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    t_global: int,
    input_sp: bool,
    output_sp: bool,
    a_dtype: str,
    x_scale: torch.Tensor | None,
    h_dtype: str,
    p_dtype: str,
    wire_format: str,
    act: str,
    situ_beta1: float,
    situ_beta2: float,
    clamp_limit: float,
    epi_mode: str,
    out_dtype: str,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    eps: float,
    unit_offset_norm: bool,
    out: torch.Tensor,
    residual_out: torch.Tensor | None,
    out_scale: torch.Tensor | None,
) -> None:
    """Execute full Grand MoE WP-A..E pipeline (100% stream-aware, zero host sync)."""
    world = ctx.world
    rank = ctx.rank
    l_rows = cl.sp_owner_rows(t_global, world)
    valid_owner_rows = (
        x.shape[0] if input_sp else max(0, min(l_rows, t_global - rank * l_rows))
    )
    valid_rows_per_rank = x.shape[0] if input_sp else -1

    p_hit = cl.p_hit_ep_group(ctx.num_experts_total, ctx.topk, ctx.ep_size)
    dense_mode = p_hit > 0.95
    dense_combine = dense_mode or (not input_sp)
    small_t_fused = t_global <= 1024
    g_exp = (
        min(7, max(1, ctx.e_loc // 16))
        if (world > 1 and (not dense_mode) and input_sp)
        else 1
    )

    w1_dtype = "fp8" if w1.dtype == torch.float8_e4m3fn else "fp4"
    w2_dtype = "fp8" if w2.dtype == torch.float8_e4m3fn else "fp4"

    small_t_fused_lds_h = small_t_fused and _can_use_fused_lds_h(
        ctx.model_dim,
        ctx.i_loc,
        ctx.e_loc,
        a_dtype,
        w1_dtype,
        h_dtype,
        w2_dtype,
        p_dtype,
        act,
        world,
    )

    _, n_win_chk, win_widths_chk = cl.select_bd_windows(
        ctx.model_dim,
        1024 if small_t_fused else 2048,
        small_t_fused=small_t_fused,
        inter_dim_loc=ctx.i_loc,
        ep_size=ctx.ep_size,
    )
    fuse_w0_on_p1 = (
        (not small_t_fused)
        and (world > 1)
        and (ctx.i_loc <= 384)
        and (ctx.e_loc <= 64)
        and (n_win_chk >= 2)
        and (a_dtype == "fp8")
        and (w1_dtype == "fp4")
        and (h_dtype == "fp4")
        and (w2_dtype == "fp4")
        and (p_dtype == "fp8")
        and _can_use_fuse_w0_on_p1(
            ctx.model_dim,
            ctx.i_loc,
            ctx.e_loc,
            a_dtype,
            w1_dtype,
            h_dtype,
            w2_dtype,
            p_dtype,
            act,
            world,
            win_widths_chk[0],
            ctx.ep_size,
        )
    )

    compress_ag_int4 = (
        (not output_sp)
        and (world >= 4)
        and (wire_format == "int4")
        and (out_dtype == "bf16")
        and (epi_mode != "add_rmsnorm")
        and ((world - 1) * l_rows * ctx.model_dim * 2 >= 32 * 1024 * 1024)
    )

    key = PipelineKey(
        model_dim=ctx.model_dim,
        inter_dim_loc=ctx.i_loc,
        num_experts_total=ctx.num_experts_total,
        ep_size=ctx.ep_size,
        tp_size=ctx.tp_size,
        topk=ctx.topk,
        a_dtype=a_dtype,
        w1_dtype=w1_dtype,
        h_dtype=h_dtype,
        w2_dtype=w2_dtype,
        p_dtype=p_dtype,
        wire_format=wire_format,
        act=act,
        epi_mode=epi_mode,
        out_dtype=out_dtype,
        unit_offset_norm=unit_offset_norm,
        input_sp=input_sp,
        output_sp=output_sp,
        small_t_fused=small_t_fused,
        small_t_fused_lds_h=small_t_fused_lds_h,
        dense_mode=dense_mode,
        dense_combine=dense_combine,
        g_exp=g_exp,
        tp2_relays=ctx.tp2_relays,
        disp_slot0_off=ctx.disp_slot0_off,
        disp_slot_bytes=ctx.disp_slot_bytes,
        comb_slot0_off=ctx.comb_slot0_off,
        comb_slot_bytes=ctx.comb_slot_bytes,
        ag_slot0_off=ctx.ag_slot0_off,
        ag_slot_bytes=ctx.ag_slot_bytes,
        compress_ag_int4=compress_ag_int4,
        fuse_w0_on_p1=fuse_w0_on_p1,
    )
    bundle = get_compiled_pipeline(key)
    cur_stream = _ts.current_stream_arg(x.device)

    # 1. Local input MX quantization
    xq_local, xs_local = quantize_input_mx(x, a_dtype, x_scale=x_scale)
    topk_ids_i32 = topk_ids.to(torch.int32).contiguous()
    topk_w_f32 = topk_weights.to(torch.float32).contiguous()

    # 2. Dispatch front-end
    if world == 1 or (not input_sp):
        xq_gemm1 = xq_local
        xs_gemm1 = xs_local
        ids_gemm1 = topk_ids_i32
        w_gemm1 = topk_w_f32
        t_in_gemm1 = t_global
    elif dense_mode and input_sp:
        if output_sp:
            bundle["wait_prev_epoch"](
                ctx.ipc_me_va,
                ctx.err_va,
                ctx.epoch_buf.data_ptr(),
                rank,
                stream=cur_stream,
            )
        xq_b = xq_local.shape[1]
        xs_b = xs_local.shape[1]
        ids_b = ctx.topk * 4
        w_b = ctx.topk * 4
        w_l_rows = world * l_rows

        bundle["disp_ag"](
            xq_local.data_ptr(),
            xs_local.data_ptr(),
            topk_ids_i32.data_ptr(),
            topk_w_f32.data_ptr(),
            ctx.ipc_me_va,
            ctx.peer_ipc_tab.data_ptr(),
            ctx.sdma_handles_va,
            ctx.epoch_buf.data_ptr(),
            xq_b,
            xs_b,
            ids_b,
            w_b,
            l_rows,
            valid_owner_rows,
            rank,
            stream=cur_stream,
        )
        ids_gemm1 = ctx.ids_recv_buf[:w_l_rows]
        w_gemm1 = ctx.w_recv_buf[:w_l_rows]
        bundle["disp_unpack_meta"](
            ctx.ipc_me_va,
            0,
            0,
            ctx.xq_recv_buf.data_ptr(),
            ctx.xs_recv_buf.data_ptr(),
            ids_gemm1.data_ptr(),
            w_gemm1.data_ptr(),
            ctx.err_va,
            ctx.epoch_buf.data_ptr(),
            xq_b,
            xs_b,
            l_rows,
            valid_rows_per_rank,
            rank,
            stream=cur_stream,
        )
        xq_gemm1 = ctx.xq_recv_buf
        xs_gemm1 = ctx.xs_recv_buf
        t_in_gemm1 = w_l_rows
    else:
        if output_sp:
            bundle["wait_prev_epoch"](
                ctx.ipc_me_va,
                ctx.err_va,
                ctx.epoch_buf.data_ptr(),
                rank,
                stream=cur_stream,
            )
        ids_gemm1, w_gemm1, t_in_gemm1 = _prepare_sparse_ep_dispatch(
            ctx,
            bundle,
            xq_local,
            xs_local,
            topk_ids_i32,
            topk_w_f32,
            valid_owner_rows,
            l_rows,
            g_exp,
            bundle["experts_per_disp_group"],
            cur_stream,
        )
        xq_gemm1 = ctx.xq_recv_buf
        xs_gemm1 = ctx.xs_recv_buf

    # 3. moe_sorting_opus_fwd + single-WG FlyDSL tile metadata + compact EP route index
    block_m_sort = bundle["block_m_sort"]
    max_m_padded = t_in_gemm1 * ctx.topk + ctx.e_loc * block_m_sort
    sorted_ids = ctx.sorted_ids[:max_m_padded]
    sorted_weights = ctx.sorted_weights[:max_m_padded]
    sorted_eids = ctx.sorted_eids[: (max_m_padded + block_m_sort - 1) // block_m_sort]

    aiter.moe_sorting_opus_fwd(
        ids_gemm1,
        w_gemm1,
        sorted_ids,
        sorted_weights,
        sorted_eids,
        ctx.num_valid_ids,
        ctx.moe_buf,
        ctx.num_experts_total,
        block_m_sort,
        local_expert_mask=ctx.local_expert_mask if ctx.ep_size > 1 else None,
        workspace=ctx.moe_sort_ws,
    )

    bundle["build_tile_meta"](
        sorted_eids.data_ptr(),
        ctx.num_valid_ids.data_ptr(),
        ctx.mgroup_tab.data_ptr(),
        ctx.total_m_tiles_buf.data_ptr(),
        ctx.exp_tile_offs_g2.data_ptr(),
        ctx.active_exps_g2.data_ptr(),
        ctx.num_active_exps_g2.data_ptr(),
        ctx.g2_mgroup_tab.data_ptr(),
        ctx.total_g2_tiles_buf.data_ptr(),
        ctx.ep_hit_mask.data_ptr() if ctx.ep_size > 1 else 0,
        t_in_gemm1 if ctx.ep_size > 1 else 0,
        stream=cur_stream,
    )
    exp_tile_offs_g2 = ctx.exp_tile_offs_g2
    active_exps_g2 = ctx.active_exps_g2
    num_active_exps_g2 = ctx.num_active_exps_g2
    sorted_eids_g1 = sorted_eids
    sorted_eids_g2 = sorted_eids

    bm_gemm1 = bundle["bm_gemm1"]
    max_tiles_g1 = (max_m_padded + min(block_m_sort, bm_gemm1) - 1) // min(
        block_m_sort, bm_gemm1
    )

    if ctx.ep_size > 1:
        bundle["compact_ep_route"](
            sorted_ids.data_ptr(),
            ctx.num_valid_ids.data_ptr(),
            ctx.ep_hit_mask.data_ptr(),
            ctx.tok_part_off.data_ptr(),
            ctx.route_dst_row.data_ptr(),
            t_in_gemm1,
            block_m_sort,
            stream=cur_stream,
        )
        tok_part_off_va = ctx.tok_part_off.data_ptr()
        route_dst_row_va = ctx.route_dst_row.data_ptr()
    else:
        tok_part_off_va = 0
        route_dst_row_va = 0

    if world > 1 and input_sp and ("grandpipe" not in bundle) and ("small_t_grandpipe" not in bundle):
        bundle["disp_unpack_xq_xs"](
            ctx.ipc_me_va,
            0 if dense_mode else ctx.disp_peer_counts.data_ptr(),
            0,
            ctx.xq_recv_buf.data_ptr(),
            ctx.xs_recv_buf.data_ptr(),
            0,
            0,
            ctx.err_va,
            ctx.epoch_buf.data_ptr(),
            xq_local.shape[1],
            xs_local.shape[1],
            l_rows,
            valid_rows_per_rank if dense_mode else l_rows,
            rank,
            stream=cur_stream,
        )

    m_partial_rows = t_in_gemm1 * ctx.topk
    relay_bounce_tab_va = (
        ctx.relay_bounce_tab.data_ptr() if ctx.relay_bounce_tab is not None else 0
    )
    relay_poll_tab_va = (
        ctx.relay_poll_tab.data_ptr() if ctx.relay_poll_tab is not None else 0
    )

    # 4. Pre-post TP2 zero-CU IOD relay descriptors on each relay GPU's stream before GEMM1
    if world == 2 and ctx.tp2_relays > 0:
        rk_base = bundle["tp2_relay_prepost_key"]
        x_stream = torch.cuda.current_stream(x.device)
        for r_i, r_dev in enumerate(ctx.relay_devices):
            with torch.cuda.device(r_dev):
                rk = (r_dev, *rk_base)
                fn_prepost = _TP2_RELAY_CACHE.get(rk)
                if fn_prepost is None:
                    fn_prepost = _compile_tp2_relay_prepost_kernel(*rk_base)
                    _TP2_RELAY_CACHE[rk] = fn_prepost
                r_tc_stream = torch.cuda.current_stream(r_dev)
                r_tc_stream.wait_stream(x_stream)
                r_stream = _ts.current_stream_arg(r_dev)
                fn_prepost(
                    ctx.relay_handles_va,
                    relay_bounce_tab_va,
                    relay_poll_tab_va,
                    ctx.peer_ipc_tab.data_ptr(),
                    ctx.epoch_buf.data_ptr(),
                    l_rows,
                    rank,
                    r_i,
                    stream=r_stream,
                )

    # 5 & 6 & 7. Single-launch GrandPipe / Small-T GrandPipe or multi-kernel fallback
    bd_win = bundle["bd_win"]
    n_win = bundle["n_win"]
    if "small_t_grandpipe" in bundle:
        bundle["small_t_grandpipe"](
            ctx.ctx_ptrs_tab.data_ptr(),
            xq_gemm1.data_ptr(),
            xs_gemm1.data_ptr(),
            w1.data_ptr(),
            w1_scale.data_ptr(),
            w2.data_ptr(),
            w2_scale.data_ptr(),
            sorted_eids_g1.data_ptr(),
            ctx.disp_send_idx.data_ptr(),
            ctx.disp_send_cnts.data_ptr(),
            ctx.ctrl.data_ptr(),
            ctx.ipc_me_va,
            ctx.epoch_buf.data_ptr(),
            out.data_ptr(),
            out_scale.data_ptr() if out_scale is not None else 0,
            residual.data_ptr() if residual is not None else 0,
            residual_out.data_ptr() if residual_out is not None else 0,
            norm_weight.data_ptr() if norm_weight is not None else 0,
            t_in_gemm1,
            t_global,
            l_rows,
            valid_owner_rows,
            valid_rows_per_rank if dense_mode else l_rows,
            m_partial_rows,
            max_tiles_g1,
            xq_local.shape[1],
            xs_local.shape[1],
            rank,
            1 if ctx.ep_size > 1 else 0,
            1 if p_dtype == "fp8" else 0,
            float(situ_beta1),
            float(situ_beta2),
            float(clamp_limit),
            float(eps),
            stream=cur_stream,
        )
        return
    if "grandpipe" in bundle:
        bundle["grandpipe"](
            ctx.ctx_ptrs_tab.data_ptr(),
            xq_gemm1.data_ptr(),
            xs_gemm1.data_ptr(),
            w1.data_ptr(),
            w1_scale.data_ptr(),
            w2.data_ptr(),
            w2_scale.data_ptr(),
            sorted_eids_g1.data_ptr(),
            ctx.mgroup_tab.data_ptr(),
            ctx.total_m_tiles_buf.data_ptr(),
            exp_tile_offs_g2.data_ptr(),
            active_exps_g2.data_ptr(),
            num_active_exps_g2.data_ptr(),
            ctx.disp_send_idx.data_ptr(),
            ctx.disp_send_cnts.data_ptr(),
            ctx.ctrl.data_ptr(),
            ctx.ipc_me_va,
            ctx.epoch_buf.data_ptr(),
            out.data_ptr(),
            out_scale.data_ptr() if out_scale is not None else 0,
            residual.data_ptr() if residual is not None else 0,
            residual_out.data_ptr() if residual_out is not None else 0,
            norm_weight.data_ptr() if norm_weight is not None else 0,
            t_in_gemm1,
            t_global,
            l_rows,
            valid_owner_rows,
            valid_rows_per_rank if dense_mode else l_rows,
            m_partial_rows,
            max_tiles_g1,
            xq_local.shape[1],
            xs_local.shape[1],
            rank,
            1 if ctx.ep_size > 1 else 0,
            1 if p_dtype == "fp8" else 0,
            float(situ_beta1),
            float(situ_beta2),
            float(clamp_limit),
            float(eps),
            stream=cur_stream,
        )
        return

    if small_t_fused_lds_h:
        p_win_va = ctx.p_buf[0].data_ptr()
        s8_win_va = ctx.s8_buf[0].data_ptr() if p_dtype == "fp8" else 0
        bundle["fused_g1_g2"](
            ctx.ctx_ptrs_tab.data_ptr(),
            xq_gemm1.data_ptr(),
            xs_gemm1.data_ptr(),
            w1.data_ptr(),
            w1_scale.data_ptr(),
            w2.data_ptr(),
            w2_scale.data_ptr(),
            sorted_eids_g1.data_ptr(),
            ctx.ctrl.data_ptr(),
            ctx.ipc_me_va,
            ctx.epoch_buf.data_ptr(),
            t_in_gemm1,
            l_rows,
            m_partial_rows,
            max_tiles_g1,
            rank,
            1 if ctx.ep_size > 1 else 0,
            1 if p_dtype == "fp8" else 0,
            float(situ_beta1),
            float(situ_beta2),
            float(clamp_limit),
            stream=cur_stream,
        )
        bundle["ksum_win"](
            p_win_va,
            s8_win_va,
            tok_part_off_va,
            ctx.disp_recv_order.data_ptr(),
            ctx.disp_peer_counts.data_ptr(),
            ctx.send_buf.data_ptr(),
            ctx.ipc_me_va,
            ctx.peer_ipc_tab.data_ptr(),
            ctx.sdma_handles_va,
            ctx.ctrl.data_ptr(),
            ctx.err_va,
            ctx.epoch_buf.data_ptr(),
            relay_bounce_tab_va,
            relay_poll_tab_va,
            0,
            0,
            bd_win,
            t_global,
            l_rows,
            valid_rows_per_rank,
            rank,
            stream=cur_stream,
        )
    else:
        if "gemm1_plus_w0" in bundle:
            bundle["gemm1_plus_w0"](
                ctx.ctx_ptrs_tab.data_ptr(),
                xq_gemm1.data_ptr(),
                xs_gemm1.data_ptr(),
                w1.data_ptr(),
                w1_scale.data_ptr(),
                w2.data_ptr(),
                w2_scale.data_ptr(),
                sorted_eids_g1.data_ptr(),
                ctx.ctrl.data_ptr(),
                ctx.ipc_me_va,
                ctx.epoch_buf.data_ptr(),
                t_in_gemm1,
                l_rows,
                m_partial_rows,
                max_tiles_g1,
                rank,
                1 if ctx.ep_size > 1 else 0,
                1 if p_dtype == "fp8" else 0,
                float(situ_beta1),
                float(situ_beta2),
                float(clamp_limit),
                stream=cur_stream,
            )
        else:
            bundle["gemm1"](
                xq_gemm1.data_ptr(),
                xs_gemm1.data_ptr(),
                w1.data_ptr(),
                w1_scale.data_ptr(),
                sorted_ids.data_ptr(),
                sorted_eids_g1.data_ptr(),
                ctx.mgroup_tab.data_ptr(),
                ctx.total_m_tiles_buf.data_ptr(),
                ctx.hq.data_ptr(),
                ctx.hss.data_ptr(),
                ctx.ctrl.data_ptr(),
                ctx.ipc_me_va,
                ctx.err_va,
                ctx.epoch_buf.data_ptr(),
                t_in_gemm1,
                l_rows,
                max_tiles_g1,
                rank,
                float(situ_beta1),
                float(situ_beta2),
                float(clamp_limit),
                stream=cur_stream,
            )

        if (not small_t_fused) and world > 1:
            bundle["persistent_p2"](
                ctx.ctx_ptrs_tab.data_ptr(),
                w2.data_ptr(),
                w2_scale.data_ptr(),
                sorted_eids_g2.data_ptr(),
                exp_tile_offs_g2.data_ptr(),
                active_exps_g2.data_ptr(),
                num_active_exps_g2.data_ptr(),
                ctx.ctrl.data_ptr(),
                ctx.ipc_me_va,
                ctx.epoch_buf.data_ptr(),
                out.data_ptr(),
                residual.data_ptr() if residual is not None else 0,
                residual_out.data_ptr() if residual_out is not None else 0,
                m_partial_rows,
                t_in_gemm1,
                t_global,
                l_rows,
                valid_owner_rows,
                valid_rows_per_rank,
                rank,
                1 if ctx.ep_size > 1 else 0,
                1 if p_dtype == "fp8" else 0,
                stream=cur_stream,
            )
        else:
            win_widths = bundle["win_widths"]
            cur_col_off = 0
            for w_idx in range(n_win):
                p_slot = w_idx & 1
                p_win_va = ctx.p_buf[p_slot].data_ptr()
                s8_win_va = ctx.s8_buf[p_slot].data_ptr() if p_dtype == "fp8" else 0
                bd_w = win_widths[w_idx]
                col_off = cur_col_off
                cur_col_off += bd_w

                bundle["gemm2_win"](
                    ctx.hq.data_ptr(),
                    ctx.hss.data_ptr(),
                    w2.data_ptr(),
                    w2_scale.data_ptr(),
                    sorted_ids.data_ptr(),
                    sorted_weights.data_ptr(),
                    sorted_eids_g2.data_ptr(),
                    exp_tile_offs_g2.data_ptr(),
                    active_exps_g2.data_ptr(),
                    num_active_exps_g2.data_ptr(),
                    ctx.g2_mgroup_tab.data_ptr(),
                    ctx.total_g2_tiles_buf.data_ptr(),
                    route_dst_row_va,
                    p_win_va,
                    s8_win_va,
                    ctx.ctrl.data_ptr(),
                    ctx.epoch_buf.data_ptr(),
                    w_idx,
                    col_off,
                    bd_w,
                    m_partial_rows,
                    t_in_gemm1,
                    stream=cur_stream,
                )

                comb_cfg_run = bundle["comb_cfg"]
                l_rows_u = l_rows // comb_cfg_run.wire_unit_rows
                send_buf_w_va = (
                    ctx.send_buf.data_ptr()
                    + w_idx * world * l_rows_u * comb_cfg_run.rect_x
                )
                bundle["ksum_win"](
                    p_win_va,
                    s8_win_va,
                    tok_part_off_va,
                    ctx.disp_recv_order.data_ptr(),
                    ctx.disp_peer_counts.data_ptr(),
                    send_buf_w_va,
                    ctx.ipc_me_va,
                    ctx.peer_ipc_tab.data_ptr(),
                    ctx.sdma_handles_va,
                    ctx.ctrl.data_ptr(),
                    ctx.err_va,
                    ctx.epoch_buf.data_ptr(),
                    relay_bounce_tab_va,
                    relay_poll_tab_va,
                    w_idx,
                    col_off,
                    bd_w,
                    t_global,
                    l_rows,
                    valid_rows_per_rank,
                    rank,
                    stream=cur_stream,
                )

    # 7. 1-hop Combine + single-pass Epilogue (+ fused 2nd-hop AG) + ctrl clear + epoch++
    comb_cfg_epi = bundle["comb_cfg"]
    use_coop8_p2 = (
        comb_cfg_epi.dense_combine
        and comb_cfg_epi.wire_format == "int4"
        and comb_cfg_epi.epi_mode == "rmsnorm_only"
        and comb_cfg_epi.out_dtype == "bf16"
        and (not comb_cfg_epi.compress_ag_int4)
        and (not bundle.get("pipelined_owner_reduce", False))
        and (comb_cfg_epi.world * 3 <= 63)
    )
    fuse_ag_epi = (
        (world > 1)
        and (not comb_cfg_epi.output_sp)
        and (not comb_cfg_epi.compress_ag_int4)
    )
    if use_coop8_p2 and valid_owner_rows > 0:
        min_p2_wgs = cl.NUM_CUS if fuse_ag_epi else 32
        p2_grid_x = max(min_p2_wgs, min(valid_owner_rows, cl.NUM_CUS * 2))
    else:
        p2_grid_x = cl.NUM_CUS
    bundle["combine_epi"](
        ctx.ipc_me_va,
        ctx.peer_ipc_tab.data_ptr(),
        ctx.sdma_handles_va,
        ctx.disp_send_idx.data_ptr(),
        ctx.disp_send_cnts.data_ptr(),
        residual.data_ptr() if residual is not None else 0,
        residual_out.data_ptr() if residual_out is not None else 0,
        norm_weight.data_ptr() if norm_weight is not None else 0,
        out.data_ptr(),
        out_scale.data_ptr() if out_scale is not None else 0,
        ctx.u_owner_buf.data_ptr(),
        ctx.owner_sq_buf.data_ptr(),
        ctx.ctrl.data_ptr(),
        ctx.err_va,
        ctx.epoch_buf.data_ptr(),
        t_global,
        l_rows,
        valid_owner_rows,
        valid_rows_per_rank,
        rank,
        float(eps),
        p2_grid_x,
        stream=cur_stream,
    )

    if "output_ag" in bundle:
        bundle["output_ag"](
            ctx.ipc_me_va,
            ctx.peer_ipc_tab.data_ptr(),
            ctx.sdma_handles_va,
            norm_weight.data_ptr() if norm_weight is not None else 0,
            out.data_ptr(),
            out_scale.data_ptr() if out_scale is not None else 0,
            residual_out.data_ptr() if residual_out is not None else 0,
            ctx.ctrl.data_ptr(),
            ctx.err_va,
            ctx.epoch_buf.data_ptr(),
            t_global,
            l_rows,
            valid_owner_rows,
            valid_rows_per_rank,
            rank,
            float(eps),
            stream=cur_stream,
        )
