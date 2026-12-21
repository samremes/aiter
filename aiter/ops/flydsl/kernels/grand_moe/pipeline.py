# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Work Package E: Grand MoE unified preamble, dispatch, and execution pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.distributed as dist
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
from aiter.ops.flydsl.kernels.grand_moe import moe_sort_fast as _msf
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
    is_guinterleave: bool = False
    t_bucket: int = 16384
    trace_phases: bool = False
    direct_p2p_combine: bool = False
    use_bm64: bool = False
    situ_b4: bool = False
    pair_amax: bool = False
    sp_pipe_red: bool = False
    disp_group_sync: bool = False
    par_prologue: bool = False
    small_m_mode: str = "off"
    nonsp_ag_mode: str = "cu_c8_fg"


_DEFAULT_DISP_GRP_G_EXP = 6


def _r13_all_default() -> bool:
    return os.environ.get("GRAND_MOE_R13_ALL", "1").strip() != "0"


def _parse_bool_knob(env_name: str, default: bool) -> bool:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default
    return raw == "1"


def _parse_disp_grp_env() -> int:
    raw = os.environ.get("GRAND_MOE_DISP_GRP", "").strip()
    if not raw:
        return _DEFAULT_DISP_GRP_G_EXP if _r13_all_default() else 0
    if raw == "0":
        return 0
    val = int(raw)
    if val < 0 or val > cl.CTRL_MAX_DISP_GRPS:
        raise ValueError(
            f"Invalid GRAND_MOE_DISP_GRP={raw!r}; expected 0, 1, or 2..{cl.CTRL_MAX_DISP_GRPS}"
        )
    if val == 0:
        return 0
    if val == 1:
        return _DEFAULT_DISP_GRP_G_EXP
    return val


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
        disp_pay_me_va: fx.Int64,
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
            disp_pay_me_va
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
        peer_disp_pay_tab_va: fx.Int64,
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
                peer_disp_pay_va = isa.agent_ld_u64(
                    peer_disp_pay_tab_va + fx.Int64(peer) * fx.Int64(8)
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
                        peer_disp_pay_va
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
        disp_pay_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        peer_disp_pay_tab_va: fx.Int64,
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
            disp_pay_me_va,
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
            peer_disp_pay_tab_va,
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
        disp_pay_me_va: fx.Int64,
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
            disp_pay_me_va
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
        disp_pay_me_va: fx.Int64,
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
            disp_pay_me_va,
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
        disp_pay_me_va: fx.Int64,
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
                disp_pay_me_va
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
        peer_disp_pay_tab_va: fx.Int64,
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
                peer_disp_pay_va = isa.agent_ld_u64(
                    peer_disp_pay_tab_va + fx.Int64(peer) * fx.Int64(8)
                )
                disp_slot_va = (
                    peer_disp_pay_va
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
        disp_pay_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        peer_disp_pay_tab_va: fx.Int64,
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
            disp_pay_me_va,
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
            peer_disp_pay_tab_va,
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


def _compile_ep_send_merged_kernel(
    world: int,
    g_exp: int,
    disp_slot0_off: int,
    disp_slot_bytes: int,
    wait_prev_epoch: bool,
    direct_p2p_combine: bool = False,
    self_wgs: int = 0,
):
    """Merged wait_prev_epoch + cnt_exch + self-stage + CU-P2P meta (+ orig_row) push + IOD SDMA.

    ``self_wgs > 0`` stages the self rows on that many extra WGs, concurrently
    with the 64 peer-push WGs, instead of serially after each peer WG's push.
    """
    kname = (
        f"gm_ep_send_merged_W{world}_G{g_exp}_wp{int(wait_prev_epoch)}"
        f"_dc{int(direct_p2p_combine)}" + (f"_sw{self_wgs}" if self_wgs else "")
    )
    n_peer_wgs = 64

    @flyc.kernel(name=kname, known_block_size=[256, 1, 1])
    def _merged_kernel(
        send_buf_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        send_grp_cnts_va: fx.Int64,
        ipc_me_va: fx.Int64,
        disp_pay_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        peer_disp_pay_tab_va: fx.Int64,
        handles_va: fx.Int64,
        ctrl_va: fx.Int64,
        err_va: fx.Int64,
        epoch_va: fx.Int64,
        pack_src_row_va: fx.Int64,
        peer_direct_comb_tab_va: fx.Int64,
        direct_comb_slot_bytes: fx.Int64,
        direct_comb_orig_row_off: fx.Int64,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        ids_b: fx.Int32,
        w_b: fx.Int32,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wg_x = fx.Int32(gpu.block_id("x"))
        wave_in_wg = tid >> fx.Int32(6)
        lane = tid & fx.Int32(63)
        is_peer_wg = wg_x < fx.Int32(n_peer_wgs)
        if fx.const_expr(self_wgs > 0):
            g_tid = (wg_x - fx.Int32(n_peer_wgs)) * fx.Int32(256) + tid
            g_stride = fx.Int32(self_wgs * 256)
        else:
            g_tid = wg_x * fx.Int32(256) + tid
            g_stride = fx.Int32(n_peer_wgs * 256)

        epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
        if fx.const_expr(wait_prev_epoch and world > 1):
            # The self slot is only touched by this rank's stream, so self WGs
            # need not wait for the peers' previous epoch.
            if (wave_in_wg == fx.Int32(0)) & is_peer_wg:
                sdma.wait_ipc_flags_sys(
                    ipc_me_va,
                    cl.PH_DISP_CNT,
                    1,
                    rank_i32,
                    epoch_i32 - fx.Int32(1),
                    world,
                    lane,
                    err_va,
                    include_self=False,
                )
            isa.s_barrier()

        slot = epoch_i32 & fx.Int32(1)
        epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
        ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(cl.CTRL_WORDS_PER_SLOT * 4)
        w_l_rows = fx.Int64(world) * fx.Int64(l_rows_i32)
        xs_base_off = w_l_rows * fx.Int64(xq_b)
        ids_base_off = xs_base_off + w_l_rows * fx.Int64(xs_b)
        w_base_off = ids_base_off + w_l_rows * fx.Int64(ids_b)
        ro_base_off = w_base_off + w_l_rows * fx.Int64(w_b)
        rank_row_off = fx.Int64(rank_i32) * fx.Int64(l_rows_i32)

        def _cp_v4_striped(
            src_base: fx.Int64,
            dst_base: fx.Int64,
            nbytes: fx.Int32,
            v_tid: fx.Int32,
            v_stride: fx.Int32,
        ):
            n_v4 = nbytes.shrui(fx.Int32(4))
            if n_v4 > fx.Int32(0):
                src_rsrc = isa.buf_rsrc(src_base, nbytes)
                dst_rsrc = isa.buf_rsrc(dst_base, nbytes)
                idx_v4 = v_tid
                while idx_v4 < n_v4:
                    v4 = isa.buf_load_v4i32(src_rsrc, idx_v4 * fx.Int32(16), 0)
                    isa.buf_store_v4i32(
                        v4, dst_rsrc, idx_v4 * fx.Int32(16), 0, aux=isa.AUX_SYS
                    )
                    idx_v4 = idx_v4 + v_stride
            ndw = nbytes.shrui(fx.Int32(2))
            idx_dw = (n_v4 << fx.Int32(2)) + v_tid
            while idx_dw < ndw:
                v = isa.agent_ld_u32(src_base + fx.Int64(idx_dw) * fx.Int64(4))
                isa.sys_st_u32(dst_base + fx.Int64(idx_dw) * fx.Int64(4), v)
                idx_dw = idx_dw + v_stride

        # 1. Push counts + ring xq/xs SDMA doorbells FIRST + multi-WG v4 metadata push
        wgs_per_peer = 64 // world
        if wg_x < fx.Int32(world * wgs_per_peer):
            peer = wg_x % fx.Int32(world)
            sub_wg = wg_x // fx.Int32(world)
            cnt_tot = isa._uni_i32(
                isa.agent_ld_u32(disp_send_cnts_va + fx.Int64(peer) * fx.Int64(4))
            )
            peer_ipc_va = isa._uni_i64(
                isa.agent_ld_u64(peer_ipc_tab_va + fx.Int64(peer) * fx.Int64(8))
            )
            peer_disp_pay_va = isa._uni_i64(
                isa.agent_ld_u64(peer_disp_pay_tab_va + fx.Int64(peer) * fx.Int64(8))
            )
            disp_slot_va = (
                peer_disp_pay_va
                + fx.Int64(disp_slot0_off)
                + fx.Int64(slot) * fx.Int64(disp_slot_bytes)
            )

            split_sdma_wg = (g_exp > 1) and (wgs_per_peer > 1)
            cnt_wg = fx.Int32(1) if fx.const_expr(split_sdma_wg) else fx.Int32(0)

            if (sub_wg == cnt_wg) & (tid < fx.Int32(g_exp)):
                cnt_pg = isa.agent_ld_u32(
                    send_grp_cnts_va
                    + (fx.Int64(peer) * fx.Int64(16) + fx.Int64(tid)) * fx.Int64(4)
                )
                cnt_dst_va = (
                    peer_ipc_va
                    + fx.Int64(cl.IPC_DISP_COUNTS_BASE)
                    + (
                        (fx.Int64(slot) * fx.Int64(8) + fx.Int64(rank_i32))
                        * fx.Int64(16)
                        + fx.Int64(tid)
                    )
                    * fx.Int64(4)
                )
                isa.sys_st_u32(cnt_dst_va, cnt_pg)

            if (sub_wg == fx.Int32(0)) & (peer != rank_i32) & (tid == fx.Int32(0)):
                peer_row_off = fx.Int64(peer) * fx.Int64(l_rows_i32)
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

            do_meta_push = (
                (sub_wg > fx.Int32(0))
                if fx.const_expr(split_sdma_wg)
                else fx.Boolean(True)
            )
            n_meta_wgs = (wgs_per_peer - 1) if split_sdma_wg else wgs_per_peer
            if (peer != rank_i32) & do_meta_push:
                if cnt_tot > fx.Int32(0):
                    peer_row_off = fx.Int64(peer) * fx.Int64(l_rows_i32)
                    m_sub = (
                        (sub_wg - fx.Int32(1))
                        if fx.const_expr(split_sdma_wg)
                        else sub_wg
                    )
                    m_tid = m_sub * fx.Int32(256) + tid
                    m_stride = fx.Int32(n_meta_wgs * 256)
                    _cp_v4_striped(
                        send_buf_va + ids_base_off + peer_row_off * fx.Int64(ids_b),
                        disp_slot_va + ids_base_off + rank_row_off * fx.Int64(ids_b),
                        cnt_tot * ids_b,
                        m_tid,
                        m_stride,
                    )
                    _cp_v4_striped(
                        send_buf_va + w_base_off + peer_row_off * fx.Int64(w_b),
                        disp_slot_va + w_base_off + rank_row_off * fx.Int64(w_b),
                        cnt_tot * w_b,
                        m_tid,
                        m_stride,
                    )
                    _cp_v4_striped(
                        send_buf_va + ro_base_off + peer_row_off * fx.Int64(4),
                        disp_slot_va + ro_base_off + rank_row_off * fx.Int64(4),
                        cnt_tot * fx.Int32(4),
                        m_tid,
                        m_stride,
                    )
                    if fx.const_expr(direct_p2p_combine):
                        peer_dc_va = isa._uni_i64(
                            isa.agent_ld_u64(
                                peer_direct_comb_tab_va + fx.Int64(peer) * fx.Int64(8)
                            )
                        )
                        _cp_v4_striped(
                            pack_src_row_va + peer_row_off * fx.Int64(4),
                            peer_dc_va
                            + fx.Int64(slot) * direct_comb_slot_bytes
                            + direct_comb_orig_row_off
                            + rank_row_off * fx.Int64(4),
                            cnt_tot * fx.Int32(4),
                            m_tid,
                            m_stride,
                        )

                isa.wait_vmcnt(0)
                isa.s_barrier()

                if tid == fx.Int32(0):
                    meta_flag_va = (
                        peer_ipc_va
                        + fx.Int64(cl.flag_byte_offset(cl.PH_DISP_DATA, g_exp, 0))
                        + fx.Int64(rank_i32) * fx.Int64(8)
                    )
                    if fx.const_expr(n_meta_wgs == 1):
                        isa.sys_st_u64(meta_flag_va, epoch_u64)
                    else:
                        done = isa.agent_atomic_add_i32(
                            ctrl_slot_va
                            + fx.Int64(cl.CTRL_TRACK2_BASE) * fx.Int64(4)
                            + fx.Int64(peer) * fx.Int64(4),
                            fx.Int32(1),
                        )
                        if done == fx.Int32(n_meta_wgs - 1):
                            isa.sys_st_u64(meta_flag_va, epoch_u64)

        # 2. Stage self (xq, xs, ids, w, ro) into local disp_inbox[slot][rank] with vectorized v4
        cnt_self = isa._uni_i32(
            isa.agent_ld_u32(disp_send_cnts_va + fx.Int64(rank_i32) * fx.Int64(4))
        )
        if fx.const_expr(self_wgs > 0):
            cnt_self = is_peer_wg.select(fx.Int32(0), cnt_self)
        if cnt_self > fx.Int32(0):
            self_slot_va = (
                disp_pay_me_va
                + fx.Int64(disp_slot0_off)
                + fx.Int64(slot) * fx.Int64(disp_slot_bytes)
            )
            _cp_v4_striped(
                send_buf_va + rank_row_off * fx.Int64(xq_b),
                self_slot_va + rank_row_off * fx.Int64(xq_b),
                cnt_self * xq_b,
                g_tid,
                g_stride,
            )
            _cp_v4_striped(
                send_buf_va + xs_base_off + rank_row_off * fx.Int64(xs_b),
                self_slot_va + xs_base_off + rank_row_off * fx.Int64(xs_b),
                cnt_self * xs_b,
                g_tid,
                g_stride,
            )
            _cp_v4_striped(
                send_buf_va + ids_base_off + rank_row_off * fx.Int64(ids_b),
                self_slot_va + ids_base_off + rank_row_off * fx.Int64(ids_b),
                cnt_self * ids_b,
                g_tid,
                g_stride,
            )
            _cp_v4_striped(
                send_buf_va + w_base_off + rank_row_off * fx.Int64(w_b),
                self_slot_va + w_base_off + rank_row_off * fx.Int64(w_b),
                cnt_self * w_b,
                g_tid,
                g_stride,
            )
            _cp_v4_striped(
                send_buf_va + ro_base_off + rank_row_off * fx.Int64(4),
                self_slot_va + ro_base_off + rank_row_off * fx.Int64(4),
                cnt_self * fx.Int32(4),
                g_tid,
                g_stride,
            )
            if fx.const_expr(direct_p2p_combine):
                self_dc_va = isa._uni_i64(
                    isa.agent_ld_u64(
                        peer_direct_comb_tab_va + fx.Int64(rank_i32) * fx.Int64(8)
                    )
                )
                _cp_v4_striped(
                    pack_src_row_va + rank_row_off * fx.Int64(4),
                    self_dc_va
                    + fx.Int64(slot) * direct_comb_slot_bytes
                    + direct_comb_orig_row_off
                    + rank_row_off * fx.Int64(4),
                    cnt_self * fx.Int32(4),
                    g_tid,
                    g_stride,
                )
            isa.wait_vmcnt(0)

    @flyc.jit
    def _launch(
        send_buf_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        send_grp_cnts_va: fx.Int64,
        ipc_me_va: fx.Int64,
        disp_pay_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        peer_disp_pay_tab_va: fx.Int64,
        handles_va: fx.Int64,
        ctrl_va: fx.Int64,
        err_va: fx.Int64,
        epoch_va: fx.Int64,
        pack_src_row_va: fx.Int64,
        peer_direct_comb_tab_va: fx.Int64,
        direct_comb_slot_bytes: fx.Int64,
        direct_comb_orig_row_off: fx.Int64,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        ids_b: fx.Int32,
        w_b: fx.Int32,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _merged_kernel(
            send_buf_va,
            disp_send_cnts_va,
            send_grp_cnts_va,
            ipc_me_va,
            disp_pay_me_va,
            peer_ipc_tab_va,
            peer_disp_pay_tab_va,
            handles_va,
            ctrl_va,
            err_va,
            epoch_va,
            pack_src_row_va,
            peer_direct_comb_tab_va,
            direct_comb_slot_bytes,
            direct_comb_orig_row_off,
            xq_b,
            xs_b,
            ids_b,
            w_b,
            l_rows_i32,
            rank_i32,
        ).launch(grid=(n_peer_wgs + self_wgs, 1, 1), block=(256, 1, 1), stream=stream)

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
        keep_h_in_lds=True,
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
    next_ctrl_va = ctrl_va + fx.Int64(next_slot) * fx.Int64(cl.CTRL_WORDS_PER_SLOT * 4)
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
            if fx.const_expr(world > 1):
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

    ksum_lds_aligned = (
        (cl.WAVES_PER_WG * ce._INT4_LDS_STRIDE_PER_WAVE + 15) // 16
    ) * 16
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
        ipc_me_va + fx.Int64(ag_slot0_off) + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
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
                                fx.Int64(cl.PH_COMB_AG) * fx.Int64(cl.MAX_IPC_SUB_IDX)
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
                                dst_b_va = p_dst_va + fx.Int64(b_start_u_o) * fx.Int64(
                                    ag_d_pitch
                                )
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
                                        (fx.Int64(slot) * fx.Int64(8) + fx.Int64(p_i32))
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
            out_rsrc = isa.buf_rsrc(out_va, t_global_i32 * fx.Int32(cfg.out_row_bytes))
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
                            + fx.Int64(p)
                            * fx.Int64(l_rows_i32)
                            * fx.Int64(cfg.out_row_bytes)
                            + fx.Int64(b_start_p) * fx.Int64(cfg.out_row_bytes)
                        )
                        dst_p_va = out_va + fx.Int64(
                            p_row_start + b_start_p
                        ) * fx.Int64(cfg.out_row_bytes)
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


_WAVE_SCAN_DPP = (
    (0x111, 0xF, True),
    (0x112, 0xF, True),
    (0x114, 0xF, True),
    (0x118, 0xF, True),
    (0x142, 0xA, False),
    (0x143, 0xC, False),
)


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
    c1_chunk_tiles: int = 0,
    g_exp: int = 1,
    experts_per_disp_group: int = 16,
):
    """1-WG (512-thread) FlyDSL kernel building mgroup_tab, total_m_tiles, and GEMM2 metadata."""
    c1_tag = f"_c1ch{c1_chunk_tiles}" if c1_chunk_tiles > 0 else ""
    g_tag = f"_g{g_exp}" if g_exp > 1 else ""
    kname = f"gm_build_tile_meta_E{e_loc}_bs{block_m_sort}_g1{bm_gemm1}_g2{gemm2_bm}{c1_tag}{g_tag}"
    mg_rep = max(1, bm_gemm1 // block_m_sort)
    mg_per_sort = max(1, block_m_sort // bm_gemm1)
    g2_rep = max(1, gemm2_bm // block_m_sort)
    g2_per_sort = max(1, block_m_sort // gemm2_bm)
    e_chunks = (e_loc + 511) // 512

    off_counts = 0
    off_offs = e_loc * 4
    off_offs_g1 = off_offs + (e_loc + 1) * 4
    off_offs_g2 = off_offs_g1 + (e_loc + 1) * 4
    off_offs_c1 = off_offs_g2 + (e_loc + 1) * 4
    off_act = off_offs_c1 + ((e_loc + 1) * 4 if c1_chunk_tiles > 0 else 0)
    off_scan_w = off_act + e_loc * 4
    off_scan_a = off_scan_w + 32
    off_scan_g1 = off_scan_a + 32
    off_scan_g2 = off_scan_g1 + 32
    off_scan_c1 = off_scan_g2 + 32
    off_tot_c = off_scan_c1 + (32 if c1_chunk_tiles > 0 else 0)
    off_tot_a = off_tot_c + 4
    off_tot_g1 = off_tot_a + 4
    off_tot_g2 = off_tot_g1 + 4
    off_tot_c1 = off_tot_g2 + 4
    lds_bytes = off_tot_c1 + 16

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
        call_args_tab_va: fx.Int64,
        xq_va: fx.Int64,
        xs_va: fx.Int64,
        w1_va: fx.Int64,
        w1s_va: fx.Int64,
        w2_va: fx.Int64,
        w2s_va: fx.Int64,
        out_va: fx.Int64,
        out_scale_va: fx.Int64,
        residual_va: fx.Int64,
        residual_out_va: fx.Int64,
        norm_weight_va: fx.Int64,
        t_in_ca_i32: fx.Int32,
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
        topk_ids_va: fx.Int64,
        disp_grp_tile_offs_va: fx.Int64,
    ):
        lds = fx.SharedAllocator().allocate(SharedTileMeta).peek()
        lds_base = fx.Int32(fx.ptrtoint(lds.arena.ptr))
        tid = fx.Int32(gpu.thread_id("x"))
        wave = tid >> fx.Int32(6)
        lane = tid & fx.Int32(63)

        # Populate per-call dynamic slots in call_args_tab (1-pointer ABI, zero extra launches)
        if (tid == fx.Int32(0)) & (call_args_tab_va != fx.Int64(0)):
            isa.agent_st_u64(call_args_tab_va + fx.Int64(cl.CA_XQ * 8), xq_va)
            isa.agent_st_u64(call_args_tab_va + fx.Int64(cl.CA_XS * 8), xs_va)
            isa.agent_st_u64(call_args_tab_va + fx.Int64(cl.CA_W1 * 8), w1_va)
            isa.agent_st_u64(call_args_tab_va + fx.Int64(cl.CA_W1S * 8), w1s_va)
            isa.agent_st_u64(call_args_tab_va + fx.Int64(cl.CA_W2 * 8), w2_va)
            isa.agent_st_u64(call_args_tab_va + fx.Int64(cl.CA_W2S * 8), w2s_va)
            isa.agent_st_u64(call_args_tab_va + fx.Int64(cl.CA_OUT * 8), out_va)
            isa.agent_st_u64(
                call_args_tab_va + fx.Int64(cl.CA_OUT_SCALE * 8), out_scale_va
            )
            isa.agent_st_u64(
                call_args_tab_va + fx.Int64(cl.CA_RESIDUAL * 8), residual_va
            )
            isa.agent_st_u64(
                call_args_tab_va + fx.Int64(cl.CA_RESIDUAL_OUT * 8), residual_out_va
            )
            isa.agent_st_u64(
                call_args_tab_va + fx.Int64(cl.CA_NORM_WEIGHT * 8), norm_weight_va
            )
            isa.agent_st_u32(call_args_tab_va + fx.Int64(cl.CA_T_IN * 8), t_in_ca_i32)
            isa.agent_st_u32(
                call_args_tab_va + fx.Int64(cl.CA_T_GLOBAL * 8), t_global_i32
            )
            isa.agent_st_u32(call_args_tab_va + fx.Int64(cl.CA_L_ROWS * 8), l_rows_i32)
            isa.agent_st_u32(
                call_args_tab_va + fx.Int64(cl.CA_VALID_OWNER_ROWS * 8),
                valid_owner_rows_i32,
            )
            isa.agent_st_u32(
                call_args_tab_va + fx.Int64(cl.CA_VALID_ROWS_PER_RANK * 8),
                valid_rows_per_rank_i32,
            )
            isa.agent_st_u32(
                call_args_tab_va + fx.Int64(cl.CA_M_PARTIAL_ROWS * 8),
                m_partial_rows_i32,
            )
            isa.agent_st_u32(
                call_args_tab_va + fx.Int64(cl.CA_MAX_TILES_G1 * 8), max_tiles_g1_i32
            )
            isa.agent_st_u32(call_args_tab_va + fx.Int64(cl.CA_XQ_B * 8), xq_b_i32)
            isa.agent_st_u32(call_args_tab_va + fx.Int64(cl.CA_XS_B * 8), xs_b_i32)
            isa.agent_st_u32(call_args_tab_va + fx.Int64(cl.CA_RANK * 8), rank_i32)
            isa.agent_st_u32(
                call_args_tab_va + fx.Int64(cl.CA_USE_ROUTE * 8), use_route_i32
            )
            isa.agent_st_u32(call_args_tab_va + fx.Int64(cl.CA_USE_S8 * 8), use_s8_i32)
            isa.agent_st_u32(
                call_args_tab_va + fx.Int64(cl.CA_SITU_BETA1 * 8),
                situ_beta1.bitcast(fx.Int32),
            )
            isa.agent_st_u64(
                call_args_tab_va + fx.Int64(cl.CA_TOPK_IDS * 8), topk_ids_va
            )
            isa.agent_st_u32(
                call_args_tab_va + fx.Int64(cl.CA_SITU_BETA2 * 8),
                situ_beta2.bitcast(fx.Int32),
            )
            isa.agent_st_u32(
                call_args_tab_va + fx.Int64(cl.CA_CLAMP_LIMIT * 8),
                clamp_limit.bitcast(fx.Int32),
            )
            isa.agent_st_u32(
                call_args_tab_va + fx.Int64(cl.CA_EPS * 8),
                eps_f32.bitcast(fx.Int32),
            )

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
        carry_c1 = fx.Int32(0)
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
            c1_val = (
                ((g2_val + fx.Int32(c1_chunk_tiles - 1)) // fx.Int32(c1_chunk_tiles))
                if fx.const_expr(c1_chunk_tiles > 0)
                else fx.Int32(0)
            )
            c_incl = _wave_incl_scan_i32(c_val)
            a_incl = _wave_incl_scan_i32(a_val)
            g1_incl = _wave_incl_scan_i32(g1_val)
            g2_incl = _wave_incl_scan_i32(g2_val)
            c1_incl = (
                _wave_incl_scan_i32(c1_val)
                if fx.const_expr(c1_chunk_tiles > 0)
                else fx.Int32(0)
            )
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
                if fx.const_expr(c1_chunk_tiles > 0):
                    ce._lds_store_i32(
                        lds_base + fx.Int32(off_scan_c1) + wave * fx.Int32(4), c1_incl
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
                wc1 = (
                    (
                        ce._lds_load_i32(
                            lds_base + fx.Int32(off_scan_c1) + lane * fx.Int32(4)
                        )
                        if lane < fx.Int32(8)
                        else fx.Int32(0)
                    )
                    if fx.const_expr(c1_chunk_tiles > 0)
                    else fx.Int32(0)
                )
                wc_i = _wave_incl_scan_i32(wc)
                wa_i = _wave_incl_scan_i32(wa)
                wg1_i = _wave_incl_scan_i32(wg1)
                wg2_i = _wave_incl_scan_i32(wg2)
                wc1_i = (
                    _wave_incl_scan_i32(wc1)
                    if fx.const_expr(c1_chunk_tiles > 0)
                    else fx.Int32(0)
                )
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
                    if fx.const_expr(c1_chunk_tiles > 0):
                        ce._lds_store_i32(
                            lds_base + fx.Int32(off_scan_c1) + lane * fx.Int32(4),
                            wc1_i - wc1,
                        )
                if lane == fx.Int32(7):
                    ce._lds_store_i32(lds_base + fx.Int32(off_tot_c), wc_i)
                    ce._lds_store_i32(lds_base + fx.Int32(off_tot_a), wa_i)
                    ce._lds_store_i32(lds_base + fx.Int32(off_tot_g1), wg1_i)
                    ce._lds_store_i32(lds_base + fx.Int32(off_tot_g2), wg2_i)
                    if fx.const_expr(c1_chunk_tiles > 0):
                        ce._lds_store_i32(lds_base + fx.Int32(off_tot_c1), wc1_i)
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
            w_off_c1 = (
                ce._lds_load_i32(lds_base + fx.Int32(off_scan_c1) + wave * fx.Int32(4))
                if fx.const_expr(c1_chunk_tiles > 0)
                else fx.Int32(0)
            )
            c_excl = (c_incl - c_val) + w_off_c + carry_c
            a_excl = (a_incl - a_val) + w_off_a + carry_a
            g1_excl = (g1_incl - g1_val) + w_off_g1 + carry_g1
            g2_excl = (g2_incl - g2_val) + w_off_g2 + carry_g2
            c1_excl = (
                (c1_incl - c1_val) + w_off_c1 + carry_c1
                if fx.const_expr(c1_chunk_tiles > 0)
                else fx.Int32(0)
            )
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
                if fx.const_expr(c1_chunk_tiles > 0):
                    ce._lds_store_i32(
                        lds_base + fx.Int32(off_offs_c1) + e_idx * fx.Int32(4), c1_excl
                    )
                if a_val != fx.Int32(0):
                    ce._lds_store_i32(
                        lds_base + fx.Int32(off_act) + a_excl * fx.Int32(4), e_idx
                    )
            carry_c = carry_c + ce._lds_load_i32(lds_base + fx.Int32(off_tot_c))
            carry_a = carry_a + ce._lds_load_i32(lds_base + fx.Int32(off_tot_a))
            carry_g1 = carry_g1 + ce._lds_load_i32(lds_base + fx.Int32(off_tot_g1))
            carry_g2 = carry_g2 + ce._lds_load_i32(lds_base + fx.Int32(off_tot_g2))
            if fx.const_expr(c1_chunk_tiles > 0):
                carry_c1 = carry_c1 + ce._lds_load_i32(lds_base + fx.Int32(off_tot_c1))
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
            if fx.const_expr(c1_chunk_tiles > 0):
                ce._lds_store_i32(
                    lds_base + fx.Int32(off_offs_c1) + fx.Int32(e_loc * 4), carry_c1
                )
            isa.agent_st_u32(num_active_exps_g2_va, carry_a)
            isa.agent_st_u32(total_m_tiles_va, carry_g1)
            isa.agent_st_u32(
                total_g2_tiles_va,
                carry_c1 if fx.const_expr(c1_chunk_tiles > 0) else carry_g2,
            )
            if fx.const_expr(g_exp > 1):  # noqa: SIM102
                if disp_grp_tile_offs_va != fx.Int64(0):
                    for g_i in fx.range_constexpr(g_exp + 1):
                        e_b = min(g_i * experts_per_disp_group, e_loc)
                        t_b = ce._lds_load_i32(
                            lds_base + fx.Int32(off_offs_g1 + e_b * 4)
                        )
                        isa.agent_st_u32(disp_grp_tile_offs_va + fx.Int64(g_i * 4), t_b)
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
            if fx.const_expr(c1_chunk_tiles > 0):
                c1_0 = ce._lds_load_i32(
                    lds_base + fx.Int32(off_offs_c1) + e * fx.Int32(4)
                )
                c1_1 = ce._lds_load_i32(
                    lds_base + fx.Int32(off_offs_c1) + (e + fx.Int32(1)) * fx.Int32(4)
                )
                n_c1 = c1_1 - c1_0
                c1_loc = fx.Int32(0)
                while c1_loc < n_c1:
                    ts = g2_0 + c1_loc * fx.Int32(c1_chunk_tiles)
                    te_cand = ts + fx.Int32(c1_chunk_tiles)
                    te = (te_cand < g2_1).select(te_cand, g2_1)
                    v4_g2 = fx.Vector.from_elements(
                        [e, ts, te, fx.Int32(0)],
                        fx.Int32,
                    )
                    isa.buf_store_v4i32(
                        v4_g2,
                        g2_mg_rsrc,
                        (c1_0 + c1_loc) * fx.Int32(16),
                        0,
                        aux=isa.AUX_SC1,
                    )
                    c1_loc = c1_loc + fx.Int32(1)
            else:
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
        isa.wait_vmcnt(0)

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
        call_args_tab_va: fx.Int64,
        xq_va: fx.Int64,
        xs_va: fx.Int64,
        w1_va: fx.Int64,
        w1s_va: fx.Int64,
        w2_va: fx.Int64,
        w2s_va: fx.Int64,
        out_va: fx.Int64,
        out_scale_va: fx.Int64,
        residual_va: fx.Int64,
        residual_out_va: fx.Int64,
        norm_weight_va: fx.Int64,
        t_in_ca_i32: fx.Int32,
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
        topk_ids_va: fx.Int64,
        disp_grp_tile_offs_va: fx.Int64,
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
            call_args_tab_va,
            xq_va,
            xs_va,
            w1_va,
            w1s_va,
            w2_va,
            w2s_va,
            out_va,
            out_scale_va,
            residual_va,
            residual_out_va,
            norm_weight_va,
            t_in_ca_i32,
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
            topk_ids_va,
            disp_grp_tile_offs_va,
        ).launch(grid=(1, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


def _compile_nonsp_fused_preamble_kernel(
    *,
    e_loc: int,
    model_dim: int,
    a_dtype: str,
    topk: int,
    block_m_sort: int,
    bm_gemm1: int,
    gemm2_bm: int,
):
    """Single-launch non-SP fused preamble: WG 0 runs local-expert sort + folded
    build_tile_meta + call_args_tab while WGs 1..N concurrently quantize x (BF16 -> MX).
    Replaces 3 separate launches (per_1x32_mx_quant_hip + moe_sorting_opus_fwd + build_tile_meta).
    """
    if e_loc > 64:
        raise ValueError(
            f"_compile_nonsp_fused_preamble_kernel requires e_loc <= 64, got {e_loc}"
        )
    if a_dtype not in ("fp4", "fp8"):
        raise ValueError(f"Unsupported a_dtype={a_dtype!r}")
    if model_dim % 128 != 0:
        raise ValueError(f"model_dim must be multiple of 128, got {model_dim}")

    mg_rep = max(1, bm_gemm1 // block_m_sort)
    mg_per_sort = max(1, block_m_sort // bm_gemm1)
    g2_rep = max(1, gemm2_bm // block_m_sort)
    g2_per_sort = max(1, block_m_sort // gemm2_bm)
    n_groups = model_dim // 32
    n_chunks = (n_groups + 63) // 64
    xq_b = model_dim // 2 if a_dtype == "fp4" else model_dim
    xs_b = n_groups
    q_grp_bytes = 16 if a_dtype == "fp4" else 32

    # LDS layout for WG 0 (256 threads): 6 arrays of 65 int32s + 1 tot_a = 1564 B
    off_hist = 0
    off_cur = 68 * 4
    off_toff = 136 * 4
    off_g1off = 204 * 4
    off_g2off = 272 * 4
    off_act = 340 * 4
    off_tota = 408 * 4
    lds_bytes = 416 * 4

    kname = (
        f"gm_nonsp_fused_pre_E{e_loc}_D{model_dim}_{a_dtype}_k{topk}"
        f"_bs{block_m_sort}_g1{bm_gemm1}_g2{gemm2_bm}"
    )

    @fx.struct
    class SharedNonSpPre:
        __annotations__ = {"arena": fx.Array[fx.Int8, lds_bytes, 16]}

    @flyc.kernel(name=kname, known_block_size=[256, 1, 1])
    def _fused_pre_kernel(
        x_va: fx.Int64,
        topk_ids_va: fx.Int64,
        topk_w_va: fx.Int64,
        xq_va: fx.Int64,
        xs_va: fx.Int64,
        sorted_ids_va: fx.Int64,
        sorted_weights_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        num_valid_ids_va: fx.Int64,
        mgroup_tab_va: fx.Int64,
        total_m_tiles_va: fx.Int64,
        exp_tile_offs_g2_va: fx.Int64,
        active_exps_g2_va: fx.Int64,
        num_active_exps_g2_va: fx.Int64,
        g2_mgroup_tab_va: fx.Int64,
        total_g2_tiles_va: fx.Int64,
        call_args_tab_va: fx.Int64,
        w1_va: fx.Int64,
        w1s_va: fx.Int64,
        w2_va: fx.Int64,
        w2s_va: fx.Int64,
        out_va: fx.Int64,
        out_scale_va: fx.Int64,
        residual_va: fx.Int64,
        residual_out_va: fx.Int64,
        norm_weight_va: fx.Int64,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        m_partial_rows_i32: fx.Int32,
        max_tiles_g1_i32: fx.Int32,
        rank_i32: fx.Int32,
        ep_rank_i32: fx.Int32,
        use_route_i32: fx.Int32,
        use_s8_i32: fx.Int32,
        situ_beta1: fx.Float32,
        situ_beta2: fx.Float32,
        clamp_limit: fx.Float32,
        eps_f32: fx.Float32,
        q_grid_i32: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(SharedNonSpPre).peek()
        lds_base = fx.Int32(fx.ptrtoint(lds.arena.ptr))
        tid = fx.Int32(gpu.thread_id("x"))
        wg_x = fx.Int32(gpu.block_id("x"))
        wave = tid >> fx.Int32(6)
        lane = tid & fx.Int32(63)

        if wg_x == fx.Int32(0):
            # 0. Populate dynamic slots in call_args_tab
            if (tid == fx.Int32(0)) & (call_args_tab_va != fx.Int64(0)):
                isa.agent_st_u64(call_args_tab_va + fx.Int64(cl.CA_XQ * 8), xq_va)
                isa.agent_st_u64(call_args_tab_va + fx.Int64(cl.CA_XS * 8), xs_va)
                isa.agent_st_u64(call_args_tab_va + fx.Int64(cl.CA_W1 * 8), w1_va)
                isa.agent_st_u64(call_args_tab_va + fx.Int64(cl.CA_W1S * 8), w1s_va)
                isa.agent_st_u64(call_args_tab_va + fx.Int64(cl.CA_W2 * 8), w2_va)
                isa.agent_st_u64(call_args_tab_va + fx.Int64(cl.CA_W2S * 8), w2s_va)
                isa.agent_st_u64(call_args_tab_va + fx.Int64(cl.CA_OUT * 8), out_va)
                isa.agent_st_u64(
                    call_args_tab_va + fx.Int64(cl.CA_OUT_SCALE * 8), out_scale_va
                )
                isa.agent_st_u64(
                    call_args_tab_va + fx.Int64(cl.CA_RESIDUAL * 8), residual_va
                )
                isa.agent_st_u64(
                    call_args_tab_va + fx.Int64(cl.CA_RESIDUAL_OUT * 8), residual_out_va
                )
                isa.agent_st_u64(
                    call_args_tab_va + fx.Int64(cl.CA_NORM_WEIGHT * 8), norm_weight_va
                )
                isa.agent_st_u32(
                    call_args_tab_va + fx.Int64(cl.CA_T_IN * 8), t_global_i32
                )
                isa.agent_st_u32(
                    call_args_tab_va + fx.Int64(cl.CA_T_GLOBAL * 8), t_global_i32
                )
                isa.agent_st_u32(
                    call_args_tab_va + fx.Int64(cl.CA_L_ROWS * 8), l_rows_i32
                )
                isa.agent_st_u32(
                    call_args_tab_va + fx.Int64(cl.CA_VALID_OWNER_ROWS * 8),
                    valid_owner_rows_i32,
                )
                isa.agent_st_u32(
                    call_args_tab_va + fx.Int64(cl.CA_VALID_ROWS_PER_RANK * 8),
                    l_rows_i32,
                )
                isa.agent_st_u32(
                    call_args_tab_va + fx.Int64(cl.CA_M_PARTIAL_ROWS * 8),
                    m_partial_rows_i32,
                )
                isa.agent_st_u32(
                    call_args_tab_va + fx.Int64(cl.CA_MAX_TILES_G1 * 8),
                    max_tiles_g1_i32,
                )
                isa.agent_st_u32(
                    call_args_tab_va + fx.Int64(cl.CA_XQ_B * 8), fx.Int32(xq_b)
                )
                isa.agent_st_u32(
                    call_args_tab_va + fx.Int64(cl.CA_XS_B * 8), fx.Int32(xs_b)
                )
                isa.agent_st_u32(call_args_tab_va + fx.Int64(cl.CA_RANK * 8), rank_i32)
                isa.agent_st_u32(
                    call_args_tab_va + fx.Int64(cl.CA_USE_ROUTE * 8), use_route_i32
                )
                isa.agent_st_u32(
                    call_args_tab_va + fx.Int64(cl.CA_USE_S8 * 8), use_s8_i32
                )
                isa.agent_st_u32(
                    call_args_tab_va + fx.Int64(cl.CA_SITU_BETA1 * 8),
                    situ_beta1.bitcast(fx.Int32),
                )
                isa.agent_st_u64(
                    call_args_tab_va + fx.Int64(cl.CA_TOPK_IDS * 8), topk_ids_va
                )
                isa.agent_st_u32(
                    call_args_tab_va + fx.Int64(cl.CA_SITU_BETA2 * 8),
                    situ_beta2.bitcast(fx.Int32),
                )
                isa.agent_st_u32(
                    call_args_tab_va + fx.Int64(cl.CA_CLAMP_LIMIT * 8),
                    clamp_limit.bitcast(fx.Int32),
                )
                isa.agent_st_u32(
                    call_args_tab_va + fx.Int64(cl.CA_EPS * 8),
                    eps_f32.bitcast(fx.Int32),
                )

            # 1. Zero local-expert histogram
            if tid < fx.Int32(e_loc):
                ce._lds_store_i32(
                    lds_base + fx.Int32(off_hist) + tid * fx.Int32(4), fx.Int32(0)
                )
            isa.s_barrier()

            # 2. Pass 1: count hits per local expert [ep_rank * e_loc .. +e_loc)
            eid_lo = ep_rank_i32 * fx.Int32(e_loc)
            total_routes = t_global_i32 * fx.Int32(topk)
            ids_rsrc = isa.buf_rsrc(topk_ids_va, total_routes * fx.Int32(4))
            w_rsrc = isa.buf_rsrc(topk_w_va, total_routes * fx.Int32(4))
            r_idx = tid
            while r_idx < total_routes:
                eid = isa.buf_load_i32(ids_rsrc, r_idx * fx.Int32(4), 0)
                e_loc_i = eid - eid_lo
                if fx.Uint32(e_loc_i) < fx.Uint32(e_loc):
                    _lds_atomic_add_i32(
                        lds_base + fx.Int32(off_hist) + e_loc_i * fx.Int32(4),
                        fx.Int32(1),
                    )
                r_idx = r_idx + fx.Int32(256)
            isa.s_barrier()

            # 3. Single-wave exact prefix sums over e_loc <= 64
            if wave == fx.Int32(0):
                in_e = lane < fx.Int32(e_loc)
                cnt = (
                    ce._lds_load_i32(lds_base + fx.Int32(off_hist) + lane * fx.Int32(4))
                    if in_e
                    else fx.Int32(0)
                )
                n_t = (
                    (cnt + fx.Int32(block_m_sort - 1)) // fx.Int32(block_m_sort)
                    if in_e
                    else fx.Int32(0)
                )
                a_v = (cnt > fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                g1_v = (
                    ((n_t + fx.Int32(mg_rep - 1)) // fx.Int32(mg_rep))
                    if fx.const_expr(bm_gemm1 > block_m_sort)
                    else (n_t * fx.Int32(mg_per_sort))
                )
                g2_v = (
                    ((n_t + fx.Int32(g2_rep - 1)) // fx.Int32(g2_rep))
                    if fx.const_expr(gemm2_bm > block_m_sort)
                    else (n_t * fx.Int32(g2_per_sort))
                )
                t_incl = _wave_incl_scan_i32(n_t)
                a_incl = _wave_incl_scan_i32(a_v)
                g1_incl = _wave_incl_scan_i32(g1_v)
                g2_incl = _wave_incl_scan_i32(g2_v)
                t_excl = t_incl - n_t
                a_excl = a_incl - a_v
                g1_excl = g1_incl - g1_v
                g2_excl = g2_incl - g2_v
                if in_e:
                    ce._lds_store_i32(
                        lds_base + fx.Int32(off_toff) + lane * fx.Int32(4), t_excl
                    )
                    ce._lds_store_i32(
                        lds_base + fx.Int32(off_cur) + lane * fx.Int32(4),
                        t_excl * fx.Int32(block_m_sort),
                    )
                    ce._lds_store_i32(
                        lds_base + fx.Int32(off_g1off) + lane * fx.Int32(4), g1_excl
                    )
                    ce._lds_store_i32(
                        lds_base + fx.Int32(off_g2off) + lane * fx.Int32(4), g2_excl
                    )
                    isa.agent_st_u32(
                        exp_tile_offs_g2_va + fx.Int64(lane) * fx.Int64(4), g2_excl
                    )
                    if a_v != fx.Int32(0):
                        ce._lds_store_i32(
                            lds_base + fx.Int32(off_act) + a_excl * fx.Int32(4), lane
                        )
                        isa.agent_st_u32(
                            active_exps_g2_va + fx.Int64(a_excl) * fx.Int64(4), lane
                        )
                if lane == fx.Int32(63):
                    ce._lds_store_i32(
                        lds_base + fx.Int32(off_toff) + fx.Int32(e_loc * 4), t_incl
                    )
                    ce._lds_store_i32(
                        lds_base + fx.Int32(off_g1off) + fx.Int32(e_loc * 4), g1_incl
                    )
                    ce._lds_store_i32(
                        lds_base + fx.Int32(off_g2off) + fx.Int32(e_loc * 4), g2_incl
                    )
                    ce._lds_store_i32(lds_base + fx.Int32(off_tota), a_incl)
                    isa.agent_st_u32(num_valid_ids_va, t_incl * fx.Int32(block_m_sort))
                    isa.agent_st_u32(num_valid_ids_va + fx.Int64(4), t_global_i32)
                    isa.agent_st_u32(num_active_exps_g2_va, a_incl)
                    isa.agent_st_u32(total_m_tiles_va, g1_incl)
                    isa.agent_st_u32(total_g2_tiles_va, g2_incl)
                    isa.agent_st_u32(exp_tile_offs_g2_va + fx.Int64(e_loc * 4), g2_incl)
            isa.s_barrier()

            # 4. Write mgroup_tab, g2_mgroup_tab, sorted_eids, and pad tail slots
            tot_a = ce._lds_load_i32(lds_base + fx.Int32(off_tota))
            mg_rsrc = isa.buf_rsrc(mgroup_tab_va, 0x7FFFF000)
            g2_mg_rsrc = isa.buf_rsrc(g2_mgroup_tab_va, 0x7FFFF000)
            sids_rsrc = isa.buf_rsrc(sorted_ids_va, 0x7FFFF000)
            swts_rsrc = isa.buf_rsrc(sorted_weights_va, 0x7FFFF000)
            seids_rsrc = isa.buf_rsrc(sorted_eids_va, 0x7FFFF000)

            if tid < tot_a:
                e = ce._lds_load_i32(lds_base + fx.Int32(off_act) + tid * fx.Int32(4))
                cnt_e = ce._lds_load_i32(
                    lds_base + fx.Int32(off_hist) + e * fx.Int32(4)
                )
                t0 = ce._lds_load_i32(lds_base + fx.Int32(off_toff) + e * fx.Int32(4))
                t1 = ce._lds_load_i32(
                    lds_base + fx.Int32(off_toff) + (e + fx.Int32(1)) * fx.Int32(4)
                )
                m_row_start = t0 * fx.Int32(block_m_sort)
                row_end = t1 * fx.Int32(block_m_sort)
                mg0 = ce._lds_load_i32(lds_base + fx.Int32(off_g1off) + e * fx.Int32(4))
                mg1 = ce._lds_load_i32(
                    lds_base + fx.Int32(off_g1off) + (e + fx.Int32(1)) * fx.Int32(4)
                )
                g_loc = fx.Int32(0)
                while g_loc < (mg1 - mg0):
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
                g2_0 = ce._lds_load_i32(
                    lds_base + fx.Int32(off_g2off) + e * fx.Int32(4)
                )
                g2_1 = ce._lds_load_i32(
                    lds_base + fx.Int32(off_g2off) + (e + fx.Int32(1)) * fx.Int32(4)
                )
                g2_loc = fx.Int32(0)
                while g2_loc < (g2_1 - g2_0):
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
                ti_s = t0
                while ti_s < t1:
                    isa.buf_store_i32(
                        e, seids_rsrc, ti_s * fx.Int32(4), 0, aux=isa.AUX_NONE
                    )
                    ti_s = ti_s + fx.Int32(1)
                pad_p = m_row_start + cnt_e
                while pad_p < row_end:
                    isa.buf_store_i32(
                        t_global_i32,
                        sids_rsrc,
                        pad_p * fx.Int32(4),
                        0,
                        aux=isa.AUX_NONE,
                    )
                    isa.buf_store_i32(
                        fx.Int32(0),
                        swts_rsrc,
                        pad_p * fx.Int32(4),
                        0,
                        aux=isa.AUX_NONE,
                    )
                    pad_p = pad_p + fx.Int32(1)

            # 5. Pass 2: scatter local routes into sorted_ids / sorted_weights (hot in L1/L2)
            r_idx = tid
            while r_idx < total_routes:
                eid = isa.buf_load_i32(ids_rsrc, r_idx * fx.Int32(4), 0)
                e_loc_i = eid - eid_lo
                if fx.Uint32(e_loc_i) < fx.Uint32(e_loc):
                    wt_bits = isa.buf_load_i32(w_rsrc, r_idx * fx.Int32(4), 0)
                    pos = _lds_atomic_add_i32(
                        lds_base + fx.Int32(off_cur) + e_loc_i * fx.Int32(4),
                        fx.Int32(1),
                    )
                    tok = r_idx // fx.Int32(topk)
                    slot_k = r_idx - tok * fx.Int32(topk)
                    sid = (slot_k << fx.Int32(24)) | tok
                    isa.buf_store_i32(
                        sid, sids_rsrc, pos * fx.Int32(4), 0, aux=isa.AUX_NONE
                    )
                    isa.buf_store_i32(
                        wt_bits, swts_rsrc, pos * fx.Int32(4), 0, aux=isa.AUX_NONE
                    )
                r_idx = r_idx + fx.Int32(256)
            isa.wait_vmcnt(0)
        else:
            # Concurrent BF16 -> MXFP4/MXFP8 row quantization (4 rows/WG)
            q_wg = wg_x - fx.Int32(1)
            x_rsrc = isa.buf_rsrc(x_va, 0x7FFFF000)
            xq_rsrc = isa.buf_rsrc(xq_va, 0x7FFFF000)
            xs_rsrc = isa.buf_rsrc(xs_va, 0x7FFFF000)
            z_v4 = fx.Vector.from_elements(
                [fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)], fx.Int32
            )
            poison_i32 = _llvm.PoisonOp(T.i32).res
            is_s4_lane = (lane & fx.Int32(3)) == fx.Int32(0)
            stride_rows = q_grid_i32 * fx.Int32(4)
            row = q_wg * fx.Int32(4) + wave
            while row < t_global_i32:
                loaded_chunks = []
                for c in fx.range_constexpr(n_chunks):
                    g = fx.Int32(c * 64) + lane
                    v0, v1, v2, v3 = z_v4, z_v4, z_v4, z_v4
                    if g < fx.Int32(n_groups):
                        x_byte_off = (
                            row * fx.Int32(model_dim) + g * fx.Int32(32)
                        ) * fx.Int32(2)
                        v0 = isa.buf_load_v4i32(x_rsrc, x_byte_off, 0)
                        v1 = isa.buf_load_v4i32(x_rsrc, x_byte_off + fx.Int32(16), 0)
                        v2 = isa.buf_load_v4i32(x_rsrc, x_byte_off + fx.Int32(32), 0)
                        v3 = isa.buf_load_v4i32(x_rsrc, x_byte_off + fx.Int32(48), 0)
                    loaded_chunks.append((g, v0, v1, v2, v3))

                for c in fx.range_constexpr(n_chunks):
                    g, v0, v1, v2, v3 = loaded_chunks[c]
                    if g < fx.Int32(n_groups):
                        vals: list[fx.Float32] = []
                        for vec in (v0, v1, v2, v3):
                            for k in fx.range_constexpr(4):
                                dw = fx.Int32(vec[k])
                                vals.append((dw << fx.Int32(16)).bitcast(fx.Float32))
                                vals.append(
                                    (dw & fx.Int32(0xFFFF0000)).bitcast(fx.Float32)
                                )
                        amax = isa.v_max3_abs_f32(vals[0], vals[1], vals[2])
                        for idx in fx.range_constexpr(3, 30, 3):
                            amax = amax.maximumf(
                                isa.v_max3_abs_f32(
                                    vals[idx], vals[idx + 1], vals[idx + 2]
                                )
                            )
                        amax = amax.maximumf(
                            isa.v_max3_abs_f32(vals[30], vals[31], fx.Float32(0.0))
                        )
                        if fx.const_expr(a_dtype == "fp4"):
                            e8m0, qscale = isa.e8m0_from_amax_fp4(amax)
                            qv4 = fx.Vector.from_elements(
                                [
                                    isa.pack_fp4x8_f32(vals[0:8], qscale),
                                    isa.pack_fp4x8_f32(vals[8:16], qscale),
                                    isa.pack_fp4x8_f32(vals[16:24], qscale),
                                    isa.pack_fp4x8_f32(vals[24:32], qscale),
                                ],
                                fx.Int32,
                            )
                        else:
                            e8m0, qscale = isa.e8m0_from_amax_fp8(amax)
                            qv4_0 = fx.Vector.from_elements(
                                [
                                    isa.pack_fp8x4_f32(vals[0:4], qscale),
                                    isa.pack_fp8x4_f32(vals[4:8], qscale),
                                    isa.pack_fp8x4_f32(vals[8:12], qscale),
                                    isa.pack_fp8x4_f32(vals[12:16], qscale),
                                ],
                                fx.Int32,
                            )
                            qv4_1 = fx.Vector.from_elements(
                                [
                                    isa.pack_fp8x4_f32(vals[16:20], qscale),
                                    isa.pack_fp8x4_f32(vals[20:24], qscale),
                                    isa.pack_fp8x4_f32(vals[24:28], qscale),
                                    isa.pack_fp8x4_f32(vals[28:32], qscale),
                                ],
                                fx.Int32,
                            )
                        b0 = e8m0 & fx.Int32(0xFF)
                        b1 = fx.Int32(
                            rocdl.update_dpp(
                                T.i32, poison_i32, b0.ir_value(), 0xB1, 0xF, 0xF, True
                            )
                        )
                        p01 = b0 | (b1 << fx.Int32(8))
                        p23 = fx.Int32(
                            rocdl.update_dpp(
                                T.i32, poison_i32, p01.ir_value(), 0x4E, 0xF, 0xF, True
                            )
                        )
                        packed_s4 = p01 | (p23 << fx.Int32(16))
                        q_off = row * fx.Int32(xq_b) + g * fx.Int32(q_grp_bytes)
                        s_off = row * fx.Int32(xs_b) + g
                        if fx.const_expr(a_dtype == "fp4"):
                            isa.buf_store_v4i32(
                                qv4, xq_rsrc, q_off, 0, aux=isa.AUX_NONE
                            )
                        else:
                            isa.buf_store_v4i32(
                                qv4_0, xq_rsrc, q_off, 0, aux=isa.AUX_NONE
                            )
                            isa.buf_store_v4i32(
                                qv4_1,
                                xq_rsrc,
                                q_off + fx.Int32(16),
                                0,
                                aux=isa.AUX_NONE,
                            )
                        if is_s4_lane:
                            isa.buf_store_i32(
                                packed_s4, xs_rsrc, s_off, 0, aux=isa.AUX_NONE
                            )
                row = row + stride_rows
            isa.wait_vmcnt(0)

    @flyc.jit
    def _launch(
        x_va: fx.Int64,
        topk_ids_va: fx.Int64,
        topk_w_va: fx.Int64,
        xq_va: fx.Int64,
        xs_va: fx.Int64,
        sorted_ids_va: fx.Int64,
        sorted_weights_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        num_valid_ids_va: fx.Int64,
        mgroup_tab_va: fx.Int64,
        total_m_tiles_va: fx.Int64,
        exp_tile_offs_g2_va: fx.Int64,
        active_exps_g2_va: fx.Int64,
        num_active_exps_g2_va: fx.Int64,
        g2_mgroup_tab_va: fx.Int64,
        total_g2_tiles_va: fx.Int64,
        call_args_tab_va: fx.Int64,
        w1_va: fx.Int64,
        w1s_va: fx.Int64,
        w2_va: fx.Int64,
        w2s_va: fx.Int64,
        out_va: fx.Int64,
        out_scale_va: fx.Int64,
        residual_va: fx.Int64,
        residual_out_va: fx.Int64,
        norm_weight_va: fx.Int64,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        m_partial_rows_i32: fx.Int32,
        max_tiles_g1_i32: fx.Int32,
        rank_i32: fx.Int32,
        ep_rank_i32: fx.Int32,
        use_route_i32: fx.Int32,
        use_s8_i32: fx.Int32,
        situ_beta1: fx.Float32,
        situ_beta2: fx.Float32,
        clamp_limit: fx.Float32,
        eps_f32: fx.Float32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        raw_q = (t_global_i32 + fx.Int32(3)) >> fx.Int32(2)
        q_grid = (raw_q < fx.Int32(1)).select(
            fx.Int32(1),
            (raw_q > fx.Int32(cl.NUM_CUS - 1)).select(fx.Int32(cl.NUM_CUS - 1), raw_q),
        )
        _fused_pre_kernel(
            x_va,
            topk_ids_va,
            topk_w_va,
            xq_va,
            xs_va,
            sorted_ids_va,
            sorted_weights_va,
            sorted_eids_va,
            num_valid_ids_va,
            mgroup_tab_va,
            total_m_tiles_va,
            exp_tile_offs_g2_va,
            active_exps_g2_va,
            num_active_exps_g2_va,
            g2_mgroup_tab_va,
            total_g2_tiles_va,
            call_args_tab_va,
            w1_va,
            w1s_va,
            w2_va,
            w2s_va,
            out_va,
            out_scale_va,
            residual_va,
            residual_out_va,
            norm_weight_va,
            t_global_i32,
            l_rows_i32,
            valid_owner_rows_i32,
            m_partial_rows_i32,
            max_tiles_g1_i32,
            rank_i32,
            ep_rank_i32,
            use_route_i32,
            use_s8_i32,
            situ_beta1,
            situ_beta2,
            clamp_limit,
            eps_f32,
            q_grid,
        ).launch(grid=(fx.Int32(1) + q_grid, 1, 1), block=(256, 1, 1), stream=stream)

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
                v4_m = isa.buf_load_v4i32(
                    hb_rsrc, t4 * fx.Int32(4), 0, aux=isa.AUX_NONE
                )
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
    is_guinterleave: bool = False,
) -> bool:
    if inter_dim_loc > 512:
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
        is_guinterleave=is_guinterleave,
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
    use_disp_inbox: bool = False,
    ag_wire_format: str = "int4",
    trace_phases: bool = False,
    sp_pipe_red: bool = False,
    sp_progressive_p3: bool = False,
    nonsp_ag_mode: str = "cu_c8_fg",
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
    ag_blk_bytes = (
        cl.INT4_BLOCK_BYTES if ag_wire_format == "int4" else ce.AG_MXFP8_BLOCK_BYTES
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
        f"_k{k_gemm2}_nw{comb_cfg.n_win}_w{''.join(str(w // 512) for w in win_widths)}_dm{int(dense_mode)}_g{g_exp}_di{int(use_disp_inbox)}"
        f"_hr{int(gemm1_cfg.publish_hrdy_epoch)}_por{int(pipelined_owner_reduce)}"
        f"_bpag{int(band_pipelined_ag)}_pw4{int(prenorm_win_int4_ag)}_{ag_wire_format}"
        f"_{comb_cfg.epi_mode}_{comb_cfg.out_dtype}"
        f"_isp{int(comb_cfg.input_sp)}_osp{int(comb_cfg.output_sp)}_c4{int(comb_cfg.compress_ag_int4)}"
        + ("_pt1" if trace_phases else "")
        + ("_sb4" if gemm1_cfg.situ_b4 else "")
        + ("_pam" if gemm1_cfg.pair_amax else "")
        + ("_g1tm" if gemm1_cfg.tile_major else "")
        + ("_dgs1" if gemm1_cfg.disp_group_sync else "")
        + (
            f"_io{gemm2_cfg.item_ovh_base_q12}x{gemm2_cfg.item_ovh_tok_q12}"
            if gemm2_cfg.item_ovh_base_q12
            else ""
        )
        + ("_wn" if gemm2_cfg.wide_n else "")
        + ("_w2nt" if gemm2_cfg.w2_nt else "")
        + ("_sppr" if sp_pipe_red else "")
        + ("_dp2p" if comb_cfg.direct_p2p_combine else "")
        + ("_noo" if gemm2_cfg.direct_p2p_no_orig else "")
        + f"_g1m{gemm1_cfg.tile_mode}_bm2{gemm2_cfg.bm_total}_bs{gemm1_cfg.block_m_sort}"
        + (
            f"_ag{nonsp_ag_mode}"
            if (comb_cfg.direct_p2p_combine and not comb_cfg.output_sp)
            else ""
        )
    )

    @flyc.kernel(name=kname, known_block_size=[cl.BLOCK_THREADS, 1, 1])
    def _grandpipe_kernel(
        call_args_va: fx.Int64,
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

        def _trace_ts(
            pt_va: fx.Int64,
            wg_i32: fx.Int32,
            tid_i32: fx.Int32,
            row: int,
            target_wg: int,
            slot_idx: int,
        ) -> None:
            if fx.const_expr(trace_phases):  # noqa: SIM102
                if (wg_i32 == fx.Int32(target_wg)) & (tid_i32 == fx.Int32(0)):
                    isa.agent_st_u64(
                        pt_va + fx.Int64((row * 64 + slot_idx) * 8),
                        isa.s_memrealtime(),
                    )

        def _trace_ts_max(
            pt_va: fx.Int64,
            tid_i32: fx.Int32,
            row: int,
            slot_idx: int,
        ) -> None:
            if fx.const_expr(trace_phases):  # noqa: SIM102
                if tid_i32 == fx.Int32(0):
                    isa.agent_atomic_max_u64(
                        pt_va + fx.Int64((row * 64 + slot_idx) * 8),
                        isa.s_memrealtime(),
                    )

        if fx.const_expr(trace_phases):  # noqa: SIM102
            if isa.opaque_vgpr_i32(fx.Int32(99), side_effects=True) == fx.Int32(99):
                pt_entry = isa._uni_i64(
                    isa.agent_ld_u64(
                        isa.launder_sgpr_i64(call_args_va)
                        + fx.Int64(cl.CA_PHASE_TRACE * 8)
                    )
                )
                tid_e = fx.Int32(gpu.thread_id("x"))
                wg_e = fx.Int32(gpu.block_id("x"))
                _trace_ts(pt_entry, wg_e, tid_e, 0, 0, 0)
                _trace_ts(pt_entry, wg_e, tid_e, 1, k_gemm2 * cl.XCD_COUNT, 0)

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

        # Sequential opaque phases (1-arg call_args_va -> zero cross-phase SGPR spills)
        # Phase 1: GEMM1 + Act + H Quant (+ hrdy_epoch publish or CTRL_G1_DONE barrier)
        if isa.opaque_vgpr_i32(fx.Int32(1), side_effects=True) == fx.Int32(1):
            p1 = isa.launder_sgpr_i64(call_args_va)

            def _p1_64(idx: int) -> fx.Int64:
                return isa._uni_i64(isa.agent_ld_u64(p1 + fx.Int64(idx * 8)))

            def _p1_32(idx: int) -> fx.Int32:
                return isa._uni_i32(isa.agent_ld_u32(p1 + fx.Int64(idx * 8)))

            def _p1_f32(idx: int) -> fx.Float32:
                return isa._uni_i32(isa.agent_ld_u32(p1 + fx.Int64(idx * 8))).bitcast(
                    fx.Float32
                )

            tid = fx.Int32(gpu.thread_id("x"))
            wg_p1 = fx.Int32(gpu.block_id("x"))
            pt_p1 = (
                _p1_64(cl.CA_PHASE_TRACE)
                if fx.const_expr(trace_phases)
                else fx.Int64(0)
            )
            _trace_ts(pt_p1, wg_p1, tid, 0, 0, 4)
            ctrl_va = _p1_64(cl.CA_CTRL)
            ipc_me_va = _p1_64(cl.CA_IPC_ME)
            epoch_va = _p1_64(cl.CA_EPOCH)
            err_va = _p1_64(cl.CA_ERR)
            rank_i32 = _p1_32(cl.CA_RANK)
            epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
            slot = epoch_i32 & fx.Int32(1)
            ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(
                cl.CTRL_WORDS_PER_SLOT * 4
            )
            if fx.const_expr(
                comb_cfg.world > 1 and comb_cfg.input_sp and use_disp_inbox
            ):
                if fx.const_expr(not gemm1_cfg.disp_group_sync):
                    wave_in_wg = tid // fx.Int32(64)
                    lane = tid % fx.Int32(64)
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
                    if tid == fx.Int32(0):
                        _fence_acquire_l1_l2()
                        isa.wait_vmcnt(0)
                    isa.s_barrier()
                    _trace_ts(pt_p1, wg_p1, tid, 3, 0, 0)
                disp_pay_me_va = _p1_64(cl.CA_DISP_PAY_ME)
                disp_slot_va = (
                    disp_pay_me_va
                    + fx.Int64(disp_slot0_off)
                    + fx.Int64(slot) * fx.Int64(disp_slot_bytes)
                )
                l_rows_p1 = _p1_32(cl.CA_L_ROWS)
                xq_b_p1 = _p1_32(cl.CA_XQ_B)
                xq_in_va = disp_slot_va
                xs_in_va = disp_slot_va + fx.Int64(
                    fx.Int32(comb_cfg.world) * l_rows_p1
                ) * fx.Int64(xq_b_p1)
            else:
                xq_in_va = _p1_64(cl.CA_XQ)
                xs_in_va = _p1_64(cl.CA_XS)

            hrdy_va_p1 = (
                _p1_64(cl.CA_HRDY_EPOCH)
                if fx.const_expr(gemm1_cfg.publish_hrdy_epoch)
                else None
            )
            disp_grp_offs_va_p1 = (
                _p1_64(cl.CA_DISP_GRP_TILE_OFFS)
                if fx.const_expr(gemm1_cfg.disp_group_sync)
                else None
            )
            g1.emit_gemm1_8w_body(
                lds_base,
                xq_in_va,
                xs_in_va,
                _p1_64(cl.CA_W1),
                _p1_64(cl.CA_W1S),
                _p1_64(cl.CA_SORTED_IDS),
                _p1_64(cl.CA_SORTED_EIDS),
                _p1_64(cl.CA_MGROUP_TAB),
                _p1_64(cl.CA_TOTAL_M_TILES),
                _p1_64(cl.CA_HQ),
                _p1_64(cl.CA_HSS),
                ctrl_va,
                ipc_me_va,
                err_va,
                _p1_32(cl.CA_T_IN),
                _p1_32(cl.CA_MAX_TILES_G1),
                rank_i32,
                epoch_i32,
                _p1_f32(cl.CA_SITU_BETA1),
                _p1_f32(cl.CA_SITU_BETA2),
                _p1_f32(cl.CA_CLAMP_LIMIT),
                cfg=gemm1_cfg,
                hrdy_epoch_va=hrdy_va_p1,
                disp_grp_tile_offs_va=disp_grp_offs_va_p1,
                trace_phases=trace_phases,
                trace_pt_va=pt_p1 if fx.const_expr(trace_phases) else None,
            )
            if fx.const_expr(gemm1_cfg.publish_hrdy_epoch):
                isa.s_barrier()
                if tid == fx.Int32(0):
                    isa.agent_atomic_add_i32(
                        ctrl_slot_va + fx.Int64(cl.CTRL_G1_DONE * 4), fx.Int32(1)
                    )
            else:
                _grid_barrier_256(
                    ctrl_slot_va, tid, word_offset=cl.CTRL_G1_DONE, flush_l2=False
                )
            _trace_ts(pt_p1, wg_p1, tid, 0, 0, 5)
            _trace_ts(pt_p1, wg_p1, tid, 1, k_gemm2 * cl.XCD_COUNT, 1)

        rocdl.sched_barrier(0)
        # Phase 2: Persistent Windowed GEMM2 || ksum/RS (+ lagged reduce/AG for w < n_win - 2)
        if isa.opaque_vgpr_i32(fx.Int32(2), side_effects=True) == fx.Int32(2):
            p2 = isa.launder_sgpr_i64(call_args_va)

            def _p2_64(idx: int) -> fx.Int64:
                return isa._uni_i64(isa.agent_ld_u64(p2 + fx.Int64(idx * 8)))

            def _p2_32(idx: int) -> fx.Int32:
                return isa._uni_i32(isa.agent_ld_u32(p2 + fx.Int64(idx * 8)))

            tid = fx.Int32(gpu.thread_id("x"))
            wg_x = fx.Int32(gpu.block_id("x"))
            pt_p2 = (
                _p2_64(cl.CA_PHASE_TRACE)
                if fx.const_expr(trace_phases)
                else fx.Int64(0)
            )
            ctrl_va = _p2_64(cl.CA_CTRL)
            ipc_me_va = _p2_64(cl.CA_IPC_ME)
            epoch_va = _p2_64(cl.CA_EPOCH)
            epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
            slot = epoch_i32 & fx.Int32(1)
            ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(
                cl.CTRL_WORDS_PER_SLOT * 4
            )
            w2_va = _p2_64(cl.CA_W2)
            w2s_va = _p2_64(cl.CA_W2S)
            sorted_eids_va = _p2_64(cl.CA_SORTED_EIDS)
            exp_tile_offs_va = _p2_64(cl.CA_EXP_TILE_OFFS_G2)
            active_exps_va = _p2_64(cl.CA_ACTIVE_EXPS_G2)
            num_active_exps_va = _p2_64(cl.CA_NUM_ACTIVE_EXPS_G2)
            out_va = _p2_64(cl.CA_OUT)
            residual_va = _p2_64(cl.CA_RESIDUAL)
            residual_out_va = _p2_64(cl.CA_RESIDUAL_OUT)
            t_in_i32 = _p2_32(cl.CA_T_IN)
            t_global_i32 = _p2_32(cl.CA_T_GLOBAL)
            l_rows_i32 = _p2_32(cl.CA_L_ROWS)
            valid_owner_rows_i32 = _p2_32(cl.CA_VALID_OWNER_ROWS)
            valid_rows_per_rank_i32 = _p2_32(cl.CA_VALID_ROWS_PER_RANK)
            m_partial_rows_i32 = _p2_32(cl.CA_M_PARTIAL_ROWS)
            rank_i32 = _p2_32(cl.CA_RANK)
            use_route_i32 = _p2_32(cl.CA_USE_ROUTE)
            use_s8_i32 = _p2_32(cl.CA_USE_S8)
            hrdy_va_p2 = (
                _p2_64(cl.CA_HRDY_EPOCH)
                if fx.const_expr(gemm2_cfg.poll_hrdy_w0)
                else None
            )

            slot_in_xcd = wg_x // fx.Int32(cl.XCD_COUNT)
            p_out_0_va = _p2_64(cl.CA_P_BUF0)
            p_out_1_va = _p2_64(cl.CA_P_BUF1)
            s8_out_0_va = (
                _p2_64(cl.CA_S8_BUF0) if use_s8_i32 != fx.Int32(0) else fx.Int64(0)
            )
            s8_out_1_va = (
                _p2_64(cl.CA_S8_BUF1) if use_s8_i32 != fx.Int32(0) else fx.Int64(0)
            )
            tok_part_off_va = (
                _p2_64(cl.CA_TOK_PART_OFF)
                if use_route_i32 != fx.Int32(0)
                else fx.Int64(0)
            )
            disp_recv_order_va = _p2_64(cl.CA_DISP_RECV_ORDER)
            disp_peer_counts_va = _p2_64(cl.CA_DISP_PEER_COUNTS)
            send_buf_va = _p2_64(cl.CA_SEND_BUF)
            peer_ipc_tab_va = _p2_64(cl.CA_PEER_IPC_TAB)
            handles_va = _p2_64(cl.CA_SDMA_HANDLES)
            err_va = _p2_64(cl.CA_ERR)
            relay_bounce_tab_va = _p2_64(cl.CA_RELAY_BOUNCE_TAB)
            relay_poll_tab_va = _p2_64(cl.CA_RELAY_POLL_TAB)
            l_rows_u = l_rows_i32 // fx.Int32(comb_cfg.wire_unit_rows)

            if fx.const_expr(comb_cfg.direct_p2p_combine):
                g2.emit_gemm2_win_8w_body(
                    lds_base,
                    _p2_64(cl.CA_HQ),
                    _p2_64(cl.CA_HSS),
                    w2_va,
                    w2s_va,
                    _p2_64(cl.CA_SORTED_IDS),
                    _p2_64(cl.CA_SORTED_WEIGHTS),
                    sorted_eids_va,
                    exp_tile_offs_va,
                    active_exps_va,
                    num_active_exps_va,
                    fx.Int64(0),
                    fx.Int64(0),
                    fx.Int64(0),
                    ctrl_slot_va,
                    fx.Int32(0),
                    fx.Int32(0),
                    m_partial_rows_i32,
                    t_in_i32,
                    cfg=gemm2_cfg,
                    publish_win_ready=False,
                    use_g2_mgroup_tab=True,
                    g2_mgroup_tab_va=_p2_64(cl.CA_G2_MGROUP_TAB),
                    total_g2_tiles_va=_p2_64(cl.CA_TOTAL_G2_TILES),
                    bd_win_i32=fx.Int32(comb_cfg.model_dim),
                    active_wgs_per_xcd=fx.Int32(cl.CUS_PER_XCD),
                    h_aux=isa.AUX_SC1,
                    hrdy_epoch_va=hrdy_va_p2,
                    epoch_i32=epoch_i32,
                    err_va=err_va,
                    direct_comb_me_va=_p2_64(cl.CA_DIRECT_COMB_ME),
                    peer_direct_comb_tab_va=_p2_64(cl.CA_PEER_DIRECT_COMB_TAB),
                    direct_comb_slot_bytes=_p2_64(cl.CA_DIRECT_COMB_SLOT_BYTES),
                    direct_comb_s8_off=_p2_64(cl.CA_DIRECT_COMB_S8_OFF),
                    direct_comb_orig_row_off=_p2_64(cl.CA_DIRECT_COMB_ORIG_ROW_OFF),
                    l_rows_i32=l_rows_i32,
                    t_global_i32=t_global_i32,
                )
                isa.wait_vmcnt(0)
                _grid_barrier_256(
                    ctrl_slot_va, tid, word_offset=cl.CTRL_P2_DONE, flush_l2=False
                )
                if (wg_x == fx.Int32(0)) & (tid == fx.Int32(0)):
                    epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
                    flag_off = fx.Int64(
                        cl.flag_byte_offset(cl.PH_COMB_1HOP, 0, 0)
                    ) + fx.Int64(rank_i32) * fx.Int64(8)
                    for p in fx.range_constexpr(comb_cfg.world):
                        if fx.Int32(p) != rank_i32:
                            p_ipc_va = isa.agent_ld_u64(
                                peer_ipc_tab_va + fx.Int64(p) * fx.Int64(8)
                            )
                            isa.sys_st_u64(p_ipc_va + flag_off, epoch_u64)
            elif slot_in_xcd < fx.Int32(k_gemm2):
                g2.emit_gemm2_persistent_wins_8w(
                    lds_base,
                    _p2_64(cl.CA_HQ),
                    _p2_64(cl.CA_HSS),
                    w2_va,
                    w2s_va,
                    _p2_64(cl.CA_SORTED_IDS),
                    _p2_64(cl.CA_SORTED_WEIGHTS),
                    sorted_eids_va,
                    exp_tile_offs_va,
                    active_exps_va,
                    num_active_exps_va,
                    (
                        _p2_64(cl.CA_ROUTE_DST_ROW)
                        if use_route_i32 != fx.Int32(0)
                        else fx.Int64(0)
                    ),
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
                    g2_mgroup_tab_va=_p2_64(cl.CA_G2_MGROUP_TAB),
                    total_g2_tiles_va=_p2_64(cl.CA_TOTAL_G2_TILES),
                    win_widths=win_widths,
                    start_win=0,
                    h_aux=isa.AUX_SC1,
                    hrdy_epoch_va=hrdy_va_p2,
                    epoch_i32=epoch_i32,
                    err_va=err_va,
                    trace_phases=trace_phases,
                    trace_pt_va=pt_p2,
                )
                if fx.const_expr(not band_pipelined_ag):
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
                    prod_wg = slot_in_xcd * fx.Int32(cl.XCD_COUNT) + (
                        wg_x & fx.Int32(7)
                    )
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
                        active_wg_id_i32=(
                            prod_wg if fx.const_expr(prenorm_win_int4_ag) else wg_x
                        ),
                        active_num_wgs_i32=fx.Int32(
                            n_prod if prenorm_win_int4_ag else cl.NUM_CUS
                        ),
                    )
                    isa.wait_vmcnt_barrier(0)
                    _trace_ts(pt_p2, wg_x, tid, 0, 0, 12)
                    _trace_ts_max(pt_p2, tid, 2, 12)
            else:
                _trace_ts(pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 2)
                g2.emit_gemm2_win_8w_body(
                    lds_base,
                    _p2_64(cl.CA_HQ),
                    _p2_64(cl.CA_HSS),
                    w2_va,
                    w2s_va,
                    _p2_64(cl.CA_SORTED_IDS),
                    _p2_64(cl.CA_SORTED_WEIGHTS),
                    sorted_eids_va,
                    exp_tile_offs_va,
                    active_exps_va,
                    num_active_exps_va,
                    (
                        _p2_64(cl.CA_ROUTE_DST_ROW)
                        if use_route_i32 != fx.Int32(0)
                        else fx.Int64(0)
                    ),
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
                    g2_mgroup_tab_va=_p2_64(cl.CA_G2_MGROUP_TAB),
                    total_g2_tiles_va=_p2_64(cl.CA_TOTAL_G2_TILES),
                    bd_win_i32=fx.Int32(win_widths[0]),
                    active_wgs_per_xcd=fx.Int32(cl.CUS_PER_XCD),
                    h_aux=isa.AUX_SC1,
                    hrdy_epoch_va=hrdy_va_p2,
                    epoch_i32=epoch_i32,
                    err_va=err_va,
                )
                _trace_ts(pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 3)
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
                    if w == fx.Int32(0):
                        _trace_ts(pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 4)
                    elif w == fx.Int32(1):
                        _trace_ts(pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 8)
                    elif w == fx.Int32(2):
                        _trace_ts(pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 12)
                    elif w == fx.Int32(3):
                        _trace_ts(pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 18)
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
                    if w == fx.Int32(0):
                        _trace_ts(pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 5)
                    elif w == fx.Int32(1):
                        _trace_ts(pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 9)
                    elif w == fx.Int32(2):
                        _trace_ts(pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 13)
                    elif w == fx.Int32(3):
                        _trace_ts(pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 19)

                    if fx.const_expr(prenorm_win_int4_ag):  # noqa: SIM102
                        # S3 1-window lag: reduce & fire 2nd-hop AG for (w - 1) after ksum(w)
                        if w >= fx.Int32(1):
                            w_prev = w - fx.Int32(1)
                            wave_in_wg = tid // fx.Int32(64)
                            lane = tid % fx.Int32(64)
                            if wave_in_wg == fx.Int32(0):
                                if lane == fx.Int32(0):
                                    enc_done_wait_va = ctrl_slot_va + fx.Int64(
                                        (cl.CTRL_ENC_DONE_BASE + w_prev) * 4
                                    )
                                    while isa.agent_ld_u32(enc_done_wait_va) < fx.Int32(
                                        n_cons
                                    ):
                                        rocdl.s_sleep(1)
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
                                ag_blk_bytes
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
                                w_prev,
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
                                ag_wire_format=ag_wire_format,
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
                                if lane == fx.Int32(0):
                                    enc_done_wait_va = ctrl_slot_va + fx.Int64(
                                        (cl.CTRL_ENC_DONE_BASE + w_red) * 4
                                    )
                                    while isa.agent_ld_u32(enc_done_wait_va) < fx.Int32(
                                        n_cons
                                    ):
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
                            if w == fx.Int32(0):
                                _trace_ts(
                                    pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 6
                                )
                            elif w == fx.Int32(1):
                                _trace_ts(
                                    pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 10
                                )
                            elif w == fx.Int32(2):
                                _trace_ts(
                                    pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 14
                                )
                            elif w == fx.Int32(3):
                                _trace_ts(
                                    pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 20
                                )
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
                            ) * fx.Int64(l_rows_i32) * fx.Int64(comb_cfg.out_row_bytes)
                            ag_res_base_off_p2 = (
                                fx.Int64(comb_cfg.world)
                                * fx.Int64(l_rows_i32)
                                * fx.Int64(comb_cfg.out_row_bytes + scale_row_bytes)
                            )
                            ag_self_res_va = (
                                ag_inbox_slot_va
                                + ag_res_base_off_p2
                                + fx.Int64(rank_i32)
                                * fx.Int64(l_rows_i32)
                                * fx.Int64(comb_cfg.model_dim * 2)
                            )
                            red_claim_va = ctrl_slot_va + (
                                fx.Int64(cl.CTRL_RED_CLAIM_BASE) + w_red * fx.Int64(32)
                            ) * fx.Int64(4)
                            disp_send_inv_va_p2 = (
                                _p2_64(cl.CA_DISP_SEND_INV)
                                if fx.const_expr(not comb_cfg.dense_combine)
                                else None
                            )
                            disp_send_idx_va_p2 = (
                                _p2_64(cl.CA_DISP_SEND_IDX)
                                if fx.const_expr(not comb_cfg.dense_combine)
                                else None
                            )
                            disp_send_cnts_va_p2 = (
                                _p2_64(cl.CA_DISP_SEND_CNTS)
                                if fx.const_expr(not comb_cfg.dense_combine)
                                else None
                            )
                            ce.emit_owner_reduce_win_8w(
                                comb_inbox_slot_va,
                                _p2_64(cl.CA_U_OWNER),
                                _p2_64(cl.CA_OWNER_SQ),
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
                                disp_send_inv_va=disp_send_inv_va_p2,
                                disp_send_idx_va=disp_send_idx_va_p2,
                                disp_send_cnts_va=disp_send_cnts_va_p2,
                                active_wg_id_i32=(
                                    cons_wg
                                    if fx.const_expr(not comb_cfg.dense_combine)
                                    else None
                                ),
                                active_num_wgs_i32=(
                                    fx.Int32(n_cons)
                                    if fx.const_expr(not comb_cfg.dense_combine)
                                    else None
                                ),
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
                                if (red_prev + fx.Int32(1)) == fx.Int32(  # noqa: SIM102
                                    n_cons * 8
                                ):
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
                                                        + fx.Int64(w_red)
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
                            if w == fx.Int32(0):
                                _trace_ts(
                                    pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 7
                                )
                            elif w == fx.Int32(1):
                                _trace_ts(
                                    pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 11
                                )
                            elif w == fx.Int32(2):
                                _trace_ts(
                                    pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 15
                                )
                            elif w == fx.Int32(3):
                                _trace_ts(
                                    pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 21
                                )
                    w = w + fx.Int32(1)
                if fx.const_expr(prenorm_win_int4_ag):
                    w_pen = fx.Int32(comb_cfg.n_win - 2)
                    wave_in_wg = tid // fx.Int32(64)
                    lane = tid % fx.Int32(64)
                    if wave_in_wg == fx.Int32(0):
                        if lane == fx.Int32(0):
                            enc_done_pen_va = ctrl_slot_va + fx.Int64(
                                (cl.CTRL_ENC_DONE_BASE + w_pen) * 4
                            )
                            while isa.agent_ld_u32(enc_done_pen_va) < fx.Int32(n_cons):
                                rocdl.s_sleep(1)
                        sdma.wait_ipc_flags_sys(
                            ipc_me_va,
                            cl.PH_COMB_1HOP,
                            w_pen,
                            rank_i32,
                            epoch_i32,
                            comb_cfg.world,
                            lane,
                            err_va,
                        )
                    isa.s_barrier()
                    col_off_pen, bd_pen = _win_col_off_and_bd(w_pen)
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
                    ag_self_va = ag_inbox_slot_va + fx.Int64(rank_i32) * fx.Int64(
                        l_rows_u_ag
                    ) * fx.Int64(n_chunks_all) * fx.Int64(ag_blk_bytes)
                    cons_wg = (slot_in_xcd - fx.Int32(k_gemm2)) * fx.Int32(
                        cl.XCD_COUNT
                    ) + (wg_x & fx.Int32(7))
                    cons_wave_id = cons_wg * fx.Int32(cl.WAVES_PER_WG) + wave_in_wg
                    ce.emit_prenorm_win_int4_ag_reduce_win_8w(
                        lds_base,
                        comb_inbox_slot_va,
                        ag_self_va,
                        ctrl_slot_va,
                        peer_ipc_tab_va,
                        handles_va,
                        w_pen,
                        col_off_pen,
                        bd_pen,
                        l_rows_i32,
                        valid_owner_rows_i32,
                        rank_i32,
                        epoch_i32,
                        cons_wave_id,
                        n_cons * cl.WAVES_PER_WG,
                        cfg=comb_cfg,
                        ag_slot0_off=ag_slot0_off,
                        ag_slot_bytes=ag_slot_bytes,
                        ag_wire_format=ag_wire_format,
                    )
                    isa.wait_vmcnt_barrier(0)
                    _trace_ts(pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 4)
            _grid_barrier_256(ctrl_slot_va, tid, word_offset=cl.CTRL_P2_DONE)
            _trace_ts(pt_p2, wg_x, tid, 0, 0, 13)
            if slot_in_xcd < fx.Int32(k_gemm2):
                _trace_ts_max(pt_p2, tid, 2, 13)
            _trace_ts(pt_p2, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 16)

        rocdl.sched_barrier(0)
        # Phase 3: Final-window combine + epilogue + AG + peer unpack + ctrl clear + epoch++
        if isa.opaque_vgpr_i32(fx.Int32(3), side_effects=True) == fx.Int32(3):
            p3 = isa.launder_sgpr_i64(call_args_va)

            def _p3_64(idx: int) -> fx.Int64:
                return isa._uni_i64(isa.agent_ld_u64(p3 + fx.Int64(idx * 8)))

            def _p3_32(idx: int) -> fx.Int32:
                return isa._uni_i32(isa.agent_ld_u32(p3 + fx.Int64(idx * 8)))

            def _p3_f32(idx: int) -> fx.Float32:
                return isa._uni_i32(isa.agent_ld_u32(p3 + fx.Int64(idx * 8))).bitcast(
                    fx.Float32
                )

            tid = fx.Int32(gpu.thread_id("x"))
            wg_x = fx.Int32(gpu.block_id("x"))
            grid_x = fx.Int32(gpu.grid_dim.x)
            ctrl_va = _p3_64(cl.CA_CTRL)
            ipc_me_va = _p3_64(cl.CA_IPC_ME)
            epoch_va = _p3_64(cl.CA_EPOCH)
            epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
            slot = epoch_i32 & fx.Int32(1)
            ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(
                cl.CTRL_WORDS_PER_SLOT * 4
            )
            disp_send_idx_va = _p3_64(cl.CA_DISP_SEND_IDX)
            disp_send_cnts_va = _p3_64(cl.CA_DISP_SEND_CNTS)
            out_va = _p3_64(cl.CA_OUT)
            out_scale_va = _p3_64(cl.CA_OUT_SCALE)
            residual_va = _p3_64(cl.CA_RESIDUAL)
            residual_out_va = _p3_64(cl.CA_RESIDUAL_OUT)
            norm_weight_va = _p3_64(cl.CA_NORM_WEIGHT)
            t_global_i32 = _p3_32(cl.CA_T_GLOBAL)
            l_rows_i32 = _p3_32(cl.CA_L_ROWS)
            valid_owner_rows_i32 = _p3_32(cl.CA_VALID_OWNER_ROWS)
            valid_rows_per_rank_i32 = _p3_32(cl.CA_VALID_ROWS_PER_RANK)
            rank_i32 = _p3_32(cl.CA_RANK)
            use_route_i32 = _p3_32(cl.CA_USE_ROUTE)
            use_s8_i32 = _p3_32(cl.CA_USE_S8)
            eps_f32 = _p3_f32(cl.CA_EPS)

            p_out_0_va = _p3_64(cl.CA_P_BUF0)
            p_out_1_va = _p3_64(cl.CA_P_BUF1)
            s8_out_0_va = (
                _p3_64(cl.CA_S8_BUF0) if use_s8_i32 != fx.Int32(0) else fx.Int64(0)
            )
            s8_out_1_va = (
                _p3_64(cl.CA_S8_BUF1) if use_s8_i32 != fx.Int32(0) else fx.Int64(0)
            )
            tok_part_off_va = (
                _p3_64(cl.CA_TOK_PART_OFF)
                if use_route_i32 != fx.Int32(0)
                else fx.Int64(0)
            )
            disp_recv_order_va = _p3_64(cl.CA_DISP_RECV_ORDER)
            disp_peer_counts_va = _p3_64(cl.CA_DISP_PEER_COUNTS)
            send_buf_va = _p3_64(cl.CA_SEND_BUF)
            peer_ipc_tab_va = _p3_64(cl.CA_PEER_IPC_TAB)
            handles_va = _p3_64(cl.CA_SDMA_HANDLES)
            err_va = _p3_64(cl.CA_ERR)
            relay_bounce_tab_va = _p3_64(cl.CA_RELAY_BOUNCE_TAB)
            relay_poll_tab_va = _p3_64(cl.CA_RELAY_POLL_TAB)
            u_owner_va = _p3_64(cl.CA_U_OWNER)
            owner_sq_va = _p3_64(cl.CA_OWNER_SQ)

            if fx.const_expr(comb_cfg.direct_p2p_combine):
                pt_p3_dp = (
                    _p3_64(cl.CA_PHASE_TRACE)
                    if fx.const_expr(trace_phases)
                    else fx.Int64(0)
                )
                wave_in_wg_p3 = tid // fx.Int32(64)
                lane_p3 = tid % fx.Int32(64)
                if wave_in_wg_p3 == fx.Int32(0):
                    sdma.wait_ipc_flags_sys(
                        ipc_me_va,
                        cl.PH_COMB_1HOP,
                        0,
                        rank_i32,
                        epoch_i32,
                        comb_cfg.world,
                        lane_p3,
                        err_va,
                        include_self=False,
                    )
                isa.s_barrier()
                _trace_ts(pt_p3_dp, wg_x, tid, 0, 0, 14)
                use_fg_ag = (not comb_cfg.output_sp) and (nonsp_ag_mode == "cu_c8_fg")
                eff_peer_ag_tab_va = (
                    _p3_64(cl.CA_PEER_DISP_PAY_TAB)
                    if fx.const_expr(use_fg_ag)
                    else peer_ipc_tab_va
                )
                eff_ag_slot0_off = disp_slot0_off if use_fg_ag else ag_slot0_off
                eff_ag_slot_bytes = disp_slot_bytes if use_fg_ag else ag_slot_bytes
                ce.emit_direct_p2p_owner_reduce_8w(
                    _p3_64(cl.CA_DIRECT_COMB_ME),
                    _p3_64(cl.CA_TOPK_IDS),
                    out_va,
                    valid_owner_rows_i32,
                    epoch_i32,
                    _p3_64(cl.CA_DIRECT_COMB_SLOT_BYTES),
                    _p3_64(cl.CA_DIRECT_COMB_S8_OFF),
                    model_dim=comb_cfg.model_dim,
                    topk=comb_cfg.topk,
                    num_experts_total=comb_cfg.num_experts_total,
                    world=comb_cfg.world,
                    output_sp=comb_cfg.output_sp,
                    peer_ag_tab_va=eff_peer_ag_tab_va,
                    ag_slot0_off=eff_ag_slot0_off,
                    ag_slot_bytes=eff_ag_slot_bytes,
                    l_rows_i32=l_rows_i32,
                    rank_i32=rank_i32,
                    ag_mode=nonsp_ag_mode,
                )
                _trace_ts(pt_p3_dp, wg_x, tid, 0, 0, 15)
                if fx.const_expr((not comb_cfg.output_sp) and comb_cfg.world > 1):
                    isa.wait_vmcnt_barrier(0)
                    if tid == fx.Int32(0):
                        wg_done_ag = isa.agent_atomic_add_i32(
                            ctrl_slot_va + fx.Int64(cl.CTRL_UNPACK_DONE * 4),
                            fx.Int32(1),
                        )
                        if (wg_done_ag + fx.Int32(1)) == grid_x:
                            epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
                            flag_off_ag = fx.Int64(
                                cl.flag_byte_offset(cl.PH_COMB_AG, 0, 0)
                            ) + fx.Int64(rank_i32) * fx.Int64(8)
                            if fx.const_expr(nonsp_ag_mode == "sdma_1d"):
                                self_row_off_b = (
                                    fx.Int64(rank_i32)
                                    * fx.Int64(l_rows_i32)
                                    * fx.Int64(comb_cfg.out_row_bytes)
                                )
                                self_src_va = out_va + self_row_off_b
                                owner_out_bytes = valid_owner_rows_i32 * fx.Int32(
                                    comb_cfg.out_row_bytes
                                )
                                for p_step in fx.range_constexpr(1, comb_cfg.world):
                                    p_i32 = (rank_i32 + fx.Int32(p_step)) % fx.Int32(
                                        comb_cfg.world
                                    )
                                    p_ipc_va = isa.agent_ld_u64(
                                        peer_ipc_tab_va + fx.Int64(p_i32) * fx.Int64(8)
                                    )
                                    p_flag_va = p_ipc_va + flag_off_ag
                                    if owner_out_bytes > fx.Int32(0):
                                        p_dst_va = (
                                            p_ipc_va
                                            + fx.Int64(ag_slot0_off)
                                            + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
                                            + self_row_off_b
                                        )
                                        sdma.sdma_put_1d(
                                            handles_va,
                                            p_i32,
                                            self_src_va,
                                            p_dst_va,
                                            owner_out_bytes,
                                            p_flag_va,
                                            epoch_u64,
                                            mp=False,
                                        )
                                    else:
                                        sdma.sdma_signal_only(
                                            handles_va,
                                            p_i32,
                                            p_flag_va,
                                            epoch_u64,
                                            mp=False,
                                        )
                            else:
                                for p in fx.range_constexpr(comb_cfg.world):
                                    if fx.Int32(p) != rank_i32:
                                        p_ipc_va = isa.agent_ld_u64(
                                            peer_ipc_tab_va + fx.Int64(p) * fx.Int64(8)
                                        )
                                        isa.sys_st_u64(
                                            p_ipc_va + flag_off_ag, epoch_u64
                                        )
                            isa.wait_vmcnt(0)
                    if wave_in_wg_p3 == fx.Int32(0):
                        sdma.wait_ipc_flags_sys(
                            ipc_me_va,
                            cl.PH_COMB_AG,
                            0,
                            rank_i32,
                            epoch_i32,
                            comb_cfg.world,
                            lane_p3,
                            err_va,
                            include_self=False,
                        )
                    isa.s_barrier()
                    _trace_ts(pt_p3_dp, wg_x, tid, 0, 0, 16)
                    ag_recv_me_va = (
                        _p3_64(cl.CA_DISP_PAY_ME)
                        if fx.const_expr(use_fg_ag)
                        else ipc_me_va
                    )
                    ag_inbox_slot_va = (
                        ag_recv_me_va
                        + fx.Int64(eff_ag_slot0_off)
                        + fx.Int64(slot) * fx.Int64(eff_ag_slot_bytes)
                    )
                    stride_b = grid_x * fx.Int32(cl.BLOCK_THREADS * 16)
                    base_off_b = (wg_x * fx.Int32(cl.BLOCK_THREADS) + tid) * fx.Int32(
                        16
                    )
                    for p in fx.range_constexpr(comb_cfg.world):
                        p_i32 = fx.Int32(p)
                        if p_i32 != rank_i32:
                            p_row_start = p_i32 * l_rows_i32
                            rem_p = t_global_i32 - p_row_start
                            valid_p = (rem_p > fx.Int32(0)).select(
                                (rem_p < l_rows_i32).select(rem_p, l_rows_i32),
                                fx.Int32(0),
                            )
                            p_bytes = valid_p * fx.Int32(comb_cfg.out_row_bytes)
                            if p_bytes > fx.Int32(0):
                                src_p_va = ag_inbox_slot_va + fx.Int64(
                                    p_row_start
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
                    isa.wait_vmcnt(0)
                _trace_ts(pt_p3_dp, wg_x, tid, 0, 0, 17)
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
            elif fx.const_expr(band_pipelined_ag):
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
                # Producers already ran ksum(w_fin) & consumers ran reduce(w_pen) before CTRL_P2_DONE!
                pt_p3 = (
                    _p3_64(cl.CA_PHASE_TRACE)
                    if fx.const_expr(trace_phases)
                    else fx.Int64(0)
                )
                w_fin = fx.Int32(comb_cfg.n_win - 1)
                col_off_fin, bd_fin = _win_col_off_and_bd(w_fin)
                wave_in_wg = tid // fx.Int32(64)
                lane = tid % fx.Int32(64)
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
                ag_self_va = ag_inbox_slot_va + fx.Int64(rank_i32) * fx.Int64(
                    l_rows_u_ag
                ) * fx.Int64(n_chunks_all) * fx.Int64(ag_blk_bytes)
                wg_wave_id = wg_x * fx.Int32(cl.WAVES_PER_WG) + wave_in_wg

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
                isa.s_barrier()
                _trace_ts(pt_p3, wg_x, tid, 0, 0, 5)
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
                    ag_wire_format=ag_wire_format,
                )
                _trace_ts(pt_p3, wg_x, tid, 0, 0, 6)
                # Lazy CTRL_RED_DONE[w_fin] wait inside coop8_epi overlaps Pass A / Step-0 with AG(w_fin)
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
                    ag_wire_format=ag_wire_format,
                    wait_self_red_fin_count=cl.NUM_CUS * cl.WAVES_PER_WG,
                )
                _trace_ts(pt_p3, wg_x, tid, 0, 0, 7)
                _trace_ts(pt_p3, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 6)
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
                pt_p3 = (
                    _p3_64(cl.CA_PHASE_TRACE)
                    if fx.const_expr(trace_phases)
                    else fx.Int64(0)
                )
                _trace_ts(pt_p3, wg_x, tid, 0, 0, 14)
                disp_send_inv_va = (
                    _p3_64(cl.CA_DISP_SEND_INV)
                    if fx.const_expr(not comb_cfg.dense_combine)
                    else None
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
                    cfg=comb_cfg,
                    comb_slot0_off=comb_slot0_off,
                    comb_slot_bytes=comb_slot_bytes,
                    ag_slot0_off=ag_slot0_off,
                    ag_slot_bytes=ag_slot_bytes,
                    valid_rows_per_rank_i32=valid_rows_per_rank_i32,
                    pipelined_owner_reduce=pipelined_owner_reduce,
                    u_owner_va=u_owner_va,
                    owner_sq_va=owner_sq_va,
                    disp_send_inv_va=disp_send_inv_va,
                    trace_phases=trace_phases,
                    trace_pt_va=pt_p3,
                    sp_progressive_p3=sp_progressive_p3,
                )
                _trace_ts(pt_p3, wg_x, tid, 0, 0, 16)
                _trace_ts(pt_p3, wg_x, tid, 1, k_gemm2 * cl.XCD_COUNT, 17)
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
                                        peer_ipc_tab_va + fx.Int64(p_i32) * fx.Int64(8)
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
                                ctrl_slot_va + fx.Int64(cl.CTRL_M_LOCAL * 4),
                                fx.Int32(1),
                            )
                        else:
                            while isa.agent_ld_u32(
                                ctrl_slot_va + fx.Int64(cl.CTRL_M_LOCAL * 4)
                            ) == fx.Int32(0):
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
                                    src_res_rsrc = isa.buf_rsrc(src_res_va, p_res_bytes)
                                    dst_res_rsrc = isa.buf_rsrc(dst_res_va, p_res_bytes)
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
                _trace_ts(pt_p3, wg_x, tid, 0, 0, 17)

        rocdl.sched_barrier(0)

    @flyc.jit
    def _launch(
        call_args_va: fx.Int64,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _grandpipe_kernel(call_args_va).launch(
            grid=(cl.NUM_CUS, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream
        )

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
    use_disp_inbox: bool = False,
):
    """Single-launch small-T GrandPipe: Phase 0 unpack -> Phase 1 fused G1+G2 -> Phase 2 ksum+CU push -> Phase 3 epi+AG."""
    total_lds_bytes, scratch_bytes, h_bytes, _hss_bytes = _compute_fused_lds_h_layout(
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
        f"_{g2_cfg.p_dtype}_{comb_cfg.wire_format}_dm{int(dense_mode)}_g{g_exp}_di{int(use_disp_inbox)}"
        f"_{comb_cfg.epi_mode}_{comb_cfg.out_dtype}_isp{int(comb_cfg.input_sp)}_osp{int(comb_cfg.output_sp)}"
        + ("_sb4" if g1_cfg.situ_b4 else "")
    )

    @flyc.kernel(name=kname, known_block_size=[cl.BLOCK_THREADS, 1, 1])
    def _smallt_kernel(
        call_args_va: fx.Int64,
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

        rocdl.sched_barrier(0)
        if isa.opaque_vgpr_i32(fx.Int32(1), side_effects=True) == fx.Int32(1):
            p1 = isa.launder_sgpr_i64(call_args_va)

            def _p1_64(idx: int) -> fx.Int64:
                return isa._uni_i64(isa.agent_ld_u64(p1 + fx.Int64(idx * 8)))

            def _p1_32(idx: int) -> fx.Int32:
                return isa._uni_i32(isa.agent_ld_u32(p1 + fx.Int64(idx * 8)))

            def _p1_f32(idx: int) -> fx.Float32:
                return isa._uni_i32(isa.agent_ld_u32(p1 + fx.Int64(idx * 8))).bitcast(
                    fx.Float32
                )

            tid = fx.Int32(gpu.thread_id("x"))
            ctrl_va = _p1_64(cl.CA_CTRL)
            ipc_me_va = _p1_64(cl.CA_IPC_ME)
            epoch_va = _p1_64(cl.CA_EPOCH)
            err_va = _p1_64(cl.CA_ERR)
            rank_i32 = _p1_32(cl.CA_RANK)
            epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
            slot = epoch_i32 & fx.Int32(1)
            ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(
                cl.CTRL_WORDS_PER_SLOT * 4
            )
            if fx.const_expr(
                comb_cfg.world > 1 and comb_cfg.input_sp and use_disp_inbox
            ):
                wave_in_wg = tid // fx.Int32(64)
                lane_w = tid % fx.Int32(64)
                wait_sub = 0 if dense_mode else (g_exp - 1)
                if wave_in_wg == fx.Int32(0):
                    sdma.wait_ipc_flags_sys(
                        ipc_me_va,
                        cl.PH_DISP_DATA,
                        wait_sub,
                        rank_i32,
                        epoch_i32,
                        comb_cfg.world,
                        lane_w,
                        err_va,
                        include_self=False,
                    )
                isa.s_barrier()
                if tid == fx.Int32(0):
                    _fence_acquire_l1_l2()
                    isa.wait_vmcnt(0)
                isa.s_barrier()
                disp_pay_me_va = _p1_64(cl.CA_DISP_PAY_ME)
                disp_slot_va = (
                    disp_pay_me_va
                    + fx.Int64(disp_slot0_off)
                    + fx.Int64(slot) * fx.Int64(disp_slot_bytes)
                )
                l_rows_p1 = _p1_32(cl.CA_L_ROWS)
                xq_b_p1 = _p1_32(cl.CA_XQ_B)
                xq_va = disp_slot_va
                xs_va = disp_slot_va + fx.Int64(
                    fx.Int32(comb_cfg.world) * l_rows_p1
                ) * fx.Int64(xq_b_p1)
            else:
                xq_va = _p1_64(cl.CA_XQ)
                xs_va = _p1_64(cl.CA_XS)

            w1_va = _p1_64(cl.CA_W1)
            w1s_va = _p1_64(cl.CA_W1S)
            w2_va = _p1_64(cl.CA_W2)
            w2s_va = _p1_64(cl.CA_W2S)
            sorted_eids_va = _p1_64(cl.CA_SORTED_EIDS)
            t_in_i32 = _p1_32(cl.CA_T_IN)
            m_partial_rows_i32 = _p1_32(cl.CA_M_PARTIAL_ROWS)
            max_tiles_i32 = _p1_32(cl.CA_MAX_TILES_G1)
            use_route_i32 = _p1_32(cl.CA_USE_ROUTE)
            use_s8_i32 = _p1_32(cl.CA_USE_S8)
            situ_beta1 = _p1_f32(cl.CA_SITU_BETA1)
            situ_beta2 = _p1_f32(cl.CA_SITU_BETA2)
            clamp_limit = _p1_f32(cl.CA_CLAMP_LIMIT)

            h_lds_off = lds_base + fx.Int32(scratch_bytes)
            hss_lds_off = h_lds_off + fx.Int32(h_bytes)
            lds_claim_addr = lds_base + fx.Int32(total_lds_bytes - 64)
            sorted_ids_va = _p1_64(cl.CA_SORTED_IDS)
            num_valid_ids_va = _p1_64(cl.CA_NUM_VALID_IDS)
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
                    sorted_weights_va = _p1_64(cl.CA_SORTED_WEIGHTS)
                    route_dst_row_va = (
                        _p1_64(cl.CA_ROUTE_DST_ROW)
                        if use_route_i32 != fx.Int32(0)
                        else fx.Int64(0)
                    )
                    p_out_va = _p1_64(cl.CA_P_BUF0)
                    s8_out_va = (
                        _p1_64(cl.CA_S8_BUF0)
                        if use_s8_i32 != fx.Int32(0)
                        else fx.Int64(0)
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
            p2 = isa.launder_sgpr_i64(call_args_va)

            def _p2_64(idx: int) -> fx.Int64:
                return isa._uni_i64(isa.agent_ld_u64(p2 + fx.Int64(idx * 8)))

            def _p2_32(idx: int) -> fx.Int32:
                return isa._uni_i32(isa.agent_ld_u32(p2 + fx.Int64(idx * 8)))

            tid = fx.Int32(gpu.thread_id("x"))
            wg_x = fx.Int32(gpu.block_id("x"))
            ctrl_va = _p2_64(cl.CA_CTRL)
            ipc_me_va = _p2_64(cl.CA_IPC_ME)
            epoch_va = _p2_64(cl.CA_EPOCH)
            epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
            slot = epoch_i32 & fx.Int32(1)
            ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(
                cl.CTRL_WORDS_PER_SLOT * 4
            )
            t_global_i32 = _p2_32(cl.CA_T_GLOBAL)
            l_rows_i32 = _p2_32(cl.CA_L_ROWS)
            valid_rows_per_rank_i32 = _p2_32(cl.CA_VALID_ROWS_PER_RANK)
            rank_i32 = _p2_32(cl.CA_RANK)
            use_route_i32 = _p2_32(cl.CA_USE_ROUTE)
            use_s8_i32 = _p2_32(cl.CA_USE_S8)
            p_win_va = _p2_64(cl.CA_P_BUF0)
            s8_win_va = (
                _p2_64(cl.CA_S8_BUF0) if use_s8_i32 != fx.Int32(0) else fx.Int64(0)
            )
            tok_part_off_va = (
                _p2_64(cl.CA_TOK_PART_OFF)
                if use_route_i32 != fx.Int32(0)
                else fx.Int64(0)
            )
            ce.emit_ksum_and_send_win_8w(
                lds_base,
                p_win_va,
                s8_win_va,
                tok_part_off_va,
                _p2_64(cl.CA_DISP_RECV_ORDER),
                _p2_64(cl.CA_DISP_PEER_COUNTS),
                _p2_64(cl.CA_SEND_BUF),
                ipc_me_va,
                _p2_64(cl.CA_PEER_IPC_TAB),
                _p2_64(cl.CA_SDMA_HANDLES),
                ctrl_va,
                _p2_64(cl.CA_ERR),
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
                relay_bounce_tab_va=_p2_64(cl.CA_RELAY_BOUNCE_TAB),
                relay_poll_tab_va=_p2_64(cl.CA_RELAY_POLL_TAB),
                bd_win_i32=fx.Int32(comb_cfg.model_dim),
                active_wg_id_i32=wg_x,
                active_num_wgs_i32=fx.Int32(cl.NUM_CUS),
            )
            # Ensure all 256 WGs finish writing self's comb_inbox[rank] before Phase 3 reads it
            _grid_barrier_256(ctrl_slot_va, tid, word_offset=cl.CTRL_P2_DONE)

        rocdl.sched_barrier(0)
        if isa.opaque_vgpr_i32(fx.Int32(3), side_effects=True) == fx.Int32(3):
            p3 = isa.launder_sgpr_i64(call_args_va)

            def _p3_64(idx: int) -> fx.Int64:
                return isa._uni_i64(isa.agent_ld_u64(p3 + fx.Int64(idx * 8)))

            def _p3_32(idx: int) -> fx.Int32:
                return isa._uni_i32(isa.agent_ld_u32(p3 + fx.Int64(idx * 8)))

            def _p3_f32(idx: int) -> fx.Float32:
                return isa._uni_i32(isa.agent_ld_u32(p3 + fx.Int64(idx * 8))).bitcast(
                    fx.Float32
                )

            tid = fx.Int32(gpu.thread_id("x"))
            wg_x = fx.Int32(gpu.block_id("x"))
            grid_x = fx.Int32(gpu.grid_dim.x)
            ctrl_va = _p3_64(cl.CA_CTRL)
            ipc_me_va = _p3_64(cl.CA_IPC_ME)
            epoch_va = _p3_64(cl.CA_EPOCH)
            epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
            slot = epoch_i32 & fx.Int32(1)
            ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(
                cl.CTRL_WORDS_PER_SLOT * 4
            )
            disp_send_idx_va = _p3_64(cl.CA_DISP_SEND_IDX)
            disp_send_cnts_va = _p3_64(cl.CA_DISP_SEND_CNTS)
            out_va = _p3_64(cl.CA_OUT)
            out_scale_va = _p3_64(cl.CA_OUT_SCALE)
            residual_va = _p3_64(cl.CA_RESIDUAL)
            residual_out_va = _p3_64(cl.CA_RESIDUAL_OUT)
            norm_weight_va = _p3_64(cl.CA_NORM_WEIGHT)
            t_global_i32 = _p3_32(cl.CA_T_GLOBAL)
            l_rows_i32 = _p3_32(cl.CA_L_ROWS)
            valid_owner_rows_i32 = _p3_32(cl.CA_VALID_OWNER_ROWS)
            valid_rows_per_rank_i32 = _p3_32(cl.CA_VALID_ROWS_PER_RANK)
            rank_i32 = _p3_32(cl.CA_RANK)
            eps_f32 = _p3_f32(cl.CA_EPS)
            peer_ipc_tab_va = _p3_64(cl.CA_PEER_IPC_TAB)
            handles_va = _p3_64(cl.CA_SDMA_HANDLES)
            err_va = _p3_64(cl.CA_ERR)
            disp_send_inv_va = (
                _p3_64(cl.CA_DISP_SEND_INV)
                if fx.const_expr(not comb_cfg.dense_combine)
                else None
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
                cfg=comb_cfg,
                comb_slot0_off=comb_slot0_off,
                comb_slot_bytes=comb_slot_bytes,
                ag_slot0_off=ag_slot0_off,
                ag_slot_bytes=ag_slot_bytes,
                valid_rows_per_rank_i32=valid_rows_per_rank_i32,
                disp_send_inv_va=disp_send_inv_va,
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
                max_cu_ag_bytes = cl.CU_PUSH_MAX_PHASE_BYTES // (comb_cfg.world - 1)
                use_cu_ag = (
                    (scale_row_bytes == 0) and (comb_cfg.epi_mode != "add_rmsnorm")
                ) and (owner_out_bytes <= fx.Int32(max_cu_ag_bytes))

                isa.wait_vmcnt_barrier(0)
                if use_cu_ag:
                    if tid == fx.Int32(0):
                        ag_rdy_va = ctrl_slot_va + fx.Int64(cl.CTRL_UNPACK_DONE * 4)
                        isa.agent_atomic_add_i32(ag_rdy_va, fx.Int32(1))
                        while isa.agent_ld_u32(ag_rdy_va) < grid_x:
                            rocdl.s_sleep(1)
                    isa.s_barrier()
                    # Direct CU AUX_SYS push to peers' ag_inbox (bypasses SDMA ring overhead)
                    if owner_out_bytes > fx.Int32(0):
                        src_rsrc = isa.buf_rsrc(ag_self_va, owner_out_bytes)
                        stride_cu = grid_x * fx.Int32(cl.BLOCK_THREADS * 16)
                        base_cu = (wg_x * fx.Int32(cl.BLOCK_THREADS) + tid) * fx.Int32(
                            16
                        )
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
                                        peer_ipc_tab_va + fx.Int64(p_i32) * fx.Int64(8)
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
                            while isa.agent_ld_u32(
                                ctrl_slot_va + fx.Int64(cl.CTRL_M_LOCAL * 4)
                            ) == fx.Int32(0):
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
                                        peer_ipc_tab_va + fx.Int64(p_i32) * fx.Int64(8)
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
                                                    * fx.Int64(comb_cfg.model_dim * 2)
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
                                ctrl_slot_va + fx.Int64(cl.CTRL_M_LOCAL * 4),
                                fx.Int32(1),
                            )
                        else:
                            while isa.agent_ld_u32(
                                ctrl_slot_va + fx.Int64(cl.CTRL_M_LOCAL * 4)
                            ) == fx.Int32(0):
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
                base_off_b = (wg_x * fx.Int32(cl.BLOCK_THREADS) + tid) * fx.Int32(16)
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
                                p_res_bytes = valid_p * fx.Int32(comb_cfg.model_dim * 2)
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
                                src_res_rsrc = isa.buf_rsrc(src_res_va, p_res_bytes)
                                dst_res_rsrc = isa.buf_rsrc(dst_res_va, p_res_bytes)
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
        call_args_va: fx.Int64,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _smallt_kernel(call_args_va).launch(
            grid=(cl.NUM_CUS, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream
        )

    return isa.fast_launcher(_launch)


def get_compiled_pipeline(key: PipelineKey) -> dict:
    """Compile and cache all kernels for a PipelineKey."""
    cached = _PIPELINE_CACHE.get(key)
    if cached is not None:
        return cached

    world = key.tp_size * key.ep_size
    e_loc = key.num_experts_total // key.ep_size
    p_elem_bytes = 1 if key.p_dtype == "fp8" else 2
    h_row_bytes = (
        key.inter_dim_loc if key.h_dtype == "fp8" else (key.inter_dim_loc // 2)
    )

    experts_per_disp_group = (e_loc + key.g_exp - 1) // key.g_exp
    # Keep Schedule S (2-stage LDS-H) where it wins (fp4 or I_loc <= 320); route fp8 I_loc > 320
    # through Schedule W (3-stage 3w2x GEMM1 + W2-stationary Mode C1 + windowed AG)
    use_small_t_grandpipe = (
        (not key.direct_p2p_combine)
        and key.small_t_fused
        and key.small_t_fused_lds_h
        and (key.a_dtype == "fp4" or key.inter_dim_loc <= 320)
    )
    use_grandpipe = not use_small_t_grandpipe
    use_hrdy_stream = use_grandpipe

    if key.direct_p2p_combine:
        bd_win, n_win, win_widths = key.model_dim, 1, (key.model_dim,)
    else:
        bd_win, n_win, win_widths = cl.select_bd_windows(
            key.model_dim,
            1024 if use_small_t_grandpipe else key.t_bucket,
            small_t_fused=use_small_t_grandpipe,
            inter_dim_loc=key.inter_dim_loc,
            ep_size=key.ep_size,
            tp_size=key.tp_size,
            topk=key.topk,
            p_elem_bytes=p_elem_bytes,
            i_loc_bytes_per_row=h_row_bytes,
        )

    use_bm64 = key.use_bm64 and (not use_small_t_grandpipe)
    is_a8w8_g1 = (key.a_dtype == "fp8") and (key.w1_dtype == "fp8")
    e_loc = max(1, key.num_experts_total // max(1, key.ep_size))
    m_loc_est = (key.t_bucket * key.topk) // max(1, key.ep_size)
    est_m_tiles_128 = e_loc * max(1, (m_loc_est + e_loc * 128 - 1) // (e_loc * 128))
    n_slices_192 = (key.inter_dim_loc + 191) // 192
    use_g1_192 = (
        is_a8w8_g1
        and (key.inter_dim_loc > 384)
        and (est_m_tiles_128 * n_slices_192 >= 8 * cl.NUM_CUS)
    )
    sm_mode = key.small_m_mode if (not use_small_t_grandpipe) else "off"
    if sm_mode == "bm64_wn":
        base_tile_mode = "l2_sweep"
    elif sm_mode == "bm64_nt_wn":
        base_tile_mode = "l2_sweep_nt"
    elif sm_mode == "bm64_256_nt_wn":
        base_tile_mode = "l2_sweep_256_nt"
    elif sm_mode == "bm128_nt":
        base_tile_mode = "m2_nt1_nt"
    elif sm_mode == "bm32_nt_g2bm64w":
        base_tile_mode = "small_m_nt"
    elif sm_mode == "bm32_256_nt_g2bm64w":
        base_tile_mode = "small_m_256_nt"
    elif sm_mode == "bm64_256_wn":
        base_tile_mode = "l2_sweep_256"
    elif sm_mode == "bm64_128_wn":
        base_tile_mode = "l2_sweep_128"
    elif sm_mode in ("bm32", "bm32_wn"):
        base_tile_mode = "small_m"
    elif sm_mode in ("bm32_256", "bm32_256_wn"):
        base_tile_mode = "small_m_256"
    elif sm_mode in ("bm32_128", "bm32_128_wn"):
        base_tile_mode = "small_m_128"
    else:
        base_tile_mode = (
            "small_m"
            if use_small_t_grandpipe
            else ("l2_sweep" if use_bm64 else ("m2_nt1_192" if use_g1_192 else "auto"))
        )
    probe_g1_cfg = g1.Gemm1Config(
        model_dim=key.model_dim,
        inter_dim_loc=key.inter_dim_loc,
        num_experts_loc=e_loc,
        a_dtype=key.a_dtype,
        w1_dtype=key.w1_dtype,
        h_dtype=key.h_dtype,
        act=key.act,
        tile_mode=base_tile_mode,
        keep_h_in_lds=use_small_t_grandpipe,
        world=world,
        is_guinterleave=key.is_guinterleave,
    )
    tp1 = g1.resolve_tile_params(probe_g1_cfg)
    bm_gemm1 = tp1["bm_total"]
    bn_i_g1 = tp1["bn_i"]
    n_slices_g1 = (key.inter_dim_loc + bn_i_g1 - 1) // bn_i_g1
    is_sm_bm32_g1 = sm_mode in (
        "bm32",
        "bm32_256",
        "bm32_128",
        "bm32_wn",
        "bm32_256_wn",
        "bm32_128_wn",
        "bm32_nt_g2bm64w",
        "bm32_256_nt_g2bm64w",
    )
    is_sm_bm32_g2 = sm_mode in (
        "bm32",
        "bm32_256",
        "bm32_128",
        "bm32_wn",
        "bm32_256_wn",
        "bm32_128_wn",
    )
    is_sm_bm64 = sm_mode in (
        "bm64_wn",
        "bm64_nt_wn",
        "bm64_256_nt_wn",
        "bm64_256_wn",
        "bm64_128_wn",
        "bm32_nt_g2bm64w",
        "bm32_256_nt_g2bm64w",
    )
    block_m_sort = 32 if (use_small_t_grandpipe or is_sm_bm32_g1) else 64
    gemm2_bm = (
        32
        if (use_small_t_grandpipe or is_sm_bm32_g2)
        else (
            64
            if (use_bm64 or is_sm_bm64)
            else (128 if key.inter_dim_loc >= 640 else 64)
        )
    )
    # dp2p GEMM2 with <=64 rows per local expert: BM64/BM32 tiles where each 4-wave half computes
    # its own 256-col subtile (two subtiles per pass) instead of splitting BM128 rows, so the
    # mostly-empty upper half stops costing MFMA work.
    want_sm_wn = sm_mode in (
        "bm64_wn",
        "bm64_nt_wn",
        "bm64_256_nt_wn",
        "bm64_256_wn",
        "bm64_128_wn",
        "bm32_wn",
        "bm32_256_wn",
        "bm32_128_wn",
        "bm32_nt_g2bm64w",
        "bm32_256_nt_g2bm64w",
    )
    want_w2_nt = sm_mode in (
        "bm64_nt_wn",
        "bm64_256_nt_wn",
        "bm128_nt",
        "bm32_nt_g2bm64w",
        "bm32_256_nt_g2bm64w",
    )
    g2_wide_n = (
        key.direct_p2p_combine
        and (key.ep_size == 4 or want_sm_wn)
        and (not use_small_t_grandpipe)
        and key.h_dtype == "fp4"
        and key.w2_dtype == "fp4"
        and n_win == 1
        and bd_win % 512 == 0
        and (want_sm_wn or m_loc_est <= e_loc * 64)
    )
    if g2_wide_n and (not is_sm_bm32_g2):
        gemm2_bm = 64

    use_disp_inbox = (
        (use_grandpipe or use_small_t_grandpipe) and (world > 1) and key.input_sp
    )
    disp_group_sync = (
        key.disp_group_sync
        and (key.g_exp > 1)
        and (not key.dense_mode)
        and use_disp_inbox
        and use_grandpipe
    )
    # Tile-major GEMM1 lets streamed GEMM2 start on whole M-tiles early; with several M-tiles
    # per expert, slice-major keeps the expert's W1 slice L2-resident across them instead.
    # use_bm64 already bounds routed rows per expert to one BM64 tile, which the T-bucket
    # estimate overstates (A8W8 EP4 T2048: -2.5%).
    g1_tile_major = (
        use_hrdy_stream
        and (key.ep_size > 1)
        and (m_loc_est <= e_loc * bm_gemm1 or use_bm64)
    )
    # dp2p GEMM2 per-item overhead (claim, m-group load, remote-store drain) in W2-stream
    # bytes, fitted on EP4 D4608 sweeps: ~104 KiB per item + ~1.6 KB per routed tile row.
    g2_ovh_base_q12 = 0
    g2_ovh_tok_q12 = 0
    if key.direct_p2p_combine:
        g2_sub_w2_bytes = (
            256 * key.inter_dim_loc * (1 if key.w2_dtype == "fp8" else 0.5)
        )
        g2_ovh_base_q12 = round(4096 * 106496 / g2_sub_w2_bytes)
        g2_ovh_tok_q12 = round(
            4096 * 1600 * key.topk / max(1, key.ep_size) / g2_sub_w2_bytes
        )
    if world > 1 and key.input_sp:
        g1_x_aux = isa.AUX_SC0 if use_disp_inbox else isa.AUX_SC1
        # XS rows (D/32 bytes, e.g. 144 B for D=4608) can straddle 128 B cachelines
        # across adjacent dispatch groups; bypassing XCD L2 via AUX_SYS eliminates
        # cross-group boundary line staleness while keeping XS in MALL.
        g1_xs_aux = (
            isa.AUX_SYS
            if (use_disp_inbox and disp_group_sync)
            else (isa.AUX_SC0 if use_disp_inbox else isa.AUX_SC1)
        )
    else:
        g1_x_aux = None
        g1_xs_aux = isa.AUX_NONE

    gemm1_cfg = g1.Gemm1Config(
        model_dim=key.model_dim,
        inter_dim_loc=key.inter_dim_loc,
        num_experts_loc=e_loc,
        a_dtype=key.a_dtype,
        w1_dtype=key.w1_dtype,
        h_dtype=key.h_dtype,
        act=key.act,
        tile_mode=base_tile_mode,
        keep_h_in_lds=use_small_t_grandpipe,
        disp_group_sync=disp_group_sync,
        g_exp=key.g_exp,
        experts_per_disp_group=experts_per_disp_group,
        world=world,
        x_aux=g1_x_aux,
        xs_aux=g1_xs_aux,
        publish_hrdy_epoch=use_hrdy_stream,
        block_m_sort=block_m_sort,
        is_guinterleave=key.is_guinterleave,
        situ_b4=key.situ_b4,
        pair_amax=key.pair_amax,
        tile_major=g1_tile_major,
    )

    gemm2_cfg = g2.Gemm2Config(
        model_dim=key.model_dim,
        inter_dim_loc=key.inter_dim_loc,
        num_experts_loc=e_loc,
        topk=key.topk,
        bd_win=bd_win,
        h_dtype=key.h_dtype,
        w2_dtype=key.w2_dtype,
        p_dtype=key.p_dtype,
        mode=(
            "long_k_pingpong"
            if (use_small_t_grandpipe or key.direct_p2p_combine)
            else "auto"
        ),
        bm_total=gemm2_bm,
        compact_partials=(key.ep_size > 1) and (not key.direct_p2p_combine),
        p_streaming_nt=(
            use_grandpipe
            or use_small_t_grandpipe
            or (n_win >= 3)
            or (world > 1 and not key.small_t_fused)
            or (key.ep_size <= 2 and not key.small_t_fused)
            or (key.small_t_fused_lds_h and world > 1)
        ),
        poll_hrdy_w0=use_hrdy_stream,
        hrdy_n_slices=n_slices_g1,
        block_m_sort=block_m_sort,
        wait_g1_done_before_w1=(use_hrdy_stream and n_win >= 2),
        n_prod_g1=cl.NUM_CUS,
        direct_p2p_combine=key.direct_p2p_combine,
        direct_p2p_no_orig=(key.direct_p2p_combine and (not key.input_sp)),
        world=world,
        item_ovh_base_q12=g2_ovh_base_q12,
        item_ovh_tok_q12=g2_ovh_tok_q12,
        wide_n=g2_wide_n,
        w2_nt=want_w2_nt,
    )

    prenorm_win_int4_ag = (
        (not key.direct_p2p_combine)
        and use_grandpipe
        and (world > 1)
        and key.dense_combine
        and (not key.output_sp)
        and (key.wire_format in ("int4", "mxfp8"))
        and (key.out_dtype == "bf16")
        and (not (world == 2 and key.tp2_relays > 0))
        and (n_win >= 2)
        and ((not key.input_sp) or (key.epi_mode != "add_rmsnorm"))
    )
    ag_wire_format = "mxfp8" if key.wire_format == "mxfp8" else "int4"

    eff_compress_ag_int4 = False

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
        compress_ag_int4=eff_compress_ag_int4,
        p_streaming_nt=gemm2_cfg.p_streaming_nt,
        windows=win_widths,
        ag_wire_format=ag_wire_format,
        direct_p2p_combine=key.direct_p2p_combine,
        num_experts_total=key.num_experts_total,
    )

    if key.direct_p2p_combine:
        k_g2 = cl.CUS_PER_XCD
    elif key.ep_size in (4, 8) and key.tp_size == 1 and key.model_dim == 4608:
        k_g2 = 20
    elif key.ep_size >= 4 or key.ep_size == 2:
        k_g2 = 24
    elif key.topk >= 12:
        k_g2 = 22
    else:
        k_g2 = 20 if key.t_bucket >= 8192 else 22
    kg2_ov = os.environ.get("GRAND_MOE_KG2_OVERRIDE", "").strip()
    if kg2_ov:
        k_g2 = int(kg2_ov)

    band_pipelined_ag = False
    sp_progressive_p3 = (
        key.sp_pipe_red
        and (not key.direct_p2p_combine)
        and (not prenorm_win_int4_ag)
        and (not key.small_t_fused)
        and (world > 1)
        and (not comb_cfg.dense_combine)
        and comb_cfg.output_sp
        and (key.epi_mode == "raw_bf16")
        and (key.out_dtype == "bf16")
        and (not comb_cfg.compress_ag_int4)
        and (not (world == 2 and key.tp2_relays > 0))
        and (n_win >= 2)
    )
    pipelined_owner_reduce = (
        (not key.direct_p2p_combine)
        and (not prenorm_win_int4_ag)
        and (k_g2 < cl.CUS_PER_XCD)
        and (
            band_pipelined_ag
            or (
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
        )
    )

    c1_chunk_tiles = (
        4
        if (not use_small_t_grandpipe)
        and (g2.resolve_gemm2_mode(gemm2_cfg) == "short_k_w2_stat")
        else 0
    )
    bundle = {
        "bd_win": bd_win,
        "n_win": n_win,
        "win_widths": win_widths,
        "bm_gemm1": bm_gemm1,
        "gemm2_bm": gemm2_bm,
        "c1_chunk_tiles": c1_chunk_tiles,
        "block_m_sort": block_m_sort,
        "experts_per_disp_group": experts_per_disp_group,
        "gemm1_cfg": gemm1_cfg,
        "gemm2_cfg": gemm2_cfg,
        "comb_cfg": comb_cfg,
        "build_tile_meta": _compile_build_tile_meta_kernel(
            e_loc,
            block_m_sort,
            bm_gemm1,
            gemm2_bm,
            c1_chunk_tiles=c1_chunk_tiles,
            g_exp=key.g_exp if disp_group_sync else 1,
            experts_per_disp_group=experts_per_disp_group,
        ),
        "pipelined_owner_reduce": pipelined_owner_reduce,
        "band_pipelined_ag": band_pipelined_ag,
        "prenorm_win_int4_ag": prenorm_win_int4_ag,
        "use_disp_inbox": use_disp_inbox,
    }

    if key.ep_size > 1:
        bundle["compact_ep_route"] = _compile_compact_ep_route_kernels(key.topk)
        if (
            (not key.input_sp)
            and key.direct_p2p_combine
            and (e_loc <= 64)
            and (c1_chunk_tiles == 0)
            and (key.model_dim % 128 == 0)
            and (key.a_dtype in ("fp4", "fp8"))
        ):
            bundle["nonsp_fused_preamble"] = _compile_nonsp_fused_preamble_kernel(
                e_loc=e_loc,
                model_dim=key.model_dim,
                a_dtype=key.a_dtype,
                topk=key.topk,
                block_m_sort=block_m_sort,
                bm_gemm1=bm_gemm1,
                gemm2_bm=gemm2_bm,
            )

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
            use_disp_inbox=use_disp_inbox,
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
            use_disp_inbox=use_disp_inbox,
            ag_wire_format=ag_wire_format,
            trace_phases=key.trace_phases,
            sp_pipe_red=key.sp_pipe_red,
            sp_progressive_p3=sp_progressive_p3,
            nonsp_ag_mode=key.nonsp_ag_mode,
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
            bundle["ep_pack"] = _compile_sparse_ep_pack_kernel(
                world, key.g_exp, key.topk, experts_per_disp_group, key.tp_size, e_loc
            )
            bundle["ep_quant_pack"] = _compile_ep_quant_pack_kernel(
                world, key.model_dim, key.a_dtype, key.topk
            )
            bundle["ep_cnt_exch"] = _compile_ep_count_exchange_kernel(world, key.g_exp)
            bundle["ep_send_sdma"] = _compile_ep_send_sdma_kernel(
                world, key.g_exp, key.disp_slot0_off, key.disp_slot_bytes
            )
            bundle["ep_send_merged"] = _compile_ep_send_merged_kernel(
                world,
                key.g_exp,
                key.disp_slot0_off,
                key.disp_slot_bytes,
                wait_prev_epoch=key.output_sp,
                direct_p2p_combine=key.direct_p2p_combine,
                self_wgs=128 if world == 4 else 0,
            )
            if key.par_prologue:
                if key.g_exp == 1:
                    bundle["ep_pack_plan_par"] = (
                        _compile_sparse_ep_pack_plan_par_kernel(
                            world, key.topk, key.tp_size, e_loc
                        )
                    )
                    bundle["ep_qp_meta_small"] = _compile_ep_quant_pack_meta_kernel(
                        world,
                        key.model_dim,
                        key.a_dtype,
                        key.topk,
                        key.disp_slot0_off,
                        key.disp_slot_bytes,
                        wait_prev_epoch=key.output_sp,
                        direct_p2p_combine=key.direct_p2p_combine,
                        inline_sdma=True,
                        g_exp=1,
                    )
                    bundle["ep_qp_meta_large"] = _compile_ep_quant_pack_meta_kernel(
                        world,
                        key.model_dim,
                        key.a_dtype,
                        key.topk,
                        key.disp_slot0_off,
                        key.disp_slot_bytes,
                        wait_prev_epoch=key.output_sp,
                        direct_p2p_combine=key.direct_p2p_combine,
                        inline_sdma=False,
                        g_exp=1,
                    )
                else:
                    bundle["ep_qp_g0"] = _compile_ep_qp_g0_kernel(
                        world, key.model_dim, key.a_dtype
                    )
                    bundle["ep_qp_meta_g"] = _compile_ep_quant_pack_meta_kernel(
                        world,
                        key.model_dim,
                        key.a_dtype,
                        key.topk,
                        key.disp_slot0_off,
                        key.disp_slot_bytes,
                        wait_prev_epoch=key.output_sp,
                        direct_p2p_combine=key.direct_p2p_combine,
                        inline_sdma=False,
                        g_exp=key.g_exp,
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
    """Compile zero-alloc sparse EP dispatch packer: plan + copy (grid=256)."""
    wgs_per_peer = 32
    plan_block_g = 256

    if g_exp == 1:
        lds_bytes_g1 = 64

        @fx.struct
        class SharedEpPackG1:
            __annotations__ = {"arena": fx.Array[fx.Int8, lds_bytes_g1, 16]}

        @flyc.kernel(
            name=f"gm_ep_pack_plan_w{world}_g1_k{topk}_e{e_loc}",
            known_block_size=[cl.BLOCK_THREADS, 1, 1],
        )
        def _plan_kernel_g1(
            topk_ids_va: fx.Int64,
            send_grp_cnts_va: fx.Int64,
            disp_send_cnts_va: fx.Int64,
            disp_send_idx_va: fx.Int64,
            disp_send_inv_va: fx.Int64,
            pack_src_row_va: fx.Int64,
            pack_dst_slot_va: fx.Int64,
            ro_send_va: fx.Int64,
            valid_rows_i32: fx.Int32,
            l_rows_i32: fx.Int32,
        ):
            lds = fx.SharedAllocator().allocate(SharedEpPackG1).peek()
            lds_base = fx.Int32(fx.ptrtoint(lds.arena.ptr))
            tid = fx.Int32(gpu.thread_id("x"))
            wave = tid >> fx.Int32(6)
            lane = tid & fx.Int32(63)
            p = fx.Int32(gpu.block_id("x"))
            dst_ep = p // fx.Int32(tp_size)

            running_hit = fx.Int32(0)
            base_r = fx.Int32(0)
            iter_idx = fx.Int32(0)
            while base_r < valid_rows_i32:
                r_c = base_r + tid
                in_r = r_c < valid_rows_i32
                is_hit = fx.Int32(0)
                if in_r:
                    for k in fx.range_constexpr(topk):
                        eid = isa.agent_ld_u32(
                            topk_ids_va
                            + (fx.Int64(r_c) * fx.Int64(topk) + fx.Int64(k))
                            * fx.Int64(4)
                        )
                        if eid >= fx.Int32(0):  # noqa: SIM102
                            if (eid // fx.Int32(e_loc)) == dst_ep:
                                is_hit = fx.Int32(1)
                hit_b = is_hit != fx.Int32(0)
                mask = fx.Int64(rocdl.ballot(fx.Int64.ir_type, hit_b.ir_value()))
                mask_lo = fx.Int32(mask & fx.Int64(0xFFFFFFFF))
                mask_hi = fx.Int32(mask >> fx.Int64(32))
                wave_tot = isa.ctpop_i32(mask_lo) + isa.ctpop_i32(mask_hi)
                lo_mask = (lane < fx.Int32(32)).select(
                    (fx.Int32(1) << lane) - fx.Int32(1), fx.Int32(-1)
                )
                hi_mask = (lane >= fx.Int32(32)).select(
                    (fx.Int32(1) << (lane - fx.Int32(32))) - fx.Int32(1), fx.Int32(0)
                )
                excl_in_wave = isa.ctpop_i32(mask_lo & lo_mask) + isa.ctpop_i32(
                    mask_hi & hi_mask
                )
                buf_off = (iter_idx & fx.Int32(1)) * fx.Int32(32)
                if lane == fx.Int32(0):
                    ce._lds_store_i32(lds_base + buf_off + wave * fx.Int32(4), wave_tot)
                isa.s_barrier()
                w_off = fx.Int32(0)
                chunk_tot = fx.Int32(0)
                for w_i in fx.range_constexpr(8):
                    wt = ce._lds_load_i32(lds_base + buf_off + fx.Int32(w_i * 4))
                    w_off = w_off + (fx.Int32(w_i) < wave).select(wt, fx.Int32(0))
                    chunk_tot = chunk_tot + wt
                hit_pos = running_hit + w_off + excl_in_wave
                if hit_b:
                    isa.agent_st_u32(
                        disp_send_idx_va
                        + (fx.Int64(p) * fx.Int64(l_rows_i32) + fx.Int64(hit_pos))
                        * fx.Int64(4),
                        r_c,
                    )
                    isa.agent_st_u32(
                        pack_src_row_va
                        + (fx.Int64(p) * fx.Int64(l_rows_i32) + fx.Int64(hit_pos))
                        * fx.Int64(4),
                        r_c,
                    )
                    isa.agent_st_u32(
                        ro_send_va
                        + (fx.Int64(p) * fx.Int64(l_rows_i32) + fx.Int64(hit_pos))
                        * fx.Int64(4),
                        hit_pos,
                    )
                if in_r:
                    inv_val = hit_b.select(hit_pos, fx.Int32(-1))
                    isa.agent_st_u32(
                        disp_send_inv_va
                        + (fx.Int64(r_c) * fx.Int64(world) + fx.Int64(p)) * fx.Int64(4),
                        inv_val,
                    )
                    if pack_dst_slot_va != fx.Int64(0):
                        isa.agent_st_u32(
                            pack_dst_slot_va
                            + (fx.Int64(r_c) * fx.Int64(world) + fx.Int64(p))
                            * fx.Int64(4),
                            inv_val,
                        )
                running_hit = running_hit + chunk_tot
                base_r = base_r + fx.Int32(cl.BLOCK_THREADS)
                iter_idx = iter_idx + fx.Int32(1)
            if tid == fx.Int32(0):
                isa.agent_st_u32(
                    send_grp_cnts_va + fx.Int64(p) * fx.Int64(16) * fx.Int64(4),
                    running_hit,
                )
                isa.agent_st_u32(
                    disp_send_cnts_va + fx.Int64(p) * fx.Int64(4), running_hit
                )
            elif tid < fx.Int32(16):
                isa.agent_st_u32(
                    send_grp_cnts_va
                    + (fx.Int64(p) * fx.Int64(16) + fx.Int64(tid)) * fx.Int64(4),
                    fx.Int32(0),
                )
            isa.wait_vmcnt(0)

    else:
        hist_lds_bytes = ((g_exp * 16 + 15) // 16) * 16
        off_wghist = 0
        off_mybase = g_exp * wgs_per_peer * 4
        off_wavecnt = ((off_mybase + 2 * g_exp * 4 + 15) // 16) * 16
        scat_lds_bytes = ((off_wavecnt + 2 * g_exp * 16 + 15) // 16) * 16

        @fx.struct
        class SharedEpHist:
            __annotations__ = {"arena": fx.Array[fx.Int8, hist_lds_bytes, 16]}

        @fx.struct
        class SharedEpScat:
            __annotations__ = {"arena": fx.Array[fx.Int8, scat_lds_bytes, 16]}

        @flyc.kernel(
            name=f"gm_ep_pack_hist_w{world}_g{g_exp}_k{topk}_e{e_loc}",
            known_block_size=[plan_block_g, 1, 1],
        )
        def _plan_hist_kernel(
            topk_ids_va: fx.Int64,
            first_grp_va: fx.Int64,
            wg_hist_va: fx.Int64,
            valid_rows_i32: fx.Int32,
            l_rows_i32: fx.Int32,
        ):
            lds = fx.SharedAllocator().allocate(SharedEpHist).peek()
            lds_base = fx.Int32(fx.ptrtoint(lds.arena.ptr))
            tid = fx.Int32(gpu.thread_id("x"))
            wave = tid >> fx.Int32(6)
            lane = tid & fx.Int32(63)
            wg_id = fx.Int32(gpu.block_id("x"))
            p = wg_id >> fx.Int32(5)
            sub_wg = wg_id & fx.Int32(31)
            dst_ep = p // fx.Int32(tp_size)
            eid_lo = dst_ep * fx.Int32(e_loc)

            if tid < fx.Int32(g_exp * 4):
                ce._lds_store_i32(lds_base + tid * fx.Int32(4), fx.Int32(0))
            isa.s_barrier()

            chunk = (valid_rows_i32 + fx.Int32(wgs_per_peer - 1)) >> fx.Int32(5)
            r_start = sub_wg * chunk
            r_end_raw = r_start + chunk
            r_end = (r_end_raw < valid_rows_i32).select(r_end_raw, valid_rows_i32)

            if fx.const_expr(topk % 4 == 0):
                topk_rsrc = isa.buf_rsrc(
                    topk_ids_va, fx.Int64(valid_rows_i32) * fx.Int64(topk * 4)
                )

            base_r = r_start
            while base_r < r_end:
                r_c = base_r + tid
                in_r = r_c < r_end
                fg = fx.Int32(g_exp)
                if in_r:
                    if fx.const_expr(topk % 4 == 0):
                        row_boff = r_c * fx.Int32(topk * 4)
                        for q in fx.range_constexpr(topk // 4):
                            v4 = isa.buf_load_v4i32(
                                topk_rsrc, row_boff + fx.Int32(q * 16), 0
                            )
                            for j in fx.range_constexpr(4):
                                eid = fx.Int32(v4[j])
                                rel = eid - eid_lo
                                if fx.Uint32(rel) < fx.Uint32(e_loc):
                                    grp = fx.Int32(
                                        fx.Uint32(rel)
                                        // fx.Uint32(experts_per_disp_group)
                                    )
                                    fg = (grp < fg).select(grp, fg)
                    else:
                        for k in fx.range_constexpr(topk):
                            eid = isa.agent_ld_u32(
                                topk_ids_va
                                + (fx.Int64(r_c) * fx.Int64(topk) + fx.Int64(k))
                                * fx.Int64(4)
                            )
                            rel = eid - eid_lo
                            if fx.Uint32(rel) < fx.Uint32(e_loc):
                                grp = fx.Int32(
                                    fx.Uint32(rel) // fx.Uint32(experts_per_disp_group)
                                )
                                fg = (grp < fg).select(grp, fg)
                    isa.agent_st_u32(
                        first_grp_va
                        + (fx.Int64(p) * fx.Int64(l_rows_i32) + fx.Int64(r_c))
                        * fx.Int64(4),
                        fg,
                    )
                for g in fx.range_constexpr(g_exp):
                    hit_g = in_r & (fg == fx.Int32(g))
                    mask = fx.Int64(rocdl.ballot(fx.Int64.ir_type, hit_g.ir_value()))
                    wave_tot = isa.ctpop_i32(
                        fx.Int32(mask & fx.Int64(0xFFFFFFFF))
                    ) + isa.ctpop_i32(fx.Int32(mask >> fx.Int64(32)))
                    if lane == fx.Int32(0):
                        slot_off = lds_base + fx.Int32(g * 16) + wave * fx.Int32(4)
                        prev_w = ce._lds_load_i32(slot_off)
                        ce._lds_store_i32(slot_off, prev_w + wave_tot)
                base_r = base_r + fx.Int32(plan_block_g)

            isa.s_barrier()
            if tid < fx.Int32(g_exp):
                s_g = fx.Int32(0)
                for w_i in fx.range_constexpr(4):
                    s_g = s_g + ce._lds_load_i32(
                        lds_base + tid * fx.Int32(16) + fx.Int32(w_i * 4)
                    )
                isa.agent_st_u32(
                    wg_hist_va
                    + (
                        (fx.Int64(p) * fx.Int64(16) + fx.Int64(tid)) * fx.Int64(32)
                        + fx.Int64(sub_wg)
                    )
                    * fx.Int64(4),
                    s_g,
                )
            isa.wait_vmcnt(0)

        @flyc.kernel(
            name=f"gm_ep_pack_scat_w{world}_g{g_exp}_k{topk}_e{e_loc}",
            known_block_size=[plan_block_g, 1, 1],
        )
        def _plan_scatter_kernel(
            first_grp_va: fx.Int64,
            wg_hist_va: fx.Int64,
            send_grp_cnts_va: fx.Int64,
            disp_send_cnts_va: fx.Int64,
            disp_send_idx_va: fx.Int64,
            disp_send_inv_va: fx.Int64,
            pack_src_row_va: fx.Int64,
            pack_dst_slot_va: fx.Int64,
            ro_send_va: fx.Int64,
            valid_rows_i32: fx.Int32,
            l_rows_i32: fx.Int32,
        ):
            lds = fx.SharedAllocator().allocate(SharedEpScat).peek()
            lds_base = fx.Int32(fx.ptrtoint(lds.arena.ptr))
            tid = fx.Int32(gpu.thread_id("x"))
            wave = tid >> fx.Int32(6)
            lane = tid & fx.Int32(63)
            wg_id = fx.Int32(gpu.block_id("x"))
            p = wg_id >> fx.Int32(5)
            sub_wg = wg_id & fx.Int32(31)

            # 1. Load all 32 per-WG histograms for peer p into LDS
            idx_h = tid
            while idx_h < fx.Int32(g_exp * wgs_per_peer):
                g_l = idx_h >> fx.Int32(5)
                sw_l = idx_h & fx.Int32(31)
                hv = isa.agent_ld_u32(
                    wg_hist_va
                    + (
                        (fx.Int64(p) * fx.Int64(16) + fx.Int64(g_l)) * fx.Int64(32)
                        + fx.Int64(sw_l)
                    )
                    * fx.Int64(4)
                )
                ce._lds_store_i32(
                    lds_base + fx.Int32(off_wghist) + idx_h * fx.Int32(4), hv
                )
                idx_h = idx_h + fx.Int32(plan_block_g)
            isa.s_barrier()

            # 2. Wave 0: 32-lane DPP scan per group -> mybase[0][g] + send_grp_cnts & disp_send_cnts
            if wave == fx.Int32(0):
                acc = fx.Int32(0)
                for g in fx.range_constexpr(g_exp):
                    v_h = (
                        ce._lds_load_i32(
                            lds_base
                            + fx.Int32(off_wghist + g * wgs_per_peer * 4)
                            + lane * fx.Int32(4)
                        )
                        if lane < fx.Int32(wgs_per_peer)
                        else fx.Int32(0)
                    )
                    incl_h = _wave_incl_scan_i32(v_h)
                    tot_g = fx.Int32(rocdl.readlane(T.i32, incl_h.ir_value(), 31))
                    if lane == sub_wg:
                        ce._lds_store_i32(
                            lds_base + fx.Int32(off_mybase + g * 4),
                            acc + (incl_h - v_h),
                        )
                    if (sub_wg == fx.Int32(0)) & (lane == fx.Int32(0)):
                        isa.agent_st_u32(
                            send_grp_cnts_va
                            + (fx.Int64(p) * fx.Int64(16) + fx.Int64(g)) * fx.Int64(4),
                            tot_g,
                        )
                    acc = acc + tot_g
                if (sub_wg == fx.Int32(0)) & (lane == fx.Int32(0)):
                    isa.agent_st_u32(disp_send_cnts_va + fx.Int64(p) * fx.Int64(4), acc)
                    for g in fx.range_constexpr(g_exp, 16):
                        isa.agent_st_u32(
                            send_grp_cnts_va
                            + (fx.Int64(p) * fx.Int64(16) + fx.Int64(g)) * fx.Int64(4),
                            fx.Int32(0),
                        )
            isa.s_barrier()

            # 3. Deterministic group-ordered scatter using uniform dst_slot everywhere
            lo_mask = (lane < fx.Int32(32)).select(
                (fx.Int32(1) << lane) - fx.Int32(1), fx.Int32(-1)
            )
            hi_mask = (lane >= fx.Int32(32)).select(
                (fx.Int32(1) << (lane - fx.Int32(32))) - fx.Int32(1), fx.Int32(0)
            )
            chunk = (valid_rows_i32 + fx.Int32(wgs_per_peer - 1)) >> fx.Int32(5)
            r_start = sub_wg * chunk
            r_end_raw = r_start + chunk
            r_end = (r_end_raw < valid_rows_i32).select(r_end_raw, valid_rows_i32)

            base_r = r_start
            iter_idx = fx.Int32(0)
            while base_r < r_end:
                r_c = base_r + tid
                in_r = r_c < r_end
                fg = (
                    isa.agent_ld_u32(
                        first_grp_va
                        + (fx.Int64(p) * fx.Int64(l_rows_i32) + fx.Int64(r_c))
                        * fx.Int64(4)
                    )
                    if in_r
                    else fx.Int32(g_exp)
                )
                parity = iter_idx & fx.Int32(1)
                next_parity = parity ^ fx.Int32(1)
                wc_off = fx.Int32(off_wavecnt) + parity * fx.Int32(g_exp * 16)
                mb_off = fx.Int32(off_mybase) + parity * fx.Int32(g_exp * 4)
                mb_next_off = fx.Int32(off_mybase) + next_parity * fx.Int32(g_exp * 4)

                my_excl = fx.Int32(0)
                for g in fx.range_constexpr(g_exp):
                    hit_g = in_r & (fg == fx.Int32(g))
                    mask = fx.Int64(rocdl.ballot(fx.Int64.ir_type, hit_g.ir_value()))
                    mask_lo = fx.Int32(mask & fx.Int64(0xFFFFFFFF))
                    mask_hi = fx.Int32(mask >> fx.Int64(32))
                    wave_tot = isa.ctpop_i32(mask_lo) + isa.ctpop_i32(mask_hi)
                    if lane == fx.Int32(0):
                        ce._lds_store_i32(
                            lds_base + wc_off + fx.Int32(g * 16) + wave * fx.Int32(4),
                            wave_tot,
                        )
                    if hit_g:
                        my_excl = isa.ctpop_i32(mask_lo & lo_mask) + isa.ctpop_i32(
                            mask_hi & hi_mask
                        )
                isa.s_barrier()

                dst_slot = fx.Int32(-1)
                for g in fx.range_constexpr(g_exp):
                    w_off_g = fx.Int32(0)
                    ctot_g = fx.Int32(0)
                    for w_i in fx.range_constexpr(4):
                        wt = ce._lds_load_i32(
                            lds_base + wc_off + fx.Int32((g * 4 + w_i) * 4)
                        )
                        w_off_g = w_off_g + (fx.Int32(w_i) < wave).select(
                            wt, fx.Int32(0)
                        )
                        ctot_g = ctot_g + wt
                    g_cur = ce._lds_load_i32(lds_base + mb_off + fx.Int32(g * 4))
                    if in_r & (fg == fx.Int32(g)):
                        dst_slot = g_cur + w_off_g + my_excl
                    if tid == fx.Int32(0):
                        ce._lds_store_i32(
                            lds_base + mb_next_off + fx.Int32(g * 4), g_cur + ctot_g
                        )

                if in_r:
                    if dst_slot >= fx.Int32(0):
                        p_dst_off = (
                            fx.Int64(p) * fx.Int64(l_rows_i32) + fx.Int64(dst_slot)
                        ) * fx.Int64(4)
                        isa.agent_st_u32(disp_send_idx_va + p_dst_off, r_c)
                        if pack_src_row_va != fx.Int64(0):
                            isa.agent_st_u32(pack_src_row_va + p_dst_off, r_c)
                        if ro_send_va != fx.Int64(0):
                            isa.agent_st_u32(ro_send_va + p_dst_off, dst_slot)
                    r_p_off = (
                        fx.Int64(r_c) * fx.Int64(world) + fx.Int64(p)
                    ) * fx.Int64(4)
                    isa.agent_st_u32(disp_send_inv_va + r_p_off, dst_slot)
                    if pack_dst_slot_va != fx.Int64(0):
                        isa.agent_st_u32(pack_dst_slot_va + r_p_off, dst_slot)
                base_r = base_r + fx.Int32(plan_block_g)
                iter_idx = iter_idx + fx.Int32(1)
            isa.wait_vmcnt(0)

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
        wg_hist_va: fx.Int64,
        send_grp_cnts_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        disp_send_idx_va: fx.Int64,
        disp_send_inv_va: fx.Int64,
        pack_src_row_va: fx.Int64,
        pack_dst_slot_va: fx.Int64,
        send_buf_va: fx.Int64,
        ro_send_va: fx.Int64,
        valid_rows_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        ids_b: fx.Int32,
        w_b: fx.Int32,
        plan_only_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        if fx.const_expr(g_exp == 1):
            _plan_kernel_g1(
                topk_ids_va,
                send_grp_cnts_va,
                disp_send_cnts_va,
                disp_send_idx_va,
                disp_send_inv_va,
                pack_src_row_va,
                pack_dst_slot_va,
                ro_send_va,
                valid_rows_i32,
                l_rows_i32,
            ).launch(grid=(world, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream)
        else:
            _plan_hist_kernel(
                topk_ids_va,
                first_grp_va,
                wg_hist_va,
                valid_rows_i32,
                l_rows_i32,
            ).launch(
                grid=(world * wgs_per_peer, 1, 1),
                block=(plan_block_g, 1, 1),
                stream=stream,
            )
            _plan_scatter_kernel(
                first_grp_va,
                wg_hist_va,
                send_grp_cnts_va,
                disp_send_cnts_va,
                disp_send_idx_va,
                disp_send_inv_va,
                pack_src_row_va,
                pack_dst_slot_va,
                ro_send_va,
                valid_rows_i32,
                l_rows_i32,
            ).launch(
                grid=(world * wgs_per_peer, 1, 1),
                block=(plan_block_g, 1, 1),
                stream=stream,
            )
        if plan_only_i32 == fx.Int32(0):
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


def _compile_ep_quant_pack_kernel(
    world: int,
    model_dim: int,
    a_dtype: str,
    topk: int,
):
    """Fused BF16->MX(fp4/fp8) quantizer + direct fan-out into per-peer SoA send_buf slots."""
    if a_dtype not in ("fp4", "fp8"):
        raise ValueError(f"Unsupported a_dtype={a_dtype!r}")
    if model_dim % 32 != 0:
        raise ValueError(f"model_dim must be multiple of 32, got {model_dim}")

    n_groups = model_dim // 32
    n_chunks = (n_groups + 63) // 64
    xq_b = model_dim // 2 if a_dtype == "fp4" else model_dim
    xs_b = n_groups
    ids_b = topk * 4
    w_b = topk * 4
    q_grp_bytes = 16 if a_dtype == "fp4" else 32
    kname = f"gm_ep_quant_pack_w{world}_D{model_dim}_{a_dtype}_k{topk}"

    @flyc.kernel(name=kname, known_block_size=[256, 1, 1])
    def _quant_pack_kernel(
        x_va: fx.Int64,
        topk_ids_va: fx.Int64,
        topk_w_va: fx.Int64,
        pack_dst_slot_va: fx.Int64,
        send_buf_va: fx.Int64,
        valid_rows_i32: fx.Int32,
        l_rows_i32: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wg = fx.Int32(gpu.block_id("x"))
        n_wgs = fx.Int32(gpu.grid_dim.x)
        wave = tid >> fx.Int32(6)
        lane = tid & fx.Int32(63)

        w_l_rows = fx.Int64(world) * fx.Int64(l_rows_i32)
        xs_base_off = w_l_rows * fx.Int64(xq_b)
        ids_base_off = xs_base_off + w_l_rows * fx.Int64(xs_b)
        w_base_off = ids_base_off + w_l_rows * fx.Int64(ids_b)

        x_rsrc = isa.buf_rsrc(x_va, 0x7FFFF000)
        send_xq_rsrc = isa.buf_rsrc(send_buf_va, 0x7FFFF000)
        xs_ptr_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Global, 1)

        row = wg * fx.Int32(4) + wave
        stride_rows = n_wgs * fx.Int32(4)
        while row < valid_rows_i32:
            dst_slots = []
            for p in fx.range_constexpr(world):
                dst_slots.append(
                    isa._uni_i32(
                        isa.agent_ld_u32(
                            pack_dst_slot_va
                            + (fx.Int64(row) * fx.Int64(world) + fx.Int64(p))
                            * fx.Int64(4)
                        )
                    )
                )

            if lane < fx.Int32(topk):
                id_v = isa.agent_ld_u32(
                    topk_ids_va
                    + (fx.Int64(row) * fx.Int64(topk) + fx.Int64(lane)) * fx.Int64(4)
                )
                w_v = isa.agent_ld_u32(
                    topk_w_va
                    + (fx.Int64(row) * fx.Int64(topk) + fx.Int64(lane)) * fx.Int64(4)
                )
                for p in fx.range_constexpr(world):
                    if dst_slots[p] >= fx.Int32(0):
                        p_off = fx.Int64(p) * fx.Int64(l_rows_i32) + fx.Int64(
                            dst_slots[p]
                        )
                        isa.agent_st_u32(
                            send_buf_va
                            + ids_base_off
                            + p_off * fx.Int64(ids_b)
                            + fx.Int64(lane) * fx.Int64(4),
                            id_v,
                        )
                        isa.agent_st_u32(
                            send_buf_va
                            + w_base_off
                            + p_off * fx.Int64(w_b)
                            + fx.Int64(lane) * fx.Int64(4),
                            w_v,
                        )

            z_v4 = fx.Vector.from_elements(
                [fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)], fx.Int32
            )
            loaded_chunks = []
            for c in fx.range_constexpr(n_chunks):
                g = fx.Int32(c * 64) + lane
                v0 = z_v4
                v1 = z_v4
                v2 = z_v4
                v3 = z_v4
                if g < fx.Int32(n_groups):
                    x_byte_off = (
                        row * fx.Int32(model_dim) + g * fx.Int32(32)
                    ) * fx.Int32(2)
                    v0 = isa.buf_load_v4i32(x_rsrc, x_byte_off, 0)
                    v1 = isa.buf_load_v4i32(x_rsrc, x_byte_off + fx.Int32(16), 0)
                    v2 = isa.buf_load_v4i32(x_rsrc, x_byte_off + fx.Int32(32), 0)
                    v3 = isa.buf_load_v4i32(x_rsrc, x_byte_off + fx.Int32(48), 0)
                loaded_chunks.append((g, v0, v1, v2, v3))
            isa.wait_vmcnt(0)

            for c in fx.range_constexpr(n_chunks):
                g, v0, v1, v2, v3 = loaded_chunks[c]
                if g < fx.Int32(n_groups):

                    vals: list[fx.Float32] = []
                    for vec in (v0, v1, v2, v3):
                        for k in fx.range_constexpr(4):
                            dw = fx.Int32(vec[k])
                            f_lo = (dw << fx.Int32(16)).bitcast(fx.Float32)
                            f_hi = (dw & fx.Int32(0xFFFF0000)).bitcast(fx.Float32)
                            vals.append(f_lo)
                            vals.append(f_hi)

                    amax = isa.v_max3_abs_f32(vals[0], vals[1], vals[2])
                    for idx in fx.range_constexpr(3, 30, 3):
                        m3 = isa.v_max3_abs_f32(vals[idx], vals[idx + 1], vals[idx + 2])
                        amax = amax.maximumf(m3)
                    amax = amax.maximumf(
                        isa.v_max3_abs_f32(vals[30], vals[31], fx.Float32(0.0))
                    )

                    if fx.const_expr(a_dtype == "fp4"):
                        e8m0, qscale = isa.e8m0_from_amax_fp4(amax)
                        pk0 = isa.pack_fp4x8_f32(vals[0:8], qscale)
                        pk1 = isa.pack_fp4x8_f32(vals[8:16], qscale)
                        pk2 = isa.pack_fp4x8_f32(vals[16:24], qscale)
                        pk3 = isa.pack_fp4x8_f32(vals[24:32], qscale)
                        qv4 = fx.Vector.from_elements([pk0, pk1, pk2, pk3], fx.Int32)
                    else:
                        e8m0, qscale = isa.e8m0_from_amax_fp8(amax)
                        pk0 = isa.pack_fp8x4_f32(vals[0:4], qscale)
                        pk1 = isa.pack_fp8x4_f32(vals[4:8], qscale)
                        pk2 = isa.pack_fp8x4_f32(vals[8:12], qscale)
                        pk3 = isa.pack_fp8x4_f32(vals[12:16], qscale)
                        pk4 = isa.pack_fp8x4_f32(vals[16:20], qscale)
                        pk5 = isa.pack_fp8x4_f32(vals[20:24], qscale)
                        pk6 = isa.pack_fp8x4_f32(vals[24:28], qscale)
                        pk7 = isa.pack_fp8x4_f32(vals[28:32], qscale)
                        qv4_0 = fx.Vector.from_elements([pk0, pk1, pk2, pk3], fx.Int32)
                        qv4_1 = fx.Vector.from_elements([pk4, pk5, pk6, pk7], fx.Int32)

                    e8m0_i8 = fx.Int8(e8m0)
                    for p in fx.range_constexpr(world):
                        if dst_slots[p] >= fx.Int32(0):
                            dst_row = fx.Int32(p) * l_rows_i32 + dst_slots[p]
                            q_off = dst_row * fx.Int32(xq_b) + g * fx.Int32(q_grp_bytes)
                            if fx.const_expr(a_dtype == "fp4"):
                                isa.buf_store_v4i32(qv4, send_xq_rsrc, q_off, 0)
                            else:
                                isa.buf_store_v4i32(qv4_0, send_xq_rsrc, q_off, 0)
                                isa.buf_store_v4i32(
                                    qv4_1, send_xq_rsrc, q_off + fx.Int32(16), 0
                                )
                            xs_addr = (
                                send_buf_va
                                + xs_base_off
                                + fx.Int64(dst_row) * fx.Int64(xs_b)
                                + fx.Int64(g)
                            )
                            xs_ptr = fx.inttoptr(xs_ptr_ty, xs_addr)
                            xs_ptr[0] = e8m0_i8

            row = row + stride_rows

    @flyc.jit
    def _launch(
        x_va: fx.Int64,
        topk_ids_va: fx.Int64,
        topk_w_va: fx.Int64,
        pack_dst_slot_va: fx.Int64,
        send_buf_va: fx.Int64,
        valid_rows_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _quant_pack_kernel(
            x_va,
            topk_ids_va,
            topk_w_va,
            pack_dst_slot_va,
            send_buf_va,
            valid_rows_i32,
            l_rows_i32,
        ).launch(grid=(cl.NUM_CUS * 2, 1, 1), block=(256, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


def _compile_sparse_ep_pack_plan_par_kernel(
    world: int,
    topk: int,
    tp_size: int,
    e_loc: int,
):
    """Multi-WG deterministic ascending sparse EP pack_plan for g_exp == 1.

    Uses 512-thread WGs (up to 16 WGs/peer, <=64 WGs total, 100% resident on 256
    CUs) so T <= 2048 (valid_rows <= 512) uses 1 WG/peer with zero cross-WG sync,
    while T = 16K/32K parallelize across 32/64 WGs with vectorized v4i32 topk_ids
    loads and range comparisons (e_lo <= eid < e_hi). Publishes per-WG exclusive
    offsets in ctrl[slot][CTRL_T2_PLAN_WG_OFF] for striped SDMA pipelining.
    """
    max_w_p = 16 if world <= 4 else 8
    block_threads = 512
    kname = f"gm_ep_pack_plan_par_w{world}_k{topk}_e{e_loc}"

    @fx.struct
    class _PlanParLds:
        __annotations__ = {
            "wave_tots": fx.Array[fx.Int32, 8, 16],
            "is_last": fx.Array[fx.Int32, 1, 16],
        }

    @flyc.kernel(name=kname, known_block_size=[block_threads, 1, 1])
    def _plan_par_kernel(
        topk_ids_va: fx.Int64,
        send_grp_cnts_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        disp_send_idx_va: fx.Int64,
        disp_send_inv_va: fx.Int64,
        ctrl_va: fx.Int64,
        epoch_va: fx.Int64,
        valid_rows_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        w_p: fx.Int32,
        rows_per_wg: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(_PlanParLds).peek()
        lds_wave = lds.wave_tots.ptr
        lds_is_last = lds.is_last.ptr

        tid = fx.Int32(gpu.thread_id("x"))
        wave = tid >> fx.Int32(6)
        lane = tid & fx.Int32(63)
        wg_x = fx.Int32(gpu.block_id("x"))
        p = wg_x % fx.Int32(world)
        w = wg_x // fx.Int32(world)
        dst_ep = p // fx.Int32(tp_size)
        e_lo = dst_ep * fx.Int32(e_loc)
        e_hi = e_lo + fx.Int32(e_loc)

        epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
        slot = epoch_i32 & fx.Int32(1)
        ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(cl.CTRL_WORDS_PER_SLOT * 4)
        wg_cnt_va = ctrl_slot_va + fx.Int64(cl.CTRL_T2_PLAN_WG_CNT * 4)
        wg_off_va = ctrl_slot_va + fx.Int64(cl.CTRL_T2_PLAN_WG_OFF * 4)
        plan_done_va = ctrl_slot_va + fx.Int64(cl.CTRL_T2_PLAN_DONE * 4)
        plan_ready_va = ctrl_slot_va + fx.Int64(cl.CTRL_T2_PLAN_READY * 4)

        r_start = w * rows_per_wg
        r_end_raw = r_start + rows_per_wg
        r_end = (r_end_raw < valid_rows_i32).select(r_end_raw, valid_rows_i32)

        ids_rsrc = isa.buf_rsrc(topk_ids_va, valid_rows_i32 * fx.Int32(topk * 4))
        lo_mask = (lane < fx.Int32(32)).select(
            (fx.Int32(1) << lane) - fx.Int32(1), fx.Int32(-1)
        )
        hi_mask = (lane >= fx.Int32(32)).select(
            (fx.Int32(1) << (lane - fx.Int32(32))) - fx.Int32(1), fx.Int32(0)
        )

        def _row_hits(r_c: fx.Int32, in_r) -> fx.Int32:
            is_hit = fx.Int32(0)
            if in_r:
                if fx.const_expr(topk % 4 == 0):
                    for q in fx.range_constexpr(topk // 4):
                        v4 = isa.buf_load_v4i32(
                            ids_rsrc,
                            r_c * fx.Int32(topk * 4) + fx.Int32(q * 16),
                            0,
                        )
                        for j in fx.range_constexpr(4):
                            eid = fx.Int32(v4[j])
                            if (eid >= e_lo) & (eid < e_hi):
                                is_hit = fx.Int32(1)
                else:
                    for k in fx.range_constexpr(topk):
                        eid = isa.buf_load_i32(
                            ids_rsrc,
                            r_c * fx.Int32(topk * 4) + fx.Int32(k * 4),
                            0,
                        )
                        if (eid >= e_lo) & (eid < e_hi):
                            is_hit = fx.Int32(1)
            return is_hit

        def _scan_wg_counts(wg_tot: fx.Int32, lds_last) -> fx.Int32:
            out_base = fx.Int32(0)
            if w_p == fx.Int32(1):
                if tid == fx.Int32(0):
                    isa.agent_st_u32(
                        wg_off_va + (fx.Int64(p) * fx.Int64(64)) * fx.Int64(4),
                        fx.Int32(0),
                    )
                    isa.agent_st_u32(
                        wg_off_va
                        + (fx.Int64(p) * fx.Int64(64) + fx.Int64(1)) * fx.Int64(4),
                        wg_tot,
                    )
                    isa.agent_st_u32(
                        send_grp_cnts_va + fx.Int64(p) * fx.Int64(16) * fx.Int64(4),
                        wg_tot,
                    )
                    isa.agent_st_u32(
                        disp_send_cnts_va + fx.Int64(p) * fx.Int64(4), wg_tot
                    )
                elif tid < fx.Int32(16):
                    isa.agent_st_u32(
                        send_grp_cnts_va
                        + (fx.Int64(p) * fx.Int64(16) + fx.Int64(tid)) * fx.Int64(4),
                        fx.Int32(0),
                    )
            else:
                if tid == fx.Int32(0):
                    isa.agent_st_u32(
                        wg_cnt_va
                        + (fx.Int64(p) * fx.Int64(32) + fx.Int64(w)) * fx.Int64(4),
                        wg_tot,
                    )
                    isa.wait_vmcnt(0)
                    prev = isa.agent_atomic_add_i32(
                        plan_done_va + fx.Int64(p) * fx.Int64(4), fx.Int32(1)
                    )
                    lds_last[0] = (prev + fx.Int32(1) == w_p).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                isa.s_barrier()
                if lds_last[0] != fx.Int32(0):
                    if wave == fx.Int32(0):
                        c_w = (
                            isa.agent_ld_u32(
                                wg_cnt_va
                                + (fx.Int64(p) * fx.Int64(32) + fx.Int64(lane))
                                * fx.Int64(4)
                            )
                            if lane < w_p
                            else fx.Int32(0)
                        )
                        c_incl = _wave_incl_scan_i32(c_w)
                        if lane < w_p:
                            isa.agent_st_u32(
                                wg_off_va
                                + (fx.Int64(p) * fx.Int64(64) + fx.Int64(lane))
                                * fx.Int64(4),
                                c_incl - c_w,
                            )
                        if lane == (w_p - fx.Int32(1)):
                            isa.agent_st_u32(
                                wg_off_va
                                + (fx.Int64(p) * fx.Int64(64) + fx.Int64(w_p))
                                * fx.Int64(4),
                                c_incl,
                            )
                            isa.agent_st_u32(
                                disp_send_cnts_va + fx.Int64(p) * fx.Int64(4), c_incl
                            )
                            isa.agent_st_u32(
                                send_grp_cnts_va
                                + fx.Int64(p) * fx.Int64(16) * fx.Int64(4),
                                c_incl,
                            )
                        if (lane >= fx.Int32(1)) & (lane < fx.Int32(16)):
                            isa.agent_st_u32(
                                send_grp_cnts_va
                                + (fx.Int64(p) * fx.Int64(16) + fx.Int64(lane))
                                * fx.Int64(4),
                                fx.Int32(0),
                            )
                        isa.wait_vmcnt(0)
                        if lane == fx.Int32(0):
                            isa.agent_st_u32(
                                plan_ready_va + fx.Int64(p) * fx.Int64(4), fx.Int32(1)
                            )
                else:
                    if tid == fx.Int32(0):
                        while isa.agent_ld_u32(
                            plan_ready_va + fx.Int64(p) * fx.Int64(4)
                        ) == fx.Int32(0):
                            rocdl.s_sleep(1)
                isa.s_barrier()
                out_base = isa._uni_i32(
                    isa.agent_ld_u32(
                        wg_off_va
                        + (fx.Int64(p) * fx.Int64(64) + fx.Int64(w)) * fx.Int64(4)
                    )
                )
            return out_base

        if rows_per_wg <= fx.Int32(block_threads):
            # Fast path (all T_global <= 32768 at EP4): single read in VGPRs, zero re-read.
            r_c = r_start + tid
            in_r = r_c < r_end
            hit_b = _row_hits(r_c, in_r) != fx.Int32(0)
            mask = fx.Int64(rocdl.ballot(fx.Int64.ir_type, hit_b.ir_value()))
            mask_lo = fx.Int32(mask & fx.Int64(0xFFFFFFFF))
            mask_hi = fx.Int32(mask >> fx.Int64(32))
            wave_tot = isa.ctpop_i32(mask_lo) + isa.ctpop_i32(mask_hi)
            excl_in_wave = isa.ctpop_i32(mask_lo & lo_mask) + isa.ctpop_i32(
                mask_hi & hi_mask
            )
            if lane == fx.Int32(0):
                lds_wave[wave] = wave_tot
            isa.s_barrier()
            w_off = fx.Int32(0)
            chunk_tot = fx.Int32(0)
            for w_i in fx.range_constexpr(8):
                wt = lds_wave[w_i]
                w_off = w_off + (fx.Int32(w_i) < wave).select(wt, fx.Int32(0))
                chunk_tot = chunk_tot + wt
            local_pos = w_off + excl_in_wave
            wg_base = _scan_wg_counts(chunk_tot, lds_is_last)
            hit_pos = wg_base + local_pos
            if hit_b:
                isa.agent_st_u32(
                    disp_send_idx_va
                    + (fx.Int64(p) * fx.Int64(l_rows_i32) + fx.Int64(hit_pos))
                    * fx.Int64(4),
                    r_c,
                )
            if in_r:
                inv_val = hit_b.select(hit_pos, fx.Int32(-1))
                isa.agent_st_u32(
                    disp_send_inv_va
                    + (fx.Int64(r_c) * fx.Int64(world) + fx.Int64(p)) * fx.Int64(4),
                    inv_val,
                )
        else:
            # General path (valid_rows > max_w_p * 512): 2-pass over WG's row range.
            wg_tot = fx.Int32(0)
            base_r = r_start
            while base_r < r_end:
                r_c = base_r + tid
                in_r = r_c < r_end
                hit_b = _row_hits(r_c, in_r) != fx.Int32(0)
                mask = fx.Int64(rocdl.ballot(fx.Int64.ir_type, hit_b.ir_value()))
                mask_lo = fx.Int32(mask & fx.Int64(0xFFFFFFFF))
                mask_hi = fx.Int32(mask >> fx.Int64(32))
                wave_tot = isa.ctpop_i32(mask_lo) + isa.ctpop_i32(mask_hi)
                if lane == fx.Int32(0):
                    lds_wave[wave] = wave_tot
                isa.s_barrier()
                chunk_tot = fx.Int32(0)
                for w_i in fx.range_constexpr(8):
                    chunk_tot = chunk_tot + lds_wave[w_i]
                wg_tot = wg_tot + chunk_tot
                isa.s_barrier()
                base_r = base_r + fx.Int32(block_threads)

            running_hit = _scan_wg_counts(wg_tot, lds_is_last)
            base_r = r_start
            while base_r < r_end:
                r_c = base_r + tid
                in_r = r_c < r_end
                hit_b = _row_hits(r_c, in_r) != fx.Int32(0)
                mask = fx.Int64(rocdl.ballot(fx.Int64.ir_type, hit_b.ir_value()))
                mask_lo = fx.Int32(mask & fx.Int64(0xFFFFFFFF))
                mask_hi = fx.Int32(mask >> fx.Int64(32))
                wave_tot = isa.ctpop_i32(mask_lo) + isa.ctpop_i32(mask_hi)
                excl_in_wave = isa.ctpop_i32(mask_lo & lo_mask) + isa.ctpop_i32(
                    mask_hi & hi_mask
                )
                if lane == fx.Int32(0):
                    lds_wave[wave] = wave_tot
                isa.s_barrier()
                w_off = fx.Int32(0)
                chunk_tot = fx.Int32(0)
                for w_i in fx.range_constexpr(8):
                    wt = lds_wave[w_i]
                    w_off = w_off + (fx.Int32(w_i) < wave).select(wt, fx.Int32(0))
                    chunk_tot = chunk_tot + wt
                hit_pos = running_hit + w_off + excl_in_wave
                if hit_b:
                    isa.agent_st_u32(
                        disp_send_idx_va
                        + (fx.Int64(p) * fx.Int64(l_rows_i32) + fx.Int64(hit_pos))
                        * fx.Int64(4),
                        r_c,
                    )
                if in_r:
                    inv_val = hit_b.select(hit_pos, fx.Int32(-1))
                    isa.agent_st_u32(
                        disp_send_inv_va
                        + (fx.Int64(r_c) * fx.Int64(world) + fx.Int64(p)) * fx.Int64(4),
                        inv_val,
                    )
                running_hit = running_hit + chunk_tot
                isa.s_barrier()
                base_r = base_r + fx.Int32(block_threads)
        isa.wait_vmcnt(0)

    @flyc.jit
    def _launch(
        topk_ids_va: fx.Int64,
        send_grp_cnts_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        disp_send_idx_va: fx.Int64,
        disp_send_inv_va: fx.Int64,
        ctrl_va: fx.Int64,
        epoch_va: fx.Int64,
        valid_rows_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        raw_wp = (valid_rows_i32 + fx.Int32(block_threads - 1)) // fx.Int32(
            block_threads
        )
        w_p = (raw_wp < fx.Int32(1)).select(
            fx.Int32(1),
            (raw_wp > fx.Int32(max_w_p)).select(fx.Int32(max_w_p), raw_wp),
        )
        r_per_raw = (valid_rows_i32 + w_p - fx.Int32(1)) // w_p
        rows_per_wg = (
            (r_per_raw + fx.Int32(block_threads - 1)) // fx.Int32(block_threads)
        ) * fx.Int32(block_threads)
        _plan_par_kernel(
            topk_ids_va,
            send_grp_cnts_va,
            disp_send_cnts_va,
            disp_send_idx_va,
            disp_send_inv_va,
            ctrl_va,
            epoch_va,
            valid_rows_i32,
            l_rows_i32,
            w_p,
            rows_per_wg,
        ).launch(
            grid=(fx.Int32(world) * w_p, 1, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    return isa.fast_launcher(_launch)


def _compile_ep_qp_g0_kernel(
    world: int,
    model_dim: int,
    a_dtype: str,
):
    """Chunk-0 BF16->MX quantizer for remote peers' G0 rows (AUX_NONE L2-coalesced).

    Quantizes dst_slot in [0, send_grp_cnts[peer, 0]) for each remote peer != rank
    directly into send_buf[peer, dst_slot]. Kernel exit flushes XCD L2 so Chunk 1's
    concurrent Role-0 WGs can immediately ring G0 SDMA (PH_DISP_DATA[0]).
    """
    if a_dtype not in ("fp4", "fp8"):
        raise ValueError(f"Unsupported a_dtype={a_dtype!r}")
    if model_dim % 128 != 0:
        raise ValueError(f"model_dim must be multiple of 128, got {model_dim}")

    rem_peers = max(1, world - 1)
    max_wgs_per_rem = max(1, (cl.NUM_CUS * 2) // rem_peers)
    n_groups = model_dim // 32
    n_chunks = (n_groups + 63) // 64
    xq_b = model_dim // 2 if a_dtype == "fp4" else model_dim
    xs_b = n_groups
    q_grp_bytes = 16 if a_dtype == "fp4" else 32
    kname = f"gm_ep_qp_g0_w{world}_D{model_dim}_{a_dtype}"

    @flyc.kernel(name=kname, known_block_size=[256, 1, 1])
    def _qp_g0_kernel(
        x_va: fx.Int64,
        disp_send_idx_va: fx.Int64,
        send_grp_cnts_va: fx.Int64,
        send_buf_va: fx.Int64,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        wgs_per_rem: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wg = fx.Int32(gpu.block_id("x"))
        wave = tid >> fx.Int32(6)
        lane = tid & fx.Int32(63)

        p_rem = wg % fx.Int32(rem_peers)
        wg_in_peer = wg // fx.Int32(rem_peers)
        peer = (p_rem >= rank_i32).select(p_rem + fx.Int32(1), p_rem)
        cnt_g0 = isa._uni_i32(
            isa.agent_ld_u32(
                send_grp_cnts_va + fx.Int64(peer) * fx.Int64(16) * fx.Int64(4)
            )
        )
        w_l_rows = fx.Int64(world) * fx.Int64(l_rows_i32)
        xs_base_off = w_l_rows * fx.Int64(xq_b)
        x_rsrc = isa.buf_rsrc(x_va, 0x7FFFF000)
        send_xq_rsrc = isa.buf_rsrc(send_buf_va, 0x7FFFF000)
        send_xs_rsrc = isa.buf_rsrc(send_buf_va + xs_base_off, 0x7FFFF000)
        z_v4 = fx.Vector.from_elements(
            [fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)], fx.Int32
        )
        poison_i32 = _llvm.PoisonOp(T.i32).res
        is_s4_lane = (lane & fx.Int32(3)) == fx.Int32(0)

        stride_slots = wgs_per_rem * fx.Int32(4)
        dst_slot = wg_in_peer * fx.Int32(4) + wave
        while dst_slot < cnt_g0:
            src_r = isa._uni_i32(
                isa.agent_ld_u32(
                    disp_send_idx_va
                    + (fx.Int64(peer) * fx.Int64(l_rows_i32) + fx.Int64(dst_slot))
                    * fx.Int64(4)
                )
            )
            loaded_chunks = []
            for c in fx.range_constexpr(n_chunks):
                g = fx.Int32(c * 64) + lane
                v0 = z_v4
                v1 = z_v4
                v2 = z_v4
                v3 = z_v4
                if g < fx.Int32(n_groups):
                    x_byte_off = (
                        src_r * fx.Int32(model_dim) + g * fx.Int32(32)
                    ) * fx.Int32(2)
                    v0 = isa.buf_load_v4i32(x_rsrc, x_byte_off, 0)
                    v1 = isa.buf_load_v4i32(x_rsrc, x_byte_off + fx.Int32(16), 0)
                    v2 = isa.buf_load_v4i32(x_rsrc, x_byte_off + fx.Int32(32), 0)
                    v3 = isa.buf_load_v4i32(x_rsrc, x_byte_off + fx.Int32(48), 0)
                loaded_chunks.append((g, v0, v1, v2, v3))

            dst_row = peer * l_rows_i32 + dst_slot
            for c in fx.range_constexpr(n_chunks):
                g, v0, v1, v2, v3 = loaded_chunks[c]
                if g < fx.Int32(n_groups):
                    vals: list[fx.Float32] = []
                    for vec in (v0, v1, v2, v3):
                        for k in fx.range_constexpr(4):
                            dw = fx.Int32(vec[k])
                            f_lo = (dw << fx.Int32(16)).bitcast(fx.Float32)
                            f_hi = (dw & fx.Int32(0xFFFF0000)).bitcast(fx.Float32)
                            vals.append(f_lo)
                            vals.append(f_hi)

                    amax = isa.v_max3_abs_f32(vals[0], vals[1], vals[2])
                    for idx in fx.range_constexpr(3, 30, 3):
                        m3 = isa.v_max3_abs_f32(vals[idx], vals[idx + 1], vals[idx + 2])
                        amax = amax.maximumf(m3)
                    amax = amax.maximumf(
                        isa.v_max3_abs_f32(vals[30], vals[31], fx.Float32(0.0))
                    )

                    if fx.const_expr(a_dtype == "fp4"):
                        e8m0, qscale = isa.e8m0_from_amax_fp4(amax)
                        pk0 = isa.pack_fp4x8_f32(vals[0:8], qscale)
                        pk1 = isa.pack_fp4x8_f32(vals[8:16], qscale)
                        pk2 = isa.pack_fp4x8_f32(vals[16:24], qscale)
                        pk3 = isa.pack_fp4x8_f32(vals[24:32], qscale)
                        qv4 = fx.Vector.from_elements([pk0, pk1, pk2, pk3], fx.Int32)
                    else:
                        e8m0, qscale = isa.e8m0_from_amax_fp8(amax)
                        pk0 = isa.pack_fp8x4_f32(vals[0:4], qscale)
                        pk1 = isa.pack_fp8x4_f32(vals[4:8], qscale)
                        pk2 = isa.pack_fp8x4_f32(vals[8:12], qscale)
                        pk3 = isa.pack_fp8x4_f32(vals[12:16], qscale)
                        pk4 = isa.pack_fp8x4_f32(vals[16:20], qscale)
                        pk5 = isa.pack_fp8x4_f32(vals[20:24], qscale)
                        pk6 = isa.pack_fp8x4_f32(vals[24:28], qscale)
                        pk7 = isa.pack_fp8x4_f32(vals[28:32], qscale)
                        qv4_0 = fx.Vector.from_elements([pk0, pk1, pk2, pk3], fx.Int32)
                        qv4_1 = fx.Vector.from_elements([pk4, pk5, pk6, pk7], fx.Int32)

                    b0 = e8m0 & fx.Int32(0xFF)
                    b1 = fx.Int32(
                        rocdl.update_dpp(
                            T.i32, poison_i32, b0.ir_value(), 0xB1, 0xF, 0xF, True
                        )
                    )
                    p01 = b0 | (b1 << fx.Int32(8))
                    p23 = fx.Int32(
                        rocdl.update_dpp(
                            T.i32, poison_i32, p01.ir_value(), 0x4E, 0xF, 0xF, True
                        )
                    )
                    packed_s4 = p01 | (p23 << fx.Int32(16))

                    q_off = dst_row * fx.Int32(xq_b) + g * fx.Int32(q_grp_bytes)
                    s_off = dst_row * fx.Int32(xs_b) + g
                    if fx.const_expr(a_dtype == "fp4"):
                        isa.buf_store_v4i32(
                            qv4, send_xq_rsrc, q_off, 0, aux=isa.AUX_NONE
                        )
                    else:
                        isa.buf_store_v4i32(
                            qv4_0, send_xq_rsrc, q_off, 0, aux=isa.AUX_NONE
                        )
                        isa.buf_store_v4i32(
                            qv4_1,
                            send_xq_rsrc,
                            q_off + fx.Int32(16),
                            0,
                            aux=isa.AUX_NONE,
                        )
                    if is_s4_lane:
                        isa.buf_store_i32(
                            packed_s4, send_xs_rsrc, s_off, 0, aux=isa.AUX_NONE
                        )
            dst_slot = dst_slot + stride_slots

    @flyc.jit
    def _launch(
        x_va: fx.Int64,
        disp_send_idx_va: fx.Int64,
        send_grp_cnts_va: fx.Int64,
        send_buf_va: fx.Int64,
        valid_rows_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        raw_wpr = (valid_rows_i32 + fx.Int32(3)) // fx.Int32(4)
        wgs_per_rem = (raw_wpr < fx.Int32(1)).select(
            fx.Int32(1),
            (raw_wpr > fx.Int32(max_wgs_per_rem)).select(
                fx.Int32(max_wgs_per_rem), raw_wpr
            ),
        )
        _qp_g0_kernel(
            x_va,
            disp_send_idx_va,
            send_grp_cnts_va,
            send_buf_va,
            l_rows_i32,
            rank_i32,
            wgs_per_rem,
        ).launch(
            grid=(wgs_per_rem * fx.Int32(rem_peers), 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    return isa.fast_launcher(_launch)


def _compile_ep_quant_pack_meta_kernel(
    world: int,
    model_dim: int,
    a_dtype: str,
    topk: int,
    disp_slot0_off: int,
    disp_slot_bytes: int,
    wait_prev_epoch: bool,
    direct_p2p_combine: bool = False,
    inline_sdma: bool = False,
    g_exp: int = 1,
):
    """Fused in-kernel parallel BF16->MX quant + direct self-write || meta push || SDMA ring.

    - ``g_exp == 1, inline_sdma=True`` (small/mid T, <=8K): single-pass AUX_SC1 self +
      AUX_SYS remote with in-kernel 3-wave parallel SDMA ring.
    - ``g_exp == 1, inline_sdma=False`` (large T): pure AUX_NONE L2-coalesced quant with
      optional concurrent ``world`` WGs ringing chunk-0 SDMA (no signal).
    - ``g_exp > 1, inline_sdma=False`` (T >= 8K disp_grp): concurrent Role 0 rings G0 SDMA
      (PH_DISP_DATA[0]), Role 1 pushes g_exp group counts + (ids, w) -> PH_DISP_DATA[g_exp],
      and Role 2 quantizes remaining remote G1..G{g_exp-1} + all self rows (AUX_NONE).
    """
    if a_dtype not in ("fp4", "fp8"):
        raise ValueError(f"Unsupported a_dtype={a_dtype!r}")
    if model_dim % 128 != 0:
        raise ValueError(f"model_dim must be multiple of 128, got {model_dim}")

    max_w_p = 16 if world <= 4 else 8
    plan_block = 512
    wgs_per_peer = 8 if world <= 4 else 4
    n_meta_wgs = world * wgs_per_peer
    n_groups = model_dim // 32
    n_chunks = (n_groups + 63) // 64
    xq_b = model_dim // 2 if a_dtype == "fp4" else model_dim
    xs_b = n_groups
    ids_b = topk * 4
    w_b = topk * 4
    q_grp_bytes = 16 if a_dtype == "fp4" else 32
    self_aux = isa.AUX_SC1 if inline_sdma else isa.AUX_NONE
    rem_aux = isa.AUX_SYS if inline_sdma else isa.AUX_NONE
    g_tag = f"_g{g_exp}" if g_exp > 1 else ""
    kname = (
        f"gm_ep_qp_meta_w{world}_D{model_dim}_{a_dtype}_k{topk}"
        f"_wp{int(wait_prev_epoch)}_dc{int(direct_p2p_combine)}_is{int(inline_sdma)}{g_tag}"
    )

    @fx.struct
    class _QpInlineLds:
        __annotations__ = {
            "is_last": fx.Array[fx.Int32, 1, 16],
        }

    @flyc.kernel(name=kname, known_block_size=[256, 1, 1])
    def _qp_meta_kernel(
        x_va: fx.Int64,
        topk_ids_va: fx.Int64,
        topk_w_va: fx.Int64,
        disp_send_idx_va: fx.Int64,
        disp_send_inv_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        send_grp_cnts_va: fx.Int64,
        send_buf_va: fx.Int64,
        ipc_me_va: fx.Int64,
        disp_pay_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        peer_disp_pay_tab_va: fx.Int64,
        handles_va: fx.Int64,
        ctrl_va: fx.Int64,
        err_va: fx.Int64,
        epoch_va: fx.Int64,
        peer_direct_comb_tab_va: fx.Int64,
        direct_comb_slot_bytes: fx.Int64,
        direct_comb_orig_row_off: fx.Int64,
        r_lo: fx.Int32,
        r_hi: fx.Int32,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        ring_off: fx.Int32,
        meta_end: fx.Int32,
        grid_qp: fx.Int32,
        ring_w_lo: fx.Int32,
        ring_w_hi: fx.Int32,
    ):
        lds = (
            fx.SharedAllocator().allocate(_QpInlineLds).peek()
            if fx.const_expr(inline_sdma)
            else None
        )
        tid = fx.Int32(gpu.thread_id("x"))
        wg_raw = fx.Int32(gpu.block_id("x"))
        wave = tid >> fx.Int32(6)
        lane = tid & fx.Int32(63)

        epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
        slot = epoch_i32 & fx.Int32(1)
        epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
        ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(cl.CTRL_WORDS_PER_SLOT * 4)
        w_l_rows = fx.Int64(world) * fx.Int64(l_rows_i32)
        xs_base_off = w_l_rows * fx.Int64(xq_b)

        if wg_raw < ring_off:
            # Concurrent Role 0: ring chunk-0 (g_exp==1, no signal) or G0 SDMA (g_exp>1, PH_DISP_DATA[0]).
            if fx.const_expr(not inline_sdma):
                peer = wg_raw
                if (peer < fx.Int32(world)) & (peer != rank_i32):
                    if fx.const_expr(wait_prev_epoch and world > 1):
                        if wave == fx.Int32(0):
                            sdma.wait_ipc_flags_sys(
                                ipc_me_va,
                                cl.PH_DISP_CNT,
                                1,
                                rank_i32,
                                epoch_i32 - fx.Int32(1),
                                world,
                                lane,
                                err_va,
                                include_self=False,
                                active_peer_mask=(fx.Int32(1) << peer),
                            )
                        isa.s_barrier()
                    if tid == fx.Int32(0):
                        peer_disp_pay_va = isa.agent_ld_u64(
                            peer_disp_pay_tab_va + fx.Int64(peer) * fx.Int64(8)
                        )
                        peer_slot_va = (
                            peer_disp_pay_va
                            + fx.Int64(disp_slot0_off)
                            + fx.Int64(slot) * fx.Int64(disp_slot_bytes)
                        )
                        if fx.const_expr(g_exp == 1):
                            wg_off_va = ctrl_slot_va + fx.Int64(
                                cl.CTRL_T2_PLAN_WG_OFF * 4
                            )
                            slot_lo = isa.agent_ld_u32(
                                wg_off_va
                                + (fx.Int64(peer) * fx.Int64(64) + fx.Int64(ring_w_lo))
                                * fx.Int64(4)
                            )
                            slot_hi = isa.agent_ld_u32(
                                wg_off_va
                                + (fx.Int64(peer) * fx.Int64(64) + fx.Int64(ring_w_hi))
                                * fx.Int64(4)
                            )
                            cnt_s = slot_hi - slot_lo
                            if cnt_s > fx.Int32(0):
                                src_r = fx.Int64(peer) * fx.Int64(
                                    l_rows_i32
                                ) + fx.Int64(slot_lo)
                                dst_r = fx.Int64(rank_i32) * fx.Int64(
                                    l_rows_i32
                                ) + fx.Int64(slot_lo)
                                sdma.sdma_put_batched_1d(
                                    handles_va,
                                    peer,
                                    [
                                        (
                                            send_buf_va + src_r * fx.Int64(xq_b),
                                            peer_slot_va + dst_r * fx.Int64(xq_b),
                                            cnt_s * fx.Int32(xq_b),
                                        ),
                                        (
                                            send_buf_va
                                            + xs_base_off
                                            + src_r * fx.Int64(xs_b),
                                            peer_slot_va
                                            + xs_base_off
                                            + dst_r * fx.Int64(xs_b),
                                            cnt_s * fx.Int32(xs_b),
                                        ),
                                    ],
                                    fx.Int64(0),
                                    fx.Int64(0),
                                    mp=False,
                                    emit_signal=False,
                                )
                        else:
                            cnt_g0 = isa.agent_ld_u32(
                                send_grp_cnts_va
                                + fx.Int64(peer) * fx.Int64(16) * fx.Int64(4)
                            )
                            peer_ipc_va = isa.agent_ld_u64(
                                peer_ipc_tab_va + fx.Int64(peer) * fx.Int64(8)
                            )
                            grp0_flag_va = (
                                peer_ipc_va
                                + fx.Int64(cl.flag_byte_offset(cl.PH_DISP_DATA, 0, 0))
                                + fx.Int64(rank_i32) * fx.Int64(8)
                            )
                            src_r0 = fx.Int64(peer) * fx.Int64(l_rows_i32)
                            dst_r0 = fx.Int64(rank_i32) * fx.Int64(l_rows_i32)
                            if cnt_g0 > fx.Int32(0):
                                sdma.sdma_put_batched_1d(
                                    handles_va,
                                    peer,
                                    [
                                        (
                                            send_buf_va + src_r0 * fx.Int64(xq_b),
                                            peer_slot_va + dst_r0 * fx.Int64(xq_b),
                                            cnt_g0 * fx.Int32(xq_b),
                                        ),
                                        (
                                            send_buf_va
                                            + xs_base_off
                                            + src_r0 * fx.Int64(xs_b),
                                            peer_slot_va
                                            + xs_base_off
                                            + dst_r0 * fx.Int64(xs_b),
                                            cnt_g0 * fx.Int32(xs_b),
                                        ),
                                    ],
                                    grp0_flag_va,
                                    epoch_u64,
                                    mp=False,
                                    emit_signal=True,
                                )
                            else:
                                sdma.sdma_signal_only(
                                    handles_va,
                                    peer,
                                    grp0_flag_va,
                                    epoch_u64,
                                    mp=False,
                                )
        elif wg_raw < meta_end:
            # Concurrent Role 1: Direct metadata push (counts + ids + weights + dp2p orig_row).
            m_wg = wg_raw - ring_off
            peer = m_wg % fx.Int32(world)
            sub_wg = m_wg // fx.Int32(world)

            if fx.const_expr(wait_prev_epoch and world > 1):
                if (wave == fx.Int32(0)) & (peer != rank_i32):
                    sdma.wait_ipc_flags_sys(
                        ipc_me_va,
                        cl.PH_DISP_CNT,
                        1,
                        rank_i32,
                        epoch_i32 - fx.Int32(1),
                        world,
                        lane,
                        err_va,
                        include_self=False,
                        active_peer_mask=(fx.Int32(1) << peer),
                    )
                isa.s_barrier()

            ids_base_off = xs_base_off + w_l_rows * fx.Int64(xs_b)
            w_base_off = ids_base_off + w_l_rows * fx.Int64(ids_b)
            rank_row_off = fx.Int64(rank_i32) * fx.Int64(l_rows_i32)
            peer_row_off = fx.Int64(peer) * fx.Int64(l_rows_i32)

            cnt_tot = isa._uni_i32(
                isa.agent_ld_u32(disp_send_cnts_va + fx.Int64(peer) * fx.Int64(4))
            )
            peer_ipc_va = isa._uni_i64(
                isa.agent_ld_u64(peer_ipc_tab_va + fx.Int64(peer) * fx.Int64(8))
            )
            peer_disp_pay_va = isa._uni_i64(
                isa.agent_ld_u64(peer_disp_pay_tab_va + fx.Int64(peer) * fx.Int64(8))
            )
            disp_slot_va = (
                peer_disp_pay_va
                + fx.Int64(disp_slot0_off)
                + fx.Int64(slot) * fx.Int64(disp_slot_bytes)
            )

            if sub_wg == fx.Int32(0):
                if fx.const_expr(g_exp == 1):
                    if tid == fx.Int32(0):
                        cnt_dst_va = (
                            peer_ipc_va
                            + fx.Int64(cl.IPC_DISP_COUNTS_BASE)
                            + (
                                (fx.Int64(slot) * fx.Int64(8) + fx.Int64(rank_i32))
                                * fx.Int64(16)
                            )
                            * fx.Int64(4)
                        )
                        isa.sys_st_u32(cnt_dst_va, cnt_tot)
                else:
                    if tid < fx.Int32(g_exp):
                        cnt_pg = isa.agent_ld_u32(
                            send_grp_cnts_va
                            + (fx.Int64(peer) * fx.Int64(16) + fx.Int64(tid))
                            * fx.Int64(4)
                        )
                        cnt_dst_va = (
                            peer_ipc_va
                            + fx.Int64(cl.IPC_DISP_COUNTS_BASE)
                            + (
                                (fx.Int64(slot) * fx.Int64(8) + fx.Int64(rank_i32))
                                * fx.Int64(16)
                                + fx.Int64(tid)
                            )
                            * fx.Int64(4)
                        )
                        isa.sys_st_u32(cnt_dst_va, cnt_pg)

            if cnt_tot > fx.Int32(0):
                m_tid = sub_wg * fx.Int32(256) + tid
                m_stride = fx.Int32(wgs_per_peer * 256)
                src_ids_rsrc = isa.buf_rsrc(topk_ids_va, 0x7FFFF000)
                src_w_rsrc = isa.buf_rsrc(topk_w_va, 0x7FFFF000)
                dst_ids_rsrc = isa.buf_rsrc(
                    disp_slot_va + ids_base_off + rank_row_off * fx.Int64(ids_b),
                    cnt_tot * fx.Int32(ids_b),
                )
                dst_w_rsrc = isa.buf_rsrc(
                    disp_slot_va + w_base_off + rank_row_off * fx.Int64(w_b),
                    cnt_tot * fx.Int32(w_b),
                )
                idx_base_va = disp_send_idx_va + peer_row_off * fx.Int64(4)

                if fx.const_expr(topk % 4 == 0):
                    q_per_row = topk // 4
                    total_q = cnt_tot * fx.Int32(q_per_row)
                    q_idx = m_tid
                    while q_idx < total_q:
                        d = q_idx // fx.Int32(q_per_row)
                        q = q_idx % fx.Int32(q_per_row)
                        src_r = isa.agent_ld_u32(
                            idx_base_va + fx.Int64(d) * fx.Int64(4)
                        )
                        v_id = isa.buf_load_v4i32(
                            src_ids_rsrc,
                            src_r * fx.Int32(ids_b) + q * fx.Int32(16),
                            0,
                        )
                        v_w = isa.buf_load_v4i32(
                            src_w_rsrc,
                            src_r * fx.Int32(w_b) + q * fx.Int32(16),
                            0,
                        )
                        isa.buf_store_v4i32(
                            v_id, dst_ids_rsrc, q_idx * fx.Int32(16), 0, aux=isa.AUX_SYS
                        )
                        isa.buf_store_v4i32(
                            v_w, dst_w_rsrc, q_idx * fx.Int32(16), 0, aux=isa.AUX_SYS
                        )
                        q_idx = q_idx + m_stride
                else:
                    d = m_tid
                    while d < cnt_tot:
                        src_r = isa.agent_ld_u32(
                            idx_base_va + fx.Int64(d) * fx.Int64(4)
                        )
                        for k in fx.range_constexpr(topk):
                            v_id = isa.buf_load_i32(
                                src_ids_rsrc,
                                src_r * fx.Int32(ids_b) + fx.Int32(k * 4),
                                0,
                            )
                            v_w = isa.buf_load_i32(
                                src_w_rsrc,
                                src_r * fx.Int32(w_b) + fx.Int32(k * 4),
                                0,
                            )
                            isa.buf_store_i32(
                                v_id,
                                dst_ids_rsrc,
                                d * fx.Int32(ids_b) + fx.Int32(k * 4),
                                0,
                                aux=isa.AUX_SYS,
                            )
                            isa.buf_store_i32(
                                v_w,
                                dst_w_rsrc,
                                d * fx.Int32(w_b) + fx.Int32(k * 4),
                                0,
                                aux=isa.AUX_SYS,
                            )
                        d = d + m_stride

                if fx.const_expr(direct_p2p_combine):
                    peer_dc_va = isa._uni_i64(
                        isa.agent_ld_u64(
                            peer_direct_comb_tab_va + fx.Int64(peer) * fx.Int64(8)
                        )
                    )
                    dst_or_base = (
                        peer_dc_va
                        + fx.Int64(slot) * direct_comb_slot_bytes
                        + direct_comb_orig_row_off
                        + rank_row_off * fx.Int64(4)
                    )
                    nbytes_or = cnt_tot * fx.Int32(4)
                    n_v4 = nbytes_or.shrui(fx.Int32(4))
                    if n_v4 > fx.Int32(0):
                        src_or_rsrc = isa.buf_rsrc(idx_base_va, nbytes_or)
                        dst_or_rsrc = isa.buf_rsrc(dst_or_base, nbytes_or)
                        iv4 = m_tid
                        while iv4 < n_v4:
                            v4 = isa.buf_load_v4i32(src_or_rsrc, iv4 * fx.Int32(16), 0)
                            isa.buf_store_v4i32(
                                v4,
                                dst_or_rsrc,
                                iv4 * fx.Int32(16),
                                0,
                                aux=isa.AUX_SYS,
                            )
                            iv4 = iv4 + m_stride
                    idw = (n_v4 << fx.Int32(2)) + m_tid
                    while idw < cnt_tot:
                        v = isa.agent_ld_u32(idx_base_va + fx.Int64(idw) * fx.Int64(4))
                        isa.sys_st_u32(dst_or_base + fx.Int64(idw) * fx.Int64(4), v)
                        idw = idw + m_stride

            isa.wait_vmcnt(0)
            isa.s_barrier()

            if (peer != rank_i32) & (tid == fx.Int32(0)):
                meta_flag_va = (
                    peer_ipc_va
                    + fx.Int64(cl.flag_byte_offset(cl.PH_DISP_DATA, g_exp, 0))
                    + fx.Int64(rank_i32) * fx.Int64(8)
                )
                done = isa.agent_atomic_add_i32(
                    ctrl_slot_va
                    + fx.Int64(cl.CTRL_T2_META_DONE) * fx.Int64(4)
                    + fx.Int64(peer) * fx.Int64(4),
                    fx.Int32(1),
                )
                if done == fx.Int32(wgs_per_peer - 1):
                    isa.sys_st_u64(meta_flag_va, epoch_u64)
        else:
            # Concurrent Role 2: BF16->MX quant + direct self-write (+ inline SDMA when inline_sdma=True).
            wg = wg_raw - meta_end
            self_slot_va = (
                disp_pay_me_va
                + fx.Int64(disp_slot0_off)
                + fx.Int64(slot) * fx.Int64(disp_slot_bytes)
            )
            x_rsrc = isa.buf_rsrc(x_va, 0x7FFFF000)
            send_xq_rsrc = isa.buf_rsrc(send_buf_va, 0x7FFFF000)
            send_xs_rsrc = isa.buf_rsrc(send_buf_va + xs_base_off, 0x7FFFF000)
            self_xq_rsrc = isa.buf_rsrc(self_slot_va, 0x7FFFF000)
            self_xs_rsrc = isa.buf_rsrc(self_slot_va + xs_base_off, 0x7FFFF000)

            z_v4 = fx.Vector.from_elements(
                [fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)], fx.Int32
            )
            poison_i32 = _llvm.PoisonOp(T.i32).res
            stride_rows = grid_qp * fx.Int32(4)

            cnt_g0_list = []
            if fx.const_expr(g_exp > 1):
                for p in fx.range_constexpr(world):
                    cnt_g0_list.append(
                        isa._uni_i32(
                            isa.agent_ld_u32(
                                send_grp_cnts_va
                                + fx.Int64(p) * fx.Int64(16) * fx.Int64(4)
                            )
                        )
                    )

            row = r_lo + wg * fx.Int32(4) + wave
            while row < r_hi:
                dst_slots = []
                for p in fx.range_constexpr(world):
                    dst_slots.append(
                        isa._uni_i32(
                            isa.agent_ld_u32(
                                disp_send_inv_va
                                + (fx.Int64(row) * fx.Int64(world) + fx.Int64(p))
                                * fx.Int64(4)
                            )
                        )
                    )

                need_row = fx.Boolean(True)
                if fx.const_expr(g_exp > 1):
                    need_row = fx.Boolean(False)
                    for p in fx.range_constexpr(world):
                        p_need = (fx.Int32(p) == rank_i32).select(
                            dst_slots[p] >= fx.Int32(0),
                            (dst_slots[p] >= fx.Int32(0))
                            & (dst_slots[p] >= cnt_g0_list[p]),
                        )
                        need_row = need_row | p_need

                if need_row:
                    loaded_chunks = []
                    for c in fx.range_constexpr(n_chunks):
                        g = fx.Int32(c * 64) + lane
                        v0 = z_v4
                        v1 = z_v4
                        v2 = z_v4
                        v3 = z_v4
                        if g < fx.Int32(n_groups):
                            x_byte_off = (
                                row * fx.Int32(model_dim) + g * fx.Int32(32)
                            ) * fx.Int32(2)
                            v0 = isa.buf_load_v4i32(x_rsrc, x_byte_off, 0)
                            v1 = isa.buf_load_v4i32(
                                x_rsrc, x_byte_off + fx.Int32(16), 0
                            )
                            v2 = isa.buf_load_v4i32(
                                x_rsrc, x_byte_off + fx.Int32(32), 0
                            )
                            v3 = isa.buf_load_v4i32(
                                x_rsrc, x_byte_off + fx.Int32(48), 0
                            )
                        loaded_chunks.append((g, v0, v1, v2, v3))

                    for c in fx.range_constexpr(n_chunks):
                        g, v0, v1, v2, v3 = loaded_chunks[c]
                        if g < fx.Int32(n_groups):
                            vals: list[fx.Float32] = []
                            for vec in (v0, v1, v2, v3):
                                for k in fx.range_constexpr(4):
                                    dw = fx.Int32(vec[k])
                                    f_lo = (dw << fx.Int32(16)).bitcast(fx.Float32)
                                    f_hi = (dw & fx.Int32(0xFFFF0000)).bitcast(
                                        fx.Float32
                                    )
                                    vals.append(f_lo)
                                    vals.append(f_hi)

                            amax = isa.v_max3_abs_f32(vals[0], vals[1], vals[2])
                            for idx in fx.range_constexpr(3, 30, 3):
                                m3 = isa.v_max3_abs_f32(
                                    vals[idx], vals[idx + 1], vals[idx + 2]
                                )
                                amax = amax.maximumf(m3)
                            amax = amax.maximumf(
                                isa.v_max3_abs_f32(vals[30], vals[31], fx.Float32(0.0))
                            )

                            if fx.const_expr(a_dtype == "fp4"):
                                e8m0, qscale = isa.e8m0_from_amax_fp4(amax)
                                pk0 = isa.pack_fp4x8_f32(vals[0:8], qscale)
                                pk1 = isa.pack_fp4x8_f32(vals[8:16], qscale)
                                pk2 = isa.pack_fp4x8_f32(vals[16:24], qscale)
                                pk3 = isa.pack_fp4x8_f32(vals[24:32], qscale)
                                qv4 = fx.Vector.from_elements(
                                    [pk0, pk1, pk2, pk3], fx.Int32
                                )
                            else:
                                e8m0, qscale = isa.e8m0_from_amax_fp8(amax)
                                pk0 = isa.pack_fp8x4_f32(vals[0:4], qscale)
                                pk1 = isa.pack_fp8x4_f32(vals[4:8], qscale)
                                pk2 = isa.pack_fp8x4_f32(vals[8:12], qscale)
                                pk3 = isa.pack_fp8x4_f32(vals[12:16], qscale)
                                pk4 = isa.pack_fp8x4_f32(vals[16:20], qscale)
                                pk5 = isa.pack_fp8x4_f32(vals[20:24], qscale)
                                pk6 = isa.pack_fp8x4_f32(vals[24:28], qscale)
                                pk7 = isa.pack_fp8x4_f32(vals[28:32], qscale)
                                qv4_0 = fx.Vector.from_elements(
                                    [pk0, pk1, pk2, pk3], fx.Int32
                                )
                                qv4_1 = fx.Vector.from_elements(
                                    [pk4, pk5, pk6, pk7], fx.Int32
                                )

                            b0 = e8m0 & fx.Int32(0xFF)
                            b1 = fx.Int32(
                                rocdl.update_dpp(
                                    T.i32,
                                    poison_i32,
                                    b0.ir_value(),
                                    0xB1,
                                    0xF,
                                    0xF,
                                    True,
                                )
                            )
                            p01 = b0 | (b1 << fx.Int32(8))
                            p23 = fx.Int32(
                                rocdl.update_dpp(
                                    T.i32,
                                    poison_i32,
                                    p01.ir_value(),
                                    0x4E,
                                    0xF,
                                    0xF,
                                    True,
                                )
                            )
                            packed_s4 = p01 | (p23 << fx.Int32(16))
                            is_s4_lane = (lane & fx.Int32(3)) == fx.Int32(0)

                            for p in fx.range_constexpr(world):
                                if dst_slots[p] >= fx.Int32(0):
                                    dst_row = fx.Int32(p) * l_rows_i32 + dst_slots[p]
                                    q_off = dst_row * fx.Int32(xq_b) + g * fx.Int32(
                                        q_grp_bytes
                                    )
                                    s_off = dst_row * fx.Int32(xs_b) + g
                                    if fx.Int32(p) == rank_i32:
                                        if fx.const_expr(a_dtype == "fp4"):
                                            isa.buf_store_v4i32(
                                                qv4,
                                                self_xq_rsrc,
                                                q_off,
                                                0,
                                                aux=self_aux,
                                            )
                                        else:
                                            isa.buf_store_v4i32(
                                                qv4_0,
                                                self_xq_rsrc,
                                                q_off,
                                                0,
                                                aux=self_aux,
                                            )
                                            isa.buf_store_v4i32(
                                                qv4_1,
                                                self_xq_rsrc,
                                                q_off + fx.Int32(16),
                                                0,
                                                aux=self_aux,
                                            )
                                        if is_s4_lane:
                                            isa.buf_store_i32(
                                                packed_s4,
                                                self_xs_rsrc,
                                                s_off,
                                                0,
                                                aux=self_aux,
                                            )
                                    else:
                                        do_rem = (
                                            (dst_slots[p] >= cnt_g0_list[p])
                                            if fx.const_expr(g_exp > 1)
                                            else fx.Boolean(True)
                                        )
                                        if do_rem:
                                            if fx.const_expr(a_dtype == "fp4"):
                                                isa.buf_store_v4i32(
                                                    qv4,
                                                    send_xq_rsrc,
                                                    q_off,
                                                    0,
                                                    aux=rem_aux,
                                                )
                                            else:
                                                isa.buf_store_v4i32(
                                                    qv4_0,
                                                    send_xq_rsrc,
                                                    q_off,
                                                    0,
                                                    aux=rem_aux,
                                                )
                                                isa.buf_store_v4i32(
                                                    qv4_1,
                                                    send_xq_rsrc,
                                                    q_off + fx.Int32(16),
                                                    0,
                                                    aux=rem_aux,
                                                )
                                            if is_s4_lane:
                                                isa.buf_store_i32(
                                                    packed_s4,
                                                    send_xs_rsrc,
                                                    s_off,
                                                    0,
                                                    aux=rem_aux,
                                                )
                row = row + stride_rows

            if fx.const_expr(inline_sdma):
                lds_is_last = lds.is_last.ptr
                isa.wait_vmcnt(0)
                isa.s_barrier()
                if tid == fx.Int32(0):
                    done = isa.agent_atomic_add_i32(
                        ctrl_slot_va + fx.Int64(cl.CTRL_T2_QP_DONE * 4), fx.Int32(1)
                    )
                    lds_is_last[0] = (done + fx.Int32(1) == grid_qp).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                isa.s_barrier()
                if lds_is_last[0] != fx.Int32(0):
                    if fx.const_expr(wait_prev_epoch and world > 1):
                        if wave == fx.Int32(0):
                            sdma.wait_ipc_flags_sys(
                                ipc_me_va,
                                cl.PH_DISP_CNT,
                                1,
                                rank_i32,
                                epoch_i32 - fx.Int32(1),
                                world,
                                lane,
                                err_va,
                                include_self=False,
                            )
                        isa.s_barrier()
                    rank_row_off = fx.Int64(rank_i32) * fx.Int64(l_rows_i32)
                    for p_step in fx.range_constexpr((world + 3) // 4):
                        peer = wave + fx.Int32(p_step * 4)
                        if (
                            (lane == fx.Int32(0))
                            & (peer < fx.Int32(world))
                            & (peer != rank_i32)
                        ):
                            cnt_tot = isa.agent_ld_u32(
                                disp_send_cnts_va + fx.Int64(peer) * fx.Int64(4)
                            )
                            peer_ipc_va = isa.agent_ld_u64(
                                peer_ipc_tab_va + fx.Int64(peer) * fx.Int64(8)
                            )
                            peer_disp_pay_va = isa.agent_ld_u64(
                                peer_disp_pay_tab_va + fx.Int64(peer) * fx.Int64(8)
                            )
                            peer_slot_va = (
                                peer_disp_pay_va
                                + fx.Int64(disp_slot0_off)
                                + fx.Int64(slot) * fx.Int64(disp_slot_bytes)
                            )
                            grp_flag_va = (
                                peer_ipc_va
                                + fx.Int64(cl.flag_byte_offset(cl.PH_DISP_DATA, 0, 0))
                                + fx.Int64(rank_i32) * fx.Int64(8)
                            )
                            peer_row_off = fx.Int64(peer) * fx.Int64(l_rows_i32)
                            if cnt_tot > fx.Int32(0):
                                sdma.sdma_put_batched_1d(
                                    handles_va,
                                    peer,
                                    [
                                        (
                                            send_buf_va + peer_row_off * fx.Int64(xq_b),
                                            peer_slot_va
                                            + rank_row_off * fx.Int64(xq_b),
                                            cnt_tot * fx.Int32(xq_b),
                                        ),
                                        (
                                            send_buf_va
                                            + xs_base_off
                                            + peer_row_off * fx.Int64(xs_b),
                                            peer_slot_va
                                            + xs_base_off
                                            + rank_row_off * fx.Int64(xs_b),
                                            cnt_tot * fx.Int32(xs_b),
                                        ),
                                    ],
                                    grp_flag_va,
                                    epoch_u64,
                                    mp=False,
                                    emit_signal=True,
                                )
                            else:
                                sdma.sdma_signal_only(
                                    handles_va,
                                    peer,
                                    grp_flag_va,
                                    epoch_u64,
                                    mp=False,
                                )

    @flyc.jit
    def _launch(
        x_va: fx.Int64,
        topk_ids_va: fx.Int64,
        topk_w_va: fx.Int64,
        disp_send_idx_va: fx.Int64,
        disp_send_inv_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        send_grp_cnts_va: fx.Int64,
        send_buf_va: fx.Int64,
        ipc_me_va: fx.Int64,
        disp_pay_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        peer_disp_pay_tab_va: fx.Int64,
        handles_va: fx.Int64,
        ctrl_va: fx.Int64,
        err_va: fx.Int64,
        epoch_va: fx.Int64,
        peer_direct_comb_tab_va: fx.Int64,
        direct_comb_slot_bytes: fx.Int64,
        direct_comb_orig_row_off: fx.Int64,
        valid_rows_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        w_lo_i32: fx.Int32,
        w_hi_i32: fx.Int32,
        run_meta_i32: fx.Int32,
        ring_w_lo_i32: fx.Int32,
        ring_w_hi_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        if fx.const_expr(g_exp == 1):
            raw_wp = (valid_rows_i32 + fx.Int32(plan_block - 1)) // fx.Int32(plan_block)
            w_p = (raw_wp < fx.Int32(1)).select(
                fx.Int32(1),
                (raw_wp > fx.Int32(max_w_p)).select(fx.Int32(max_w_p), raw_wp),
            )
            r_per_raw = (valid_rows_i32 + w_p - fx.Int32(1)) // w_p
            rows_per_wg = (
                (r_per_raw + fx.Int32(plan_block - 1)) // fx.Int32(plan_block)
            ) * fx.Int32(plan_block)
            r_lo = w_lo_i32 * rows_per_wg
            r_hi_raw = w_hi_i32 * rows_per_wg
            r_hi = (r_hi_raw < valid_rows_i32).select(r_hi_raw, valid_rows_i32)
        else:
            r_lo = fx.Int32(0)
            r_hi = valid_rows_i32
        chunk_rows = (r_hi > r_lo).select(r_hi - r_lo, fx.Int32(0))
        raw_wgs = (chunk_rows + fx.Int32(3)) // fx.Int32(4)
        min_qp = fx.Int32(1) if fx.const_expr(inline_sdma) else fx.Int32(0)
        grid_qp = (raw_wgs < min_qp).select(
            min_qp,
            (raw_wgs > fx.Int32(cl.NUM_CUS * 2)).select(
                fx.Int32(cl.NUM_CUS * 2), raw_wgs
            ),
        )
        ring_off = (
            fx.Int32(0)
            if fx.const_expr(inline_sdma)
            else (ring_w_hi_i32 > ring_w_lo_i32).select(fx.Int32(world), fx.Int32(0))
        )
        meta_end = ring_off + (run_meta_i32 != fx.Int32(0)).select(
            fx.Int32(n_meta_wgs), fx.Int32(0)
        )
        tot_grid = meta_end + grid_qp
        eff_grid = (tot_grid > fx.Int32(0)).select(tot_grid, fx.Int32(1))
        _qp_meta_kernel(
            x_va,
            topk_ids_va,
            topk_w_va,
            disp_send_idx_va,
            disp_send_inv_va,
            disp_send_cnts_va,
            send_grp_cnts_va,
            send_buf_va,
            ipc_me_va,
            disp_pay_me_va,
            peer_ipc_tab_va,
            peer_disp_pay_tab_va,
            handles_va,
            ctrl_va,
            err_va,
            epoch_va,
            peer_direct_comb_tab_va,
            direct_comb_slot_bytes,
            direct_comb_orig_row_off,
            r_lo,
            r_hi,
            l_rows_i32,
            rank_i32,
            ring_off,
            meta_end,
            grid_qp,
            ring_w_lo_i32,
            ring_w_hi_i32,
        ).launch(grid=(eff_grid, 1, 1), block=(256, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


def _prepare_sparse_ep_dispatch(
    ctx,
    bundle: dict,
    xq_local: torch.Tensor | None,
    xs_local: torch.Tensor | None,
    x_bf16: torch.Tensor | None,
    xq_b: int,
    xs_b: int,
    topk_ids_local: torch.Tensor,
    topk_w_local: torch.Tensor,
    valid_rows: int,
    l_rows: int,
    g_exp: int,
    experts_per_disp_group: int,
    cur_stream: fx.Stream,
    unpack_meta: bool = True,
    direct_p2p_combine: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Zero-sync sparse EP dispatch: group-ordered pack, count exchange, and SDMA."""
    world = ctx.world
    rank = ctx.rank
    topk = ctx.topk

    ids_b = topk * 4
    w_b = topk * 4

    w_l_rows = world * l_rows
    ro_off = w_l_rows * (xq_b + xs_b + ids_b + w_b)

    use_fused_qp = (x_bf16 is not None) and (valid_rows > 0)
    bundle["ep_pack"](
        xq_local.data_ptr() if xq_local is not None else 0,
        xs_local.data_ptr() if xs_local is not None else 0,
        topk_ids_local.data_ptr(),
        topk_w_local.data_ptr(),
        ctx.ep_first_grp.data_ptr(),
        ctx.ep_plan_ws.data_ptr(),
        ctx.send_grp_cnts.data_ptr(),
        ctx.disp_send_cnts.data_ptr(),
        ctx.disp_send_idx.data_ptr(),
        ctx.disp_send_inv.data_ptr(),
        ctx.ep_pack_src_row.data_ptr(),
        ctx.ep_pack_dst_slot.data_ptr(),
        ctx.send_buf.data_ptr(),
        ctx.send_buf.data_ptr() + ro_off,
        valid_rows,
        l_rows,
        xq_b,
        xs_b,
        ids_b,
        w_b,
        1 if use_fused_qp else 0,
        stream=cur_stream,
    )
    if use_fused_qp:
        bundle["ep_quant_pack"](
            x_bf16.data_ptr(),
            topk_ids_local.data_ptr(),
            topk_w_local.data_ptr(),
            ctx.ep_pack_dst_slot.data_ptr(),
            ctx.send_buf.data_ptr(),
            valid_rows,
            l_rows,
            stream=cur_stream,
        )

    if unpack_meta:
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
            ctx.disp_pay_me_va,
            ctx.peer_ipc_tab.data_ptr(),
            ctx.peer_disp_pay_tab.data_ptr(),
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
            ctx.disp_pay_me_va,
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
    else:
        bundle["ep_send_merged"](
            ctx.send_buf.data_ptr(),
            ctx.disp_send_cnts.data_ptr(),
            ctx.send_grp_cnts.data_ptr(),
            ctx.ipc_me_va,
            ctx.disp_pay_me_va,
            ctx.peer_ipc_tab.data_ptr(),
            ctx.peer_disp_pay_tab.data_ptr(),
            ctx.sdma_handles_va,
            ctx.ctrl.data_ptr(),
            ctx.err_va,
            ctx.epoch_buf.data_ptr(),
            ctx.ep_pack_src_row.data_ptr(),
            ctx.peer_direct_comb_tab.data_ptr() if direct_p2p_combine else 0,
            ctx.direct_comb_slot_bytes if direct_p2p_combine else 0,
            ctx.direct_comb_orig_row_off if direct_p2p_combine else 0,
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
    return ids_recv, w_recv, w_l_rows


_PRECOMPILE_ANCHOR_TOKENS = (64, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)


def default_precompile_token_counts(
    min_tokens: int = 512,
    max_tokens: int = 8192,
) -> tuple[int, ...]:
    """Return representative ``t_global`` values covering every ``PipelineKey`` regime in ``[min_tokens, max_tokens]``."""
    lo = max(1, int(min_tokens))
    hi = max(lo, int(max_tokens))
    pts = [lo]
    for t in _PRECOMPILE_ANCHOR_TOKENS:
        if lo < t < hi:
            pts.append(t)
    if hi != lo:
        pts.append(hi)
    return tuple(pts)


def select_pipeline_key(
    ctx,
    *,
    t_global: int,
    input_sp: bool,
    output_sp: bool,
    a_dtype: str,
    w1_dtype: str,
    h_dtype: str,
    w2_dtype: str,
    p_dtype: str,
    wire_format: str,
    act: str,
    situ_beta1: float,
    situ_beta2: float,
    epi_mode: str,
    out_dtype: str,
    unit_offset_norm: bool,
    is_guinterleave: bool = False,
    x_is_bf16: bool = True,
) -> tuple[PipelineKey, bool, bool, int, bool]:
    """Select the exact ``PipelineKey`` and runtime routing flags for ``(ctx, t_global, ...)``."""
    world = ctx.world
    l_rows = cl.sp_owner_rows(t_global, world)

    p_hit = cl.p_hit_ep_group(ctx.num_experts_total, ctx.topk, ctx.ep_size)
    dense_mode = p_hit > 0.95
    dense_combine = dense_mode or (not input_sp)
    small_t_fused = t_global <= 1024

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
        is_guinterleave=is_guinterleave,
    )

    t_bucket = cl.t_bucket_for_tokens(t_global)

    env_direct_p2p = os.environ.get("GRAND_MOE_DIRECT_P2P_COMBINE", "")
    if env_direct_p2p == "0":
        use_direct_p2p = False
    else:
        # EP4 TP1 D4608 (Inkling-2-Small): one all-CU window + direct P2P combine beats the
        # windowed SDMA pipeline up to T_global=2048 for A4W4 (-2..-10%) and 3072 for A8W8
        # (-4..-7%); it loses beyond (A4W4 +2% at 3072, A8W8 +4% at 4096).
        ep4_small_t_p2p = (
            ctx.ep_size == 4
            and ctx.tp_size == 1
            and ctx.model_dim == 4608
            and t_global <= (3072 if a_dtype == "fp8" else 2048)
        )
        # EP8 TP1 D4608 A4W4: windowed INT4 + r13 (g_exp=6 + Progressive Phase 3) beats
        # direct P2P at T_global >= 16384 on real routing (-4.8% at 16K, -12.0%..-15.4% at 32K)
        # and at T_global >= 32768 on uniform routing (-4.2%..-5.5%). Keep A8W8 on direct P2P
        # for 31.5 dB FP8 combine and faster 2K..16K latency.
        ep8_win_a4w4 = (
            ctx.ep_size == 8
            and ctx.tp_size == 1
            and ctx.model_dim == 4608
            and a_dtype == "fp4"
            and t_global >= 16384
        )
        non_sp_small_t_p2p = (
            (not input_sp)
            and (not output_sp)
            and (ctx.ep_size > 1)
            and (t_global <= 4096)
            and (os.environ.get("GRAND_MOE_NONSP_DP2P", "1") != "0")
        )
        use_direct_p2p = (
            (world > 1)
            and (
                (ctx.ep_size >= 8 and not ep8_win_a4w4)
                or env_direct_p2p == "1"
                or ep4_small_t_p2p
                or non_sp_small_t_p2p
            )
            and (ctx.ep_size > 1)
            and (ctx.topk <= 8)
            and (epi_mode == "raw_bf16")
            and (out_dtype == "bf16")
            and ((input_sp and output_sp) or non_sp_small_t_p2p)
            and (not dense_mode)
            and (l_rows > 0)
            and (ctx.num_experts_total <= _msf.MAX_EXPERTS)
        )

    r13_all = _r13_all_default()
    req_g_exp = _parse_disp_grp_env()
    can_disp_grp = (
        (req_g_exp > 1)
        and (world > 1)
        and input_sp
        and (not dense_mode)
        and (not use_direct_p2p)
        and (not small_t_fused)
        and (t_global >= 8192)
        and (ctx.e_loc >= req_g_exp)
    )
    g_exp = req_g_exp if can_disp_grp else 1
    disp_group_sync = can_disp_grp

    situ_b4 = (
        act == "situ_glu"
        and float(situ_beta1) == 4.0
        and float(situ_beta2) > 0.0
        and os.environ.get("GRAND_MOE_SITU_B4", "1") != "0"
    )
    use_bm64 = (
        (not small_t_fused_lds_h)
        and (a_dtype == "fp8")
        and (w1_dtype == "fp8")
        and (w2_dtype == "fp8")
        and (ctx.i_loc >= 640)
        and (t_global * ctx.topk <= 48 * ctx.num_experts_total)
    )

    use_par_prologue = (
        _parse_bool_knob("GRAND_MOE_PAR_PROLOGUE", r13_all)
        and (world > 1)
        and input_sp
        and (not dense_mode)
        and (l_rows > 0)
        and (ctx.num_experts_total <= _msf.MAX_EXPERTS)
        and x_is_bf16
    )

    req_sm_mode = os.environ.get("GRAND_MOE_SMALL_M_MODE", "auto").strip()
    if req_sm_mode == "auto":
        if (
            use_direct_p2p
            and (not input_sp)
            and (not output_sp)
            and (ctx.ep_size >= 4)
            and (ctx.model_dim == 4608)
            and (t_global <= 1024)
        ):
            if a_dtype == "fp4" and w1_dtype == "fp4" and w2_dtype == "fp4":
                if t_global <= 256:
                    eff_sm_mode = "bm32_256_nt_g2bm64w"
                elif t_global <= 512:
                    eff_sm_mode = "bm64_256_nt_wn"
                else:
                    eff_sm_mode = "bm128_nt"
            elif a_dtype == "fp8" and w1_dtype == "fp8" and w2_dtype == "fp8":
                if t_global <= 256:
                    eff_sm_mode = "bm32_nt_g2bm64w"
                elif t_global <= 512:
                    eff_sm_mode = "bm64_nt_wn"
                else:
                    eff_sm_mode = "off"
            else:
                eff_sm_mode = "off"
        else:
            eff_sm_mode = "off"
    else:
        eff_sm_mode = (
            req_sm_mode
            if (
                req_sm_mode
                in (
                    "bm64_wn",
                    "bm64_nt_wn",
                    "bm64_256_nt_wn",
                    "bm128_nt",
                    "bm32_nt_g2bm64w",
                    "bm32_256_nt_g2bm64w",
                    "bm64_256_wn",
                    "bm64_128_wn",
                    "bm32",
                    "bm32_256",
                    "bm32_128",
                    "bm32_wn",
                    "bm32_256_wn",
                    "bm32_128_wn",
                )
                and use_direct_p2p
                and t_global <= 2048
            )
            else "off"
        )
    req_ag_mode = os.environ.get("GRAND_MOE_NONSP_AG_MODE", "cu_c8_ipc").strip()
    if req_ag_mode not in ("cu_c8_ipc", "cu_c8_fg", "sdma_1d"):
        req_ag_mode = "cu_c8_ipc"
    if (
        req_ag_mode == "cu_c8_fg"
        and (world * l_rows * ctx.model_dim * 2) > ctx.disp_slot_bytes
    ):
        req_ag_mode = "sdma_1d"
    eff_nonsp_ag_mode = (
        req_ag_mode if (use_direct_p2p and not output_sp) else "cu_c8_ipc"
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
        compress_ag_int4=False,
        fuse_w0_on_p1=False,
        is_guinterleave=is_guinterleave,
        t_bucket=t_bucket,
        trace_phases=(os.environ.get("GRAND_MOE_PHASE_TRACE", "0") == "1"),
        direct_p2p_combine=use_direct_p2p,
        use_bm64=use_bm64,
        situ_b4=situ_b4,
        pair_amax=os.environ.get("GRAND_MOE_PAIR_AMAX", "1") != "0",
        sp_pipe_red=_parse_bool_knob("GRAND_MOE_SP_PIPE_RED", r13_all),
        disp_group_sync=disp_group_sync,
        par_prologue=use_par_prologue,
        small_m_mode=eff_sm_mode,
        nonsp_ag_mode=eff_nonsp_ag_mode,
    )
    return key, use_direct_p2p, dense_mode, g_exp, use_par_prologue


def _preload_bundle(
    bundle: dict,
    key: PipelineKey,
    stream,
    *,
    include_nonsp_fused: bool = False,
) -> None:
    """Compile and eagerly load active FlyDSL launchers in ``bundle`` without launching."""
    names = ["build_tile_meta", "small_t_grandpipe", "grandpipe"]
    if key.ep_size > 1 and (not key.direct_p2p_combine) and (not key.input_sp):
        names.append("compact_ep_route")
    if include_nonsp_fused:
        names.append("nonsp_fused_preamble")
    if key.input_sp and (key.tp_size * key.ep_size) > 1:
        names.extend(
            [
                "wait_prev_epoch",
                "disp_ag",
                "disp_unpack_meta",
                "ep_pack",
                "ep_quant_pack",
                "ep_cnt_exch",
                "ep_send_sdma",
                "ep_send_merged",
                "ep_pack_plan_par",
                "ep_qp_meta_small",
                "ep_qp_meta_large",
                "ep_qp_g0",
                "ep_qp_meta_g",
            ]
        )
    for name in names:
        fn = bundle.get(name)
        preload_def = getattr(fn, "preload_default", None)
        if callable(preload_def):
            preload_def(stream=stream)


def precompile_grand_moe_pipelines(
    ctx,
    specs: list[dict] | tuple[dict, ...],
    *,
    device: torch.device | int | None = None,
) -> list[PipelineKey]:
    """Precompile and eagerly load all unique ``PipelineKey`` bundles across ``specs``.

    When ``ctx.world > 1`` and ``ctx.group`` is initialized, distinct cold keys are compiled in
    parallel across ranks (round-robin), synchronized via ``dist.barrier(ctx.group)``, and then
    loaded from the shared FlyDSL disk cache on the remaining ranks so live serving hits zero
    mid-run compile stalls.
    """
    import gc

    keys: list[PipelineKey] = []
    seen: set[PipelineKey] = set()
    include_nonsp_fused_by_key: dict[PipelineKey, bool] = {}
    need_dp2p_ipc = False

    for spec in specs:
        tok_counts = spec.get("token_counts") or default_precompile_token_counts()
        is_guinterleave = (
            spec.get("is_guinterleave")
            if "is_guinterleave" in spec
            else (spec.get("gate_mode", "separated") == "interleave")
        )
        for t_val in tok_counts:
            t_int = int(t_val)
            if t_int <= 0:
                continue
            key, use_dp2p, _, _, _ = select_pipeline_key(
                ctx,
                t_global=t_int,
                input_sp=bool(spec.get("input_sp", False)),
                output_sp=bool(spec.get("output_sp", False)),
                a_dtype=str(spec.get("a_dtype", "fp8")),
                w1_dtype=str(spec.get("w1_dtype", spec.get("a_dtype", "fp8"))),
                h_dtype=str(spec.get("h_dtype", "fp4")),
                w2_dtype=str(
                    spec.get(
                        "w2_dtype", spec.get("w1_dtype", spec.get("a_dtype", "fp8"))
                    )
                ),
                p_dtype=str(spec.get("p_dtype", "fp8")),
                wire_format=str(spec.get("wire_format", "int4")),
                act=str(spec.get("act", "situ_glu")),
                situ_beta1=float(spec.get("situ_beta1", 4.0)),
                situ_beta2=float(spec.get("situ_beta2", 25.0)),
                epi_mode=str(spec.get("epi_mode", "raw_bf16")),
                out_dtype=str(spec.get("out_dtype", "bf16")),
                unit_offset_norm=bool(spec.get("unit_offset_norm", False)),
                is_guinterleave=bool(is_guinterleave),
                x_is_bf16=bool(spec.get("x_is_bf16", True)),
            )
            if use_dp2p:
                need_dp2p_ipc = True
            if t_int <= 256 and not key.input_sp:
                include_nonsp_fused_by_key[key] = True
            if key not in seen:
                seen.add(key)
                keys.append(key)

    if not keys:
        return []
    if need_dp2p_ipc:
        ctx.ensure_direct_comb_ipc()

    target_dev = (
        ctx.device
        if device is None
        else (torch.device("cuda", device) if isinstance(device, int) else device)
    )
    cur_stream = _ts.current_stream_arg(target_dev)
    world = ctx.world
    rank = ctx.rank
    distributed = (
        (world > 1)
        and (ctx.group is not None)
        and dist.is_initialized()
        and (not torch.cuda.is_current_stream_capturing())
    )

    if distributed:
        own_keys = [k for i, k in enumerate(keys) if (i % world) == rank]
        own_set = set(own_keys)
        for key in own_keys:
            bundle = get_compiled_pipeline(key)
            _preload_bundle(
                bundle,
                key,
                cur_stream,
                include_nonsp_fused=include_nonsp_fused_by_key.get(key, False),
            )
        dist.barrier(group=ctx.group)
        for key in keys:
            if key in own_set:
                continue
            bundle = get_compiled_pipeline(key)
            _preload_bundle(
                bundle,
                key,
                cur_stream,
                include_nonsp_fused=include_nonsp_fused_by_key.get(key, False),
            )
        gc.collect()
        dist.barrier(group=ctx.group)
    else:
        for key in keys:
            bundle = get_compiled_pipeline(key)
            _preload_bundle(
                bundle,
                key,
                cur_stream,
                include_nonsp_fused=include_nonsp_fused_by_key.get(key, False),
            )
        gc.collect()

    return keys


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
    is_guinterleave: bool = False,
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

    w1_dtype = "fp8" if w1.dtype == torch.float8_e4m3fn else "fp4"
    w2_dtype = "fp8" if w2.dtype == torch.float8_e4m3fn else "fp4"

    key, use_direct_p2p, dense_mode, g_exp, use_par_prologue = select_pipeline_key(
        ctx,
        t_global=t_global,
        input_sp=input_sp,
        output_sp=output_sp,
        a_dtype=a_dtype,
        w1_dtype=w1_dtype,
        h_dtype=h_dtype,
        w2_dtype=w2_dtype,
        p_dtype=p_dtype,
        wire_format=wire_format,
        act=act,
        situ_beta1=situ_beta1,
        situ_beta2=situ_beta2,
        epi_mode=epi_mode,
        out_dtype=out_dtype,
        unit_offset_norm=unit_offset_norm,
        is_guinterleave=is_guinterleave,
        x_is_bf16=(x.dtype == torch.bfloat16),
    )
    if use_direct_p2p:
        ctx.ensure_direct_comb_ipc()

    cold_miss = key not in _PIPELINE_CACHE
    bundle = get_compiled_pipeline(key)
    cur_stream = _ts.current_stream_arg(x.device)

    # Synchronize ranks after cold-compiling a new PipelineKey bundle so multi-second
    # per-rank LLVM compile skew cannot cause peer-wait stalls on cross-rank transitions.
    # Never runs on warm calls or during CUDAGraph capture.
    if (
        cold_miss
        and (world > 1)
        and (ctx.group is not None)
        and dist.is_initialized()
        and (not torch.cuda.is_current_stream_capturing())
    ):
        _preload_bundle(
            bundle,
            key,
            cur_stream,
            include_nonsp_fused=(not input_sp and t_global <= 256),
        )
        dist.barrier(group=ctx.group)

    use_nonsp_fused_pre = (
        ("nonsp_fused_preamble" in bundle)
        and (not input_sp)
        and (x.dtype == torch.bfloat16)
        and (t_global > 0)
        and (t_global <= 256)
        and (os.environ.get("GRAND_MOE_NONSP_FUSED_PREAMBLE", "1") != "0")
    )

    # 1. Local input MX quantization (fused into ep_quant_pack or nonsp_fused_preamble for BF16)
    use_fused_ep_qp = (
        (world > 1)
        and input_sp
        and (not dense_mode)
        and (x.dtype == torch.bfloat16)
        and (valid_owner_rows > 0 or use_par_prologue)
    )
    if use_fused_ep_qp or use_nonsp_fused_pre:
        xq_local = None
        xs_local = None
        xq_b_local = ctx.model_dim // 2 if a_dtype == "fp4" else ctx.model_dim
        xs_b_local = ctx.model_dim // 32
    else:
        xq_local, xs_local = quantize_input_mx(x, a_dtype, x_scale=x_scale)
        xq_b_local = xq_local.shape[1]
        xs_b_local = xs_local.shape[1]
    topk_ids_i32 = topk_ids.to(torch.int32).contiguous()
    topk_w_f32 = topk_weights.to(torch.float32).contiguous()

    use_sparse_ipc_sort = (
        (world > 1)
        and input_sp
        and (not dense_mode)
        and (l_rows > 0)
        and (ctx.num_experts_total <= _msf.MAX_EXPERTS)
    )

    if use_nonsp_fused_pre:
        block_m_sort = bundle["block_m_sort"]
        bm_gemm1 = bundle["bm_gemm1"]
        max_m_padded = t_global * ctx.topk + ctx.e_loc * block_m_sort
        max_tiles_g1 = (max_m_padded + min(block_m_sort, bm_gemm1) - 1) // min(
            block_m_sort, bm_gemm1
        )
        m_partial_rows = t_global * ctx.topk
        call_args_va = (
            ctx.call_args_tab.data_ptr()
            if ("grandpipe" in bundle or "small_t_grandpipe" in bundle)
            else 0
        )
        bundle["nonsp_fused_preamble"](
            x.data_ptr(),
            topk_ids_i32.data_ptr(),
            topk_w_f32.data_ptr(),
            ctx.xq_recv_buf.data_ptr(),
            ctx.xs_recv_buf.data_ptr(),
            ctx.sorted_ids.data_ptr(),
            ctx.sorted_weights.data_ptr(),
            ctx.sorted_eids.data_ptr(),
            ctx.num_valid_ids.data_ptr(),
            ctx.mgroup_tab.data_ptr(),
            ctx.total_m_tiles_buf.data_ptr(),
            ctx.exp_tile_offs_g2.data_ptr(),
            ctx.active_exps_g2.data_ptr(),
            ctx.num_active_exps_g2.data_ptr(),
            ctx.g2_mgroup_tab.data_ptr(),
            ctx.total_g2_tiles_buf.data_ptr(),
            call_args_va,
            w1.data_ptr(),
            w1_scale.data_ptr(),
            w2.data_ptr(),
            w2_scale.data_ptr(),
            out.data_ptr(),
            out_scale.data_ptr() if out_scale is not None else 0,
            residual.data_ptr() if residual is not None else 0,
            residual_out.data_ptr() if residual_out is not None else 0,
            norm_weight.data_ptr() if norm_weight is not None else 0,
            t_global,
            l_rows,
            valid_owner_rows,
            m_partial_rows,
            max_tiles_g1,
            rank,
            ctx.ep_rank,
            1 if ctx.ep_size > 1 else 0,
            1 if p_dtype == "fp8" else 0,
            float(situ_beta1),
            float(situ_beta2),
            float(clamp_limit),
            float(eps),
            stream=cur_stream,
        )
    elif use_par_prologue:
        w_l_rows = world * l_rows
        xq_gemm1 = ctx.xq_recv_buf
        xs_gemm1 = ctx.xs_recv_buf
        t_in_gemm1 = w_l_rows

        block_m_sort = bundle["block_m_sort"]
        bm_gemm1 = bundle["bm_gemm1"]
        gemm2_bm = bundle["gemm2_bm"]
        c1_chunk_tiles = bundle["c1_chunk_tiles"]
        max_m_padded = t_in_gemm1 * ctx.topk + ctx.e_loc * block_m_sort
        sorted_ids = ctx.sorted_ids[:max_m_padded]
        sorted_weights = ctx.sorted_weights[:max_m_padded]
        sorted_eids = ctx.sorted_eids[
            : (max_m_padded + block_m_sort - 1) // block_m_sort
        ]
        max_tiles_g1 = (max_m_padded + min(block_m_sort, bm_gemm1) - 1) // min(
            block_m_sort, bm_gemm1
        )
        m_partial_rows = t_in_gemm1 * ctx.topk
        call_args_va = (
            ctx.call_args_tab.data_ptr()
            if ("grandpipe" in bundle or "small_t_grandpipe" in bundle)
            else 0
        )

        if g_exp == 1:
            max_w_p = 16 if world <= 4 else 8
            w_p_est = max(1, min(max_w_p, (valid_owner_rows + 511) // 512))
            chunks_ov = os.environ.get("GRAND_MOE_PAR_PROLOGUE_CHUNKS", "").strip()
            if chunks_ov:
                n_chunks_qp = 2 if (int(chunks_ov) >= 2 and w_p_est >= 4) else 1
            else:
                n_chunks_qp = 2 if w_p_est >= 8 else 1

            # 1. Multi-WG pack_plan (512t WGs: 1 WG/peer for T <= 2K, 8-16 WGs/peer for 16K/32K)
            bundle["ep_pack_plan_par"](
                topk_ids_i32.data_ptr(),
                ctx.send_grp_cnts.data_ptr(),
                ctx.disp_send_cnts.data_ptr(),
                ctx.disp_send_idx.data_ptr(),
                ctx.disp_send_inv.data_ptr(),
                ctx.ctrl.data_ptr(),
                ctx.epoch_buf.data_ptr(),
                valid_owner_rows,
                l_rows,
                stream=cur_stream,
            )

            # 2. Adaptive quant + direct self-write || concurrent 32-WG meta push || SDMA ring
            if n_chunks_qp == 2:
                w_mid = max(1, w_p_est // 4)
                bundle["ep_qp_meta_large"](
                    x.data_ptr(),
                    topk_ids_i32.data_ptr(),
                    topk_w_f32.data_ptr(),
                    ctx.disp_send_idx.data_ptr(),
                    ctx.disp_send_inv.data_ptr(),
                    ctx.disp_send_cnts.data_ptr(),
                    ctx.send_grp_cnts.data_ptr(),
                    ctx.send_buf.data_ptr(),
                    ctx.ipc_me_va,
                    ctx.disp_pay_me_va,
                    ctx.peer_ipc_tab.data_ptr(),
                    ctx.peer_disp_pay_tab.data_ptr(),
                    ctx.sdma_handles_va,
                    ctx.ctrl.data_ptr(),
                    ctx.err_va,
                    ctx.epoch_buf.data_ptr(),
                    ctx.peer_direct_comb_tab.data_ptr() if use_direct_p2p else 0,
                    ctx.direct_comb_slot_bytes if use_direct_p2p else 0,
                    ctx.direct_comb_orig_row_off if use_direct_p2p else 0,
                    valid_owner_rows,
                    l_rows,
                    rank,
                    0,
                    w_mid,
                    0,
                    0,
                    0,
                    stream=cur_stream,
                )
                bundle["ep_qp_meta_large"](
                    x.data_ptr(),
                    topk_ids_i32.data_ptr(),
                    topk_w_f32.data_ptr(),
                    ctx.disp_send_idx.data_ptr(),
                    ctx.disp_send_inv.data_ptr(),
                    ctx.disp_send_cnts.data_ptr(),
                    ctx.send_grp_cnts.data_ptr(),
                    ctx.send_buf.data_ptr(),
                    ctx.ipc_me_va,
                    ctx.disp_pay_me_va,
                    ctx.peer_ipc_tab.data_ptr(),
                    ctx.peer_disp_pay_tab.data_ptr(),
                    ctx.sdma_handles_va,
                    ctx.ctrl.data_ptr(),
                    ctx.err_va,
                    ctx.epoch_buf.data_ptr(),
                    ctx.peer_direct_comb_tab.data_ptr() if use_direct_p2p else 0,
                    ctx.direct_comb_slot_bytes if use_direct_p2p else 0,
                    ctx.direct_comb_orig_row_off if use_direct_p2p else 0,
                    valid_owner_rows,
                    l_rows,
                    rank,
                    w_mid,
                    w_p_est,
                    1,
                    0,
                    w_mid,
                    stream=cur_stream,
                )
                sort_handles_va = ctx.sdma_handles_va
                sdma_w_lo = w_mid
                sdma_w_hi = w_p_est
                sdma_wait_prev = 0
            else:
                bundle["ep_qp_meta_small"](
                    x.data_ptr(),
                    topk_ids_i32.data_ptr(),
                    topk_w_f32.data_ptr(),
                    ctx.disp_send_idx.data_ptr(),
                    ctx.disp_send_inv.data_ptr(),
                    ctx.disp_send_cnts.data_ptr(),
                    ctx.send_grp_cnts.data_ptr(),
                    ctx.send_buf.data_ptr(),
                    ctx.ipc_me_va,
                    ctx.disp_pay_me_va,
                    ctx.peer_ipc_tab.data_ptr(),
                    ctx.peer_disp_pay_tab.data_ptr(),
                    ctx.sdma_handles_va,
                    ctx.ctrl.data_ptr(),
                    ctx.err_va,
                    ctx.epoch_buf.data_ptr(),
                    ctx.peer_direct_comb_tab.data_ptr() if use_direct_p2p else 0,
                    ctx.direct_comb_slot_bytes if use_direct_p2p else 0,
                    ctx.direct_comb_orig_row_off if use_direct_p2p else 0,
                    valid_owner_rows,
                    l_rows,
                    rank,
                    0,
                    w_p_est,
                    1,
                    0,
                    0,
                    stream=cur_stream,
                )
                sort_handles_va = 0
                sdma_w_lo = 0
                sdma_w_hi = 0
                sdma_wait_prev = 0
        else:
            # g_exp > 1 composed parallel prologue:
            # 1. 2-pass multi-WG group-ordered plan (skip legacy pack_src_row/pack_dst_slot/ro_send)
            ids_b = ctx.topk * 4
            w_b = ctx.topk * 4
            bundle["ep_pack"](
                0,
                0,
                topk_ids_i32.data_ptr(),
                topk_w_f32.data_ptr(),
                ctx.ep_first_grp.data_ptr(),
                ctx.ep_plan_ws.data_ptr(),
                ctx.send_grp_cnts.data_ptr(),
                ctx.disp_send_cnts.data_ptr(),
                ctx.disp_send_idx.data_ptr(),
                ctx.disp_send_inv.data_ptr(),
                0,
                0,
                ctx.send_buf.data_ptr(),
                0,
                valid_owner_rows,
                l_rows,
                xq_b_local,
                xs_b_local,
                ids_b,
                w_b,
                1,
                stream=cur_stream,
            )
            # 2a. Chunk 0: quantize remote peers' G0 rows (AUX_NONE L2-coalesced; exit flushes L2)
            bundle["ep_qp_g0"](
                x.data_ptr(),
                ctx.disp_send_idx.data_ptr(),
                ctx.send_grp_cnts.data_ptr(),
                ctx.send_buf.data_ptr(),
                valid_owner_rows,
                l_rows,
                rank,
                stream=cur_stream,
            )
            # 2b. Chunk 1: ring G0 SDMA (PH_DISP_DATA[0]) || push g_exp counts + (ids, w)
            #     (PH_DISP_DATA[g_exp]) || quantize remaining remote G1..G{g_exp-1} + all self rows
            bundle["ep_qp_meta_g"](
                x.data_ptr(),
                topk_ids_i32.data_ptr(),
                topk_w_f32.data_ptr(),
                ctx.disp_send_idx.data_ptr(),
                ctx.disp_send_inv.data_ptr(),
                ctx.disp_send_cnts.data_ptr(),
                ctx.send_grp_cnts.data_ptr(),
                ctx.send_buf.data_ptr(),
                ctx.ipc_me_va,
                ctx.disp_pay_me_va,
                ctx.peer_ipc_tab.data_ptr(),
                ctx.peer_disp_pay_tab.data_ptr(),
                ctx.sdma_handles_va,
                ctx.ctrl.data_ptr(),
                ctx.err_va,
                ctx.epoch_buf.data_ptr(),
                0,
                0,
                0,
                valid_owner_rows,
                l_rows,
                rank,
                0,
                1,
                1,
                0,
                1,
                stream=cur_stream,
            )
            sort_handles_va = ctx.sdma_handles_va
            sdma_w_lo = 0
            sdma_w_hi = 0
            sdma_wait_prev = 0

        # 3. Parallel sort_count (+ concurrent SDMA tail ring) + folded scatter+tile_meta+disp_grp_tile_offs
        _msf.moe_sort_fast_ep_par(
            ipc_me_va=ctx.ipc_me_va,
            disp_pay_me_va=ctx.disp_pay_me_va,
            epoch_va=ctx.epoch_buf.data_ptr(),
            disp_peer_counts_va=ctx.disp_peer_counts.data_ptr(),
            disp_recv_order_va=ctx.disp_recv_order.data_ptr(),
            ep_hit_mask_va=ctx.ep_hit_mask.data_ptr(),
            tok_loc_excl_va=ctx.ep_tok_loc_excl.data_ptr(),
            tok_part_off_va=ctx.tok_part_off.data_ptr(),
            route_dst_row_va=ctx.route_dst_row.data_ptr(),
            err_va=ctx.err_va,
            sorted_token_ids=sorted_ids,
            sorted_weights=sorted_weights,
            sorted_expert_ids=sorted_eids,
            num_valid_ids=ctx.num_valid_ids,
            mgroup_tab_va=ctx.mgroup_tab.data_ptr(),
            total_m_tiles_va=ctx.total_m_tiles_buf.data_ptr(),
            exp_tile_offs_g2_va=ctx.exp_tile_offs_g2.data_ptr(),
            active_exps_g2_va=ctx.active_exps_g2.data_ptr(),
            num_active_exps_g2_va=ctx.num_active_exps_g2.data_ptr(),
            g2_mgroup_tab_va=ctx.g2_mgroup_tab.data_ptr(),
            total_g2_tiles_va=ctx.total_g2_tiles_buf.data_ptr(),
            call_args_tab_va=call_args_va,
            xq_va=xq_gemm1.data_ptr(),
            xs_va=xs_gemm1.data_ptr(),
            w1_va=w1.data_ptr(),
            w1s_va=w1_scale.data_ptr(),
            w2_va=w2.data_ptr(),
            w2s_va=w2_scale.data_ptr(),
            out_va=out.data_ptr(),
            out_scale_va=out_scale.data_ptr() if out_scale is not None else 0,
            residual_va=residual.data_ptr() if residual is not None else 0,
            residual_out_va=residual_out.data_ptr() if residual_out is not None else 0,
            norm_weight_va=norm_weight.data_ptr() if norm_weight is not None else 0,
            topk_ids_ca_va=topk_ids_i32.data_ptr(),
            disp_grp_tile_offs_va=ctx.disp_grp_tile_offs.data_ptr(),
            num_experts=ctx.num_experts_total,
            e_loc=ctx.e_loc,
            block_m=block_m_sort,
            bm_gemm1=bm_gemm1,
            gemm2_bm=gemm2_bm,
            c1_chunk_tiles=c1_chunk_tiles,
            topk=ctx.topk,
            world=world,
            rank=rank,
            l_rows=l_rows,
            t_global=t_global,
            valid_owner_rows=valid_owner_rows,
            valid_rows_per_rank=l_rows,
            m_partial_rows=m_partial_rows,
            max_tiles_g1=max_tiles_g1,
            xq_b=xq_b_local,
            xs_b=xs_b_local,
            use_route=1 if ctx.ep_size > 1 else 0,
            use_s8=1 if p_dtype == "fp8" else 0,
            situ_beta1=float(situ_beta1),
            situ_beta2=float(situ_beta2),
            clamp_limit=float(clamp_limit),
            eps_f32=float(eps),
            disp_slot0_off=ctx.disp_slot0_off,
            disp_slot_bytes=ctx.disp_slot_bytes,
            workspace=ctx.fast_sort_ws,
            local_expert_mask=ctx.local_expert_mask,
            wait_phase=cl.PH_DISP_DATA,
            wait_sub_idx=g_exp,
            read_ipc_counts=True,
            g_exp=g_exp,
            send_buf_va=ctx.send_buf.data_ptr(),
            send_grp_cnts_va=ctx.send_grp_cnts.data_ptr(),
            peer_ipc_tab_va=ctx.peer_ipc_tab.data_ptr(),
            peer_disp_pay_tab_va=ctx.peer_disp_pay_tab.data_ptr(),
            handles_va=sort_handles_va,
            ctrl_va=ctx.ctrl.data_ptr(),
            sdma_w_lo=sdma_w_lo,
            sdma_w_hi=sdma_w_hi,
            sdma_wait_prev=sdma_wait_prev,
            stream=cur_stream,
        )
    else:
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
                ctx.disp_pay_me_va,
                ctx.peer_ipc_tab.data_ptr(),
                ctx.peer_disp_pay_tab.data_ptr(),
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
                ctx.disp_pay_me_va,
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
            if output_sp and (not use_sparse_ipc_sort):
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
                x if use_fused_ep_qp else None,
                xq_b_local,
                xs_b_local,
                topk_ids_i32,
                topk_w_f32,
                valid_owner_rows,
                l_rows,
                g_exp,
                bundle["experts_per_disp_group"],
                cur_stream,
                unpack_meta=(not use_sparse_ipc_sort),
                direct_p2p_combine=use_direct_p2p,
            )
            xq_gemm1 = ctx.xq_recv_buf
            xs_gemm1 = ctx.xs_recv_buf

        # 3. MoE sorting (moe_sort_fast or moe_sorting_opus_fwd) + single-WG FlyDSL tile metadata + compact EP route index
        block_m_sort = bundle["block_m_sort"]
        max_m_padded = t_in_gemm1 * ctx.topk + ctx.e_loc * block_m_sort
        sorted_ids = ctx.sorted_ids[:max_m_padded]
        sorted_weights = ctx.sorted_weights[:max_m_padded]
        sorted_eids = ctx.sorted_eids[
            : (max_m_padded + block_m_sort - 1) // block_m_sort
        ]

        use_fast_sort = (
            (t_in_gemm1 > 0)
            and (ctx.num_experts_total <= _msf.MAX_EXPERTS)
            and (
                (
                    (ctx.ep_size == 1)
                    and (ctx.num_experts_total <= 256 or t_in_gemm1 >= 8192)
                )
                or (
                    (ctx.ep_size > 1)
                    and (not input_sp)
                    and (os.environ.get("GRAND_MOE_NONSP_FAST_SORT", "0") == "1")
                )
            )
        )
        if use_sparse_ipc_sort:
            _msf.moe_sort_fast_ep(
                ipc_me_va=ctx.ipc_me_va,
                disp_pay_me_va=ctx.disp_pay_me_va,
                epoch_va=ctx.epoch_buf.data_ptr(),
                disp_peer_counts_va=ctx.disp_peer_counts.data_ptr(),
                disp_recv_order_va=ctx.disp_recv_order.data_ptr(),
                ep_hit_mask_va=ctx.ep_hit_mask.data_ptr(),
                tok_part_off_va=ctx.tok_part_off.data_ptr(),
                route_dst_row_va=ctx.route_dst_row.data_ptr(),
                err_va=ctx.err_va,
                sorted_token_ids=sorted_ids,
                sorted_weights=sorted_weights,
                sorted_expert_ids=sorted_eids,
                num_valid_ids=ctx.num_valid_ids,
                num_experts=ctx.num_experts_total,
                block_m=block_m_sort,
                topk=ctx.topk,
                world=world,
                rank=rank,
                l_rows=l_rows,
                xq_b=xq_b_local,
                xs_b=xs_b_local,
                disp_slot0_off=ctx.disp_slot0_off,
                disp_slot_bytes=ctx.disp_slot_bytes,
                workspace=ctx.fast_sort_ws,
                local_expert_mask=ctx.local_expert_mask,
                wait_phase=cl.PH_DISP_DATA,
                wait_sub_idx=g_exp,
                read_ipc_counts=True,
                g_exp=g_exp,
            )
        elif use_fast_sort:
            _msf.moe_sort_fast(
                ids_gemm1,
                w_gemm1,
                sorted_ids,
                sorted_weights,
                sorted_eids,
                ctx.num_valid_ids,
                ctx.num_experts_total,
                block_m_sort,
                ctx.fast_sort_ws,
                local_expert_mask=ctx.local_expert_mask if ctx.ep_size > 1 else None,
            )
        else:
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

        bm_gemm1 = bundle["bm_gemm1"]
        max_tiles_g1 = (max_m_padded + min(block_m_sort, bm_gemm1) - 1) // min(
            block_m_sort, bm_gemm1
        )
        m_partial_rows = t_in_gemm1 * ctx.topk
        call_args_va = (
            ctx.call_args_tab.data_ptr()
            if ("grandpipe" in bundle or "small_t_grandpipe" in bundle)
            else 0
        )

        need_compact_route = (
            (ctx.ep_size > 1) and (not use_sparse_ipc_sort) and (not use_direct_p2p)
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
            ctx.ep_hit_mask.data_ptr() if need_compact_route else 0,
            t_in_gemm1 if need_compact_route else 0,
            call_args_va,
            xq_gemm1.data_ptr(),
            xs_gemm1.data_ptr(),
            w1.data_ptr(),
            w1_scale.data_ptr(),
            w2.data_ptr(),
            w2_scale.data_ptr(),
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
            xq_b_local,
            xs_b_local,
            rank,
            1 if ctx.ep_size > 1 else 0,
            1 if p_dtype == "fp8" else 0,
            float(situ_beta1),
            float(situ_beta2),
            float(clamp_limit),
            float(eps),
            topk_ids_i32.data_ptr(),
            ctx.disp_grp_tile_offs.data_ptr(),
            stream=cur_stream,
        )

        if need_compact_route:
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

    # 5 & 6 & 7. Unified single-launch GrandPipe (Schedule S or Schedule W)
    if "small_t_grandpipe" in bundle:
        bundle["small_t_grandpipe"](
            ctx.call_args_tab.data_ptr(),
            stream=cur_stream,
        )
        return
    bundle["grandpipe"](
        ctx.call_args_tab.data_ptr(),
        stream=cur_stream,
    )


_SP_HALO_CACHE: dict[tuple[int, int, int, int, int], Any] = {}


def _compile_sp_halo_exchange_kernel(
    world: int,
    model_dim: int,
    halo_rows: int,
    halo_slot0_off: int,
    halo_slot_bytes: int,
):
    """1-WG CU-P2P IPC boundary halo exchange for SP windows (S + halo_rows, model_dim).

    Matches SGLang's Inkling2 SP window convention bit-for-bit with zero NCCL:
    - rank 0 owns out[0 : valid_rows]; receives rank 1's first halo_rows into out[valid_rows : valid_rows + halo_rows].
    - rank r > 0 owns out[halo_rows : halo_rows + valid_rows]; receives rank r-1's last halo_rows into out[0 : halo_rows].
    """
    row_bytes = model_dim * 2
    halo_bytes = halo_rows * row_bytes
    n_v4 = halo_bytes // 16
    kname = (
        f"gm_sp_halo_W{world}_D{model_dim}_H{halo_rows}"
        f"_o{halo_slot0_off}_s{halo_slot_bytes}"
    )

    @flyc.kernel(name=kname, known_block_size=[cl.BLOCK_THREADS, 1, 1])
    def _halo_kernel(
        out_va: fx.Int64,
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        epoch_va: fx.Int64,
        err_va: fx.Int64,
        valid_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wave = tid >> fx.Int32(6)
        lane = tid & fx.Int32(63)

        # GrandPipe just incremented *epoch_va; use the completed call's epoch.
        epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va)) - fx.Int32(1)
        epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
        slot = epoch_i32 & fx.Int32(cl.HALO_SLOTS - 1)
        halo_off = fx.Int64(halo_slot0_off) + fx.Int64(slot) * fx.Int64(halo_slot_bytes)

        # 1. Push last halo_rows of own block to rank + 1 (if rank < world - 1).
        if rank_i32 < fx.Int32(world - 1):
            src_row = (rank_i32 == fx.Int32(0)).select(
                valid_rows_i32 - fx.Int32(halo_rows), valid_rows_i32
            )
            src_va = out_va + fx.Int64(src_row) * fx.Int64(row_bytes)
            dst_ipc_va = isa.agent_ld_u64(
                peer_ipc_tab_va + fx.Int64(rank_i32 + fx.Int32(1)) * fx.Int64(8)
            )
            src_rsrc = isa.buf_rsrc(src_va, fx.Int32(halo_bytes))
            dst_rsrc = isa.buf_rsrc(dst_ipc_va + halo_off, fx.Int32(halo_bytes))
            idx = tid
            while idx < fx.Int32(n_v4):
                v4 = isa.buf_load_v4i32(
                    src_rsrc, idx * fx.Int32(16), 0, aux=isa.AUX_SC1
                )
                isa.wait_vmcnt(0)
                isa.buf_store_v4i32(
                    v4, dst_rsrc, idx * fx.Int32(16), 0, aux=isa.AUX_SYS
                )
                idx = idx + fx.Int32(cl.BLOCK_THREADS)
            isa.wait_vmcnt(0)
            isa.s_barrier()
            if tid == fx.Int32(0):
                flag_off = fx.Int64(
                    cl.flag_byte_offset(cl.PH_DISP_CNT, cl.PH_SP_HALO_SUB_IDX, 0)
                ) + fx.Int64(rank_i32) * fx.Int64(8)
                isa.sys_st_u64(dst_ipc_va + flag_off, epoch_u64)

        # 2. Rank 1 also pushes first halo_rows of its own block to rank 0.
        if rank_i32 == fx.Int32(1):
            src_va0 = out_va + fx.Int64(halo_rows * row_bytes)
            dst_ipc0_va = isa.agent_ld_u64(peer_ipc_tab_va)
            src_rsrc0 = isa.buf_rsrc(src_va0, fx.Int32(halo_bytes))
            dst_rsrc0 = isa.buf_rsrc(dst_ipc0_va + halo_off, fx.Int32(halo_bytes))
            idx = tid
            while idx < fx.Int32(n_v4):
                v4 = isa.buf_load_v4i32(
                    src_rsrc0, idx * fx.Int32(16), 0, aux=isa.AUX_SC1
                )
                isa.wait_vmcnt(0)
                isa.buf_store_v4i32(
                    v4, dst_rsrc0, idx * fx.Int32(16), 0, aux=isa.AUX_SYS
                )
                idx = idx + fx.Int32(cl.BLOCK_THREADS)
            isa.wait_vmcnt(0)
            isa.s_barrier()
            if tid == fx.Int32(0):
                flag_off0 = fx.Int64(
                    cl.flag_byte_offset(cl.PH_DISP_CNT, cl.PH_SP_HALO_SUB_IDX, 1)
                )
                isa.sys_st_u64(dst_ipc0_va + flag_off0, epoch_u64)

        # 3. Wait for neighbor (rank 1 for rank 0; rank - 1 for rank > 0) and pull into local out.
        src_peer = (rank_i32 == fx.Int32(0)).select(fx.Int32(1), rank_i32 - fx.Int32(1))
        if wave == fx.Int32(0):
            sdma.wait_ipc_flags_sys(
                ipc_me_va,
                cl.PH_DISP_CNT,
                cl.PH_SP_HALO_SUB_IDX,
                rank_i32,
                epoch_i32,
                world,
                lane,
                err_va,
                include_self=False,
                active_peer_mask=fx.Int32(1) << src_peer,
            )
        isa.s_barrier()
        dst_row = (rank_i32 == fx.Int32(0)).select(valid_rows_i32, fx.Int32(0))
        local_dst_va = out_va + fx.Int64(dst_row) * fx.Int64(row_bytes)
        in_rsrc = isa.buf_rsrc(ipc_me_va + halo_off, fx.Int32(halo_bytes))
        out_rsrc = isa.buf_rsrc(local_dst_va, fx.Int32(halo_bytes))
        idx = tid
        while idx < fx.Int32(n_v4):
            v4 = isa.buf_load_v4i32(in_rsrc, idx * fx.Int32(16), 0, aux=isa.AUX_SYS)
            isa.wait_vmcnt(0)
            isa.buf_store_v4i32(v4, out_rsrc, idx * fx.Int32(16), 0, aux=isa.AUX_SC1)
            idx = idx + fx.Int32(cl.BLOCK_THREADS)
        isa.wait_vmcnt(0)

    @flyc.jit
    def _launch(
        out_va: fx.Int64,
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        epoch_va: fx.Int64,
        err_va: fx.Int64,
        valid_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _halo_kernel(
            out_va,
            ipc_me_va,
            peer_ipc_tab_va,
            epoch_va,
            err_va,
            valid_rows_i32,
            rank_i32,
        ).launch(grid=(1, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream)

    return isa.fast_launcher(_launch)


def run_sp_halo_exchange(
    ctx: Any,
    out: torch.Tensor,
    *,
    valid_rows: int,
    halo_rows: int,
) -> None:
    """Exchange SP boundary halo rows directly over GrandMoE's peer IPC arena (zero NCCL)."""
    if halo_rows <= 0 or ctx.world <= 1:
        return
    rk = (
        ctx.world,
        ctx.model_dim,
        halo_rows,
        ctx.halo_slot0_off,
        ctx.halo_slot_bytes,
    )
    fn = _SP_HALO_CACHE.get(rk)
    if fn is None:
        fn = _compile_sp_halo_exchange_kernel(*rk)
        _SP_HALO_CACHE[rk] = fn
    cur_stream = _ts.current_stream_arg(out.device)
    fn(
        out.data_ptr(),
        ctx.ipc_me_va,
        ctx.peer_ipc_tab.data_ptr(),
        ctx.epoch_buf.data_ptr(),
        ctx.err_va,
        int(valid_rows),
        int(ctx.rank),
        stream=cur_stream,
    )
