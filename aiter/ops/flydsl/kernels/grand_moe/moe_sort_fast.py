# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Standalone 2-launch non-stable FlyDSL MoE sorter (gfx950).

Matches the output ABI of ``aiter.moe_sorting_opus_fwd`` without zeroing
``moe_buf`` and without module-global mutable workspace state, making it
safe for multi-rank execution and ``CUDAGraph`` replay.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

import aiter.ops.flydsl.kernels.grand_moe.common_isa as isa
import aiter.ops.flydsl.kernels.grand_moe.ctrl_layout as cl
import aiter.ops.flydsl.kernels.grand_moe.sdma_device as sdma
from aiter.ops.flydsl.kernels import tensor_shim as _ts

BLOCK_THREADS = 256
MAX_EXPERTS = 1024
ROUTES_PER_WG_COUNT = 256
ROUTES_PER_WG_SCATTER = 1024

# Inclusive wave64 DPP prefix-scan steps: row_shr 1/2/4/8, row_bcast15, row_bcast31.
_WAVE_SCAN_DPP = (
    (0x111, 0xF, True),
    (0x112, 0xF, True),
    (0x114, 0xF, True),
    (0x118, 0xF, True),
    (0x142, 0xA, False),
    (0x143, 0xC, False),
)


def moe_sort_fast_workspace_numel(num_experts: int) -> int:
    """Return required ``int32`` element count for caller-owned ``workspace``."""
    if not (1 <= num_experts <= MAX_EXPERTS):
        raise ValueError(
            f"num_experts must be in [1, {MAX_EXPERTS}], got {num_experts}"
        )
    return 5 * num_experts + 2


def _gptr(addr_i64: fx.Int64, dtype=fx.Int32, alignment: int = 4):
    ptr_ty = fx.PointerType.get(dtype.ir_type, fx.AddressSpace.Global, alignment)
    return fx.inttoptr(ptr_ty, fx.Int64(addr_i64))


def _wave_incl_scan_i32(x: fx.Int32) -> fx.Int32:
    zero = fx.Int32(0).ir_value()
    cur = fx.Int32(x)
    for ctrl, row_mask, bound in _WAVE_SCAN_DPP:
        t = rocdl.update_dpp(T.i32, zero, cur.ir_value(), ctrl, row_mask, 0xF, bound)
        cur = cur + fx.Int32(t)
    return cur


@fx.struct
class _CountLds:
    hist: fx.Array[fx.Int32, MAX_EXPERTS, 16]
    local_mask: fx.Array[fx.Int32, MAX_EXPERTS, 16]
    peer_cnts: fx.Array[fx.Int32, 8, 16]
    wave_sums: fx.Array[fx.Int32, 4, 16]
    wave_mask_sums: fx.Array[fx.Int32, 4, 16]
    is_last: fx.Array[fx.Int32, 1, 16]


@fx.struct
class _ScatterLds:
    cnt: fx.Array[fx.Int32, MAX_EXPERTS, 16]
    off: fx.Array[fx.Int32, MAX_EXPERTS, 16]
    exp_cnts: fx.Array[fx.Int32, MAX_EXPERTS, 16]
    peer_cnts: fx.Array[fx.Int32, 8, 16]


@functools.lru_cache(maxsize=64)
def _compile_sort_kernels(
    num_experts: int,
    block_m: int,
    topk: int,
    has_mask: bool,
    ep_mode: bool = False,
    world: int = 1,
    disp_slot0_off: int = 0,
    disp_slot_bytes: int = 0,
    wait_phase: int = -1,
    wait_sub_idx: int = 0,
    read_ipc_counts: bool = False,
    g_exp: int = 1,
):
    if not (1 <= num_experts <= MAX_EXPERTS):
        raise ValueError(
            f"num_experts must be in [1, {MAX_EXPERTS}], got {num_experts}"
        )
    if block_m not in (32, 64):
        raise ValueError(f"block_m must be 32 or 64, got {block_m}")
    if not (1 <= topk <= 127):
        raise ValueError(f"topk must be in [1, 127], got {topk}")
    if ep_mode and not (1 <= world <= 8):
        raise ValueError(f"world must be in [1, 8], got {world}")

    e_padded = ((num_experts + BLOCK_THREADS - 1) // BLOCK_THREADS) * BLOCK_THREADS
    items = e_padded // BLOCK_THREADS
    bm_mask = ~(block_m - 1)
    bm_shift = 5 if block_m == 32 else 6

    ws_counts_off = 0
    ws_done_off = num_experts
    ws_offsets_off = num_experts + 1
    ws_cursors_off = 2 * num_experts + 2
    ws_exp_cnts_off = 3 * num_experts + 2
    ws_local_id_off = 4 * num_experts + 2

    ep_tag = (
        f"_ep_W{world}_wp{wait_phase}_{wait_sub_idx}_ic{int(read_ipc_counts)}_g{g_exp}"
        if ep_mode
        else ""
    )
    kcount_name = (
        f"moe_sort_fast_count_e{num_experts}_bm{block_m}_m{int(has_mask)}{ep_tag}"
    )
    kscatter_name = f"moe_sort_fast_scatter_e{num_experts}_bm{block_m}_k{topk}_m{int(has_mask)}{ep_tag}"

    @flyc.kernel(name=kcount_name, known_block_size=[BLOCK_THREADS, 1, 1])
    def _kcount(
        topk_ids_va: fx.Int64,
        mask_va: fx.Int64,
        ws_va: fx.Int64,
        num_valid_ids_va: fx.Int64,
        ipc_me_va: fx.Int64,
        disp_pay_me_va: fx.Int64,
        epoch_va: fx.Int64,
        disp_peer_counts_va: fx.Int64,
        disp_recv_order_va: fx.Int64,
        ep_hit_mask_va: fx.Int64,
        tok_part_off_va: fx.Int64,
        err_va: fx.Int64,
        total_routes: fx.Int32,
        t_tokens: fx.Int32,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        grid_x: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wg_x = fx.Int32(gpu.block_id("x"))

        lds = fx.SharedAllocator().allocate(_CountLds).peek()
        lds_hist = lds.hist.ptr
        lds_local_mask = lds.local_mask.ptr
        lds_peer_cnts = lds.peer_cnts.ptr
        lds_wave_sums = lds.wave_sums.ptr
        lds_wave_mask_sums = lds.wave_mask_sums.ptr
        lds_is_last = lds.is_last.ptr

        topk_ids_ptr = _gptr(topk_ids_va, fx.Int32)
        mask_ptr = _gptr(mask_va, fx.Int32)
        ws_ptr = _gptr(ws_va, fx.Int32)
        ws_counts_ptr = ws_ptr + ws_counts_off
        ws_done_ptr = ws_ptr + ws_done_off
        ws_offsets_ptr = ws_ptr + ws_offsets_off
        ws_cursors_ptr = ws_ptr + ws_cursors_off
        ws_exp_cnts_ptr = ws_ptr + ws_exp_cnts_off
        ws_local_id_ptr = ws_ptr + ws_local_id_off
        num_valid_ptr = _gptr(num_valid_ids_va, fx.Int32)

        for i in range_constexpr(items):
            e_init = tid + fx.Int32(i * BLOCK_THREADS)
            lds_hist[e_init] = fx.Int32(0)
            if ep_mode and has_mask and e_init < fx.Int32(num_experts):
                lds_local_mask[e_init] = mask_ptr[e_init]

        if ep_mode:
            epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
            if wait_phase >= 0 and world > 1:
                wave_in_wg = tid >> fx.Int32(6)
                lane_w = tid & fx.Int32(63)
                if wave_in_wg == fx.Int32(0):
                    sdma.wait_ipc_flags_sys(
                        ipc_me_va,
                        wait_phase,
                        wait_sub_idx,
                        rank_i32,
                        epoch_i32,
                        world,
                        lane_w,
                        err_va,
                        include_self=False,
                    )
            gpu.barrier()
            slot_i32 = epoch_i32 & fx.Int32(1)
            if tid < fx.Int32(world):
                if read_ipc_counts:
                    tot_b = fx.Int32(0)
                    for g_i in range_constexpr(g_exp):
                        c_pg = isa.sys_ld_u32(
                            ipc_me_va
                            + fx.Int64(cl.IPC_DISP_COUNTS_BASE)
                            + (
                                (fx.Int64(slot_i32) * fx.Int64(8) + fx.Int64(tid))
                                * fx.Int64(16)
                                + fx.Int64(g_i)
                            )
                            * fx.Int64(4)
                        )
                        tot_b = tot_b + c_pg
                    lds_peer_cnts[tid] = tot_b
                    if wg_x == fx.Int32(0):
                        isa.agent_st_u32(
                            disp_peer_counts_va + fx.Int64(tid) * fx.Int64(4), tot_b
                        )
                else:
                    lds_peer_cnts[tid] = isa.agent_ld_u32(
                        disp_peer_counts_va + fx.Int64(tid) * fx.Int64(4)
                    )
            gpu.barrier()

            w_l_rows = fx.Int64(world) * fx.Int64(l_rows_i32)
            disp_slot_va = (
                disp_pay_me_va
                + fx.Int64(disp_slot0_off)
                + fx.Int64(slot_i32) * fx.Int64(disp_slot_bytes)
            )
            ids_src_base = disp_slot_va + w_l_rows * fx.Int64(xq_b + xs_b)
            ro_src_base = ids_src_base + w_l_rows * fx.Int64(topk * 8)
            ids_rsrc = isa.buf_rsrc(ids_src_base, t_tokens * fx.Int32(topk * 4))
            ro_rsrc = isa.buf_rsrc(ro_src_base, t_tokens * fx.Int32(4))

            stride_r = grid_x * fx.Int32(BLOCK_THREADS)
            row = wg_x * fx.Int32(BLOCK_THREADS) + tid
            while row < t_tokens:
                b = row // l_rows_i32
                r_in_b = row % l_rows_i32
                lim = lds_peer_cnts[b]
                hit_mask = fx.Int32(0)
                if r_in_b < lim:
                    # One batch of system-coherent loads per row instead of
                    # topk + 1 serialized volatile round trips.
                    ids_row = []
                    if const_expr(topk % 4 == 0):
                        for q in range_constexpr(topk // 4):
                            v4_ids = isa.buf_load_v4i32(
                                ids_rsrc,
                                row * fx.Int32(topk * 4) + fx.Int32(q * 16),
                                0,
                                aux=isa.AUX_SYS,
                            )
                            for j in range_constexpr(4):
                                ids_row.append(fx.Int32(v4_ids[j]))
                    else:
                        for s in range_constexpr(topk):
                            ids_row.append(
                                isa.buf_load_i32(
                                    ids_rsrc,
                                    row * fx.Int32(topk * 4) + fx.Int32(s * 4),
                                    0,
                                    aux=isa.AUX_SYS,
                                )
                            )
                    ro_loc = isa.buf_load_i32(
                        ro_rsrc, row * fx.Int32(4), 0, aux=isa.AUX_SYS
                    )
                    isa.agent_st_u32(
                        disp_recv_order_va + fx.Int64(row) * fx.Int64(4),
                        b * l_rows_i32 + ro_loc,
                    )
                    for s in range_constexpr(topk):
                        e = ids_row[s]
                        if fx.Uint32(e) < fx.Uint32(num_experts):
                            is_loc = (
                                (lds_local_mask[e] != fx.Int32(0)) if has_mask else True
                            )
                            if is_loc:
                                fx.atomic_add(
                                    lds_hist + fx.Uint32(e),
                                    fx.Int32(1),
                                    syncscope="workgroup",
                                )
                                hit_mask = hit_mask | (fx.Int32(1) << fx.Int32(s))
                isa.agent_st_u32(ep_hit_mask_va + fx.Int64(row) * fx.Int64(4), hit_mask)
                row = row + stride_r
        else:
            gpu.barrier()
            stride = grid_x * fx.Int32(BLOCK_THREADS)
            idx = wg_x * fx.Int32(BLOCK_THREADS) + tid
            while idx < total_routes:
                e = topk_ids_ptr[idx]
                if fx.Uint32(e) < fx.Uint32(num_experts):
                    fx.atomic_add(
                        lds_hist + fx.Uint32(e), fx.Int32(1), syncscope="workgroup"
                    )
                idx = idx + stride
        gpu.barrier()

        for i in range_constexpr(items):
            e = tid + fx.Int32(i * BLOCK_THREADS)
            if e < fx.Int32(num_experts):
                c = lds_hist[e]
                if c > fx.Int32(0):
                    fx.atomic_add(ws_counts_ptr + e, c, syncscope="agent")

        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()

        if tid == fx.Int32(0):
            prev = fx.atomic_add(ws_done_ptr, fx.Int32(1), syncscope="agent")
            is_last_val = (prev + fx.Int32(1) == grid_x).select(
                fx.Int32(1), fx.Int32(0)
            )
            lds_is_last[0] = is_last_val
        gpu.barrier()

        if lds_is_last[0] != fx.Int32(0):
            cnts = []
            paddeds = []
            actives = []
            sum_padded = fx.Int32(0)
            sum_active = fx.Int32(0)
            e_base = tid * fx.Int32(items)

            for k in range_constexpr(items):
                e = e_base + fx.Int32(k)
                c = fx.Int32(0)
                act = fx.Int32(0)
                pad = fx.Int32(0)
                if e < fx.Int32(num_experts):
                    c = fx.atomic_xchg(
                        ws_counts_ptr + e, fx.Int32(0), syncscope="agent"
                    )
                    if has_mask:
                        m = mask_ptr[e]
                        act = (m != fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                        c = (act != fx.Int32(0)).select(c, fx.Int32(0))
                    else:
                        act = fx.Int32(1)
                    pad = (c + fx.Int32(block_m - 1)) & fx.Int32(bm_mask)
                cnts.append(c)
                paddeds.append(pad)
                actives.append(act)
                sum_padded = sum_padded + pad
                sum_active = sum_active + act

            wave_incl_pad = _wave_incl_scan_i32(sum_padded)
            wave_incl_act = _wave_incl_scan_i32(sum_active) if has_mask else fx.Int32(0)

            lane = tid & fx.Int32(63)
            wave = tid >> fx.Int32(6)
            if lane == fx.Int32(63):
                lds_wave_sums[wave] = wave_incl_pad
                if has_mask:
                    lds_wave_mask_sums[wave] = wave_incl_act
            gpu.barrier()

            wave_off_pad = fx.Int32(0)
            wave_off_act = fx.Int32(0)
            total_padded = fx.Int32(0)
            for w in range_constexpr(4):
                ws_w = lds_wave_sums[w]
                total_padded = total_padded + ws_w
                if fx.Int32(w) < wave:
                    wave_off_pad = wave_off_pad + ws_w
                    if has_mask:
                        wave_off_act = wave_off_act + lds_wave_mask_sums[w]

            cur_pad = wave_off_pad + wave_incl_pad - sum_padded
            cur_act = (
                (wave_off_act + wave_incl_act - sum_active) if has_mask else fx.Int32(0)
            )

            for k in range_constexpr(items):
                e = e_base + fx.Int32(k)
                if e < fx.Int32(num_experts):
                    ws_offsets_ptr[e] = cur_pad
                    ws_cursors_ptr[e] = cur_pad
                    ws_exp_cnts_ptr[e] = cnts[k]
                    ws_local_id_ptr[e] = cur_act if has_mask else e
                cur_pad = cur_pad + paddeds[k]
                if has_mask:
                    cur_act = cur_act + actives[k]

            if tid == fx.Int32(0):
                ws_offsets_ptr[num_experts] = total_padded
                num_valid_ptr[0] = total_padded
                num_valid_ptr[1] = t_tokens
                ws_done_ptr[0] = fx.Int32(0)
                if ep_mode:
                    isa.agent_st_u32(tok_part_off_va, fx.Int32(0))

            if ep_mode and t_tokens > fx.Int32(0):
                hb_rsrc = isa.buf_rsrc(ep_hit_mask_va, t_tokens * fx.Int32(4))
                running = fx.Int32(0)
                base_t = fx.Int32(0)
                while base_t < t_tokens:
                    t4 = base_t + tid * fx.Int32(4)
                    c0 = fx.Int32(0)
                    c1 = fx.Int32(0)
                    c2 = fx.Int32(0)
                    c3 = fx.Int32(0)
                    if t4 + fx.Int32(4) <= t_tokens:
                        v4_m = isa.buf_load_v4i32(
                            hb_rsrc, t4 * fx.Int32(4), 0, aux=isa.AUX_SC1
                        )
                        isa.wait_vmcnt(0)
                        c0 = isa.ctpop_i32(fx.Int32(v4_m[0]))
                        c1 = isa.ctpop_i32(fx.Int32(v4_m[1]))
                        c2 = isa.ctpop_i32(fx.Int32(v4_m[2]))
                        c3 = isa.ctpop_i32(fx.Int32(v4_m[3]))
                    else:
                        if t4 < t_tokens:
                            c0 = isa.ctpop_i32(
                                isa.agent_ld_u32(
                                    ep_hit_mask_va + fx.Int64(t4) * fx.Int64(4)
                                )
                            )
                        if (t4 + fx.Int32(1)) < t_tokens:
                            c1 = isa.ctpop_i32(
                                isa.agent_ld_u32(
                                    ep_hit_mask_va
                                    + fx.Int64(t4 + fx.Int32(1)) * fx.Int64(4)
                                )
                            )
                        if (t4 + fx.Int32(2)) < t_tokens:
                            c2 = isa.ctpop_i32(
                                isa.agent_ld_u32(
                                    ep_hit_mask_va
                                    + fx.Int64(t4 + fx.Int32(2)) * fx.Int64(4)
                                )
                            )
                        if (t4 + fx.Int32(3)) < t_tokens:
                            c3 = isa.ctpop_i32(
                                isa.agent_ld_u32(
                                    ep_hit_mask_va
                                    + fx.Int64(t4 + fx.Int32(3)) * fx.Int64(4)
                                )
                            )
                    c_tot = c0 + c1 + c2 + c3
                    c_incl = _wave_incl_scan_i32(c_tot)
                    if lane == fx.Int32(63):
                        lds_wave_sums[wave] = c_incl
                    gpu.barrier()
                    w_off = fx.Int32(0)
                    tot_blk = fx.Int32(0)
                    for w in range_constexpr(4):
                        ws_w = lds_wave_sums[w]
                        tot_blk = tot_blk + ws_w
                        if fx.Int32(w) < wave:
                            w_off = w_off + ws_w
                    p0 = running + w_off + (c_incl - c_tot)
                    s0 = p0 + c0
                    s1 = s0 + c1
                    s2 = s1 + c2
                    s3 = s2 + c3
                    if t4 < t_tokens:
                        isa.agent_st_u32(
                            tok_part_off_va + fx.Int64(t4 + fx.Int32(1)) * fx.Int64(4),
                            s0,
                        )
                    if (t4 + fx.Int32(1)) < t_tokens:
                        isa.agent_st_u32(
                            tok_part_off_va + fx.Int64(t4 + fx.Int32(2)) * fx.Int64(4),
                            s1,
                        )
                    if (t4 + fx.Int32(2)) < t_tokens:
                        isa.agent_st_u32(
                            tok_part_off_va + fx.Int64(t4 + fx.Int32(3)) * fx.Int64(4),
                            s2,
                        )
                    if (t4 + fx.Int32(3)) < t_tokens:
                        isa.agent_st_u32(
                            tok_part_off_va + fx.Int64(t4 + fx.Int32(4)) * fx.Int64(4),
                            s3,
                        )
                    running = running + tot_blk
                    gpu.barrier()
                    base_t = base_t + fx.Int32(BLOCK_THREADS * 4)

    @flyc.kernel(name=kscatter_name, known_block_size=[BLOCK_THREADS, 1, 1])
    def _kscatter(
        topk_ids_va: fx.Int64,
        topk_weights_va: fx.Int64,
        sorted_ids_va: fx.Int64,
        sorted_weights_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        ws_va: fx.Int64,
        disp_pay_me_va: fx.Int64,
        epoch_va: fx.Int64,
        disp_peer_counts_va: fx.Int64,
        ep_hit_mask_va: fx.Int64,
        tok_part_off_va: fx.Int64,
        route_dst_row_va: fx.Int64,
        total_routes: fx.Int32,
        t_tokens: fx.Int32,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        l_rows_i32: fx.Int32,
        grid_x: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wg_x = fx.Int32(gpu.block_id("x"))

        lds = fx.SharedAllocator().allocate(_ScatterLds).peek()
        lds_cnt = lds.cnt.ptr
        lds_off = lds.off.ptr
        lds_exc = lds.exp_cnts.ptr
        lds_peer_cnts = lds.peer_cnts.ptr

        topk_ids_ptr = _gptr(topk_ids_va, fx.Int32)
        topk_weights_ptr = _gptr(topk_weights_va, fx.Float32)
        sorted_ids_ptr = _gptr(sorted_ids_va, fx.Int32)
        sorted_weights_ptr = _gptr(sorted_weights_va, fx.Float32)
        sorted_eids_ptr = _gptr(sorted_eids_va, fx.Int32)
        route_dst_ptr = _gptr(route_dst_row_va, fx.Int32)

        ws_ptr = _gptr(ws_va, fx.Int32)
        ws_offsets_ptr = ws_ptr + ws_offsets_off
        ws_cursors_ptr = ws_ptr + ws_cursors_off
        ws_exp_cnts_ptr = ws_ptr + ws_exp_cnts_off
        ws_local_id_ptr = ws_ptr + ws_local_id_off

        ids_src_base = fx.Int64(0)
        w_src_base = fx.Int64(0)
        steps = ROUTES_PER_WG_SCATTER // BLOCK_THREADS
        # EP: each thread owns `steps` consecutive routes of one token, so its
        # ids/weights are one 16 B load each and the per-token metadata one load.
        vec_ep = ep_mode and steps == 4 and topk % steps == 0
        if const_expr(ep_mode):
            epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
            slot_i32 = epoch_i32 & fx.Int32(1)
            w_l_rows = fx.Int64(world) * fx.Int64(l_rows_i32)
            disp_slot_va = (
                disp_pay_me_va
                + fx.Int64(disp_slot0_off)
                + fx.Int64(slot_i32) * fx.Int64(disp_slot_bytes)
            )
            ids_src_base = disp_slot_va + w_l_rows * fx.Int64(xq_b + xs_b)
            w_src_base = ids_src_base + w_l_rows * fx.Int64(topk * 4)
            if const_expr(vec_ep):
                exc_rsrc = isa.buf_rsrc(
                    ws_va + fx.Int64(ws_exp_cnts_off * 4), num_experts * 4
                )
                exc_vals = []
                for i in range_constexpr(items):
                    exc_vals.append(
                        isa.buf_load_i32(
                            exc_rsrc, (tid + fx.Int32(i * BLOCK_THREADS)) * fx.Int32(4)
                        )
                    )
                r0_v = wg_x * fx.Int32(ROUTES_PER_WG_SCATTER) + tid * fx.Int32(steps)
                tok_v = r0_v // fx.Int32(topk)
                slot0_v = r0_v % fx.Int32(topk)
                ids_rsrc = isa.buf_rsrc(ids_src_base, total_routes * fx.Int32(4))
                w_rsrc = isa.buf_rsrc(w_src_base, total_routes * fx.Int32(4))
                tpo_rsrc = isa.buf_rsrc(
                    tok_part_off_va, (t_tokens + fx.Int32(1)) * fx.Int32(4)
                )
                hm_rsrc = isa.buf_rsrc(ep_hit_mask_va, t_tokens * fx.Int32(4))
                v_e = isa.buf_load_v4i32(
                    ids_rsrc, r0_v * fx.Int32(4), 0, aux=isa.AUX_SYS
                )
                v_w = isa.buf_load_v4i32(w_rsrc, r0_v * fx.Int32(4), 0, aux=isa.AUX_SYS)
                base_r_v = isa.buf_load_i32(
                    tpo_rsrc, tok_v * fx.Int32(4), 0, aux=isa.AUX_SC1
                )
                hmask_v = isa.buf_load_i32(
                    hm_rsrc, tok_v * fx.Int32(4), 0, aux=isa.AUX_SC1
                )
                for i in range_constexpr(items):
                    lds_exc[tid + fx.Int32(i * BLOCK_THREADS)] = exc_vals[i]
            if tid < fx.Int32(world):
                lds_peer_cnts[tid] = isa.agent_ld_u32(
                    disp_peer_counts_va + fx.Int64(tid) * fx.Int64(4)
                )
            gpu.barrier()

        wg_r_start = wg_x * fx.Int32(ROUTES_PER_WG_SCATTER)
        if wg_r_start < total_routes:
            for i in range_constexpr(items):
                lds_cnt[tid + fx.Int32(i * BLOCK_THREADS)] = fx.Int32(0)
            gpu.barrier()

            r_base = wg_r_start + tid

            saved_e = []
            saved_tok_slot = []
            saved_w = []
            saved_rank = []
            saved_valid = []
            saved_route_dst = []

            if const_expr(vec_ep):
                b_v = tok_v // l_rows_i32
                r_in_b_v = tok_v % l_rows_i32
                # Clamp LDS indices so the guards can be evaluated together.
                in_r = r0_v < total_routes
                b_c = in_r.select(b_v, fx.Int32(0))
                row_ok = in_r & (r_in_b_v < lds_peer_cnts[b_c])
                for step in range_constexpr(steps):
                    is_valid = fx.Int32(0)
                    e = fx.Int32(v_e[step])
                    tok_slot = fx.Int32(0)
                    w = fx.Float32(0.0)
                    rank = fx.Int32(0)
                    route_dst = fx.Int32(-1)
                    e_ok = fx.Uint32(e) < fx.Uint32(num_experts)
                    e_c = e_ok.select(e, fx.Int32(0))
                    if row_ok & e_ok & (lds_exc[e_c] > fx.Int32(0)):
                        slot = slot0_v + fx.Int32(step)
                        is_valid = fx.Int32(1)
                        tok_slot = (slot << fx.Int32(24)) | tok_v
                        w = fx.Int32(v_w[step]).bitcast(fx.Float32)
                        rank = fx.atomic_add(
                            lds_cnt + fx.Uint32(e),
                            fx.Int32(1),
                            syncscope="workgroup",
                        )
                        loc_r = isa.ctpop_i32(
                            hmask_v & ((fx.Int32(1) << slot) - fx.Int32(1))
                        )
                        route_dst = base_r_v + loc_r
                    saved_e.append(e)
                    saved_tok_slot.append(tok_slot)
                    saved_w.append(w)
                    saved_rank.append(rank)
                    saved_valid.append(is_valid)
                    saved_route_dst.append(route_dst)

            for step in range_constexpr(0 if vec_ep else steps):
                r = r_base + fx.Int32(step * BLOCK_THREADS)
                is_valid = fx.Int32(0)
                e = fx.Int32(0)
                tok_slot = fx.Int32(0)
                w = fx.Float32(0.0)
                rank = fx.Int32(0)
                route_dst = fx.Int32(-1)
                if r < total_routes:
                    if ep_mode:
                        tok = r // fx.Int32(topk)
                        slot = r % fx.Int32(topk)
                        b = tok // l_rows_i32
                        r_in_b = tok % l_rows_i32
                        if r_in_b < lds_peer_cnts[b]:
                            e = isa.sys_ld_u32(ids_src_base + fx.Int64(r) * fx.Int64(4))
                            if fx.Uint32(e) < fx.Uint32(num_experts):
                                if ws_exp_cnts_ptr[e] > fx.Int32(0):
                                    is_valid = fx.Int32(1)
                                    tok_slot = (slot << fx.Int32(24)) | tok
                                    w = isa.sys_ld_u32(
                                        w_src_base + fx.Int64(r) * fx.Int64(4)
                                    ).bitcast(fx.Float32)
                                    rank = fx.atomic_add(
                                        lds_cnt + fx.Uint32(e),
                                        fx.Int32(1),
                                        syncscope="workgroup",
                                    )
                                    base_r = isa.agent_ld_u32(
                                        tok_part_off_va + fx.Int64(tok) * fx.Int64(4)
                                    )
                                    hmask = isa.agent_ld_u32(
                                        ep_hit_mask_va + fx.Int64(tok) * fx.Int64(4)
                                    )
                                    loc_r = isa.ctpop_i32(
                                        hmask & ((fx.Int32(1) << slot) - fx.Int32(1))
                                    )
                                    route_dst = base_r + loc_r
                    else:
                        e = topk_ids_ptr[r]
                        if fx.Uint32(e) < fx.Uint32(num_experts):
                            ok = True
                            if has_mask:
                                ok = ws_exp_cnts_ptr[e] > fx.Int32(0)
                            if ok:
                                is_valid = fx.Int32(1)
                                tok = r // fx.Int32(topk)
                                slot = r % fx.Int32(topk)
                                tok_slot = (slot << fx.Int32(24)) | tok
                                w = topk_weights_ptr[r]
                                rank = fx.atomic_add(
                                    lds_cnt + fx.Uint32(e),
                                    fx.Int32(1),
                                    syncscope="workgroup",
                                )
                saved_e.append(e)
                saved_tok_slot.append(tok_slot)
                saved_w.append(w)
                saved_rank.append(rank)
                saved_valid.append(is_valid)
                saved_route_dst.append(route_dst)

            gpu.barrier()

            for i in range_constexpr(items):
                e = tid + fx.Int32(i * BLOCK_THREADS)
                if e < fx.Int32(num_experts):
                    c = lds_cnt[e]
                    if c > fx.Int32(0):
                        lds_off[e] = fx.atomic_add(
                            ws_cursors_ptr + e, c, syncscope="agent"
                        )
            gpu.barrier()

            for step in range_constexpr(steps):
                if saved_valid[step] != fx.Int32(0):
                    dst = lds_off[saved_e[step]] + saved_rank[step]
                    sorted_ids_ptr[dst] = saved_tok_slot[step]
                    sorted_weights_ptr[dst] = saved_w[step]
                    if ep_mode:
                        route_dst_ptr[dst] = saved_route_dst[step]

        sentinel = (fx.Int32(topk) << fx.Int32(24)) | t_tokens
        e_idx = wg_x
        while e_idx < fx.Int32(num_experts):
            if const_expr(vec_ep):
                cnt_e = lds_exc[e_idx]
            else:
                cnt_e = ws_exp_cnts_ptr[e_idx]
            # Issue the per-expert loads with the count instead of after it.
            exp_start = ws_offsets_ptr[e_idx]
            exp_end = ws_offsets_ptr[e_idx + fx.Int32(1)]
            local_e = ws_local_id_ptr[e_idx] if has_mask else e_idx
            if cnt_e > fx.Int32(0):
                pad_start = exp_start + cnt_e
                pad_len = exp_end - pad_start
                if tid < pad_len:
                    sorted_ids_ptr[pad_start + tid] = sentinel
                    sorted_weights_ptr[pad_start + tid] = fx.Float32(0.0)
                    if ep_mode:
                        route_dst_ptr[pad_start + tid] = fx.Int32(-1)
                blk_start = exp_start >> fx.Int32(bm_shift)
                nblks = (exp_end - exp_start) >> fx.Int32(bm_shift)
                b = tid
                while b < nblks:
                    sorted_eids_ptr[blk_start + b] = local_e
                    b = b + fx.Int32(BLOCK_THREADS)
            e_idx = e_idx + grid_x

    @flyc.jit
    def _launch_count(
        topk_ids_va: fx.Int64,
        mask_va: fx.Int64,
        ws_va: fx.Int64,
        num_valid_ids_va: fx.Int64,
        ipc_me_va: fx.Int64,
        disp_pay_me_va: fx.Int64,
        epoch_va: fx.Int64,
        disp_peer_counts_va: fx.Int64,
        disp_recv_order_va: fx.Int64,
        ep_hit_mask_va: fx.Int64,
        tok_part_off_va: fx.Int64,
        err_va: fx.Int64,
        total_routes: fx.Int32,
        t_tokens: fx.Int32,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        _kcount(
            topk_ids_va,
            mask_va,
            ws_va,
            num_valid_ids_va,
            ipc_me_va,
            disp_pay_me_va,
            epoch_va,
            disp_peer_counts_va,
            disp_recv_order_va,
            ep_hit_mask_va,
            tok_part_off_va,
            err_va,
            total_routes,
            t_tokens,
            xq_b,
            xs_b,
            l_rows_i32,
            rank_i32,
            grid_x,
        ).launch(grid=(grid_x, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream)

    @flyc.jit
    def _launch_scatter(
        topk_ids_va: fx.Int64,
        topk_weights_va: fx.Int64,
        sorted_ids_va: fx.Int64,
        sorted_weights_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        ws_va: fx.Int64,
        disp_pay_me_va: fx.Int64,
        epoch_va: fx.Int64,
        disp_peer_counts_va: fx.Int64,
        ep_hit_mask_va: fx.Int64,
        tok_part_off_va: fx.Int64,
        route_dst_row_va: fx.Int64,
        total_routes: fx.Int32,
        t_tokens: fx.Int32,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        l_rows_i32: fx.Int32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        _kscatter(
            topk_ids_va,
            topk_weights_va,
            sorted_ids_va,
            sorted_weights_va,
            sorted_eids_va,
            ws_va,
            disp_pay_me_va,
            epoch_va,
            disp_peer_counts_va,
            ep_hit_mask_va,
            tok_part_off_va,
            route_dst_row_va,
            total_routes,
            t_tokens,
            xq_b,
            xs_b,
            l_rows_i32,
            grid_x,
        ).launch(grid=(grid_x, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream)

    return _launch_count, _launch_scatter


def moe_sort_fast(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    sorted_weights: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    num_experts: int,
    block_m: int,
    workspace: torch.Tensor,
    local_expert_mask: torch.Tensor | None = None,
) -> None:
    """2-launch non-stable FlyDSL MoE sorter matching ``moe_sorting_opus_fwd``."""
    t_tokens = int(topk_ids.shape[0])
    topk = int(topk_ids.shape[1])
    total_routes = t_tokens * topk
    has_mask = local_expert_mask is not None

    req_ws = moe_sort_fast_workspace_numel(num_experts)
    if workspace.numel() < req_ws or workspace.dtype != torch.int32:
        raise ValueError(
            f"workspace must be int32 with >= {req_ws} elements, "
            f"got {workspace.dtype} with {workspace.numel()} elements"
        )

    launch_count, launch_scatter = _compile_sort_kernels(
        num_experts, block_m, topk, has_mask
    )

    grid_count = max(
        1, min(256, (total_routes + ROUTES_PER_WG_COUNT - 1) // ROUTES_PER_WG_COUNT)
    )
    grid_scatter = max(
        min(num_experts, 256),
        (total_routes + ROUTES_PER_WG_SCATTER - 1) // ROUTES_PER_WG_SCATTER,
    )
    stream = _ts.current_stream_arg(topk_ids.device)
    mask_va = local_expert_mask.data_ptr() if has_mask else 0

    launch_count(
        topk_ids.data_ptr(),
        mask_va,
        workspace.data_ptr(),
        num_valid_ids.data_ptr(),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        total_routes,
        t_tokens,
        0,
        0,
        0,
        0,
        grid_count,
        stream,
    )
    launch_scatter(
        topk_ids.data_ptr(),
        topk_weights.data_ptr(),
        sorted_token_ids.data_ptr(),
        sorted_weights.data_ptr(),
        sorted_expert_ids.data_ptr(),
        workspace.data_ptr(),
        0,
        0,
        0,
        0,
        0,
        0,
        total_routes,
        t_tokens,
        0,
        0,
        0,
        grid_scatter,
        stream,
    )


def moe_sort_fast_ep(
    *,
    ipc_me_va: int,
    disp_pay_me_va: int,
    epoch_va: int,
    disp_peer_counts_va: int,
    disp_recv_order_va: int,
    ep_hit_mask_va: int,
    tok_part_off_va: int,
    route_dst_row_va: int,
    err_va: int,
    sorted_token_ids: torch.Tensor,
    sorted_weights: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    num_experts: int,
    block_m: int,
    topk: int,
    world: int,
    rank: int,
    l_rows: int,
    xq_b: int,
    xs_b: int,
    disp_slot0_off: int,
    disp_slot_bytes: int,
    workspace: torch.Tensor,
    local_expert_mask: torch.Tensor,
    wait_phase: int = -1,
    wait_sub_idx: int = 0,
    read_ipc_counts: bool = False,
    g_exp: int = 1,
) -> None:
    """2-launch EP sorter folding disp_unpack_meta + compact_ep_route."""
    t_tokens = world * l_rows
    total_routes = t_tokens * topk

    req_ws = moe_sort_fast_workspace_numel(num_experts)
    if workspace.numel() < req_ws or workspace.dtype != torch.int32:
        raise ValueError(
            f"workspace must be int32 with >= {req_ws} elements, "
            f"got {workspace.dtype} with {workspace.numel()} elements"
        )

    launch_count, launch_scatter = _compile_sort_kernels(
        num_experts,
        block_m,
        topk,
        True,
        ep_mode=True,
        world=world,
        disp_slot0_off=disp_slot0_off,
        disp_slot_bytes=disp_slot_bytes,
        wait_phase=wait_phase,
        wait_sub_idx=wait_sub_idx,
        read_ipc_counts=read_ipc_counts,
        g_exp=g_exp,
    )

    grid_count = max(1, min(256, (t_tokens + 127) // 128))
    grid_scatter = max(
        min(num_experts, 256),
        (total_routes + ROUTES_PER_WG_SCATTER - 1) // ROUTES_PER_WG_SCATTER,
    )
    stream = _ts.current_stream_arg(sorted_token_ids.device)

    launch_count(
        0,
        local_expert_mask.data_ptr(),
        workspace.data_ptr(),
        num_valid_ids.data_ptr(),
        ipc_me_va,
        disp_pay_me_va,
        epoch_va,
        disp_peer_counts_va,
        disp_recv_order_va,
        ep_hit_mask_va,
        tok_part_off_va,
        err_va,
        total_routes,
        t_tokens,
        xq_b,
        xs_b,
        l_rows,
        rank,
        grid_count,
        stream,
    )
    launch_scatter(
        0,
        0,
        sorted_token_ids.data_ptr(),
        sorted_weights.data_ptr(),
        sorted_expert_ids.data_ptr(),
        workspace.data_ptr(),
        disp_pay_me_va,
        epoch_va,
        disp_peer_counts_va,
        ep_hit_mask_va,
        tok_part_off_va,
        route_dst_row_va,
        total_routes,
        t_tokens,
        xq_b,
        xs_b,
        l_rows,
        grid_scatter,
        stream,
    )
