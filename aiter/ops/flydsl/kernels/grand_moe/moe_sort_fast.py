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
_DEFAULT_STREAM = fx.Stream(None)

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


@functools.lru_cache(maxsize=64)
def _compile_sort_ep_par_kernels(
    num_experts: int,
    e_loc: int,
    block_m: int,
    bm_gemm1: int,
    gemm2_bm: int,
    c1_chunk_tiles: int,
    topk: int,
    world: int,
    disp_slot0_off: int,
    disp_slot_bytes: int,
    wait_phase: int,
    wait_sub_idx: int,
    read_ipc_counts: bool,
    g_exp: int,
):
    """Compile parallel-prologue EP sorter: parallel tok_part_off + folded tile_meta."""
    if not (1 <= num_experts <= MAX_EXPERTS):
        raise ValueError(
            f"num_experts must be in [1, {MAX_EXPERTS}], got {num_experts}"
        )
    if not (1 <= e_loc <= num_experts):
        raise ValueError(f"e_loc must be in [1, {num_experts}], got {e_loc}")
    if block_m not in (32, 64):
        raise ValueError(f"block_m must be 32 or 64, got {block_m}")
    if not (1 <= topk <= 127):
        raise ValueError(f"topk must be in [1, 127], got {topk}")
    if not (1 <= world <= 8):
        raise ValueError(f"world must be in [1, 8], got {world}")

    e_padded = ((num_experts + BLOCK_THREADS - 1) // BLOCK_THREADS) * BLOCK_THREADS
    items = e_padded // BLOCK_THREADS
    bm_mask = ~(block_m - 1)
    bm_shift = 5 if block_m == 32 else 6

    mg_rep = max(1, bm_gemm1 // block_m)
    mg_per_sort = max(1, block_m // bm_gemm1)
    g2_rep = max(1, gemm2_bm // block_m)
    g2_per_sort = max(1, block_m // gemm2_bm)
    e_loc_chunks = (e_loc + BLOCK_THREADS - 1) // BLOCK_THREADS
    experts_per_disp_group = (e_loc + g_exp - 1) // g_exp

    ws_counts_off = 0
    ws_done_off = num_experts
    ws_offsets_off = num_experts + 1
    ws_cursors_off = 2 * num_experts + 2
    ws_exp_cnts_off = 3 * num_experts + 2
    ws_local_id_off = 4 * num_experts + 2
    ws_blk_sums_off = 5 * num_experts + 2
    ws_blk_offs_off = 5 * num_experts + 258

    e_loc_p1 = e_loc + 1
    c1_arr_len = e_loc_p1 if c1_chunk_tiles > 0 else 1

    @fx.struct
    class _ScatterMetaLds:
        __annotations__ = {
            "cnt": fx.Array[fx.Int32, MAX_EXPERTS, 16],
            "off": fx.Array[fx.Int32, MAX_EXPERTS, 16],
            "exp_cnts": fx.Array[fx.Int32, MAX_EXPERTS, 16],
            "peer_cnts": fx.Array[fx.Int32, 8, 16],
            "m_counts": fx.Array[fx.Int32, e_loc, 16],
            "m_offs": fx.Array[fx.Int32, e_loc_p1, 16],
            "m_offs_g1": fx.Array[fx.Int32, e_loc_p1, 16],
            "m_offs_g2": fx.Array[fx.Int32, e_loc_p1, 16],
            "m_offs_c1": fx.Array[fx.Int32, c1_arr_len, 16],
            "m_act": fx.Array[fx.Int32, e_loc, 16],
            "m_scan_c": fx.Array[fx.Int32, 4, 16],
            "m_scan_a": fx.Array[fx.Int32, 4, 16],
            "m_scan_g1": fx.Array[fx.Int32, 4, 16],
            "m_scan_g2": fx.Array[fx.Int32, 4, 16],
            "m_scan_c1": fx.Array[fx.Int32, 4, 16],
        }

    kcount_name = (
        f"moe_sort_fast_count_par_e{num_experts}_el{e_loc}_bm{block_m}_k{topk}"
        f"_W{world}_wp{wait_phase}_{wait_sub_idx}_ic{int(read_ipc_counts)}_g{g_exp}"
    )
    kscatter_name = (
        f"moe_sort_fast_scatter_meta_par_e{num_experts}_el{e_loc}_bm{block_m}_k{topk}"
        f"_g1{bm_gemm1}_g2{gemm2_bm}_c1{c1_chunk_tiles}_W{world}_g{g_exp}"
    )

    @flyc.kernel(name=kcount_name, known_block_size=[BLOCK_THREADS, 1, 1])
    def _kcount_par(
        mask_va: fx.Int64,
        ws_va: fx.Int64,
        num_valid_ids_va: fx.Int64,
        ipc_me_va: fx.Int64,
        disp_pay_me_va: fx.Int64,
        epoch_va: fx.Int64,
        disp_peer_counts_va: fx.Int64,
        disp_recv_order_va: fx.Int64,
        ep_hit_mask_va: fx.Int64,
        tok_loc_excl_va: fx.Int64,
        tok_part_off_va: fx.Int64,
        err_va: fx.Int64,
        send_buf_va: fx.Int64,
        send_grp_cnts_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        peer_disp_pay_tab_va: fx.Int64,
        handles_va: fx.Int64,
        ctrl_va: fx.Int64,
        t_tokens: fx.Int32,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        block_rows: fx.Int32,
        grid_x: fx.Int32,
        sdma_w_lo: fx.Int32,
        sdma_w_hi: fx.Int32,
        sdma_wait_prev: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wg_x = fx.Int32(gpu.block_id("x"))
        lane = tid & fx.Int32(63)
        wave = tid >> fx.Int32(6)

        lds = fx.SharedAllocator().allocate(_CountLds).peek()
        epoch_i32 = isa._uni_i32(isa.agent_ld_u32(epoch_va))
        slot_i32 = epoch_i32 & fx.Int32(1)
        w_l_rows = fx.Int64(world) * fx.Int64(l_rows_i32)

        if wg_x >= grid_x:
            # Concurrent SDMA ring WGs (1 per peer) firing immediately after L2-flushed quant kernel.
            peer = wg_x - grid_x
            if (
                (peer < fx.Int32(world))
                & (peer != rank_i32)
                & (handles_va != fx.Int64(0))
            ):
                if (sdma_wait_prev != fx.Int32(0)) & (world > 1):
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
                    gpu.barrier()
                if tid == fx.Int32(0):
                    peer_ipc_va = isa.agent_ld_u64(
                        peer_ipc_tab_va + fx.Int64(peer) * fx.Int64(8)
                    )
                    peer_disp_pay_va = isa.agent_ld_u64(
                        peer_disp_pay_tab_va + fx.Int64(peer) * fx.Int64(8)
                    )
                    peer_slot_va = (
                        peer_disp_pay_va
                        + fx.Int64(disp_slot0_off)
                        + fx.Int64(slot_i32) * fx.Int64(disp_slot_bytes)
                    )
                    epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
                    xs_base_off = w_l_rows * fx.Int64(xq_b)
                    if const_expr(g_exp == 1):
                        ctrl_slot_va = ctrl_va + fx.Int64(slot_i32) * fx.Int64(
                            cl.CTRL_WORDS_PER_SLOT * 4
                        )
                        wg_off_va = ctrl_slot_va + fx.Int64(cl.CTRL_T2_PLAN_WG_OFF * 4)
                        slot_lo = isa.agent_ld_u32(
                            wg_off_va
                            + (fx.Int64(peer) * fx.Int64(64) + fx.Int64(sdma_w_lo))
                            * fx.Int64(4)
                        )
                        slot_hi = isa.agent_ld_u32(
                            wg_off_va
                            + (fx.Int64(peer) * fx.Int64(64) + fx.Int64(sdma_w_hi))
                            * fx.Int64(4)
                        )
                        cnt_s = slot_hi - slot_lo
                        grp_flag_va = (
                            peer_ipc_va
                            + fx.Int64(cl.flag_byte_offset(cl.PH_DISP_DATA, 0, 0))
                            + fx.Int64(rank_i32) * fx.Int64(8)
                        )
                        src_r = fx.Int64(peer) * fx.Int64(l_rows_i32) + fx.Int64(
                            slot_lo
                        )
                        dst_r = fx.Int64(rank_i32) * fx.Int64(l_rows_i32) + fx.Int64(
                            slot_lo
                        )
                        if cnt_s > fx.Int32(0):
                            sdma.sdma_put_batched_1d(
                                handles_va,
                                peer,
                                [
                                    (
                                        send_buf_va + src_r * fx.Int64(xq_b),
                                        peer_slot_va + dst_r * fx.Int64(xq_b),
                                        cnt_s * xq_b,
                                    ),
                                    (
                                        send_buf_va
                                        + xs_base_off
                                        + src_r * fx.Int64(xs_b),
                                        peer_slot_va
                                        + xs_base_off
                                        + dst_r * fx.Int64(xs_b),
                                        cnt_s * xs_b,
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
                    else:
                        row_off = isa.agent_ld_u32(
                            send_grp_cnts_va
                            + fx.Int64(peer) * fx.Int64(16) * fx.Int64(4)
                        )
                        for g in range_constexpr(1, g_exp):
                            cnt_pg = isa.agent_ld_u32(
                                send_grp_cnts_va
                                + (fx.Int64(peer) * fx.Int64(16) + fx.Int64(g))
                                * fx.Int64(4)
                            )
                            grp_flag_va = (
                                peer_ipc_va
                                + fx.Int64(cl.flag_byte_offset(cl.PH_DISP_DATA, g, 0))
                                + fx.Int64(rank_i32) * fx.Int64(8)
                            )
                            src_rg = fx.Int64(peer) * fx.Int64(l_rows_i32) + fx.Int64(
                                row_off
                            )
                            dst_rg = fx.Int64(rank_i32) * fx.Int64(
                                l_rows_i32
                            ) + fx.Int64(row_off)
                            if cnt_pg > fx.Int32(0):
                                sdma.sdma_put_batched_1d(
                                    handles_va,
                                    peer,
                                    [
                                        (
                                            send_buf_va + src_rg * fx.Int64(xq_b),
                                            peer_slot_va + dst_rg * fx.Int64(xq_b),
                                            cnt_pg * xq_b,
                                        ),
                                        (
                                            send_buf_va
                                            + xs_base_off
                                            + src_rg * fx.Int64(xs_b),
                                            peer_slot_va
                                            + xs_base_off
                                            + dst_rg * fx.Int64(xs_b),
                                            cnt_pg * xs_b,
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
                            row_off = row_off + cnt_pg
        else:
            lds_hist = lds.hist.ptr
            lds_local_mask = lds.local_mask.ptr
            lds_peer_cnts = lds.peer_cnts.ptr
            lds_wave_sums = lds.wave_sums.ptr
            lds_wave_mask_sums = lds.wave_mask_sums.ptr
            lds_is_last = lds.is_last.ptr

            mask_ptr = _gptr(mask_va, fx.Int32)
            ws_ptr = _gptr(ws_va, fx.Int32)
            ws_counts_ptr = ws_ptr + ws_counts_off
            ws_done_ptr = ws_ptr + ws_done_off
            ws_offsets_ptr = ws_ptr + ws_offsets_off
            ws_cursors_ptr = ws_ptr + ws_cursors_off
            ws_exp_cnts_ptr = ws_ptr + ws_exp_cnts_off
            ws_local_id_ptr = ws_ptr + ws_local_id_off
            ws_blk_sums_va = ws_va + fx.Int64(ws_blk_sums_off * 4)
            ws_blk_offs_va = ws_va + fx.Int64(ws_blk_offs_off * 4)
            num_valid_ptr = _gptr(num_valid_ids_va, fx.Int32)

            for i in range_constexpr(items):
                e_init = tid + fx.Int32(i * BLOCK_THREADS)
                lds_hist[e_init] = fx.Int32(0)
                if e_init < fx.Int32(num_experts):
                    lds_local_mask[e_init] = mask_ptr[e_init]

            if wait_phase >= 0 and world > 1:  # noqa: SIM102
                if wave == fx.Int32(0):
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
            gpu.barrier()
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

            disp_slot_va = (
                disp_pay_me_va
                + fx.Int64(disp_slot0_off)
                + fx.Int64(slot_i32) * fx.Int64(disp_slot_bytes)
            )
            ids_src_base = disp_slot_va + w_l_rows * fx.Int64(xq_b + xs_b)
            ids_rsrc = isa.buf_rsrc(ids_src_base, t_tokens * fx.Int32(topk * 4))

            # Contiguous per-WG token block -> in-WG local prefix scan + per-WG block sum.
            r_start = wg_x * block_rows
            r_end_raw = r_start + block_rows
            r_end = (r_end_raw < t_tokens).select(r_end_raw, t_tokens)
            wg_running = fx.Int32(0)
            base_r = r_start
            while base_r < r_end:
                row = base_r + tid
                in_r = row < r_end
                hit_mask = fx.Int32(0)
                if in_r:
                    b = row // l_rows_i32
                    r_in_b = row % l_rows_i32
                    lim = lds_peer_cnts[b]
                    if r_in_b < lim:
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
                        # Uniform dst_slot mapping in both g_exp==1 and g_exp>1 => ro_loc == r_in_b => ro_val == row.
                        isa.agent_st_u32(
                            disp_recv_order_va + fx.Int64(row) * fx.Int64(4), row
                        )
                        for s in range_constexpr(topk):
                            e = ids_row[s]
                            if fx.Uint32(e) < fx.Uint32(num_experts):  # noqa: SIM102
                                if lds_local_mask[e] != fx.Int32(0):
                                    fx.atomic_add(
                                        lds_hist + fx.Uint32(e),
                                        fx.Int32(1),
                                        syncscope="workgroup",
                                    )
                                    hit_mask = hit_mask | (fx.Int32(1) << fx.Int32(s))
                    isa.agent_st_u32(
                        ep_hit_mask_va + fx.Int64(row) * fx.Int64(4), hit_mask
                    )

                c_row = isa.ctpop_i32(hit_mask)
                c_incl = _wave_incl_scan_i32(c_row)
                if lane == fx.Int32(63):
                    lds_wave_sums[wave] = c_incl
                gpu.barrier()
                w_off_c = fx.Int32(0)
                chunk_tot = fx.Int32(0)
                for w_i in range_constexpr(4):
                    ws_w = lds_wave_sums[w_i]
                    chunk_tot = chunk_tot + ws_w
                    if fx.Int32(w_i) < wave:
                        w_off_c = w_off_c + ws_w
                if in_r:
                    isa.agent_st_u32(
                        tok_loc_excl_va + fx.Int64(row) * fx.Int64(4),
                        wg_running + w_off_c + (c_incl - c_row),
                    )
                wg_running = wg_running + chunk_tot
                gpu.barrier()
                base_r = base_r + fx.Int32(BLOCK_THREADS)

            if tid == fx.Int32(0):
                isa.agent_st_u32(
                    ws_blk_sums_va + fx.Int64(wg_x) * fx.Int64(4), wg_running
                )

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
                lds_is_last[0] = (prev + fx.Int32(1) == grid_x).select(
                    fx.Int32(1), fx.Int32(0)
                )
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
                        m = mask_ptr[e]
                        act = (m != fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                        c = (act != fx.Int32(0)).select(c, fx.Int32(0))
                        pad = (c + fx.Int32(block_m - 1)) & fx.Int32(bm_mask)
                    cnts.append(c)
                    paddeds.append(pad)
                    actives.append(act)
                    sum_padded = sum_padded + pad
                    sum_active = sum_active + act

                wave_incl_pad = _wave_incl_scan_i32(sum_padded)
                wave_incl_act = _wave_incl_scan_i32(sum_active)

                if lane == fx.Int32(63):
                    lds_wave_sums[wave] = wave_incl_pad
                    lds_wave_mask_sums[wave] = wave_incl_act
                gpu.barrier()

                wave_off_pad = fx.Int32(0)
                wave_off_act = fx.Int32(0)
                total_padded = fx.Int32(0)
                for w_i in range_constexpr(4):
                    ws_w = lds_wave_sums[w_i]
                    total_padded = total_padded + ws_w
                    if fx.Int32(w_i) < wave:
                        wave_off_pad = wave_off_pad + ws_w
                        wave_off_act = wave_off_act + lds_wave_mask_sums[w_i]

                cur_pad = wave_off_pad + wave_incl_pad - sum_padded
                cur_act = wave_off_act + wave_incl_act - sum_active

                for k in range_constexpr(items):
                    e = e_base + fx.Int32(k)
                    if e < fx.Int32(num_experts):
                        ws_offsets_ptr[e] = cur_pad
                        ws_cursors_ptr[e] = cur_pad
                        ws_exp_cnts_ptr[e] = cnts[k]
                        ws_local_id_ptr[e] = cur_act
                    cur_pad = cur_pad + paddeds[k]
                    cur_act = cur_act + actives[k]

                if tid == fx.Int32(0):
                    ws_offsets_ptr[num_experts] = total_padded
                    num_valid_ptr[0] = total_padded
                    num_valid_ptr[1] = t_tokens
                    ws_done_ptr[0] = fx.Int32(0)
                    isa.agent_st_u32(tok_part_off_va, fx.Int32(0))

                gpu.barrier()

                # Single-step 256-thread scan of per-WG hit block sums.
                s_val = (
                    isa.agent_ld_u32(ws_blk_sums_va + fx.Int64(tid) * fx.Int64(4))
                    if tid < grid_x
                    else fx.Int32(0)
                )
                s_incl = _wave_incl_scan_i32(s_val)
                if lane == fx.Int32(63):
                    lds_wave_sums[wave] = s_incl
                gpu.barrier()
                w_off_s = fx.Int32(0)
                tot_hits = fx.Int32(0)
                for w_i in range_constexpr(4):
                    ws_w = lds_wave_sums[w_i]
                    tot_hits = tot_hits + ws_w
                    if fx.Int32(w_i) < wave:
                        w_off_s = w_off_s + ws_w
                if tid < grid_x:
                    isa.agent_st_u32(
                        ws_blk_offs_va + fx.Int64(tid) * fx.Int64(4),
                        w_off_s + s_incl - s_val,
                    )
                if tid == fx.Int32(0):
                    isa.agent_st_u32(
                        tok_part_off_va + fx.Int64(t_tokens) * fx.Int64(4), tot_hits
                    )
                rocdl.s_waitcnt(vmcnt=0)

    @flyc.kernel(name=kscatter_name, known_block_size=[BLOCK_THREADS, 1, 1])
    def _kscatter_meta_par(
        mask_va: fx.Int64,
        sorted_ids_va: fx.Int64,
        sorted_weights_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        ws_va: fx.Int64,
        disp_pay_me_va: fx.Int64,
        epoch_va: fx.Int64,
        disp_peer_counts_va: fx.Int64,
        ep_hit_mask_va: fx.Int64,
        tok_loc_excl_va: fx.Int64,
        tok_part_off_va: fx.Int64,
        route_dst_row_va: fx.Int64,
        mgroup_tab_va: fx.Int64,
        total_m_tiles_va: fx.Int64,
        exp_tile_offs_g2_va: fx.Int64,
        active_exps_g2_va: fx.Int64,
        num_active_exps_g2_va: fx.Int64,
        g2_mgroup_tab_va: fx.Int64,
        total_g2_tiles_va: fx.Int64,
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
        topk_ids_ca_va: fx.Int64,
        disp_grp_tile_offs_va: fx.Int64,
        total_routes: fx.Int32,
        t_tokens: fx.Int32,
        t_global_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        m_partial_rows_i32: fx.Int32,
        max_tiles_g1_i32: fx.Int32,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        use_route_i32: fx.Int32,
        use_s8_i32: fx.Int32,
        situ_beta1: fx.Float32,
        situ_beta2: fx.Float32,
        clamp_limit: fx.Float32,
        eps_f32: fx.Float32,
        block_rows: fx.Int32,
        grid_x: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wg_x = fx.Int32(gpu.block_id("x"))
        lane = tid & fx.Int32(63)
        wave = tid >> fx.Int32(6)

        lds = fx.SharedAllocator().allocate(_ScatterMetaLds).peek()
        ws_ptr = _gptr(ws_va, fx.Int32)
        ws_offsets_ptr = ws_ptr + ws_offsets_off
        ws_cursors_ptr = ws_ptr + ws_cursors_off
        ws_exp_cnts_ptr = ws_ptr + ws_exp_cnts_off
        ws_local_id_ptr = ws_ptr + ws_local_id_off
        ws_blk_offs_va = ws_va + fx.Int64(ws_blk_offs_off * 4)

        if wg_x == grid_x:
            # Dedicated concurrent WG: build tile_meta directly from ws_exp_cnts + call_args_tab.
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
                    call_args_tab_va + fx.Int64(cl.CA_RESIDUAL_OUT * 8),
                    residual_out_va,
                )
                isa.agent_st_u64(
                    call_args_tab_va + fx.Int64(cl.CA_NORM_WEIGHT * 8), norm_weight_va
                )
                isa.agent_st_u32(call_args_tab_va + fx.Int64(cl.CA_T_IN * 8), t_tokens)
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
                    valid_rows_per_rank_i32,
                )
                isa.agent_st_u32(
                    call_args_tab_va + fx.Int64(cl.CA_M_PARTIAL_ROWS * 8),
                    m_partial_rows_i32,
                )
                isa.agent_st_u32(
                    call_args_tab_va + fx.Int64(cl.CA_MAX_TILES_G1 * 8),
                    max_tiles_g1_i32,
                )
                isa.agent_st_u32(call_args_tab_va + fx.Int64(cl.CA_XQ_B * 8), xq_b)
                isa.agent_st_u32(call_args_tab_va + fx.Int64(cl.CA_XS_B * 8), xs_b)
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
                    call_args_tab_va + fx.Int64(cl.CA_TOPK_IDS * 8), topk_ids_ca_va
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

            lds_m_counts = lds.m_counts.ptr
            lds_m_offs = lds.m_offs.ptr
            lds_m_offs_g1 = lds.m_offs_g1.ptr
            lds_m_offs_g2 = lds.m_offs_g2.ptr
            lds_m_offs_c1 = lds.m_offs_c1.ptr
            lds_m_act = lds.m_act.ptr
            lds_m_scan_c = lds.m_scan_c.ptr
            lds_m_scan_a = lds.m_scan_a.ptr
            lds_m_scan_g1 = lds.m_scan_g1.ptr
            lds_m_scan_g2 = lds.m_scan_g2.ptr
            lds_m_scan_c1 = lds.m_scan_c1.ptr

            mask_ptr = _gptr(mask_va, fx.Int32)
            idx_z = tid
            while idx_z < fx.Int32(e_loc):
                lds_m_counts[idx_z] = fx.Int32(0)
                idx_z = idx_z + fx.Int32(BLOCK_THREADS)
            gpu.barrier()

            for i in range_constexpr(items):
                e = tid + fx.Int32(i * BLOCK_THREADS)
                if e < fx.Int32(num_experts):  # noqa: SIM102
                    if mask_ptr[e] != fx.Int32(0):
                        c_e = ws_exp_cnts_ptr[e]
                        le = ws_local_id_ptr[e]
                        lds_m_counts[le] = (c_e + fx.Int32(block_m - 1)) >> fx.Int32(
                            bm_shift
                        )
            gpu.barrier()

            carry_c = fx.Int32(0)
            carry_a = fx.Int32(0)
            carry_g1 = fx.Int32(0)
            carry_g2 = fx.Int32(0)
            carry_c1 = fx.Int32(0)
            for ch in range_constexpr(e_loc_chunks):
                le_idx = fx.Int32(ch * BLOCK_THREADS) + tid
                in_e = le_idx < fx.Int32(e_loc)
                c_val = lds_m_counts[le_idx] if in_e else fx.Int32(0)
                a_val = (c_val > fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                g1_val = (
                    ((c_val + fx.Int32(mg_rep - 1)) // fx.Int32(mg_rep))
                    if const_expr(bm_gemm1 > block_m)
                    else (c_val * fx.Int32(mg_per_sort))
                )
                g2_val = (
                    ((c_val + fx.Int32(g2_rep - 1)) // fx.Int32(g2_rep))
                    if const_expr(gemm2_bm > block_m)
                    else (c_val * fx.Int32(g2_per_sort))
                )
                c1_val = (
                    (
                        (g2_val + fx.Int32(c1_chunk_tiles - 1))
                        // fx.Int32(c1_chunk_tiles)
                    )
                    if const_expr(c1_chunk_tiles > 0)
                    else fx.Int32(0)
                )
                c_incl = _wave_incl_scan_i32(c_val)
                a_incl = _wave_incl_scan_i32(a_val)
                g1_incl = _wave_incl_scan_i32(g1_val)
                g2_incl = _wave_incl_scan_i32(g2_val)
                c1_incl = (
                    _wave_incl_scan_i32(c1_val)
                    if const_expr(c1_chunk_tiles > 0)
                    else fx.Int32(0)
                )
                if lane == fx.Int32(63):
                    lds_m_scan_c[wave] = c_incl
                    lds_m_scan_a[wave] = a_incl
                    lds_m_scan_g1[wave] = g1_incl
                    lds_m_scan_g2[wave] = g2_incl
                    if const_expr(c1_chunk_tiles > 0):
                        lds_m_scan_c1[wave] = c1_incl
                gpu.barrier()
                w_off_c = fx.Int32(0)
                w_off_a = fx.Int32(0)
                w_off_g1 = fx.Int32(0)
                w_off_g2 = fx.Int32(0)
                w_off_c1 = fx.Int32(0)
                tot_c = fx.Int32(0)
                tot_a = fx.Int32(0)
                tot_g1 = fx.Int32(0)
                tot_g2 = fx.Int32(0)
                tot_c1 = fx.Int32(0)
                for w_i in range_constexpr(4):
                    sc = lds_m_scan_c[w_i]
                    sa = lds_m_scan_a[w_i]
                    sg1 = lds_m_scan_g1[w_i]
                    sg2 = lds_m_scan_g2[w_i]
                    tot_c = tot_c + sc
                    tot_a = tot_a + sa
                    tot_g1 = tot_g1 + sg1
                    tot_g2 = tot_g2 + sg2
                    if const_expr(c1_chunk_tiles > 0):
                        sc1 = lds_m_scan_c1[w_i]
                        tot_c1 = tot_c1 + sc1
                    if fx.Int32(w_i) < wave:
                        w_off_c = w_off_c + sc
                        w_off_a = w_off_a + sa
                        w_off_g1 = w_off_g1 + sg1
                        w_off_g2 = w_off_g2 + sg2
                        if const_expr(c1_chunk_tiles > 0):
                            w_off_c1 = w_off_c1 + lds_m_scan_c1[w_i]
                c_excl = (c_incl - c_val) + w_off_c + carry_c
                a_excl = (a_incl - a_val) + w_off_a + carry_a
                g1_excl = (g1_incl - g1_val) + w_off_g1 + carry_g1
                g2_excl = (g2_incl - g2_val) + w_off_g2 + carry_g2
                c1_excl = (
                    (c1_incl - c1_val) + w_off_c1 + carry_c1
                    if const_expr(c1_chunk_tiles > 0)
                    else fx.Int32(0)
                )
                if in_e:
                    lds_m_offs[le_idx] = c_excl
                    lds_m_offs_g1[le_idx] = g1_excl
                    lds_m_offs_g2[le_idx] = g2_excl
                    if const_expr(c1_chunk_tiles > 0):
                        lds_m_offs_c1[le_idx] = c1_excl
                    if a_val != fx.Int32(0):
                        lds_m_act[a_excl] = le_idx
                carry_c = carry_c + tot_c
                carry_a = carry_a + tot_a
                carry_g1 = carry_g1 + tot_g1
                carry_g2 = carry_g2 + tot_g2
                if const_expr(c1_chunk_tiles > 0):
                    carry_c1 = carry_c1 + tot_c1
                gpu.barrier()

            if tid == fx.Int32(0):
                lds_m_offs[e_loc] = carry_c
                lds_m_offs_g1[e_loc] = carry_g1
                lds_m_offs_g2[e_loc] = carry_g2
                if const_expr(c1_chunk_tiles > 0):
                    lds_m_offs_c1[e_loc] = carry_c1
                isa.agent_st_u32(num_active_exps_g2_va, carry_a)
                isa.agent_st_u32(total_m_tiles_va, carry_g1)
                isa.agent_st_u32(
                    total_g2_tiles_va,
                    carry_c1 if const_expr(c1_chunk_tiles > 0) else carry_g2,
                )
                if const_expr(g_exp > 1):  # noqa: SIM102
                    if disp_grp_tile_offs_va != fx.Int64(0):
                        for g_i in range_constexpr(g_exp + 1):
                            e_b = min(g_i * experts_per_disp_group, e_loc)
                            t_b = lds_m_offs_g1[e_b]
                            isa.agent_st_u32(
                                disp_grp_tile_offs_va + fx.Int64(g_i * 4), t_b
                            )
            gpu.barrier()

            idx_o = tid
            while idx_o <= fx.Int32(e_loc):
                isa.agent_st_u32(
                    exp_tile_offs_g2_va + fx.Int64(idx_o) * fx.Int64(4),
                    lds_m_offs_g2[idx_o],
                )
                idx_o = idx_o + fx.Int32(BLOCK_THREADS)

            idx_a = tid
            while idx_a < carry_a:
                isa.agent_st_u32(
                    active_exps_g2_va + fx.Int64(idx_a) * fx.Int64(4),
                    lds_m_act[idx_a],
                )
                idx_a = idx_a + fx.Int32(BLOCK_THREADS)

            mg_rsrc = isa.buf_rsrc(mgroup_tab_va, 0x7FFFF000)
            g2_mg_rsrc = isa.buf_rsrc(g2_mgroup_tab_va, 0x7FFFF000)
            a_i = tid
            while a_i < carry_a:
                e = lds_m_act[a_i]
                t0 = lds_m_offs[e]
                t1 = lds_m_offs[e + fx.Int32(1)]
                m_row_start = t0 * fx.Int32(block_m)
                row_end = t1 * fx.Int32(block_m)
                mg0 = lds_m_offs_g1[e]
                mg1 = lds_m_offs_g1[e + fx.Int32(1)]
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

                g2_0 = lds_m_offs_g2[e]
                g2_1 = lds_m_offs_g2[e + fx.Int32(1)]
                if const_expr(c1_chunk_tiles > 0):
                    c1_0 = lds_m_offs_c1[e]
                    c1_1 = lds_m_offs_c1[e + fx.Int32(1)]
                    n_c1 = c1_1 - c1_0
                    c1_loc = fx.Int32(0)
                    while c1_loc < n_c1:
                        ts = g2_0 + c1_loc * fx.Int32(c1_chunk_tiles)
                        te_cand = ts + fx.Int32(c1_chunk_tiles)
                        te = (te_cand < g2_1).select(te_cand, g2_1)
                        v4_g2 = fx.Vector.from_elements(
                            [e, ts, te, fx.Int32(0)], fx.Int32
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
                a_i = a_i + fx.Int32(BLOCK_THREADS)
            isa.wait_vmcnt(0)
        else:
            lds_cnt = lds.cnt.ptr
            lds_off = lds.off.ptr
            lds_exc = lds.exp_cnts.ptr
            lds_peer_cnts = lds.peer_cnts.ptr

            sorted_ids_ptr = _gptr(sorted_ids_va, fx.Int32)
            sorted_weights_ptr = _gptr(sorted_weights_va, fx.Float32)
            sorted_eids_ptr = _gptr(sorted_eids_va, fx.Int32)
            route_dst_ptr = _gptr(route_dst_row_va, fx.Int32)

            steps = ROUTES_PER_WG_SCATTER // BLOCK_THREADS
            vec_ep = steps == 4 and topk % steps == 0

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
                loc_rsrc = isa.buf_rsrc(tok_loc_excl_va, t_tokens * fx.Int32(4))
                blk_rsrc = isa.buf_rsrc(ws_blk_offs_va, 256 * 4)
                tpo_dst_rsrc = isa.buf_rsrc(
                    tok_part_off_va, (t_tokens + fx.Int32(1)) * fx.Int32(4)
                )
                hm_rsrc = isa.buf_rsrc(ep_hit_mask_va, t_tokens * fx.Int32(4))
                v_e = isa.buf_load_v4i32(
                    ids_rsrc, r0_v * fx.Int32(4), 0, aux=isa.AUX_SYS
                )
                v_w = isa.buf_load_v4i32(w_rsrc, r0_v * fx.Int32(4), 0, aux=isa.AUX_SYS)
                loc_excl_v = isa.buf_load_i32(
                    loc_rsrc, tok_v * fx.Int32(4), 0, aux=isa.AUX_SC1
                )
                blk_off_v = isa.buf_load_i32(
                    blk_rsrc, (tok_v // block_rows) * fx.Int32(4), 0, aux=isa.AUX_SC1
                )
                hmask_v = isa.buf_load_i32(
                    hm_rsrc, tok_v * fx.Int32(4), 0, aux=isa.AUX_SC1
                )
                for i in range_constexpr(items):
                    lds_exc[tid + fx.Int32(i * BLOCK_THREADS)] = exc_vals[i]
            else:
                # Non-vectorized topk fallback: finalize tok_part_off in parallel.
                t_f = wg_x * fx.Int32(BLOCK_THREADS) + tid
                t_stride = grid_x * fx.Int32(BLOCK_THREADS)
                while t_f < t_tokens:
                    lv = isa.agent_ld_u32(tok_loc_excl_va + fx.Int64(t_f) * fx.Int64(4))
                    bv = isa.agent_ld_u32(
                        ws_blk_offs_va + fx.Int64(t_f // block_rows) * fx.Int64(4)
                    )
                    isa.agent_st_u32(
                        tok_part_off_va + fx.Int64(t_f) * fx.Int64(4), bv + lv
                    )
                    t_f = t_f + t_stride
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
                    in_r = r0_v < total_routes
                    base_r_v = blk_off_v + loc_excl_v
                    if in_r & (slot0_v == fx.Int32(0)):
                        isa.buf_store_i32(
                            base_r_v,
                            tpo_dst_rsrc,
                            tok_v * fx.Int32(4),
                            0,
                            aux=isa.AUX_SC1,
                        )
                    b_v = tok_v // l_rows_i32
                    r_in_b_v = tok_v % l_rows_i32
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
                        tok = r // fx.Int32(topk)
                        slot = r % fx.Int32(topk)
                        b = tok // l_rows_i32
                        r_in_b = tok % l_rows_i32
                        if r_in_b < lds_peer_cnts[b]:
                            e = isa.sys_ld_u32(ids_src_base + fx.Int64(r) * fx.Int64(4))
                            if fx.Uint32(e) < fx.Uint32(num_experts):  # noqa: SIM102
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
                                        ws_blk_offs_va
                                        + fx.Int64(tok // block_rows) * fx.Int64(4)
                                    ) + isa.agent_ld_u32(
                                        tok_loc_excl_va + fx.Int64(tok) * fx.Int64(4)
                                    )
                                    hmask = isa.agent_ld_u32(
                                        ep_hit_mask_va + fx.Int64(tok) * fx.Int64(4)
                                    )
                                    loc_r = isa.ctpop_i32(
                                        hmask & ((fx.Int32(1) << slot) - fx.Int32(1))
                                    )
                                    route_dst = base_r + loc_r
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
                        route_dst_ptr[dst] = saved_route_dst[step]

            sentinel = (fx.Int32(topk) << fx.Int32(24)) | t_tokens
            e_idx = wg_x
            while e_idx < fx.Int32(num_experts):
                if const_expr(vec_ep):
                    cnt_e = lds_exc[e_idx]
                else:
                    cnt_e = ws_exp_cnts_ptr[e_idx]
                exp_start = ws_offsets_ptr[e_idx]
                exp_end = ws_offsets_ptr[e_idx + fx.Int32(1)]
                local_e = ws_local_id_ptr[e_idx]
                if cnt_e > fx.Int32(0):
                    pad_start = exp_start + cnt_e
                    pad_len = exp_end - pad_start
                    if tid < pad_len:
                        sorted_ids_ptr[pad_start + tid] = sentinel
                        sorted_weights_ptr[pad_start + tid] = fx.Float32(0.0)
                        route_dst_ptr[pad_start + tid] = fx.Int32(-1)
                    blk_start = exp_start >> fx.Int32(bm_shift)
                    nblks = (exp_end - exp_start) >> fx.Int32(bm_shift)
                    b = tid
                    while b < nblks:
                        sorted_eids_ptr[blk_start + b] = local_e
                        b = b + fx.Int32(BLOCK_THREADS)
                e_idx = e_idx + grid_x
            isa.wait_vmcnt(0)

    @flyc.jit
    def _launch_count_par(
        mask_va: fx.Int64,
        ws_va: fx.Int64,
        num_valid_ids_va: fx.Int64,
        ipc_me_va: fx.Int64,
        disp_pay_me_va: fx.Int64,
        epoch_va: fx.Int64,
        disp_peer_counts_va: fx.Int64,
        disp_recv_order_va: fx.Int64,
        ep_hit_mask_va: fx.Int64,
        tok_loc_excl_va: fx.Int64,
        tok_part_off_va: fx.Int64,
        err_va: fx.Int64,
        send_buf_va: fx.Int64,
        send_grp_cnts_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        peer_disp_pay_tab_va: fx.Int64,
        handles_va: fx.Int64,
        ctrl_va: fx.Int64,
        t_tokens: fx.Int32,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        block_rows: fx.Int32,
        grid_x: fx.Int32,
        sdma_w_lo: fx.Int32,
        sdma_w_hi: fx.Int32,
        sdma_wait_prev: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        extra_wgs = (handles_va != fx.Int64(0)).select(fx.Int32(world), fx.Int32(0))
        _kcount_par(
            mask_va,
            ws_va,
            num_valid_ids_va,
            ipc_me_va,
            disp_pay_me_va,
            epoch_va,
            disp_peer_counts_va,
            disp_recv_order_va,
            ep_hit_mask_va,
            tok_loc_excl_va,
            tok_part_off_va,
            err_va,
            send_buf_va,
            send_grp_cnts_va,
            peer_ipc_tab_va,
            peer_disp_pay_tab_va,
            handles_va,
            ctrl_va,
            t_tokens,
            xq_b,
            xs_b,
            l_rows_i32,
            rank_i32,
            block_rows,
            grid_x,
            sdma_w_lo,
            sdma_w_hi,
            sdma_wait_prev,
        ).launch(
            grid=(grid_x + extra_wgs, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
        )

    @flyc.jit
    def _launch_scatter_meta_par(
        mask_va: fx.Int64,
        sorted_ids_va: fx.Int64,
        sorted_weights_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        ws_va: fx.Int64,
        disp_pay_me_va: fx.Int64,
        epoch_va: fx.Int64,
        disp_peer_counts_va: fx.Int64,
        ep_hit_mask_va: fx.Int64,
        tok_loc_excl_va: fx.Int64,
        tok_part_off_va: fx.Int64,
        route_dst_row_va: fx.Int64,
        mgroup_tab_va: fx.Int64,
        total_m_tiles_va: fx.Int64,
        exp_tile_offs_g2_va: fx.Int64,
        active_exps_g2_va: fx.Int64,
        num_active_exps_g2_va: fx.Int64,
        g2_mgroup_tab_va: fx.Int64,
        total_g2_tiles_va: fx.Int64,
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
        topk_ids_ca_va: fx.Int64,
        disp_grp_tile_offs_va: fx.Int64,
        total_routes: fx.Int32,
        t_tokens: fx.Int32,
        t_global_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        m_partial_rows_i32: fx.Int32,
        max_tiles_g1_i32: fx.Int32,
        xq_b: fx.Int32,
        xs_b: fx.Int32,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        use_route_i32: fx.Int32,
        use_s8_i32: fx.Int32,
        situ_beta1: fx.Float32,
        situ_beta2: fx.Float32,
        clamp_limit: fx.Float32,
        eps_f32: fx.Float32,
        block_rows: fx.Int32,
        grid_x: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        _kscatter_meta_par(
            mask_va,
            sorted_ids_va,
            sorted_weights_va,
            sorted_eids_va,
            ws_va,
            disp_pay_me_va,
            epoch_va,
            disp_peer_counts_va,
            ep_hit_mask_va,
            tok_loc_excl_va,
            tok_part_off_va,
            route_dst_row_va,
            mgroup_tab_va,
            total_m_tiles_va,
            exp_tile_offs_g2_va,
            active_exps_g2_va,
            num_active_exps_g2_va,
            g2_mgroup_tab_va,
            total_g2_tiles_va,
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
            topk_ids_ca_va,
            disp_grp_tile_offs_va,
            total_routes,
            t_tokens,
            t_global_i32,
            valid_owner_rows_i32,
            valid_rows_per_rank_i32,
            m_partial_rows_i32,
            max_tiles_g1_i32,
            xq_b,
            xs_b,
            l_rows_i32,
            rank_i32,
            use_route_i32,
            use_s8_i32,
            situ_beta1,
            situ_beta2,
            clamp_limit,
            eps_f32,
            block_rows,
            grid_x,
        ).launch(
            grid=(grid_x + fx.Int32(1), 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return isa.fast_launcher(_launch_count_par), isa.fast_launcher(
        _launch_scatter_meta_par
    )


def moe_sort_fast_ep_par(
    *,
    ipc_me_va: int,
    disp_pay_me_va: int,
    epoch_va: int,
    disp_peer_counts_va: int,
    disp_recv_order_va: int,
    ep_hit_mask_va: int,
    tok_loc_excl_va: int,
    tok_part_off_va: int,
    route_dst_row_va: int,
    err_va: int,
    sorted_token_ids: torch.Tensor,
    sorted_weights: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    mgroup_tab_va: int,
    total_m_tiles_va: int,
    exp_tile_offs_g2_va: int,
    active_exps_g2_va: int,
    num_active_exps_g2_va: int,
    g2_mgroup_tab_va: int,
    total_g2_tiles_va: int,
    call_args_tab_va: int,
    xq_va: int,
    xs_va: int,
    w1_va: int,
    w1s_va: int,
    w2_va: int,
    w2s_va: int,
    out_va: int,
    out_scale_va: int,
    residual_va: int,
    residual_out_va: int,
    norm_weight_va: int,
    topk_ids_ca_va: int,
    disp_grp_tile_offs_va: int = 0,
    num_experts: int,
    e_loc: int,
    block_m: int,
    bm_gemm1: int,
    gemm2_bm: int,
    c1_chunk_tiles: int,
    topk: int,
    world: int,
    rank: int,
    l_rows: int,
    t_global: int,
    valid_owner_rows: int,
    valid_rows_per_rank: int,
    m_partial_rows: int,
    max_tiles_g1: int,
    xq_b: int,
    xs_b: int,
    use_route: int,
    use_s8: int,
    situ_beta1: float,
    situ_beta2: float,
    clamp_limit: float,
    eps_f32: float,
    disp_slot0_off: int,
    disp_slot_bytes: int,
    workspace: torch.Tensor,
    local_expert_mask: torch.Tensor,
    wait_phase: int = -1,
    wait_sub_idx: int = 0,
    read_ipc_counts: bool = False,
    g_exp: int = 1,
    send_buf_va: int = 0,
    send_grp_cnts_va: int = 0,
    peer_ipc_tab_va: int = 0,
    peer_disp_pay_tab_va: int = 0,
    handles_va: int = 0,
    ctrl_va: int = 0,
    sdma_w_lo: int = 0,
    sdma_w_hi: int = 0,
    sdma_wait_prev: int = 0,
    stream: fx.Stream | None = None,
) -> None:
    """2-launch parallel-prologue EP sorter: parallel tok_part_off + folded tile_meta."""
    t_tokens = world * l_rows
    total_routes = t_tokens * topk

    req_ws = moe_sort_fast_workspace_numel(num_experts) + 512
    if workspace.numel() < req_ws or workspace.dtype != torch.int32:
        raise ValueError(
            f"workspace must be int32 with >= {req_ws} elements, "
            f"got {workspace.dtype} with {workspace.numel()} elements"
        )

    launch_count, launch_scatter_meta = _compile_sort_ep_par_kernels(
        num_experts,
        e_loc,
        block_m,
        bm_gemm1,
        gemm2_bm,
        c1_chunk_tiles,
        topk,
        world,
        disp_slot0_off,
        disp_slot_bytes,
        wait_phase,
        wait_sub_idx,
        read_ipc_counts,
        g_exp,
    )

    grid_count = max(1, min(256, (t_tokens + BLOCK_THREADS - 1) // BLOCK_THREADS))
    block_rows = max(
        BLOCK_THREADS,
        (
            ((t_tokens + grid_count - 1) // grid_count + BLOCK_THREADS - 1)
            // BLOCK_THREADS
        )
        * BLOCK_THREADS,
    )
    grid_scatter = max(
        min(num_experts, 256),
        (total_routes + ROUTES_PER_WG_SCATTER - 1) // ROUTES_PER_WG_SCATTER,
    )
    if stream is None:
        stream = _ts.current_stream_arg(sorted_token_ids.device)

    launch_count(
        local_expert_mask.data_ptr(),
        workspace.data_ptr(),
        num_valid_ids.data_ptr(),
        ipc_me_va,
        disp_pay_me_va,
        epoch_va,
        disp_peer_counts_va,
        disp_recv_order_va,
        ep_hit_mask_va,
        tok_loc_excl_va,
        tok_part_off_va,
        err_va,
        send_buf_va,
        send_grp_cnts_va,
        peer_ipc_tab_va,
        peer_disp_pay_tab_va,
        handles_va,
        ctrl_va,
        t_tokens,
        xq_b,
        xs_b,
        l_rows,
        rank,
        block_rows,
        grid_count,
        sdma_w_lo,
        sdma_w_hi,
        sdma_wait_prev,
        stream=stream,
    )
    launch_scatter_meta(
        local_expert_mask.data_ptr(),
        sorted_token_ids.data_ptr(),
        sorted_weights.data_ptr(),
        sorted_expert_ids.data_ptr(),
        workspace.data_ptr(),
        disp_pay_me_va,
        epoch_va,
        disp_peer_counts_va,
        ep_hit_mask_va,
        tok_loc_excl_va,
        tok_part_off_va,
        route_dst_row_va,
        mgroup_tab_va,
        total_m_tiles_va,
        exp_tile_offs_g2_va,
        active_exps_g2_va,
        num_active_exps_g2_va,
        g2_mgroup_tab_va,
        total_g2_tiles_va,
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
        topk_ids_ca_va,
        disp_grp_tile_offs_va,
        total_routes,
        t_tokens,
        t_global,
        valid_owner_rows,
        valid_rows_per_rank,
        m_partial_rows,
        max_tiles_g1,
        xq_b,
        xs_b,
        l_rows,
        rank,
        use_route,
        use_s8,
        float(situ_beta1),
        float(situ_beta2),
        float(clamp_limit),
        float(eps_f32),
        block_rows,
        grid_scatter,
        stream=stream,
    )
