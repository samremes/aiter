# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Device-side SDMA v4.4.5 packet emitters and host KFD queue manager."""

from __future__ import annotations

import contextlib
import ctypes
import glob
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import rocdl

from aiter.jit.core import build_ctypes_module
from aiter.ops.flydsl.ipc_heap import IpcHeap

from . import common_isa as isa
from . import ctrl_layout as cl

# SDMA v4.4.5 packet DW0 headers (gfx950)
PKT_NOP_DW0 = 0x00000000
PKT_COPY_LINEAR_DW0 = 0x00000001
PKT_COPY_LARGE_SUB_WIN_DW0 = 0x00002401
PKT_POLL_REGMEM_EQ_DW0 = 0xB0000008
PKT_COND_EXE_DW0 = 0x00000009
PKT_ATOMIC_SWAP64_DW0 = 0x4E00000A

_POLL_INTERVAL_RETRY = 10 | (0xFFF << 16)


def _write_dw(slot_va: fx.Int64, idx: int, val_i32: fx.Int32 | int) -> None:
    isa.sys_st_u32(slot_va + fx.Int64(idx * 4), fx.Int32(val_i32))


def _emit_atomic_swap64(
    slot_va: fx.Int64, dw_off: int, flag_va: fx.Int64, val_u64: fx.Int64
) -> None:
    f_lo = fx.Int32(flag_va & fx.Int64(0xFFFFFFFF))
    f_hi = fx.Int32(flag_va >> 32)
    v_lo = fx.Int32(val_u64 & fx.Int64(0xFFFFFFFF))
    v_hi = fx.Int32(val_u64 >> 32)
    _write_dw(slot_va, dw_off + 0, PKT_ATOMIC_SWAP64_DW0)
    _write_dw(slot_va, dw_off + 1, f_lo)
    _write_dw(slot_va, dw_off + 2, f_hi)
    _write_dw(slot_va, dw_off + 3, v_lo)
    _write_dw(slot_va, dw_off + 4, v_hi)
    _write_dw(slot_va, dw_off + 5, 0)
    _write_dw(slot_va, dw_off + 6, 0)
    _write_dw(slot_va, dw_off + 7, 10)


def _emit_copy_linear(
    slot_va: fx.Int64,
    dw_off: int,
    src_va: fx.Int64,
    dst_va: fx.Int64,
    nbytes_i32: fx.Int32,
) -> None:
    _write_dw(slot_va, dw_off + 0, PKT_COPY_LINEAR_DW0)
    _write_dw(slot_va, dw_off + 1, fx.Int32(nbytes_i32) - fx.Int32(1))
    _write_dw(slot_va, dw_off + 2, 0)
    _write_dw(slot_va, dw_off + 3, fx.Int32(src_va & fx.Int64(0xFFFFFFFF)))
    _write_dw(slot_va, dw_off + 4, fx.Int32(src_va >> 32))
    _write_dw(slot_va, dw_off + 5, fx.Int32(dst_va & fx.Int64(0xFFFFFFFF)))
    _write_dw(slot_va, dw_off + 6, fx.Int32(dst_va >> 32))


def _emit_signal(
    h_row_va: fx.Int64,
    slot_va: fx.Int64,
    ring_off: fx.Int64,
    dw_off: int,
    flag_va: fx.Int64,
    epoch_u64: fx.Int64,
    signal: str,
) -> int:
    if signal == "atomic_pkt":
        _emit_atomic_swap64(slot_va, dw_off, flag_va, epoch_u64)
        return dw_off + 8
    if signal == "flag_copy":
        shadow_va = isa.agent_ld_u64(h_row_va + fx.Int64(cl.H_SHADOW * 8))
        stg_va = shadow_va + ring_off
        isa.sys_st_u64(stg_va, epoch_u64)
        _emit_copy_linear(slot_va, dw_off, stg_va, flag_va, fx.Int32(8))
        return dw_off + 7
    raise ValueError(f"Unsupported signal mode: {signal!r}")


@flyc.jit
def sdma_commit_and_ring(
    h_row_va: fx.Int64,
    base_bytes: fx.Int64,
    next_bytes: fx.Int64,
    *,
    mp: bool = True,
    timeout_ticks: int = cl.DEFAULT_TIMEOUT_TICKS,
) -> None:
    """Drain outstanding stores, serialize H_COMMIT, and ring WPTR + doorbell."""
    isa.wait_vmcnt(0)
    isa.wait_lgkmcnt(0)

    commit_va = h_row_va + fx.Int64(cl.H_COMMIT * 8)
    err_va = isa.agent_ld_u64(h_row_va + fx.Int64(cl.H_ERR * 8))
    wptr_va = isa.agent_ld_u64(h_row_va + fx.Int64(cl.H_WPTR * 8))
    db_va = isa.agent_ld_u64(h_row_va + fx.Int64(cl.H_DOORBELL * 8))

    if fx.const_expr(mp):
        t0 = isa.s_memrealtime()
        done = fx.Int32(0)
        timed_out = fx.Int32(0)
        while (done == fx.Int32(0)) & (timed_out == fx.Int32(0)):
            cur = isa.agent_ld_u64(commit_va)
            if cur == base_bytes:
                isa.sys_st_u64(wptr_va, next_bytes)
                isa.wait_vmcnt(0)
                isa.sys_st_u64(db_va, next_bytes)
                isa.wait_vmcnt(0)
                isa.agent_st_u64(commit_va, next_bytes)
                isa.wait_vmcnt(0)
                done = fx.Int32(1)
            else:
                rocdl.s_sleep(1)
                if (isa.s_memrealtime() - t0) > fx.Int64(timeout_ticks):
                    timed_out = fx.Int32(1)
        if (timed_out != fx.Int32(0)) & (err_va != fx.Int64(0)):
            isa.sys_atomic_or_i32(err_va, fx.Int32(cl.ERR_COMMIT))
    else:
        isa.sys_st_u64(wptr_va, next_bytes)
        isa.wait_vmcnt(0)
        isa.sys_st_u64(db_va, next_bytes)
        isa.wait_vmcnt(0)
        isa.agent_st_u64(commit_va, next_bytes)
        isa.wait_vmcnt(0)


@flyc.jit
def _sdma_commit_slot_with_pad(
    h_row_va: fx.Int64,
    base_bytes: fx.Int64,
    next_bytes: fx.Int64,
    pad_base: fx.Int64,
    pad_next: fx.Int64,
    has_pad: fx.Int32,
    *,
    mp: bool = True,
    timeout_ticks: int = cl.DEFAULT_TIMEOUT_TICKS,
) -> None:
    """SIMT-safe commit for a reserved slot and any preceding wrap-padding NOPs."""
    isa.wait_vmcnt(0)
    isa.wait_lgkmcnt(0)

    commit_va = h_row_va + fx.Int64(cl.H_COMMIT * 8)
    err_va = isa.agent_ld_u64(h_row_va + fx.Int64(cl.H_ERR * 8))
    wptr_va = isa.agent_ld_u64(h_row_va + fx.Int64(cl.H_WPTR * 8))
    db_va = isa.agent_ld_u64(h_row_va + fx.Int64(cl.H_DOORBELL * 8))

    if fx.const_expr(mp):
        t0 = isa.s_memrealtime()
        pend_pad = fx.Int32(has_pad)
        done = fx.Int32(0)
        timed_out = fx.Int32(0)
        while (done == fx.Int32(0)) & (timed_out == fx.Int32(0)):
            cur = isa.agent_ld_u64(commit_va)
            if (pend_pad != fx.Int32(0)) & (cur == pad_base):
                isa.sys_st_u64(wptr_va, pad_next)
                isa.wait_vmcnt(0)
                isa.sys_st_u64(db_va, pad_next)
                isa.wait_vmcnt(0)
                isa.agent_st_u64(commit_va, pad_next)
                isa.wait_vmcnt(0)
                pend_pad = fx.Int32(0)
            elif (pend_pad == fx.Int32(0)) & (cur == base_bytes):
                isa.sys_st_u64(wptr_va, next_bytes)
                isa.wait_vmcnt(0)
                isa.sys_st_u64(db_va, next_bytes)
                isa.wait_vmcnt(0)
                isa.agent_st_u64(commit_va, next_bytes)
                isa.wait_vmcnt(0)
                done = fx.Int32(1)
            else:
                rocdl.s_sleep(1)
                if (isa.s_memrealtime() - t0) > fx.Int64(timeout_ticks):
                    timed_out = fx.Int32(1)
        if (timed_out != fx.Int32(0)) & (err_va != fx.Int64(0)):
            isa.sys_atomic_or_i32(err_va, fx.Int32(cl.ERR_COMMIT))
    else:
        if has_pad != fx.Int32(0):
            isa.sys_st_u64(wptr_va, pad_next)
            isa.wait_vmcnt(0)
            isa.sys_st_u64(db_va, pad_next)
            isa.agent_st_u64(commit_va, pad_next)
            isa.wait_vmcnt(0)
        isa.sys_st_u64(wptr_va, next_bytes)
        isa.wait_vmcnt(0)
        isa.sys_st_u64(db_va, next_bytes)
        isa.agent_st_u64(commit_va, next_bytes)
        isa.wait_vmcnt(0)


@flyc.jit
def _sdma_reserve_slot_with_pad(
    h_row_va: fx.Int64,
    slot_bytes: int = cl.SDMA_SLOT_BYTES,
    *,
    mp: bool = True,
    timeout_ticks: int = cl.DEFAULT_TIMEOUT_TICKS,
) -> tuple[fx.Int64, fx.Int64, fx.Int64, fx.Int64, fx.Int32, fx.Int32]:
    """Reserve a contiguous ring slot, deferring wrap-pad commit for SIMT safety."""
    ring_va = isa.agent_ld_u64(h_row_va + fx.Int64(cl.H_RING * 8))
    ring_bytes = isa.agent_ld_u64(h_row_va + fx.Int64(cl.H_RING_BYTES * 8))
    rptr_va = isa.agent_ld_u64(h_row_va + fx.Int64(cl.H_RPTR * 8))
    reserve_va = h_row_va + fx.Int64(cl.H_RESERVE * 8)
    rptr_cache_va = h_row_va + fx.Int64(cl.H_RPTR_CACHE * 8)
    err_va = isa.agent_ld_u64(h_row_va + fx.Int64(cl.H_ERR * 8))

    mask = ring_bytes - fx.Int64(1)
    t0 = isa.s_memrealtime()
    done = fx.Int32(0)
    ok = fx.Int32(1)
    out_base = fx.Int64(0)
    out_slot_va = fx.Int64(0)
    pad_base = fx.Int64(0)
    pad_next = fx.Int64(0)
    has_pad = fx.Int32(0)

    while done == fx.Int32(0):
        base = isa.agent_ld_u64(reserve_va)
        off = base & mask
        if fx.const_expr(slot_bytes > cl.SDMA_SLOT_BYTES):
            need_pad = (off + fx.Int64(slot_bytes)) > ring_bytes
            step = need_pad.select(ring_bytes - off, fx.Int64(slot_bytes))
        else:
            need_pad = fx.Int32(0) != fx.Int32(0)
            step = fx.Int64(slot_bytes)

        nxt = base + step
        rc = isa.agent_ld_u64(rptr_cache_va)
        if (nxt - rc) > ring_bytes:
            rp = isa.sys_ld_u64(rptr_va)
            while ((nxt - rp) > ring_bytes) & (ok == fx.Int32(1)):
                rocdl.s_sleep(1)
                if (isa.s_memrealtime() - t0) > fx.Int64(timeout_ticks):
                    ok = fx.Int32(0)
                else:
                    rp = isa.sys_ld_u64(rptr_va)
            isa.agent_st_u64(rptr_cache_va, rp)

        if ok == fx.Int32(0):
            if err_va != fx.Int64(0):
                isa.sys_atomic_or_i32(err_va, fx.Int32(cl.ERR_RING_FULL))
            done = fx.Int32(1)
        else:
            if fx.const_expr(mp):
                prev = isa.agent_cas_u64(reserve_va, base, nxt)
                won = prev == base
            else:
                isa.agent_st_u64(reserve_va, nxt)
                won = fx.Int32(1) == fx.Int32(1)

            if won:
                if fx.const_expr(slot_bytes > cl.SDMA_SLOT_BYTES):
                    if need_pad:
                        pad_slot_va = ring_va + off
                        pad_dws = step >> fx.Int64(2)
                        i = fx.Int64(0)
                        while i < pad_dws:
                            isa.sys_st_u32(
                                pad_slot_va + i * fx.Int64(4), fx.Int32(PKT_NOP_DW0)
                            )
                            i = i + fx.Int64(1)
                        pad_base = base
                        pad_next = nxt
                        has_pad = fx.Int32(1)
                    else:
                        out_base = base
                        out_slot_va = ring_va + off
                        done = fx.Int32(1)
                else:
                    out_base = base
                    out_slot_va = ring_va + off
                    done = fx.Int32(1)

    return out_base, out_slot_va, pad_base, pad_next, has_pad, ok


@flyc.jit
def sdma_reserve_slot(
    h_row_va: fx.Int64,
    slot_bytes: int = cl.SDMA_SLOT_BYTES,
    *,
    mp: bool = True,
    timeout_ticks: int = cl.DEFAULT_TIMEOUT_TICKS,
) -> tuple[fx.Int64, fx.Int64, fx.Int32]:
    """Reserve a contiguous ring slot (with wrap-safe NOP padding when >128B)."""
    out_base, out_slot_va, pad_base, pad_next, has_pad, ok = (
        _sdma_reserve_slot_with_pad(
            h_row_va, slot_bytes, mp=mp, timeout_ticks=timeout_ticks
        )
    )
    if (ok != fx.Int32(0)) & (has_pad != fx.Int32(0)):
        sdma_commit_and_ring(
            h_row_va, pad_base, pad_next, mp=mp, timeout_ticks=timeout_ticks
        )
    return out_base, out_slot_va, ok


@flyc.jit
def sdma_put_1d(
    handles_va: fx.Int64,
    q_row: fx.Int32,
    src_va: fx.Int64,
    dst_va: fx.Int64,
    nbytes: fx.Int32,
    flag_va: fx.Int64,
    epoch_u64: fx.Int64,
    *,
    cond_flag_va: fx.Int64 | None = None,
    signal: str = "atomic_pkt",
    mp: bool = True,
    q_sub: int = 0,
) -> None:
    """Submit a 1D COPY_LINEAR (+ optional COND_EXE guard for 0-byte safety)."""
    eff_row = (fx.Int32(q_row) < fx.Int32(8)).select(
        fx.Int32(q_row) * fx.Int32(cl.Q_PER_PEER) + fx.Int32(q_sub),
        fx.Int32(q_row),
    )
    h_row_va = handles_va + fx.Int64(eff_row) * fx.Int64(cl.H_ROW_BYTES)
    base, slot_va, ok = sdma_reserve_slot(h_row_va, cl.SDMA_SLOT_BYTES, mp=mp)
    if ok != fx.Int32(0):
        ring_bytes = isa.agent_ld_u64(h_row_va + fx.Int64(cl.H_RING_BYTES * 8))
        ring_off = base & (ring_bytes - fx.Int64(1))

        if fx.const_expr(cond_flag_va is not None):
            is_nz = (fx.Int32(nbytes) > fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
            isa.sys_st_u32(cond_flag_va, is_nz)
            isa.wait_vmcnt(0)
            _write_dw(slot_va, 0, PKT_COND_EXE_DW0)
            _write_dw(slot_va, 1, fx.Int32(cond_flag_va & fx.Int64(0xFFFFFFFF)))
            _write_dw(slot_va, 2, fx.Int32(cond_flag_va >> 32))
            _write_dw(slot_va, 3, 1)
            _write_dw(slot_va, 4, 7)
            safe_nbytes = (fx.Int32(nbytes) > fx.Int32(0)).select(
                fx.Int32(nbytes), fx.Int32(1)
            )
            _emit_copy_linear(slot_va, 5, src_va, dst_va, safe_nbytes)
            used = _emit_signal(
                h_row_va, slot_va, ring_off, 12, flag_va, epoch_u64, signal
            )
        else:
            _emit_copy_linear(slot_va, 0, src_va, dst_va, fx.Int32(nbytes))
            used = _emit_signal(
                h_row_va, slot_va, ring_off, 7, flag_va, epoch_u64, signal
            )

        for dw in fx.range_constexpr(used, 32):
            _write_dw(slot_va, dw, PKT_NOP_DW0)

        sdma_commit_and_ring(h_row_va, base, base + fx.Int64(cl.SDMA_SLOT_BYTES), mp=mp)


@flyc.jit
def sdma_signal_only(
    handles_va: fx.Int64,
    q_row: fx.Int32,
    flag_va: fx.Int64,
    epoch_u64: fx.Int64,
    *,
    signal: str = "atomic_pkt",
    mp: bool = True,
    q_sub: int = 0,
) -> None:
    """Submit a 0-copy [ATOMIC_SWAP64 + NOPs] signal packet on SDMA ring q_row."""
    eff_row = (fx.Int32(q_row) < fx.Int32(8)).select(
        fx.Int32(q_row) * fx.Int32(cl.Q_PER_PEER) + fx.Int32(q_sub),
        fx.Int32(q_row),
    )
    h_row_va = handles_va + fx.Int64(eff_row) * fx.Int64(cl.H_ROW_BYTES)
    base, slot_va, ok = sdma_reserve_slot(h_row_va, cl.SDMA_SLOT_BYTES, mp=mp)
    if ok != fx.Int32(0):
        ring_bytes = isa.agent_ld_u64(h_row_va + fx.Int64(cl.H_RING_BYTES * 8))
        ring_off = base & (ring_bytes - fx.Int64(1))
        used = _emit_signal(h_row_va, slot_va, ring_off, 0, flag_va, epoch_u64, signal)
        for dw in fx.range_constexpr(used, 32):
            _write_dw(slot_va, dw, PKT_NOP_DW0)
        sdma_commit_and_ring(h_row_va, base, base + fx.Int64(cl.SDMA_SLOT_BYTES), mp=mp)


@flyc.jit
def sdma_put_2d_subwin(
    handles_va: fx.Int64,
    q_row: fx.Int32,
    src_va: fx.Int64,
    src_pitch: fx.Int32,
    dst_va: fx.Int64,
    dst_pitch: fx.Int32,
    rect_x: fx.Int32,
    rect_y: fx.Int32,
    flag_va: fx.Int64,
    epoch_u64: fx.Int64,
    *,
    signal: str = "atomic_pkt",
    mp: bool = True,
    q_sub: int = 0,
) -> None:
    """Submit a 20-DW SDMA_PKT_COPY_LARGE_SUB_WINDOW (sub_op=36) + signal."""
    eff_row = (fx.Int32(q_row) < fx.Int32(8)).select(
        fx.Int32(q_row) * fx.Int32(cl.Q_PER_PEER) + fx.Int32(q_sub),
        fx.Int32(q_row),
    )
    h_row_va = handles_va + fx.Int64(eff_row) * fx.Int64(cl.H_ROW_BYTES)
    base, slot_va, ok = sdma_reserve_slot(h_row_va, cl.SDMA_SLOT_BYTES, mp=mp)
    if ok != fx.Int32(0):
        ring_bytes = isa.agent_ld_u64(h_row_va + fx.Int64(cl.H_RING_BYTES * 8))
        ring_off = base & (ring_bytes - fx.Int64(1))

        empty = (fx.Int32(rect_x) <= fx.Int32(0)) | (fx.Int32(rect_y) <= fx.Int32(0))
        if empty:
            for dw in fx.range_constexpr(0, 20):
                _write_dw(slot_va, dw, PKT_NOP_DW0)
        else:
            _write_dw(slot_va, 0, PKT_COPY_LARGE_SUB_WIN_DW0)
            _write_dw(slot_va, 1, fx.Int32(src_va & fx.Int64(0xFFFFFFFF)))
            _write_dw(slot_va, 2, fx.Int32(src_va >> 32))
            _write_dw(slot_va, 3, 0)
            _write_dw(slot_va, 4, 0)
            _write_dw(slot_va, 5, 0)
            _write_dw(slot_va, 6, fx.Int32(src_pitch) - fx.Int32(1))
            _write_dw(slot_va, 7, 0)
            _write_dw(slot_va, 8, 0)
            _write_dw(slot_va, 9, fx.Int32(dst_va & fx.Int64(0xFFFFFFFF)))
            _write_dw(slot_va, 10, fx.Int32(dst_va >> 32))
            _write_dw(slot_va, 11, 0)
            _write_dw(slot_va, 12, 0)
            _write_dw(slot_va, 13, 0)
            _write_dw(slot_va, 14, fx.Int32(dst_pitch) - fx.Int32(1))
            _write_dw(slot_va, 15, 0)
            _write_dw(slot_va, 16, 0)
            _write_dw(slot_va, 17, fx.Int32(rect_x) - fx.Int32(1))
            _write_dw(slot_va, 18, fx.Int32(rect_y) - fx.Int32(1))
            _write_dw(slot_va, 19, 0)

        used = _emit_signal(h_row_va, slot_va, ring_off, 20, flag_va, epoch_u64, signal)
        for dw in fx.range_constexpr(used, 32):
            _write_dw(slot_va, dw, PKT_NOP_DW0)

        sdma_commit_and_ring(h_row_va, base, base + fx.Int64(cl.SDMA_SLOT_BYTES), mp=mp)


@flyc.jit
def sdma_put_batched_1d(
    handles_va: fx.Int64,
    q_row: fx.Int32,
    copies: list[tuple[fx.Int64, fx.Int64, fx.Int32]],
    flag_va: fx.Int64,
    epoch_u64: fx.Int64,
    *,
    mp: bool = True,
    q_sub: int = 0,
    emit_signal: bool = True,
) -> None:
    """Batch 1 <= N <= 7 COPY_LINEAR packets (+ optional ATOMIC_SWAP64) into one 256B slot."""
    n = len(copies)
    if not (1 <= n <= 7):
        raise ValueError(f"sdma_put_batched_1d supports 1 <= N <= 7 copies, got {n}")

    eff_row = (fx.Int32(q_row) < fx.Int32(8)).select(
        fx.Int32(q_row) * fx.Int32(cl.Q_PER_PEER) + fx.Int32(q_sub),
        fx.Int32(q_row),
    )
    h_row_va = handles_va + fx.Int64(eff_row) * fx.Int64(cl.H_ROW_BYTES)
    base, slot_va, pad_base, pad_next, has_pad, ok = _sdma_reserve_slot_with_pad(
        h_row_va, cl.SDMA_BATCH_SLOT_BYTES, mp=mp
    )
    if ok != fx.Int32(0):
        dw_off = 0
        for i in fx.range_constexpr(n):
            src_va, dst_va, nbytes = copies[i]
            _emit_copy_linear(slot_va, dw_off, src_va, dst_va, fx.Int32(nbytes))
            dw_off += 7

        if fx.const_expr(emit_signal):
            _emit_atomic_swap64(slot_va, dw_off, flag_va, epoch_u64)
            dw_off += 8

        if dw_off & 1:
            _write_dw(slot_va, dw_off, PKT_NOP_DW0)
            dw_off += 1
        for dw in fx.range_constexpr(dw_off, 64, 2):
            isa.sys_st_u64(slot_va + fx.Int64(dw * 4), fx.Int64(0))

        _sdma_commit_slot_with_pad(
            h_row_va,
            base,
            base + fx.Int64(cl.SDMA_BATCH_SLOT_BYTES),
            pad_base,
            pad_next,
            has_pad,
            mp=mp,
        )


@flyc.jit
def sdma_prepost_poll_1d(
    handles_va: fx.Int64,
    q_row: fx.Int32,
    poll_va: fx.Int64,
    src_va: fx.Int64,
    dst_va: fx.Int64,
    nbytes: fx.Int32,
    flag_va: fx.Int64,
    epoch_u32: fx.Int32,
    *,
    mp: bool = False,
) -> None:
    """Pre-post [POLL_REGMEM(6) + COPY_LINEAR(7) + ATOMIC_SWAP64(8)] in 128B slot."""
    h_row_va = handles_va + fx.Int64(q_row) * fx.Int64(cl.H_ROW_BYTES)
    base, slot_va, ok = sdma_reserve_slot(h_row_va, cl.SDMA_SLOT_BYTES, mp=mp)
    if ok != fx.Int32(0):
        _write_dw(slot_va, 0, PKT_POLL_REGMEM_EQ_DW0)
        _write_dw(slot_va, 1, fx.Int32(poll_va & fx.Int64(0xFFFFFFFF)))
        _write_dw(slot_va, 2, fx.Int32(poll_va >> 32))
        _write_dw(slot_va, 3, fx.Int32(epoch_u32))
        _write_dw(slot_va, 4, fx.Int32(-1))
        _write_dw(slot_va, 5, _POLL_INTERVAL_RETRY)

        _emit_copy_linear(slot_va, 6, src_va, dst_va, fx.Int32(nbytes))
        _emit_atomic_swap64(slot_va, 13, flag_va, fx.Int64(fx.Uint32(epoch_u32)))

        for dw in fx.range_constexpr(21, 32):
            _write_dw(slot_va, dw, PKT_NOP_DW0)

        sdma_commit_and_ring(h_row_va, base, base + fx.Int64(cl.SDMA_SLOT_BYTES), mp=mp)


@flyc.jit
def sdma_prepost_poll_2d_subwin(
    handles_va: fx.Int64,
    q_row: fx.Int32,
    poll_va: fx.Int64,
    src_va: fx.Int64,
    src_pitch: fx.Int32,
    dst_va: fx.Int64,
    dst_pitch: fx.Int32,
    rect_x: fx.Int32,
    rect_y: fx.Int32,
    flag_va: fx.Int64,
    epoch_u32: fx.Int32,
    *,
    mp: bool = False,
) -> None:
    """Pre-post [POLL_REGMEM(6) + COPY_LARGE_SUB_WINDOW(20) + ATOMIC_SWAP64(8)] in 256B slot."""
    h_row_va = handles_va + fx.Int64(q_row) * fx.Int64(cl.H_ROW_BYTES)
    base, slot_va, pad_base, pad_next, has_pad, ok = _sdma_reserve_slot_with_pad(
        h_row_va, cl.SDMA_BATCH_SLOT_BYTES, mp=mp
    )
    if ok != fx.Int32(0):
        _write_dw(slot_va, 0, PKT_POLL_REGMEM_EQ_DW0)
        _write_dw(slot_va, 1, fx.Int32(poll_va & fx.Int64(0xFFFFFFFF)))
        _write_dw(slot_va, 2, fx.Int32(poll_va >> 32))
        _write_dw(slot_va, 3, fx.Int32(epoch_u32))
        _write_dw(slot_va, 4, fx.Int32(-1))
        _write_dw(slot_va, 5, _POLL_INTERVAL_RETRY)

        empty = (fx.Int32(rect_x) <= fx.Int32(0)) | (fx.Int32(rect_y) <= fx.Int32(0))
        if empty:
            for dw in fx.range_constexpr(6, 26):
                _write_dw(slot_va, dw, PKT_NOP_DW0)
        else:
            _write_dw(slot_va, 6, PKT_COPY_LARGE_SUB_WIN_DW0)
            _write_dw(slot_va, 7, fx.Int32(src_va & fx.Int64(0xFFFFFFFF)))
            _write_dw(slot_va, 8, fx.Int32(src_va >> 32))
            _write_dw(slot_va, 9, 0)
            _write_dw(slot_va, 10, 0)
            _write_dw(slot_va, 11, 0)
            _write_dw(slot_va, 12, fx.Int32(src_pitch) - fx.Int32(1))
            _write_dw(slot_va, 13, 0)
            _write_dw(slot_va, 14, 0)
            _write_dw(slot_va, 15, fx.Int32(dst_va & fx.Int64(0xFFFFFFFF)))
            _write_dw(slot_va, 16, fx.Int32(dst_va >> 32))
            _write_dw(slot_va, 17, 0)
            _write_dw(slot_va, 18, 0)
            _write_dw(slot_va, 19, 0)
            _write_dw(slot_va, 20, fx.Int32(dst_pitch) - fx.Int32(1))
            _write_dw(slot_va, 21, 0)
            _write_dw(slot_va, 22, 0)
            _write_dw(slot_va, 23, fx.Int32(rect_x) - fx.Int32(1))
            _write_dw(slot_va, 24, fx.Int32(rect_y) - fx.Int32(1))
            _write_dw(slot_va, 25, 0)

        _emit_atomic_swap64(slot_va, 26, flag_va, fx.Int64(fx.Uint32(epoch_u32)))

        for dw in fx.range_constexpr(34, 64):
            _write_dw(slot_va, dw, PKT_NOP_DW0)

        _sdma_commit_slot_with_pad(
            h_row_va,
            base,
            base + fx.Int64(cl.SDMA_BATCH_SLOT_BYTES),
            pad_base,
            pad_next,
            has_pad,
            mp=mp,
        )


@flyc.jit
def wait_ipc_flags_sys(
    ipc_me_va: fx.Int64,
    phase: int,
    sub_idx: fx.Int32 | int,
    rank: fx.Int32,
    epoch_i32: fx.Int32,
    world: int,
    lane: fx.Int32,
    err_va: fx.Int64,
    *,
    include_self: bool = False,
    active_peer_mask: fx.Int32 | None = None,
    timeout_ticks: int = cl.DEFAULT_TIMEOUT_TICKS,
) -> None:
    """Wave-0 lane-parallel system-scope poll until all waited peers >= epoch."""
    if fx.const_expr(world > 1):
        base_off = (
            fx.Int64(phase) * fx.Int64(cl.MAX_IPC_SUB_IDX) + fx.Int64(sub_idx)
        ) * fx.Int64(cl.MAX_WORLD_RANKS * 8)

        if fx.const_expr(active_peer_mask is not None):
            mask_val = fx.Int32(active_peer_mask)
        else:
            mask_val = fx.Int32((1 << world) - 1)
        if fx.const_expr(not include_self):
            mask_val = mask_val & ~(fx.Int32(1) << fx.Int32(rank))

        is_active = (lane < fx.Int32(world)) & (
            ((mask_val >> lane) & fx.Int32(1)) != fx.Int32(0)
        )
        safe_lane = is_active.select(lane, fx.Int32(0))
        flag_va = ipc_me_va + base_off + fx.Int64(safe_lane) * fx.Int64(8)

        seen_lo = isa.sys_ld_u32(flag_va)
        lane_pend = is_active & ((seen_lo - fx.Int32(epoch_i32)) < fx.Int32(0))
        pending = fx.Int64(rocdl.ballot(fx.Int64.ir_type, lane_pend.ir_value()))
        if pending != fx.Int64(0):
            t0 = isa.s_memrealtime()
            iters = fx.Int32(0)
            timed_out = fx.Int32(0)
            while (pending != fx.Int64(0)) & (timed_out == fx.Int32(0)):
                rocdl.s_sleep(1)
                iters = iters + fx.Int32(1)
                if (iters & fx.Int32(63)) == fx.Int32(0):  # noqa: SIM102
                    if (isa.s_memrealtime() - t0) > fx.Int64(timeout_ticks):
                        timed_out = fx.Int32(1)
                seen_lo = isa.sys_ld_u32(flag_va)
                lane_pend = is_active & ((seen_lo - fx.Int32(epoch_i32)) < fx.Int32(0))
                pending = fx.Int64(rocdl.ballot(fx.Int64.ir_type, lane_pend.ir_value()))
            if (
                (timed_out != fx.Int32(0))
                & (lane == fx.Int32(0))
                & (err_va != fx.Int64(0))
            ):
                isa.sys_atomic_or_i32(err_va, fx.Int32(cl.ERR_FLAG))


# ---------------------------------------------------------------------------
# Host KFD Topology Discovery & User-Mode SDMA Queue Manager
# ---------------------------------------------------------------------------
def _read_kfd_props(path: str) -> dict[str, int]:
    props: dict[str, int] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    props[parts[0]] = int(parts[1], 0)
                except ValueError:
                    pass
    return props


def _kfd_node_for_hip_device(hip_dev: int) -> tuple[int, int]:
    import torch

    dev_props = torch.cuda.get_device_properties(hip_dev)
    dom = int(dev_props.pci_domain_id)
    bus = int(dev_props.pci_bus_id)
    dev = int(dev_props.pci_device_id)
    loc = (bus << 8) | (dev << 3)

    for node_dir in sorted(glob.glob("/sys/class/kfd/kfd/topology/nodes/[0-9]*")):
        props_path = os.path.join(node_dir, "properties")
        gid_path = os.path.join(node_dir, "gpu_id")
        if not (os.path.isfile(props_path) and os.path.isfile(gid_path)):
            continue
        props = _read_kfd_props(props_path)
        if props.get("location_id") == loc and props.get("domain", 0) == dom:
            with open(gid_path, encoding="utf-8") as fh:
                gid = int(fh.read().strip(), 0)
            if gid != 0:
                return int(os.path.basename(node_dir)), gid
    raise RuntimeError(
        f"No KFD node found for HIP device {hip_dev} (dom={dom}, bus={bus}, dev={dev})"
    )


def discover_even_sdma_engines(src_kfd_node: int, dst_kfd_node: int) -> list[int]:
    """Return sorted even XGMI SDMA engine IDs (excluding odd erratum engines)."""
    mask = 0
    for link_type in ("io_links", "p2p_links"):
        base = f"/sys/class/kfd/kfd/topology/nodes/{src_kfd_node}/{link_type}"
        if not os.path.isdir(base):
            continue
        for entry in sorted(os.listdir(base)):
            ppath = os.path.join(base, entry, "properties")
            if not os.path.isfile(ppath):
                continue
            props = _read_kfd_props(ppath)
            if props.get("node_to") == dst_kfd_node:
                m = props.get("recommended_sdma_engine_id_mask", 0)
                if m:
                    mask = m
                    break
        if mask:
            break
    even_mask = mask & cl.EVEN_SDMA_ENGINE_MASK
    return [b for b in range(32) if (even_mask >> b) & 1]


class _HsakmtLib:
    _lib = None

    @classmethod
    def get(cls):
        if cls._lib is not None:
            return cls._lib
        so_path = build_ctypes_module("module_grand_moe_hsakmt")
        lib = ctypes.CDLL(so_path)
        lib.gm_sdma_open.restype = ctypes.c_int
        lib.gm_sdma_open.argtypes = []
        lib.gm_sdma_close.restype = ctypes.c_int
        lib.gm_sdma_close.argtypes = []
        lib.gm_sdma_node_for_gpu_id.restype = ctypes.c_int
        lib.gm_sdma_node_for_gpu_id.argtypes = [
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.gm_sdma_create.restype = ctypes.c_int
        lib.gm_sdma_create.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.gm_sdma_destroy.restype = ctypes.c_int
        lib.gm_sdma_destroy.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        cls._lib = lib
        return lib


class GrandSdmaQueues:
    """Host manager for KFD user-mode SDMA queues and uncached H_* handle table."""

    def __init__(
        self,
        rank: int,
        world: int,
        peer_hip_devices: list[int],
        *,
        ring_bytes: int = cl.SDMA_RING_BYTES,
        priority: int = 2,
        tp2_relays: int = 0,
        relay_hip_devices: tuple[int, ...] = (),
        relay_bounce_bytes: int = 0,
        poll_ready_va: int = 0,
    ) -> None:
        if ring_bytes & (ring_bytes - 1) != 0 or ring_bytes < 4096:
            raise ValueError(f"ring_bytes must be power-of-2 >= 4096, got {ring_bytes}")
        if len(peer_hip_devices) != world:
            raise ValueError("peer_hip_devices length must equal world")
        if tp2_relays > 0 and world != 2:
            raise ValueError("tp2_relays only supported when world == 2")
        if tp2_relays > len(relay_hip_devices):
            raise ValueError("Not enough relay_hip_devices for tp2_relays")

        self.rank = rank
        self.world = world
        self.ring_bytes = ring_bytes
        self.lib = _HsakmtLib.get()
        rc = self.lib.gm_sdma_open()
        if rc != 0:
            raise RuntimeError(f"gm_sdma_open failed: {rc}")
        self._opened = True

        self._queues: list[tuple[int, int, int]] = []
        self._shadows: list[int] = []
        self._relay_allocs: list[int] = []
        self.relay_bounce_vas: list[int] = []
        self.relay_poll_vas: list[int] = []

        # Allocate uncached H_* handle table [16, 16] int64 + err uint32 + quiet [16] u64
        self.handles_va = IpcHeap.alloc(cl.MAX_QUEUES * cl.H_ROW_BYTES, fill=0)
        self.err_va = IpcHeap.alloc(4096, fill=0)
        self.quiet_va = IpcHeap.alloc(4096, fill=0)

        import torch

        self.h_host = torch.zeros(
            (cl.MAX_QUEUES, cl.H_WORDS_PER_QUEUE), dtype=torch.int64
        )
        src_kfd, src_gid = _kfd_node_for_hip_device(peer_hip_devices[rank])
        src_hnode = self._hsakmt_node(src_gid)

        # Primary peer queues: rows peer * Q_PER_PEER + q_sub
        for peer in range(world):
            if peer == rank:
                continue
            dst_kfd, _ = _kfd_node_for_hip_device(peer_hip_devices[peer])
            engs = discover_even_sdma_engines(src_kfd, dst_kfd)
            if not engs:
                raise RuntimeError(
                    f"No even SDMA engines for KFD {src_kfd} -> {dst_kfd}"
                )
            for q_sub in range(cl.Q_PER_PEER):
                eng = engs[(peer + q_sub) % len(engs)]
                self._create_row(
                    row=peer * cl.Q_PER_PEER + q_sub,
                    hsakmt_node=src_hnode,
                    engine_id=eng,
                    peer=peer,
                    priority=priority,
                    poll_ready_va=poll_ready_va,
                )

        # TP2 source-to-relay outbound queues: rows 8 .. 8 + R - 1
        for r_idx in range(tp2_relays):
            relay_dev = relay_hip_devices[r_idx]
            dst_kfd, _ = _kfd_node_for_hip_device(relay_dev)
            engs = discover_even_sdma_engines(src_kfd, dst_kfd)
            if not engs:
                raise RuntimeError(
                    f"No even SDMA engines for KFD {src_kfd} -> relay {dst_kfd}"
                )
            r_poll_va = poll_ready_va
            if relay_bounce_bytes > 0:
                b_va, p_va = self._alloc_relay_bounce(
                    relay_dev, peer_hip_devices, relay_bounce_bytes
                )
                self.relay_bounce_vas.append(b_va)
                self.relay_poll_vas.append(p_va)
                if r_poll_va == 0:
                    r_poll_va = p_va
            self._create_row(
                row=8 + r_idx,
                hsakmt_node=src_hnode,
                engine_id=engs[0],
                peer=8 + r_idx,
                priority=priority,
                poll_ready_va=r_poll_va,
            )

        self._upload_handles()

    def _alloc_relay_bounce(
        self,
        relay_dev: int,
        peer_hip_devices: list[int],
        bounce_bytes: int,
    ) -> tuple[int, int]:
        import torch

        hip = IpcHeap._load_hip()
        hip.hipGetLastError.restype = ctypes.c_int
        with torch.cuda.device(relay_dev):
            for pdev in peer_hip_devices:
                if pdev != relay_dev and torch.cuda.can_device_access_peer(
                    relay_dev, pdev
                ):
                    err = hip.hipDeviceEnablePeerAccess(int(pdev), 0)
                    if err != 0:
                        hip.hipGetLastError()
            bounce_va = IpcHeap.alloc(int(bounce_bytes), fill=0)
            poll_va = IpcHeap.alloc(4096, fill=0)
        for pdev in peer_hip_devices:
            if pdev != relay_dev and torch.cuda.can_device_access_peer(pdev, relay_dev):
                with torch.cuda.device(pdev):
                    err = hip.hipDeviceEnablePeerAccess(int(relay_dev), 0)
                    if err != 0:
                        hip.hipGetLastError()
        self._relay_allocs.extend([bounce_va, poll_va])
        return bounce_va, poll_va

    def _hsakmt_node(self, kfd_gpu_id: int) -> int:
        node = ctypes.c_uint32(0)
        rc = self.lib.gm_sdma_node_for_gpu_id(
            ctypes.c_uint64(kfd_gpu_id), ctypes.byref(node)
        )
        if rc != 0:
            raise RuntimeError(f"gm_sdma_node_for_gpu_id({kfd_gpu_id}) failed: {rc}")
        return int(node.value)

    def _create_row(
        self,
        *,
        row: int,
        hsakmt_node: int,
        engine_id: int,
        peer: int,
        priority: int,
        poll_ready_va: int,
    ) -> None:
        out7 = (ctypes.c_uint64 * 7)()
        rc = self.lib.gm_sdma_create(
            ctypes.c_uint32(hsakmt_node),
            ctypes.c_uint32(engine_id),
            ctypes.c_uint64(self.ring_bytes),
            ctypes.c_int(priority),
            out7,
        )
        if rc != 0:
            raise RuntimeError(
                f"gm_sdma_create(node={hsakmt_node}, eng={engine_id}) failed: {rc}"
            )
        ring_va, qid, rptr_va, wptr_va, db_va, init_rptr, init_wptr = [
            int(x) for x in out7
        ]
        self._queues.append((qid, ring_va, self.ring_bytes))
        shadow_va = IpcHeap.alloc(self.ring_bytes, fill=0)
        self._shadows.append(shadow_va)

        r = self.h_host[row]
        r[cl.H_RING] = ring_va
        r[cl.H_RING_BYTES] = self.ring_bytes
        r[cl.H_RPTR] = rptr_va
        r[cl.H_WPTR] = wptr_va
        r[cl.H_DOORBELL] = db_va
        r[cl.H_RESERVE] = init_wptr
        r[cl.H_COMMIT] = init_wptr
        r[cl.H_RPTR_CACHE] = init_rptr
        r[cl.H_QUIET_ADDR] = self.quiet_va + row * 8
        r[cl.H_QUIET_SEQ] = 0
        r[cl.H_ENGINE] = engine_id
        r[cl.H_PEER] = peer
        r[cl.H_SHADOW] = shadow_va
        r[cl.H_VALID] = 1
        r[cl.H_ERR] = self.err_va
        r[cl.H_POLL_READY] = poll_ready_va

    def _upload_handles(self) -> None:
        hip = IpcHeap._load_hip()
        nbytes = cl.MAX_QUEUES * cl.H_ROW_BYTES
        err = hip.hipMemcpy(
            ctypes.c_void_p(self.handles_va),
            ctypes.c_void_p(self.h_host.data_ptr()),
            ctypes.c_size_t(nbytes),
            IpcHeap._HIP_MEMCPY_HOST_TO_DEVICE,
        )
        IpcHeap._hip_check(err, what="hipMemcpy(handles_va)")
        err = hip.hipDeviceSynchronize()
        IpcHeap._hip_check(err, what="hipDeviceSynchronize(handles_va)")

    def add_tp2_relay_bounce_queues(
        self,
        relay_hip_device: int,
        g0_hip_device: int,
        g1_hip_device: int,
        *,
        priority: int = 2,
        poll_ready_va: int = 0,
        bounce_bytes: int = 0,
    ) -> tuple[int, int] | None:
        """Create rows 14 (G0->G1) & 15 (G1->G0) on an idle relay GPU's IOD SDMA."""
        r_kfd, r_gid = _kfd_node_for_hip_device(relay_hip_device)
        r_hnode = self._hsakmt_node(r_gid)
        ret: tuple[int, int] | None = None
        if bounce_bytes > 0:
            b_va, p_va = self._alloc_relay_bounce(
                relay_hip_device, [g0_hip_device, g1_hip_device], bounce_bytes
            )
            self.relay_bounce_vas.append(b_va)
            self.relay_poll_vas.append(p_va)
            if poll_ready_va == 0:
                poll_ready_va = p_va
            ret = (b_va, p_va)
        for row, dst_dev in ((14, g1_hip_device), (15, g0_hip_device)):
            dst_kfd, _ = _kfd_node_for_hip_device(dst_dev)
            engs = discover_even_sdma_engines(r_kfd, dst_kfd)
            if not engs:
                raise RuntimeError(
                    f"No even SDMA engines for relay KFD {r_kfd} -> {dst_kfd}"
                )
            self._create_row(
                row=row,
                hsakmt_node=r_hnode,
                engine_id=engs[row - 14 if len(engs) > 1 else 0],
                peer=row,
                priority=priority,
                poll_ready_va=poll_ready_va,
            )
        self._upload_handles()
        return ret

    def close(self) -> None:
        hip = IpcHeap._load_hip()
        for qid, ring_va, rbytes in reversed(self._queues):
            self.lib.gm_sdma_destroy(
                ctypes.c_uint64(qid),
                ctypes.c_uint64(ring_va),
                ctypes.c_uint64(rbytes),
            )
        self._queues.clear()
        for ptr in reversed(self._relay_allocs):
            hip.hipFree(ctypes.c_void_p(ptr))
        self._relay_allocs.clear()
        self.relay_bounce_vas.clear()
        self.relay_poll_vas.clear()
        for ptr in reversed(self._shadows):
            hip.hipFree(ctypes.c_void_p(ptr))
        self._shadows.clear()
        for attr in ("handles_va", "err_va", "quiet_va"):
            ptr = getattr(self, attr, 0)
            if ptr:
                hip.hipFree(ctypes.c_void_p(ptr))
                setattr(self, attr, 0)
        if getattr(self, "_opened", False):
            self.lib.gm_sdma_close()
            self._opened = False

    def __del__(self) -> None:
        if contextlib is not None:
            with contextlib.suppress(Exception):
                self.close()
