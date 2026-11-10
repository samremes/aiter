# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Per-launch resources of the fused MXFP4 MoE, built once at the top of a
kernel body: thread ids, buffer views of the global operands, copy atoms, the
LDS arena and its per-lane bases, the registers that live across the tile loop,
the persistent tile walk and the barrier/clock/semaphore primitives.

``setup`` takes explicit pointers (``FmoeArgs``), the LDS arena pointer and
``FmoeCfg``, so any ``@flyc.kernel`` body (for example one that appends a TP
combine after the producer) can build them and call the tile helpers."""

from dataclasses import dataclass
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import BFloat16, Float32, Int8, Int16, Int32, T

from .config import KO, SAUX, THREADS, WAVE, FmoeCfg


@dataclass
class FmoeArgs:
    """The producer's global operands as i64 addresses (kernel arguments).
    ``ctrl``: int32 control words (TP mode, section 9.4 of the plan);
    ``aux``: the fp8 output's e8m0 scales S8 or the int16 output's f32 column
    scales sc[D]; ``hws``: the colwin h workspace."""

    o: object
    x: object
    gu: object
    dw: object
    ids: object
    rw: object
    eids: object
    nvalid: object
    xs: object
    gs: object
    ds: object
    sem: object
    p: object
    tokens: object  # i32
    experts: object  # i32
    ctrl: object = None
    aux: object = None
    hws: object = None


def _buffer(base, elem, align, nbytes):
    ptr_ty = fx.PointerType.get(
        elem, address_space=fx.AddressSpace.Global, alignment=align
    )
    view = fx.make_view(fx.inttoptr(ptr_ty, base), fx.make_layout(1 << 30, 1))
    buf = fx.rocdl.make_buffer_tensor(
        fx.Tensor(view), max_size=False, num_records_bytes=nbytes
    )
    return fx.logical_divide(buf, fx.make_layout(1, 1))


def global_ptr(addr):
    """An i64 address as an ``!llvm.ptr<1>``."""
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), addr.ir_value())


def now():
    """The 100 MHz constant clock, low word."""
    return Int32(
        llvm.inline_asm(
            T.i32,
            [],
            "s_memrealtime s[0:1]\ns_waitcnt lgkmcnt(0)\ns_mov_b32 $0, s0",
            "=s,~{s0},~{s1}",
            has_side_effects=True,
        )
    )


def opaque(v):
    """``v`` in a VGPR the optimizer can't see through: constants added to it
    then fold into the 16-bit ds offset instead of each becoming a hoisted
    address register."""
    return Int32(
        llvm.inline_asm(T.i32, [Int32(v).ir_value()], "v_mov_b32 $0, $1", "=v,v")
    )


@flyc.jit
def setup(cfg: FmoeCfg, a: FmoeArgs, arena):
    """Builds the per-launch resources ``r`` every tile helper reads.
    ``arena``: the ``fx.struct`` of the workgroup's LDS (at least
    ``cfg.lm["end"]`` bytes, field ``data``); a fused kernel may pass a
    larger one and use the bytes past the producer's."""
    D, ROWS, slices, ws, pp = cfg.D, cfg.ROWS, cfg.slices, cfg.ws, cfg.pp
    stored, grid, ps_deno = cfg.stored, cfg.grid, cfg.ps_deno
    n_j, n_pairs, n_t, n_groups = cfg.n_j, cfg.n_pairs, cfg.n_t, cfg.n_groups
    n_kb, rpw, lpr, ring, dn_depth = cfg.n_kb, cfg.rpw, cfg.lpr, cfg.ring, cfg.dn_depth
    lm = cfg.lm
    HS_BYTES = lm["hs_bytes"]
    RELAY_PITCH = lm["pitch"]
    RELAY = lm["relay"]
    OFF_RELAY = lm["off_relay"]
    OFF_XS = lm["off_xs"]
    OFF_STAGE = lm["off_stage"]
    h_panel = lm["h_panel"]
    off_hs = lm["off_hs"]
    r = SimpleNamespace(cfg=cfg, a=a)

    tid = fx.Int32(fx.thread_idx.x)
    bid = fx.Int32(fx.block_idx.x)
    wave = rocdl.readfirstlane(T.i32, tid // WAVE)
    lane = tid % WAVE
    lane16 = lane % 16
    kgrp = lane // 16
    # The wave's index in its role (waves 4-7 are the output waves under
    # ws 1, the down waves under ws 2), and the wave whose relay rows it
    # merges: under ws 1, output wave 4 + w merges compute wave w's rows.
    cw = wave % 4 if const_expr(ws) else wave
    mw = cw
    r.tid, r.bid, r.wave, r.lane, r.lane16, r.kgrp, r.cw, r.mw = (
        tid,
        bid,
        wave,
        lane,
        lane16,
        kgrp,
        cw,
        mw,
    )

    tokens64 = fx.Int64(a.tokens)
    r.tokens64 = tokens64
    r.x_src = _buffer(a.x, T.i8, 16, tokens64 * (D // 2))  # padding token reads 0
    r.xs_src = _buffer(a.xs, T.i32, 4, fx.Int64(1 << 30))
    r.ids_src = _buffer(a.ids, T.i32, 4, fx.Int64(1 << 30))
    r.rw_src = _buffer(a.rw, T.f32, 4, fx.Int64(1 << 30))
    r.eids_src = _buffer(a.eids, T.i32, 4, fx.Int64(1 << 30))
    r.nvalid_src = _buffer(a.nvalid, T.i32, 4, fx.Int64(4))
    r.o_dst = _buffer(a.o, T.bf16, 4, tokens64 * (D * 2))  # padding rows drop
    # Stored partials P[T, stored, D] (slots below ``stored``): the slot
    # rides in soffset, the token in voffset, so padding rows drop as in O.
    r.p_dst = _buffer(a.p, T.bf16, 4, tokens64 * (max(stored, 1) * D * 2))
    r.p_dst2 = _buffer(a.p, T.bf16, 4, fx.Int64((1 << 31) - 1))
    r.p_i32 = _buffer(a.p, T.i32, 16, tokens64 * (max(stored, 1) * D * 2))

    def sload(src, idx):
        return rocdl.s_buffer_load(fx.get_iter(src), idx)

    r.sload = sload
    r.load_i32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Int32)
    r.load_f32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Float32)
    r.load_w = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), 32)
    r.dma16 = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)
    r.dma4 = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS32b(), 32)
    read16 = fx.make_copy_atom(fx.UniversalCopy128b(), Int32)
    r.read16 = read16
    r.write8 = fx.make_copy_atom(fx.UniversalCopy64b(), BFloat16)
    r.atomic_bf16x2 = fx.make_copy_atom(fx.rocdl.BufferAtomicPkAdd(BFloat16), BFloat16)
    r.store_bf16x2 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(SAUX), BFloat16)
    r.store_x4 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(SAUX), 32)
    if const_expr("store" in KO):
        r.atomic_bf16x2 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), BFloat16)

    def vload(atom, src, idx, elem):
        frag = fx.make_rmem_tensor(1, elem)
        fx.copy(atom, fx.slice(src, (None, idx)), frag)
        return frag.load()[0]

    r.vload = vload
    lds = fx.SharedAllocator().allocate(arena).peek()
    lds_data_ptr = lds.data.ptr
    r.lds = lds
    lds_i8 = fx.recast_iter(
        fx.PointerType.get(Int8.ir_type, fx.AddressSpace.Shared, 512), lds_data_ptr
    )
    r.lds_i8 = lds_i8
    r.lds_u8 = fx.recast_iter(Int8, lds_data_ptr)
    r.lds_i16 = fx.recast_iter(Int16, lds_data_ptr)
    lds_i32 = fx.recast_iter(Int32, lds_data_ptr)
    r.lds_i32 = lds_i32
    r.lds_bf16 = fx.recast_iter(
        fx.PointerType.get(BFloat16.ir_type, fx.AddressSpace.Shared, 8),
        lds_data_ptr,
    )

    # Token panel: dense (token 16, byte 128) rows under Swizzle(3, 4, 4);
    # groups, halves and buffers stack above bit 10, which the swizzle
    # leaves alone, so only the in-group offset goes through the layout.
    panel_swz = fx.make_composed_layout(
        fx.static(fx.SwizzleType.get(3, 4, 4)),
        fx.make_ordered_layout((16, 128), (1, 0)),
    )

    def panel_off(t, byte):
        return fx.get_scalar(fx.crd2idx((t, byte), panel_swz))

    def stack_off(kh, gi):
        return kh * (ROWS * 128) + gi * 2048

    r.panel_off, r.stack_off = panel_off, stack_off
    # B reads: token lane16, 16-byte chunk 4 mm + kgrp of the 128-byte row.
    b_off = [panel_off(lane16, mm * 64 + kgrp * 16) // 4 for mm in range_constexpr(2)]
    r.b_off = b_off
    # DMA: lane l lands on token 8 b + (l >> 3), physical chunk l & 7;
    # the swizzle is an involution, so it names the logical chunk too.
    r.dma_byte = [
        panel_off(8 * b + lane // 8, lane % 8 * 16) % 128 for b in range_constexpr(2)
    ]

    def read_frag(off_i32):
        frag = fx.make_rmem_tensor(4, Int32)
        fx.copy(
            read16,
            fx.make_view(fx.add_offset(lds_i32, off_i32), fx.make_layout(4, 1)),
            frag,
        )
        return fx.memref_load_vec(frag)

    r.read_frag = read_frag

    # LDS past 64 KiB goes through per-lane bases. The h panels: B reads
    # (chunk half mm) and the requant's 2-byte writes (column pair p: chunk
    # 4 p + w, byte 2 kgrp; the odd tile of the pair is 8 bytes on).
    def h_bases(hb):
        """The h panel and h scale bases of h buffer ``hb`` (0 but under
        ws 2): B reads, requant writes, scale writes and reads."""
        hp = hb * (slices * h_panel // 4)  # i32
        hq = hb * (HS_BYTES // 4)
        st_b = [opaque(OFF_STAGE // 4 + hp + b_off[mm]) for mm in range_constexpr(2)]
        st_w = [
            opaque(
                (OFF_STAGE + panel_off(lane16, p * 64 + wave * 16 + kgrp * 2)) // 2
                + hp * 2
            )
            for p in range_constexpr(n_pairs)
        ]
        hs_w = opaque(off_hs + hq * 4 + (wave * 16 + lane16) * 4)  # bytes
        hs_r = opaque(off_hs // 4 + hq + lane)
        return st_b, st_w, hs_w, hs_r

    r.h_bases = h_bases
    r.h_base0 = None
    if const_expr(not pp):
        r.h_base0 = h_bases(0)
    r.xs_r = opaque(OFF_XS // 4 + lane)
    # One base per relay slot: past the first slot a 128-row relay's
    # offsets overflow the 16-bit ds offset.
    r.relay_w = [
        opaque(
            (OFF_RELAY + slot * RELAY) // 2 + lane16 * RELAY_PITCH + cw * 32 + kgrp * 4
        )
        for slot in range_constexpr(2)
    ]
    r.relay_r = [
        opaque((OFF_RELAY + slot * RELAY) // 4 + mw * (rpw * RELAY_PITCH // 2) + lane)
        for slot in range_constexpr(2)
    ]

    # Wide partial stores: 16 bytes a lane, lpr lanes a relay row, so one
    # store covers rpi whole rows (rows lane_row of the instruction).
    lane_row = lane // lpr
    r.lane_row = lane_row
    r.relay_r4 = [
        opaque(
            (OFF_RELAY + slot * RELAY) // 4
            + mw * (rpw * RELAY_PITCH // 2)
            + lane_row * (RELAY_PITCH // 2)
            + lane % lpr * 4
        )
        for slot in range_constexpr(2)
    ]

    atoms = {
        (osa, osb): fx.make_mma_atom(
            fx.rocdl.cdna4.MFMA_Scale(
                16,
                16,
                128,
                fx.Float4E2M1FN,
                fx.Float4E2M1FN,
                opsel_a=osa,
                opsel_b=osb,
            )
        )
        for osa in range_constexpr(4)
        for osb in range_constexpr(4)
    }

    def mfma(c_out, a_, b, c_in, osa, osb, sa, sb):
        fx.gemm(atoms[(osa, osb)], c_out, a_, b, c_in, scale_a=sa, scale_b=sb)

    def mfma_run(jobs, side=(), pre=None):
        """Issues the MFMA thunks ``jobs``; the ``side`` thunks (loads)
        spread evenly between them, so a full memory queue stalls them
        rather than the MFMAs. ``pre[i]`` runs just before job i."""
        n_side = len(side)
        for i, job in enumerate(jobs):
            if const_expr(pre is not None and i in pre):
                pre[i]()
            for k in range_constexpr(
                n_side * i // len(jobs), n_side * (i + 1) // len(jobs)
            ):
                side[k]()
            job()

    r.mfma, r.mfma_run = mfma, mfma_run

    # Registers that live across the loops.
    zero = fx.make_rmem_tensor(4, Float32)
    zero.store(fx.full(4, 0.0, Float32))
    r.zero = zero
    r.acc_g = [
        [fx.make_rmem_tensor(4, Float32) for _ in range_constexpr(n_groups)]
        for _ in range_constexpr(n_j)
    ]
    r.acc_u = [
        [fx.make_rmem_tensor(4, Float32) for _ in range_constexpr(n_groups)]
        for _ in range_constexpr(n_j)
    ]
    r.y = [
        [fx.make_rmem_tensor(4, Float32) for _ in range_constexpr(n_groups)]
        for _ in range_constexpr(n_t)
    ]  # [t][gi]
    r.b_dn = [
        [fx.make_rmem_tensor(4, Int32) for _ in range_constexpr(n_kb)]
        for _ in range_constexpr(2)
    ]  # [buffer][kb]
    # The gate/up weight ring: one phase (kh, projection) of a step a
    # buffer, its two 128-K MFMAs per tile and one scale dword per pair.
    r.w_r = [
        [
            [fx.make_rmem_tensor(4, Int32) for _ in range_constexpr(2)]
            for _ in range_constexpr(n_j)
        ]
        for _ in range_constexpr(ring)
    ]  # [buffer][j][mm]
    r.s_r = [
        [fx.make_rmem_tensor(1, Int32) for _ in range_constexpr(n_pairs)]
        for _ in range_constexpr(ring)
    ]  # [buffer][pair]
    r.w_d = [
        [
            [fx.make_rmem_tensor(4, Int32) for _ in range_constexpr(n_kb)]
            for _ in range_constexpr(n_t)
        ]
        for _ in range_constexpr(dn_depth)
    ]  # [buffer][t][kb]
    r.s_d = [
        [
            [fx.make_rmem_tensor(1, Int32) for _ in range_constexpr(n_kb // 2)]
            for _ in range_constexpr(n_t // 2)
        ]
        for _ in range_constexpr(dn_depth)
    ]  # [buffer][pair][chunk]

    # Persistent walk: pid % 8 picks the XCD; each XCD takes a contiguous
    # run of (row block, column tile) pairs, column tile fastest. The last,
    # partial round goes to every other slot of all XCDs alike.
    xcd = bid % 8
    slot = bid // 8
    r.lin = xcd * (grid // 8) + slot
    n_valid = sload(r.nvalid_src, 0)
    n_work = (n_valid + (ROWS - 1)) // ROWS * ps_deno
    r.n_work = n_work
    r.full = n_work // grid
    r.tail = slot % 2 * (grid // 2) + xcd * (grid // 16) + slot // 2
    n_tail = n_work - r.full * grid
    r.n_tiles = r.full + (r.tail < n_tail).select(fx.Int32(1), fx.Int32(0))
    # tail split2: tail slots t and t + grid / 2 (one XCD) share tail tile t.
    r.tail_w = r.tail
    r.split = fx.Int32(0)
    r.half = fx.Int32(0)
    r.n_target = n_work
    if const_expr(cfg.tail == "split2"):
        hg = fx.Int32(grid // 2)
        sp = (n_tail > fx.Int32(0)) & (n_tail <= hg)
        tw = r.tail % hg
        r.split = sp.select(fx.Int32(1), fx.Int32(0))
        r.tail_w = sp.select(tw, r.tail)
        r.half = (sp & (r.tail >= hg)).select(fx.Int32(1), fx.Int32(0))
        r.n_tiles = r.full + (r.tail_w < n_tail).select(fx.Int32(1), fx.Int32(0))
        r.n_target = n_work + sp.select(n_tail, fx.Int32(0))

    # Down admission: a device-wide count of workgroups in their down phase.
    sem = global_ptr(a.sem)
    r.sem = sem

    def barrier():
        """``gpu.barrier`` that is never merged into an adjacent one (the
        canonicalizer drops back-to-back barriers): under ``ws`` the output
        waves count the compute waves' barriers one for one."""
        if const_expr("wait" in KO):
            t_in = now()
        llvm.inline_asm(None, [], "", "", has_side_effects=True)
        gpu.barrier()
        if const_expr("wait" in KO):  # noqa: SIM102
            # Barrier wait ticks of waves 0 and 4, summed over the launch.
            if tid % THREADS == 0:
                at = a.sem + fx.Int64(16 + 16384 + bid * 2 + tid // THREADS) * 4
                llvm.atomicrmw(
                    llvm.AtomicBinOp.add,
                    global_ptr(at),
                    (now() - t_in).ir_value(),
                    llvm.AtomicOrdering.monotonic,
                    syncscope="agent",
                    alignment=4,
                )

    def step_barrier():
        """The gate/up step and down turn barrier: unmergeable under ws 2,
        where the two roles count each other's barriers."""
        if const_expr(pp):
            barrier()
        else:
            gpu.barrier()

    def idle(n):
        """ws 2: a role with no tile this round passes the other's barriers."""
        for _ in range(n):
            barrier()

    def trace(it, k):
        """KO=trace: the clock at point k of tile it, at sem[16 + ...]."""
        if const_expr("trace" in KO):
            at = a.sem + fx.Int64((bid * 16 + it) * 4 + k + 16) * 4
            llvm.store(now().ir_value(), global_ptr(at))

    def sem_add(v):
        llvm.atomicrmw(
            llvm.AtomicBinOp.add,
            sem,
            fx.Int32(v).ir_value(),
            llvm.AtomicOrdering.monotonic,
            syncscope="agent",
            alignment=4,
        )

    def sem_load():
        return Int32(
            llvm.load(
                T.i32,
                sem,
                ordering=llvm.AtomicOrdering.monotonic,
                syncscope="agent",
                alignment=4,
            )
        )

    r.barrier, r.step_barrier, r.idle, r.trace = barrier, step_barrier, idle, trace
    r.sem_add, r.sem_load = sem_add, sem_load
    return r
