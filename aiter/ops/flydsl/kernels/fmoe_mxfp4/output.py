# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The output side of a tile: the relay epilogue variants (fp8 1x32 and packed
int16; bf16 is inline in ``down``), the merge of relay turns into O / P (bf16
atomics, stored bf16 partials and their hybrid, fp8 partials with e8m0
scales, packed int16 u32 atomics), the ws=1 output-wave loop, and the TP
publish primitives."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import BFloat16, Float32, Int8, Int32, T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.mxfp4_gemm_common import _e8m0_from_amax

from .config import AUX, CTRL_OVF, KO, WAVE, FmoeCfg
from .res import _buffer, global_ptr, opaque

FP8_MAX = 448.0  # float8_e4m3fn


def out_views(cfg: FmoeCfg, r):
    """The global views and LDS bases the non-bf16 outputs need (built once,
    after ``setup``): fp8 P8 / S8 and their relay bases, int16 O32 and the
    LDS table of 1 / sc."""
    D, TURN_N = cfg.D, cfg.TURN_N
    lm = cfg.lm
    RELAY, PITCH, OFF_RELAY = lm["relay"], lm["pitch"], lm["off_relay"]
    a, lane16, kgrp, cw, mw, rpw = r.a, r.lane16, r.kgrp, r.cw, r.mw, cfg.rpw
    if const_expr(cfg.out == "fp8_1x32"):
        rows = r.tokens64 * cfg.topk
        r.p8_i32 = _buffer(a.p, T.i32, 16, rows * D)
        r.s8_i32 = _buffer(a.aux, T.i32, 4, rows * (D // 32))
        # Epilogue writes: a dword (4 fp8) at token lane16, byte cw 32 + 4 kgrp
        # (i32 units), and the scale byte of group cw at byte TURN_N + cw.
        r.relay_w8 = [
            opaque((OFF_RELAY + s * RELAY) // 4 + lane16 * (PITCH // 2) + cw * 8 + kgrp)
            for s in range_constexpr(2)
        ]
        r.relay_ws8 = [
            opaque(OFF_RELAY + s * RELAY + lane16 * PITCH * 2 + TURN_N + cw)
            for s in range_constexpr(2)
        ]
        # Merge scale reads: lane l < 32 reads dword l // 16 of row l % 16.
        r.relay_rs8 = [
            opaque(
                (OFF_RELAY + s * RELAY) // 4
                + (mw * rpw + r.lane % rpw) * (PITCH // 2)
                + TURN_N // 4
                + r.lane // rpw % 2
            )
            for s in range_constexpr(2)
        ]
        r.store_i32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Int32)
    if const_expr(cfg.out == "int16_atomic"):
        r.o32 = _buffer(a.o, T.i32, 4, r.tokens64 * (D * 2))
        r.ovf = fx.make_rmem_tensor(1, Int32)
        r.ovf.store(Vec.filled(1, fx.Int32(0), Int32))
        r.lds_f32 = fx.recast_iter(Float32, r.lds.data.ptr)
        # 1 / sc in LDS, f32 [D]: the epilogue lane reads its four columns.
        r.sc_r = opaque(
            lm["off_sc"] // 4 + cw * 32 + kgrp * 4
        )  # + turn TURN_N + 128 (t // 2) + 16 (t % 2)


@flyc.jit
def load_col_scales(cfg: FmoeCfg, r):
    """int16 output: 1 / sc[D] into LDS (every thread, once a launch; the
    caller's next barrier publishes it)."""
    D = cfg.D
    sc_src = _buffer(r.a.aux, T.f32, 4, fx.Int64(D * 4))
    load = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Float32)
    vload, lds_f32 = r.vload, r.lds_f32
    for i in range_constexpr((D + cfg.threads - 1) // cfg.threads):
        col = r.tid + i * cfg.threads
        if col < D:
            v = vload(load, sc_src, col, Float32)
            inv = (v > fx.Float32(0.0)).select(fx.Float32(1.0) / v, fx.Float32(0.0))
            fx.ptr_store(inv, fx.add_offset(lds_f32, cfg.lm["off_sc"] // 4 + col))


def epilogue_store(cfg: FmoeCfg, r, turn, slot, gi, rw):
    """Group ``gi``'s down results of ``turn`` times the routing weight ``rw``
    into relay ``slot``, for the fp8 1x32 and packed int16 outputs."""
    n_t, TURN_N, PITCH = cfg.n_t, cfg.TURN_N, cfg.lm["pitch"]
    y = r.y
    if const_expr(cfg.out == "fp8_1x32"):
        # Pair q of 16-column tiles (2q, 2q + 1) is the 32 columns
        # 128 q + 32 cw + [0, 32) of the turn: 8 values a lane, the 4 kgrp
        # lanes of a token hold the group.
        for q in range_constexpr(n_t // 2):
            vs = [y[2 * q + j][gi].load() * Vec.filled(4, rw, Float32) for j in (0, 1)]
            m = fx.Float32(0.0)
            for j in range_constexpr(2):
                for rr in range_constexpr(4):
                    m = fx.maxnumf(m, fx.maxnumf(vs[j][rr], -vs[j][rr]))
            m = fx.maxnumf(m, m.shuffle_xor(16, WAVE))
            m = fx.maxnumf(m, m.shuffle_xor(32, WAVE))
            e8, _ = _e8m0_from_amax(m, max_norm=FP8_MAX)
            inv = ((fx.Int32(254) - e8) << fx.Int32(23)).bitcast(fx.Float32)
            fx.ptr_store(
                e8.to(Int8),
                fx.add_offset(
                    r.lds_u8, r.relay_ws8[slot] + gi * 16 * PITCH * 2 + 4 * q
                ),
            )
            for j in range_constexpr(2):
                v = [(vs[j][rr] * inv).ir_value() for rr in range_constexpr(4)]
                pk = rocdl.cvt_pk_fp8_f32(T.i32, v[0], v[1], fx.Int32(0).ir_value(), 0)
                pk = rocdl.cvt_pk_fp8_f32(T.i32, v[2], v[3], pk, 1)
                off = r.relay_w8[slot] + gi * 16 * (PITCH // 2) + 32 * q + 4 * j
                fx.ptr_store(Int32(pk), fx.add_offset(r.lds_i32, off))
        return
    # int16: q = rint(v / sc[col]) as signed int16 pairs in a dword,
    # lo = column 2c, hi = 2c + 1, packed by addition (exact mod 2^32).
    lim = 32767 // max(cfg.topk, 1)
    for tt in range_constexpr(n_t):
        v = y[tt][gi].load() * Vec.filled(4, rw, Float32)
        isc = r.read_frag(
            r.sc_r + turn * TURN_N + 128 * (tt // 2) + 16 * (tt % 2)
        ).bitcast(Float32)
        qv = []
        n_ovf = fx.Int32(0)
        for rr in range_constexpr(4):
            x = fx.math.roundeven(v[rr] * isc[rr])
            x = fx.maxnumf(fx.minnumf(x, fx.Float32(32767.0)), fx.Float32(-32767.0))
            qi = x.to(Int32)
            n_ovf = n_ovf + (fx.maxnumf(x, -x) > fx.Float32(float(lim))).select(
                fx.Int32(1), fx.Int32(0)
            )
            qv.append(qi)
        r.ovf.store(Vec.filled(1, r.ovf.load()[0] + n_ovf, Int32))
        lo = qv[0] + (qv[1] << fx.Int32(16))
        hi = qv[2] + (qv[3] << fx.Int32(16))
        frag = fx.make_rmem_tensor(4, BFloat16)
        frag.store(Vec.from_elements([lo, hi], dtype=Int32).bitcast(BFloat16))
        idx = r.relay_w[slot] + (gi * 16 * PITCH + 128 * (tt // 2) + 16 * (tt % 2))
        fx.copy(
            r.write8,
            frag,
            fx.make_view(fx.add_offset(r.lds_bf16, idx), fx.make_layout(4, 1)),
        )


@flyc.jit
def flush_overflow(cfg: FmoeCfg, r):
    """int16: lanes that saw a contribution past 32767 / topk add their count
    to ctrl[CTRL_OVF] (zero means no int16 lane can have wrapped)."""
    n = r.ovf.load()[0]
    if n > 0:
        llvm.atomicrmw(
            llvm.AtomicBinOp.add,
            global_ptr(r.a.ctrl + fx.Int64(CTRL_OVF * 4)),
            n.ir_value(),
            llvm.AtomicOrdering.monotonic,
            syncscope="agent",
            alignment=4,
        )


@flyc.jit
def make_merge(cfg: FmoeCfg, r, row0):
    """The merge of a tile's relay turns into O (or P), for relay rows
    ``rpw mw ..``: by the compute waves, or by the output waves under
    ``ws``. Returns ``merge(turn, slot, part, n_part)``."""
    D, TURN_N, stored = cfg.D, cfg.TURN_N, cfg.stored
    rpw, rpi, n_dw, lpr, wide = cfg.rpw, cfg.rpi, cfg.n_dw, cfg.lpr, cfg.wide
    RELAY_PITCH = cfg.lm["pitch"]
    lane, mw, lane_row, bid = r.lane, r.mw, r.lane_row, r.bid
    lds_i32, relay_r, relay_r4, read16 = r.lds_i32, r.relay_r, r.relay_r4, r.read16
    o_dst, p_dst, p_dst2, p_i32 = r.o_dst, r.p_dst, r.p_dst2, r.p_i32
    store_bf16x2, store_x4 = r.store_bf16x2, r.store_x4
    # The wave's rpw relay rows: lane l holds the token of row l % rpw,
    # read out wave-uniform per row.
    o32_rsrc = None
    if const_expr(cfg.out == "int16_atomic"):
        o32_rsrc = rocdl.get_buffer_rsrc(fx.get_iter(r.o32))
    out_id_v = r.vload(r.load_i32, r.ids_src, row0 + mw * rpw + lane % rpw, Int32)
    out_tok_v = out_id_v & 0xFFFFFF

    def out_tok(rw_):
        return Int32(rocdl.readlane(T.i32, out_tok_v.ir_value(), rw_))

    def out_slot(rw_):
        return Int32(rocdl.readlane(T.i32, out_id_v.ir_value(), rw_)) >> 24

    def merge(turn, slot, part, n_part):
        """Adds part ``part`` of ``n_part`` of the wave's relay rows into O:
        n_dw dwords a row a lane, each atomic one contiguous 256-byte run."""
        if const_expr(cfg.out == "fp8_1x32"):
            merge_fp8(turn, slot, part, n_part)
            return
        if const_expr(wide):
            n_q = rpw // rpi
            qs = list(range(n_q))[part * n_q // n_part : (part + 1) * n_q // n_part]
            if const_expr(len(qs) > 1):
                merge_batch(turn, slot, qs)
            else:
                for q in qs:
                    merge_wide(turn, slot, q)
            return
        n_item = rpw * n_dw
        sel = list(range(n_item))[
            part * n_item // n_part : (part + 1) * n_item // n_part
        ]
        pairs = [
            fx.ptr_load(
                fx.add_offset(
                    lds_i32,
                    relay_r[slot] + (i // n_dw * (RELAY_PITCH // 2) + i % n_dw * 64),
                )
            )
            for i in sel
        ]
        # The turn offset rides in soffset; the token row stays in
        # voffset, the only part the range check sees.
        atom = r.atomic_bf16x2.set_value("soffset", turn * TURN_N)
        for i, pair in zip(sel, pairs):
            if const_expr("atomic" in KO):
                continue
            col = (i % n_dw) * 128 + lane * 2
            tok = out_tok(i // n_dw)
            if const_expr(cfg.out == "int16_atomic"):
                # buffer_atomic_add_u32; padding rows (token T) drop on range.
                llvm.call_intrinsic(
                    T.i32,
                    "llvm.amdgcn.raw.ptr.buffer.atomic.add.i32",
                    [
                        Int32(pair).ir_value(),
                        o32_rsrc,
                        ((tok * (D // 2) + (i % n_dw) * 64 + lane) * 4).ir_value(),
                        Int32(turn * (TURN_N * 2)).ir_value(),
                        fx.Int32(0).ir_value(),
                    ],
                    [],
                    [],
                )
                continue
            frag = fx.make_rmem_tensor(2, BFloat16)
            frag.store(Vec.from_elements([Int32(pair)], dtype=Int32).bitcast(BFloat16))
            if const_expr("hot" in KO):
                tok = tok & 127
            if const_expr(AUX >= 0):
                vd = Vec.from_elements([Int32(pair)], dtype=Int32).bitcast(BFloat16)
                rocdl.raw_ptr_buffer_atomic_fadd(
                    vd,
                    rocdl.get_buffer_rsrc(fx.get_iter(o_dst)),
                    (tok * D + col) * 2,
                    Int32(turn * TURN_N * 2),
                    aux=AUX,
                )
            elif const_expr(stored == 0):
                fx.copy(atom, frag, fx.slice(o_dst, (None, tok * D + col)))
            else:
                out_part(atom, frag, tok, out_slot(i // n_dw), col, turn, i // n_dw)

    def merge_fp8(turn, slot, part, n_part):
        """fp8: 16 bytes a lane, lpr lanes a relay row; the part with the
        last rows also stores the rows' e8m0 scales (TURN_N / 32 bytes a
        row, a dword a lane for lanes < 2 rpw)."""
        n_q = rpw // rpi
        qs = list(range(n_q))[part * n_q // n_part : (part + 1) * n_q // n_part]
        k = cfg.topk
        store_i32 = r.store_i32
        frags = []
        for q in qs:
            frag = fx.make_rmem_tensor(4, Int32)
            fx.copy(
                read16,
                fx.make_view(
                    fx.add_offset(
                        lds_i32, relay_r4[slot] + q * rpi * (RELAY_PITCH // 2)
                    ),
                    fx.make_layout(4, 1),
                ),
                frag,
            )
            frags.append(frag)
        last = part + 1 == n_part
        sc = None
        if const_expr(last):
            sc = fx.ptr_load(fx.add_offset(lds_i32, r.relay_rs8[slot]))
        st = r.store_x4.set_value("soffset", turn * (TURN_N // 4))
        for q, frag in zip(qs, frags):
            tok = out_tok(q * rpi)
            sl_l = out_slot(q * rpi)
            for j in range_constexpr(1, rpi):
                tok = (lane_row == j).select(out_tok(q * rpi + j), tok)
                sl_l = (lane_row == j).select(out_slot(q * rpi + j), sl_l)
            if const_expr("atomic" in KO):
                continue
            row = tok * k + sl_l
            fx.copy(
                st, frag, fx.slice(r.p8_i32, (None, row * (D // 4) + lane % lpr * 4))
            )
        if const_expr(last and "atomic" not in KO):  # noqa: SIM102
            if lane < 2 * rpw:
                srow = out_tok_v * k + (out_id_v >> 24)
                f1 = fx.make_rmem_tensor(1, Int32)
                f1.store(Vec.from_elements([Int32(sc)], dtype=Int32))
                ss = store_i32.set_value("soffset", turn * (TURN_N // 128))
                fx.copy(
                    ss,
                    f1,
                    fx.slice(r.s8_i32, (None, srow * (D // 128) + lane // rpw)),
                )

    def merge_batch(turn, slot, qs):
        """merge_wide over ``qs`` with every relay read issued before
        the first store when all the rows are stored slots: the stores
        then leave back to back, not one per LDS round trip."""
        rows = [q * rpi + j for q in qs for j in range_constexpr(rpi)]
        all_st = out_slot(rows[0]) < stored
        for rr in rows[1:]:
            all_st = all_st & (out_slot(rr) < stored)
        if all_st:
            batch_stores(turn, slot, qs)
        else:
            for q in qs:
                merge_wide(turn, slot, q)

    def batch_stores(turn, slot, qs):
        frags = []
        for q in qs:
            frag = fx.make_rmem_tensor(4, Int32)
            fx.copy(
                read16,
                fx.make_view(
                    fx.add_offset(
                        lds_i32, relay_r4[slot] + q * rpi * (RELAY_PITCH // 2)
                    ),
                    fx.make_layout(4, 1),
                ),
                frag,
            )
            frags.append(frag)
        st = store_x4.set_value("soffset", turn * (TURN_N // 2))
        for q, frag in zip(qs, frags):
            tok = out_tok(q * rpi)
            sl_l = out_slot(q * rpi)
            for j in range_constexpr(1, rpi):
                tok = (lane_row == j).select(out_tok(q * rpi + j), tok)
                sl_l = (lane_row == j).select(out_slot(q * rpi + j), sl_l)
            p_at = fx.slice(p_i32, (None, p_row(tok, sl_l) * (D // 2) + lane % lpr * 4))
            fx.copy(st, frag, p_at)

    def p_row(tok, sl_l):
        """The partial row of (token, slot); KO=phot folds it into
        token rows 0..15 (shared by all workgroups), KO=pring into
        four rows of the workgroup's own (57 KB, L2-resident)."""
        if const_expr("phot" in KO):
            tok = tok & 15
        if const_expr("pring" in KO):
            return bid * 4 + (sl_l & 3)
        return tok * stored + sl_l

    def merge_wide(turn, slot, q):
        """Relay rows rpi q .. rpi q + rpi - 1 of the wave, one 16-byte
        store a lane when all of them are stored slots; otherwise the
        rows go out a dword at a time (stores or atomics)."""
        rows = [q * rpi + j for j in range_constexpr(rpi)]
        toks = [out_tok(rr) for rr in rows]
        slots = [out_slot(rr) for rr in rows]
        tok, sl_l = toks[0], slots[0]
        all_st = slots[0] < stored
        for j in range_constexpr(1, rpi):
            tok = (lane_row == j).select(toks[j], tok)
            sl_l = (lane_row == j).select(slots[j], sl_l)
            all_st = all_st & (slots[j] < stored)
        frag = fx.make_rmem_tensor(4, Int32)
        fx.copy(
            read16,
            fx.make_view(
                fx.add_offset(lds_i32, relay_r4[slot] + q * rpi * (RELAY_PITCH // 2)),
                fx.make_layout(4, 1),
            ),
            frag,
        )
        st = store_x4.set_value("soffset", turn * (TURN_N // 2))
        p_at = fx.slice(p_i32, (None, p_row(tok, sl_l) * (D // 2) + lane % lpr * 4))
        if all_st:
            fx.copy(st, frag, p_at)
        else:
            merge_rows(turn, slot, rows, toks, slots)

    def merge_rows(turn, slot, rows, toks, slots):
        """Relay rows ``rows`` a dword a lane: stores or atomics."""
        atom = r.atomic_bf16x2.set_value("soffset", turn * TURN_N)
        for j in range_constexpr(len(rows)):
            for d in range_constexpr(n_dw):
                pair = fx.ptr_load(
                    fx.add_offset(
                        lds_i32,
                        relay_r[slot] + (rows[j] * (RELAY_PITCH // 2) + d * 64),
                    )
                )
                f2 = fx.make_rmem_tensor(2, BFloat16)
                f2.store(
                    Vec.from_elements([Int32(pair)], dtype=Int32).bitcast(BFloat16)
                )
                col = d * 128 + lane * 2
                out_part(atom, f2, toks[j], slots[j], col, turn, rows[j])

    def out_part(atom, frag, tok, slot, col, turn, rr):
        """Slots below ``stored`` store into their P plane, the rest
        add into O (a wave-uniform branch)."""
        st = store_bf16x2.set_value("soffset", slot * D + turn * TURN_N)
        p_at = fx.slice(p_dst, (None, tok * (stored * D) + col))
        if const_expr("sorted" in KO):
            st = store_bf16x2.set_value("soffset", turn * TURN_N)
            p_at = fx.slice(p_dst2, (None, (row0 + mw * rpw + rr) * D + col))
        o_at = fx.slice(o_dst, (None, tok * D + col))
        if slot < stored:
            fx.copy(st, frag, p_at)
        else:
            fx.copy(atom, frag, o_at)

    return merge


@flyc.jit
def output_tile(cfg: FmoeCfg, r, row0):
    """The output waves (``ws`` 1): one barrier per compute barrier, and
    turn t's relay slot merged in turn t + 1 (the last turn under the
    next tile's first step), so the compute waves' vmcnt never counts
    a store."""
    n_turns = cfg.n_turns
    merge = make_merge(cfg, r, row0)
    barrier = r.barrier
    for _ in range(cfg.slices * cfg.n_steps + 2):
        barrier()
    barrier()  # down turn 0
    merge(fx.Int32(0), 0, 0, 1)
    barrier()
    for g in range(1, n_turns // 2):
        merge(g * 2 - 1, 1, 0, 1)
        barrier()
        merge(g * 2, 0, 0, 1)
        barrier()
    merge(fx.Int32(n_turns - 1), 1, 0, 1)


def drain_stores():
    """Waits for every global store (and load) this wave issued."""
    rocdl.s_waitcnt(vmcnt=0)


def publish_ready(r, word, n=1):
    """``ctrl[word] += n``, an agent-scope release add by the calling lanes.
    Contract: every wave whose stores it covers did ``drain_stores`` and then
    passed a barrier the caller also passed (section 9.4 of the plan)."""
    llvm.atomicrmw(
        llvm.AtomicBinOp.add,
        global_ptr(r.a.ctrl + fx.Int64(word * 4)),
        fx.Int32(n).ir_value(),
        (
            llvm.AtomicOrdering.monotonic
            if "pubmono" in KO
            else llvm.AtomicOrdering.release
        ),
        syncscope="agent",
        alignment=4,
    )


def ctrl_store(r, word, v):
    """A plain ``ctrl[word] = v`` (the tile target)."""
    llvm.store(Int32(v).ir_value(), global_ptr(r.a.ctrl + fx.Int64(word * 4)))


def first_lane_of(r, wave):
    """Lane 0 of ``wave`` (a Python int) of the workgroup."""
    return r.tid == wave * WAVE
