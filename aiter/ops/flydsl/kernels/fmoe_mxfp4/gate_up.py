# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gate/up of one tile: the token DMA and weight ring, the scaled fp4 MFMAs,
silu(gate) * up and the per-token 1x32 MXFP4 requant of h into an LDS h buffer,
then the h handoff barrier."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Float32, Int8, Int16, Int32, T

from aiter.ops.flydsl.kernels.kernels_common import LOG2E
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import _e8m0_from_amax

from .config import KO, WAVE, FmoeCfg, step_plan


def h_handoff(r):
    """The barrier that hands a tile's h to the down waves (ws 2) or ends
    gate/up (ws 0/1); every role counts it."""
    r.step_barrier()


@flyc.jit
def gate_up_tile(cfg: FmoeCfg, r, t):
    """Gate/up and the requant of tile ``t`` (``tile_begin``) into its h
    buffer; under ``t.dn`` (ws 0/1) the requant also issues the first down
    weights. Ends with ``h_handoff``."""
    D, cols, slices, ring = cfg.D, cfg.cols, cfg.slices, cfg.ring
    n_j, n_pairs, n_groups = cfg.n_j, cfg.n_pairs, cfg.n_groups
    rpw, n_xsb, n_kb, n_steps = cfg.rpw, cfg.n_xsb, cfg.n_kb, cfg.n_steps
    dn_depth, pp, pp_a, I = cfg.dn_depth, cfg.pp, cfg.pp_a, cfg.I
    PANEL, OFF_XS = cfg.lm["panel"], cfg.lm["off_xs"]
    h_panel = cfg.lm["h_panel"]
    wave, lane = r.wave, r.lane
    lds_i8, lds_i32, lds_u8, lds_i16 = r.lds_i8, r.lds_i32, r.lds_u8, r.lds_i16
    stack_off, read_frag = r.stack_off, r.read_frag
    acc_g, acc_u, w_r, s_r = r.acc_g, r.acc_u, r.w_r, r.s_r
    nb, dn = t.nb, t.dn
    gu_w, gs_w = t.gu_w, t.gs_w
    st_w, hs_w = t.st_w, t.hs_w
    dma_src, xs_wave = t.dma_src, t.xs_wave
    load_weight, load_scale, load_down = t.load_weight, t.load_scale, t.load_down

    def issue_tokens(s, buf):
        if const_expr("gu_dma" in KO):
            return
        for kh in range_constexpr(2):
            for b in range_constexpr(rpw // 8):
                lds_off = buf * PANEL + stack_off(kh, 0) + wave * rpw * 128 + b * 1024
                dst = fx.make_view(
                    fx.add_offset(lds_i8, rocdl.readfirstlane(T.i32, lds_off)),
                    fx.make_layout(1, 1),
                )
                fx.copy(
                    r.dma16.set_value("soffset", (s * 2 + kh) * 128),
                    fx.slice(r.x_src, (None, dma_src[b])),
                    dst,
                )
        for i in range_constexpr(n_xsb):
            xs_dst = fx.make_view(
                fx.add_offset(
                    lds_i32,
                    rocdl.readfirstlane(
                        T.i32,
                        OFF_XS // 4 + (buf * n_groups + n_xsb * wave + i) * 64,
                    ),
                ),
                fx.make_layout(1, 1),
            )
            fx.copy(
                r.dma4.set_value("soffset", xs_wave[i] + s * 128),
                fx.slice(r.xs_src, (None, lane)),
                xs_dst,
            )

    def phase_loads(s, ph, cs):
        """The weights and scales of phase ``ph`` (kh ph // 2, gate or
        up by ph % 2) of step ``s``, into ring buffer ph % ring, in
        MFMA order."""
        kh, up = ph // 2, ph % 2
        w, sc = w_r[ph % ring], s_r[ph % ring]
        rt0 = cs * (cols // 16) + (I // 16 if up else 0) + 2 * wave
        out = []
        if const_expr("gu_w" in KO):
            return out
        for p in range_constexpr(n_pairs):
            out.append(
                lambda p=p: load_scale(
                    gs_w, rt0 // 2 + 4 * p, cfg.sn8_x, s * 2 + kh, sc[p]
                )
            )
        for mm in range_constexpr(2):
            for j in range_constexpr(n_j):
                rt = rt0 + 8 * (j // 2) + j % 2
                out.append(
                    lambda j=j, mm=mm, rt=rt: load_weight(
                        gu_w, rt, D // 2, s * 4 + 2 * kh + mm, w[j][mm]
                    )
                )
        return out

    # The token B operands of a phase, (m, group) in MFMA order: kh's
    # two MFMAs. Each is read from the panel one group ahead and lives
    # for its n_j MFMAs only; the gate and up phases each read it.
    def b_order(kh):
        return [
            (2 * kh + mm, gi)
            for mm in range_constexpr(2)
            for gi in range_constexpr(n_groups)
        ]

    def read_tok(buf, m, gi):
        frag = fx.make_rmem_tensor(4, Int32)
        frag.store(
            read_frag((buf * PANEL + stack_off(m // 2, gi)) // 4 + r.b_off[m % 2])
        )
        return frag

    def phase(ph, xs, side, buf, b0, b_next):
        """Phase ``ph``'s MFMAs: ``b0`` is its first B, already read;
        returns ``b_next()``, read during its last group."""
        kh, up = ph // 2, ph % 2
        acc = acc_u if const_expr(up) else acc_g
        w, sc = w_r[ph % ring], s_r[ph % ring]
        order = b_order(kh)
        frags = {0: b0}

        def ahead(q):
            def f():
                if const_expr(q + 1 < len(order)):
                    frags[q + 1] = read_tok(buf, *order[q + 1])
                else:
                    frags["next"] = b_next()

            return f

        def job(q, j):
            m, gi = order[q]

            def f():
                if const_expr("gu_mfma" in KO):
                    return
                r.mfma(
                    acc[j][gi],
                    w[j][m % 2],
                    frags[q],
                    acc[j][gi],
                    (m % 2) * 2 + j % 2,
                    (m % 2) * 2 + gi % 2,
                    sc[j // 2].load()[0],
                    xs[gi // 2][kh],
                )

            return f

        r.mfma_run(
            [
                job(q, j)
                for q in range_constexpr(len(order))
                for j in range_constexpr(n_j)
            ],
            side,
            {q * n_j: ahead(q) for q in range_constexpr(len(order))},
        )
        return frags["next"]

    # Loads one phase issues (step_plan has the schedule).
    n_phase_loads = 0 if const_expr("gu_w" in KO) else 2 * n_j + n_pairs

    def gate_up_prologue(cs):
        issue_tokens(0, 0)
        rocdl.sched_barrier(0)
        for ph in range_constexpr(ring - 1):
            for f in phase_loads(0, ph, cs):
                f()

    def gate_up_step(s, last, cs):
        buf = s % 2
        # vmcnt is in order: waiting for the step's DMA means waiting
        # until only the loads issued after it are in flight.
        rocdl.s_waitcnt(vmcnt=(ring - 1) * n_phase_loads)
        r.step_barrier()
        xs = [
            [
                fx.ptr_load(
                    fx.add_offset(lds_i32, r.xs_r + (buf * n_groups + rg * 2 + c) * 64)
                )
                for c in range_constexpr(2)
            ]
            for rg in range_constexpr(n_groups // 2)
        ]
        b0 = read_tok(buf, 0, 0)
        plan = step_plan(ring, last)
        for ph in range_constexpr(4):
            side = [
                f
                for ds, tp, dma in plan[ph]
                for f in ([lambda: issue_tokens(s + 1, 1 - buf)] if dma else [])
                + phase_loads(s + ds, tp, cs)
            ]
            b_next = [
                lambda kh=(ph + 1) // 2: read_tok(buf, 2 * kh, 0),
                lambda: None,
            ][ph // 3]
            if const_expr(pp and ph > 0 and ph % (4 // pp_a) == 0):
                r.barrier()  # ws 2: one down turn a 4 / pp_a phases
            rocdl.sched_barrier(0)
            b0 = phase(ph, xs, side, buf, b0, b_next)

    gate_up_prologue(nb * slices)
    for sl in range_constexpr(slices):
        cs = nb * slices + sl
        for j in range_constexpr(n_j):
            for gi in range_constexpr(n_groups):
                acc_g[j][gi].store(fx.full(4, 0.0, Float32))
                acc_u[j][gi].store(fx.full(4, 0.0, Float32))
        for s in range(n_steps - 1):
            gate_up_step(s, False, cs)
        gate_up_step(n_steps - 1, True, cs)

        # h = silu(g) * u.
        h = [[None] * n_groups for _ in range_constexpr(n_j)]
        for j in range_constexpr(n_j):
            for gi in range_constexpr(n_groups):
                g = acc_g[j][gi].load()
                u = acc_u[j][gi].load()
                vals = []
                for rr in range_constexpr(4):
                    e = fx.exp2(g[rr] * fx.Float32(-LOG2E), fastmath="afn")
                    sig = Float32(rocdl.rcp(T.f32, (fx.Float32(1.0) + e).ir_value()))
                    vals.append(g[rr] * sig * u[rr])
                h[j][gi] = vals
        # The next slice's first loads, or the first down weights, land
        # during the requant.
        rocdl.sched_barrier(0)
        if const_expr(sl + 1 < slices):
            gate_up_prologue(cs + 1)
        else:
            # Units (turn, slice) 0 .. dn_depth - 2, unit u in buffer u.
            for q in range_constexpr((dn_depth - 1) * dn):
                load_down(fx.Int32(q // slices), nb * slices + q % slices, q)
        rocdl.sched_barrier(0)
        # The per-token 1x32 requant: the pair's two tiles hold the 32
        # columns 128 p + 32 w + [0, 32) of the slice, 8 a lane.
        for p in range_constexpr(n_pairs):
            kb = sl * n_kb + p  # the down GEMM's 128-K block
            for gi in range_constexpr(n_groups):
                m = fx.Float32(0.0)
                for j in range_constexpr(2 * p, 2 * p + 2):
                    for rr in range_constexpr(4):
                        m = fx.maxnumf(m, fx.maxnumf(h[j][gi][rr], -h[j][gi][rr]))
                m = fx.maxnumf(m, m.shuffle_xor(16, WAVE))
                m = fx.maxnumf(m, m.shuffle_xor(32, WAVE))
                e8, qs = _e8m0_from_amax(m)
                # Byte kb % 4 of the (kq, gi) dword of token lane16,
                # K block w; the four kgrp lanes store the same byte.
                fx.ptr_store(
                    e8.to(Int8),
                    fx.add_offset(
                        lds_u8, hs_w + ((kb // 4) * n_groups + gi) * 256 + kb % 4
                    ),
                )
                for jj in range_constexpr(2):
                    v = h[2 * p + jj][gi]
                    pk = rocdl.cvt_scalef32_pk_fp4_f32(
                        T.i32,
                        fx.Int32(0).ir_value(),
                        v[0].ir_value(),
                        v[1].ir_value(),
                        qs.ir_value(),
                        0,
                    )
                    pk = rocdl.cvt_scalef32_pk_fp4_f32(
                        T.i32,
                        pk,
                        v[2].ir_value(),
                        v[3].ir_value(),
                        qs.ir_value(),
                        1,
                    )
                    off = st_w[p] + (sl * h_panel + stack_off(0, gi) + jj * 8) // 2
                    fx.ptr_store(Int32(pk).to(Int16), fx.add_offset(lds_i16, off))
    h_handoff(r)  # ws 2: h of this tile handed to the down waves
