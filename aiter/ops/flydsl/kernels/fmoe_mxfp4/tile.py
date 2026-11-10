# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Per-tile operands: the tile's expert weight views, its h buffer bases, the
token gather offsets and routing weights, and the weight/scale loaders shared
by the gate/up and down helpers."""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Float32, Int32, T

from .config import KO, FmoeCfg
from .res import _buffer


@flyc.jit
def tile_begin(cfg: FmoeCfg, r, eb, nb, row0, gu=True, dn=True, hb=0):
    """Tile (row block ``eb``, column tile ``nb``, first sorted row ``row0``)
    for gate/up (``gu``) and/or down (``dn``) out of h buffer ``hb`` (0 but
    under ws 2). Loads the expert id, the gather rows and routing weights."""
    D, I, cols, slices = cfg.D, cfg.I, cfg.cols, cfg.slices
    TURN_N, n_groups, rpw, n_t, n_kb = (
        cfg.TURN_N,
        cfg.n_groups,
        cfg.rpw,
        cfg.n_t,
        cfg.n_kb,
    )
    n_xsb, sn8_d = cfg.n_xsb, cfg.sn8_d
    a, wave, lane, lane16, cw = r.a, r.wave, r.lane, r.lane16, r.cw
    t = SimpleNamespace(eb=eb, nb=nb, row0=row0, gu=gu, dn=dn, hb=hb)
    expert = r.sload(r.eids_src, eb)
    e64 = fx.Int64(expert)
    t.expert = expert
    gu_w = _buffer(a.gu + e64 * (I * D), T.i32, 16, fx.Int64(I * D))
    dw_w = _buffer(a.dw + e64 * (D * I // 2), T.i32, 16, fx.Int64(D * I // 2))
    # Scale bytes: 32 rows x pad8(K/32) per row group.
    gs_w = _buffer(a.gs + e64 * (2 * I * D // 32), T.i32, 4, fx.Int64(2 * I * D // 32))
    ds_w = _buffer(a.ds + e64 * (D * I // 32), T.i32, 4, fx.Int64(D * I // 32))
    t.gu_w, t.dw_w, t.gs_w, t.ds_w = gu_w, dw_w, gs_w, ds_w

    if const_expr(cfg.pp):
        t.st_b, t.st_w, t.hs_w, t.hs_r = r.h_bases(hb)
    else:
        t.st_b, t.st_w, t.hs_w, t.hs_r = r.h_base0
    # Wave w gathers rows rpw w + 8 b + (l >> 3).
    dma_src = []
    for b in range_constexpr(rpw // 8 * gu):
        tok = (
            r.vload(r.load_i32, r.ids_src, row0 + wave * rpw + b * 8 + lane // 8, Int32)
            & 0xFFFFFF
        )
        dma_src.append(tok * (D // 2) + r.dma_byte[b % 2])
    t.dma_src = dma_src
    # Routing weights of the B lanes, group gi.
    t.rw_b = [
        r.vload(r.load_f32, r.rw_src, row0 + gi * 16 + lane16, Float32)
        for gi in range_constexpr(n_groups * dn)
    ]
    # Wave w's token-scale blocks bi = n_xsb w + i of the step: 32-row
    # group bi // 2, chunk bi % 2 (i32 units, wave-uniform).
    t.xs_wave = [
        ((row0 // 32 + (n_xsb * wave + i) // 2) * cfg.sn8_x + (n_xsb * wave + i) % 2)
        * 64
        for i in range_constexpr(n_xsb * gu)
    ]

    # Weight operand of lane l: 16-row tile rt, 128-K block kb at
    # rt * 16 * K/2 + kb * 1024 + 16 l (bytes). All but the lane term is
    # wave-uniform and rides in soffset.
    lane_w = lane * 4  # i32

    def load_weight(src, rt, k_half, kb, frag):
        atom = r.load_w.set_value("soffset", rt * (4 * k_half) + kb * 256)
        fx.copy(atom, fx.slice(src, (None, lane_w)), frag)

    def load_scale(src, rg, sn8, c, frag):
        atom = r.load_i32.set_value("soffset", (rg * sn8 + c) * 64)
        fx.copy(atom, fx.slice(src, (None, lane)), frag)

    def down_loads(turn, cs, buf):
        """The down weights and scales of ``turn``, column slice ``cs``, into
        weight buffer ``buf``, as thunks in MFMA order."""
        rt0 = turn * (TURN_N // 16) + 2 * cw
        out = []
        if const_expr("dn_w" in KO):
            return out
        for kb in range_constexpr(n_kb):
            if const_expr(kb % 2 == 0):
                for p in range_constexpr(n_t // 2):
                    out.append(
                        lambda p=p, kb=kb: load_scale(
                            ds_w,
                            rt0 // 2 + 4 * p,
                            sn8_d,
                            cs * (cols // 256) + kb // 2,
                            r.s_d[buf][p][kb // 2],
                        )
                    )
            for tt in range_constexpr(n_t):
                rt = rt0 + 8 * (tt // 2) + tt % 2
                out.append(
                    lambda tt=tt, kb=kb, rt=rt: load_weight(
                        dw_w, rt, I // 2, cs * n_kb + kb, r.w_d[buf][tt][kb]
                    )
                )
        return out

    def load_down(turn, cs, buf):
        for f in down_loads(turn, cs, buf):
            f()

    t.load_weight, t.load_scale = load_weight, load_scale
    t.down_loads, t.load_down = down_loads, load_down
    t.slices = slices
    return t
