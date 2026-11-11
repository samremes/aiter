# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Decoupled Phase-2 roles of the windowed producer (``p2`` knob), the
knockouts KO-1 / KO-2 of docs/quilt-fmoe-cursor/11-fused-gemm-comm-overlap-design.md.

After window 0 ran under the ws=2 ping-pong (``pp_first`` / ``pp_paced``),
the two 4-wave halves of the workgroup stop sharing hardware barriers:

- waves 4-7 (down role) load each tile's h from the workspace themselves and
  run down + the fp8 output of windows 1..W-1, joined by ``cbar_down``;
- waves 0-3 (E/R role) wait for window w (``ctrl[1 + w]``), run the
  combine's E stage over it (``ksum_encode``: fp8 top-k sum + INT4 encode)
  into a local scratch for w = 0..W-2, then R (``owner_reduce``) over the
  same windows, joined by ``cbar_comm``.

``cbar`` is a sense-reversing 4-wave LDS barrier (lane 0 of each wave
arrives with an LDS atomic and sleeps while it spins), so Phase 2 executes no
``s_barrier``; both halves meet at one joint barrier at the end. Markers
``; KO_P2_{COMM,DOWN}_{BEGIN,END}`` bracket the roles in the ISA for the
static check. The E/R work has no peers: its stores go to a scratch past
``P2_SCRATCH_OFF`` in the h workspace, and R reads the own-slice RS region
(only the own source is real data), so it measures CU and HBM contention,
not transport."""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from ..tp_sdma import combine as cmb
from ..tp_sdma import xport as xp
from .colwin import _h_chunks, _h_lds_i32, _publish_win, wtrace
from .config import (
    AUX_SYS,
    CTRL_TILES,
    CTRL_WIN,
    KO,
    P2_CUR,
    P2_HRDY,
    P2_SCRATCH_OFF,
    THREADS,
    WT_COMM_END,
    WT_DOWN_END,
    WT_E0,
    WT_E0_END,
    WT_E1,
    WT_E_END,
    FmoeCfg,
)
from .down import down_tile
from .output import drain_stores, publish_ready
from .tile import tile_begin

# LDS (i32 words / bytes) in the token panels, dead after Phase 1.
CB_COMM = 0  # (cnt, gen) of the E/R role's barrier
CB_DOWN = 8  # (cnt, gen) of the down role's barrier
CLAIM = 16  # xcd_dyn: the claimed tile, by parity (2 words)
DUMMY = 4096  # h_commit's dropped chunks (4 words a thread, bytes 16K..20K)
STAGE = 768  # E/R INT4 block image, double-buffered (2 x 292 words)
LDS_WORDS = 64  # zeroed at the Phase 1 -> 2 transition (barrier words)
ACQ = fx.AtomicOrdering.Acquire
ACQ_REL = fx.AtomicOrdering.AcqRel


def _mark(text):
    llvm.inline_asm(None, [], f"; {text}", "", has_side_effects=True)


@flyc.jit
def cbar(r, word):
    """4-wave LDS barrier on (cnt, gen) at i32 ``word``: lane 0 of each wave
    arrives; the fourth resets cnt and bumps gen, the others sleep until gen
    moves."""
    rocdl.s_waitcnt(lgkmcnt=0)
    if r.lane == fx.Int32(0):
        cnt = fx.add_offset(r.lds_i32, word)
        gen = fx.add_offset(r.lds_i32, word + 1)
        g = fx.generic_load(gen, memory_order=ACQ, syncscope="workgroup")
        old = fx.atomic_add(cnt, fx.Int32(1), syncscope="workgroup", ordering=ACQ_REL)
        if old == fx.Int32(3):
            fx.atomic_add(cnt, fx.Int32(-4), syncscope="workgroup", ordering=ACQ_REL)
            fx.atomic_add(gen, fx.Int32(1), syncscope="workgroup", ordering=ACQ_REL)
        else:
            cur = fx.generic_load(gen, memory_order=ACQ, syncscope="workgroup")
            while cur == g:
                rocdl.s_sleep(1)
                cur = fx.generic_load(gen, memory_order=ACQ, syncscope="workgroup")
    rocdl.sched_barrier(0)


def h_issue(cfg: FmoeCfg, r, w_idx):
    """Waves 4-7: the loads of work item ``w_idx``'s h (16 B chunks a thread)
    as values, committed to LDS later by ``h_commit``. The dynamic walks read
    other WGs' (other XCDs') h: system-coherent loads (sc0 sc1, past L2)."""
    aux = 0 if cfg.p2_steal == "static" else AUX_SYS
    n_p, n_s = _h_chunks(cfg)
    n = n_p + n_s
    i = r.tid - THREADS
    rs = xp.rsrc(r.a.hws, fx.Int64(1 << 31) - fx.Int64(1))
    base = w_idx * fx.Int32(cfg.h_tile_bytes)
    out = []
    for k in range_constexpr((n + THREADS - 1) // THREADS):
        c = i + k * THREADS
        c = (c < fx.Int32(n)).select(c, fx.Int32(0))
        out.append(
            fx.Vector(
                cmb._ld(rs, base + c * fx.Int32(16), fx.Int32(0), T.vec(4, T.i32), aux)
            )
        )
    return out


def h_commit(cfg: FmoeCfg, r, hb, vals):
    """Waves 4-7: ``h_issue``'s chunks into h buffer ``hb`` (chunks past the
    tile go to a dead LDS slot)."""
    n_p, n_s = _h_chunks(cfg)
    n = n_p + n_s
    i = r.tid - THREADS
    for k in range_constexpr(len(vals)):
        c = i + k * THREADS
        off = (c < fx.Int32(n)).select(_h_lds_i32(cfg, hb, c), fx.Int32(DUMMY) + i * 4)
        fx.ptr_store(vals[k], fx.add_offset(r.lds_i32, off))


def _role_r(r):
    """``r`` with the down role's barriers swapped for ``cbar_down``."""
    r2 = SimpleNamespace(**vars(r))

    def bar():
        cbar(r, CB_DOWN)

    def idle(n):
        for _ in range(n):
            bar()

    r2.barrier, r2.step_barrier, r2.idle = bar, bar, idle
    return r2


def _win_turn0(cfg: FmoeCfg, w):
    return sum(cfg.windows[:w])


@flyc.jit
def _down_static(cfg: FmoeCfg, r, r2):
    """Down role, static walk: windows 1.. outer, the WG's own tiles inner,
    the next tile's h prefetched under the current tile's down."""
    from .sched import tile_at

    n_tiles = r.n_tiles
    for w in range_constexpr(1, len(cfg.windows)):
        _, _, wi0 = tile_at(cfg, r, fx.Int32(0))
        pre = h_issue(cfg, r, wi0)
        j = fx.Int32(0)
        while j < n_tiles:
            eb, nb, _ = tile_at(cfg, r, j)
            _, _, wn = tile_at(cfg, r, j + 1)
            more = (j + 1) < n_tiles
            wn = more.select(wn, wi0)
            h_commit(cfg, r, 0, pre)
            cbar(r, CB_DOWN)
            pre = h_issue(cfg, r, wn)
            last = j == n_tiles - 1

            def pre_h(last=last):
                if last:
                    drain_stores()

            def post_h(last=last, w=w):
                _publish_win(cfg, r, fx.Int32(w), last)

            t = tile_begin(cfg, r2, eb, nb, eb * cfg.ROWS, False, True, 0)
            down_tile(cfg, r2, t, j, _win_turn0(cfg, w), cfg.windows[w], pre_h, post_h)
            j = j + 1


@flyc.jit
def _claim_home(cfg: FmoeCfg, r, w):
    """Lead lane (wave 4, lane 0): the next index of this XCD's cursor of
    window w (raw; resolved by ``_resolve``); -1 elsewhere."""
    v = fx.Int32(-1)
    if r.tid == THREADS:
        x = r.bid % 8
        at = r.a.ctrl + fx.Int64(P2_CUR + 32 * 8 * (w - 1)) * 4 + fx.Int64(x * 128)
        v = fx.Int32(
            fx.atomic_add(xp.gptr(at), fx.Int32(1), syncscope="agent", ordering=xp.MONO)
        )
    return v


def _home_n(cfg: FmoeCfg, r, y):
    """Tiles of XCD y's home list: the work items its slots produced in
    Phase 1 (``g = grid / 8`` a round), round-major, so a claim order follows
    the order their h became ready."""
    g = cfg.grid // 8
    rem = r.n_work - r.full * cfg.grid - y * g
    rem = (rem < fx.Int32(0)).select(fx.Int32(0), rem)
    rem = (rem > fx.Int32(g)).select(fx.Int32(g), rem)
    return r.full * g + rem


def _home_item(cfg: FmoeCfg, y, i):
    """Work index of XCD y's i-th home tile."""
    g = cfg.grid // 8
    return i // g * cfg.grid + y * g + i % g


@flyc.jit
def _resolve(cfg: FmoeCfg, r, w, idx):
    """Lead lane: home index ``idx`` -> a work index, or steal from the
    other XCDs' cursors in ring order; -1 when window w has no tile left."""
    res = fx.Int32(-1)
    if r.tid == THREADS:
        x = r.bid % 8
        res = (idx < _home_n(cfg, r, x)).select(_home_item(cfg, x, idx), fx.Int32(-1))
        k = fx.Int32(1)
        while (res < fx.Int32(0)) & (k < fx.Int32(8)):
            y = (x + k) % 8
            at = r.a.ctrl + fx.Int64(P2_CUR + 32 * 8 * (w - 1)) * 4 + fx.Int64(y * 128)
            i = fx.Int32(
                fx.atomic_add(
                    xp.gptr(at), fx.Int32(1), syncscope="agent", ordering=xp.MONO
                )
            )
            res = (i < _home_n(cfg, r, y)).select(_home_item(cfg, y, i), fx.Int32(-1))
            k = k + 1
        if res >= fx.Int32(0):
            # Its h is in the workspace once the producing WG flagged it.
            at = r.a.ctrl + fx.Int64(fx.Int32(P2_HRDY) + res) * 4
            while xp.ld_sys(at) == fx.Int32(0):
                rocdl.s_sleep(1)
    return res


@flyc.jit
def _bcast_claim(cfg: FmoeCfg, r, v, par):
    """Lead lane's ``v`` to waves 4-7 through LDS claim slot ``par``."""
    p = fx.add_offset(r.lds_i32, fx.Int32(CLAIM) + par)
    if r.tid == THREADS:
        fx.ptr_store(v, p)
    cbar(r, CB_DOWN)
    return xp.uni(fx.ptr_load(p))


@flyc.jit
def _down_dyn(cfg: FmoeCfg, r, r2):
    """Down role, xcd_dyn walk: per window, tiles claimed one at a time (one
    claim in flight, one tile and its h ahead)."""
    for w in range_constexpr(1, len(cfg.windows)):
        cur = _bcast_claim(cfg, r, _resolve(cfg, r, w, _claim_home(cfg, r, w)), 0)
        nxt = _bcast_claim(cfg, r, _resolve(cfg, r, w, _claim_home(cfg, r, w)), 1)
        pend = _claim_home(cfg, r, w)
        cnt = fx.Int32(0)
        pre = h_issue(cfg, r, (cur < fx.Int32(0)).select(fx.Int32(0), cur))
        par = fx.Int32(0)
        if cur < fx.Int32(0):  # noqa: SIM102 (runtime ifs)
            # No tile of window w for this WG: publish nothing but the clock.
            if r.tid == THREADS:
                wtrace(cfg, r, 2 + w)
        while cur >= fx.Int32(0):
            eb, nb = cur // cfg.ps_deno, cur % cfg.ps_deno
            h_commit(cfg, r, 0, pre)
            cbar(r, CB_DOWN)
            pre = h_issue(cfg, r, (nxt < fx.Int32(0)).select(cur, nxt))
            last = nxt < fx.Int32(0)
            n_done = cnt + 1
            slot = fx.add_offset(r.lds_i32, fx.Int32(CLAIM) + par)

            def pre_h(last=last, slot=slot, pend=pend, w=w):
                if last:
                    drain_stores()
                v = _resolve(cfg, r, w, pend)
                if r.tid == THREADS:
                    fx.ptr_store(v, slot)

            def post_h(last=last, n_done=n_done, w=w):
                if last:  # noqa: SIM102 (runtime ifs)
                    if r.tid == THREADS:
                        publish_ready(r, CTRL_WIN + w, n_done)
                        if const_expr(w == len(cfg.windows) - 1):
                            publish_ready(r, CTRL_TILES, n_done)
                        wtrace(cfg, r, 2 + w)

            t = tile_begin(cfg, r2, eb, nb, eb * cfg.ROWS, False, True, 0)
            down_tile(
                cfg, r2, t, cnt, _win_turn0(cfg, w), cfg.windows[w], pre_h, post_h
            )
            cur = nxt
            nxt = xp.uni(fx.ptr_load(slot))
            # A claim after the last is also -1 (cursors only grow).
            pend = _claim_home(cfg, r, w)
            par = par ^ fx.Int32(1)
            cnt = n_done


@flyc.jit
def _down_dyn1(cfg: FmoeCfg, r, r2):
    """Down role, xcd_dyn1 walk: one tile held a WG. The next tile is
    claimed at a tile's start, resolved and broadcast after its first two
    turns (one extra cbar), where its h prefetch is issued; the WG learns
    it ran its last tile of the window after the tile (drain, cbar, publish)."""
    for w in range_constexpr(1, len(cfg.windows)):
        cur = _bcast_claim(cfg, r, _resolve(cfg, r, w, _claim_home(cfg, r, w)), 0)
        pre = h_issue(cfg, r, (cur < fx.Int32(0)).select(fx.Int32(0), cur))
        cnt = fx.Int32(0)
        par = fx.Int32(1)
        if cur < fx.Int32(0):  # noqa: SIM102 (runtime ifs)
            if r.tid == THREADS:
                wtrace(cfg, r, 2 + w)
        while cur >= fx.Int32(0):
            eb, nb = cur // cfg.ps_deno, cur % cfg.ps_deno
            pend = _claim_home(cfg, r, w)
            h_commit(cfg, r, 0, pre)
            cbar(r, CB_DOWN)
            got = {}

            def mid(pend=pend, par=par, cur=cur, got=got, w=w):
                v = _bcast_claim(cfg, r, _resolve(cfg, r, w, pend), par)
                got["nxt"] = v
                got["pre"] = h_issue(cfg, r, (v < fx.Int32(0)).select(cur, v))

            t = tile_begin(cfg, r2, eb, nb, eb * cfg.ROWS, False, True, 0)
            down_tile(cfg, r2, t, cnt, _win_turn0(cfg, w), cfg.windows[w], mid_hook=mid)
            nxt = got["nxt"]
            pre = got["pre"]
            n_done = cnt + 1
            if nxt < fx.Int32(0):
                drain_stores()
                cbar(r, CB_DOWN)
                if r.tid == THREADS:
                    publish_ready(r, CTRL_WIN + w, n_done)
                    if const_expr(w == len(cfg.windows) - 1):
                        publish_ready(r, CTRL_TILES, n_done)
                    wtrace(cfg, r, 2 + w)
            cur = nxt
            cnt = n_done
            par = par ^ fx.Int32(1)


@flyc.jit
def _down_skip(cfg: FmoeCfg, r):
    """eonly: release windows 1.. at once (their P is stale)."""
    if r.tid == THREADS:
        for w in range_constexpr(1, len(cfg.windows)):
            publish_ready(r, CTRL_WIN + w, r.n_tiles)
            wtrace(cfg, r, 2 + w)
        publish_ready(r, CTRL_TILES, r.n_tiles)


def _ccfg(cfg: FmoeCfg):
    return cmb.CombineCfg(
        world=8,
        model_dim=cfg.D,
        src="P8",
        slots=cfg.topk,
        wire="int4",
        seg_split="u1",
        xport="own_pkt",
        epi="separate",
        windows=tuple(cfg.TURN_N * n for n in cfg.windows),
        prod_wait="window",
    )


def p2_scratch_bytes(cfg_d, topk, turn_n, windows_turns, tokens):
    """Host: bytes of the E/R scratch past ``P2_SCRATCH_OFF`` (RS + AG + send
    regions of one window set)."""
    c = cmb.CombineCfg(
        world=8,
        model_dim=cfg_d,
        src="P8",
        slots=topk,
        wire="int4",
        seg_split="u1",
        xport="own_pkt",
        epi="separate",
        windows=tuple(turn_n * n for n in windows_turns),
        prod_wait="window",
    )
    ru = c.row_unit
    rows = -(-tokens // ru) * ru
    return 3 * rows * cfg_d // cmb.BLOCK * c.block_bytes


def _comm_cx(cfg: FmoeCfg, r):
    """The combine namespace of the E/R role (waves 0-3, no peers)."""
    ccfg = _ccfg(cfg)
    cx = SimpleNamespace(cfg=ccfg)

    def bar():
        cbar(r, CB_COMM)

    cx.bar = bar
    cx.p_aux = cfg.p2_aux
    cx.tid_full = r.tid
    cx.tid = r.tid
    cx.half = fx.Int32(0)
    cx.lead = r.tid == fx.Int32(0)
    cx.lane = r.lane
    cx.wave = r.tid >> fx.Int32(6)
    cx.gwave = cx.wave
    cx.cid = r.bid
    cx.ncmb = fx.Int32(cfg.grid)
    cx.rank = fx.Int32(0)
    cx.rows = fx.Int32(r.a.tokens)
    ru = ccfg.row_unit
    cx.units = (cx.rows + fx.Int32(ru - 1)) // fx.Int32(ru)
    ib = cx.units * fx.Int32(ru * cfg.D // cmb.BLOCK * ccfg.block_bytes)
    cx.ib = ib
    cx.stage_ptr = fx.add_offset(r.lds_i32, fx.Int32(STAGE))
    cx.ctrl = fx.Int64(r.a.ctrl)
    cx.err = fx.Int64(r.a.ctrl) + fx.Int64(4 * 63)
    cx.rs_off = fx.Int32(0)
    cx.ag_off = ib
    base = fx.Int64(r.a.hws) + fx.Int64(P2_SCRATCH_OFF)
    cx.me = base
    cx.ipc_bytes = fx.Int64(ib) * fx.Int64(2)
    cx.me_rs = xp.rsrc(base, cx.ipc_bytes)
    cx.send = base + cx.ipc_bytes
    cx.p_ptr = fx.Int64(r.a.p)
    cx.s8_ptr = fx.Int64(r.a.aux)
    return cx


@flyc.jit
def _e_window(cfg: FmoeCfg, r, cx, w):
    """E of window w: blocks ``blk0 + bid + i grid``, ``p2_unroll`` blocks a
    loop step with ``p2_unroll - 1`` blocks' loads in flight."""
    U, grid = cfg.p2_unroll, cfg.grid
    g = cmb.seg_geom(cx, fx.Int32(w))
    b1 = g.blk0 + g.nb
    b = g.blk0 + r.bid
    sets = []
    for j in range_constexpr(U - 1):
        bj = b + fx.Int32(j * grid)
        sets.append(cmb.ksum_issue(cx, bj, bj < b1, g))
    it = fx.Int32(0)
    while b < b1:
        for j in range_constexpr(U):
            bn = b + fx.Int32((j + U - 1) * grid)
            new = cmb.ksum_issue(cx, bn, bn < b1, g)
            cur = b + fx.Int32(j * grid)
            cmb.ksum_encode(
                cx, g, cur, sets[0], (it + fx.Int32(j)) & fx.Int32(1), cur < b1
            )
            sets = sets[1:] + [new]
        b = b + fx.Int32(U * grid)
        it = it + fx.Int32(U)


@flyc.jit
def _r_window(cfg: FmoeCfg, r, cx, w):
    """R of window w: the owned blocks ``bid + i grid``, RED_BATCH at once."""
    RB, grid = cmb.RED_BATCH, cfg.grid
    g = cmb.seg_geom(cx, fx.Int32(w))
    i0 = r.bid
    while i0 < g.nbo:
        pk = [cmb.reduce_issue(cx, g, i0 + fx.Int32(grid * u)) for u in range(RB)]
        for u in range_constexpr(RB):
            i = i0 + fx.Int32(grid * u)
            cmb.owner_reduce(cx, g, i, pk[u], fx.Int32(u & 1), i < g.nbo)
        i0 = i0 + fx.Int32(RB * grid)


@flyc.jit
def _comm_role(cfg: FmoeCfg, r):
    cx = _comm_cx(cfg, r)
    W = len(cfg.windows)
    for w in range_constexpr(W - 1):
        cmb.wait_producer(cx, fx.Int32(CTRL_WIN + w))
        if r.tid == fx.Int32(0):
            wtrace(cfg, r, WT_E0 if const_expr(w == 0) else WT_E1)
        _e_window(cfg, r, cx, w)
        if r.tid == fx.Int32(0):
            wtrace(cfg, r, WT_E0_END if const_expr(w == 0) else WT_E_END)
    for w in range_constexpr(W - 1):
        _r_window(cfg, r, cx, w)
    rocdl.s_waitcnt(vmcnt=0)
    if r.tid == fx.Int32(0):
        wtrace(cfg, r, WT_COMM_END)


@flyc.jit
def run_phase2(cfg: FmoeCfg, r):
    """Phase 1 -> 2 transition, the decoupled roles, the joint end."""
    if r.tid < fx.Int32(LDS_WORDS):
        fx.ptr_store(fx.Int32(0), fx.add_offset(r.lds_i32, r.tid))
    r.barrier()
    r2 = _role_r(r)
    if r.wave < 4:
        _mark("KO_P2_COMM_BEGIN")
        if const_expr(cfg.p2 in ("dec", "eonly")):
            _comm_role(cfg, r)
        _mark("KO_P2_COMM_END")
    else:
        _mark("KO_P2_DOWN_BEGIN")
        if const_expr(cfg.p2 == "eonly"):
            _down_skip(cfg, r)
        elif const_expr(cfg.p2_steal == "xcd_dyn"):
            _down_dyn(cfg, r, r2)
        elif const_expr(cfg.p2_steal == "xcd_dyn1"):
            _down_dyn1(cfg, r, r2)
        else:
            _down_static(cfg, r, r2)
        if const_expr("wtrace" in KO):  # noqa: SIM102
            if r.tid == THREADS:
                wtrace(cfg, r, WT_DOWN_END)
        _mark("KO_P2_DOWN_END")
    r.barrier()
