# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Column windows (``overlap=colwin``): h goes to an HBM workspace, then down
runs window-outer, so window w of every tile of the workgroup is done (and
``ctrl[1 + w]`` released per tile-window) before window w + 1 starts.

- ``two_phase``: all of the workgroup's gate/up first (waves 0-3, the ws=2
  A role; waves 4-7 copy each tile's h to HBM), then the windowed down.
- ``pp_first``: window 0 runs under the ws=2 ping-pong (the B waves also copy
  h to HBM and idle through the rest of the round), then windows 1.. .
- ``pp_paced`` (window 0 = D / 2): one window-0 down turn a gate/up step
  (pp_a = pp_b = 1, ``n_steps + 1`` barriers a round), no idle barriers.

With ``p2`` roles (``phase2.run_phase2``) windows 1.. run on decoupled
4-wave halves instead (KO-1 / KO-2).

The windowed down keeps the ws=2 roles: waves 0-3 load the next tile-window's
h from HBM into the other h buffer while waves 4-7 run the current one's down
+ output; both pass ``n_tw pp_b + 1`` barriers a round."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Int32, T

from .config import (
    AUX_SYS,
    CTRL_TILES,
    CTRL_WIN,
    KO,
    P2_HRDY,
    THREADS,
    WT_BASE,
    WT_WORDS,
    FmoeCfg,
)
from .down import down_tile
from .gate_up import gate_up_tile
from .output import drain_stores, publish_ready
from .res import _buffer, global_ptr, now
from .tile import tile_begin


def st_sys(addr, v):
    """System-scope (sc0 sc1) store of ``v`` to i64 address ``addr``."""
    from ..tp_sdma.xport import st_sys as _st

    _st(addr, v)


def wtrace(cfg: FmoeCfg, r, k):
    """KO=wtrace: the clock into word k of the workgroup's trace row (the
    caller picks the lane)."""
    if const_expr("wtrace" in KO):
        at = r.a.sem + fx.Int64(WT_BASE + r.bid * WT_WORDS + k) * 4
        llvm.store(now().ir_value(), global_ptr(at))


def _h_chunks(cfg: FmoeCfg):
    """16-byte chunks of one tile's h: the panels, then the scales."""
    lm = cfg.lm
    return cfg.slices * lm["h_panel"] // 16, lm["hs_bytes"] // 16


def _h_lds_i32(cfg: FmoeCfg, hb, c):
    """LDS i32 offset of chunk ``c`` (runtime) of h buffer ``hb``."""
    lm = cfg.lm
    n_p, _ = _h_chunks(cfg)
    panel = (lm["off_stage"] + hb * cfg.slices * lm["h_panel"]) // 4 + c * 4
    scale = (lm["off_hs"] + hb * lm["hs_bytes"]) // 4 + (c - n_p) * 4
    return (c < n_p).select(panel, scale)


@flyc.jit
def h_store(cfg: FmoeCfg, r, hb, w_idx, aux=0):
    """The 256 threads of waves 4-7 copy h buffer ``hb`` to the workspace
    slot of work item ``w_idx`` (``aux``: the stores' cache policy)."""
    n_p, n_s = _h_chunks(cfg)
    n = n_p + n_s
    i = r.tid - THREADS
    hws = _buffer(r.a.hws, T.i32, 16, fx.Int64(1 << 31) - 1)
    base = w_idx * (cfg.h_tile_bytes // 4)
    for k in range_constexpr((n + THREADS - 1) // THREADS):
        c = i + k * THREADS
        if c < n:
            frag = fx.make_rmem_tensor(4, Int32)
            fx.copy(
                r.read16,
                fx.make_view(
                    fx.add_offset(r.lds_i32, _h_lds_i32(cfg, hb, c)),
                    fx.make_layout(4, 1),
                ),
                frag,
            )
            st = r.store_x4
            if const_expr(aux):
                st = fx.make_copy_atom(fx.rocdl.BufferCopy128b(aux), 32)
            fx.copy(st, frag, fx.slice(hws, (None, base + c * 4)))


@flyc.jit
def h_load(cfg: FmoeCfg, r, hb, w_idx):
    """The 256 threads of waves 0-3 load work item ``w_idx``'s h from the
    workspace into h buffer ``hb``."""
    n_p, n_s = _h_chunks(cfg)
    n = n_p + n_s
    hws = _buffer(r.a.hws, T.i32, 16, fx.Int64(1 << 31) - 1)
    base = w_idx * (cfg.h_tile_bytes // 4)
    for k in range_constexpr((n + THREADS - 1) // THREADS):
        c = r.tid + k * THREADS
        if c < n:
            frag = fx.make_rmem_tensor(4, Int32)
            fx.copy(r.load_w, fx.slice(hws, (None, base + c * 4)), frag)
            fx.copy(
                r.read16,
                frag,
                fx.make_view(
                    fx.add_offset(r.lds_i32, _h_lds_i32(cfg, hb, c)),
                    fx.make_layout(4, 1),
                ),
            )


@flyc.jit
def _publish_win(cfg: FmoeCfg, r, w, last):
    """After the h handoff barrier (wave 4, lane 0): tile-window w done, and
    the tile when w is its last window. ``pub`` wg: only when ``last`` (the
    WG's last tile), adding the WG's tile count."""
    n = 1 if const_expr(cfg.pub == "tile") else r.n_tiles
    go = r.tid == THREADS
    if const_expr(cfg.pub == "wg"):
        go = go & last
    if go:
        publish_ready(r, CTRL_WIN + w, n)
        if w == len(cfg.windows) - 1:
            publish_ready(r, CTRL_TILES, n)
        wtrace(cfg, r, 2 + w)


@flyc.jit
def _drain_if(cfg: FmoeCfg, last):
    """Before the handoff barrier: drain every tile (pub tile) or the last."""
    if const_expr(cfg.pub == "tile"):
        drain_stores()
    else:
        if last:
            drain_stores()


@flyc.jit
def _phase1_b(cfg: FmoeCfg, r, it, eb, nb, w_idx):
    """Waves 4-7 in round ``it`` of the gate/up phase, for tile ``it - 1``
    (eb, nb, w_idx): copy its h to HBM; under pp_first also run its window 0."""
    hb = (it - 1) % 2
    per = cfg.windows[0]
    last = it == r.n_tiles
    if const_expr(cfg.colwin_mode in ("pp_first", "pp_paced")):
        # Dynamic phase-2 walks: h goes out write-through first thing in the
        # round and is flagged ready after it (other XCDs may take the tile).
        flag = cfg.p2 != "none" and cfg.p2_steal != "static"
        if const_expr(flag):
            h_store(cfg, r, hb, w_idx, AUX_SYS)

        def pre():
            if const_expr(flag):
                # In-order vmcnt: the round's >63 later loads / stores mean
                # the h stores are done.
                rocdl.s_waitcnt(vmcnt=63)
            else:
                h_store(cfg, r, hb, w_idx)
            _drain_if(cfg, last)  # the last drain also covers every h store
            if const_expr(not cfg.paced):
                r.idle((cfg.n_turns - per) * cfg.pp_b)

        def post():
            if const_expr(flag):  # noqa: SIM102 (runtime ifs)
                if r.tid == THREADS:
                    st_sys(r.a.ctrl + fx.Int64(fx.Int32(P2_HRDY) + w_idx) * 4, 1)
            _publish_win(cfg, r, fx.Int32(0), last)

        t = tile_begin(cfg, r, eb, nb, eb * cfg.ROWS, False, True, hb)
        down_tile(cfg, r, t, it, 0, per, pre, post)
    else:
        h_store(cfg, r, hb, w_idx)
        drain_stores()
        r.idle(cfg.n_pp)


@flyc.jit
def _phase1_a(cfg: FmoeCfg, r, it, eb, nb):
    t = tile_begin(cfg, r, eb, nb, eb * cfg.ROWS, True, False, it % 2)
    gate_up_tile(cfg, r, t)


@flyc.jit
def _phase2_b(cfg: FmoeCfg, r, k, w0):
    """Waves 4-7 in round ``k`` of the windowed down: item k - 1."""
    from .sched import tile_at

    wins = cfg.windows
    W, per = len(wins), wins[0]
    j = (k - 1) % r.n_tiles
    w = w0 + (k - 1) // r.n_tiles
    eb, nb, _ = tile_at(cfg, r, j)
    hb = (k - 1) % 2
    last = j == r.n_tiles - 1

    def pre():
        _drain_if(cfg, last)

    def post():
        _publish_win(cfg, r, w, last)

    t = tile_begin(cfg, r, eb, nb, eb * cfg.ROWS, False, True, hb)
    if const_expr(wins[-1] == per):
        down_tile(cfg, r, t, k, w * per, per, pre, post)
    else:
        if w < W - 1:
            down_tile(cfg, r, t, k, w * per, per, pre, post)
        else:
            down_tile(cfg, r, t, k, fx.Int32((W - 1) * per), wins[-1], pre, post)


@flyc.jit
def _phase2_a(cfg: FmoeCfg, r, k):
    """Waves 0-3 in round ``k`` of the windowed down: item k's h."""
    from .sched import tile_at

    _, _, w_idx = tile_at(cfg, r, k % r.n_tiles)
    h_load(cfg, r, k % 2, w_idx)


@flyc.jit
def run_colwin(cfg: FmoeCfg, r):
    """The colwin schedules (module docstring)."""
    from .sched import tile_at

    wins = cfg.windows
    W, per, pp_b = len(wins), wins[0], cfg.pp_b
    tid, wave, n_tiles, n_pp = r.tid, r.wave, r.n_tiles, cfg.n_pp
    idle = r.idle
    w0 = 0 if cfg.colwin_mode == "two_phase" else 1

    # Phase 1: gate/up of every tile under the ws=2 roles.
    for it in range(n_tiles + 1):
        eb, nb, _ = tile_at(cfg, r, it)
        eb_d, nb_d, w_idx_d = tile_at(cfg, r, it - 1)
        if wave < 4:
            if it < n_tiles:
                _phase1_a(cfg, r, it, eb, nb)
            else:
                idle(n_pp)
        else:
            if it > 0:
                _phase1_b(cfg, r, it, eb_d, nb_d, w_idx_d)
            else:
                idle(n_pp)
    if const_expr("wtrace" in KO):  # noqa: SIM102
        if tid == THREADS:
            wtrace(cfg, r, 1)

    if const_expr(cfg.p2 != "none"):
        from .phase2 import run_phase2

        run_phase2(cfg, r)
    else:
        # Phase 2: windows w0.. over the workgroup's tiles, item k = window
        # w0 + k // n_tiles, tile k % n_tiles; round k: waves 0-3 load item
        # k's h, waves 4-7 run item k - 1's down. Both pass the barriers of
        # item k - 1's down (one in round 0).
        n_items = (W - w0) * n_tiles
        for k in range(n_items + 1):
            wk = w0 + (k - 1) // n_tiles
            n_tw = (wk < W - 1).select(fx.Int32(per), fx.Int32(wins[-1]))
            n_bar = (k > 0).select(n_tw * pp_b + 1, fx.Int32(1))
            if wave < 4:
                if k < n_items:
                    _phase2_a(cfg, r, k)
                idle(n_bar)
            else:
                if k > 0:
                    _phase2_b(cfg, r, k, w0)
                else:
                    idle(1)
