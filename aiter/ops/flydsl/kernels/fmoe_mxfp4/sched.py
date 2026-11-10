# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Role scheduling of the fused MXFP4 MoE over its persistent tile walk.

``run_producer`` is the whole producer: ws 0 (four waves do every phase),
ws 1 (four output waves merge the relay), ws 2 (waves 0-3 gate/up of tile r
while waves 4-7 run down + output of tile r - 1) and, in the TP output mode,
the per-tile release of ``ctrl[0]`` and the column-window schedules
(``colwin``). A kernel that appends work (a TP combine) calls it and then
continues; see ``producer_exit`` for what is idle and free afterwards."""

from functools import partial

import flydsl.compiler as flyc
from flydsl.expr import const_expr, rocdl

from .colwin import run_colwin, wtrace
from .config import CTRL_TARGET, CTRL_TILES, KO, THREADS, FmoeCfg
from .down import down_tile
from .gate_up import gate_up_tile
from .output import (
    ctrl_store,
    drain_stores,
    flush_overflow,
    load_col_scales,
    out_views,
    output_tile,
    publish_ready,
)
from .tile import tile_begin


def tile_at(cfg: FmoeCfg, r, it):
    """The ``it``-th tile of this workgroup: (row block, column tile, work
    index); past the last full round the tail goes to every other slot."""
    w_idx = (it < r.full).select(it * cfg.grid + r.lin, r.full * cfg.grid + r.tail_w)
    return w_idx // cfg.ps_deno, w_idx % cfg.ps_deno, w_idx


def compute_tile(
    cfg: FmoeCfg,
    r,
    eb,
    nb,
    row0,
    it,
    gu=True,
    dn=True,
    hb=0,
    pre_handoff=None,
    post_handoff=None,
):
    """Tile (eb, nb): gate/up and requant (``gu``) into h buffer ``hb``,
    then down and the output (``dn``); ws 2 splits the roles."""
    t = tile_begin(cfg, r, eb, nb, row0, gu, dn, hb)
    if const_expr(gu):
        gate_up_tile(cfg, r, t)
    if const_expr(dn and not gu and cfg.tail == "split2"):
        _down_split(cfg, r, t, it, pre_handoff, post_handoff)
    elif const_expr(dn):
        down_tile(cfg, r, t, it, pre_handoff=pre_handoff, post_handoff=post_handoff)


@flyc.jit
def _down_split(cfg: FmoeCfg, r, t, it, pre_handoff, post_handoff):
    """ws 2 down role under tail split2: the split tail tile (round full + 1)
    runs half the turns (``r.half`` picks which), then idles the other half's
    barriers, so both roles still pass ``n_pp`` barriers in the round."""
    half_n = cfg.n_turns // 2
    # Methods and fields bound outside the dynamic if (else the AST rewriter
    # carries r as branch state).
    idle = r.idle
    t0 = r.half * half_n
    if (r.split != 0) & (it == r.full + 1):
        down_tile(
            cfg,
            r,
            t,
            it,
            t0=t0,
            n_tw=half_n,
            pre_handoff=pre_handoff,
            post_handoff=post_handoff,
        )
        idle((cfg.n_turns - half_n) * cfg.pp_b)
    else:
        down_tile(cfg, r, t, it, pre_handoff=pre_handoff, post_handoff=post_handoff)


@flyc.jit
def run_producer(cfg: FmoeCfg, r, a_last_round=None, b_round_hooks=None):
    """The persistent tile loop and its roles (see the module docstring).

    ``a_last_round(n)`` (ws 2, not colwin): what waves 0-3 run in the last
    round, while waves 4-7 run the last tile's down + output, in place of
    idling; it must pass exactly ``n`` barriers (``r.barrier``). The LDS it
    may use then: the token panels and token scales (below ``off_relay`` and
    ``off_xs .. off_stage``) and h buffer ``n_tiles % 2``.

    ``b_round_hooks = (pre, post)`` (ws 2, ``pub`` wg, not colwin): waves 4-7
    call ``pre(it)`` / ``post(it)`` around the h handoff barrier of every
    round ``it`` they run a down in (``down_tile``'s ``pre_handoff`` /
    ``post_handoff``), e.g. a drain and a release of one chosen round."""
    ws, pp, ROWS, n_pp, tp = cfg.ws, cfg.pp, cfg.ROWS, cfg.n_pp, cfg.tp
    tid, wave = r.tid, r.wave
    trace, idle, barrier = r.trace, r.idle, r.barrier
    n_tiles = r.n_tiles
    if const_expr(tp):
        out_views(cfg, r)
        if tid == 0:
            ctrl_store(r, CTRL_TARGET, r.n_target)
        if const_expr("wtrace" in KO):  # noqa: SIM102
            if tid == 0:
                wtrace(cfg, r, 0)
        if const_expr(cfg.out == "int16_atomic"):
            load_col_scales(cfg, r)
            r.barrier()  # every role: 1 / sc in LDS

    def publish_b():
        """ws 2, after the h handoff barrier: tile done (wave 4, lane 0)."""
        if tid == THREADS:
            publish_ready(r, CTRL_TILES)
            wtrace(cfg, r, 2)

    if const_expr(cfg.colwin):
        run_colwin(cfg, r)
    elif const_expr(pp):
        if const_expr(cfg.prio == "b"):  # noqa: SIM102 (trace-time, then runtime)
            if wave >= 4:
                rocdl.s_setprio(1)
        # Round r: waves 0-3 run gate/up of tile r into h buffer r % 2,
        # waves 4-7 down and the output of tile r - 1, both passing n_pp
        # barriers.
        for it in range(n_tiles + 1):
            eb, nb, _ = tile_at(cfg, r, it)
            eb_d, nb_d, _ = tile_at(cfg, r, it - 1)
            if wave < 4:
                if const_expr("trace" in KO):  # noqa: SIM102
                    if tid == 0:
                        trace(it, 0)
                if it < n_tiles:
                    compute_tile(cfg, r, eb, nb, eb * ROWS, it, dn=False, hb=it % 2)
                else:
                    if const_expr(a_last_round is not None):
                        a_last_round(n_pp)
                    else:
                        idle(n_pp)
                if const_expr("trace" in KO):  # noqa: SIM102
                    if tid == 0:
                        trace(it, 1)
            else:
                if const_expr("trace" in KO):  # noqa: SIM102
                    if tid == THREADS:
                        trace(it, 2)
                if it > 0:
                    if const_expr(tp and cfg.pub == "tile"):
                        compute_tile(
                            cfg,
                            r,
                            eb_d,
                            nb_d,
                            eb_d * ROWS,
                            it,
                            gu=False,
                            hb=(it - 1) % 2,
                            pre_handoff=drain_stores,
                            post_handoff=publish_b,
                        )
                    elif const_expr(b_round_hooks is not None):
                        compute_tile(
                            cfg,
                            r,
                            eb_d,
                            nb_d,
                            eb_d * ROWS,
                            it,
                            gu=False,
                            hb=(it - 1) % 2,
                            pre_handoff=partial(b_round_hooks[0], it),
                            post_handoff=partial(b_round_hooks[1], it),
                        )
                    else:
                        compute_tile(
                            cfg,
                            r,
                            eb_d,
                            nb_d,
                            eb_d * ROWS,
                            it,
                            gu=False,
                            hb=(it - 1) % 2,
                        )
                else:
                    idle(n_pp)
                if const_expr("trace" in KO):  # noqa: SIM102
                    if tid == THREADS:
                        trace(it, 3)
    else:
        for it in range(n_tiles):
            eb, nb, _ = tile_at(cfg, r, it)
            row0 = eb * ROWS
            if const_expr("trace" in KO):  # noqa: SIM102 (trace-time if)
                if tid == 0:
                    trace(it, 0)
            if const_expr(ws):
                if wave < 4:
                    compute_tile(cfg, r, eb, nb, row0, it)
                else:
                    output_tile(cfg, r, row0)
            else:
                compute_tile(cfg, r, eb, nb, row0, it)
                if const_expr(tp and cfg.pub == "tile"):
                    drain_stores()
                    barrier()
                    if tid == 0:
                        publish_ready(r, CTRL_TILES)
                        wtrace(cfg, r, 2)
            if const_expr("trace" in KO):
                if tid == 0:
                    trace(it, 2)
                if tid == THREADS:
                    trace(it, 3)
    if const_expr(cfg.prio == "b" and pp and not cfg.colwin):
        rocdl.s_setprio(0)
    if const_expr(tp and cfg.out == "int16_atomic"):
        flush_overflow(cfg, r)  # before the release below covers it
    if const_expr(tp and cfg.pub == "wg" and not cfg.colwin):
        # Every wave drains, both roles join, one lane adds the WG's tiles.
        drain_stores()
        barrier()
        if tid == 0:
            publish_ready(r, CTRL_TILES, n_tiles)
            wtrace(cfg, r, 2)
    if const_expr(tp and "wtrace" in KO):  # noqa: SIM102
        if tid % THREADS == 0:
            wtrace(cfg, r, 15)


def producer_exit(cfg: FmoeCfg):
    """What a kernel appending work after ``run_producer`` can rely on
    (trace-time facts; no barrier is implied):

    - ``idle_waves``: under ws 2 waves 0-3 finish one round (the last
      ``n_pp``-barrier idle round) before waves 4-7, which run the last
      tile's down + output; the A waves are free once they leave the loop
      but still owe ``n_pp`` barriers to the B waves' last round, so an
      appended stage must not barrier before both roles have left the loop.
    - ``lds_free``: every LDS byte of the arena is dead after the loop
      (relay, panels, h buffers); a ``barrier`` first, since the B waves read
      the relay until their last merge.
    """
    return {
        "idle_waves": (0, 1, 2, 3) if cfg.pp else (),
        "lds_bytes": cfg.lm["end"],
        "threads": cfg.threads,
    }
