# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa: B023  (the per-unit closures are traced within their iteration)

"""Down of one tile: the scaled fp4 MFMAs over the tile's h buffer in
``TURN_N``-column turns, the routing-weighted epilogue into the LDS relay, and
the merge of each turn (``output.make_merge``) under the next turn's MFMAs."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import BFloat16, Float32
from flydsl.expr.typing import Vector as Vec

from .config import ADMIT_WAIT, KO, FmoeCfg
from .output import epilogue_store, make_merge
from .res import now


@flyc.jit
def down_tile(
    cfg: FmoeCfg,
    r,
    t,
    it,
    t0=0,
    n_tw=None,
    pre_handoff=None,
    post_handoff=None,
    mid_hook=None,
):
    """Down and the output of tile ``t`` (``tile_begin``) for the turns
    ``t0 .. t0 + n_tw`` (all by default; ``t0`` may be a runtime Int32 when
    ``n_tw`` is given). Under ws 0 it waits for admission first; under ws 2
    it ends with the barrier matching gate/up's h handoff, with the hooks
    ``pre_handoff`` (after the last merge is issued) and ``post_handoff``
    (after the barrier) around it. ``it``: the tile's round (KO=trace).
    ``mid_hook`` (partial tiles only): called once after the first group of
    turns (the phase-2 xcd_dyn1 claim resolution)."""
    slices, ws, pp = cfg.slices, cfg.ws, cfg.pp
    n_t, n_kb, n_kq = cfg.n_t, cfg.n_kb, cfg.n_kq
    n_groups, dn_depth, n_group = cfg.n_groups, cfg.dn_depth, cfg.n_group
    pp_b, grid, down_limit = cfg.pp_b, cfg.grid, cfg.down_limit
    n_turns = cfg.n_turns if n_tw is None else n_tw
    whole = isinstance(t0, int) and t0 == 0 and n_turns == cfg.n_turns
    RELAY_PITCH = cfg.lm["pitch"]
    h_panel = cfg.lm["h_panel"]
    tid, lds_i32, lds_bf16 = r.tid, r.lds_i32, r.lds_bf16
    stack_off, read_frag = r.stack_off, r.read_frag
    y, w_d, s_d, b_dn = r.y, r.w_d, r.s_d, r.b_dn
    nb, row0, gu = t.nb, t.row0, t.gu
    st_b, hs_r, rw_b = t.st_b, t.hs_r, t.rw_b
    down_loads, load_down = t.down_loads, t.load_down

    sem_load, sem_add, trace = r.sem_load, r.sem_add, r.trace
    # prio (ws 2): the down waves' priority around their MFMA runs / merges.
    prio_mma = pp and cfg.prio in ("bmma", "bmma_merge")
    prio_merge = pp and cfg.prio == "bmma_merge"

    def turn_at(k):
        """Turn ``t0 + k`` (k a Python int)."""
        if const_expr(isinstance(t0, int)):
            return fx.Int32(t0 + k)
        return t0 + k

    # Admission: wait (bounded) while down_limit workgroups are in down.
    # (admit 16 lets every workgroup in: no semaphore at all.)
    if const_expr(down_limit < grid):  # noqa: SIM102 (trace-time if)
        if tid == 0:
            t_dead = now() + ADMIT_WAIT
            while (sem_load() >= down_limit) & (now() - t_dead < 0):
                llvm.inline_asm(None, [], "s_sleep 2", "", has_side_effects=True)
            sem_add(1)
    if const_expr(not pp):
        r.barrier()
    if const_expr("trace" in KO and not pp):  # noqa: SIM102
        if tid == 0:
            trace(it, 1)
    if const_expr(not gu):
        # ws 2: the first down weights (gate/up issues them
        # during its requant otherwise).
        for q in range_constexpr(dn_depth - 1):
            load_down(turn_at(q // slices), nb * slices + q % slices, q)

    # The h scales, the down B scale: dword (kq, gi), byte kb % 4.
    hs = [
        [
            fx.ptr_load(fx.add_offset(lds_i32, hs_r + (kq * n_groups + gi) * 64))
            for gi in range_constexpr(n_groups)
        ]
        for kq in range_constexpr(n_kq)
    ]
    merge = None
    if const_expr(ws != 1):
        merge = make_merge(cfg, r, row0)

    def epilogue(turn, slot, gi):
        """Group gi's results, times the routing weight, into the relay."""
        if const_expr(cfg.out != "bf16"):
            epilogue_store(cfg, r, turn, slot, gi, rw_b[gi])
            return
        for tt in range_constexpr(n_t):
            v = y[tt][gi].load() * Vec.filled(4, rw_b[gi], Float32)
            frag = fx.make_rmem_tensor(4, BFloat16)
            frag.store(v.to(BFloat16))
            idx = r.relay_w[slot] + (
                gi * 16 * RELAY_PITCH + 128 * (tt // 2) + 16 * (tt % 2)
            )
            fx.copy(
                r.write8,
                frag,
                fx.make_view(fx.add_offset(lds_bf16, idx), fx.make_layout(4, 1)),
            )

    def down_turn(turn, slot, u0, prev):
        """MFMAs of ``turn`` into relay ``slot``, one unit per column slice
        (K = cols), the weights of unit u in buffer u % dn_depth;
        meanwhile loads the weights dn_depth - 1 units ahead and merges
        turn ``prev`` (the other slot)."""
        for sl in range_constexpr(slices):
            u = u0 + sl
            ahead = sl + dn_depth - 1
            nxt = turn + ahead // slices
            if const_expr(ahead >= slices):
                # Past the last turn: re-read it (an L2 hit), unused.
                if const_expr(whole):
                    nxt = (nxt < n_turns).select(nxt, fx.Int32(n_turns - 1))
                else:
                    last = turn_at(n_turns - 1)
                    nxt = (nxt <= last).select(nxt, last)
            side = down_loads(
                nxt,
                nb * slices + ahead % slices,
                (u + dn_depth - 1) % dn_depth,
            )
            w = w_d[u % dn_depth]
            sw = s_d[u % dn_depth]

            def read_dn(gi, frags):
                for kb in range_constexpr(n_kb):
                    frags[kb].store(
                        read_frag(
                            st_b[kb % 2] + (sl * h_panel + stack_off(kb // 2, gi)) // 4
                        )
                    )

            def job(gi, kb, tt, b):
                k = sl * n_kb + kb  # 128-K block of the down GEMM

                def f():
                    if const_expr("dn_mfma" in KO):
                        return
                    r.mfma(
                        y[tt][gi],
                        w[tt][kb],
                        b[kb],
                        r.zero if const_expr(k == 0) else y[tt][gi],
                        (kb % 2) * 2 + tt % 2,
                        k % 4,
                        sw[tt // 2][kb // 2].load()[0],
                        hs[k // 4][gi],
                    )

                return f

            # Token group major: a group's B is read from the h panel one
            # group ahead and lives for its MFMAs only.
            read_dn(0, b_dn[0])
            n_side = len(side)
            for gi in range_constexpr(n_groups):
                if const_expr(gi + 1 < n_groups):
                    read_dn(gi + 1, b_dn[(gi + 1) % 2])
                b = b_dn[gi % 2]
                if const_expr(prio_mma):
                    rocdl.s_setprio(1)
                r.mfma_run(
                    [
                        job(gi, kb, tt, b)
                        for kb in range_constexpr(n_kb)
                        for tt in range_constexpr(n_t)
                    ],
                    side[n_side * gi // n_groups : n_side * (gi + 1) // n_groups],
                )
                if const_expr(prio_mma):
                    rocdl.s_setprio(0)
                if const_expr(sl + 1 == slices and gi > 0):
                    epilogue(turn, slot, gi - 1)
                if const_expr(prev is not None and ws != 1):
                    if const_expr(prio_merge):
                        rocdl.s_setprio(1)
                    merge(prev, 1 - slot, sl * n_groups + gi, n_groups * slices)
                    if const_expr(prio_merge):
                        rocdl.s_setprio(0)
            if const_expr(sl + 1 == slices):
                epilogue(turn, slot, n_groups - 1)
            elif const_expr(pp and (sl + 1) % (slices // pp_b) == 0):
                r.barrier()  # ws 2: one gate/up step a slices / pp_b units
        r.step_barrier()

    # Turns go in groups of n_group so the relay slots alternate and the
    # weight buffers cycle; turn t's merge runs under turn t + 1's MFMAs.
    def down_group_turns(g0, first):
        for i in range_constexpr(n_group):
            prev = None if const_expr(first and i == 0) else g0 + (i - 1)
            down_turn(g0 + i, i % 2, (i * slices) % dn_depth, prev)

    if const_expr(whole):
        down_group_turns(fx.Int32(0), True)
        for grp in range(1, n_turns // n_group):
            down_group_turns(grp * n_group, False)
        if const_expr(ws != 1):
            merge(fx.Int32(n_turns - 1), 1, 0, 1)
    else:
        down_group_turns(turn_at(0), True)
        if const_expr(mid_hook is not None):
            mid_hook()
        for grp in range(1, n_turns // n_group):
            down_group_turns(turn_at(0) + grp * n_group, False)
        if const_expr(ws != 1):
            merge(turn_at(n_turns - 1), 1, 0, 1)
    if const_expr(pre_handoff is not None):
        pre_handoff()
    if const_expr(pp):
        r.barrier()  # matches gate/up's h handoff
    if const_expr(post_handoff is not None):
        post_handoff()
    if const_expr(down_limit < grid):  # noqa: SIM102 (trace-time if)
        if tid == 0:
            sem_add(-1)
