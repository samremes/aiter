# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One-launch TP MXFP4 MoE layer (``fuse=1``): our ws=2 producer and the TP
combine in a single persistent kernel, assembled from the trace-time helpers
of ``kernels/fmoe_mxfp4`` and ``kernels/tp_sdma/combine.py``.

Grid: the producer grid, one 8-wave WG per CU (``fmoe_grid``, 256 on MI355X).
Every WG runs ``run_producer`` and then joins the combine with waves 0-3 (the
combine helpers are 4-wave code: one codec block is 4 waves x 512 elements);
waves 4-7 end. ``s_barrier`` counts only live waves, so the combine's
barriers are 4-wave barriers once waves 4-7 have ended.

Residency: the combine spins on peer flags and local counters, so all
``grid`` WGs must be co-resident. ws=2 compiles with ``waves_per_eu = 2``
(at most 256 VGPRs, the producer's budget; the combine needs 156) and the
LDS is the producer arena plus 2.4 KB of combine LDS, so one WG fits a CU
and ``grid <= CUs`` keeps them all resident (the host checks ``grid``).

``cmb_start``:

- ``after_barrier``: the combine starts with ``wait_producer`` (``ctrl[0] ==
  ctrl[8]``), or per column window (``overlap`` colwin/both: E of window
  ``w`` waits for ``ctrl[1 + w]``, so WGs that finish their tiles early encode
  window 0 while the rest still run later windows).
- ``idle_a``: segment-0 blocks whose rows are already complete are encoded
  early, by the WGs that finish a tile early (after their loop) and by the
  idle gate/up waves of the last ws=2 round (in lockstep with the down waves'
  barriers). See ``pre_*`` below for the protocol.

ctrl words (int32, zeroed per call): ``[0..15]`` producer (plan 9.4),
``[16..47]`` combine, ``[48]`` WGs done with every tile of rounds ``< L``
(``CTRL_PRE``), ``[49]`` pre-encode chunk tickets (``CTRL_PRE_CLAIM``).
"""

import hashlib
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Int8, Int32, Int64, Stream, T

from ..fmoe_mxfp4.config import THREADS as P_THREADS
from ..fmoe_mxfp4.config import FmoeCfg
from ..fmoe_mxfp4.output import drain_stores, publish_ready
from ..fmoe_mxfp4.res import FmoeArgs, setup
from ..fmoe_mxfp4.sched import run_producer, tile_at
from ..kernels_common import format_kernel_name
from . import codec
from . import combine as cmb
from . import xport as xp

STARTS = ("after_barrier", "idle_a")
CTRL_PRE = 48
CTRL_PRE_CLAIM = 49
# LDS words of the combine's flag array used by a_round_pre (0-2 belong to
# wg_publish / _bcast); the fused Arena has 8.
STATE_SLOT = 4
# Debug counters (``counts=True``, kernel name ``_cnt``): ctrl[50] blocks
# pre-encoded by the last-round gate/up waves, [51] by early WGs, [52] A-path
# intervals with PRE complete, [53] early-WG blocks claimed (ready or not).
CTRL_DBG = 50
# Debug trace slot (``CombineCfg.trace``): the WG's start clock (slot 0 of the
# combine trace is then this WG's producer end).
TRACE_WG_START = 58


def _dbg(cx, word):
    if cx.counts:
        fx.atomic_add(
            xp.gptr(cmb.ctrl_addr(cx, fx.Int32(CTRL_DBG + word))),
            fx.Int32(1),
            syncscope="agent",
            ordering=xp.MONO,
        )


# --------------------------------------------------------------------------
# idle_a: early encode of segment-0 blocks whose rows are complete
#
# Protocol (marks and done words are epoch-valued: nothing is zeroed per call):
#
# 1. Rounds. Tile ``w`` of the persistent walk runs in round ``w // grid``;
#    ``L = ceil(n_work / grid) - 1`` is the last round. A token row of P is
#    complete once every tile holding one of its k (token, slot) rows is out.
# 2. Late marks. At its start every WG with a round-L tile stores the call
#    epoch to ``late[tok]`` for the tokens of that tile (waves 4-7, which
#    drain before the release in 3). A token without this call's mark has
#    every slot in rounds ``< L``.
# 3. PRE. Each WG release-adds 1 to ``ctrl[CTRL_PRE]`` once every tile of its
#    rounds ``< L`` is drained: the down waves drain before the h handoff of
#    round ``L`` (the down of the round-``L-1`` tile) and wave 4 releases
#    after it; the ``pub=tile`` mechanism, once per WG. ``ctrl[CTRL_PRE] ==
#    grid`` (then an agent acquire) makes every unmarked row of P visible.
# 4. Pre-encode. Blocks of segment 0 are claimed one at a time from
#    ``ctrl[CTRL_PRE_CLAIM]``; a block whose rows are all unmarked is k-summed
#    and encoded exactly as E(0) would (same bytes, same destinations) and
#    ``done[b] = epoch`` is stored; a claimed block that is not ready is left
#    to E(0). Workers: (a) the WGs with one tile fewer (``n_tiles == L``),
#    after their loop, until the claims run out or ``ctrl[0]`` completes;
#    (b) the gate/up waves 0-3 of every WG's last round (``a_last_round``):
#    one block per down-turn barrier interval, the LDS stage of a block and
#    its flush separated by the joint barrier, so the down waves wait at most
#    one block's latency per turn.
# 5. E(0) skips blocks with ``done[b] == epoch`` (loads and stores dropped,
#    ``CombineCfg.pre_done``). Visibility of ``done`` only affects speed: a
#    re-encode writes identical bytes, and every pre-encoded byte precedes
#    its WG's own E(0) ``wg_publish`` (drain + acq_rel add), which the RS
#    issuer acquires before the puts.
# With L == 0 (one round) nothing is published and idle_a is after_barrier.


def _late_round(cfg, r):
    """``L``: the last round of the walk."""
    grid = fx.Int32(cfg.grid)
    return (r.n_work + grid - fx.Int32(1)) // grid - fx.Int32(1)


@flyc.jit
def pre_mark_late(cfg: FmoeCfg, r, pre):
    """Step 2 (waves 4-7): ``late[tok] = epoch`` for this WG's round-L tile."""
    L = _late_round(cfg, r)
    # Methods bound outside the dynamic if (else the AST rewriter carries r).
    vload, load_i32, ids_src = r.vload, r.load_i32, r.ids_src
    rs = xp.rsrc(pre.late, fx.Int64(r.a.tokens) * fx.Int64(4))
    i = r.tid - fx.Int32(P_THREADS)
    eb, _, _ = tile_at(cfg, r, L)
    if (r.n_tiles == L + fx.Int32(1)) & (L > fx.Int32(0)):
        for k in range_constexpr((cfg.ROWS + P_THREADS - 1) // P_THREADS):
            row = i + fx.Int32(k * P_THREADS)
            row = (row < fx.Int32(cfg.ROWS)).select(row, fx.Int32(0))
            ent = vload(load_i32, ids_src, eb * cfg.ROWS + row, Int32)
            tok = ent & fx.Int32(0xFFFFFF)
            # Padding entries (token T) fall past the descriptor and drop.
            cmb._st(pre.epoch, rs, tok * fx.Int32(4), fx.Int32(0))


@flyc.jit
def pre_b_drain(r, L, it):
    if it == L:
        drain_stores()


@flyc.jit
def pre_b_publish(r, L, it):
    if (it == L) & (r.tid == fx.Int32(P_THREADS)):
        publish_ready(r, CTRL_PRE)


def _blk_ready(cx, pre, b):
    """Every row of flat block ``b`` lacks this call's late mark (uniform)."""
    D = cx.cfg.model_dim
    e0 = fx.Int32(b) * fx.Int32(cmb.BLOCK)
    ra = e0 // fx.Int32(D)
    rb = (e0 + fx.Int32(cmb.BLOCK - 1)) // fx.Int32(D)
    rs = xp.rsrc(pre.late, fx.Int64(cx.rows) * fx.Int64(4))
    la = xp.uni(cmb._ld(rs, ra * fx.Int32(4), fx.Int32(0), T.i32))
    lb = xp.uni(cmb._ld(rs, rb * fx.Int32(4), fx.Int32(0), T.i32))
    # Rows past T read 0 (descriptor bound), never an epoch.
    return (la != pre.epoch) & (lb != pre.epoch)


@flyc.jit
def _store_done(cx, pre, b, live):
    if live & (cx.tid == fx.Int32(0)):
        rs = xp.rsrc(pre.done, fx.Int64(pre.n_done) * fx.Int64(4))
        cmb._st(pre.epoch, rs, fx.Int32(b) * fx.Int32(4), fx.Int32(0))


@flyc.jit
def pre_encode_wg(cx, pre):
    """Step 4a (waves 0-3 of a WG with one tile fewer; waves 4-7 have ended,
    so ``gpu.barrier`` joins the four): poll PRE, then encode claimed blocks
    until the claims run out or the producer is complete."""
    g = cmb.seg_geom(cx, fx.Int32(0))
    b1 = g.blk0 + g.nb
    go = fx.Int32(0)
    if cx.tid == fx.Int32(0):
        # PRE completes when the other WGs finish their round L - 1 tiles,
        # about when this WG leaves its loop; stop polling once the producer
        # is complete (E(0) takes over).
        t0 = xp.now()
        pv = xp.ld_agent(cmb.ctrl_addr(cx, CTRL_PRE))
        fin = fx.Int32(0)
        while (pv < fx.Int32(cx.grid)) & (fin == fx.Int32(0)):
            rocdl.s_sleep(2)
            pv = xp.ld_agent(cmb.ctrl_addr(cx, CTRL_PRE))
            tgt = xp.ld_agent(cmb.ctrl_addr(cx, cmb.CTRL_PROD_TARGET))
            cur = xp.ld_agent(cmb.ctrl_addr(cx, cmb.CTRL_PROD_DONE))
            late = (xp.now() - t0) > fx.Int64(cx.cfg.budget)
            fin = ((tgt > fx.Int32(0)) & (cur >= tgt) | late).select(
                fx.Int32(1), fx.Int32(0)
            )
        go = (pv >= fx.Int32(cx.grid)).select(fx.Int32(1), fx.Int32(0))
        xp.fence_acq_agent()
    go = cmb._bcast(cx, go, 0)
    xp.fence_acq_agent()
    if go != fx.Int32(0):
        b = g.blk0 + cmb._bcast(cx, cmb._claim_issue(cx, fx.Int32(CTRL_PRE_CLAIM)), 1)
        nx = cmb._claim_issue(cx, fx.Int32(CTRL_PRE_CLAIM))
        it = fx.Int32(0)
        while b < b1:
            live = _blk_ready(cx, pre, b)
            raws = cmb.ksum_issue(cx, b, live)
            cmb.ksum_encode(cx, g, b, raws, it & fx.Int32(1), live)
            _store_done(cx, pre, b, live)
            if const_expr(cx.counts):  # noqa: SIM102
                if cx.tid == fx.Int32(0):
                    _dbg(cx, 3)
                    if live:
                        _dbg(cx, 1)
            stop = fx.Int32(0)
            if cx.tid == fx.Int32(0):
                tgt = xp.ld_agent(cmb.ctrl_addr(cx, cmb.CTRL_PROD_TARGET))
                cur = xp.ld_agent(cmb.ctrl_addr(cx, cmb.CTRL_PROD_DONE))
                stop = (cur >= tgt).select(fx.Int32(1), fx.Int32(0))
            c = cmb._bcast(cx, (stop != fx.Int32(0)).select(g.nb, nx), it & fx.Int32(1))
            nx = cmb._claim_issue(cx, fx.Int32(CTRL_PRE_CLAIM))
            b = g.blk0 + c
            it = it + fx.Int32(1)


@flyc.jit
def a_round_pre(cx, pre, barrier, n):
    """Step 4b in the last-round gate/up waves (``a_last_round``): passes
    exactly ``n`` joint barriers. Interval ``i`` (between barriers i-1 and i):
    flush the block staged in ``i - 1``, k-sum + encode + LDS-stage the block
    thread 0 picked in ``i - 1``, and thread 0 picks the next (claim, rows
    ready) into LDS state slot ``(i + 1) % 2``. Nothing is staged in the last
    interval, so every staged block is flushed before the loop ends."""
    cfg = cx.cfg
    g = cmb.seg_geom(cx, fx.Int32(0))
    b1 = g.blk0 + g.nb
    ready = fx.Int32(0)
    prev = fx.Int32(-1)
    for i in range(n):
        st = fx.Int32(
            fx.ptr_load(cx.flag_ptr + fx.Int32(STATE_SLOT) + (i & fx.Int32(1)))
        )
        cur = (i > fx.Int32(0)).select(st, fx.Int32(-1))
        pbuf = (i + fx.Int32(1)) & fx.Int32(1)
        if const_expr(cfg.wire == "int4"):
            pb = (prev >= fx.Int32(0)).select(prev, g.blk0)
            sp = cx.stage_ptr + pbuf * fx.Int32(codec.BLOCK_I32)
            codec.flush_int4(sp, cmb.block_dsts(cx, g, pb), cx.tid, prev >= fx.Int32(0))
        live = cur >= fx.Int32(0)
        cb = live.select(cur, g.blk0)
        if live:
            xp.fence_acq_agent()
        raws = cmb.ksum_issue(cx, cb, live)
        pkt = codec.encode(cfg.wire, cmb.ksum_finish(cfg, raws))
        if const_expr(cfg.wire == "int4"):
            sp = cx.stage_ptr + (i & fx.Int32(1)) * fx.Int32(codec.BLOCK_I32)
            codec.stage_int4(pkt, sp, cx.tid)
        else:
            for rs, soff, aux in cmb.block_dsts(cx, g, cb):
                codec.store_bf16(pkt, rs, soff, cx.tid, aux, live)
        _store_done(cx, pre, cb, live)
        if const_expr(cx.counts):  # noqa: SIM102
            if live & (cx.tid == fx.Int32(0)):
                _dbg(cx, 0)
        if cx.tid == fx.Int32(0):
            nxt = fx.Int32(-1)
            if ready != fx.Int32(0):
                if const_expr(cx.counts):
                    _dbg(cx, 2)
                if i < fx.Int32(n - 2):
                    b = g.blk0 + cmb._claim_issue(cx, fx.Int32(CTRL_PRE_CLAIM))
                    ok = (b < b1).select(fx.Int32(1), fx.Int32(0))
                    if ok != fx.Int32(0):
                        ok = _blk_ready(cx, pre, b).select(fx.Int32(1), fx.Int32(0))
                    nxt = (ok != fx.Int32(0)).select(b, fx.Int32(-1))
            else:
                pv = xp.ld_agent(cmb.ctrl_addr(cx, CTRL_PRE))
                if pv >= fx.Int32(cx.grid):
                    ready = fx.Int32(1)
                    xp.fence_acq_agent()
            fx.ptr_store(
                nxt,
                cx.flag_ptr + fx.Int32(STATE_SLOT) + ((i + fx.Int32(1)) & fx.Int32(1)),
            )
        barrier()
        prev = cur


# --------------------------------------------------------------------------
# kernel


def fused_full_name(fcfg: FmoeCfg, ccfg, start: str, counts=False, parts="ae"):
    """Every producer, combine and start knob (FlyDSL caches by name)."""
    dbg = ("_cnt" if counts else "") + (f"_ip{parts}" if parts != "ae" else "")
    return f"{fcfg.kernel_name}_cs{start.replace('_', '')}_{ccfg.name()}{dbg}"


def fused_name(fcfg: FmoeCfg, ccfg, start: str, counts=False, parts="ae") -> str:
    """A short symbol: readable head + a digest of ``fused_full_name`` (the
    full name overflows the cache directory's file-name limit)."""
    full = fused_full_name(fcfg, ccfg, start, counts, parts)
    dig = hashlib.sha1(full.encode()).hexdigest()[:16]
    head = f"d{fcfg.D}_k{fcfg.topk}_{fcfg.out.replace('_', '')}_w{ccfg.world}"
    return format_kernel_name(f"fused_tp_{head}_{dig}")


def make_fused_kernel(
    fcfg: FmoeCfg,
    ccfg,
    start: str = "after_barrier",
    counts: bool = False,
    parts: str = "ae",
):
    """The ``fuse=1`` launcher for one producer / combine configuration.

    Launch args: the producer's ``o x gu dw ids rw eids nvalid xs gs ds sem p
    tokens experts ctrl aux hws`` (``FmoeArgs``), then ``rank inbox_bytes
    residual residual_out weight out xq xs_out peer_tab send err epoch xh
    trace pre_ws pre_n``, ``stream``. ``ctrl`` is the context's ctrl (producer
    and combine words). ``pre_ws``: int32 workspace of ``tokens`` late marks
    followed by ``pre_n`` done words (``idle_a``; 0 otherwise).
    """
    if start not in STARTS:
        raise ValueError(f"cmb_start {start!r} not in {STARTS}")
    if not (fcfg.ws == 2 and fcfg.tp):
        raise ValueError("the fused kernel runs our ws=2 producer in TP mode")
    if fcfg.colwin and start != "after_barrier":
        raise ValueError("idle_a is for overlap none/rowseg (colwin starts per window)")
    if fcfg.pub != "wg":
        raise ValueError("the fused kernel needs pub=wg")
    GRID = fcfg.grid
    ARENA = fcfg.lm["end"]
    threads = fcfg.threads
    idle_a = start == "idle_a"
    src = ccfg.src

    @fx.struct
    class Arena:
        data: fx.Array[Int8, ARENA, 16]
        red: fx.Array[fx.Float32, 2 * cmb.WAVES * cmb.EPI_ROWS_MAX, 16]
        flag: fx.Array[Int32, 8, 16]
        stage: fx.Array[Int32, 2 * codec.BLOCK_I32 * ccfg.halves, 16]

    def _ptrs(a):
        p = o = s8 = sc = 0
        if src in ("P", "P+O", "P8"):
            p = a.p
        if src in ("P+O", "O32"):
            o = a.o
        if src == "P8":
            s8 = a.aux
        if src == "O32":
            sc = a.aux
        return p, o, s8, sc

    @flyc.jit
    def _encode_b(r, k):
        """halves 2: waves 4-7 run the E stages with waves 0-3, then end."""
        cmb.run_encode_only(_cmb_cx(r, k))

    def _cmb_cx(r, k):
        lds = SimpleNamespace(red=r.lds.red, flag=r.lds.flag, stage=r.lds.stage)
        p, o, s8, sc = _ptrs(r.a)
        cx = cmb.combine_setup(
            ccfg,
            tid=r.tid,
            cid=r.bid,
            ncmb=fx.Int32(GRID),
            rank=k.rank,
            rows=r.a.tokens,
            inbox_bytes=k.inbox_bytes,
            lds=lds,
            peer_tab=k.peer_tab,
            send_ptr=k.send,
            ctrl_ptr=r.a.ctrl,
            err_ptr=k.err,
            epoch_ptr=k.epoch,
            xh=k.xh,
            p_ptr=p,
            o_ptr=o,
            s8_ptr=s8,
            sc_ptr=sc,
            res_ptr=k.res,
            res_out_ptr=k.res_out,
            w_ptr=k.w,
            out_ptr=k.out,
            xq_ptr=k.xq,
            xs_ptr=k.xs_out,
            trace_ptr=k.trace,
            done_ptr=k.pre_ws + fx.Int64(r.a.tokens) * fx.Int64(4),
        )
        cx.grid = GRID
        cx.counts = counts
        return cx

    @flyc.jit
    def _combine(r, k):
        """Waves 0-3 after the producer loop."""
        lds = SimpleNamespace(red=r.lds.red, flag=r.lds.flag, stage=r.lds.stage)
        p, o, s8, sc = _ptrs(r.a)
        cx = cmb.combine_setup(
            ccfg,
            tid=r.tid,
            cid=r.bid,
            ncmb=fx.Int32(GRID),
            rank=k.rank,
            rows=r.a.tokens,
            inbox_bytes=k.inbox_bytes,
            lds=lds,
            peer_tab=k.peer_tab,
            send_ptr=k.send,
            ctrl_ptr=r.a.ctrl,
            err_ptr=k.err,
            epoch_ptr=k.epoch,
            xh=k.xh,
            p_ptr=p,
            o_ptr=o,
            s8_ptr=s8,
            sc_ptr=sc,
            res_ptr=k.res,
            res_out_ptr=k.res_out,
            w_ptr=k.w,
            out_ptr=k.out,
            xq_ptr=k.xq,
            xs_ptr=k.xs_out,
            trace_ptr=k.trace,
            done_ptr=k.pre_ws + fx.Int64(r.a.tokens) * fx.Int64(4),
        )
        cx.grid = GRID
        cx.counts = counts
        if const_expr(idle_a):
            L = _late_round(fcfg, r)
            if const_expr("e" in parts):  # noqa: SIM102
                if (r.n_tiles == L) & (L > fx.Int32(0)):
                    pre_encode_wg(cx, _pre_ns(r, k, cx.epoch))
        # ccfg.prod_wait: ctrl[0] before E(0), or ctrl[1 + w] per window.
        cmb.run_combine(cx)

    @flyc.kernel(
        name=fused_name(fcfg, ccfg, start, counts, parts),
        known_block_size=[threads, 1, 1],
    )
    def fused_tp(
        arg_o: Int64,
        arg_x: Int64,
        arg_gu: Int64,
        arg_dw: Int64,
        arg_ids: Int64,
        arg_rw: Int64,
        arg_eids: Int64,
        arg_nvalid: Int64,
        arg_xs: Int64,
        arg_gs: Int64,
        arg_ds: Int64,
        arg_sem: Int64,
        arg_p: Int64,
        i32_tokens: Int32,
        i32_experts: Int32,
        arg_ctrl: Int64,
        arg_aux: Int64,
        arg_hws: Int64,
        rank: Int32,
        inbox_bytes: Int32,
        res_ptr: Int64,
        res_out_ptr: Int64,
        w_ptr: Int64,
        out_ptr: Int64,
        xq_ptr: Int64,
        xs_out_ptr: Int64,
        peer_tab: Int64,
        send_ptr: Int64,
        err_ptr: Int64,
        epoch_ptr: Int64,
        xh_ptr: Int64,
        trace_ptr: Int64,
        pre_ws: Int64,
        pre_n: Int32,
    ):
        a = FmoeArgs(
            arg_o,
            arg_x,
            arg_gu,
            arg_dw,
            arg_ids,
            arg_rw,
            arg_eids,
            arg_nvalid,
            arg_xs,
            arg_gs,
            arg_ds,
            arg_sem,
            arg_p,
            i32_tokens,
            i32_experts,
            arg_ctrl,
            arg_aux,
            arg_hws,
        )
        k = SimpleNamespace(
            rank=rank,
            inbox_bytes=inbox_bytes,
            res=res_ptr,
            res_out=res_out_ptr,
            w=w_ptr,
            out=out_ptr,
            xq=xq_ptr,
            xs_out=xs_out_ptr,
            peer_tab=peer_tab,
            send=send_ptr,
            err=err_ptr,
            epoch=epoch_ptr,
            xh=xh_ptr,
            trace=trace_ptr,
            pre_ws=pre_ws,
            pre_n=pre_n,
        )
        r = setup(fcfg, a, Arena)
        _trace_start(r, k)
        _producer(r, k)
        if const_expr(ccfg.halves == 2):
            if r.wave < 4:
                _combine(r, k)
            else:
                _encode_b(r, k)
        elif r.wave < 4:
            _combine(r, k)

    @flyc.jit
    def _trace_start(r, k):
        """Debug (``ccfg.trace``): WG start clock in trace slot TRACE_WG_START."""
        if const_expr(ccfg.trace):  # noqa: SIM102 (trace-time, then runtime)
            if r.tid == fx.Int32(0):
                addr = k.trace + fx.Int64(
                    (r.bid * fx.Int32(cmb.TRACE_SLOTS) + fx.Int32(TRACE_WG_START))
                    * fx.Int32(8)
                )
                fx.generic_store(
                    fx.inttoptr(
                        fx.PointerType.get(T.i64, fx.AddressSpace.Global, 8), addr
                    ),
                    xp.now(),
                )

    def _pre_ns(r, k, epoch):
        return SimpleNamespace(
            late=k.pre_ws,
            done=k.pre_ws + fx.Int64(r.a.tokens) * fx.Int64(4),
            n_done=k.pre_n,
            epoch=epoch,
        )

    def _a_cx(r, k):
        lds = SimpleNamespace(red=r.lds.red, flag=r.lds.flag, stage=r.lds.stage)
        p, o, s8, sc = _ptrs(r.a)
        cx = cmb.combine_setup(
            ccfg,
            tid=r.tid,
            cid=r.bid,
            ncmb=fx.Int32(GRID),
            rank=k.rank,
            rows=r.a.tokens,
            inbox_bytes=k.inbox_bytes,
            lds=lds,
            peer_tab=k.peer_tab,
            send_ptr=k.send,
            ctrl_ptr=r.a.ctrl,
            err_ptr=k.err,
            epoch_ptr=k.epoch,
            xh=k.xh,
            p_ptr=p,
            o_ptr=o,
            s8_ptr=s8,
            sc_ptr=sc,
        )
        cx.grid = GRID
        cx.counts = counts
        return cx

    @flyc.jit
    def _producer(r, k):
        if const_expr(idle_a):
            epoch = xp.uni(fx.Int32(xp.ld_agent(k.epoch))) + fx.Int32(1)
            pre = _pre_ns(r, k, (epoch == fx.Int32(0)).select(fx.Int32(1), epoch))
            if r.wave >= 4:
                pre_mark_late(fcfg, r, pre)
            L = _late_round(fcfg, r)
            barrier = r.barrier

            def b_pre(it):
                pre_b_drain(r, L, it)

            def b_post(it):
                pre_b_publish(r, L, it)

            def a_last(n):
                a_round_pre(_a_cx(r, k), pre, barrier, n)

            run_producer(fcfg, r, a_last if "a" in parts else None, (b_pre, b_post))
        else:
            run_producer(fcfg, r)

    @flyc.jit
    def launch_fused_tp(
        arg_o: Int64,
        arg_x: Int64,
        arg_gu: Int64,
        arg_dw: Int64,
        arg_ids: Int64,
        arg_rw: Int64,
        arg_eids: Int64,
        arg_nvalid: Int64,
        arg_xs: Int64,
        arg_gs: Int64,
        arg_ds: Int64,
        arg_sem: Int64,
        arg_p: Int64,
        i32_tokens: Int32,
        i32_experts: Int32,
        arg_ctrl: Int64,
        arg_aux: Int64,
        arg_hws: Int64,
        rank: Int32,
        inbox_bytes: Int32,
        res_ptr: Int64,
        res_out_ptr: Int64,
        w_ptr: Int64,
        out_ptr: Int64,
        xq_ptr: Int64,
        xs_out_ptr: Int64,
        peer_tab: Int64,
        send_ptr: Int64,
        err_ptr: Int64,
        epoch_ptr: Int64,
        xh_ptr: Int64,
        trace_ptr: Int64,
        pre_ws: Int64,
        pre_n: Int32,
        stream: Stream = Stream(None),  # noqa: B008
    ):
        fused_tp(
            arg_o,
            arg_x,
            arg_gu,
            arg_dw,
            arg_ids,
            arg_rw,
            arg_eids,
            arg_nvalid,
            arg_xs,
            arg_gs,
            arg_ds,
            arg_sem,
            arg_p,
            i32_tokens,
            i32_experts,
            arg_ctrl,
            arg_aux,
            arg_hws,
            rank,
            inbox_bytes,
            res_ptr,
            res_out_ptr,
            w_ptr,
            out_ptr,
            xq_ptr,
            xs_out_ptr,
            peer_tab,
            send_ptr,
            err_ptr,
            epoch_ptr,
            xh_ptr,
            trace_ptr,
            pre_ws,
            pre_n,
            value_attrs={"rocdl.waves_per_eu": fcfg.occ * 2},
        ).launch(grid=(GRID, 1, 1), block=(threads, 1, 1), stream=stream)

    launch_fused_tp.func.__name__ = (
        f"launch_{fused_name(fcfg, ccfg, start, counts, parts)}"
    )
    return launch_fused_tp
