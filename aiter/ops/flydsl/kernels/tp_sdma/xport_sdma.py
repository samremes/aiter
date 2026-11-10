# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""SDMA transports of the TP MoE combine (plan section 9.5). Final API.

Notes, numbers and kill criteria:
``~/dev/docs/quilt-fmoe-cursor/artifacts/tp8-sdma/xport-notes.md``.

Host side (per rank; no collective, no IPC: peer addresses come from the caller)
--------------------------------------------------------------------------------
``tr = init_handles(kind, rank, world, device, peer_devices, *, q_per_peer=1)``
    ``kind="own_pkt"``: ``tp_sdma.sdma_queues.SdmaQueues``, one user-mode SDMA
    queue per (peer, q) on the engine KFD recommends for that xGMI link.
    ``kind="host_gated"``: ``tp_sdma.host_gated.HostGated`` (eager only).
    ``kind="cco_put"`` raises ``NotImplementedError(CCO_UNAVAILABLE)``.
    ``device`` and ``peer_devices[r]`` are HIP ordinals as seen by this process
    (``list(range(world))`` when every rank sees all GPUs). Call it once per
    TP group after ``torch.cuda.set_device``; ``q_per_peer`` is 1 or 2.
``tr.handles_ptr``  ``xh``, the device table the kernel gets (int64).
``tr.read_err()`` / ``tr.clear_err()``  the sticky error word (synchronizes).
``tr.close()``  destroys the queues; no kernel may be using ``xh``.
own_pkt also: ``tr.reset_quiet()`` (between graph captures), ``tr.engines()``,
``tr.hw_pointers()``. host_gated also: ``tr.arm(k, plan)`` before every
eager call, ``tr.wait_idle()``.

``xh`` layout
    own_pkt: int64 ``[max(world * q_per_peer, 16), HANDLE_WORDS=16]``, row
    ``peer * q_per_peer + q``, fields ``sdma_queues.H_*`` (ring, HW read and
    write pointers, doorbell, reservation/commit counters, quiet word,
    flag-staging shadow, ``H_VALID``, ``H_ERR``). This rank's row and the
    padding rows are zero (``H_VALID == 0``). host_gated: int64
    ``[world, GATES_PER_PEER=8]``, the HSA signal-value address of gate ``k``
    of peer ``p``. Kernels treat ``xh`` as opaque and pass it through.

Device side (trace-time FlyDSL functions; called by all lanes of exactly one
wave unless the name ends in ``_lane``)
-------------------------------------------------------------------------
``put_own_pkt(xh, peer, src, dst, nbytes, flag_dst, flag_val, *,
signal="atomic_pkt", q=0, q_per_peer=1, mp=True, budget=DEFAULT_BUDGET, wb=True)``
    Lane 0 writes one 64 B slot on queue ``(peer, q)``: ``COPY_LINEAR`` of
    ``nbytes`` from ``src`` to ``dst``, then the signal, and rings the doorbell.
    ``signal="atomic_pkt"``: an SDMA ``ATOMIC`` swap of the 64-bit word
    ``flag_dst`` to ``flag_val``. ``signal="flag_copy"``: ``flag_val`` is staged
    at the slot's offset in the queue's shadow buffer and an 8 B copy behind
    the data writes it to ``flag_dst``. Either way the engine executes the
    signal after the copy on the same queue, so a peer that observes
    ``flag_dst == flag_val`` with a system-scope acquire sees all ``nbytes``.
    ``nbytes == 0`` sends the signal only; ``nbytes < 2**30``. ``mp=False``
    is allowed only when one lane in the whole grid ever writes the queue.
    ``wb=False`` skips the issuing wave's ``buffer_wbl2`` when the producers
    already released the source at system scope. Returns nothing; failures go
    to the error word.
``put_own_pkt_lane(...)``  The same, by every active lane with its own
    arguments (one lane per peer). At most one lane per queue per call.
``post_wait_own_pkt_lane(xh, peer, addr, value, *, func=POLL_EQ, q=0, ...)``
    ``prepost``: a ``POLL_REGMEM`` that holds the queue's later packets until
    the 32-bit word ``addr`` matches. Head-of-line blocks the queue: keep such
    puts on their own queue (``q_per_peer=2``).
``quiet_own_pkt(xh, rows=16, *, mp=True, budget=DEFAULT_BUDGET)``
    Local completion of every put this rank issued before the call (lane r
    fences row r; rows without a queue are skipped). Needed before a send
    buffer or a staged flag is rewritten. ``rows`` must cover
    ``world * q_per_peer`` (16 does for TP8, q_per_peer=2).
``put_host_gated(xh, peer, src, dst, nbytes, flag_dst, flag_val, *, k=0)``
    Lane 0 releases gate ``k`` of ``peer`` (a system-scope store of 0 after a
    ``buffer_wbl2``); the host armed the copies and the flag write of that gate
    with ``tr.arm`` before the launch, so the data arguments are ignored.
``quiet_host_gated(xh)``  a no-op: the host observes completion in ``arm``.
``put_cco`` / ``quiet_cco``  raise ``NotImplementedError(CCO_UNAVAILABLE)``;
    ``knobs.validate`` rejects ``xport=cco_put`` with the same reason.

Epoch and flag conventions
    Flags are 8 B aligned 64-bit words in uncached or fine-grained memory;
    the engine writes all 64 bits (``fx.Int64(flag_val)``). An epoch grows by
    one per call (never 0); a consumer compares the low 32 bits wrap-safe
    (``(int32)(cur - want) >= 0``), so 32-bit epochs are fine. Ordering holds
    only within one queue: never signal one flag word from two queues in
    flight at once (the combine keeps RS on q0 and AG on q1 with separate
    flag words), and re-signal a word only after its consumer acked the
    previous epoch or after ``quiet``.

Error word
    One sticky int32 per rank (``H_ERR``, uncached), OR of
    ``sdma_pkt.ERR_RING_FULL`` (1: no slot within the budget, the put was
    dropped), ``ERR_COMMIT`` (2: the in-order commit wait timed out and the
    doorbell was rung out of order),
    ``ERR_QUIET`` (4) and ``ERR_FLAG`` (8). Every spin is bounded by ``budget``
    ``s_memrealtime`` ticks (100 MHz; default 2 s), so a dead engine shows up
    as an error, never a hang. The host reads it with ``tr.read_err()`` after
    the call; it stays set until ``tr.clear_err()``.

Memory contract for callers
    - Source visibility: the engine reads ``src`` from memory, not through a
      CU L2. Every wave that wrote the source issues a system-scope release
      (``buffer_wbl2``) before it publishes readiness; ``put_*`` adds one for
      the issuing wave unless ``wb=False``.
    - Destinations: inboxes and flags uncached (``sdma_queues.alloc_uncached``)
      or fine-grained; the consumer polls the flag with a system-scope acquire.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu

from aiter.ops.flydsl.tp_sdma.sdma_queues import H_VALID

from .sdma_pkt import (
    ATOMIC_SWAP64,
    DEFAULT_BUDGET,
    HANDLE_BYTES,
    POLL_EQ,
    Queue,
    _i32,
    commit_slot,
    fence_release_sys,
    field,
    ld64,
    pkt_atomic64,
    pkt_copy_linear,
    pkt_poll_regmem,
    quiet_queue,
    reserve_slot,
    shadow_addr,
    slot_vec,
    st64,
    st64_plain,
    submit,
    write_slot,
)

SIGNALS = ("atomic_pkt", "flag_copy")
CCO_UNAVAILABLE = (
    "xport=cco_put needs MORI's cco host runtime (libmori_cco, a symmetric heap and "
    "libmori_cco_device.bc), which is not installed in this environment; own_pkt "
    "covers the same packets (COPY_LINEAR + ATOMIC) without the dependency"
)


def _lane():
    return fx.Int32(gpu.thread_id("x")) & fx.Int32(63)


def _handle(xh, peer, q, q_per_peer):
    return fx.Int64(xh) + (
        fx.Int64(peer) * fx.Int64(q_per_peer) + fx.Int64(q)
    ) * fx.Int64(HANDLE_BYTES)


def _masked_copy(src, dst, nbytes):
    """COPY_LINEAR dwords, all NOP (zero) when ``nbytes == 0``."""
    live = fx.Int64(nbytes) > fx.Int64(0)
    zero = _i32(0)
    return [live.select(d, zero) for d in pkt_copy_linear(src, dst, nbytes)]


@flyc.jit
def _put_one(h, src, dst, nbytes, flag_dst, flag_val, signal, mp, budget, wb):
    qu = Queue(h)
    if fx.const_expr(wb):
        # Source bytes written by this wave and its XCD reach memory before the
        # engine reads them.
        fence_release_sys()
    base, ok = reserve_slot(qu, budget, mp)
    if ok != fx.Int32(0):
        dws = _masked_copy(src, dst, nbytes)
        if fx.const_expr(signal == "atomic_pkt"):
            dws = dws + pkt_atomic64(flag_dst, flag_val, ATOMIC_SWAP64)
        else:
            stage = shadow_addr(qu, base)
            st64_plain(stage, fx.Int64(flag_val))
            dws = dws + pkt_copy_linear(stage, flag_dst, 8)
        write_slot(qu, base, slot_vec(dws))
        commit_slot(qu, base, budget, mp)
    return ok


def put_own_pkt_lane(
    xh,
    peer,
    src,
    dst,
    nbytes,
    flag_dst,
    flag_val,
    *,
    signal="atomic_pkt",
    q=0,
    q_per_peer=1,
    mp=True,
    budget=DEFAULT_BUDGET,
    wb=True,
):
    """``put_own_pkt`` executed by every active lane (one queue per lane)."""
    if signal not in SIGNALS:
        raise ValueError(f"signal={signal!r} not in {SIGNALS}")
    h = _handle(xh, peer, q, q_per_peer)
    return _put_one(
        h,
        fx.Int64(src),
        fx.Int64(dst),
        fx.Int64(nbytes),
        fx.Int64(flag_dst),
        fx.Int64(flag_val),
        signal,
        mp,
        budget,
        wb,
    )


@flyc.jit
def _lane0_put(
    xh,
    peer,
    src,
    dst,
    nbytes,
    flag_dst,
    flag_val,
    signal,
    q,
    q_per_peer,
    mp,
    budget,
    wb,
):
    if _lane() == fx.Int32(0):
        put_own_pkt_lane(
            xh,
            peer,
            src,
            dst,
            nbytes,
            flag_dst,
            flag_val,
            signal=signal,
            q=q,
            q_per_peer=q_per_peer,
            mp=mp,
            budget=budget,
            wb=wb,
        )


def put_own_pkt(
    xh,
    peer,
    src,
    dst,
    nbytes,
    flag_dst,
    flag_val,
    *,
    signal="atomic_pkt",
    q=0,
    q_per_peer=1,
    mp=True,
    budget=DEFAULT_BUDGET,
    wb=True,
):
    """Contract put (plan 9.5) for ``xport=own_pkt``; lane 0 acts. ``wb=False``
    skips the issuing wave's L2 write-back when the producers already released
    the source at system scope."""
    _lane0_put(
        fx.Int64(xh),
        fx.Int32(peer),
        fx.Int64(src),
        fx.Int64(dst),
        fx.Int64(nbytes),
        fx.Int64(flag_dst),
        fx.Int64(flag_val),
        signal,
        q,
        q_per_peer,
        mp,
        budget,
        wb,
    )


@flyc.jit
def _post_wait_one(h, addr, value, mask, func, interval, retry, mp, budget):
    qu = Queue(h)
    return submit(
        qu,
        slot_vec(pkt_poll_regmem(addr, value, mask, func, interval, retry)),
        budget,
        mp,
    )


def post_wait_own_pkt_lane(
    xh,
    peer,
    addr,
    value,
    *,
    mask=0xFFFFFFFF,
    func=POLL_EQ,
    interval=10,
    retry=0xFFF,
    q=0,
    q_per_peer=1,
    mp=True,
    budget=DEFAULT_BUDGET,
):
    """Pre-post a ``POLL_REGMEM`` on queue ``(peer, q)`` (``prepost``): the
    engine holds every later packet of that queue until
    ``(*addr & mask) func value`` on the 32-bit word ``addr``. ``retry=0xFFF``
    polls forever, so a word that never arrives parks the queue; a finite
    ``retry`` lets the engine move on after ``retry`` polls of ``interval``."""
    return _post_wait_one(
        _handle(xh, peer, q, q_per_peer),
        fx.Int64(addr),
        fx.Int32(value),
        mask,
        func,
        interval,
        retry,
        mp,
        budget,
    )


@flyc.jit
def _quiet_rows(xh, rows, mp, budget):
    lane = _lane()
    if lane < fx.Int32(rows):
        h = fx.Int64(xh) + fx.Int64(lane) * fx.Int64(HANDLE_BYTES)
        if ld64(field(h, H_VALID)) != fx.Int64(0):
            quiet_queue(h, budget, mp)


def quiet_own_pkt(xh, rows=16, *, mp=True, budget=DEFAULT_BUDGET):
    """Local completion of all own_pkt puts issued so far (lane r: row r)."""
    _quiet_rows(fx.Int64(xh), rows, mp, budget)


# --- host_gated --------------------------------------------------------------


_GATES_PER_PEER = 8


def put_host_gated_lane(xh, peer, *args, k=0, **kwargs):
    """Release gate ``k`` of ``peer`` from every active lane (one peer per lane)."""
    del args, kwargs
    gate = fx.Int64(xh) + (
        fx.Int64(peer) * fx.Int64(_GATES_PER_PEER) + fx.Int64(k)
    ) * fx.Int64(8)
    # Source writes reach memory before the engine copies them.
    fence_release_sys()
    st64(ld64(gate), fx.Int64(0), "one-as", fx.AtomicOrdering.Release)


@flyc.jit
def _lane0_release(xh, peer, k):
    if _lane() == fx.Int32(0):
        put_host_gated_lane(xh, peer, k=k)


def put_host_gated(
    xh, peer, src=None, dst=None, nbytes=None, flag_dst=None, flag_val=None, *, k=0
):
    """``xport=host_gated``: release the pre-armed copies of ``peer`` for gate
    ``k`` (lane 0). ``xh`` is ``HostGated.gates`` (int64 ``[world, 8]``
    signal-value addresses). The host armed ``src``/``dst``/``nbytes`` and the
    flag write (``flag_val``) for this call; the device arguments are unused."""
    del src, dst, nbytes, flag_dst, flag_val
    _lane0_release(fx.Int64(xh), fx.Int64(peer), fx.Int64(k))


def quiet_host_gated(xh, *args, **kwargs):
    """Host-gated completion is observed by the host (``HostGated.arm`` waits
    for the previous call's copies); nothing to do on the device."""
    del xh, args, kwargs


def put_cco(*args, **kwargs):
    raise NotImplementedError(CCO_UNAVAILABLE)


def quiet_cco(*args, **kwargs):
    raise NotImplementedError(CCO_UNAVAILABLE)


# --- host side -----------------------------------------------------------------


def init_handles(
    kind,
    rank,
    world,
    device,
    peer_devices=None,
    *,
    q_per_peer=1,
    second_engine="same",
    loopback=False,
    **kwargs,
):
    """Create the transport for ``kind`` and return it; ``.handles_ptr`` is ``xh``.

    ``own_pkt``: ``SdmaQueues`` (one queue per peer and q). ``host_gated``:
    ``tp_sdma.host_gated.HostGated``. ``cco_put`` raises."""
    if peer_devices is None:
        peer_devices = list(range(world))
    if kind == "own_pkt":
        from aiter.ops.flydsl.tp_sdma.sdma_queues import SdmaQueues

        return SdmaQueues(
            rank,
            world,
            device,
            peer_devices,
            q_per_peer=q_per_peer,
            second_engine=second_engine,
            loopback=loopback,
            **kwargs,
        )
    if kind == "host_gated":
        from aiter.ops.flydsl.tp_sdma.host_gated import HostGated

        return HostGated(rank, world, device, peer_devices, **kwargs)
    if kind == "cco_put":
        raise NotImplementedError(CCO_UNAVAILABLE)
    raise ValueError(f"init_handles: unknown SDMA transport {kind!r}")
