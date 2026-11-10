# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx9 (gfx942/gfx950) SDMA packets written and submitted from a GPU lane.

Trace-time FlyDSL helpers for ``xport=own_pkt`` (plan section 2.3). The host
creates the queues and the handle table (``tp_sdma/sdma_queues.py``, field
indices ``H_*``); everything here runs on the device, in the calling lane.

Ring discipline:

- **64 B slots.** Every submission is one 64 B slot: up to 16 packet dwords,
  the rest NOP (dword 0). A slot never straddles the ring end, so there is no
  wrap padding, and a slot is written with four ``dwordx4`` stores.
- **Reserve.** ``H_RESERVE`` is a monotonic byte counter. Multi-producer (the
  default) reserves with an agent-scope 64-bit CAS; single-producer
  (``mp=False``) loads and stores it, for callers that own the queue.
  Space is checked against ``H_RPTR_CACHE`` and the engine's read pointer
  (host memory) is read only when the cached value says the ring is full.
- **In-order commit.** A producer waits until ``H_COMMIT`` equals its slot
  base, drains its stores (``s_waitcnt vmcnt(0)`` plus a system-scope release,
  which also writes back this XCD's L2 for the engine's source reads), writes
  the 64-bit write-pointer shadow, rings the 64-bit doorbell with a
  system-scope store, and then publishes ``H_COMMIT``. A doorbell proves
  submission, not delivery.
- **Bounded waits.** Every spin has a budget in ``s_memrealtime`` ticks
  (100 MHz) and on expiry ORs a code into the sticky error word and gives up:
  ``ERR_RING_FULL`` (the slot is not written), ``ERR_COMMIT`` (the doorbell is
  rung out of order, so later slots may run before this one), ``ERR_QUIET``,
  ``ERR_FLAG``.

Route: native FlyDSL. Everything needed has a FlyDSL op: ``inttoptr`` +
``generic_store``/``generic_load`` with ``syncscope`` (``one-as`` = system,
``agent``), 64-bit ``atomic_cas``, vector stores, ``s_memrealtime`` /
``s_memtime`` via ``llvm.call_intrinsic``. No inline asm or bitcode.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.tp_sdma.sdma_queues import (
    H_COMMIT,
    H_DOORBELL,
    H_ERR,
    H_QUIET_ADDR,
    H_QUIET_SEQ,
    H_RESERVE,
    H_RING,
    H_RING_BYTES,
    H_RPTR,
    H_RPTR_CACHE,
    H_SHADOW,
    H_WPTR,
    HANDLE_WORDS,
)

SLOT = 64
SLOT_DW = SLOT // 4
HANDLE_BYTES = HANDLE_WORDS * 8

OP_NOP = 0
OP_COPY = 1
OP_WRITE = 2
OP_FENCE = 5
OP_POLL_REGMEM = 8
OP_ATOMIC = 10
# SDMA ATOMIC operation field = TC atomic opcode.
ATOMIC_SWAP64 = 0x27  # TC_OP_ATOMIC_SWAP_RTN_64
ATOMIC_ADD64 = 0x2F  # TC_OP_ATOMIC_ADD_RTN_64
# POLL_REGMEM compare functions.
POLL_ALWAYS, POLL_LT, POLL_LE, POLL_EQ, POLL_NE, POLL_GE, POLL_GT = range(7)

MAX_COPY_BYTES = (1 << 30) - 1  # 30-bit count on SDMA 4.4 (gfx942, gfx950)

ERR_RING_FULL = 1
ERR_COMMIT = 2
ERR_QUIET = 4
ERR_FLAG = 8

# 2 s at 100 MHz.
DEFAULT_BUDGET = 200_000_000

SYS = "one-as"
AGENT = "agent"
MONO = fx.AtomicOrdering.Monotonic


# --- scalar memory helpers --------------------------------------------------


def _ptr(addr, dtype=fx.Int32, align=4):
    return fx.inttoptr(
        fx.PointerType.get(dtype.ir_type, fx.AddressSpace.Global, align), fx.Int64(addr)
    )


def ld64(addr, scope=AGENT):
    return fx.Int64(
        fx.generic_load(
            _ptr(addr, fx.Int64, 8), memory_order=MONO, syncscope=scope, volatile=True
        )
    )


def ld32(addr, scope=SYS):
    return fx.Int32(
        fx.generic_load(_ptr(addr), memory_order=MONO, syncscope=scope, volatile=True)
    )


def ld64_acquire_sys(addr):
    return fx.Int64(
        fx.generic_load(
            _ptr(addr, fx.Int64, 8),
            memory_order=fx.AtomicOrdering.Acquire,
            syncscope=SYS,
            volatile=True,
        )
    )


def st64(addr, v, scope=AGENT, order=MONO):
    fx.generic_store(
        _ptr(addr, fx.Int64, 8), fx.Int64(v), memory_order=order, syncscope=scope
    )


def st64_plain(addr, v):
    fx.generic_store(_ptr(addr, fx.Int64, 8), fx.Int64(v))


def err_or(err_ptr, code):
    fx.atomic_or(_ptr(err_ptr), fx.Int32(code), syncscope=SYS)


def now():
    """``s_memrealtime``: 100 MHz wall clock."""
    return fx.Int64(
        _llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], [])
    )


def memtime():
    """``s_memtime``: shader clock cycles."""
    return fx.Int64(_llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memtime", [], [], []))


def fence_release_sys():
    fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope=SYS)


def fence_acquire_sys():
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope=SYS)


def lo32(v):
    return fx.Int32(fx.Int64(v) & fx.Int64(0xFFFFFFFF))


def hi32(v):
    return fx.Int32(fx.Int64(v) >> fx.Int64(32))


def row(xh, idx):
    """Address of handle row ``idx`` (int) of table ``xh``."""
    return fx.Int64(xh) + fx.Int64(idx) * fx.Int64(HANDLE_BYTES)


def field(h, f):
    return fx.Int64(h) + fx.Int64(8 * f)


# --- packet builders (lists of dwords) -------------------------------------


def _i32(v):
    if isinstance(v, int):
        return fx.Int32(v - (1 << 32) if v >= 1 << 31 else v)
    return fx.Int32(v)


def pkt_copy_linear(src, dst, nbytes):
    """COPY_LINEAR, 7 dwords. ``nbytes`` in [1, MAX_COPY_BYTES]."""
    return [
        _i32(OP_COPY),
        fx.Int32(fx.Int64(nbytes) - fx.Int64(1)),
        _i32(0),
        lo32(src),
        hi32(src),
        lo32(dst),
        hi32(dst),
    ]


def pkt_atomic64(addr, value, op=ATOMIC_SWAP64):
    """ATOMIC on a 64-bit word, 8 dwords (``op`` is a TC atomic opcode)."""
    return [
        _i32(OP_ATOMIC | (op << 25)),
        lo32(addr),
        hi32(addr),
        lo32(value),
        hi32(value),
        _i32(0),
        _i32(0),
        _i32(0),
    ]


def pkt_fence(addr, value32):
    """FENCE: write a 32-bit value once the packets before it are done, 4 dwords."""
    return [_i32(OP_FENCE), lo32(addr), hi32(addr), _i32(value32)]


def pkt_write(addr, values):
    """WRITE_LINEAR (untiled) of inline dwords, 4 + len(values) dwords."""
    return [_i32(OP_WRITE), lo32(addr), hi32(addr), _i32(len(values) - 1)] + [
        _i32(v) for v in values
    ]


def pkt_poll_regmem(
    addr, value, mask=0xFFFFFFFF, func=POLL_EQ, interval=10, retry=0xFFF
):
    """POLL_REGMEM on memory: the engine stalls this queue until
    ``(*addr & mask) func value`` (``retry=0xFFF`` polls forever), 6 dwords."""
    return [
        _i32(OP_POLL_REGMEM | (func << 28) | (1 << 31)),
        lo32(addr),
        hi32(addr),
        _i32(value),
        _i32(mask),
        _i32((interval & 0xFFFF) | ((retry & 0xFFF) << 16)),
    ]


# --- reserve / write / commit ------------------------------------------------


class Queue:
    """Fields of one handle row, loaded together at the start of a submission
    (independent volatile loads, so their latencies overlap)."""

    def __init__(self, h):
        self.h = fx.Int64(h)
        self.ring_bytes = ld64(field(h, H_RING_BYTES))
        self.reserve = ld64(field(h, H_RESERVE))
        self.rcache = ld64(field(h, H_RPTR_CACHE))
        self.ring = ld64(field(h, H_RING))
        self.wptr = ld64(field(h, H_WPTR))
        self.doorbell = ld64(field(h, H_DOORBELL))
        self.shadow = ld64(field(h, H_SHADOW))
        self.err = ld64(field(h, H_ERR))

    def offset(self, base):
        return fx.Int64(base) & (self.ring_bytes - fx.Int64(1))


@flyc.jit
def _reserve(h, ring_bytes, cur, rcache, budget, err_ptr, mp=True):
    t0 = now()
    ok = fx.Int32(0)
    done = fx.Int32(0)
    while done == fx.Int32(0):
        new = cur + fx.Int64(SLOT)
        if new - rcache > ring_bytes:
            rcache = ld64(field(h, H_RPTR), SYS)
            st64(field(h, H_RPTR_CACHE), rcache)
        if new - rcache <= ring_bytes:
            if fx.const_expr(mp):
                old, hit = fx.atomic_cas(
                    _ptr(field(h, H_RESERVE), fx.Int64, 8), cur, new, syncscope=AGENT
                )
                if hit:
                    ok = fx.Int32(1)
                    done = fx.Int32(1)
                else:
                    cur = fx.Int64(old)
            else:
                st64(field(h, H_RESERVE), new)
                ok = fx.Int32(1)
                done = fx.Int32(1)
        else:
            rocdl.s_sleep(1)
        if (done == fx.Int32(0)) & (now() - t0 > fx.Int64(budget)):
            err_or(err_ptr, ERR_RING_FULL)
            done = fx.Int32(1)
    return cur, ok


def reserve_slot(qu, budget, mp=True):
    """Reserve one 64 B slot on ``qu`` (a ``Queue``) in the calling lane.
    Returns ``(base, ok)``: ``base`` is the slot's monotonic byte offset."""
    return _reserve(qu.h, qu.ring_bytes, qu.reserve, qu.rcache, budget, qu.err, mp)


def slot_vec(dwords):
    """Pack <= 16 packet dwords, NOP-padded, into one slot vector."""
    assert len(dwords) <= SLOT_DW, len(dwords)
    dw = list(dwords) + [_i32(0)] * (SLOT_DW - len(dwords))
    return fx.Vector.from_elements(dw, dtype=fx.Int32)


def write_slot(qu, base, vec):
    """Write the 16-dword slot vector ``vec`` at slot ``base`` (four dwordx4 stores)."""
    addr = qu.ring + qu.offset(base)
    v = fx.Vector(vec)
    for k in range(4):
        part = v.shuffle(v, [4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 3])
        fx.generic_store(_ptr(addr + fx.Int64(16 * k), fx.Int32, 16), part)


def shadow_addr(qu, base):
    return qu.shadow + qu.offset(base)


@flyc.jit
def _commit(h, base, wptr, doorbell, budget, err_ptr, mp=True):
    new = fx.Int64(base) + fx.Int64(SLOT)
    if fx.const_expr(mp):
        cur = ld64(field(h, H_COMMIT))
        if cur != fx.Int64(base):
            t0 = now()
            while cur != fx.Int64(base):
                rocdl.s_sleep(1)
                cur = ld64(field(h, H_COMMIT))
                if now() - t0 > fx.Int64(budget):
                    err_or(err_ptr, ERR_COMMIT)
                    cur = fx.Int64(base)
    # The ring is uncached: draining the stores makes the slot visible to the engine.
    rocdl.s_waitcnt(0)
    st64(wptr, new, SYS)
    st64(doorbell, new, SYS)
    st64(field(h, H_COMMIT), new, AGENT, fx.AtomicOrdering.Release)


def commit_slot(qu, base, budget, mp=True):
    """In-order commit of the slot at ``base``: drain, wptr, doorbell, H_COMMIT."""
    _commit(qu.h, base, qu.wptr, qu.doorbell, budget, qu.err, mp)


def submit(qu, vec, budget, mp=True):
    """Reserve, write and commit one slot (``slot_vec``) on ``qu``. Returns ok."""
    return _submit(
        qu.h,
        qu.ring_bytes,
        qu.reserve,
        qu.rcache,
        qu.ring,
        qu.wptr,
        qu.doorbell,
        qu.err,
        vec,
        budget,
        mp,
    )


@flyc.jit
def _submit(
    h, ring_bytes, reserve, rcache, ring, wptr, doorbell, err, vec, budget, mp=True
):
    base, ok = _reserve(h, ring_bytes, reserve, rcache, budget, err, mp)
    if ok != fx.Int32(0):
        addr = ring + (base & (ring_bytes - fx.Int64(1)))
        v = fx.Vector(vec)
        for k in range_constexpr(4):
            part = v.shuffle(v, [4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 3])
            fx.generic_store(_ptr(addr + fx.Int64(16 * k), fx.Int32, 16), part)
        _commit(h, base, wptr, doorbell, budget, err, mp)
    return ok


@flyc.jit
def wait_ge64(addr, target, budget, err_ptr, code=ERR_FLAG):
    """Poll a 64-bit word (system scope) until ``word - target >= 0`` (wrap-safe),
    or record ``code`` after ``budget`` ticks. Returns 1 on success."""
    t0 = now()
    cur = ld64(addr, SYS)
    ok = fx.Int32(1)
    while (cur - fx.Int64(target)) < fx.Int64(0):
        rocdl.s_sleep(1)
        cur = ld64(addr, SYS)
        if now() - t0 > fx.Int64(budget):
            err_or(err_ptr, code)
            ok = fx.Int32(0)
            cur = fx.Int64(target)
    fence_acquire_sys()
    return ok


@flyc.jit
def _quiet_wait(qaddr, seq, budget, err_ptr):
    # The FENCE writes 32 bits: compare the low word, wrap-safe.
    t0 = now()
    cur = ld32(qaddr)
    ok = fx.Int32(1)
    while (cur - seq) < fx.Int32(0):
        rocdl.s_sleep(1)
        cur = ld32(qaddr)
        if now() - t0 > fx.Int64(budget):
            err_or(err_ptr, ERR_QUIET)
            ok = fx.Int32(0)
            cur = seq
    return ok


def quiet_queue(h, budget, mp=True):
    """Local completion of every packet submitted to queue ``h`` before this
    call: a FENCE writes the next quiet sequence number to this queue's quiet
    word, then the lane polls it. Call only for live rows (``H_VALID``)."""
    qu = Queue(h)
    qaddr = ld64(field(h, H_QUIET_ADDR))
    seq = fx.Int64(
        fx.atomic_add(
            _ptr(field(h, H_QUIET_SEQ), fx.Int64, 8), fx.Int64(1), syncscope=AGENT
        )
    ) + fx.Int64(1)
    seq32 = lo32(seq)
    submit(qu, slot_vec(pkt_fence(qaddr, seq32)), budget, mp)
    return _quiet_wait(qaddr, seq32, budget, qu.err)
