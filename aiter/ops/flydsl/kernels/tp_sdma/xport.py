# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Transport device API of the TP combine (plan section 9.5).

Trace-time FlyDSL helpers that dispatch on the ``xport`` knob:

``put(kind, xh, peer, src, dst, nbytes, flag_dst, flag_val, **kw)``
    Called by all lanes of exactly one wave. Once the peer observes
    ``*flag_dst == flag_val`` with a system-scope acquire, all ``nbytes`` at
    ``dst`` are visible. ``src``, ``dst`` and ``flag_dst`` are i64 addresses
    valid for the transport (IPC-mapped peer addresses for ``dst`` and
    ``flag_dst``). ``nbytes`` (i32, a multiple of 16) may be 0, in which case
    only the flag is published. ``**kw`` is forwarded to the SDMA kinds.
``wait_flag(addr, expect, budget, err_ptr, code=ERR_FLAG)``
    The calling lane polls ``addr`` with system-scope loads until it reaches
    ``expect`` (serial-number compare, wrap-safe), then does a system-scope
    acquire. After ``budget`` ticks of ``s_memrealtime`` (100 MHz) it ORs
    ``code`` into ``*err_ptr`` (sticky) and continues.
``quiet(kind, xh)``
    Local completion of every put this rank issued.
``put_lanes(kind, ...)``
    SDMA kinds: every active lane issues its own put (one lane per peer).

Kinds:

- ``cu_push``: the wave copies with 16 B loads and nontemporal 16 B stores to
  the peer address, drains (``s_waitcnt vmcnt(0)``), does a system-scope
  release fence and lane 0 stores the flag with a system-scope store.
- ``cu_direct``: the payload is already at ``dst`` (the combine stored it
  there from the producing waves, QuickReduce style); ``put`` only publishes
  the flag. Callers make every producing wave drain before the put.
- ``own_pkt``, ``cco_put``, ``host_gated``: SDMA, implemented by
  ``xport_sdma.put_<kind>`` / ``quiet_<kind>`` (imported lazily).
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from .. import buffer_ops

KINDS = ("own_pkt", "cco_put", "host_gated", "cu_push", "cu_direct")
SDMA_KINDS = ("own_pkt", "cco_put", "host_gated")
CU_KINDS = ("cu_push", "cu_direct")
_SDMA_FN = {"own_pkt": "own_pkt", "cco_put": "cco", "host_gated": "host_gated"}
WAVE = 64
ERR_FLAG = 1
# 2 s at the 100 MHz s_memrealtime clock.
DEFAULT_BUDGET = 200_000_000
AUX_NT = 2
CU_PUSH_UNROLL = 8
# Gates per peer of xport=host_gated (tp_sdma/host_gated.GATES_PER_PEER).
HOST_GATED_GATES = 8

MONO = fx.AtomicOrdering.Monotonic
ACQ = fx.AtomicOrdering.Acquire
REL = fx.AtomicOrdering.Release
ACQ_REL = fx.AtomicOrdering.AcqRel


def direct_store(kind: str) -> bool:
    """Whether the combine stores payload straight into peer inboxes."""
    return kind == "cu_direct"


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def gptr(addr):
    return fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), fx.Int64(addr)
    )


def uni(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, _raw(fx.Int32(v))))


def uni64(v):
    v = fx.Int64(v)
    lo = uni(fx.Int32(v & fx.Int64(0xFFFFFFFF)))
    hi = uni(fx.Int32(v >> fx.Int64(32)))
    return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


def rsrc(addr, nbytes=None):
    """Buffer descriptor over a uniform i64 address."""
    if nbytes is None:
        return buffer_ops.create_buffer_resource_from_addr(_raw(uni64(addr)))
    return buffer_ops.create_buffer_resource_from_addr(
        _raw(uni64(addr)), num_records_bytes=_raw(fx.Int64(nbytes))
    )


def now():
    return fx.Int64(
        _llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], [])
    )


def before(cur, target):
    """``cur`` has not reached ``target`` (serial-number order, wrap-safe)."""
    return (fx.Int32(cur) - fx.Int32(target)) < fx.Int32(0)


def ld_sys(addr):
    return fx.Int32(
        fx.generic_load(
            gptr(addr), dtype=fx.Int32, memory_order=MONO, syncscope=None, volatile=True
        )
    )


def ld_agent(addr):
    return fx.Int32(
        fx.generic_load(
            gptr(addr),
            dtype=fx.Int32,
            memory_order=MONO,
            syncscope="agent",
            volatile=True,
        )
    )


def st_sys(addr, v):
    fx.generic_store(gptr(addr), fx.Int32(v), memory_order=MONO, syncscope=None)


def or_sys(addr, v):
    fx.atomic_or(gptr(addr), fx.Int32(v), syncscope=None)


def fence_acq_sys():
    fx.memory_fence(syncscope=None, ordering=ACQ)


def fence_rel_sys():
    fx.memory_fence(syncscope=None, ordering=REL)


def fence_acq_agent():
    fx.memory_fence(syncscope="agent", ordering=ACQ)


def _lane():
    return fx.Int32(gpu.thread_id("x")) & fx.Int32(WAVE - 1)


@flyc.jit
def publish_flag(flag_dst, flag_val):
    """Drain this wave's stores, release at system scope, lane 0 stores the flag."""
    rocdl.s_waitcnt(vmcnt=0)
    fence_rel_sys()
    if _lane() == fx.Int32(0):
        st_sys(flag_dst, flag_val)


@flyc.jit
def put_cu_push(src, dst, nbytes, flag_dst, flag_val):
    lane16 = _lane() * fx.Int32(16)
    src_rs = rsrc(src, fx.Int64(nbytes))
    dst_rs = rsrc(dst, fx.Int64(nbytes))
    step = WAVE * 16 * CU_PUSH_UNROLL
    v4 = T.vec(4, T.i32)
    aux_nt = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), AUX_NT)
    for base in range(fx.Int32(0), fx.Int32(nbytes), fx.Int32(step)):
        vals = []
        for u in range_constexpr(CU_PUSH_UNROLL):
            vals.append(
                rocdl.raw_ptr_buffer_load(
                    v4, src_rs, _raw(lane16 + fx.Int32(u * WAVE * 16)), _raw(base)
                )
            )
        for u in range_constexpr(CU_PUSH_UNROLL):
            # Out-of-range lanes of the tail are dropped by the descriptor size.
            rocdl.raw_ptr_buffer_store(
                vals[u],
                dst_rs,
                _raw(lane16 + fx.Int32(u * WAVE * 16)),
                _raw(base),
                aux=aux_nt,
            )
    publish_flag(flag_dst, flag_val)


def _sdma(kind: str, what: str):
    try:
        from . import xport_sdma
    except ImportError as exc:
        raise RuntimeError(
            f"xport={kind!r} needs kernels/tp_sdma/xport_sdma.py, which is not "
            f"importable yet ({exc}); use xport='cu_push' or 'cu_direct'"
        ) from exc
    name = f"{what}_{_SDMA_FN[kind]}"
    fn = getattr(xport_sdma, name, None)
    if fn is None:
        raise RuntimeError(
            f"xport={kind!r} needs xport_sdma.{name}, which does not exist yet; "
            "use xport='cu_push' or 'cu_direct'"
        )
    return fn


def put(kind, xh, peer, src, dst, nbytes, flag_dst, flag_val, **kw):
    """One put; see the module docstring. ``kind`` is a trace-time string."""
    if kind == "cu_push":
        put_cu_push(src, dst, nbytes, flag_dst, flag_val)
    elif kind == "cu_direct":
        publish_flag(flag_dst, flag_val)
    elif kind in SDMA_KINDS:
        # SDMA engines read HBM, not this XCD's L2. ``release=False``: the
        # caller's sources are uncached (or already released at system scope).
        if kw.pop("release", True):
            fence_rel_sys()
        _sdma(kind, "put")(xh, peer, src, dst, nbytes, flag_dst, flag_val, **kw)
    else:
        raise ValueError(f"xport kind must be one of {KINDS}, got {kind!r}")


def put_lanes(kind, xh, peer, src, dst, nbytes, flag_dst, flag_val, **kw):
    """One put per calling lane with its own (per-lane) arguments, one lane per
    queue; the caller branches so only the issuing lanes are active. SDMA kinds
    only: the lanes' packets are written and committed in parallel, so W - 1
    puts cost about one put's issue time."""
    if kind == "own_pkt":
        if kw.pop("release", True):
            fence_rel_sys()
        from . import xport_sdma

        xport_sdma.put_own_pkt_lane(
            xh, peer, src, dst, nbytes, flag_dst, flag_val, **kw
        )
    elif kind == "host_gated":
        from . import xport_sdma

        xport_sdma.put_host_gated_lane(xh, peer, k=kw.get("k", 0))
    else:
        raise ValueError(
            f"put_lanes needs an SDMA kind with per-lane puts, got {kind!r}"
        )


def quiet(kind, xh):
    if kind in CU_KINDS:
        rocdl.s_waitcnt(vmcnt=0)
    elif kind in SDMA_KINDS:
        _sdma(kind, "quiet")(xh)
    else:
        raise ValueError(f"xport kind must be one of {KINDS}, got {kind!r}")


@flyc.jit
def wait_flag(addr, expect, budget, err_ptr, code=ERR_FLAG):
    cur = ld_sys(addr)
    t0 = now()
    while before(cur, expect) & ((now() - t0) < fx.Int64(budget)):
        rocdl.s_sleep(1)
        cur = ld_sys(addr)
    if before(cur, expect):
        or_sys(err_ptr, code)
    fence_acq_sys()


@flyc.jit
def wait_counter(addr, target, budget, err_ptr, code):
    """Agent-scope acquire spin until ``*addr >= target`` (local counters)."""
    cur = ld_agent(addr)
    t0 = now()
    while (cur < fx.Int32(target)) & ((now() - t0) < fx.Int64(budget)):
        rocdl.s_sleep(1)
        cur = ld_agent(addr)
    if cur < fx.Int32(target):
        or_sys(err_ptr, code)
    fence_acq_agent()
