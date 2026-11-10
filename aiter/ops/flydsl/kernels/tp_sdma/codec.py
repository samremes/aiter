# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Wire codec of the TP combine: INT4 group-16 blocks, or raw bf16.

A block is 2048 flat elements handled by 256 threads, 8 consecutive elements
per thread (thread ``t`` owns elements ``8t .. 8t+7``).

``wire="int4"`` block, ``INT4_BLOCK_BYTES = 1168`` (73 x 16 B):

- ``[0, 1024)``: one i32 per thread; element ``j`` of the thread is the nibble
  at bits ``4j``, holding ``q + 8`` with ``q`` in ``[-8, 7]``.
- ``[1024, 1152)``: one byte per 16-element group (threads ``2g, 2g+1``):
  sign, a 4-bit exponent and a 3-bit mantissa of the group's signed extremum,
  relative to the wave exponent below. The extremum maps to ``-8`` exactly as
  in QuickReduce's signed-E4M3 codec.
- ``[1152, 1168)``: one i32 per wave (512 elements): the biased fp32 exponent
  ``Ew`` of the wave's max ``|x|`` (clamped to >= 19). The group exponent
  spans the 16 binades below it, so the codec has the precision of a
  fixed-bias E4M3 scale without its range limit (no divisor needed).

Everything is written in dwords; ``stage_int4`` + ``flush_int4`` assemble a
block in LDS and write it with 16 B stores (73 lanes), which keeps remote
(XGMI) writes in whole sectors.

Group scale decode (``d`` is the step, sign opposite to the extremum)::

    |d| = (1 + m/8) * 2**(e + Ew - 145)          # fp32 bits ((e + Ew - 18) << 23 | m << 20)
    x_j = (nibble_j - 8) * d

``wire="bf16"``: 4096 B, thread ``t`` stores its 8 values as bf16 at ``16t``.

All math is fp32. Every function here is a trace-time helper over one
thread's 8 values; the caller owns the addressing (``soff`` is the uniform
byte offset of the block in the buffer descriptor ``rs``; ``tb`` the thread
index inside the block, which may differ from ``tid`` in the epilogue).
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.expr import arith, gpu, range_constexpr, rocdl
from flydsl.expr.typing import ReductionOp, T

WIRES = ("int4", "bf16")
BLOCK_ELEMS = 2048
THREADS = 256
WAVE = 64
VEC = 8
INT4_BLOCK_BYTES = 1168
BF16_BLOCK_BYTES = 4096
NIB_OFF = 0
GSC_OFF = 1024
WEXP_OFF = 1152
EW_MIN = 19
BLOCK_I32 = INT4_BLOCK_BYTES // 4
FLUSH_LANES = INT4_BLOCK_BYTES // 16
# Buffer aux cache bits on gfx94x/gfx950.
AUX_NT = 2


def block_bytes(wire: str) -> int:
    if wire == "int4":
        return INT4_BLOCK_BYTES
    if wire == "bf16":
        return BF16_BLOCK_BYTES
    raise ValueError(f"wire must be one of {WIRES}, got {wire!r}")


def _i32(v):
    return fx.Int32(v)


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _ld(rs, voff, soff, ty, aux=0):
    return rocdl.raw_ptr_buffer_load(ty, rs, _i32(voff), _i32(soff), aux=aux)


def _st(val, rs, voff, soff, aux=0):
    rocdl.raw_ptr_buffer_store(
        _raw(val),
        rs,
        _raw(_i32(voff)),
        _raw(_i32(soff)),
        aux=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), int(aux)),
    )


def _dec_step(gbyte, ew):
    """Signed step of one group from its scale byte and the wave exponent."""
    e = gbyte.shrui(fx.Int32(3)) & fx.Int32(15)
    m = gbyte & fx.Int32(7)
    mag = (((e + ew - fx.Int32(18)) << fx.Int32(23)) | (m << fx.Int32(20))).bitcast(
        fx.Float32
    )
    neg = (gbyte & fx.Int32(0x80)) != fx.Int32(0)
    return neg.select(mag, -mag)


def enc_int4(v):
    """Quantize this thread's 8 fp32 values. Returns ``(word, gword, ew)``:
    ``gword`` is the scale dword of this thread's 8-thread slot (4 group bytes,
    valid in lanes ``8i``).

    Every lane of the wave must call this (wave-wide max) with its own
    values; padding lanes pass zeros.
    """
    mx = v.reduce(ReductionOp.MAX)
    mn = v.reduce(ReductionOp.MIN)
    mx = fx.maxnumf(mx, mx.shuffle_xor(1, WAVE))
    mn = fx.minnumf(mn, mn.shuffle_xor(1, WAVE))
    ext = (abs(mx) >= abs(mn)).select(mx, mn)
    a = abs(ext)
    for off in (2, 4, 8, 16, 32):
        a = fx.maxnumf(a, a.shuffle_xor(off, WAVE))
    ew = a.bitcast(fx.Int32).shrui(fx.Int32(23)) & fx.Int32(255)
    ew = (ew < fx.Int32(EW_MIN)).select(fx.Int32(EW_MIN), ew)
    # |ext| / 2**(Ew - 142): below 2**16 by construction.
    f = abs(ext) * ((fx.Int32(269) - ew) << fx.Int32(23)).bitcast(fx.Float32)
    bits = f.bitcast(fx.Int32)
    e = bits.shrui(fx.Int32(23)) - fx.Int32(127)
    m = ((bits & fx.Int32(0x7FFFFF)) + fx.Int32(1 << 19)).shrui(fx.Int32(20))
    carry = m == fx.Int32(8)
    e = carry.select(e + fx.Int32(1), e)
    m = carry.select(fx.Int32(0), m)
    ovf = e > fx.Int32(15)
    m = ovf.select(fx.Int32(7), m)
    e = ovf.select(fx.Int32(15), e)
    unf = e < fx.Int32(0)
    m = unf.select(fx.Int32(0), m)
    e = unf.select(fx.Int32(0), e)
    sign = (ext < fx.Float32(0.0)).select(fx.Int32(0x80), fx.Int32(0))
    gbyte = sign | (e << fx.Int32(3)) | m
    inv = fx.Float32(1.0) / _dec_step(gbyte, ew)
    q = fx.roundeven(v * fx.full(VEC, inv, fx.Float32))
    q = fx.maxnumf(
        fx.minnumf(q, fx.full(VEC, 7.0, fx.Float32)), fx.full(VEC, -8.0, fx.Float32)
    )
    qi = (q + fx.full(VEC, 8.0, fx.Float32)).to(fx.Int32)
    word = qi[0]
    for j in range_constexpr(1, VEC):
        word = word | (qi[j] << fx.Int32(4 * j))
    return word, _pack_gword(gbyte), ew


def _pack_gword(gbyte):
    """Bytes of lanes 8i, 8i+2, 8i+4, 8i+6 into one dword (valid in lane 8i)."""
    out = gbyte & fx.Int32(0xFF)
    for j in range_constexpr(1, 4):
        nb = fx.Int32(gpu.shuffle_down(gbyte, 2 * j, WAVE)) & fx.Int32(0xFF)
        out = out | (nb << fx.Int32(8 * j))
    return out


def dec_int4(pkt):
    """Decode a ``load_int4`` packet (``gbyte`` is this thread's group byte)."""
    word, gbyte, ew = pkt
    d = _dec_step(gbyte, ew)
    vals = []
    for j in range_constexpr(VEC):
        nib = word.shrui(fx.Int32(4 * j)) & fx.Int32(15)
        vals.append((nib - fx.Int32(8)).to(fx.Float32) * d)
    return fx.Vector.from_elements(vals, fx.Float32)


# Offset that every descriptor of the combine treats as out of range (its
# ``num_records`` is below 2**31 - 16), so a lane's store is dropped without a
# branch. Branch-free stores keep LLVM's waitcnt counting exact across loop
# back edges (a conditional store makes it fall back to ``vmcnt(0)``).
DROP_OFF = 0x7FFFFFF0


def store_int4(pkt, rs, soff, tid, aux=0):
    """Write one thread's share of a block directly (all 256 threads take part)."""
    word, gword, ew = pkt
    _st(word, rs, tid * fx.Int32(4), soff, aux)
    slot = (tid & fx.Int32(7)) == fx.Int32(0)
    goff = slot.select(fx.Int32(GSC_OFF) + (tid >> fx.Int32(1)), fx.Int32(DROP_OFF))
    _st(gword, rs, goff, soff, aux)
    first = (tid & fx.Int32(WAVE - 1)) == fx.Int32(0)
    woff = first.select(fx.Int32(WEXP_OFF) + (tid >> fx.Int32(4)), fx.Int32(DROP_OFF))
    _st(ew, rs, woff, soff, aux)


def stage_int4(pkt, stage_ptr, tid):
    """Assemble the block image in LDS (``BLOCK_I32`` i32 at ``stage_ptr``).

    The caller joins the WG (``gpu.barrier()``) before ``flush_int4``. LDS
    stores do not touch ``vmcnt``, so the branches here are free.
    """
    word, gword, ew = pkt
    fx.ptr_store(word, stage_ptr + tid)
    if_slot = (tid & fx.Int32(7)) == fx.Int32(0)
    gidx = if_slot.select(fx.Int32(GSC_OFF // 4) + (tid >> fx.Int32(3)), fx.Int32(-1))
    _lds_store_if(gword, stage_ptr, gidx)
    first = (tid & fx.Int32(WAVE - 1)) == fx.Int32(0)
    widx = first.select(fx.Int32(WEXP_OFF // 4) + (tid >> fx.Int32(6)), fx.Int32(-1))
    _lds_store_if(ew, stage_ptr, widx)


@flyc.jit
def _lds_store_if(val, ptr, idx):
    if idx >= fx.Int32(0):
        fx.ptr_store(val, ptr + idx)


def flush_int4(stage_ptr, dsts, tid, valid=None):
    """Write the staged block with 16 B stores: lanes ``< FLUSH_LANES`` (73).

    ``dsts``: list of ``(rs, soff, aux)``; each gets the whole block. A false
    uniform ``valid`` drops the stores without a branch.
    """
    live = tid < fx.Int32(FLUSH_LANES)
    if valid is not None:
        live = live & valid
    t = live.select(tid, fx.Int32(0))
    v = fx.ptr_load(
        stage_ptr + t * fx.Int32(4), result_type=fx.Vector.make_type(4, fx.Int32)
    )
    voff = live.select(t * fx.Int32(16), fx.Int32(DROP_OFF))
    for rs, soff, aux in dsts:
        _st(v, rs, voff, soff, aux)


def load_int4(rs, soff, tb, aux=0, vbase=0):
    """Returns ``(word, gbyte, ew)`` of block-thread ``tb`` (decode form)."""
    vb = fx.Int32(vbase)
    word = fx.Int32(_ld(rs, vb + tb * fx.Int32(4), soff, T.i32, aux))
    gb = _ld(rs, vb + fx.Int32(GSC_OFF) + (tb >> fx.Int32(1)), soff, T.i8, aux)
    wvo = vb + fx.Int32(WEXP_OFF) + ((tb >> fx.Int32(6)) << fx.Int32(2))
    ew = fx.Int32(_ld(rs, wvo, soff, T.i32, aux))
    gbyte = fx.Int32(arith.extui(T.i32, gb))
    return word, gbyte, ew


def enc_bf16(v):
    return v.to(fx.BFloat16).bitcast(fx.Int32)


def dec_bf16(pkt):
    return fx.Vector(pkt).bitcast(fx.BFloat16).to(fx.Float32)


def store_bf16(pkt, rs, soff, tid, aux=0, valid=None):
    voff = tid * fx.Int32(16)
    if valid is not None:
        voff = valid.select(voff, fx.Int32(DROP_OFF))
    _st(pkt, rs, voff, soff, aux)


def load_bf16(rs, soff, tb, aux=0, vbase=0):
    voff = fx.Int32(vbase) + tb * fx.Int32(16)
    return fx.Vector(_ld(rs, voff, soff, T.vec(4, T.i32), aux))


def encode(wire, v):
    """Trace-time dispatch on ``wire``: fp32x8 -> packet."""
    return enc_int4(v) if wire == "int4" else enc_bf16(v)


def decode(wire, pkt):
    return dec_int4(pkt) if wire == "int4" else dec_bf16(pkt)


def store(wire, pkt, rs, soff, tid, aux=0):
    if wire == "int4":
        store_int4(pkt, rs, soff, tid, aux)
    else:
        store_bf16(pkt, rs, soff, tid, aux)


def load(wire, rs, soff, tb, aux=0, vbase=0):
    """Load the packet of block-thread ``tb``; ``vbase`` is a per-lane byte offset."""
    if wire == "int4":
        return load_int4(rs, soff, tb, aux, vbase)
    return load_bf16(rs, soff, tb, aux, vbase)
