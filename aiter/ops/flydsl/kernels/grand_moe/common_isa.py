# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Low-level FlyDSL 0.5.3 ISA and memory primitives for Grand MoE (gfx950)."""

from __future__ import annotations

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import math as fmath
from flydsl.expr import rocdl
from flydsl.expr.gpu import barrier as _gpu_barrier
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops

# CDNA4 Cache-Policy (CPol / aux) bits: SC0 = 1, NT = 2, SC1 = 16
AUX_NONE = 0
AUX_SC0 = 1
AUX_NT = 2
AUX_SC1 = 16
AUX_SYS = 17
AUX_SC1_NT = 18
AUX_SYS_NT = 19


def _attr_i32(val: int) -> ir.IntegerAttr:
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), int(val))


def _unwrap(val):
    return val.ir_value() if hasattr(val, "ir_value") else val


def _i32(val) -> fx.Int32:
    raw = val if isinstance(val, ir.Value) else getattr(val, "ir_value", lambda: None)()
    if raw is not None and isinstance(raw.type, ir.IndexType):
        return fx.Int32(fx.index_cast(T.i32, raw))
    return fx.Int32(val)


def _uni_i32(val) -> fx.Int32:
    return fx.Int32(rocdl.readfirstlane(T.i32, _i32(val).ir_value()))


def _uni_i64(val) -> fx.Int64:
    v = fx.Int64(val)
    lo = _uni_i32(fx.Int32(v & fx.Int64(0xFFFFFFFF)))
    hi = _uni_i32(fx.Int32(v >> 32))
    return (fx.Int64(hi) << 32) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


def _gptr(addr_i64: fx.Int64, dtype=fx.Int32, alignment: int = 4):
    ptr_ty = fx.PointerType.get(dtype.ir_type, fx.AddressSpace.Global, alignment)
    return fx.inttoptr(ptr_ty, fx.Int64(addr_i64))


# ---------------------------------------------------------------------------
# Hardware Registers, Timers, Barriers & Non-SLP Scalar FP32
# ---------------------------------------------------------------------------
def hw_xcc_id() -> fx.Int32:
    """Read physical XCD ID via HW_REG_XCC_ID (hwreg(20, 0, 4))."""
    return fx.Int32(
        _llvm.InlineAsmOp(
            T.i32,
            [],
            "s_getreg_b32 $0, hwreg(20, 0, 4)",
            "=s",
            has_side_effects=True,
        ).result
    )


def s_memrealtime() -> fx.Int64:
    """Read 100 MHz real-time device counter (10 ns/tick)."""
    return fx.Int64(
        _llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], [])
    )


def v_fma_f32_scalar(a: fx.Float32, b: fx.Float32, c: fx.Float32) -> fx.Float32:
    """Pure scalar v_fma_f32 blocking LLVM SLP v_pk_fma_f32 in MFMA shadows."""
    return fx.Float32(
        _llvm.inline_asm(
            T.f32,
            [
                fx.Float32(a).ir_value(),
                fx.Float32(b).ir_value(),
                fx.Float32(c).ir_value(),
            ],
            "v_fma_f32 $0, $1, $2, $3",
            "=v,v,v,v",
            has_side_effects=False,
        )
    )


def v_mul_f32_scalar(a: fx.Float32, b: fx.Float32) -> fx.Float32:
    """Pure scalar v_mul_f32 blocking LLVM SLP v_pk_mul_f32 in MFMA shadows."""
    return fx.Float32(
        _llvm.inline_asm(
            T.f32,
            [fx.Float32(a).ir_value(), fx.Float32(b).ir_value()],
            "v_mul_f32 $0, $1, $2",
            "=v,v,v",
            has_side_effects=False,
        )
    )


def v_add_f32_scalar(a: fx.Float32, b: fx.Float32) -> fx.Float32:
    """Pure scalar v_add_f32 blocking LLVM SLP v_pk_add_f32 in MFMA shadows."""
    return fx.Float32(
        _llvm.inline_asm(
            T.f32,
            [fx.Float32(a).ir_value(), fx.Float32(b).ir_value()],
            "v_add_f32 $0, $1, $2",
            "=v,v,v",
            has_side_effects=False,
        )
    )


def opaque_vgpr_i32(val: fx.Int32, *, side_effects: bool = False) -> fx.Int32:
    """Anchor an i32 address in a VGPR to block constant folding across 64 KiB LDS."""
    return fx.Int32(
        _llvm.inline_asm(
            T.i32,
            [fx.Int32(val).ir_value()],
            "",
            "=v,0",
            has_side_effects=side_effects,
        )
    )


def launder_sgpr_i32(val_i32: fx.Int32) -> fx.Int32:
    """Launder a 32-bit SGPR across phase headers to block descriptor hoisting."""
    return _uni_i32(opaque_vgpr_i32(fx.Int32(val_i32), side_effects=True))


def launder_sgpr_i64(val_i64: fx.Int64) -> fx.Int64:
    """Launder a 64-bit SGPR across phase headers to block descriptor hoisting."""
    v = fx.Int64(val_i64)
    lo = launder_sgpr_i32(fx.Int32(v & fx.Int64(0xFFFFFFFF)))
    hi = launder_sgpr_i32(fx.Int32(v >> 32))
    return (fx.Int64(hi) << 32) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


def ctpop_i32(val_i32: fx.Int32) -> fx.Int32:
    """Count set bits in a 32-bit integer (1 VALU cycle via llvm.ctpop.i32)."""
    return fx.Int32(
        _llvm.call_intrinsic(
            T.i32, "llvm.ctpop.i32", [fx.Int32(val_i32).ir_value()], [], []
        )
    )


def wait_vmcnt(n: int) -> None:
    """Emit s_waitcnt vmcnt(n)."""
    rocdl.s_waitcnt(vmcnt=min(int(n), 63))


def wait_lgkmcnt(n: int = 0) -> None:
    """Emit s_waitcnt lgkmcnt(n)."""
    rocdl.s_waitcnt(lgkmcnt=min(int(n), 15))


def wait_vmcnt_barrier(n: int) -> None:
    """Atomic waitcnt(n) + s_barrier so LLVM cannot reorder across them."""
    _llvm.inline_asm(
        None,
        [],
        f"s_waitcnt vmcnt({min(int(n), 63)})\ns_barrier",
        "",
        has_side_effects=True,
    )


def s_barrier() -> None:
    """Workgroup barrier."""
    _gpu_barrier()


def s_setprio(prio: int) -> None:
    """Set wave scheduling priority."""
    rocdl.s_setprio(int(prio))


# ---------------------------------------------------------------------------
# DPP & Permlane Shuffles (Zero ds_bpermute)
# ---------------------------------------------------------------------------
def dpp_row_share_b32(src_i32: fx.Int32, lane_in_row: int) -> fx.Int32:
    """Broadcast lane 16*r + lane_in_row across each 16-lane DPP row r."""
    if not (0 <= lane_in_row < 16):
        raise ValueError(f"lane_in_row must be in [0, 16), got {lane_in_row}")
    dpp_ctrl = 0x150 | int(lane_in_row)
    src_val = fx.Int32(src_i32).ir_value()
    return fx.Int32(rocdl.update_dpp(T.i32, src_val, src_val, dpp_ctrl, 0xF, 0xF, True))


def permlane16_swap_b32(a_i32: fx.Int32, b_i32: fx.Int32) -> tuple[fx.Int32, fx.Int32]:
    """Swap lanes [0..15] <-> [16..31] and [32..47] <-> [48..63]."""
    st = _llvm.StructType.get_literal([T.i32, T.i32])
    r = rocdl.permlane16_swap(
        st, fx.Int32(a_i32).ir_value(), fx.Int32(b_i32).ir_value(), False, False
    )
    return (
        fx.Int32(_llvm.ExtractValueOp(T.i32, r, [0]).res),
        fx.Int32(_llvm.ExtractValueOp(T.i32, r, [1]).res),
    )


def permlane32_swap_b32(a_i32: fx.Int32, b_i32: fx.Int32) -> tuple[fx.Int32, fx.Int32]:
    """Swap lanes [0..31] <-> [32..63]."""
    st = _llvm.StructType.get_literal([T.i32, T.i32])
    r = rocdl.permlane32_swap(
        st, fx.Int32(a_i32).ir_value(), fx.Int32(b_i32).ir_value(), False, False
    )
    return (
        fx.Int32(_llvm.ExtractValueOp(T.i32, r, [0]).res),
        fx.Int32(_llvm.ExtractValueOp(T.i32, r, [1]).res),
    )


def v_max3_abs_f32(a: fx.Float32, b: fx.Float32, c: fx.Float32) -> fx.Float32:
    """3-way absmax in 1 VOP3 instruction: max(|a|, |b|, |c|)."""
    return fx.Float32(
        _llvm.inline_asm(
            T.f32,
            [
                fx.Float32(a).ir_value(),
                fx.Float32(b).ir_value(),
                fx.Float32(c).ir_value(),
            ],
            "v_max3_f32 $0, |$1|, |$2|, |$3|",
            "=v,v,v,v",
            has_side_effects=False,
        )
    )


def v_med3_i32_0_hi(x: fx.Int32, hi: fx.Int32) -> fx.Int32:
    """Clamp signed i32 to [0, hi] in 1 VOP3 instruction (hi in SGPR)."""
    return fx.Int32(
        _llvm.inline_asm(
            T.i32,
            [fx.Int32(x).ir_value(), fx.Int32(hi).ir_value()],
            "v_med3_i32 $0, $1, 0, $2",
            "=v,v,s",
            has_side_effects=False,
        )
    )


def v_med3_f32_0_hi(x: fx.Float32, hi: fx.Float32) -> fx.Float32:
    """Clamp f32 to [0.0, hi] in 1 VOP3 instruction (hi in SGPR)."""
    return fx.Float32(
        _llvm.inline_asm(
            T.f32,
            [fx.Float32(x).ir_value(), fx.Float32(hi).ir_value()],
            "v_med3_f32 $0, $1, 0, $2",
            "=v,v,s",
            has_side_effects=False,
        )
    )


def dpp_amax_2(val_f32: fx.Float32, *, nonneg: bool = False) -> fx.Float32:
    """1-instruction 2-lane pair absmax butterfly using DPP only."""
    v = fx.Float32(val_f32) if nonneg else fx.Float32(fmath.absf(fx.Float32(val_f32)))
    poison = _llvm.PoisonOp(T.i32).res
    vi = v.bitcast(fx.Int32).ir_value()
    peer = fx.Int32(rocdl.update_dpp(T.i32, poison, vi, 0xB1, 0xF, 0xF, True)).bitcast(
        fx.Float32
    )
    return v.maximumf(peer)


def dpp_amax_4(val_f32: fx.Float32, *, nonneg: bool = False) -> fx.Float32:
    """2-instruction 4-lane quad absmax butterfly using DPP only."""
    v = fx.Float32(val_f32) if nonneg else fx.Float32(fmath.absf(fx.Float32(val_f32)))
    poison = _llvm.PoisonOp(T.i32).res
    for ctrl in (0xB1, 0x4E):
        vi = v.bitcast(fx.Int32).ir_value()
        peer = fx.Int32(
            rocdl.update_dpp(T.i32, poison, vi, ctrl, 0xF, 0xF, True)
        ).bitcast(fx.Float32)
        v = v.maximumf(peer)
    return v


def dpp_amax_16(val_f32: fx.Float32) -> fx.Float32:
    """4-instruction 16-lane absmax butterfly using DPP only."""
    v = fx.Float32(fmath.absf(fx.Float32(val_f32)))
    poison = _llvm.PoisonOp(T.i32).res
    for ctrl in (0xB1, 0x4E, 0x141, 0x140):
        vi = v.bitcast(fx.Int32).ir_value()
        peer = fx.Int32(
            rocdl.update_dpp(T.i32, poison, vi, ctrl, 0xF, 0xF, True)
        ).bitcast(fx.Float32)
        v = v.maximumf(peer)
    return v


def dpp_permlane_amax_32(val_f32: fx.Float32, *, span: int = 16) -> fx.Float32:
    """32-lane absmax using 16-lane DPP butterfly + permlane{16,32}_swap."""
    v = dpp_amax_16(val_f32)
    vi = v.bitcast(fx.Int32)
    if span == 16:
        r0, r1 = permlane16_swap_b32(vi, vi)
    elif span == 32:
        r0, r1 = permlane32_swap_b32(vi, vi)
    else:
        raise ValueError(f"span must be 16 or 32, got {span}")
    return r0.bitcast(fx.Float32).maximumf(r1.bitcast(fx.Float32))


def permlane_amax_4groups(val_f32: fx.Float32, *, nonneg: bool = False) -> fx.Float32:
    """4-group absmax across {r16, 16+r16, 32+r16, 48+r16} in 2 permlane swaps."""
    v = fx.Float32(val_f32) if nonneg else fx.Float32(fmath.absf(fx.Float32(val_f32)))
    vi = v.bitcast(fx.Int32)
    r0, r1 = permlane16_swap_b32(vi, vi)
    m16 = r0.bitcast(fx.Float32).maximumf(r1.bitcast(fx.Float32))
    m16_i = m16.bitcast(fx.Int32)
    q0, q1 = permlane32_swap_b32(m16_i, m16_i)
    return q0.bitcast(fx.Float32).maximumf(q1.bitcast(fx.Float32))


# ---------------------------------------------------------------------------
# MX E8M0 Scale & FP4 / FP8 / INT4 Conversion Primitives
# ---------------------------------------------------------------------------
def _e8m0_from_amax_int(
    amax_f32: fx.Float32, add_const: int, sub_exp: int
) -> tuple[fx.Int32, fx.Float32]:
    bits = fx.Float32(amax_f32).bitcast(fx.Int32)
    raw = (bits + fx.Int32(add_const)).shrui(fx.Int32(23)) - fx.Int32(sub_exp)
    e8m0 = v_med3_i32_0_hi(raw, fx.Int32(254))
    scale_f32 = (e8m0 << fx.Int32(23)).bitcast(fx.Float32)
    return e8m0, scale_f32


def e8m0_from_amax_fp4(amax_f32: fx.Float32) -> tuple[fx.Int32, fx.Float32]:
    """RoundUp (RCEIL) E8M0 exponent & float32 scale for MXFP4 (max_norm=6.0)."""
    return _e8m0_from_amax_int(amax_f32, 0x3FFFFF, 2)


def e8m0_from_amax_fp8(amax_f32: fx.Float32) -> tuple[fx.Int32, fx.Float32]:
    """RoundUp (RCEIL) E8M0 exponent & float32 scale for MXFP8 (max_norm=448.0)."""
    return _e8m0_from_amax_int(amax_f32, 0x1FFFFF, 8)


def pack_fp4x8_f32(vals8: list[fx.Float32], scale_f32: fx.Float32) -> fx.Int32:
    """Pack 8 float32 values into one i32 (8x E2M1) scaled by scale_f32."""
    if len(vals8) != 8:
        raise ValueError(f"Expected 8 float32 values, got {len(vals8)}")
    pk = fx.Int32(0).ir_value()
    sc = fx.Float32(scale_f32).ir_value()
    for k in range(4):
        pk = rocdl.cvt_scalef32_pk_fp4_f32(
            T.i32,
            pk,
            fx.Float32(vals8[2 * k]).ir_value(),
            fx.Float32(vals8[2 * k + 1]).ir_value(),
            sc,
            k,
        )
    return fx.Int32(pk)


def pack_fp8x4_f32(vals4: list[fx.Float32], scale_f32: fx.Float32) -> fx.Int32:
    """Pack 4 float32 values into one i32 (4x E4M3FN) scaled by scale_f32."""
    if len(vals4) != 4:
        raise ValueError(f"Expected 4 float32 values, got {len(vals4)}")
    zero = fx.full(2, 0, fx.Int16).ir_value()
    sc = fx.Float32(scale_f32).ir_value()
    w = rocdl.cvt_scalef32_pk_fp8_f32(
        T.vec(2, T.i16),
        zero,
        fx.Float32(vals4[0]).ir_value(),
        fx.Float32(vals4[1]).ir_value(),
        sc,
        False,
    )
    w = rocdl.cvt_scalef32_pk_fp8_f32(
        T.vec(2, T.i16),
        w,
        fx.Float32(vals4[2]).ir_value(),
        fx.Float32(vals4[3]).ir_value(),
        sc,
        True,
    )
    return fx.Int32(fx.Vector(w).bitcast(fx.Int32)[0])


def unpack_fp8x4_f32(word_i32: fx.Int32, scale_f32: fx.Float32) -> list[fx.Float32]:
    """Unpack one i32 (4x E4M3FN) into 4 float32 values scaled by scale_f32."""
    out: list[fx.Float32] = []
    w = fx.Int32(word_i32).ir_value()
    sc = fx.Float32(scale_f32).ir_value()
    for hi in (False, True):
        v = fx.Vector(rocdl.cvt_scalef32_pk_f32_fp8(T.vec(2, T.f32), w, sc, hi))
        out.append(fx.Float32(v[0]))
        out.append(fx.Float32(v[1]))
    return out


def decode_int4x8_f32(
    raw_i32: fx.Int32, scale_f32: fx.Float32, *, offset8_input: bool = True
) -> list[fx.Float32]:
    """Decode 8 packed 4-bit nibbles -> 8 float32s via cvt_off_f32_i4.

    By default expects offset-8 uint4 nibbles [0..15] (XORed with 0x88888888
    before v_cvt_off_f32_i4, which decodes signed int4 [-8..+7] / 16).
    """
    eff = fx.Float32(scale_f32) * fx.Float32(16.0)
    even = fx.Int32(raw_i32)
    if offset8_input:
        even = even ^ fx.Int32(-0x77777778)
    odd = even.shrui(fx.Int32(4))
    out: list[fx.Float32] = []
    for j in range(4):
        f_lo = fx.Float32(rocdl.cvt_off_f32_i4(even.ir_value(), byte_sel=j)) * eff
        f_hi = fx.Float32(rocdl.cvt_off_f32_i4(odd.ir_value(), byte_sel=j)) * eff
        out.append(f_lo)
        out.append(f_hi)
    return out


# ---------------------------------------------------------------------------
# Scaled MFMA Wrappers (src0 = W, src1 = X/H)
# ---------------------------------------------------------------------------
def _widen_i32x4_to_i32x8(v4) -> fx.Vector:
    vec = fx.Vector(v4)
    if vec.type == T.vec(8, T.i32):
        return vec
    z = fx.Vector(_llvm.PoisonOp(T.vec(4, T.i32)).res)
    return vec.shuffle(z, list(range(8)))


def mfma_scale_16x16x128(
    w_vec,
    x_vec,
    acc_v4f32,
    ws_i32: fx.Int32,
    xs_i32: fx.Int32,
    *,
    w_fp8: bool,
    x_fp8: bool,
    opsel_w: int = 0,
    opsel_x: int = 0,
) -> fx.Vector:
    """Scaled MFMA 16x16x128 with src0 = W, src1 = X/H."""
    w8 = _unwrap(w_vec) if w_fp8 else _widen_i32x4_to_i32x8(w_vec).ir_value()
    x8 = _unwrap(x_vec) if x_fp8 else _widen_i32x4_to_i32x8(x_vec).ir_value()
    return fx.Vector(
        rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.vec(4, T.f32),
            [
                w8,
                x8,
                _unwrap(acc_v4f32),
                0 if w_fp8 else 4,
                0 if x_fp8 else 4,
                int(opsel_w),
                _i32(ws_i32).ir_value(),
                int(opsel_x),
                _i32(xs_i32).ir_value(),
            ],
        )
    )


def mfma_scale_32x32x64(
    w_vec,
    x_vec,
    acc_v16f32,
    ws_i32: fx.Int32,
    xs_i32: fx.Int32,
    *,
    w_fp8: bool,
    x_fp8: bool,
    opsel_w: int = 0,
    opsel_x: int = 0,
) -> fx.Vector:
    """Scaled MFMA 32x32x64 with src0 = W, src1 = X/H."""
    w8 = _unwrap(w_vec) if w_fp8 else _widen_i32x4_to_i32x8(w_vec).ir_value()
    x8 = _unwrap(x_vec) if x_fp8 else _widen_i32x4_to_i32x8(x_vec).ir_value()
    return fx.Vector(
        rocdl.mfma_scale_f32_32x32x64_f8f6f4(
            T.vec(16, T.f32),
            [
                w8,
                x8,
                _unwrap(acc_v16f32),
                0 if w_fp8 else 4,
                0 if x_fp8 else 4,
                int(opsel_w),
                _i32(ws_i32).ir_value(),
                int(opsel_x),
                _i32(xs_i32).ir_value(),
            ],
        )
    )


# ---------------------------------------------------------------------------
# CDNA4 Buffer Resource, MUBUF Load/Store/LDS-DMA & Global System/Agent Ops
# ---------------------------------------------------------------------------
def buf_rsrc(
    addr_i64: fx.Int64, num_records_bytes: fx.Int64 | fx.Int32 | int | None = None
):
    """Create a wave-uniform !llvm.ptr<8> buffer resource from a 64-bit VA."""
    base = _uni_i64(addr_i64)
    if num_records_bytes is None:
        return buffer_ops.create_buffer_resource_from_addr(base.ir_value())
    if isinstance(num_records_bytes, int):
        return buffer_ops.create_buffer_resource_from_addr(
            base.ir_value(), num_records_bytes=int(num_records_bytes)
        )
    return buffer_ops.create_buffer_resource_from_addr(
        base.ir_value(),
        num_records_bytes=fx.Int64(_uni_i32(num_records_bytes)).ir_value(),
    )


def buf_load_v4i32(
    rsrc, voff_i32: fx.Int32, soff_i32: fx.Int32 | int = 0, *, aux: int = AUX_NONE
) -> fx.Vector:
    return fx.Vector(
        rocdl.raw_ptr_buffer_load(
            T.vec(4, T.i32),
            rsrc,
            _i32(voff_i32).ir_value(),
            _i32(soff_i32).ir_value(),
            aux=int(aux),
        )
    )


def buf_load_v2i32(
    rsrc, voff_i32: fx.Int32, soff_i32: fx.Int32 | int = 0, *, aux: int = AUX_NONE
) -> fx.Vector:
    return fx.Vector(
        rocdl.raw_ptr_buffer_load(
            T.vec(2, T.i32),
            rsrc,
            _i32(voff_i32).ir_value(),
            _i32(soff_i32).ir_value(),
            aux=int(aux),
        )
    )


def buf_load_i32(
    rsrc, voff_i32: fx.Int32, soff_i32: fx.Int32 | int = 0, *, aux: int = AUX_NONE
) -> fx.Int32:
    return fx.Int32(
        rocdl.raw_ptr_buffer_load(
            T.i32,
            rsrc,
            _i32(voff_i32).ir_value(),
            _i32(soff_i32).ir_value(),
            aux=int(aux),
        )
    )


def buf_store_v4i32(
    val_v4i32,
    rsrc,
    voff_i32: fx.Int32,
    soff_i32: fx.Int32 | int = 0,
    *,
    aux: int = AUX_NONE,
) -> None:
    rocdl.raw_ptr_buffer_store(
        _unwrap(val_v4i32),
        rsrc,
        _i32(voff_i32).ir_value(),
        _i32(soff_i32).ir_value(),
        aux=_attr_i32(aux),
    )


def buf_store_v2i32(
    val_v2i32,
    rsrc,
    voff_i32: fx.Int32,
    soff_i32: fx.Int32 | int = 0,
    *,
    aux: int = AUX_NONE,
) -> None:
    rocdl.raw_ptr_buffer_store(
        _unwrap(val_v2i32),
        rsrc,
        _i32(voff_i32).ir_value(),
        _i32(soff_i32).ir_value(),
        aux=_attr_i32(aux),
    )


def buf_store_i32(
    val_i32: fx.Int32,
    rsrc,
    voff_i32: fx.Int32,
    soff_i32: fx.Int32 | int = 0,
    *,
    aux: int = AUX_NONE,
) -> None:
    rocdl.raw_ptr_buffer_store(
        _i32(val_i32).ir_value(),
        rsrc,
        _i32(voff_i32).ir_value(),
        _i32(soff_i32).ir_value(),
        aux=_attr_i32(aux),
    )


def buf_dma_lds_16b(
    lds_byte_addr_i32: fx.Int32,
    rsrc,
    voff_i32: fx.Int32,
    soff_i32: fx.Int32 | int = 0,
    *,
    imm_offset: int = 0,
    uniform_lds: bool = False,
    aux: int = AUX_NONE,
) -> None:
    """Async 16B/lane global->LDS DMA (buffer_load_dwordx4 ... lds)."""
    if not (0 <= int(imm_offset) < 65536):
        raise ValueError(f"imm_offset={imm_offset} must be in [0, 65536)")
    lds_addr = _i32(lds_byte_addr_i32) if uniform_lds else _uni_i32(lds_byte_addr_i32)
    lds_ptr = fx.to_llvm_ptr(
        fx.inttoptr(
            fx.PointerType.get(T.i8, fx.AddressSpace.Shared),
            lds_addr,
        )
    )
    rocdl.raw_ptr_buffer_load_async_lds(
        rsrc,
        lds_ptr,
        fx.Int32(16).ir_value(),
        _i32(voff_i32).ir_value(),
        _uni_i32(soff_i32).ir_value(),
        fx.Int32(int(imm_offset)).ir_value(),
        aux=_attr_i32(aux),
    )


def sys_ld_u32(addr_i64: fx.Int64) -> fx.Int32:
    """System-scope (sc0 sc1) volatile 32-bit global load."""
    return fx.Int32(
        fx.generic_load(
            _gptr(addr_i64, fx.Int32, 4),
            dtype=fx.Int32,
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope=rocdl.SyncScope.OneAs,
            volatile=True,
        )
    )


def sys_ld_u64(addr_i64: fx.Int64) -> fx.Int64:
    """System-scope (sc0 sc1) volatile 64-bit global load."""
    return fx.Int64(
        fx.generic_load(
            _gptr(addr_i64, fx.Int64, 8),
            dtype=fx.Int64,
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope=rocdl.SyncScope.OneAs,
            volatile=True,
        )
    )


def sys_st_u32(addr_i64: fx.Int64, val: fx.Int32) -> None:
    """System-scope (sc0 sc1) 32-bit global store without buffer_wbl2."""
    _llvm.inline_asm(
        None,
        [fx.Int64(addr_i64).ir_value(), fx.Int32(val).ir_value()],
        "global_store_dword $0, $1, off sc0 sc1",
        "v,v",
        has_side_effects=True,
    )


def sys_st_u64(addr_i64: fx.Int64, val: fx.Int64) -> None:
    """System-scope (sc0 sc1) 64-bit global store without buffer_wbl2."""
    _llvm.inline_asm(
        None,
        [fx.Int64(addr_i64).ir_value(), fx.Int64(val).ir_value()],
        "global_store_dwordx2 $0, $1, off sc0 sc1",
        "v,v",
        has_side_effects=True,
    )


def agent_ld_u32(addr_i64: fx.Int64) -> fx.Int32:
    """Agent-scope (sc1) volatile 32-bit global load."""
    return fx.Int32(
        fx.generic_load(
            _gptr(addr_i64, fx.Int32, 4),
            dtype=fx.Int32,
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope=rocdl.SyncScope.AgentOneAs,
            volatile=True,
        )
    )


def agent_ld_u64(addr_i64: fx.Int64) -> fx.Int64:
    """Agent-scope (sc1) volatile 64-bit global load."""
    return fx.Int64(
        fx.generic_load(
            _gptr(addr_i64, fx.Int64, 8),
            dtype=fx.Int64,
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope=rocdl.SyncScope.AgentOneAs,
            volatile=True,
        )
    )


def agent_st_u32(addr_i64: fx.Int64, val: fx.Int32) -> None:
    """Agent-scope (sc1) 32-bit global store without buffer_wbl2."""
    _llvm.inline_asm(
        None,
        [fx.Int64(addr_i64).ir_value(), fx.Int32(val).ir_value()],
        "global_store_dword $0, $1, off sc1",
        "v,v",
        has_side_effects=True,
    )


def agent_st_u64(addr_i64: fx.Int64, val: fx.Int64) -> None:
    """Agent-scope (sc1) 64-bit global store without buffer_wbl2."""
    _llvm.inline_asm(
        None,
        [fx.Int64(addr_i64).ir_value(), fx.Int64(val).ir_value()],
        "global_store_dwordx2 $0, $1, off sc1",
        "v,v",
        has_side_effects=True,
    )


def agent_cas_u64(addr_i64: fx.Int64, cmp_u64: fx.Int64, new_u64: fx.Int64) -> fx.Int64:
    """Agent-scope 64-bit compare-and-swap returning previous value."""
    return fx.Int64(
        fx.atomic_cas(
            _gptr(addr_i64, fx.Int64, 8),
            fx.Int64(cmp_u64),
            fx.Int64(new_u64),
            syncscope="agent",
        )[0]
    )


def agent_atomic_max_u64(addr_i64: fx.Int64, val_u64: fx.Int64) -> None:
    """Agent-scope 64-bit atomic max."""
    fx.atomic_max(
        _gptr(addr_i64, fx.Int64, 8),
        fx.Int64(val_u64),
        syncscope="agent",
    )


def agent_atomic_add_i32(addr_i64: fx.Int64, val_i32: fx.Int32) -> fx.Int32:
    """Agent-scope 32-bit atomic fetch-and-add."""
    return fx.Int32(
        fx.atomic_add(
            _gptr(addr_i64, fx.Int32, 4),
            fx.Int32(val_i32),
            syncscope="agent",
        )
    )


def agent_atomic_or_i32(addr_i64: fx.Int64, val_i32: fx.Int32) -> None:
    """Agent-scope 32-bit atomic OR."""
    fx.atomic_or(
        _gptr(addr_i64, fx.Int32, 4),
        fx.Int32(val_i32),
        syncscope="agent",
    )


def sys_atomic_or_i32(addr_i64: fx.Int64, val_i32: fx.Int32) -> None:
    """System-scope 32-bit atomic OR."""
    fx.atomic_or(
        _gptr(addr_i64, fx.Int32, 4),
        fx.Int32(val_i32),
        syncscope="one-as",
    )


def fast_launcher(exe):
    """Wrap a @flyc.jit launcher with tensor_shim._run_compiled for ~2 us dispatch."""
    import inspect

    import flydsl.compiler as _flyc

    from aiter.ops.flydsl.kernels import tensor_shim as _ts

    fn = getattr(exe, "func", getattr(exe, "__wrapped__", exe))
    params = list(inspect.signature(fn).parameters.values())
    has_stream = bool(params and params[-1].name == "stream")
    n_non_stream = len(params) - 1 if has_stream else len(params)
    defaults = [p.default for p in params[:n_non_stream]]

    def _full_args(args, stream):
        if not has_stream or (stream is None and len(args) > n_non_stream):
            return args
        s_arg = params[-1].default if stream is None else stream
        if len(args) < n_non_stream:
            return (*args, *defaults[len(args) : n_non_stream], s_arg)
        return (*args, s_arg)

    def _call(*args, stream=None):
        return _ts._run_compiled(exe, *_full_args(args, stream))

    def _preload(*args, stream=None):
        if getattr(exe, "_cf", None) is not None:
            return
        full_args = _full_args(args, stream)
        try:
            cf = _flyc.compile(exe, *full_args, compile_only=True)
        except TypeError:
            cf = _ts._preload_compiled(exe, *full_args)
        if callable(cf):
            keepalive = getattr(cf, "_keepalive", None)
            if keepalive is not None and hasattr(keepalive, "_get_func_exe"):
                keepalive._get_func_exe()
            exe._cf = cf

    def _preload_default(stream=None):
        if getattr(exe, "_cf", None) is not None:
            return
        dummy_args = []
        for p in params[:n_non_stream]:
            ann = p.annotation
            ann_s = str(ann)
            if ann is float or ann is fx.Float32 or "Float" in ann_s:
                dummy_args.append(0.0)
            else:
                dummy_args.append(0)
        _preload(*dummy_args, stream=stream)

    _call.preload = _preload
    _call.preload_default = _preload_default
    return _call
