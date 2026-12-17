# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Wave-independent ksum, wire codecs (INT4/MXFP8/BF16), 1-hop Combine, and 1-pass epilogues."""

from __future__ import annotations

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import gpu, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from . import common_isa as isa
from . import ctrl_layout as cl
from . import sdma_device as sdma

_INT4_LDS_STRIDE_PER_WAVE = 1216  # 76 * 16 B >= 1168 B
AG_MXFP8_BLOCK_BYTES = (
    4 * cl.MXFP8_CHUNK_BYTES
)  # 4 * 528 = 2112 B ([4 rows x 512 cols])
_DEFAULT_I32_NEG1 = fx.Int32(-1)
_DEFAULT_I32_256 = fx.Int32(256)
_DEFAULT_I64_0 = fx.Int64(0)
_DEFAULT_STREAM = fx.Stream(None)


@dataclass(frozen=True)
class CombineEpiConfig:
    model_dim: int
    bd_win: int
    world: int
    tp_size: int
    ep_size: int
    topk: int
    p_dtype: str = "fp8"
    wire_format: str = "int4"
    dense_combine: bool = True
    output_sp: bool = True
    epi_mode: str = "rmsnorm_only"
    out_dtype: str = "bf16"
    unit_offset_norm: bool = False
    tp2_relays: int = 0
    input_sp: bool = False
    force_sdma: bool = False
    compress_ag_int4: bool = False
    p_streaming_nt: bool = False
    windows: tuple[int, ...] | None = None
    ag_wire_format: str = "int4"
    direct_p2p_combine: bool = False
    num_experts_total: int = 0

    def __post_init__(self) -> None:
        if self.model_dim <= 0 or self.model_dim % 512 != 0:
            raise ValueError(
                f"model_dim={self.model_dim} must be a positive multiple of 512"
            )
        if self.windows is not None:
            if (
                not self.windows
                or sum(self.windows) != self.model_dim
                or any(w <= 0 or w % 512 != 0 for w in self.windows)
                or max(self.windows) != self.bd_win
            ):
                raise ValueError(
                    f"windows={self.windows} invalid for model_dim={self.model_dim}, bd_win={self.bd_win}"
                )
        elif (
            self.bd_win <= 0
            or self.bd_win % 512 != 0
            or self.model_dim % self.bd_win != 0
        ):
            raise ValueError(
                f"bd_win={self.bd_win} must be a multiple of 512 dividing model_dim={self.model_dim}"
            )
        if self.world not in (1, 2, 4, 8):
            raise ValueError(f"world must be in (1, 2, 4, 8), got {self.world}")
        if self.tp_size * self.ep_size != self.world:
            raise ValueError(
                f"tp_size ({self.tp_size}) * ep_size ({self.ep_size}) != world ({self.world})"
            )
        if self.topk < 1:
            raise ValueError(f"topk must be >= 1, got {self.topk}")
        if self.p_dtype not in ("fp8", "bf16"):
            raise ValueError(f"Unsupported p_dtype={self.p_dtype!r}")
        if self.wire_format not in ("int4", "mxfp8", "bf16"):
            raise ValueError(f"Unsupported wire_format={self.wire_format!r}")
        if self.ag_wire_format not in ("int4", "mxfp8"):
            raise ValueError(f"Unsupported ag_wire_format={self.ag_wire_format!r}")
        if self.epi_mode not in ("raw_bf16", "rmsnorm_only", "add_rmsnorm"):
            raise ValueError(f"Unsupported epi_mode={self.epi_mode!r}")
        if self.out_dtype not in ("bf16", "fp8", "fp4"):
            raise ValueError(f"Unsupported out_dtype={self.out_dtype!r}")
        if self.tp2_relays < 0 or self.tp2_relays > 6:
            raise ValueError(f"tp2_relays must be in [0, 6], got {self.tp2_relays}")
        if self.tp2_relays > 0 and self.world != 2:
            raise ValueError("tp2_relays > 0 requires world == 2")

    @property
    def n_win(self) -> int:
        if self.windows is not None:
            return len(self.windows)
        return self.model_dim // self.bd_win

    @property
    def wire_unit_rows(self) -> int:
        return 4 if self.wire_format == "int4" else 1

    @property
    def wire_unit_bytes(self) -> int:
        if self.wire_format == "int4":
            return cl.INT4_BLOCK_BYTES
        if self.wire_format == "mxfp8":
            return cl.MXFP8_CHUNK_BYTES
        return 1024

    @property
    def n_unit_cols(self) -> int:
        return self.bd_win // 512

    @property
    def rect_x(self) -> int:
        return self.n_unit_cols * self.wire_unit_bytes

    @property
    def d_wire_pitch(self) -> int:
        return (self.model_dim // 512) * self.wire_unit_bytes

    @property
    def out_row_bytes(self) -> int:
        if self.out_dtype == "bf16":
            return self.model_dim * 2
        if self.out_dtype == "fp8":
            return self.model_dim
        return self.model_dim // 2


def can_use_coop8_p2(
    cfg: CombineEpiConfig, *, pipelined_owner_reduce: bool = False
) -> bool:
    """Return True when Phase 3 can use 8-wave cooperative owner-row epilogue."""
    return (
        (cfg.dense_combine or cfg.model_dim <= 8192)
        and (cfg.wire_format == "int4")
        and (cfg.epi_mode in ("rmsnorm_only", "add_rmsnorm", "raw_bf16"))
        and (cfg.out_dtype == "bf16")
        and (not cfg.compress_ag_int4)
        and (not pipelined_owner_reduce)
        and (cfg.world * 3 <= 63)
    )


def combine_epi_lds_bytes(cfg: CombineEpiConfig) -> int:
    """Required LDS bytes per 8-wave workgroup for CombineEpiConfig."""
    ksum_lds = (
        cl.WAVES_PER_WG * _INT4_LDS_STRIDE_PER_WAVE if cfg.wire_format == "int4" else 0
    )
    use_coop8_p2 = can_use_coop8_p2(cfg)
    if use_coop8_p2:
        if cfg.epi_mode == "raw_bf16":
            epi_lds = 0
        elif cfg.model_dim <= 8192:
            epi_lds = 64
        else:
            epi_lds = (cfg.model_dim // 512) * 2048 + 64
    else:
        epi_lds = cfg.model_dim * 2 if cfg.epi_mode != "raw_bf16" else 0
    return max(16, ksum_lds, epi_lds)


# ---------------------------------------------------------------------------
# Low-Level LDS, FP32/BF16, and INT4/MXFP8/BF16 Codec Helpers
# ---------------------------------------------------------------------------
def _lds_load_i32(addr_i32: fx.Int32) -> fx.Int32:
    p = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 4), addr_i32)
    return fx.Int32(fx.ptr_load(p, result_type=T.i32))


def _lds_load_i32_asm(addr_i32: fx.Int32) -> fx.Int32:
    """Side-effecting ds_read_b32 + waitcnt so LLVM GVN/LICM/SIInsertWaitcnts never hoist or drop the wait."""
    return fx.Int32(
        isa._llvm.inline_asm(
            T.i32,
            [fx.Int32(addr_i32).ir_value()],
            "ds_read_b32 $0, $1\ns_waitcnt lgkmcnt(0)",
            "=v,v",
            has_side_effects=True,
        )
    )


def _lds_load_v4i32(addr_i32: fx.Int32) -> fx.Vector:
    p = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 16), addr_i32)
    return fx.Vector(fx.ptr_load(p, result_type=T.vec(4, T.i32)))


def _lds_store_i32(addr_i32: fx.Int32, val: fx.Int32) -> None:
    p = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 4), addr_i32)
    fx.ptr_store(fx.Int32(val).ir_value(), p)


def _lds_store_v2i32(addr_i32: fx.Int32, val_v2i32: fx.Vector) -> None:
    p = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 8), addr_i32)
    fx.ptr_store(val_v2i32.ir_value(), p)


def _lds_store_v4i32(addr_i32: fx.Int32, val_v4i32: fx.Vector) -> None:
    p = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 16), addr_i32)
    fx.ptr_store(val_v4i32.ir_value(), p)


def _pack_bf16x2(a: fx.Float32, b: fx.Float32) -> fx.Int32:
    return fx.Int32(
        rocdl.cvt_pk_bf16_f32(fx.Float32(a).ir_value(), fx.Float32(b).ir_value())
    )


def _unpack_bf16x2(word_i32: fx.Int32) -> tuple[fx.Float32, fx.Float32]:
    w = fx.Int32(word_i32)
    lo = (w << fx.Int32(16)).bitcast(fx.Float32)
    hi = (w & fx.Int32(-0x10000)).bitcast(fx.Float32)
    return lo, hi


def _dpp_amax_4lane(val_f32: fx.Float32) -> fx.Float32:
    """4-lane absmax within each 4-lane group (32 elements at 8 elems/lane)."""
    v = fx.Float32(fmath.absf(fx.Float32(val_f32)))
    poison = _llvm.PoisonOp(T.i32).res
    for ctrl in (0xB1, 0x4E):
        vi = v.bitcast(fx.Int32).ir_value()
        peer = fx.Int32(
            rocdl.update_dpp(T.i32, poison, vi, ctrl, 0xF, 0xF, True)
        ).bitcast(fx.Float32)
        v = v.maximumf(peer)
    return v


def _dpp_permlane16_amax_32(val_f32: fx.Float32) -> fx.Float32:
    """32-lane absmax across [0..31] and [32..63] using DPP + permlane16_swap."""
    v = isa.dpp_amax_16(val_f32)
    vi = v.bitcast(fx.Int32)
    r0, r1 = isa.permlane16_swap_b32(vi, vi)
    return r0.bitcast(fx.Float32).maximumf(r1.bitcast(fx.Float32))


def _wave_sum_f32(val_f32: fx.Float32) -> fx.Float32:
    """Wave-64 sum reduction using DPP + permlane{16,32}_swap (0 ds_bpermute)."""
    v = fx.Float32(val_f32)
    poison = _llvm.PoisonOp(T.i32).res
    for ctrl in (0xB1, 0x4E, 0x141, 0x140):
        vi = v.bitcast(fx.Int32).ir_value()
        peer = fx.Int32(
            rocdl.update_dpp(T.i32, poison, vi, ctrl, 0xF, 0xF, True)
        ).bitcast(fx.Float32)
        v = v + peer
    p16_0, p16_1 = isa.permlane16_swap_b32(v.bitcast(fx.Int32), v.bitcast(fx.Int32))
    v = p16_0.bitcast(fx.Float32) + p16_1.bitcast(fx.Float32)
    p32_0, p32_1 = isa.permlane32_swap_b32(v.bitcast(fx.Int32), v.bitcast(fx.Int32))
    v = p32_0.bitcast(fx.Float32) + p32_1.bitcast(fx.Float32)
    s_bits = fx.Int32(rocdl.readfirstlane(T.i32, v.bitcast(fx.Int32).ir_value()))
    return s_bits.bitcast(fx.Float32)


def _readfirstlane_convergent(val_i32: fx.Int32) -> fx.Int32:
    """Convergent readfirstlane preventing LLVM JumpThreading across lane-0 branches."""
    return fx.Int32(
        _llvm.inline_asm(
            T.i32,
            [fx.Int32(val_i32).ir_value()],
            "v_readfirstlane_b32 $0, $1",
            "=s,v",
            has_side_effects=True,
        )
    )


@flyc.jit
def _wave_atomic_add_i32(
    addr_va: fx.Int64, val_i32: fx.Int32, lane: fx.Int32
) -> fx.Int32:
    """Wave-uniform agent-scope atomic_add executed on lane 0 and broadcast via SGPR."""
    res = fx.Int32(0)
    if lane == fx.Int32(0):
        res = isa.agent_atomic_add_i32(addr_va, val_i32)
    return _readfirstlane_convergent(res)


def _i32_max(a: fx.Int32, b: fx.Int32) -> fx.Int32:
    return (a > b).select(a, b)


def _i32_min(a: fx.Int32, b: fx.Int32) -> fx.Int32:
    return (a < b).select(a, b)


def _u32_min(a: fx.Int32, b: fx.Int32) -> fx.Int32:
    return (fx.Uint32(a) < fx.Uint32(b)).select(a, b)


def _decode_step16d_f32(gb_i32: fx.Int32, ew_i32: fx.Int32) -> fx.Float32:
    """NaN-safe INT4 group step 16*d from unsigned gbyte and wave Ew (>= 19)."""
    mant = gb_i32 & fx.Int32(0x7F)
    pk = (ew_i32 << fx.Int32(3)) + mant - fx.Int32(112)
    pk = isa.v_med3_i32_0_hi(pk, fx.Int32(0x7F7))
    sign_shifted = ((gb_i32 & fx.Int32(0x80)) ^ fx.Int32(0x80)) << fx.Int32(24)
    bits = sign_shifted | (pk << fx.Int32(20))
    return bits.bitcast(fx.Float32)


def _decode_int4x8_raw_pk(raw_i32: fx.Int32) -> list[fx.Vector]:
    """Decode 8 offset-8 uint4 nibbles -> 4 packed vec<2, f32> via cvt_off_f32_i4."""
    even = fx.Int32(raw_i32) ^ fx.Int32(-0x77777778)
    odd = even.shrui(fx.Int32(4))
    out: list[fx.Vector] = []
    for j in range(4):
        f_lo = fx.Float32(rocdl.cvt_off_f32_i4(even.ir_value(), byte_sel=j))
        f_hi = fx.Float32(rocdl.cvt_off_f32_i4(odd.ir_value(), byte_sel=j))
        out.append(fx.Vector.from_elements([f_lo, f_hi], fx.Float32))
    return out


def _decode_int4x8_step16d(
    raw_i32: fx.Int32, step16d_f32: fx.Float32
) -> list[fx.Float32]:
    """Decode 8 offset-8 uint4 nibbles -> 8 float32 values using cvt_off_f32_i4."""
    even = fx.Int32(raw_i32) ^ fx.Int32(-0x77777778)
    odd = even.shrui(fx.Int32(4))
    out: list[fx.Float32] = []
    for j in range(4):
        f_lo = (
            fx.Float32(rocdl.cvt_off_f32_i4(even.ir_value(), byte_sel=j)) * step16d_f32
        )
        f_hi = (
            fx.Float32(rocdl.cvt_off_f32_i4(odd.ir_value(), byte_sel=j)) * step16d_f32
        )
        out.append(f_lo)
        out.append(f_hi)
    return out


def _minmax_16(vals16: tuple[fx.Float32, ...]) -> tuple[fx.Float32, fx.Float32]:
    """Balanced tree min/max over 16 float32s (enables v_max3_f32 / v_min3_f32)."""
    mxs = [vals16[2 * i].maximumf(vals16[2 * i + 1]) for i in range(8)]
    mns = [vals16[2 * i].minimumf(vals16[2 * i + 1]) for i in range(8)]
    mxs = [mxs[2 * i].maximumf(mxs[2 * i + 1]) for i in range(4)]
    mns = [mns[2 * i].minimumf(mns[2 * i + 1]) for i in range(4)]
    mx = mxs[0].maximumf(mxs[1]).maximumf(mxs[2].maximumf(mxs[3]))
    mn = mns[0].minimumf(mns[1]).minimumf(mns[2].minimumf(mns[3]))
    return mx, mn


@flyc.jit
def _encode_int4_half(
    vals16: tuple[fx.Float32, ...],
    ew: fx.Int32,
    lane: fx.Int32,
    lds_wave_base: fx.Int32,
    *,
    nib_off: int,
    gb_off: int,
    ext: fx.Float32 | None = None,
    agrp: fx.Float32 | None = None,
) -> None:
    """Encode 16 f32s/lane (1024 elems across 64 lanes) into INT4 nibbles + gbytes in LDS."""
    if fx.const_expr(ext is None or agrp is None):
        mx, mn = _minmax_16(vals16)
        ext = (fmath.absf(mx) >= fmath.absf(mn)).select(mx, mn)
        agrp = fx.Float32(fmath.absf(ext))

    # f = agrp * 2^(269 - ew - 127)
    f_scale = ((fx.Int32(269) - ew) << fx.Int32(23)).bitcast(fx.Float32)
    f_val = agrp * f_scale
    em_raw = (
        (f_val.bitcast(fx.Int32) + fx.Int32(0x80000)).shrui(fx.Int32(20))
    ) - fx.Int32(127 << 3)
    em = isa.v_med3_i32_0_hi(em_raw, fx.Int32(127))

    is_neg = ext < fx.Float32(0.0)
    sign_gb = is_neg.select(fx.Int32(0x80), fx.Int32(0))
    gb = sign_gb | em

    # d = (-1)^(sign_gb==0) * (1 + (d_exp&7)/8) * 2^((d_exp>>3) - 127)
    d_exp = (ew << fx.Int32(3)) + em - fx.Int32(144)
    d_sign = sign_gb ^ fx.Int32(0x80)
    d_bits = (d_sign << fx.Int32(24)) | (d_exp << fx.Int32(20))
    d_f32 = d_bits.bitcast(fx.Float32)
    with fx.fastmath("fast"):
        r0 = fx.Float32(1.0) / d_f32
    with fx.fastmath("contract"):
        inv_d = r0 + r0 * (fx.Float32(1.0) - d_f32 * r0)

    # Quantize 16 nibbles -> 2 i32 words: bit-exact float clamp [0,15] + packed IEEE RNE magic add
    inv_d_pk = fx.Vector.from_elements([inv_d, inv_d], fx.Float32)
    eight_pk = fx.full(2, 8.0, fx.Float32)
    magic_pk = fx.full(2, 12582912.0, fx.Float32)
    c15_f32 = fx.Float32(15.0)
    nib_words: list[fx.Int32] = []
    for base_idx in (0, 8):
        w = fx.Int32(0)
        for p in fx.range_constexpr(4):
            v_pk = fx.Vector.from_elements(
                [vals16[base_idx + 2 * p], vals16[base_idx + 2 * p + 1]],
                fx.Float32,
            )
            q_pk = v_pk * inv_d_pk + eight_pk
            q0_c = isa.v_med3_f32_0_hi(fx.Float32(q_pk[0]), c15_f32)
            q1_c = isa.v_med3_f32_0_hi(fx.Float32(q_pk[1]), c15_f32)
            m_pk = fx.Vector.from_elements([q0_c, q1_c], fx.Float32) + magic_pk
            q0 = fx.Float32(m_pk[0]).bitcast(fx.Int32) & fx.Int32(0xF)
            q1 = fx.Float32(m_pk[1]).bitcast(fx.Int32) & fx.Int32(0xF)
            if fx.const_expr(p == 0):
                w = q0 | (q1 << fx.Int32(4))
            else:
                w = w | (q0 << fx.Int32(p * 8)) | (q1 << fx.Int32(p * 8 + 4))
        nib_words.append(w)

    _lds_store_v2i32(
        lds_wave_base + fx.Int32(nib_off) + lane * fx.Int32(8),
        fx.Vector.from_elements(nib_words, fx.Int32),
    )

    # Pack 4 gbytes across 4-lane quads via DPP
    gb1 = fx.Int32(
        rocdl.update_dpp(T.i32, gb.ir_value(), gb.ir_value(), 0xB1, 0xF, 0xF, True)
    )
    gb_pair = gb | (gb1 << fx.Int32(8))
    gb2 = fx.Int32(
        rocdl.update_dpp(
            T.i32, gb_pair.ir_value(), gb_pair.ir_value(), 0x4E, 0xF, 0xF, True
        )
    )
    gb_quad = gb_pair | (gb2 << fx.Int32(16))
    if (lane & fx.Int32(3)) == fx.Int32(0):
        _lds_store_i32(
            lds_wave_base + fx.Int32(gb_off) + (lane >> fx.Int32(2)) * fx.Int32(4),
            gb_quad,
        )


@flyc.jit
def _encode_int4_block_to_dst(
    acc0: tuple[fx.Float32, ...],
    acc1: tuple[fx.Float32, ...],
    lane: fx.Int32,
    lds_wave_base: fx.Int32,
    dst_rsrc,
    dst_soff: fx.Int32,
    *,
    aux: int,
) -> None:
    """Encode 2048 f32s (acc0 + acc1) into 1168 B INT4 block and flush to dst_rsrc."""
    # Single-pass min/max per 16-element group, reused for both row-level ew and group gb
    mx0, mn0 = _minmax_16(acc0)
    ext0 = (fmath.absf(mx0) >= fmath.absf(mn0)).select(mx0, mn0)
    amax0 = fx.Float32(fmath.absf(ext0))

    mx1, mn1 = _minmax_16(acc1)
    ext1 = (fmath.absf(mx1) >= fmath.absf(mn1)).select(mx1, mn1)
    amax1 = fx.Float32(fmath.absf(ext1))

    w_amax0 = _dpp_permlane16_amax_32(amax0)
    w_amax1 = _dpp_permlane16_amax_32(amax1)

    ew0 = _i32_max(
        (w_amax0.bitcast(fx.Int32) >> fx.Int32(23)) & fx.Int32(0xFF), fx.Int32(19)
    )
    ew1 = _i32_max(
        (w_amax1.bitcast(fx.Int32) >> fx.Int32(23)) & fx.Int32(0xFF), fx.Int32(19)
    )

    if (lane & fx.Int32(31)) == fx.Int32(0):
        ew_off = (lane >> fx.Int32(5)) * fx.Int32(4)
        _lds_store_i32(lds_wave_base + fx.Int32(1152) + ew_off, ew0)
        _lds_store_i32(lds_wave_base + fx.Int32(1160) + ew_off, ew1)

    _encode_int4_half(
        acc0, ew0, lane, lds_wave_base, nib_off=0, gb_off=1024, ext=ext0, agrp=amax0
    )
    _encode_int4_half(
        acc1, ew1, lane, lds_wave_base, nib_off=512, gb_off=1088, ext=ext1, agrp=amax1
    )
    isa.wait_lgkmcnt(0)

    v_nib = _lds_load_v4i32(lds_wave_base + lane * fx.Int32(16))
    tail_lds_off = (lane < fx.Int32(9)).select(
        fx.Int32(1024) + lane * fx.Int32(16), fx.Int32(1024)
    )
    v_tail = _lds_load_v4i32(lds_wave_base + tail_lds_off)
    rocdl.sched_barrier(0)
    isa.wait_lgkmcnt(1)
    isa.buf_store_v4i32(v_nib, dst_rsrc, lane * fx.Int32(16), dst_soff, aux=aux)
    isa.wait_lgkmcnt(0)
    tail_voff = (lane < fx.Int32(9)).select(
        fx.Int32(1024) + lane * fx.Int32(16), fx.Int32(cl.DROP_OFF)
    )
    isa.buf_store_v4i32(v_tail, dst_rsrc, tail_voff, dst_soff, aux=aux)


@flyc.jit
def _encode_mxfp8_row_to_dst(
    vals8: tuple[fx.Float32, ...],
    lane: fx.Int32,
    dst_rsrc,
    dst_soff: fx.Int32,
    *,
    aux: int,
) -> None:
    """Encode 512 f32s (8/lane) into 528 B MXFP8 block and store to dst_rsrc."""
    amax = fx.Float32(0.0)
    for i in fx.range_constexpr(8):
        amax = amax.maximumf(fmath.absf(vals8[i]))
    g_amax = _dpp_amax_4lane(amax)
    e8m0, qscale = isa.e8m0_from_amax_fp8(g_amax)

    w0 = isa.pack_fp8x4_f32(vals8[0:4], qscale)
    w1 = isa.pack_fp8x4_f32(vals8[4:8], qscale)
    # Store 8B per lane at lane * 8 via two i32 stores (or 16B if paired; 2x i32 is 8B-safe)
    isa.buf_store_i32(w0, dst_rsrc, lane * fx.Int32(8), dst_soff, aux=aux)
    isa.buf_store_i32(w1, dst_rsrc, lane * fx.Int32(8) + fx.Int32(4), dst_soff, aux=aux)

    # Pack 4 e8m0 bytes from lanes (0, 4, 8, 12) + 16*r into 4 dwords at [512..528)
    # Use dpp_row_share_b32 to gather lanes 0, 4, 8, 12 within each 16-lane row
    b0 = isa.dpp_row_share_b32(e8m0, 0)
    b1 = isa.dpp_row_share_b32(e8m0, 4)
    b2 = isa.dpp_row_share_b32(e8m0, 8)
    b3 = isa.dpp_row_share_b32(e8m0, 12)
    sc_word = (
        (b0 & fx.Int32(0xFF))
        | ((b1 & fx.Int32(0xFF)) << fx.Int32(8))
        | ((b2 & fx.Int32(0xFF)) << fx.Int32(16))
        | ((b3 & fx.Int32(0xFF)) << fx.Int32(24))
    )
    if (lane & fx.Int32(15)) == fx.Int32(0):
        isa.buf_store_i32(
            sc_word,
            dst_rsrc,
            fx.Int32(512) + (lane >> fx.Int32(4)) * fx.Int32(4),
            dst_soff,
            aux=aux,
        )


@flyc.jit
def _encode_mxfp8_block4_to_dst(
    acc0: tuple[fx.Float32, ...],
    acc1: tuple[fx.Float32, ...],
    lane: fx.Int32,
    dst_rsrc,
    dst_soff: fx.Int32,
    *,
    aux: int,
) -> None:
    """Encode 4x512 f32s (acc0=rows 0,1; acc1=rows 2,3; 16 elems/lane) into 2112 B MXFP8 block.

    Layout: [0..2048) = 4 rows x 512 B fp8_e4m3; [2048..2112) = 4 rows x 16 B e8m0 scales.
    """
    lane_mod32 = lane & fx.Int32(31)
    is_hi_pair = lane >= fx.Int32(32)
    poison = _llvm.PoisonOp(T.i32).res

    def _encode_pair(vals16: tuple[fx.Float32, ...], row_base_pair: int) -> None:
        amax = fx.Float32(0.0)
        for i in fx.range_constexpr(16):
            amax = amax.maximumf(fmath.absf(vals16[i]))
        # 2-lane butterfly (quad_perm 0xB1 swaps 2g <-> 2g+1 -> 32-element MXFP8 group)
        peer_amax = fx.Int32(
            rocdl.update_dpp(
                T.i32, poison, amax.bitcast(fx.Int32).ir_value(), 0xB1, 0xF, 0xF, True
            )
        ).bitcast(fx.Float32)
        g_amax = amax.maximumf(peer_amax)
        e8m0, qscale = isa.e8m0_from_amax_fp8(g_amax)

        w0 = isa.pack_fp8x4_f32(vals16[0:4], qscale)
        w1 = isa.pack_fp8x4_f32(vals16[4:8], qscale)
        w2 = isa.pack_fp8x4_f32(vals16[8:12], qscale)
        w3 = isa.pack_fp8x4_f32(vals16[12:16], qscale)
        r_in_blk = is_hi_pair.select(
            fx.Int32(row_base_pair + 1), fx.Int32(row_base_pair)
        )
        isa.buf_store_v4i32(
            fx.Vector.from_elements([w0, w1, w2, w3], fx.Int32),
            dst_rsrc,
            r_in_blk * fx.Int32(512) + lane_mod32 * fx.Int32(16),
            dst_soff,
            aux=aux,
        )

        # Gather 8 e8m0 scale bytes per 16-lane row (lanes 0,2,4,6 -> d_lo; 8,10,12,14 -> d_hi)
        b0 = isa.dpp_row_share_b32(e8m0, 0) & fx.Int32(0xFF)
        b1 = isa.dpp_row_share_b32(e8m0, 2) & fx.Int32(0xFF)
        b2 = isa.dpp_row_share_b32(e8m0, 4) & fx.Int32(0xFF)
        b3 = isa.dpp_row_share_b32(e8m0, 6) & fx.Int32(0xFF)
        d_lo = b0 | (b1 << fx.Int32(8)) | (b2 << fx.Int32(16)) | (b3 << fx.Int32(24))
        b4 = isa.dpp_row_share_b32(e8m0, 8) & fx.Int32(0xFF)
        b5 = isa.dpp_row_share_b32(e8m0, 10) & fx.Int32(0xFF)
        b6 = isa.dpp_row_share_b32(e8m0, 12) & fx.Int32(0xFF)
        b7 = isa.dpp_row_share_b32(e8m0, 14) & fx.Int32(0xFF)
        d_hi = b4 | (b5 << fx.Int32(8)) | (b6 << fx.Int32(16)) | (b7 << fx.Int32(24))
        if (lane_mod32 & fx.Int32(15)) == fx.Int32(0):
            sc_voff = (
                fx.Int32(2048)
                + r_in_blk * fx.Int32(16)
                + (lane_mod32 >> fx.Int32(4)) * fx.Int32(8)
            )
            isa.buf_store_i32(d_lo, dst_rsrc, sc_voff, dst_soff, aux=aux)
            isa.buf_store_i32(d_hi, dst_rsrc, sc_voff + fx.Int32(4), dst_soff, aux=aux)

    _encode_pair(acc0, 0)
    _encode_pair(acc1, 2)


def _encode_bf16_row_to_dst(
    vals8: list[fx.Float32],
    lane: fx.Int32,
    dst_rsrc,
    dst_soff: fx.Int32,
    aux: int,
) -> None:
    """Encode 512 f32s (8/lane) into 1024 B BF16 block and store to dst_rsrc."""
    words = [
        _pack_bf16x2(vals8[0], vals8[1]),
        _pack_bf16x2(vals8[2], vals8[3]),
        _pack_bf16x2(vals8[4], vals8[5]),
        _pack_bf16x2(vals8[6], vals8[7]),
    ]
    isa.buf_store_v4i32(
        fx.Vector.from_elements(words, fx.Int32),
        dst_rsrc,
        lane * fx.Int32(16),
        dst_soff,
        aux=aux,
    )


# ---------------------------------------------------------------------------
# Partial Row Loader & Pipelined Runtime k-Loop ksum Helpers
# ---------------------------------------------------------------------------
def _issue_partial_8_loads(
    p_rsrc,
    s8_rsrc,
    row_idx: fx.Int32,
    col_in_win: fx.Int32,
    lane: fx.Int32,
    bd_win: int,
    *,
    p_dtype: str,
    aux: int = isa.AUX_SC1,
    valid=None,
):
    """Issue MUBUF loads for 8 elements (soff=0, voff=row*stride+col) without waiting.

    With ``valid`` given, invalid rows load from DROP_OFF and unpack to zeros.
    """
    bd_i32 = fx.Int32(bd_win)
    drop = fx.Int32(cl.DROP_OFF)
    if p_dtype == "fp8":
        voff_p = row_idx * bd_i32 + col_in_win + lane * fx.Int32(8)
        voff_p1 = voff_p + fx.Int32(4)
        s8_stride = (
            ((bd_i32 // fx.Int32(cl.MX_SCALE_GROUP)) + fx.Int32(15))
            // fx.Int32(16)
            * fx.Int32(16)
        )
        sc_byte_idx = (col_in_win >> fx.Int32(5)) + (lane >> fx.Int32(2))
        voff_s8 = row_idx * s8_stride + (sc_byte_idx >> fx.Int32(2)) * fx.Int32(4)
        if valid is not None:
            voff_p = valid.select(voff_p, drop)
            voff_p1 = valid.select(voff_p1, drop)
            voff_s8 = valid.select(voff_s8, drop)
        w0 = isa.buf_load_i32(p_rsrc, voff_p, 0, aux=aux)
        w1 = isa.buf_load_i32(p_rsrc, voff_p1, 0, aux=aux)
        sc_aux = isa.AUX_SC1 if aux == isa.AUX_SC1_NT else isa.AUX_NONE
        sc_dw = isa.buf_load_i32(s8_rsrc, voff_s8, 0, aux=sc_aux)
        return (w0, w1, sc_dw)
    voff_p = row_idx * (bd_i32 * fx.Int32(2)) + (
        col_in_win + lane * fx.Int32(8)
    ) * fx.Int32(2)
    if valid is not None:
        voff_p = valid.select(voff_p, drop)
    return isa.buf_load_v4i32(p_rsrc, voff_p, 0, aux=aux)


def _unpack_partial_8_loads(
    raw,
    lane: fx.Int32,
    *,
    p_dtype: str,
) -> list[fx.Float32]:
    if p_dtype == "fp8":
        w0, w1, sc_dw = raw
        sc_byte_idx = lane >> fx.Int32(2)
        e8m0 = (sc_dw >> ((sc_byte_idx & fx.Int32(3)) * fx.Int32(8))) & fx.Int32(0xFF)
        scale_f32 = (e8m0 << fx.Int32(23)).bitcast(fx.Float32)
        return isa.unpack_fp8x4_f32(w0, scale_f32) + isa.unpack_fp8x4_f32(w1, scale_f32)
    out: list[fx.Float32] = []
    for i in range(4):
        lo, hi = _unpack_bf16x2(fx.Int32(raw[i]))
        out.append(lo)
        out.append(hi)
    return out


def _issue_partial_16_loads(
    p_rsrc,
    s8_rsrc,
    row_idx: fx.Int32,
    col_in_512: fx.Int32,
    bd_win: int,
    *,
    p_dtype: str,
    aux: int = isa.AUX_SC1,
):
    """Issue MUBUF loads for 16 elements (soff=0, voff=row*stride+col) without waterfall."""
    bd_i32 = fx.Int32(bd_win)
    if p_dtype == "fp8":
        voff_p = row_idx * bd_i32 + col_in_512
        v4 = isa.buf_load_v4i32(p_rsrc, voff_p, 0, aux=aux)
        s8_stride = (
            ((bd_i32 // fx.Int32(cl.MX_SCALE_GROUP)) + fx.Int32(15))
            // fx.Int32(16)
            * fx.Int32(16)
        )
        sc_byte_idx = col_in_512 >> fx.Int32(5)
        voff_s8 = row_idx * s8_stride + (sc_byte_idx >> fx.Int32(2)) * fx.Int32(4)
        sc_aux = isa.AUX_SC1 if aux == isa.AUX_SC1_NT else isa.AUX_NONE
        sc_dw = isa.buf_load_i32(s8_rsrc, voff_s8, 0, aux=sc_aux)
        return (v4, sc_dw)
    voff_p = row_idx * (bd_i32 * fx.Int32(2)) + col_in_512 * fx.Int32(2)
    v4a = isa.buf_load_v4i32(p_rsrc, voff_p, 0, aux=aux)
    v4b = isa.buf_load_v4i32(p_rsrc, voff_p + fx.Int32(16), 0, aux=aux)
    return (v4a, v4b)


def _unpack_partial_16_loads_pk(
    raw,
    col_in_512: fx.Int32,
    *,
    p_dtype: str,
) -> list[fx.Vector]:
    if p_dtype == "fp8":
        v4, sc_dw = raw
        sc_byte_idx = col_in_512 >> fx.Int32(5)
        e8m0 = (sc_dw >> ((sc_byte_idx & fx.Int32(3)) * fx.Int32(8))) & fx.Int32(0xFF)
        scale_f32 = (e8m0 << fx.Int32(23)).bitcast(fx.Float32)
        sc = scale_f32.ir_value()
        out: list[fx.Vector] = []
        for i in range(4):
            w = fx.Int32(v4[i]).ir_value()
            out.append(
                fx.Vector(rocdl.cvt_scalef32_pk_f32_fp8(T.vec(2, T.f32), w, sc, False))
            )
            out.append(
                fx.Vector(rocdl.cvt_scalef32_pk_f32_fp8(T.vec(2, T.f32), w, sc, True))
            )
        return out
    v4a, v4b = raw
    out = []
    for v4 in (v4a, v4b):
        for i in range(4):
            lo, hi = _unpack_bf16x2(fx.Int32(v4[i]))
            out.append(fx.Vector.from_elements([lo, hi], fx.Float32))
    return out


def _unpack_partial_16_loads(
    raw,
    col_in_512: fx.Int32,
    *,
    p_dtype: str,
) -> list[fx.Float32]:
    if p_dtype == "fp8":
        v4, sc_dw = raw
        sc_byte_idx = col_in_512 >> fx.Int32(5)
        e8m0 = (sc_dw >> ((sc_byte_idx & fx.Int32(3)) * fx.Int32(8))) & fx.Int32(0xFF)
        scale_f32 = (e8m0 << fx.Int32(23)).bitcast(fx.Float32)
        out: list[fx.Float32] = []
        for i in range(4):
            out.extend(isa.unpack_fp8x4_f32(fx.Int32(v4[i]), scale_f32))
        return out
    v4a, v4b = raw
    out = []
    for v4 in (v4a, v4b):
        for i in range(4):
            lo, hi = _unpack_bf16x2(fx.Int32(v4[i]))
            out.append(lo)
            out.append(hi)
    return out


def _load_partial_8_elems(
    p_rsrc,
    s8_rsrc,
    row_idx: fx.Int32,
    col_in_win: fx.Int32,
    lane: fx.Int32,
    bd_win: int,
    *,
    p_dtype: str,
    aux: int = isa.AUX_SC1,
) -> list[fx.Float32]:
    """Load 8 elements (cols [lane*8 .. lane*8+7] in a 512-col chunk) for one partial row."""
    raw = _issue_partial_8_loads(
        p_rsrc, s8_rsrc, row_idx, col_in_win, lane, bd_win, p_dtype=p_dtype, aux=aux
    )
    isa.wait_vmcnt(0)
    return _unpack_partial_8_loads(raw, lane, p_dtype=p_dtype)


def _load_partial_16_elems(
    p_rsrc,
    s8_rsrc,
    row_idx: fx.Int32,
    col_in_512: fx.Int32,
    lane_mod32: fx.Int32,
    bd_win: int,
    *,
    p_dtype: str,
    aux: int = isa.AUX_SC1,
) -> list[fx.Float32]:
    """Load 16 elements (cols [col_in_512 .. col_in_512+15]) for INT4 super-row encode."""
    del lane_mod32
    raw = _issue_partial_16_loads(
        p_rsrc, s8_rsrc, row_idx, col_in_512, bd_win, p_dtype=p_dtype, aux=aux
    )
    isa.wait_vmcnt(0)
    return _unpack_partial_16_loads(raw, col_in_512, p_dtype=p_dtype)


@flyc.jit
def _ksum_row_8_elems(
    p_rsrc,
    s8_rsrc,
    tok_part_off_va: fx.Int64,
    tok_idx: fx.Int32,
    col_in_win: fx.Int32,
    lane: fx.Int32,
    *,
    bd_win: int,
    topk: int,
    p_dtype: str,
    p_streaming_nt: bool = False,
    row_start_pre: fx.Int32 | None = None,
    k_cnt_pre: fx.Int32 | None = None,
) -> tuple[fx.Float32, ...]:
    """Runtime k-loop ksum for 1 token row (8 elems/lane) with double-buffered SW pipelining.

    ``row_start_pre``/``k_cnt_pre`` reuse a caller's tok_part_off loads (sparse only).
    """
    p_aux = isa.AUX_SC1_NT if p_streaming_nt else isa.AUX_NT
    row_start = fx.Int32(0)
    k_cnt = fx.Int32(0)
    if tok_part_off_va != fx.Int64(0):
        if fx.const_expr(row_start_pre is not None):
            row_start = row_start_pre
            k_cnt = k_cnt_pre
        else:
            row_start = isa.agent_ld_u32(
                tok_part_off_va + fx.Int64(tok_idx) * fx.Int64(4)
            )
            row_end = isa.agent_ld_u32(
                tok_part_off_va + fx.Int64(tok_idx + fx.Int32(1)) * fx.Int64(4)
            )
            k_cnt = row_end - row_start
    else:
        row_start = tok_idx * fx.Int32(topk)
        k_cnt = fx.Int32(topk)

    acc = [fx.Float32(0.0)] * 8
    if k_cnt == fx.Int32(1):
        vals = _load_partial_8_elems(
            p_rsrc,
            s8_rsrc,
            row_start,
            col_in_win,
            lane,
            bd_win,
            p_dtype=p_dtype,
            aux=p_aux,
        )
        for i in fx.range_constexpr(8):
            acc[i] = vals[i]
    elif k_cnt > fx.Int32(1):
        pipe = 4 if p_dtype == "fp8" else 2
        loads_per_slot = 3 if p_dtype == "fp8" else 1
        n_nxt_loads = pipe * loads_per_slot
        j = fx.Int32(0)
        if k_cnt >= fx.Int32(pipe):
            slots_cur = [
                _issue_partial_8_loads(
                    p_rsrc,
                    s8_rsrc,
                    row_start + fx.Int32(p),
                    col_in_win,
                    lane,
                    bd_win,
                    p_dtype=p_dtype,
                    aux=p_aux,
                )
                for p in fx.range_constexpr(pipe)
            ]
            j = fx.Int32(pipe)
            while (j + fx.Int32(pipe)) <= k_cnt:
                slots_nxt = [
                    _issue_partial_8_loads(
                        p_rsrc,
                        s8_rsrc,
                        row_start + j + fx.Int32(p),
                        col_in_win,
                        lane,
                        bd_win,
                        p_dtype=p_dtype,
                        aux=p_aux,
                    )
                    for p in fx.range_constexpr(pipe)
                ]
                isa.wait_vmcnt(n_nxt_loads)
                for p in fx.range_constexpr(pipe):
                    vals = _unpack_partial_8_loads(slots_cur[p], lane, p_dtype=p_dtype)
                    for i in fx.range_constexpr(8):
                        acc[i] = acc[i] + vals[i]
                for p in fx.range_constexpr(pipe):
                    slots_cur[p] = slots_nxt[p]
                j = j + fx.Int32(pipe)
            isa.wait_vmcnt(0)
            for p in fx.range_constexpr(pipe):
                vals = _unpack_partial_8_loads(slots_cur[p], lane, p_dtype=p_dtype)
                for i in fx.range_constexpr(8):
                    acc[i] = acc[i] + vals[i]
        # Tail (< pipe partials) as one predicated batch: 1 round trip instead of k_cnt - j
        if j < k_cnt:
            slots_tail = [
                _issue_partial_8_loads(
                    p_rsrc,
                    s8_rsrc,
                    row_start + j + fx.Int32(p),
                    col_in_win,
                    lane,
                    bd_win,
                    p_dtype=p_dtype,
                    aux=p_aux,
                    valid=(j + fx.Int32(p)) < k_cnt,
                )
                for p in fx.range_constexpr(pipe - 1)
            ]
            isa.wait_vmcnt(0)
            for p in fx.range_constexpr(pipe - 1):
                vals = _unpack_partial_8_loads(slots_tail[p], lane, p_dtype=p_dtype)
                for i in fx.range_constexpr(8):
                    acc[i] = acc[i] + vals[i]
    return tuple(acc)


@flyc.jit
def _ksum_row_16_elems(
    p_rsrc,
    s8_rsrc,
    tok_part_off_va: fx.Int64,
    tok_idx: fx.Int32,
    col_in_512: fx.Int32,
    lane_mod32: fx.Int32,
    *,
    bd_win: int,
    topk: int,
    p_dtype: str,
    p_streaming_nt: bool = False,
) -> tuple[fx.Float32, ...]:
    """Runtime k-loop ksum for 1 token row (16 elems/lane) with double-buffered SW pipelining."""
    p_aux = isa.AUX_SC1_NT if p_streaming_nt else isa.AUX_NT
    row_start = fx.Int32(0)
    k_cnt = fx.Int32(0)
    if tok_part_off_va != fx.Int64(0):
        row_start = isa.agent_ld_u32(tok_part_off_va + fx.Int64(tok_idx) * fx.Int64(4))
        row_end = isa.agent_ld_u32(
            tok_part_off_va + fx.Int64(tok_idx + fx.Int32(1)) * fx.Int64(4)
        )
        k_cnt = row_end - row_start
    else:
        row_start = tok_idx * fx.Int32(topk)
        k_cnt = fx.Int32(topk)

    acc_pk = [fx.full(2, 0.0, fx.Float32)] * 8
    if k_cnt > fx.Int32(0):
        pipe = 2
        loads_per_slot = 2
        n_nxt_loads = pipe * loads_per_slot
        j = fx.Int32(0)
        if k_cnt >= fx.Int32(pipe):
            slots_cur = [
                _issue_partial_16_loads(
                    p_rsrc,
                    s8_rsrc,
                    row_start + fx.Int32(p),
                    col_in_512,
                    bd_win,
                    p_dtype=p_dtype,
                    aux=p_aux,
                )
                for p in fx.range_constexpr(pipe)
            ]
            j = fx.Int32(pipe)
            while (j + fx.Int32(pipe)) <= k_cnt:
                slots_nxt = [
                    _issue_partial_16_loads(
                        p_rsrc,
                        s8_rsrc,
                        row_start + j + fx.Int32(p),
                        col_in_512,
                        bd_win,
                        p_dtype=p_dtype,
                        aux=p_aux,
                    )
                    for p in fx.range_constexpr(pipe)
                ]
                isa.wait_vmcnt(n_nxt_loads)
                rocdl.sched_barrier(0)
                for p in fx.range_constexpr(pipe):
                    vals_pk = _unpack_partial_16_loads_pk(
                        slots_cur[p], col_in_512, p_dtype=p_dtype
                    )
                    for i in fx.range_constexpr(8):
                        acc_pk[i] = acc_pk[i] + vals_pk[i]
                for p in fx.range_constexpr(pipe):
                    slots_cur[p] = slots_nxt[p]
                j = j + fx.Int32(pipe)
            isa.wait_vmcnt(0)
            for p in fx.range_constexpr(pipe):
                vals_pk = _unpack_partial_16_loads_pk(
                    slots_cur[p], col_in_512, p_dtype=p_dtype
                )
                for i in fx.range_constexpr(8):
                    acc_pk[i] = acc_pk[i] + vals_pk[i]
        while j < k_cnt:
            raw_j = _issue_partial_16_loads(
                p_rsrc,
                s8_rsrc,
                row_start + j,
                col_in_512,
                bd_win,
                p_dtype=p_dtype,
                aux=p_aux,
            )
            isa.wait_vmcnt(0)
            vals_pk = _unpack_partial_16_loads_pk(raw_j, col_in_512, p_dtype=p_dtype)
            for i in fx.range_constexpr(8):
                acc_pk[i] = acc_pk[i] + vals_pk[i]
            j = j + fx.Int32(1)
    acc: list[fx.Float32] = []
    for i in fx.range_constexpr(8):
        acc.append(fx.Float32(acc_pk[i][0]))
        acc.append(fx.Float32(acc_pk[i][1]))
    return tuple(acc)


@flyc.jit
def _ksum_pair_16_elems(
    p_rsrc,
    s8_rsrc,
    tok_part_off_va: fx.Int64,
    t01: fx.Int32,
    t23: fx.Int32,
    col_in_512: fx.Int32,
    lane_mod32: fx.Int32,
    *,
    bd_win: int,
    topk: int,
    p_dtype: str,
    p_streaming_nt: bool = False,
    ep_size: int = 1,
) -> tuple[tuple[fx.Float32, ...], tuple[fx.Float32, ...]]:
    """Overlapped ksum for Pair 0 (t01) and Pair 1 (t23), prefetching Pair 1 across Pair 0's tail."""
    p_aux = isa.AUX_SC1_NT if p_streaming_nt else isa.AUX_NT
    row_start0 = fx.Int32(0)
    k_cnt0 = fx.Int32(0)
    row_start1 = fx.Int32(0)
    k_cnt1 = fx.Int32(0)
    if tok_part_off_va != fx.Int64(0):
        row_start0 = isa.agent_ld_u32(tok_part_off_va + fx.Int64(t01) * fx.Int64(4))
        row_end0 = isa.agent_ld_u32(
            tok_part_off_va + fx.Int64(t01 + fx.Int32(1)) * fx.Int64(4)
        )
        k_cnt0 = row_end0 - row_start0
        row_start1 = isa.agent_ld_u32(tok_part_off_va + fx.Int64(t23) * fx.Int64(4))
        row_end1 = isa.agent_ld_u32(
            tok_part_off_va + fx.Int64(t23 + fx.Int32(1)) * fx.Int64(4)
        )
        k_cnt1 = row_end1 - row_start1
    else:
        row_start0 = t01 * fx.Int32(topk)
        k_cnt0 = fx.Int32(topk)
        row_start1 = t23 * fx.Int32(topk)
        k_cnt1 = fx.Int32(topk)

    acc0 = [fx.Float32(0.0)] * 16
    acc1 = [fx.Float32(0.0)] * 16
    pipe_p1 = min(8, topk)
    use_batched_s8 = p_dtype == "fp8"
    bd_i32 = fx.Int32(bd_win)
    sc_aux = isa.AUX_SC1 if p_aux == isa.AUX_SC1_NT else isa.AUX_NONE
    lane = fx.Int32(gpu.thread_id("x")) & fx.Int32(63)
    s8_stride = (
        ((bd_i32 // fx.Int32(cl.MX_SCALE_GROUP)) + fx.Int32(15))
        // fx.Int32(16)
        * fx.Int32(16)
    )
    s8_r_off = lane_mod32 >> fx.Int32(2)
    s8_dw_off = (lane_mod32 & fx.Int32(3)) << fx.Int32(2)
    s8_bperm_base = ((lane & fx.Int32(32)) + (lane_mod32 >> fx.Int32(3))) << fx.Int32(2)
    s8_shift = ((lane_mod32 >> fx.Int32(1)) & fx.Int32(3)) << fx.Int32(3)

    def _issue_p1_batch(row_base: fx.Int32, b_sz: int):
        if fx.const_expr(use_batched_s8):
            p_v4s = [
                isa.buf_load_v4i32(
                    p_rsrc,
                    (row_base + fx.Int32(p)) * bd_i32 + col_in_512,
                    0,
                    aux=p_aux,
                )
                for p in fx.range_constexpr(b_sz)
            ]
            s8_col_b = (col_in_512 >> fx.Int32(9)) << fx.Int32(4)
            s8_voff = (
                (s8_r_off < fx.Int32(b_sz)).select(
                    (row_base + s8_r_off) * s8_stride + s8_col_b + s8_dw_off,
                    fx.Int32(cl.DROP_OFF),
                )
                if fx.const_expr(b_sz < 8)
                else ((row_base + s8_r_off) * s8_stride + s8_col_b + s8_dw_off)
            )
            s8_b = isa.buf_load_i32(s8_rsrc, s8_voff, 0, aux=sc_aux)
            return p_v4s, s8_b
        slots_bf = [
            _issue_partial_16_loads(
                p_rsrc,
                s8_rsrc,
                row_base + fx.Int32(p),
                col_in_512,
                bd_win,
                p_dtype=p_dtype,
                aux=p_aux,
            )
            for p in fx.range_constexpr(b_sz)
        ]
        return slots_bf, fx.Int32(0)

    def _accum_p1_batch(acc_pk, p_slots, s8_in: fx.Int32, b_sz: int):
        out_pk = [acc_pk[i] for i in fx.range_constexpr(8)]
        if fx.const_expr(use_batched_s8):
            sc_q = [
                fx.Int32(
                    rocdl.ds_bpermute(
                        T.i32,
                        (s8_bperm_base + fx.Int32(p * 16)).ir_value(),
                        s8_in.ir_value(),
                    )
                )
                for p in fx.range_constexpr(2)
            ]
            for p in fx.range_constexpr(b_sz):
                sc_dw_p = sc_q[p & 1]
                if fx.const_expr(p + 2 < b_sz):
                    sc_q[p & 1] = fx.Int32(
                        rocdl.ds_bpermute(
                            T.i32,
                            (s8_bperm_base + fx.Int32((p + 2) * 16)).ir_value(),
                            s8_in.ir_value(),
                        )
                    )
                e8m0 = (sc_dw_p >> s8_shift) & fx.Int32(0xFF)
                sc = (e8m0 << fx.Int32(23)).bitcast(fx.Float32).ir_value()
                v4 = p_slots[p]
                for i in fx.range_constexpr(4):
                    w = fx.Int32(v4[i]).ir_value()
                    v_lo = fx.Vector(
                        rocdl.cvt_scalef32_pk_f32_fp8(T.vec(2, T.f32), w, sc, False)
                    )
                    v_hi = fx.Vector(
                        rocdl.cvt_scalef32_pk_f32_fp8(T.vec(2, T.f32), w, sc, True)
                    )
                    out_pk[2 * i] = out_pk[2 * i] + v_lo
                    out_pk[2 * i + 1] = out_pk[2 * i + 1] + v_hi
            return out_pk
        for p in fx.range_constexpr(b_sz):
            vals_pk = _unpack_partial_16_loads_pk(
                p_slots[p], col_in_512, p_dtype=p_dtype
            )
            for i in fx.range_constexpr(8):
                out_pk[i] = out_pk[i] + vals_pk[i]
        return out_pk

    def _run_pair_batched(b_sz: int):
        n_nxt_b = (b_sz + 1) if use_batched_s8 else (b_sz * 2)
        acc0_pk = [fx.full(2, 0.0, fx.Float32)] * 8
        acc1_pk = [fx.full(2, 0.0, fx.Float32)] * 8
        p_cur, s8_cur = _issue_p1_batch(row_start0, b_sz)
        j0 = fx.Int32(b_sz)
        while (j0 + fx.Int32(b_sz)) <= k_cnt0:
            p_nxt, s8_nxt = _issue_p1_batch(row_start0 + j0, b_sz)
            rocdl.sched_barrier(0)
            isa.wait_vmcnt(n_nxt_b)
            rocdl.sched_barrier(0)
            res0_pk = _accum_p1_batch(acc0_pk, p_cur, s8_cur, b_sz)
            for i in fx.range_constexpr(8):
                acc0_pk[i] = res0_pk[i]
            for p in fx.range_constexpr(b_sz):
                p_cur[p] = p_nxt[p]
            s8_cur = s8_nxt
            j0 = j0 + fx.Int32(b_sz)

        # Prefetch Pair 1's first `b_sz` slots while unpacking Pair 0's final `b_sz` slots
        p_p1, s8_p1 = _issue_p1_batch(row_start1, b_sz)
        rocdl.sched_barrier(0)
        isa.wait_vmcnt(n_nxt_b)
        rocdl.sched_barrier(0)
        res0_pk = _accum_p1_batch(acc0_pk, p_cur, s8_cur, b_sz)
        for i in fx.range_constexpr(8):
            acc0_pk[i] = res0_pk[i]
        while j0 < k_cnt0:
            raw_j0 = _issue_partial_16_loads(
                p_rsrc,
                s8_rsrc,
                row_start0 + j0,
                col_in_512,
                bd_win,
                p_dtype=p_dtype,
                aux=p_aux,
            )
            isa.wait_vmcnt(0)
            vals_pk = _unpack_partial_16_loads_pk(raw_j0, col_in_512, p_dtype=p_dtype)
            for i in fx.range_constexpr(8):
                acc0_pk[i] = acc0_pk[i] + vals_pk[i]
            j0 = j0 + fx.Int32(1)

        # Pair 1 main loop (starts with p_p1 already in flight)
        j1 = fx.Int32(b_sz)
        while (j1 + fx.Int32(b_sz)) <= k_cnt1:
            p_nxt, s8_nxt = _issue_p1_batch(row_start1 + j1, b_sz)
            rocdl.sched_barrier(0)
            isa.wait_vmcnt(n_nxt_b)
            rocdl.sched_barrier(0)
            res1_pk = _accum_p1_batch(acc1_pk, p_p1, s8_p1, b_sz)
            for i in fx.range_constexpr(8):
                acc1_pk[i] = res1_pk[i]
            for p in fx.range_constexpr(b_sz):
                p_p1[p] = p_nxt[p]
            s8_p1 = s8_nxt
            j1 = j1 + fx.Int32(b_sz)
        isa.wait_vmcnt(0)
        rocdl.sched_barrier(0)
        res1_pk = _accum_p1_batch(acc1_pk, p_p1, s8_p1, b_sz)
        for i in fx.range_constexpr(8):
            acc1_pk[i] = res1_pk[i]
        while j1 < k_cnt1:
            raw_j1 = _issue_partial_16_loads(
                p_rsrc,
                s8_rsrc,
                row_start1 + j1,
                col_in_512,
                bd_win,
                p_dtype=p_dtype,
                aux=p_aux,
            )
            isa.wait_vmcnt(0)
            vals_pk = _unpack_partial_16_loads_pk(raw_j1, col_in_512, p_dtype=p_dtype)
            for i in fx.range_constexpr(8):
                acc1_pk[i] = acc1_pk[i] + vals_pk[i]
            j1 = j1 + fx.Int32(1)
        out0 = [fx.Float32(0.0)] * 16
        out1 = [fx.Float32(0.0)] * 16
        for i in fx.range_constexpr(8):
            out0[2 * i] = fx.Float32(acc0_pk[i][0])
            out0[2 * i + 1] = fx.Float32(acc0_pk[i][1])
            out1[2 * i] = fx.Float32(acc1_pk[i][0])
            out1[2 * i + 1] = fx.Float32(acc1_pk[i][1])
        return out0, out1

    def _issue_masked_16_loads(row_idx: fx.Int32, valid):
        if fx.const_expr(p_dtype == "fp8"):
            voff_p = valid.select(row_idx * bd_i32 + col_in_512, fx.Int32(cl.DROP_OFF))
            v4 = isa.buf_load_v4i32(p_rsrc, voff_p, 0, aux=p_aux)
            sc_byte_idx = col_in_512 >> fx.Int32(5)
            voff_s8 = valid.select(
                row_idx * s8_stride + (sc_byte_idx >> fx.Int32(2)) * fx.Int32(4),
                fx.Int32(cl.DROP_OFF),
            )
            sc_dw = isa.buf_load_i32(s8_rsrc, voff_s8, 0, aux=sc_aux)
            return (v4, sc_dw)
        voff_p_base = row_idx * (bd_i32 * fx.Int32(2)) + col_in_512 * fx.Int32(2)
        voff_a = valid.select(voff_p_base, fx.Int32(cl.DROP_OFF))
        voff_b = valid.select(voff_p_base + fx.Int32(16), fx.Int32(cl.DROP_OFF))
        v4a = isa.buf_load_v4i32(p_rsrc, voff_a, 0, aux=p_aux)
        v4b = isa.buf_load_v4i32(p_rsrc, voff_b, 0, aux=p_aux)
        return (v4a, v4b)

    def _run_pair_branchfree_fallback():
        acc0_pk = [fx.full(2, 0.0, fx.Float32)] * 8
        acc1_pk = [fx.full(2, 0.0, fx.Float32)] * 8
        n_unroll = 2 if topk >= 2 else 1
        r0_slots = [
            _issue_masked_16_loads(row_start0 + fx.Int32(j), fx.Int32(j) < k_cnt0)
            for j in fx.range_constexpr(n_unroll)
        ]
        r1_slots = [
            _issue_masked_16_loads(row_start1 + fx.Int32(j), fx.Int32(j) < k_cnt1)
            for j in fx.range_constexpr(n_unroll)
        ]
        isa.wait_vmcnt(0)
        rocdl.sched_barrier(0)
        for j in fx.range_constexpr(n_unroll):
            vals0_pk = _unpack_partial_16_loads_pk(
                r0_slots[j], col_in_512, p_dtype=p_dtype
            )
            for i in fx.range_constexpr(8):
                acc0_pk[i] = acc0_pk[i] + vals0_pk[i]
        for j in fx.range_constexpr(n_unroll):
            vals1_pk = _unpack_partial_16_loads_pk(
                r1_slots[j], col_in_512, p_dtype=p_dtype
            )
            for i in fx.range_constexpr(8):
                acc1_pk[i] = acc1_pk[i] + vals1_pk[i]

        if fx.const_expr(topk > n_unroll):
            j0 = fx.Int32(n_unroll)
            while j0 < k_cnt0:
                raw_j0 = _issue_partial_16_loads(
                    p_rsrc,
                    s8_rsrc,
                    row_start0 + j0,
                    col_in_512,
                    bd_win,
                    p_dtype=p_dtype,
                    aux=p_aux,
                )
                isa.wait_vmcnt(0)
                vals_pk = _unpack_partial_16_loads_pk(
                    raw_j0, col_in_512, p_dtype=p_dtype
                )
                for i in fx.range_constexpr(8):
                    acc0_pk[i] = acc0_pk[i] + vals_pk[i]
                j0 = j0 + fx.Int32(1)
            j1 = fx.Int32(n_unroll)
            while j1 < k_cnt1:
                raw_j1 = _issue_partial_16_loads(
                    p_rsrc,
                    s8_rsrc,
                    row_start1 + j1,
                    col_in_512,
                    bd_win,
                    p_dtype=p_dtype,
                    aux=p_aux,
                )
                isa.wait_vmcnt(0)
                vals_pk = _unpack_partial_16_loads_pk(
                    raw_j1, col_in_512, p_dtype=p_dtype
                )
                for i in fx.range_constexpr(8):
                    acc1_pk[i] = acc1_pk[i] + vals_pk[i]
                j1 = j1 + fx.Int32(1)

        out0 = [fx.Float32(0.0)] * 16
        out1 = [fx.Float32(0.0)] * 16
        for i in fx.range_constexpr(8):
            out0[2 * i] = fx.Float32(acc0_pk[i][0])
            out0[2 * i + 1] = fx.Float32(acc0_pk[i][1])
            out1[2 * i] = fx.Float32(acc1_pk[i][0])
            out1[2 * i + 1] = fx.Float32(acc1_pk[i][1])
        return out0, out1

    if fx.const_expr(pipe_p1 >= 2):
        if (k_cnt0 >= fx.Int32(pipe_p1)) & (k_cnt1 >= fx.Int32(pipe_p1)):
            acc0, acc1 = _run_pair_batched(pipe_p1)
        elif fx.const_expr(ep_size > 1 and pipe_p1 > 2):
            if (k_cnt0 >= fx.Int32(3)) & (k_cnt1 >= fx.Int32(3)):
                acc0, acc1 = _run_pair_batched(2)
            else:
                acc0, acc1 = _run_pair_branchfree_fallback()
        else:
            acc0, acc1 = _run_pair_branchfree_fallback()
    else:
        acc0, acc1 = _run_pair_branchfree_fallback()
    return tuple(acc0), tuple(acc1)


# ---------------------------------------------------------------------------
# Transport Helpers (Direct CU Push, 2D SDMA, 1D COND_EXE, TP2 Relay)
# ---------------------------------------------------------------------------
@flyc.jit
def _trigger_band_transport(
    *,
    peer_rank: fx.Int32,
    rank_i32: fx.Int32,
    win_idx_i32: fx.Int32,
    epoch_i32: fx.Int32,
    l_rows_unit: fx.Int32,
    t_act_unit: fx.Int32,
    use_cu_push: bool,
    send_band_va: fx.Int64,
    peer_ipc_va: fx.Int64,
    ipc_me_va: fx.Int64,
    handles_va: fx.Int64,
    comb_inbox_slot_off: fx.Int64,
    col_off_i32: fx.Int32,
    l_rows_i32: fx.Int32,
    relay_bounce_tab_va: fx.Int64,
    relay_poll_tab_va: fx.Int64,
    cfg: CombineEpiConfig,
    rect_x_i32: fx.Int32 | int | None = None,
    row_start_u_i32: fx.Int32 | int = 0,
    row_count_u_i32: fx.Int32 | None = None,
    flag_sub_idx_i32: fx.Int32 | None = None,
) -> None:
    """Fire peer transport (or CU-push completion flag) for remote band `peer_rank`."""
    slot = epoch_i32 & fx.Int32(1)
    epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
    rect_x_rt = fx.Int32(cfg.rect_x) if rect_x_i32 is None else fx.Int32(rect_x_i32)
    eff_sub_idx = (
        win_idx_i32 if flag_sub_idx_i32 is None else fx.Int32(flag_sub_idx_i32)
    )
    flag_off = (
        fx.Int64(cl.PH_COMB_1HOP) * fx.Int64(cl.MAX_IPC_SUB_IDX) + fx.Int64(eff_sub_idx)
    ) * fx.Int64(cl.MAX_WORLD_RANKS * 8) + fx.Int64(rank_i32) * fx.Int64(8)
    peer_flag_va = peer_ipc_va + flag_off

    if use_cu_push:
        isa.wait_vmcnt(0)
        isa.sys_st_u64(peer_flag_va, epoch_u64)
        isa.wait_vmcnt(0)
    else:
        if fx.const_expr(cfg.dense_combine):
            if fx.const_expr(cfg.world == 2 and cfg.tp2_relays > 0):
                n_stripes = 1 + cfg.tp2_relays
                stripe_rows = (l_rows_unit + fx.Int32(n_stripes - 1)) // fx.Int32(
                    n_stripes
                )
                # Stripe 0 direct on q_row = peer_rank -> dst_flag(PH_COMB_1HOP, win_idx)
                s0_rows = _i32_min(stripe_rows, l_rows_unit)
                if s0_rows > fx.Int32(0):
                    dst_inbox_va_0 = (
                        peer_ipc_va
                        + comb_inbox_slot_off
                        + fx.Int64(rank_i32)
                        * fx.Int64(l_rows_unit)
                        * fx.Int64(cfg.d_wire_pitch)
                        + fx.Int64(col_off_i32 // 512) * fx.Int64(cfg.wire_unit_bytes)
                    )
                    sdma.sdma_put_2d_subwin(
                        handles_va,
                        peer_rank,
                        send_band_va,
                        fx.Int32(cfg.rect_x),
                        dst_inbox_va_0,
                        fx.Int32(cfg.d_wire_pitch),
                        fx.Int32(cfg.rect_x),
                        s0_rows,
                        peer_flag_va,
                        epoch_u64,
                    )
                # Stripes 1..R via Relay r bounce buffer on q_row = 8 + r - 1
                for r_idx in fx.range_constexpr(1, n_stripes):
                    row_start = fx.Int32(r_idx) * stripe_rows
                    rem = l_rows_unit - row_start
                    sr = (rem > fx.Int32(0)).select(
                        _i32_min(rem, stripe_rows), fx.Int32(0)
                    )
                    if sr > fx.Int32(0):
                        q_relay = fx.Int32(8 + r_idx - 1)
                        bounce_base_va = isa.agent_ld_u64(
                            relay_bounce_tab_va + fx.Int64((r_idx - 1) * 8)
                        )
                        poll_base_va = isa.agent_ld_u64(
                            relay_poll_tab_va + fx.Int64((r_idx - 1) * 8)
                        )
                        slot_idx = (
                            fx.Int64(slot) * fx.Int64(2) + fx.Int64(rank_i32)
                        ) * fx.Int64(cfg.n_win) + fx.Int64(win_idx_i32)
                        slot_off = (
                            slot_idx * fx.Int64(stripe_rows) * fx.Int64(cfg.rect_x)
                        )
                        poll_off = slot_idx * fx.Int64(8)
                        src_s = send_band_va + fx.Int64(row_start) * fx.Int64(
                            cfg.rect_x
                        )
                        sdma.sdma_put_1d(
                            handles_va,
                            q_relay,
                            src_s,
                            bounce_base_va + slot_off,
                            sr * fx.Int32(cfg.rect_x),
                            poll_base_va + poll_off,
                            epoch_u64,
                        )
            else:
                eff_row_start_u = fx.Int32(row_start_u_i32)
                eff_rows_u = (
                    l_rows_unit
                    if row_count_u_i32 is None
                    else fx.Int32(row_count_u_i32)
                )
                if eff_rows_u > fx.Int32(0):
                    src_sub_va = send_band_va + fx.Int64(eff_row_start_u) * fx.Int64(
                        rect_x_rt
                    )
                    dst_inbox_va = (
                        peer_ipc_va
                        + comb_inbox_slot_off
                        + (
                            fx.Int64(rank_i32) * fx.Int64(l_rows_unit)
                            + fx.Int64(eff_row_start_u)
                        )
                        * fx.Int64(cfg.d_wire_pitch)
                        + fx.Int64(col_off_i32 // 512) * fx.Int64(cfg.wire_unit_bytes)
                    )
                    sdma.sdma_put_2d_subwin(
                        handles_va,
                        peer_rank,
                        src_sub_va,
                        rect_x_rt,
                        dst_inbox_va,
                        fx.Int32(cfg.d_wire_pitch),
                        rect_x_rt,
                        eff_rows_u,
                        peer_flag_va,
                        epoch_u64,
                    )
                else:
                    isa.sys_st_u64(peer_flag_va, epoch_u64)
                    isa.wait_vmcnt(0)
        else:
            nbytes_b = t_act_unit * rect_x_rt
            sparse_win_base = (
                fx.Int64(col_off_i32 // 512)
                * fx.Int64(cfg.world)
                * fx.Int64(l_rows_unit)
                * fx.Int64(cfg.wire_unit_bytes)
            )
            dst_inbox_va = (
                peer_ipc_va
                + comb_inbox_slot_off
                + sparse_win_base
                + fx.Int64(rank_i32) * fx.Int64(l_rows_unit) * fx.Int64(rect_x_rt)
            )
            cond_off = fx.Int64(cl.IPC_COND_FLAGS_BASE) + (
                (fx.Int64(slot) * fx.Int64(8) + fx.Int64(peer_rank))
                * fx.Int64(cl.MAX_IPC_SUB_IDX)
                + fx.Int64(win_idx_i32)
            ) * fx.Int64(4)
            sdma.sdma_put_1d(
                handles_va,
                peer_rank,
                send_band_va,
                dst_inbox_va,
                nbytes_b,
                peer_flag_va,
                epoch_u64,
                cond_flag_va=ipc_me_va + cond_off,
            )


# ---------------------------------------------------------------------------
# WP-D Public Device Emitters
# ---------------------------------------------------------------------------
@flyc.jit
def emit_ksum_and_send_win_8w(
    lds_base_i32: fx.Int32,
    p_in_va: fx.Int64,
    s8_in_va: fx.Int64,
    tok_part_off_va: fx.Int64,
    disp_recv_order_va: fx.Int64,
    disp_peer_counts_va: fx.Int64,
    send_buf_va: fx.Int64,
    ipc_me_va: fx.Int64,
    peer_ipc_tab_va: fx.Int64,
    handles_va: fx.Int64,
    ctrl_va: fx.Int64,
    err_va: fx.Int64,
    win_idx_i32: fx.Int32,
    col_off_i32: fx.Int32,
    t_global_i32: fx.Int32,
    l_rows_i32: fx.Int32,
    rank_i32: fx.Int32,
    epoch_i32: fx.Int32,
    *,
    cfg: CombineEpiConfig,
    comb_slot0_off: fx.Int64 | int = cl.FLAG_REGION_BYTES,
    comb_slot_bytes: fx.Int64 | int | None = None,
    valid_rows_per_rank_i32: fx.Int32 | int = -1,
    relay_bounce_tab_va: fx.Int64 | int = 0,
    relay_poll_tab_va: fx.Int64 | int = 0,
    bd_win_i32: fx.Int32 | int | None = None,
    active_wg_id_i32: fx.Int32 | None = None,
    active_num_wgs_i32: fx.Int32 | None = None,
    row_start_i32: fx.Int32 | None = None,
    row_end_i32: fx.Int32 | None = None,
    band_idx_i32: fx.Int32 | None = None,
) -> None:
    """Wave-independent ksum + wire encode + per-band immediate transport for one window."""
    del err_va
    tid = fx.Int32(gpu.thread_id("x"))
    wg_x = fx.Int32(gpu.block_id("x"))
    grid_x = fx.Int32(gpu.grid_dim.x)
    eff_wg = wg_x if active_wg_id_i32 is None else fx.Int32(active_wg_id_i32)
    eff_num_wgs = grid_x if active_num_wgs_i32 is None else fx.Int32(active_num_wgs_i32)
    wave_in_wg = tid // fx.Int32(64)
    lane = tid % fx.Int32(64)
    total_waves = eff_num_wgs * fx.Int32(cl.WAVES_PER_WG)
    global_wave = wave_in_wg * eff_num_wgs + eff_wg
    bd_rt = fx.Int32(cfg.bd_win) if bd_win_i32 is None else fx.Int32(bd_win_i32)
    n_unit_cols_rt = bd_rt // fx.Int32(512)
    rect_x_rt = n_unit_cols_rt * fx.Int32(cfg.wire_unit_bytes)
    s8_stride_rt = (
        ((bd_rt // fx.Int32(cl.MX_SCALE_GROUP)) + fx.Int32(15))
        // fx.Int32(16)
        * fx.Int32(16)
    )

    slot = epoch_i32 & fx.Int32(1)
    ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(cl.CTRL_WORDS_PER_SLOT * 4)
    l_rows_unit = l_rows_i32 // fx.Int32(cfg.wire_unit_rows)
    eff_valid_per_rank = (
        (fx.Int32(valid_rows_per_rank_i32) >= fx.Int32(0)).select(
            fx.Int32(valid_rows_per_rank_i32), l_rows_i32
        )
        if cfg.input_sp
        else l_rows_i32
    )

    if fx.const_expr(comb_slot_bytes is None):
        raw_slot_bytes = (
            fx.Int64(cfg.world) * fx.Int64(l_rows_unit) * fx.Int64(cfg.d_wire_pitch)
        )
        eff_comb_slot_bytes = (
            (raw_slot_bytes + fx.Int64(4095)) // fx.Int64(4096)
        ) * fx.Int64(4096)
    else:
        eff_comb_slot_bytes = fx.Int64(comb_slot_bytes)

    lds_wave_base = lds_base_i32 + wave_in_wg * fx.Int32(_INT4_LDS_STRIDE_PER_WAVE)
    trig_mask = fx.Int32(0)
    has_row_band = (row_start_i32 is not None) and (row_end_i32 is not None)
    if fx.const_expr(has_row_band):
        b_start_u = fx.Int32(row_start_i32) // fx.Int32(cfg.wire_unit_rows)
        b_end_u = (
            fx.Int32(row_end_i32) + fx.Int32(cfg.wire_unit_rows - 1)
        ) // fx.Int32(cfg.wire_unit_rows)
        b_rows_u = (b_end_u > b_start_u).select(b_end_u - b_start_u, fx.Int32(0))
    else:
        b_start_u = fx.Int32(0)
        b_rows_u = l_rows_unit

    step = fx.Int32(0)
    while step < fx.Int32(cfg.world):
        if fx.const_expr(cfg.world > 1):
            b = (rank_i32 + fx.Int32(1) + step) % fx.Int32(cfg.world)
        else:
            b = fx.Int32(0)

        is_self = b == rank_i32
        if fx.const_expr(cfg.dense_combine):
            t_act = l_rows_i32
            t_act_unit = b_rows_u if fx.const_expr(has_row_band) else l_rows_unit
        else:
            t_act = isa.agent_ld_u32(disp_peer_counts_va + fx.Int64(b) * fx.Int64(4))
            t_act_unit = (t_act + fx.Int32(cfg.wire_unit_rows - 1)) // fx.Int32(
                cfg.wire_unit_rows
            )

        chunks_for_b = t_act_unit * n_unit_cols_rt
        if fx.const_expr(cfg.world <= 1 or cfg.force_sdma or cfg.tp2_relays > 0):
            use_cu_push_i32 = fx.Int32(0)
        else:
            max_pkt_bytes = cl.CU_PUSH_MAX_PHASE_BYTES // ((cfg.world - 1) * cfg.n_win)
            use_cu_push_i32 = (
                (t_act_unit * rect_x_rt) <= fx.Int32(max_pkt_bytes)
            ).select(fx.Int32(1), fx.Int32(0))

        need_trigger = fx.Int32(0)
        if fx.const_expr(band_idx_i32 is not None):
            done_va = ctrl_slot_va + (
                fx.Int64(cl.CTRL_COMB_BAND_DONE_BASE)
                + fx.Int64(band_idx_i32) * fx.Int64(8)
                + fx.Int64(step)
            ) * fx.Int64(4)
        else:
            done_va = ctrl_slot_va + (
                fx.Int64(cl.CTRL_BAND_ENC_DONE_BASE)
                + (
                    (fx.Int64(win_idx_i32) & fx.Int64(15)) * fx.Int64(8)
                    + fx.Int64(step)
                )
                * fx.Int64(32)
            ) * fx.Int64(4)

        if chunks_for_b == fx.Int32(0):
            if (cfg.world > 1) and (~is_self) & (global_wave == fx.Int32(0)) & (
                lane == fx.Int32(0)
            ):
                need_trigger = fx.Int32(1)
        else:
            comb_inbox_slot_off = (
                fx.Int64(comb_slot0_off) + fx.Int64(slot) * eff_comb_slot_bytes
            )
            dst_base_va = fx.Int64(0)
            dst_pitch = fx.Int32(0)
            dst_aux = isa.AUX_SYS
            if is_self:
                if fx.const_expr(cfg.dense_combine):
                    dst_base_va = (
                        ipc_me_va
                        + comb_inbox_slot_off
                        + fx.Int64(rank_i32)
                        * fx.Int64(l_rows_unit)
                        * fx.Int64(cfg.d_wire_pitch)
                        + fx.Int64(col_off_i32 // 512) * fx.Int64(cfg.wire_unit_bytes)
                    )
                    dst_pitch = fx.Int32(cfg.d_wire_pitch)
                else:
                    sparse_win_base_s = (
                        fx.Int64(col_off_i32 // 512)
                        * fx.Int64(cfg.world)
                        * fx.Int64(l_rows_unit)
                        * fx.Int64(cfg.wire_unit_bytes)
                    )
                    dst_base_va = (
                        ipc_me_va
                        + comb_inbox_slot_off
                        + sparse_win_base_s
                        + fx.Int64(rank_i32)
                        * fx.Int64(l_rows_unit)
                        * fx.Int64(rect_x_rt)
                    )
                    dst_pitch = rect_x_rt
            elif use_cu_push_i32 != fx.Int32(0):
                peer_ipc_va_k = isa.agent_ld_u64(
                    peer_ipc_tab_va + fx.Int64(b) * fx.Int64(8)
                )
                if fx.const_expr(cfg.dense_combine):
                    dst_base_va = (
                        peer_ipc_va_k
                        + comb_inbox_slot_off
                        + fx.Int64(rank_i32)
                        * fx.Int64(l_rows_unit)
                        * fx.Int64(cfg.d_wire_pitch)
                        + fx.Int64(col_off_i32 // 512) * fx.Int64(cfg.wire_unit_bytes)
                    )
                    dst_pitch = fx.Int32(cfg.d_wire_pitch)
                else:
                    sparse_win_base_p = (
                        fx.Int64(col_off_i32 // 512)
                        * fx.Int64(cfg.world)
                        * fx.Int64(l_rows_unit)
                        * fx.Int64(cfg.wire_unit_bytes)
                    )
                    dst_base_va = (
                        peer_ipc_va_k
                        + comb_inbox_slot_off
                        + sparse_win_base_p
                        + fx.Int64(rank_i32)
                        * fx.Int64(l_rows_unit)
                        * fx.Int64(rect_x_rt)
                    )
                    dst_pitch = rect_x_rt
            else:
                dst_base_va = send_buf_va + fx.Int64(b) * fx.Int64(
                    l_rows_unit
                ) * fx.Int64(rect_x_rt)
                dst_pitch = rect_x_rt

            p_rsrc = isa.buf_rsrc(p_in_va, 0x7FFFF000)
            s8_rsrc = (
                isa.buf_rsrc(s8_in_va, 0x7FFFF000) if cfg.p_dtype == "fp8" else p_rsrc
            )
            dst_rsrc = isa.buf_rsrc(dst_base_va, 0x7FFFF000)
            # Zero-atomic static wave assignment rotated per (win, peer) so all windows & peers run in parallel across all CUs
            shift = (
                (win_idx_i32 * fx.Int32(cfg.world) + step) * chunks_for_b
            ) % total_waves
            c_idx = (global_wave >= shift).select(
                global_wave - shift, global_wave + total_waves - shift
            )
            c_done = fx.Int32(0)
            while c_idx < chunks_for_b:
                if fx.const_expr(True):
                    unit_row = b_start_u + (c_idx // n_unit_cols_rt)
                    unit_col = c_idx % n_unit_cols_rt
                    col_in_win = unit_col * fx.Int32(512)
                    dst_soff = unit_row * fx.Int32(dst_pitch) + unit_col * fx.Int32(
                        cfg.wire_unit_bytes
                    )

                    if fx.const_expr(cfg.wire_format == "int4"):
                        lane_mod32 = lane & fx.Int32(31)
                        col_in_512 = col_in_win + lane_mod32 * fx.Int32(16)
                        is_hi_pair = lane >= fx.Int32(32)
                        acc0 = [fx.Float32(0.0)] * 16
                        acc1 = [fx.Float32(0.0)] * 16

                        # Pair 0 (rows 0, 1) and Pair 1 (rows 2, 3) indices
                        r_sub01 = is_hi_pair.select(fx.Int32(1), fx.Int32(0))
                        row01 = unit_row * fx.Int32(4) + r_sub01
                        r_sub23 = is_hi_pair.select(fx.Int32(3), fx.Int32(2))
                        row23 = unit_row * fx.Int32(4) + r_sub23
                        if fx.const_expr(cfg.dense_combine):
                            t01 = b * l_rows_i32 + row01
                            v01 = (
                                row01 < eff_valid_per_rank
                                if cfg.input_sp
                                else t01 < t_global_i32
                            )
                            t23 = b * l_rows_i32 + row23
                            v23 = (
                                row23 < eff_valid_per_rank
                                if cfg.input_sp
                                else t23 < t_global_i32
                            )
                        else:
                            v01 = row01 < t_act
                            t01 = (
                                isa.agent_ld_u32(
                                    disp_recv_order_va
                                    + (
                                        fx.Int64(b) * fx.Int64(l_rows_i32)
                                        + fx.Int64(row01)
                                    )
                                    * fx.Int64(4)
                                )
                                if v01
                                else fx.Int32(0)
                            )
                            v23 = row23 < t_act
                            t23 = (
                                isa.agent_ld_u32(
                                    disp_recv_order_va
                                    + (
                                        fx.Int64(b) * fx.Int64(l_rows_i32)
                                        + fx.Int64(row23)
                                    )
                                    * fx.Int64(4)
                                )
                                if v23
                                else fx.Int32(0)
                            )
                        if v01 & v23:
                            a0_t, a1_t = _ksum_pair_16_elems(
                                p_rsrc,
                                s8_rsrc,
                                tok_part_off_va,
                                t01,
                                t23,
                                col_in_512,
                                lane_mod32,
                                bd_win=bd_rt,
                                topk=cfg.topk,
                                p_dtype=cfg.p_dtype,
                                p_streaming_nt=cfg.p_streaming_nt,
                                ep_size=cfg.ep_size,
                            )
                            acc0 = list(a0_t)
                            acc1 = list(a1_t)
                        else:
                            if v01:
                                acc0 = list(
                                    _ksum_row_16_elems(
                                        p_rsrc,
                                        s8_rsrc,
                                        tok_part_off_va,
                                        t01,
                                        col_in_512,
                                        lane_mod32,
                                        bd_win=bd_rt,
                                        topk=cfg.topk,
                                        p_dtype=cfg.p_dtype,
                                        p_streaming_nt=cfg.p_streaming_nt,
                                    )
                                )
                            if v23:
                                acc1 = list(
                                    _ksum_row_16_elems(
                                        p_rsrc,
                                        s8_rsrc,
                                        tok_part_off_va,
                                        t23,
                                        col_in_512,
                                        lane_mod32,
                                        bd_win=bd_rt,
                                        topk=cfg.topk,
                                        p_dtype=cfg.p_dtype,
                                        p_streaming_nt=cfg.p_streaming_nt,
                                    )
                                )

                        _encode_int4_block_to_dst(
                            tuple(acc0),
                            tuple(acc1),
                            lane,
                            lds_wave_base,
                            dst_rsrc,
                            dst_soff,
                            aux=dst_aux,
                        )
                    else:
                        # 1 row x 512 cols (mxfp8 or bf16)
                        if fx.const_expr(cfg.dense_combine):
                            t_tok = b * l_rows_i32 + unit_row
                            v_tok = (
                                unit_row < eff_valid_per_rank
                                if cfg.input_sp
                                else t_tok < t_global_i32
                            )
                        else:
                            v_tok = unit_row < t_act
                            t_tok = (
                                isa.agent_ld_u32(
                                    disp_recv_order_va
                                    + (
                                        fx.Int64(b) * fx.Int64(l_rows_i32)
                                        + fx.Int64(unit_row)
                                    )
                                    * fx.Int64(4)
                                )
                                if v_tok
                                else fx.Int32(0)
                            )

                        # Direct-copy fast path for k_cnt == 1 when (p_dtype, wire_format) matches
                        did_fast = fx.Int32(0)
                        fast_cfg = (
                            cfg.p_dtype == "fp8" and cfg.wire_format == "mxfp8"
                        ) or (cfg.p_dtype == "bf16" and cfg.wire_format == "bf16")
                        rs_pre = fx.Int32(0)
                        kc_pre = fx.Int32(0)
                        if fx.const_expr(fast_cfg):  # noqa: SIM102
                            if v_tok & (tok_part_off_va != fx.Int64(0)):
                                rs = isa.agent_ld_u32(
                                    tok_part_off_va + fx.Int64(t_tok) * fx.Int64(4)
                                )
                                re_ = isa.agent_ld_u32(
                                    tok_part_off_va
                                    + fx.Int64(t_tok + fx.Int32(1)) * fx.Int64(4)
                                )
                                rs_pre = rs
                                kc_pre = re_ - rs
                                if (re_ - rs) == fx.Int32(1):
                                    if fx.const_expr(cfg.p_dtype == "bf16"):
                                        voff_cp = rs * (bd_rt * fx.Int32(2)) + (
                                            col_in_win + lane * fx.Int32(8)
                                        ) * fx.Int32(2)
                                        v4_cp = isa.buf_load_v4i32(
                                            p_rsrc,
                                            voff_cp,
                                            0,
                                            aux=isa.AUX_SC1_NT,
                                        )
                                        isa.wait_vmcnt(0)
                                        isa.buf_store_v4i32(
                                            v4_cp,
                                            dst_rsrc,
                                            lane * fx.Int32(16),
                                            dst_soff,
                                            aux=dst_aux,
                                        )
                                    else:
                                        ro = rs * bd_rt
                                        voff_cp = ro + col_in_win + lane * fx.Int32(8)
                                        w0_cp = isa.buf_load_i32(
                                            p_rsrc,
                                            voff_cp,
                                            0,
                                            aux=isa.AUX_SC1_NT,
                                        )
                                        w1_cp = isa.buf_load_i32(
                                            p_rsrc,
                                            voff_cp + fx.Int32(4),
                                            0,
                                            aux=isa.AUX_SC1_NT,
                                        )
                                        if lane < fx.Int32(4):
                                            voff_sc = (
                                                rs * s8_stride_rt
                                                + (col_in_win >> fx.Int32(5))
                                                + lane * fx.Int32(4)
                                            )
                                            sc_cp = isa.buf_load_i32(
                                                s8_rsrc,
                                                voff_sc,
                                                0,
                                                aux=isa.AUX_SC1_NT,
                                            )
                                            isa.wait_vmcnt(0)
                                            isa.buf_store_i32(
                                                sc_cp,
                                                dst_rsrc,
                                                fx.Int32(512) + lane * fx.Int32(4),
                                                dst_soff,
                                                aux=dst_aux,
                                            )
                                        else:
                                            isa.wait_vmcnt(0)
                                        isa.buf_store_i32(
                                            w0_cp,
                                            dst_rsrc,
                                            lane * fx.Int32(8),
                                            dst_soff,
                                            aux=dst_aux,
                                        )
                                        isa.buf_store_i32(
                                            w1_cp,
                                            dst_rsrc,
                                            lane * fx.Int32(8) + fx.Int32(4),
                                            dst_soff,
                                            aux=dst_aux,
                                        )
                                    did_fast = fx.Int32(1)

                        if did_fast == fx.Int32(0):
                            vals8 = [fx.Float32(0.0)] * 8
                            if v_tok:
                                vals8 = list(
                                    _ksum_row_8_elems(
                                        p_rsrc,
                                        s8_rsrc,
                                        tok_part_off_va,
                                        t_tok,
                                        col_in_win,
                                        lane,
                                        bd_win=bd_rt,
                                        topk=cfg.topk,
                                        p_dtype=cfg.p_dtype,
                                        p_streaming_nt=cfg.p_streaming_nt,
                                        row_start_pre=rs_pre if fast_cfg else None,
                                        k_cnt_pre=kc_pre if fast_cfg else None,
                                    )
                                )
                            else:
                                for e_z in fx.range_constexpr(8):
                                    vals8[e_z] = fx.Float32(0.0)

                            if fx.const_expr(cfg.wire_format == "mxfp8"):
                                _encode_mxfp8_row_to_dst(
                                    tuple(vals8), lane, dst_rsrc, dst_soff, aux=dst_aux
                                )
                            else:
                                _encode_bf16_row_to_dst(
                                    vals8, lane, dst_rsrc, dst_soff, dst_aux
                                )

                    c_done = c_done + fx.Int32(1)
                    c_idx = c_idx + total_waves

            if c_done > fx.Int32(0):
                if (cfg.world > 1) and (~is_self):
                    isa.wait_vmcnt(0)
                    done_prev = _wave_atomic_add_i32(done_va, c_done, lane)
                    if ((done_prev + c_done) == chunks_for_b) & (lane == fx.Int32(0)):
                        need_trigger = fx.Int32(1)

        if need_trigger != fx.Int32(0):
            trig_mask = trig_mask | (fx.Int32(1) << b)
        step = step + fx.Int32(1)

    if fx.const_expr(cfg.world > 1):  # noqa: SIM102
        if trig_mask != fx.Int32(0):
            comb_inbox_slot_off_t = (
                fx.Int64(comb_slot0_off) + fx.Int64(slot) * eff_comb_slot_bytes
            )
            for b_t in fx.range_constexpr(cfg.world):
                b_t_i32 = fx.Int32(b_t)
                if ((trig_mask >> b_t_i32) & fx.Int32(1)) != fx.Int32(0):
                    if fx.const_expr(cfg.dense_combine):
                        t_act_u_t = (
                            b_rows_u if fx.const_expr(has_row_band) else l_rows_unit
                        )
                    else:
                        t_act_t = isa.agent_ld_u32(
                            disp_peer_counts_va + fx.Int64(b_t) * fx.Int64(4)
                        )
                        t_act_u_t = (
                            t_act_t + fx.Int32(cfg.wire_unit_rows - 1)
                        ) // fx.Int32(cfg.wire_unit_rows)
                    if fx.const_expr(
                        cfg.world <= 1 or cfg.force_sdma or cfg.tp2_relays > 0
                    ):
                        cu_push_t = fx.Int32(0) != fx.Int32(0)
                    else:
                        max_pkt_t = cl.CU_PUSH_MAX_PHASE_BYTES // (
                            (cfg.world - 1) * cfg.n_win
                        )
                        cu_push_t = (t_act_u_t * rect_x_rt) <= fx.Int32(max_pkt_t)
                    peer_ipc_va_t = isa.agent_ld_u64(
                        peer_ipc_tab_va + fx.Int64(b_t) * fx.Int64(8)
                    )
                    send_band_va_t = send_buf_va + fx.Int64(b_t) * fx.Int64(
                        l_rows_unit
                    ) * fx.Int64(rect_x_rt)
                    _trigger_band_transport(
                        peer_rank=b_t_i32,
                        rank_i32=rank_i32,
                        win_idx_i32=win_idx_i32,
                        epoch_i32=epoch_i32,
                        l_rows_unit=l_rows_unit,
                        t_act_unit=t_act_u_t,
                        use_cu_push=cu_push_t,
                        send_band_va=send_band_va_t,
                        peer_ipc_va=peer_ipc_va_t,
                        ipc_me_va=ipc_me_va,
                        handles_va=handles_va,
                        comb_inbox_slot_off=comb_inbox_slot_off_t,
                        col_off_i32=col_off_i32,
                        l_rows_i32=l_rows_i32,
                        relay_bounce_tab_va=fx.Int64(relay_bounce_tab_va),
                        relay_poll_tab_va=fx.Int64(relay_poll_tab_va),
                        cfg=cfg,
                        rect_x_i32=rect_x_rt,
                        row_start_u_i32=b_start_u,
                        row_count_u_i32=t_act_u_t,
                        flag_sub_idx_i32=(
                            fx.Int32(cl.PH_COMB_1HOP_BAND_BASE) + fx.Int32(band_idx_i32)
                            if band_idx_i32 is not None
                            else None
                        ),
                    )


def _issue_wire_8_loads(
    inbox_rsrc,
    blk_soff: fx.Int32,
    row_in_blk: fx.Int32,
    lane: fx.Int32,
    *,
    wire_format: str,
):
    """Issue uncached AUX_SYS MUBUF loads for 8 wire elements without waiting."""
    if wire_format == "int4":
        nib_dw = isa.buf_load_i32(
            inbox_rsrc,
            row_in_blk * fx.Int32(256) + lane * fx.Int32(4),
            blk_soff,
            aux=isa.AUX_SYS,
        )
        gb_dw = isa.buf_load_i32(
            inbox_rsrc,
            fx.Int32(1024)
            + row_in_blk * fx.Int32(32)
            + (lane >> fx.Int32(3)) * fx.Int32(4),
            blk_soff,
            aux=isa.AUX_SYS,
        )
        ew_val = isa.buf_load_i32(
            inbox_rsrc,
            fx.Int32(1152) + row_in_blk * fx.Int32(4),
            blk_soff,
            aux=isa.AUX_SYS,
        )
        return (nib_dw, gb_dw, ew_val)

    if wire_format == "mxfp8":
        w0 = isa.buf_load_i32(inbox_rsrc, lane * fx.Int32(8), blk_soff, aux=isa.AUX_SYS)
        w1 = isa.buf_load_i32(
            inbox_rsrc, lane * fx.Int32(8) + fx.Int32(4), blk_soff, aux=isa.AUX_SYS
        )
        sc_dw = isa.buf_load_i32(
            inbox_rsrc,
            fx.Int32(512) + (lane >> fx.Int32(4)) * fx.Int32(4),
            blk_soff,
            aux=isa.AUX_SYS,
        )
        return (w0, w1, sc_dw)

    # bf16
    return isa.buf_load_v4i32(
        inbox_rsrc, lane * fx.Int32(16), blk_soff, aux=isa.AUX_SYS
    )


def _unpack_wire_8_loads(
    raw,
    lane: fx.Int32,
    *,
    wire_format: str,
) -> list[fx.Float32]:
    """Unpack 8 elements from raw wire loads issued by _issue_wire_8_loads."""
    if wire_format == "int4":
        nib_dw, gb_dw, ew_val = raw
        gb = (
            gb_dw >> (((lane >> fx.Int32(1)) & fx.Int32(3)) * fx.Int32(8))
        ) & fx.Int32(0xFF)
        step16d = _decode_step16d_f32(gb, ew_val)
        return _decode_int4x8_step16d(nib_dw, step16d)

    if wire_format == "mxfp8":
        w0, w1, sc_dw = raw
        e8m0 = (
            sc_dw >> (((lane >> fx.Int32(2)) & fx.Int32(3)) * fx.Int32(8))
        ) & fx.Int32(0xFF)
        scale_f32 = (e8m0 << fx.Int32(23)).bitcast(fx.Float32)
        return isa.unpack_fp8x4_f32(w0, scale_f32) + isa.unpack_fp8x4_f32(w1, scale_f32)

    out: list[fx.Float32] = []
    for i in range(4):
        lo, hi = _unpack_bf16x2(fx.Int32(raw[i]))
        out.append(lo)
        out.append(hi)
    return out


def _decode_wire_8_elems(
    inbox_rsrc,
    blk_soff: fx.Int32,
    row_in_blk: fx.Int32,
    lane: fx.Int32,
    *,
    wire_format: str,
) -> list[fx.Float32]:
    """Decode 8 elements (cols [lane*8 .. lane*8+7] in a 512-col chunk) from comb_inbox."""
    raw = _issue_wire_8_loads(
        inbox_rsrc, blk_soff, row_in_blk, lane, wire_format=wire_format
    )
    isa.wait_vmcnt(0)
    return _unpack_wire_8_loads(raw, lane, wire_format=wire_format)


def _issue_wire_16_loads_int4(
    inbox_rsrc,
    blk_soff: fx.Int32,
    row_in_blk: fx.Int32,
    lane_mod32: fx.Int32,
):
    """Issue uncached AUX_SYS MUBUF loads for 16 INT4 elements without waiting."""
    nib_lo = isa.buf_load_i32(
        inbox_rsrc,
        row_in_blk * fx.Int32(256) + lane_mod32 * fx.Int32(8),
        blk_soff,
        aux=isa.AUX_SYS,
    )
    nib_hi = isa.buf_load_i32(
        inbox_rsrc,
        row_in_blk * fx.Int32(256) + lane_mod32 * fx.Int32(8) + fx.Int32(4),
        blk_soff,
        aux=isa.AUX_SYS,
    )
    gb_dw = isa.buf_load_i32(
        inbox_rsrc,
        fx.Int32(1024)
        + row_in_blk * fx.Int32(32)
        + (lane_mod32 >> fx.Int32(2)) * fx.Int32(4),
        blk_soff,
        aux=isa.AUX_SYS,
    )
    ew_val = isa.buf_load_i32(
        inbox_rsrc,
        fx.Int32(1152) + row_in_blk * fx.Int32(4),
        blk_soff,
        aux=isa.AUX_SYS,
    )
    return (nib_lo, nib_hi, gb_dw, ew_val)


def _unpack_wire_16_loads_int4(
    raw,
    lane_mod32: fx.Int32,
) -> list[fx.Float32]:
    """Unpack 16 INT4 elements from raw loads issued by _issue_wire_16_loads_int4."""
    nib_lo, nib_hi, gb_dw, ew_val = raw
    gb = (gb_dw >> ((lane_mod32 & fx.Int32(3)) * fx.Int32(8))) & fx.Int32(0xFF)
    step16d = _decode_step16d_f32(gb, ew_val)
    return _decode_int4x8_step16d(nib_lo, step16d) + _decode_int4x8_step16d(
        nib_hi, step16d
    )


@flyc.jit
def _decode_wire_16_elems_int4(
    inbox_rsrc,
    blk_soff: fx.Int32,
    row_in_blk: fx.Int32,
    lane_mod32: fx.Int32,
) -> list[fx.Float32]:
    """Decode 16 INT4 elements (cols [lane_mod32*16 .. lane_mod32*16+15]) for one row."""
    raw = _issue_wire_16_loads_int4(inbox_rsrc, blk_soff, row_in_blk, lane_mod32)
    isa.wait_vmcnt(0)
    return _unpack_wire_16_loads_int4(raw, lane_mod32)


@flyc.jit
def _binary_search_sorted_i32(
    arr_va: fx.Int64, count: fx.Int32, target: fx.Int32
) -> fx.Int32:
    """Scalarized binary search for target in sorted arr_va[0..count-1], returning idx or -1."""
    lo = fx.Int32(0)
    hi = count
    found = fx.Int32(-1)
    while lo < hi:
        mid = (lo + hi) >> fx.Int32(1)
        val = isa.agent_ld_u32(arr_va + fx.Int64(mid) * fx.Int64(4))
        if val == target:
            found = mid
            lo = hi
        elif val < target:
            lo = mid + fx.Int32(1)
        else:
            hi = mid
    return found


@flyc.jit
def _emit_combine_compress_ag_int4(
    lds_base_i32: fx.Int32,
    comb_inbox_slot_va: fx.Int64,
    ag_self_va: fx.Int64,
    disp_send_idx_va: fx.Int64,
    disp_send_cnts_va: fx.Int64,
    residual_va: fx.Int64,
    residual_out_va: fx.Int64,
    claim_va: fx.Int64,
    l_rows_i32: fx.Int32,
    l_rows_unit: fx.Int32,
    valid_owner_rows_i32: fx.Int32,
    lane: fx.Int32,
    wave_in_wg: fx.Int32,
    *,
    cfg: CombineEpiConfig,
    row_start_i32: fx.Int32 | None = None,
    row_end_i32: fx.Int32 | None = None,
    pipelined_owner_reduce: bool = False,
    u_owner_va: fx.Int64 = fx.Int64(0),
    disp_send_inv_va: fx.Int64 | None = None,
) -> None:
    n_chunks = cfg.model_dim // 512
    win_widths = cfg.windows if cfg.windows is not None else (cfg.bd_win,) * cfg.n_win
    n_chunks_pre = (
        (cfg.model_dim - win_widths[-1]) // 512 if pipelined_owner_reduce else 0
    )
    valid_owner_units = (valid_owner_rows_i32 + fx.Int32(3)) // fx.Int32(4)
    lds_wave_base = lds_base_i32 + wave_in_wg * fx.Int32(_INT4_LDS_STRIDE_PER_WAVE)
    ag_d_pitch = n_chunks * cl.INT4_BLOCK_BYTES
    ag_self_rsrc = isa.buf_rsrc(ag_self_va, l_rows_unit * fx.Int32(ag_d_pitch))
    inbox_rsrc = isa.buf_rsrc(comb_inbox_slot_va, 0x7FFFF000)
    u_rsrc = (
        isa.buf_rsrc(u_owner_va, valid_owner_rows_i32 * fx.Int32(cfg.model_dim * 4))
        if pipelined_owner_reduce
        else inbox_rsrc
    )
    res_in_rsrc = (
        isa.buf_rsrc(residual_va, valid_owner_rows_i32 * fx.Int32(cfg.model_dim * 2))
        if cfg.epi_mode == "add_rmsnorm"
        else inbox_rsrc
    )
    res_out_rsrc = (
        isa.buf_rsrc(
            residual_out_va, valid_owner_rows_i32 * fx.Int32(cfg.model_dim * 2)
        )
        if cfg.epi_mode == "add_rmsnorm"
        else inbox_rsrc
    )
    is_hi_pair = lane >= fx.Int32(32)
    lane_mod32 = lane & fx.Int32(31)
    has_band = (row_start_i32 is not None) and (row_end_i32 is not None)
    row_u = fx.Int32(0)
    row_u_end = valid_owner_units
    done_epi = fx.Int32(0)
    if fx.const_expr(has_band):
        wg_x_c = fx.Int32(gpu.block_id("x"))
        grid_x_c = fx.Int32(gpu.grid_dim.x)
        row_u_start = fx.Int32(row_start_i32) // fx.Int32(4)
        row_u_end = (fx.Int32(row_end_i32) + fx.Int32(3)) // fx.Int32(4)
        row_u = row_u_start + wave_in_wg * grid_x_c + wg_x_c
        done_epi = (row_u >= row_u_end).select(fx.Int32(1), fx.Int32(0))
    while done_epi == fx.Int32(0):
        if fx.const_expr(not has_band):
            row_u = _wave_atomic_add_i32(claim_va, fx.Int32(1), lane)
        if row_u >= row_u_end:
            done_epi = fx.Int32(1)
        else:
            r01 = row_u * fx.Int32(4) + is_hi_pair.select(fx.Int32(1), fx.Int32(0))
            r23 = row_u * fx.Int32(4) + is_hi_pair.select(fx.Int32(3), fx.Int32(2))
            v01 = r01 < valid_owner_rows_i32
            v23 = r23 < valid_owner_rows_i32
            for c in fx.range_constexpr(n_chunks):
                acc0 = [fx.Float32(0.0)] * 16
                acc1 = [fx.Float32(0.0)] * 16
                if fx.const_expr(pipelined_owner_reduce and (c < n_chunks_pre)):
                    voff_u = fx.Int32(c * 2048) + lane_mod32 * fx.Int32(64)
                    if v01:
                        u0_soff = r01 * fx.Int32(cfg.model_dim * 4)
                        u0_v = [
                            isa.buf_load_v4i32(
                                u_rsrc,
                                voff_u + fx.Int32(k * 16),
                                u0_soff,
                                aux=isa.AUX_SC1,
                            )
                            for k in fx.range_constexpr(4)
                        ]
                        isa.wait_vmcnt(0)
                        for k in fx.range_constexpr(4):
                            for e_i in fx.range_constexpr(4):
                                acc0[k * 4 + e_i] = fx.Int32(u0_v[k][e_i]).bitcast(
                                    fx.Float32
                                )
                    if v23:
                        u1_soff = r23 * fx.Int32(cfg.model_dim * 4)
                        u1_v = [
                            isa.buf_load_v4i32(
                                u_rsrc,
                                voff_u + fx.Int32(k * 16),
                                u1_soff,
                                aux=isa.AUX_SC1,
                            )
                            for k in fx.range_constexpr(4)
                        ]
                        isa.wait_vmcnt(0)
                        for k in fx.range_constexpr(4):
                            for e_i in fx.range_constexpr(4):
                                acc1[k * 4 + e_i] = fx.Int32(u1_v[k][e_i]).bitcast(
                                    fx.Float32
                                )
                elif fx.const_expr(cfg.dense_combine):
                    raw01_list = []
                    raw23_list = []
                    r01_in_blk = is_hi_pair.select(fx.Int32(1), fx.Int32(0))
                    r23_in_blk = is_hi_pair.select(fx.Int32(3), fx.Int32(2))
                    for g in fx.range_constexpr(cfg.world):
                        g_i32 = fx.Int32(g)
                        g_blk_soff = (g_i32 * l_rows_unit + row_u) * fx.Int32(
                            cfg.d_wire_pitch
                        ) + fx.Int32(c * cfg.wire_unit_bytes)
                        raw01 = (fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0))
                        if v01:
                            raw01 = _issue_wire_16_loads_int4(
                                inbox_rsrc, g_blk_soff, r01_in_blk, lane_mod32
                            )
                        raw01_list.append(raw01)
                        raw23 = (fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0))
                        if v23:
                            raw23 = _issue_wire_16_loads_int4(
                                inbox_rsrc, g_blk_soff, r23_in_blk, lane_mod32
                            )
                        raw23_list.append(raw23)
                    isa.wait_vmcnt(0)
                    rocdl.sched_barrier(0)
                    for g in fx.range_constexpr(cfg.world):
                        if v01:
                            d01 = _unpack_wire_16_loads_int4(raw01_list[g], lane_mod32)
                            for e_i in fx.range_constexpr(16):
                                acc0[e_i] = acc0[e_i] + d01[e_i]
                        if v23:
                            d23 = _unpack_wire_16_loads_int4(raw23_list[g], lane_mod32)
                            for e_i in fx.range_constexpr(16):
                                acc1[e_i] = acc1[e_i] + d23[e_i]
                    rocdl.sched_barrier(0)
                else:
                    for g in fx.range_constexpr(cfg.world):
                        g_i32 = fx.Int32(g)
                        cnt_g = isa.agent_ld_u32(disp_send_cnts_va + fx.Int64(g * 4))
                        if cnt_g > fx.Int32(0):
                            idx_arr_va = disp_send_idx_va + fx.Int64(g) * fx.Int64(
                                l_rows_i32
                            ) * fx.Int64(4)
                            win_idx_c = c // cfg.n_unit_cols
                            unit_col_c = c % cfg.n_unit_cols
                            win_base_soff = (
                                fx.Int32(win_idx_c * cfg.world) + g_i32
                            ) * l_rows_unit * fx.Int32(cfg.rect_x) + fx.Int32(
                                unit_col_c * cfg.wire_unit_bytes
                            )
                            if lane < fx.Int32(4):
                                r_q = row_u * fx.Int32(4) + lane
                                if_q = fx.Int32(-1)
                                if r_q < valid_owner_rows_i32:
                                    if fx.const_expr(disp_send_inv_va is not None):
                                        if disp_send_inv_va != fx.Int64(0):
                                            if_q = isa.agent_ld_u32(
                                                disp_send_inv_va
                                                + fx.Int64(
                                                    r_q * fx.Int32(cfg.world) + g_i32
                                                )
                                                * fx.Int64(4)
                                            )
                                        else:
                                            if_q = _binary_search_sorted_i32(
                                                idx_arr_va, cnt_g, r_q
                                            )
                                    else:
                                        if_q = _binary_search_sorted_i32(
                                            idx_arr_va, cnt_g, r_q
                                        )
                                _lds_store_i32(
                                    lds_wave_base + fx.Int32(1168) + lane * fx.Int32(4),
                                    if_q,
                                )
                            isa.wait_lgkmcnt(0)
                            if01 = _lds_load_i32(
                                lds_wave_base
                                + fx.Int32(1168)
                                + is_hi_pair.select(fx.Int32(4), fx.Int32(0))
                            )
                            if23 = _lds_load_i32(
                                lds_wave_base
                                + fx.Int32(1168)
                                + is_hi_pair.select(fx.Int32(12), fx.Int32(8))
                            )
                            isa.wait_lgkmcnt(0)
                            if if01 >= fx.Int32(0):
                                d01 = _decode_wire_16_elems_int4(
                                    inbox_rsrc,
                                    win_base_soff
                                    + (if01 >> fx.Int32(2)) * fx.Int32(cfg.rect_x),
                                    if01 & fx.Int32(3),
                                    lane_mod32,
                                )
                                for e_i in fx.range_constexpr(16):
                                    acc0[e_i] = acc0[e_i] + d01[e_i]
                            if if23 >= fx.Int32(0):
                                d23 = _decode_wire_16_elems_int4(
                                    inbox_rsrc,
                                    win_base_soff
                                    + (if23 >> fx.Int32(2)) * fx.Int32(cfg.rect_x),
                                    if23 & fx.Int32(3),
                                    lane_mod32,
                                )
                                for e_i in fx.range_constexpr(16):
                                    acc1[e_i] = acc1[e_i] + d23[e_i]

                if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
                    col_off_b = fx.Int32(c * 1024) + lane_mod32 * fx.Int32(32)
                    if v01:
                        r01_soff = r01 * fx.Int32(cfg.model_dim * 2)
                        v4_0 = isa.buf_load_v4i32(
                            res_in_rsrc, col_off_b, r01_soff, aux=isa.AUX_SC1
                        )
                        v4_1 = isa.buf_load_v4i32(
                            res_in_rsrc,
                            col_off_b + fx.Int32(16),
                            r01_soff,
                            aux=isa.AUX_SC1,
                        )
                        isa.wait_vmcnt(0)
                        w_out0: list[fx.Int32] = []
                        w_out1: list[fx.Int32] = []
                        for w_i in fx.range_constexpr(4):
                            r_lo, r_hi = _unpack_bf16x2(fx.Int32(v4_0[w_i]))
                            acc0[2 * w_i] = acc0[2 * w_i] + r_lo
                            acc0[2 * w_i + 1] = acc0[2 * w_i + 1] + r_hi
                            w_out0.append(
                                _pack_bf16x2(acc0[2 * w_i], acc0[2 * w_i + 1])
                            )
                            r_lo2, r_hi2 = _unpack_bf16x2(fx.Int32(v4_1[w_i]))
                            acc0[8 + 2 * w_i] = acc0[8 + 2 * w_i] + r_lo2
                            acc0[8 + 2 * w_i + 1] = acc0[8 + 2 * w_i + 1] + r_hi2
                            w_out1.append(
                                _pack_bf16x2(acc0[8 + 2 * w_i], acc0[8 + 2 * w_i + 1])
                            )
                        isa.buf_store_v4i32(
                            fx.Vector.from_elements(w_out0, fx.Int32),
                            res_out_rsrc,
                            col_off_b,
                            r01_soff,
                            aux=isa.AUX_SC1,
                        )
                        isa.buf_store_v4i32(
                            fx.Vector.from_elements(w_out1, fx.Int32),
                            res_out_rsrc,
                            col_off_b + fx.Int32(16),
                            r01_soff,
                            aux=isa.AUX_SC1,
                        )
                    if v23:
                        r23_soff = r23 * fx.Int32(cfg.model_dim * 2)
                        v4_0 = isa.buf_load_v4i32(
                            res_in_rsrc, col_off_b, r23_soff, aux=isa.AUX_SC1
                        )
                        v4_1 = isa.buf_load_v4i32(
                            res_in_rsrc,
                            col_off_b + fx.Int32(16),
                            r23_soff,
                            aux=isa.AUX_SC1,
                        )
                        isa.wait_vmcnt(0)
                        w_out0 = []
                        w_out1 = []
                        for w_i in fx.range_constexpr(4):
                            r_lo, r_hi = _unpack_bf16x2(fx.Int32(v4_0[w_i]))
                            acc1[2 * w_i] = acc1[2 * w_i] + r_lo
                            acc1[2 * w_i + 1] = acc1[2 * w_i + 1] + r_hi
                            w_out0.append(
                                _pack_bf16x2(acc1[2 * w_i], acc1[2 * w_i + 1])
                            )
                            r_lo2, r_hi2 = _unpack_bf16x2(fx.Int32(v4_1[w_i]))
                            acc1[8 + 2 * w_i] = acc1[8 + 2 * w_i] + r_lo2
                            acc1[8 + 2 * w_i + 1] = acc1[8 + 2 * w_i + 1] + r_hi2
                            w_out1.append(
                                _pack_bf16x2(acc1[8 + 2 * w_i], acc1[8 + 2 * w_i + 1])
                            )
                        isa.buf_store_v4i32(
                            fx.Vector.from_elements(w_out0, fx.Int32),
                            res_out_rsrc,
                            col_off_b,
                            r23_soff,
                            aux=isa.AUX_SC1,
                        )
                        isa.buf_store_v4i32(
                            fx.Vector.from_elements(w_out1, fx.Int32),
                            res_out_rsrc,
                            col_off_b + fx.Int32(16),
                            r23_soff,
                            aux=isa.AUX_SC1,
                        )

                dst_soff = row_u * fx.Int32(ag_d_pitch) + fx.Int32(
                    c * cl.INT4_BLOCK_BYTES
                )
                _encode_int4_block_to_dst(
                    tuple(acc0),
                    tuple(acc1),
                    lane,
                    lds_wave_base,
                    ag_self_rsrc,
                    dst_soff,
                    aux=isa.AUX_SYS,
                )
        if fx.const_expr(has_band):
            row_u = row_u + grid_x_c * fx.Int32(cl.WAVES_PER_WG)
            if row_u >= row_u_end:
                done_epi = fx.Int32(1)


@flyc.jit
def emit_owner_reduce_win_8w(
    comb_inbox_slot_va: fx.Int64,
    u_owner_va: fx.Int64,
    owner_sq_va: fx.Int64,
    owner_out_va: fx.Int64,
    ag_self_va: fx.Int64,
    owner_residual_va: fx.Int64,
    owner_residual_out_va: fx.Int64,
    ag_self_res_va: fx.Int64,
    claim_va: fx.Int64,
    win_idx_i32: fx.Int32,
    col_off_i32: fx.Int32,
    bd_win_i32: fx.Int32,
    l_rows_i32: fx.Int32,
    valid_owner_rows_i32: fx.Int32,
    *,
    cfg: CombineEpiConfig,
    disp_send_inv_va: fx.Int64 | None = None,
    disp_send_idx_va: fx.Int64 | None = None,
    disp_send_cnts_va: fx.Int64 | None = None,
    active_wg_id_i32: fx.Int32 | None = None,
    active_num_wgs_i32: fx.Int32 | None = None,
    bd_win_const: int | None = None,
) -> None:
    """Decode & reduce one window from comb_inbox into u_owner_buf/owner_sq_buf (or out/ag_self)."""
    tid = fx.Int32(gpu.thread_id("x"))
    wave_in_wg = tid // fx.Int32(64)
    lane = tid % fx.Int32(64)
    l_rows_unit = l_rows_i32 // fx.Int32(cfg.wire_unit_rows)
    n_chunks_w = bd_win_i32 // fx.Int32(512)
    need_ag = (cfg.world > 1) and (not cfg.output_sp)
    direct_raw_bf16 = (cfg.epi_mode == "raw_bf16") and (cfg.out_dtype == "bf16")

    inbox_rsrc = isa.buf_rsrc(comb_inbox_slot_va, 0x7FFFF000)
    out_rsrc = isa.buf_rsrc(
        owner_out_va, valid_owner_rows_i32 * fx.Int32(cfg.out_row_bytes)
    )
    ag_self_rsrc = (
        isa.buf_rsrc(ag_self_va, valid_owner_rows_i32 * fx.Int32(cfg.out_row_bytes))
        if need_ag
        else out_rsrc
    )
    u_rsrc = (
        isa.buf_rsrc(u_owner_va, valid_owner_rows_i32 * fx.Int32(cfg.model_dim * 4))
        if (not direct_raw_bf16)
        else out_rsrc
    )
    sq_rsrc = (
        isa.buf_rsrc(owner_sq_va, valid_owner_rows_i32 * fx.Int32(64))
        if ((not direct_raw_bf16) and (cfg.epi_mode != "raw_bf16"))
        else out_rsrc
    )
    owner_res_bytes = valid_owner_rows_i32 * fx.Int32(cfg.model_dim * 2)
    res_in_rsrc = (
        isa.buf_rsrc(owner_residual_va, owner_res_bytes)
        if ((not direct_raw_bf16) and (cfg.epi_mode == "add_rmsnorm"))
        else out_rsrc
    )
    res_out_rsrc = (
        isa.buf_rsrc(owner_residual_out_va, owner_res_bytes)
        if ((not direct_raw_bf16) and (cfg.epi_mode == "add_rmsnorm"))
        else out_rsrc
    )
    ag_self_res_rsrc = (
        isa.buf_rsrc(ag_self_res_va, owner_res_bytes)
        if ((not direct_raw_bf16) and (cfg.epi_mode == "add_rmsnorm") and need_ag)
        else res_out_rsrc
    )

    def _store_chunk_vals(
        v_c: list[fx.Float32],
        col_c: fx.Int32,
        r_loc: fx.Int32,
        sq_w: fx.Float32,
    ) -> fx.Float32:
        if fx.const_expr(direct_raw_bf16):
            out_row_soff = r_loc * fx.Int32(cfg.out_row_bytes)
            words = [
                _pack_bf16x2(v_c[0], v_c[1]),
                _pack_bf16x2(v_c[2], v_c[3]),
                _pack_bf16x2(v_c[4], v_c[5]),
                _pack_bf16x2(v_c[6], v_c[7]),
            ]
            v4_out = fx.Vector.from_elements(words, fx.Int32)
            voff_out = col_c * fx.Int32(2) + lane * fx.Int32(16)
            isa.buf_store_v4i32(
                v4_out, out_rsrc, voff_out, out_row_soff, aux=isa.AUX_NT
            )
            if fx.const_expr(need_ag):
                isa.buf_store_v4i32(
                    v4_out,
                    ag_self_rsrc,
                    voff_out,
                    out_row_soff,
                    aux=isa.AUX_SYS,
                )
            return sq_w

        if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
            res_row_soff = r_loc * fx.Int32(cfg.model_dim * 2)
            voff_res = col_c * fx.Int32(2) + lane * fx.Int32(16)
            v4_res = isa.buf_load_v4i32(
                res_in_rsrc, voff_res, res_row_soff, aux=isa.AUX_SC1
            )
            isa.wait_vmcnt(0)
            res_out_words: list[fx.Int32] = []
            for w_i in fx.range_constexpr(4):
                r_lo, r_hi = _unpack_bf16x2(fx.Int32(v4_res[w_i]))
                h_lo = v_c[2 * w_i] + r_lo
                h_hi = v_c[2 * w_i + 1] + r_hi
                v_c[2 * w_i] = h_lo
                v_c[2 * w_i + 1] = h_hi
                res_out_words.append(_pack_bf16x2(h_lo, h_hi))
            v4_res_out = fx.Vector.from_elements(res_out_words, fx.Int32)
            isa.buf_store_v4i32(
                v4_res_out,
                res_out_rsrc,
                voff_res,
                res_row_soff,
                aux=isa.AUX_SC1,
            )
            if fx.const_expr(need_ag):
                isa.buf_store_v4i32(
                    v4_res_out,
                    ag_self_res_rsrc,
                    voff_res,
                    res_row_soff,
                    aux=isa.AUX_SYS,
                )

        u_row_soff = r_loc * fx.Int32(cfg.model_dim * 4)
        voff_u = col_c * fx.Int32(4) + lane * fx.Int32(32)
        v4_u0 = fx.Vector.from_elements(
            [v_c[e].bitcast(fx.Int32) for e in range(4)], fx.Int32
        )
        v4_u1 = fx.Vector.from_elements(
            [v_c[e].bitcast(fx.Int32) for e in range(4, 8)], fx.Int32
        )
        isa.buf_store_v4i32(v4_u0, u_rsrc, voff_u, u_row_soff, aux=isa.AUX_SC1)
        isa.buf_store_v4i32(
            v4_u1,
            u_rsrc,
            voff_u + fx.Int32(16),
            u_row_soff,
            aux=isa.AUX_SC1,
        )
        if fx.const_expr(cfg.epi_mode != "raw_bf16"):
            for e in fx.range_constexpr(8):
                sq_w = sq_w + v_c[e] * v_c[e]
        return sq_w

    use_sparse_int4_2ld = (
        (not cfg.dense_combine)
        and (cfg.wire_format == "int4")
        and (cfg.world * 2 <= 63)
    )
    w_base_b = (
        (col_off_i32 // fx.Int32(512))
        * fx.Int32(cfg.world * cfg.wire_unit_bytes)
        * l_rows_unit
    )
    w_rect_x = n_chunks_w * fx.Int32(cfg.wire_unit_bytes)
    is_gb_lane = lane < fx.Int32(8)
    is_ew_lane = lane == fx.Int32(8)
    gb_bperm_idx = (lane >> fx.Int32(3)) << fx.Int32(2)
    gb_shift = ((lane >> fx.Int32(1)) & fx.Int32(3)) << fx.Int32(3)
    z_raw_2ld = [(fx.Int32(0), fx.Int32(0))] * cfg.world

    use_static_rows = (active_wg_id_i32 is not None) and (
        active_num_wgs_i32 is not None
    )
    static_stride = (
        fx.Int32(active_num_wgs_i32) * fx.Int32(cl.WAVES_PER_WG)
        if fx.const_expr(use_static_rows)
        else fx.Int32(1)
    )
    r_static = (
        fx.Int32(active_wg_id_i32) * fx.Int32(cl.WAVES_PER_WG) + wave_in_wg
        if fx.const_expr(use_static_rows)
        else fx.Int32(0)
    )
    use_sparse_int4_1c_2row = (
        use_sparse_int4_2ld
        and use_static_rows
        and (bd_win_const == 512)
        and (cfg.world * 4 <= 63)
        and (2 * cfg.world <= 64)
        and (disp_send_inv_va is not None)
    )

    if fx.const_expr(use_sparse_int4_1c_2row):

        def _decode_sparse_int4_pk(raw_c):
            acc_c = [fx.full(2, 0.0, fx.Float32)] * 4
            n_pipe_gb = 2 if cfg.world >= 2 else 1
            gb_q = [
                fx.Int32(
                    rocdl.ds_bpermute(
                        T.i32,
                        gb_bperm_idx.ir_value(),
                        raw_c[g][1].ir_value(),
                    )
                )
                for g in fx.range_constexpr(n_pipe_gb)
            ]
            with fx.fastmath("contract"):
                for g in fx.range_constexpr(cfg.world):
                    nib_dw, meta_dw = raw_c[g]
                    gb_dw = gb_q[g & 1] if fx.const_expr(n_pipe_gb == 2) else gb_q[0]
                    if fx.const_expr(g + n_pipe_gb < cfg.world):
                        gb_q[g & 1] = fx.Int32(
                            rocdl.ds_bpermute(
                                T.i32,
                                gb_bperm_idx.ir_value(),
                                raw_c[g + n_pipe_gb][1].ir_value(),
                            )
                        )
                    ew_val = fx.Int32(rocdl.readlane(T.i32, meta_dw.ir_value(), 8))
                    gb = (gb_dw >> gb_shift) & fx.Int32(0xFF)
                    step16d = _decode_step16d_f32(gb, ew_val)
                    step_pk = fx.Vector.from_elements([step16d, step16d], fx.Float32)
                    raw_pk = _decode_int4x8_raw_pk(nib_dw)
                    for j in fx.range_constexpr(4):
                        if fx.const_expr(g == 0):
                            acc_c[j] = raw_pk[j] * step_pk
                        else:
                            acc_c[j] = acc_c[j] + raw_pk[j] * step_pk
            return [
                fx.Float32(acc_c[0][0]),
                fx.Float32(acc_c[0][1]),
                fx.Float32(acc_c[1][0]),
                fx.Float32(acc_c[1][1]),
                fx.Float32(acc_c[2][0]),
                fx.Float32(acc_c[2][1]),
                fx.Float32(acc_c[3][0]),
                fx.Float32(acc_c[3][1]),
            ]

        r0 = r_static
        while r0 < valid_owner_rows_i32:
            r1 = r0 + static_stride
            has_r1 = r1 < valid_owner_rows_i32
            hit_pair = fx.Int32(-1)
            if disp_send_inv_va != fx.Int64(0):
                if lane < fx.Int32(cfg.world):
                    hit_pair = isa.agent_ld_u32(
                        disp_send_inv_va
                        + fx.Int64(r0 * fx.Int32(cfg.world) + lane) * fx.Int64(4)
                    )
                elif has_r1 & (lane < fx.Int32(2 * cfg.world)):
                    hit_pair = isa.agent_ld_u32(
                        disp_send_inv_va
                        + fx.Int64(
                            r1 * fx.Int32(cfg.world) + (lane - fx.Int32(cfg.world))
                        )
                        * fx.Int64(4)
                    )
            elif fx.const_expr(
                disp_send_idx_va is not None and disp_send_cnts_va is not None
            ):
                for g in fx.range_constexpr(cfg.world):
                    cnt_g = isa.agent_ld_u32(disp_send_cnts_va + fx.Int64(g * 4))
                    idx_arr_va = disp_send_idx_va + fx.Int64(g) * fx.Int64(
                        l_rows_i32
                    ) * fx.Int64(4)
                    if (cnt_g > fx.Int32(0)) & (lane == fx.Int32(g)):
                        hit_pair = _binary_search_sorted_i32(idx_arr_va, cnt_g, r0)
                    elif (
                        has_r1
                        & (cnt_g > fx.Int32(0))
                        & (lane == fx.Int32(cfg.world + g))
                    ):
                        hit_pair = _binary_search_sorted_i32(idx_arr_va, cnt_g, r1)

            raw0_list = []
            for g in fx.range_constexpr(cfg.world):
                i_f0 = fx.Int32(rocdl.readlane(T.i32, hit_pair.ir_value(), g))
                hit0 = i_f0 >= fx.Int32(0)
                s0 = hit0.select(i_f0, fx.Int32(0))
                ru0 = s0 // fx.Int32(cfg.wire_unit_rows)
                rib0 = s0 % fx.Int32(cfg.wire_unit_rows)
                nib0 = hit0.select(
                    rib0 * fx.Int32(256) + lane * fx.Int32(4), fx.Int32(cl.DROP_OFF)
                )
                meta0 = hit0.select(
                    is_gb_lane.select(
                        fx.Int32(1024) + rib0 * fx.Int32(32) + lane * fx.Int32(4),
                        is_ew_lane.select(
                            fx.Int32(1152) + rib0 * fx.Int32(4),
                            fx.Int32(cl.DROP_OFF),
                        ),
                    ),
                    fx.Int32(cl.DROP_OFF),
                )
                soff0 = hit0.select(
                    w_base_b + (fx.Int32(g) * l_rows_unit + ru0) * w_rect_x,
                    fx.Int32(0),
                )
                raw0_list.append(
                    (
                        isa.buf_load_i32(inbox_rsrc, nib0, soff0, aux=isa.AUX_SYS),
                        isa.buf_load_i32(inbox_rsrc, meta0, soff0, aux=isa.AUX_SYS),
                    )
                )

            raw1_list = list(z_raw_2ld)
            if has_r1:
                raw1_tmp = []
                for g in fx.range_constexpr(cfg.world):
                    i_f1 = fx.Int32(
                        rocdl.readlane(T.i32, hit_pair.ir_value(), cfg.world + g)
                    )
                    hit1 = i_f1 >= fx.Int32(0)
                    s1 = hit1.select(i_f1, fx.Int32(0))
                    ru1 = s1 // fx.Int32(cfg.wire_unit_rows)
                    rib1 = s1 % fx.Int32(cfg.wire_unit_rows)
                    nib1 = hit1.select(
                        rib1 * fx.Int32(256) + lane * fx.Int32(4),
                        fx.Int32(cl.DROP_OFF),
                    )
                    meta1 = hit1.select(
                        is_gb_lane.select(
                            fx.Int32(1024) + rib1 * fx.Int32(32) + lane * fx.Int32(4),
                            is_ew_lane.select(
                                fx.Int32(1152) + rib1 * fx.Int32(4),
                                fx.Int32(cl.DROP_OFF),
                            ),
                        ),
                        fx.Int32(cl.DROP_OFF),
                    )
                    soff1 = hit1.select(
                        w_base_b + (fx.Int32(g) * l_rows_unit + ru1) * w_rect_x,
                        fx.Int32(0),
                    )
                    raw1_tmp.append(
                        (
                            isa.buf_load_i32(inbox_rsrc, nib1, soff1, aux=isa.AUX_SYS),
                            isa.buf_load_i32(inbox_rsrc, meta1, soff1, aux=isa.AUX_SYS),
                        )
                    )
                for g in fx.range_constexpr(cfg.world):
                    raw1_list[g] = raw1_tmp[g]
                rocdl.sched_barrier(0)
                isa.wait_vmcnt(cfg.world * 2)
                rocdl.sched_barrier(0)
            else:
                rocdl.sched_barrier(0)
                isa.wait_vmcnt(0)
                rocdl.sched_barrier(0)

            v0 = _decode_sparse_int4_pk(raw0_list)
            sq0 = _store_chunk_vals(v0, col_off_i32, r0, fx.Float32(0.0))
            if fx.const_expr((not direct_raw_bf16) and (cfg.epi_mode != "raw_bf16")):
                total_sq0 = _wave_sum_f32(sq0)
                if lane == fx.Int32(0):
                    isa.buf_store_i32(
                        total_sq0.bitcast(fx.Int32),
                        sq_rsrc,
                        win_idx_i32 * fx.Int32(4),
                        r0 * fx.Int32(64),
                        aux=isa.AUX_SC1,
                    )

            if has_r1:
                rocdl.sched_barrier(0)
                isa.wait_vmcnt(0)
                rocdl.sched_barrier(0)
                v1 = _decode_sparse_int4_pk(raw1_list)
                sq1 = _store_chunk_vals(v1, col_off_i32, r1, fx.Float32(0.0))
                if fx.const_expr(
                    (not direct_raw_bf16) and (cfg.epi_mode != "raw_bf16")
                ):
                    total_sq1 = _wave_sum_f32(sq1)
                    if lane == fx.Int32(0):
                        isa.buf_store_i32(
                            total_sq1.bitcast(fx.Int32),
                            sq_rsrc,
                            win_idx_i32 * fx.Int32(4),
                            r1 * fx.Int32(64),
                            aux=isa.AUX_SC1,
                        )
            r0 = r0 + static_stride * fx.Int32(2)
        isa.wait_vmcnt(0)
        return

    done_red = fx.Int32(0)
    while done_red == fx.Int32(0):
        if fx.const_expr(use_static_rows):
            r_loc = r_static
            r_static = r_static + static_stride
        else:
            r_loc = _wave_atomic_add_i32(claim_va, fx.Int32(1), lane)
        if r_loc >= valid_owner_rows_i32:
            done_red = fx.Int32(1)
        else:
            sq_w = fx.Float32(0.0)
            if fx.const_expr(cfg.dense_combine):
                row_u = r_loc // fx.Int32(cfg.wire_unit_rows)
                row_in_blk = r_loc % fx.Int32(cfg.wire_unit_rows)
                c_w = fx.Int32(0)
                while c_w < n_chunks_w:
                    col_c = col_off_i32 + c_w * fx.Int32(512)
                    chunk_idx = col_c // fx.Int32(512)
                    raw_list = []
                    for g in fx.range_constexpr(cfg.world):
                        blk_soff = (fx.Int32(g) * l_rows_unit + row_u) * fx.Int32(
                            cfg.d_wire_pitch
                        ) + chunk_idx * fx.Int32(cfg.wire_unit_bytes)
                        raw_list.append(
                            _issue_wire_8_loads(
                                inbox_rsrc,
                                blk_soff,
                                row_in_blk,
                                lane,
                                wire_format=cfg.wire_format,
                            )
                        )
                    isa.wait_vmcnt(0)
                    rocdl.sched_barrier(0)
                    v_c = [fx.Float32(0.0)] * 8
                    for g in fx.range_constexpr(cfg.world):
                        dec = _unpack_wire_8_loads(
                            raw_list[g], lane, wire_format=cfg.wire_format
                        )
                        for e in fx.range_constexpr(8):
                            if fx.const_expr(g == 0):
                                v_c[e] = dec[e]
                            else:
                                v_c[e] = v_c[e] + dec[e]
                        rocdl.sched_barrier(0)
                    sq_w = _store_chunk_vals(v_c, col_c, r_loc, sq_w)
                    c_w = c_w + fx.Int32(1)
            else:
                hit_lane = fx.Int32(-1)
                if fx.const_expr(disp_send_inv_va is not None):
                    if disp_send_inv_va != fx.Int64(0):
                        if lane < fx.Int32(cfg.world):
                            hit_lane = isa.agent_ld_u32(
                                disp_send_inv_va
                                + fx.Int64(r_loc * fx.Int32(cfg.world) + lane)
                                * fx.Int64(4)
                            )
                    elif fx.const_expr(
                        disp_send_idx_va is not None and disp_send_cnts_va is not None
                    ):
                        for g in fx.range_constexpr(cfg.world):
                            cnt_g = isa.agent_ld_u32(
                                disp_send_cnts_va + fx.Int64(g * 4)
                            )
                            if (cnt_g > fx.Int32(0)) & (lane == fx.Int32(g)):
                                idx_arr_va = disp_send_idx_va + fx.Int64(g) * fx.Int64(
                                    l_rows_i32
                                ) * fx.Int64(4)
                                hit_lane = _binary_search_sorted_i32(
                                    idx_arr_va, cnt_g, r_loc
                                )
                elif fx.const_expr(
                    disp_send_idx_va is not None and disp_send_cnts_va is not None
                ):
                    for g in fx.range_constexpr(cfg.world):
                        cnt_g = isa.agent_ld_u32(disp_send_cnts_va + fx.Int64(g * 4))
                        if (cnt_g > fx.Int32(0)) & (lane == fx.Int32(g)):
                            idx_arr_va = disp_send_idx_va + fx.Int64(g) * fx.Int64(
                                l_rows_i32
                            ) * fx.Int64(4)
                            hit_lane = _binary_search_sorted_i32(
                                idx_arr_va, cnt_g, r_loc
                            )

                if fx.const_expr(use_sparse_int4_2ld):
                    g_hit_list: list[fx.Boolean] = []
                    g_row_u_list: list[fx.Int32] = []
                    g_nib_voff_list: list[fx.Int32] = []
                    g_meta_voff_list: list[fx.Int32] = []
                    for g in fx.range_constexpr(cfg.world):
                        i_found = fx.Int32(
                            rocdl.readlane(T.i32, hit_lane.ir_value(), g)
                        )
                        hit_g = i_found >= fx.Int32(0)
                        safe_i = hit_g.select(i_found, fx.Int32(0))
                        g_ru = safe_i // fx.Int32(cfg.wire_unit_rows)
                        g_rib = safe_i % fx.Int32(cfg.wire_unit_rows)
                        g_nib = hit_g.select(
                            g_rib * fx.Int32(256) + lane * fx.Int32(4),
                            fx.Int32(cl.DROP_OFF),
                        )
                        g_meta = hit_g.select(
                            is_gb_lane.select(
                                fx.Int32(1024)
                                + g_rib * fx.Int32(32)
                                + lane * fx.Int32(4),
                                is_ew_lane.select(
                                    fx.Int32(1152) + g_rib * fx.Int32(4),
                                    fx.Int32(cl.DROP_OFF),
                                ),
                            ),
                            fx.Int32(cl.DROP_OFF),
                        )
                        g_hit_list.append(hit_g)
                        g_row_u_list.append(g_ru)
                        g_nib_voff_list.append(g_nib)
                        g_meta_voff_list.append(g_meta)

                    def _issue_sparse_int4_chunk(
                        c_idx_w: fx.Int32,
                        hits=g_hit_list,
                        rus=g_row_u_list,
                        nibs=g_nib_voff_list,
                        metas=g_meta_voff_list,
                    ):
                        u_col_b = c_idx_w * fx.Int32(cfg.wire_unit_bytes)
                        raw_c = []
                        for g in fx.range_constexpr(cfg.world):
                            blk_soff = hits[g].select(
                                w_base_b
                                + (fx.Int32(g) * l_rows_unit + rus[g]) * w_rect_x
                                + u_col_b,
                                fx.Int32(0),
                            )
                            nib_dw = isa.buf_load_i32(
                                inbox_rsrc,
                                nibs[g],
                                blk_soff,
                                aux=isa.AUX_SYS,
                            )
                            meta_dw = isa.buf_load_i32(
                                inbox_rsrc,
                                metas[g],
                                blk_soff,
                                aux=isa.AUX_SYS,
                            )
                            raw_c.append((nib_dw, meta_dw))
                        return raw_c

                    raw_cur = _issue_sparse_int4_chunk(fx.Int32(0))
                    c_w = fx.Int32(0)
                    while c_w < n_chunks_w:
                        c_nxt = c_w + fx.Int32(1)
                        has_nxt = c_nxt < n_chunks_w
                        raw_nxt = list(z_raw_2ld)
                        if has_nxt:
                            raw_nxt = _issue_sparse_int4_chunk(c_nxt)
                            rocdl.sched_barrier(0)
                            isa.wait_vmcnt(cfg.world * 2)
                            rocdl.sched_barrier(0)
                        else:
                            rocdl.sched_barrier(0)
                            isa.wait_vmcnt(0)
                            rocdl.sched_barrier(0)

                        acc_c = [fx.full(2, 0.0, fx.Float32)] * 4
                        n_pipe_gb = 2 if cfg.world >= 2 else 1
                        gb_q = [
                            fx.Int32(
                                rocdl.ds_bpermute(
                                    T.i32,
                                    gb_bperm_idx.ir_value(),
                                    raw_cur[g][1].ir_value(),
                                )
                            )
                            for g in fx.range_constexpr(n_pipe_gb)
                        ]
                        with fx.fastmath("contract"):
                            for g in fx.range_constexpr(cfg.world):
                                nib_dw, meta_dw = raw_cur[g]
                                gb_dw = (
                                    gb_q[g & 1]
                                    if fx.const_expr(n_pipe_gb == 2)
                                    else gb_q[0]
                                )
                                if fx.const_expr(g + n_pipe_gb < cfg.world):
                                    gb_q[g & 1] = fx.Int32(
                                        rocdl.ds_bpermute(
                                            T.i32,
                                            gb_bperm_idx.ir_value(),
                                            raw_cur[g + n_pipe_gb][1].ir_value(),
                                        )
                                    )
                                ew_val = fx.Int32(
                                    rocdl.readlane(T.i32, meta_dw.ir_value(), 8)
                                )
                                gb = (gb_dw >> gb_shift) & fx.Int32(0xFF)
                                step16d = _decode_step16d_f32(gb, ew_val)
                                step_pk = fx.Vector.from_elements(
                                    [step16d, step16d], fx.Float32
                                )
                                raw_pk = _decode_int4x8_raw_pk(nib_dw)
                                for j in fx.range_constexpr(4):
                                    if fx.const_expr(g == 0):
                                        acc_c[j] = raw_pk[j] * step_pk
                                    else:
                                        acc_c[j] = acc_c[j] + raw_pk[j] * step_pk

                        col_c = col_off_i32 + c_w * fx.Int32(512)
                        v_c = [
                            fx.Float32(acc_c[0][0]),
                            fx.Float32(acc_c[0][1]),
                            fx.Float32(acc_c[1][0]),
                            fx.Float32(acc_c[1][1]),
                            fx.Float32(acc_c[2][0]),
                            fx.Float32(acc_c[2][1]),
                            fx.Float32(acc_c[3][0]),
                            fx.Float32(acc_c[3][1]),
                        ]
                        sq_w = _store_chunk_vals(v_c, col_c, r_loc, sq_w)
                        for g in fx.range_constexpr(cfg.world):
                            raw_cur[g] = raw_nxt[g]
                        c_w = c_nxt
                else:
                    g_row_u_list_sp: list[fx.Int32] = []
                    g_row_in_blk_list_sp: list[fx.Int32] = []
                    for g in fx.range_constexpr(cfg.world):
                        i_found = fx.Int32(
                            rocdl.readlane(T.i32, hit_lane.ir_value(), g)
                        )
                        g_ru = fx.Int32(-1)
                        g_rib = fx.Int32(0)
                        if i_found >= fx.Int32(0):
                            g_rib = i_found % fx.Int32(cfg.wire_unit_rows)
                            g_ru = i_found // fx.Int32(cfg.wire_unit_rows)
                        g_row_u_list_sp.append(g_ru)
                        g_row_in_blk_list_sp.append(g_rib)

                    c_w = fx.Int32(0)
                    while c_w < n_chunks_w:
                        col_c = col_off_i32 + c_w * fx.Int32(512)
                        u_col_b = c_w * fx.Int32(cfg.wire_unit_bytes)
                        raw_list = []
                        for g in fx.range_constexpr(cfg.world):
                            if fx.const_expr(cfg.wire_format == "bf16"):
                                raw_g = fx.Vector.from_elements(
                                    [
                                        fx.Int32(0),
                                        fx.Int32(0),
                                        fx.Int32(0),
                                        fx.Int32(0),
                                    ],
                                    fx.Int32,
                                )
                            else:
                                raw_g = (fx.Int32(0), fx.Int32(0), fx.Int32(0))
                            g_ru = g_row_u_list_sp[g]
                            if g_ru >= fx.Int32(0):
                                blk_soff = (
                                    w_base_b
                                    + (fx.Int32(g) * l_rows_unit + g_ru) * w_rect_x
                                    + u_col_b
                                )
                                raw_g = _issue_wire_8_loads(
                                    inbox_rsrc,
                                    blk_soff,
                                    g_row_in_blk_list_sp[g],
                                    lane,
                                    wire_format=cfg.wire_format,
                                )
                            rocdl.sched_barrier(0)
                            raw_list.append(raw_g)
                        isa.wait_vmcnt(0)
                        rocdl.sched_barrier(0)
                        v_c = [fx.Float32(0.0)] * 8
                        for g in fx.range_constexpr(cfg.world):
                            if g_row_u_list_sp[g] >= fx.Int32(0):
                                dec = _unpack_wire_8_loads(
                                    raw_list[g], lane, wire_format=cfg.wire_format
                                )
                                for e in fx.range_constexpr(8):
                                    v_c[e] = v_c[e] + dec[e]
                            rocdl.sched_barrier(0)
                        sq_w = _store_chunk_vals(v_c, col_c, r_loc, sq_w)
                        c_w = c_w + fx.Int32(1)

            if fx.const_expr((not direct_raw_bf16) and (cfg.epi_mode != "raw_bf16")):
                total_sq_w = _wave_sum_f32(sq_w)
                if lane == fx.Int32(0):
                    isa.buf_store_i32(
                        total_sq_w.bitcast(fx.Int32),
                        sq_rsrc,
                        win_idx_i32 * fx.Int32(4),
                        r_loc * fx.Int32(64),
                        aux=isa.AUX_SC1,
                    )
    isa.wait_vmcnt(0)


@flyc.jit
def emit_combine_and_epilogue_8w(
    lds_base_i32: fx.Int32,
    ipc_me_va: fx.Int64,
    peer_ipc_tab_va: fx.Int64,
    handles_va: fx.Int64,
    disp_send_idx_va: fx.Int64,
    disp_send_cnts_va: fx.Int64,
    residual_va: fx.Int64,
    residual_out_va: fx.Int64,
    norm_weight_va: fx.Int64,
    out_va: fx.Int64,
    out_scale_va: fx.Int64,
    ctrl_va: fx.Int64,
    err_va: fx.Int64,
    t_global_i32: fx.Int32,
    l_rows_i32: fx.Int32,
    valid_owner_rows_i32: fx.Int32,
    rank_i32: fx.Int32,
    epoch_i32: fx.Int32,
    eps_f32: fx.Float32,
    *,
    cfg: CombineEpiConfig,
    comb_slot0_off: fx.Int64 | int = cl.FLAG_REGION_BYTES,
    comb_slot_bytes: fx.Int64 | int | None = None,
    ag_slot0_off: fx.Int64 | int | None = None,
    ag_slot_bytes: fx.Int64 | int | None = None,
    valid_rows_per_rank_i32: fx.Int32 | int = -1,
    pipelined_owner_reduce: bool = False,
    u_owner_va: fx.Int64 = fx.Int64(0),
    owner_sq_va: fx.Int64 = fx.Int64(0),
    row_start_i32: fx.Int32 | None = None,
    row_end_i32: fx.Int32 | None = None,
    wait_1hop_flags: bool = True,
    preload_norm_weight: bool = True,
    lds_wt_base_i32: fx.Int32 | None = None,
    disp_send_inv_va: fx.Int64 | None = None,
    trace_phases: bool = False,
    trace_pt_va: fx.Int64 | int = 0,
    sp_progressive_p3: bool = False,
) -> None:
    """1-hop Combine decode + single-pass register-resident epilogue (+ optional 2nd-hop AG)."""
    tid = fx.Int32(gpu.thread_id("x"))
    wave_in_wg = tid // fx.Int32(64)
    lane = tid % fx.Int32(64)

    slot = epoch_i32 & fx.Int32(1)
    ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(cl.CTRL_WORDS_PER_SLOT * 4)
    l_rows_unit = l_rows_i32 // fx.Int32(cfg.wire_unit_rows)

    if fx.const_expr(comb_slot_bytes is None):
        raw_comb_bytes = (
            fx.Int64(cfg.world) * fx.Int64(l_rows_unit) * fx.Int64(cfg.d_wire_pitch)
        )
        eff_comb_slot_bytes = (
            (raw_comb_bytes + fx.Int64(4095)) // fx.Int64(4096)
        ) * fx.Int64(4096)
    else:
        eff_comb_slot_bytes = fx.Int64(comb_slot_bytes)

    comb_inbox_slot_va = (
        ipc_me_va + fx.Int64(comb_slot0_off) + fx.Int64(slot) * eff_comb_slot_bytes
    )

    if fx.const_expr(
        sp_progressive_p3
        and (not cfg.dense_combine)
        and cfg.output_sp
        and (cfg.epi_mode == "raw_bf16")
        and (cfg.out_dtype == "bf16")
        and (cfg.n_win >= 2)
    ):
        wg_x_sp = fx.Int32(gpu.block_id("x"))
        grid_x_sp = fx.Int32(gpu.grid_dim.x)
        remapped_wg_sp = ((grid_x_sp & fx.Int32(7)) == fx.Int32(0)).select(
            (wg_x_sp & fx.Int32(7)) * grid_x_sp.shrui(fx.Int32(3))
            + wg_x_sp.shrui(fx.Int32(3)),
            wg_x_sp,
        )
        win_widths_sp = (
            cfg.windows if cfg.windows is not None else (cfg.bd_win,) * cfg.n_win
        )

        # Stage A: wait & reduce pre-final windows w = 0 .. n_win - 2 in one loop while w_fin SDMA flies
        w_sp = fx.Int32(0)
        while w_sp < fx.Int32(cfg.n_win - 1):
            col_off_sp = fx.Int32(0)
            bd_sp_rt = fx.Int32(win_widths_sp[0])
            cur_c_off = 0
            for wi, w_val in enumerate(win_widths_sp[:-1]):
                is_wi = w_sp == fx.Int32(wi)
                col_off_sp = is_wi.select(fx.Int32(cur_c_off), col_off_sp)
                bd_sp_rt = is_wi.select(fx.Int32(w_val), bd_sp_rt)
                cur_c_off += w_val
            if fx.const_expr(cfg.world > 1 and wait_1hop_flags):
                if wave_in_wg == fx.Int32(0):
                    sdma.wait_ipc_flags_sys(
                        ipc_me_va,
                        cl.PH_COMB_1HOP,
                        w_sp,
                        rank_i32,
                        epoch_i32,
                        cfg.world,
                        lane,
                        err_va,
                    )
                isa.s_barrier()
            if fx.const_expr(trace_phases):  # noqa: SIM102
                if (wg_x_sp == fx.Int32(0)) & (tid == fx.Int32(0)):
                    isa.agent_st_u64(
                        fx.Int64(trace_pt_va)
                        + (fx.Int64(64 + 22) + fx.Int64(w_sp) * fx.Int64(2))
                        * fx.Int64(8),
                        isa.s_memrealtime(),
                    )
            emit_owner_reduce_win_8w(
                comb_inbox_slot_va,
                u_owner_va,
                owner_sq_va,
                out_va,
                out_va,
                residual_va,
                residual_out_va,
                residual_out_va,
                ctrl_slot_va,
                w_sp,
                col_off_sp,
                bd_sp_rt,
                l_rows_i32,
                valid_owner_rows_i32,
                cfg=cfg,
                disp_send_inv_va=disp_send_inv_va,
                disp_send_idx_va=disp_send_idx_va,
                disp_send_cnts_va=disp_send_cnts_va,
                active_wg_id_i32=remapped_wg_sp,
                active_num_wgs_i32=grid_x_sp,
            )
            if fx.const_expr(trace_phases):  # noqa: SIM102
                if (wg_x_sp == fx.Int32(0)) & (tid == fx.Int32(0)):
                    isa.agent_st_u64(
                        fx.Int64(trace_pt_va)
                        + (fx.Int64(64 + 23) + fx.Int64(w_sp) * fx.Int64(2))
                        * fx.Int64(8),
                        isa.s_memrealtime(),
                    )
            w_sp = w_sp + fx.Int32(1)

        # Stage B: wait & reduce final window w_fin (specialized 2-row prefetch for 512-col tail)
        w_fin_sp = cfg.n_win - 1
        bd_fin_sp = win_widths_sp[-1]
        col_off_fin_sp = cfg.model_dim - bd_fin_sp
        if fx.const_expr(cfg.world > 1 and wait_1hop_flags):
            if wave_in_wg == fx.Int32(0):
                sdma.wait_ipc_flags_sys(
                    ipc_me_va,
                    cl.PH_COMB_1HOP,
                    w_fin_sp,
                    rank_i32,
                    epoch_i32,
                    cfg.world,
                    lane,
                    err_va,
                )
            isa.s_barrier()
        if fx.const_expr(trace_phases):  # noqa: SIM102
            if (wg_x_sp == fx.Int32(0)) & (tid == fx.Int32(0)):
                ts_fin = isa.s_memrealtime()
                isa.agent_st_u64(
                    fx.Int64(trace_pt_va) + fx.Int64(15 * 8),
                    ts_fin,
                )
                isa.agent_st_u64(
                    fx.Int64(trace_pt_va) + fx.Int64((64 + 22 + 2 * w_fin_sp) * 8),
                    ts_fin,
                )
        emit_owner_reduce_win_8w(
            comb_inbox_slot_va,
            u_owner_va,
            owner_sq_va,
            out_va,
            out_va,
            residual_va,
            residual_out_va,
            residual_out_va,
            ctrl_slot_va,
            fx.Int32(w_fin_sp),
            fx.Int32(col_off_fin_sp),
            fx.Int32(bd_fin_sp),
            l_rows_i32,
            valid_owner_rows_i32,
            cfg=cfg,
            disp_send_inv_va=disp_send_inv_va,
            disp_send_idx_va=disp_send_idx_va,
            disp_send_cnts_va=disp_send_cnts_va,
            active_wg_id_i32=remapped_wg_sp,
            active_num_wgs_i32=grid_x_sp,
            bd_win_const=bd_fin_sp,
        )
        if fx.const_expr(trace_phases):  # noqa: SIM102
            if (wg_x_sp == fx.Int32(0)) & (tid == fx.Int32(0)):
                isa.agent_st_u64(
                    fx.Int64(trace_pt_va) + fx.Int64((64 + 23 + 2 * w_fin_sp) * 8),
                    isa.s_memrealtime(),
                )
        return

    # 1. Wait for 1-hop Combine IPC flags (world > 1) — parallelize across all 8 waves
    if fx.const_expr(cfg.world > 1 and wait_1hop_flags):
        if fx.const_expr(pipelined_owner_reduce):
            if wave_in_wg == fx.Int32(0):
                win_w = fx.Int32(cfg.n_win - 1)
                sdma.wait_ipc_flags_sys(
                    ipc_me_va,
                    cl.PH_COMB_1HOP,
                    win_w,
                    rank_i32,
                    epoch_i32,
                    cfg.world,
                    lane,
                    err_va,
                )
                if fx.const_expr(
                    cfg.world == 2 and cfg.tp2_relays > 0 and cfg.dense_combine
                ):
                    n_stripes = 1 + cfg.tp2_relays
                    stripe_rows = (l_rows_unit + fx.Int32(n_stripes - 1)) // fx.Int32(
                        n_stripes
                    )
                    for r_idx in fx.range_constexpr(1, n_stripes):
                        if l_rows_unit > fx.Int32(r_idx) * stripe_rows:
                            sdma.wait_ipc_flags_sys(
                                ipc_me_va,
                                cl.PH_TP2_HOP2,
                                win_w * fx.Int32(8) + fx.Int32(r_idx),
                                rank_i32,
                                epoch_i32,
                                cfg.world,
                                lane,
                                err_va,
                            )
        else:
            win_w = wave_in_wg
            while win_w < fx.Int32(cfg.n_win):
                sdma.wait_ipc_flags_sys(
                    ipc_me_va,
                    cl.PH_COMB_1HOP,
                    win_w,
                    rank_i32,
                    epoch_i32,
                    cfg.world,
                    lane,
                    err_va,
                )
                if fx.const_expr(
                    cfg.world == 2 and cfg.tp2_relays > 0 and cfg.dense_combine
                ):
                    n_stripes = 1 + cfg.tp2_relays
                    stripe_rows = (l_rows_unit + fx.Int32(n_stripes - 1)) // fx.Int32(
                        n_stripes
                    )
                    for r_idx in fx.range_constexpr(1, n_stripes):
                        if l_rows_unit > fx.Int32(r_idx) * stripe_rows:
                            sdma.wait_ipc_flags_sys(
                                ipc_me_va,
                                cl.PH_TP2_HOP2,
                                win_w * fx.Int32(8) + fx.Int32(r_idx),
                                rank_i32,
                                epoch_i32,
                                cfg.world,
                                lane,
                                err_va,
                            )
                win_w = win_w + fx.Int32(cl.WAVES_PER_WG)
        isa.s_barrier()
        if fx.const_expr(trace_phases):  # noqa: SIM102
            if (fx.Int32(gpu.block_id("x")) == fx.Int32(0)) & (tid == fx.Int32(0)):
                isa.agent_st_u64(
                    fx.Int64(trace_pt_va) + fx.Int64(15 * 8),
                    isa.s_memrealtime(),
                )

    use_coop8_p2 = can_use_coop8_p2(cfg, pipelined_owner_reduce=pipelined_owner_reduce)

    eff_wt_lds = lds_base_i32 if lds_wt_base_i32 is None else lds_wt_base_i32
    # 2. Preload norm_weight[0..D] into LDS once per WG (skip for use_coop8_p2, raw_bf16, compress_ag_int4)
    if fx.const_expr(
        preload_norm_weight
        and (cfg.epi_mode != "raw_bf16")
        and (not cfg.compress_ag_int4)
        and (not use_coop8_p2)
    ):
        wt_bytes = cfg.model_dim * 2
        wt_rsrc = isa.buf_rsrc(norm_weight_va, wt_bytes)
        step_bytes = cl.BLOCK_THREADS * 16
        wt_loads = []
        for off_base in fx.range_constexpr(0, wt_bytes, step_bytes):
            byte_off = fx.Int32(off_base) + tid * fx.Int32(16)
            wt_voff = (byte_off < fx.Int32(wt_bytes)).select(
                byte_off, fx.Int32(cl.DROP_OFF)
            )
            wt_loads.append(
                (byte_off, isa.buf_load_v4i32(wt_rsrc, wt_voff, 0, aux=isa.AUX_NONE))
            )
        isa.wait_vmcnt(0)
        for byte_off, v4_wt in wt_loads:
            if byte_off < fx.Int32(wt_bytes):
                _lds_store_v4i32(eff_wt_lds + byte_off, v4_wt)
        isa.s_barrier()

    # 3. Compute output / AG base addresses (SRDs created lazily per phase to minimize SGPR pressure)
    del peer_ipc_tab_va, handles_va, t_global_i32
    eff_valid_per_rank = (
        (fx.Int32(valid_rows_per_rank_i32) >= fx.Int32(0)).select(
            fx.Int32(valid_rows_per_rank_i32), l_rows_i32
        )
        if cfg.input_sp
        else l_rows_i32
    )
    self_out_row_start = (
        rank_i32 * eff_valid_per_rank if cfg.input_sp else rank_i32 * l_rows_i32
    )
    owner_out_bytes = valid_owner_rows_i32 * fx.Int32(cfg.out_row_bytes)
    owner_out_va = (
        out_va
        if cfg.output_sp
        else out_va + fx.Int64(self_out_row_start) * fx.Int64(cfg.out_row_bytes)
    )
    owner_res_bytes = valid_owner_rows_i32 * fx.Int32(cfg.model_dim * 2)
    owner_residual_va = (
        residual_va
        if cfg.input_sp
        else residual_va + fx.Int64(self_out_row_start) * fx.Int64(cfg.model_dim * 2)
    )
    owner_residual_out_va = (
        residual_out_va
        if cfg.output_sp
        else residual_out_va
        + fx.Int64(self_out_row_start) * fx.Int64(cfg.model_dim * 2)
    )
    scale_row_bytes = cfg.model_dim // 32 if cfg.out_dtype in ("fp8", "fp4") else 0
    owner_scale_bytes = valid_owner_rows_i32 * fx.Int32(scale_row_bytes)
    owner_scale_va = (
        out_scale_va
        if cfg.output_sp
        else out_scale_va + fx.Int64(self_out_row_start) * fx.Int64(scale_row_bytes)
    )

    need_ag = (cfg.world > 1) and (not cfg.output_sp)
    if fx.const_expr(need_ag):
        if fx.const_expr(ag_slot0_off is None):
            eff_ag_slot0 = fx.Int64(comb_slot0_off) + fx.Int64(2) * eff_comb_slot_bytes
        else:
            eff_ag_slot0 = fx.Int64(ag_slot0_off)
        if fx.const_expr(ag_slot_bytes is None):
            raw_ag_bytes = (
                fx.Int64(cfg.world)
                * fx.Int64(l_rows_i32)
                * fx.Int64(cfg.out_row_bytes + scale_row_bytes)
            )
            eff_ag_slot_bytes = (
                (raw_ag_bytes + fx.Int64(4095)) // fx.Int64(4096)
            ) * fx.Int64(4096)
        else:
            eff_ag_slot_bytes = fx.Int64(ag_slot_bytes)
        ag_inbox_slot_va = ipc_me_va + eff_ag_slot0 + fx.Int64(slot) * eff_ag_slot_bytes
        ag_row_bytes_eff = (
            ((cfg.model_dim // 512) * cl.INT4_BLOCK_BYTES)
            if cfg.compress_ag_int4
            else cfg.out_row_bytes
        )
        ag_rows_eff = l_rows_unit if cfg.compress_ag_int4 else l_rows_i32
        ag_self_va = ag_inbox_slot_va + fx.Int64(rank_i32) * fx.Int64(
            ag_rows_eff
        ) * fx.Int64(ag_row_bytes_eff)
        ag_scale_base_va = ag_inbox_slot_va + fx.Int64(cfg.world) * fx.Int64(
            l_rows_i32
        ) * fx.Int64(cfg.out_row_bytes)
        ag_self_scale_va = ag_scale_base_va + fx.Int64(rank_i32) * fx.Int64(
            l_rows_i32
        ) * fx.Int64(scale_row_bytes)
        ag_res_base_va = ag_scale_base_va + fx.Int64(cfg.world) * fx.Int64(
            l_rows_i32
        ) * fx.Int64(scale_row_bytes)
        ag_self_res_va = ag_res_base_va + fx.Int64(rank_i32) * fx.Int64(
            l_rows_i32
        ) * fx.Int64(cfg.model_dim * 2)
    else:
        ag_self_va = ipc_me_va
        ag_self_scale_va = ipc_me_va
        ag_self_res_va = ipc_me_va

    # 4. Wave-independent row claiming & 1-pass register-resident epilogue
    n_chunks = cfg.model_dim // 512
    win_widths = cfg.windows if cfg.windows is not None else (cfg.bd_win,) * cfg.n_win
    n_chunks_pre = (
        (cfg.model_dim - win_widths[-1]) // 512 if pipelined_owner_reduce else 0
    )
    direct_raw_bf16_pipe = (
        pipelined_owner_reduce
        and (cfg.epi_mode == "raw_bf16")
        and (cfg.out_dtype == "bf16")
    )
    claim_va = ctrl_slot_va + fx.Int64(
        (
            cl.CTRL_RED_CLAIM_BASE
            + ((cfg.n_win - 1) * 32 if pipelined_owner_reduce else 0)
        )
        * 4
    )

    if fx.const_expr(cfg.compress_ag_int4 and need_ag):
        _emit_combine_compress_ag_int4(
            lds_base_i32,
            comb_inbox_slot_va,
            ag_self_va,
            disp_send_idx_va,
            disp_send_cnts_va,
            residual_va,
            residual_out_va,
            claim_va,
            l_rows_i32,
            l_rows_unit,
            valid_owner_rows_i32,
            lane,
            wave_in_wg,
            cfg=cfg,
            row_start_i32=row_start_i32,
            row_end_i32=row_end_i32,
            pipelined_owner_reduce=pipelined_owner_reduce,
            u_owner_va=u_owner_va,
            disp_send_inv_va=disp_send_inv_va,
        )
        return

    if fx.const_expr(use_coop8_p2):
        wg_x_epi = fx.Int32(gpu.block_id("x"))
        grid_x_epi = fx.Int32(gpu.grid_dim.x)
        remapped_wg = ((grid_x_epi & fx.Int32(7)) == fx.Int32(0)).select(
            (wg_x_epi & fx.Int32(7)) * grid_x_epi.shrui(fx.Int32(3))
            + wg_x_epi.shrui(fx.Int32(3)),
            wg_x_epi,
        )
        inbox_rsrc = isa.buf_rsrc(comb_inbox_slot_va, 0x7FFFF000)
        out_rsrc = isa.buf_rsrc(owner_out_va, owner_out_bytes)
        ag_self_rsrc = (
            isa.buf_rsrc(ag_self_va, owner_out_bytes) if need_ag else out_rsrc
        )
        wt_rsrc = (
            isa.buf_rsrc(norm_weight_va, cfg.model_dim * 2)
            if cfg.epi_mode != "raw_bf16"
            else out_rsrc
        )
        res_in_rsrc = (
            isa.buf_rsrc(owner_residual_va, owner_res_bytes)
            if cfg.epi_mode == "add_rmsnorm"
            else out_rsrc
        )
        res_out_rsrc = (
            isa.buf_rsrc(owner_residual_out_va, owner_res_bytes)
            if cfg.epi_mode == "add_rmsnorm"
            else out_rsrc
        )
        ag_self_res_rsrc = (
            isa.buf_rsrc(ag_self_res_va, owner_res_bytes)
            if (cfg.epi_mode == "add_rmsnorm" and need_ag)
            else res_out_rsrc
        )
        has_res_out = residual_out_va != fx.Int64(0)
        lds_sq_base = lds_base_i32
        sq_stage_base = lds_base_i32 + fx.Int32(64)
        max_cpw = (n_chunks + 7) // 8
        n_loads_per_chunk = cfg.world * 2
        res_loads_per_chunk = 1 if cfg.epi_mode == "add_rmsnorm" else 0
        n_loads_1c = n_loads_per_chunk + res_loads_per_chunk
        n_loads_2c = 2 * n_loads_1c
        one_pk = fx.full(2, 1.0, fx.Float32)
        is_gb_lane = lane < fx.Int32(8)
        is_ew_lane = lane == fx.Int32(8)
        gb_bperm_idx = (lane >> fx.Int32(3)) << fx.Int32(2)
        gb_shift = ((lane >> fx.Int32(1)) & fx.Int32(3)) << fx.Int32(3)

        # Preload row-independent norm_weight chunks once per wave
        wt_vecs = []
        if fx.const_expr(cfg.epi_mode != "raw_bf16"):
            for k in fx.range_constexpr(max_cpw):
                ck = fx.Int32(k * 8) + wave_in_wg
                wt_voff = (ck < fx.Int32(n_chunks)).select(
                    ck * fx.Int32(1024) + lane * fx.Int32(16),
                    fx.Int32(cl.DROP_OFF),
                )
                wt_vecs.append(
                    isa.buf_load_v4i32(wt_rsrc, wt_voff, 0, aux=isa.AUX_NONE)
                )
            isa.wait_vmcnt(0)

        # Preload per-peer sparse counts and per-chunk sparse window geometry when sparse
        sparse_cnts: list[fx.Int32] = []
        if fx.const_expr(not cfg.dense_combine):
            for g in fx.range_constexpr(cfg.world):
                sparse_cnts.append(
                    isa._uni_i32(isa.agent_ld_u32(disp_send_cnts_va + fx.Int64(g * 4)))
                )

        win_widths_coop = (
            cfg.windows if cfg.windows is not None else (cfg.bd_win,) * cfg.n_win
        )

        def _sparse_chunk_geom(c_rt: fx.Int32) -> tuple[fx.Int32, fx.Int32, fx.Int32]:
            """Return (win_base_bytes, rect_x_bytes, unit_col_bytes) for chunk c_rt."""
            w_base_b = fx.Int32(0)
            w_rect_x = fx.Int32(win_widths_coop[0] // 512 * cfg.wire_unit_bytes)
            u_col_b = fx.Int32(0)
            cur_c = 0
            for w_val in win_widths_coop:
                nc_w = w_val // 512
                in_w = (c_rt >= fx.Int32(cur_c)) & (c_rt < fx.Int32(cur_c + nc_w))
                w_base_b = in_w.select(
                    fx.Int32(cur_c * cfg.world * cfg.wire_unit_bytes) * l_rows_unit,
                    w_base_b,
                )
                w_rect_x = in_w.select(fx.Int32(nc_w * cfg.wire_unit_bytes), w_rect_x)
                u_col_b = in_w.select(
                    (c_rt - fx.Int32(cur_c)) * fx.Int32(cfg.wire_unit_bytes), u_col_b
                )
                cur_c += nc_w
            return w_base_b, w_rect_x, u_col_b

        def _issue_chunk_coop(
            c_rt: fx.Int32,
            row_u: fx.Int32,
            nib_voff: fx.Int32,
            meta_voff: fx.Int32,
        ):
            raw_c = []
            c_off = c_rt * fx.Int32(cfg.wire_unit_bytes)
            for g in fx.range_constexpr(cfg.world):
                blk_soff = (fx.Int32(g) * l_rows_unit + row_u) * fx.Int32(
                    cfg.d_wire_pitch
                ) + c_off
                nib_dw = isa.buf_load_i32(
                    inbox_rsrc, nib_voff, blk_soff, aux=isa.AUX_SYS
                )
                meta_dw = isa.buf_load_i32(
                    inbox_rsrc, meta_voff, blk_soff, aux=isa.AUX_SYS
                )
                raw_c.append((nib_dw, meta_dw))
            return raw_c

        def _issue_chunk_coop_sparse(
            w_base_b: fx.Int32,
            w_rect_x: fx.Int32,
            u_col_b: fx.Int32,
            g_hit_list: list[fx.Boolean],
            g_row_u_list: list[fx.Int32],
            g_nib_voff_list: list[fx.Int32],
            g_meta_voff_list: list[fx.Int32],
        ):
            raw_c = []
            for g in fx.range_constexpr(cfg.world):
                hit_g = g_hit_list[g]
                blk_soff = hit_g.select(
                    w_base_b
                    + (fx.Int32(g) * l_rows_unit + g_row_u_list[g]) * w_rect_x
                    + u_col_b,
                    fx.Int32(0),
                )
                nib_dw = isa.buf_load_i32(
                    inbox_rsrc, g_nib_voff_list[g], blk_soff, aux=isa.AUX_SYS
                )
                meta_dw = isa.buf_load_i32(
                    inbox_rsrc, g_meta_voff_list[g], blk_soff, aux=isa.AUX_SYS
                )
                raw_c.append((nib_dw, meta_dw))
            return raw_c

        def _decode_chunk_pk(raw_c):
            acc_c = [fx.full(2, 0.0, fx.Float32)] * 4
            # Pipeline ds_bpermute 2-ahead (+2 VGPRs) to hide ~20-cycle LDS latency
            # behind 8x cvt_off_f32_i4 + 4x v_pk_fma_f32.
            n_pipe_gb = 2 if cfg.world >= 2 else 1
            gb_q = [
                fx.Int32(
                    rocdl.ds_bpermute(
                        T.i32, gb_bperm_idx.ir_value(), raw_c[g][1].ir_value()
                    )
                )
                for g in fx.range_constexpr(n_pipe_gb)
            ]
            with fx.fastmath("contract"):
                for g in fx.range_constexpr(cfg.world):
                    nib_dw, meta_dw = raw_c[g]
                    gb_dw = gb_q[g & 1] if fx.const_expr(n_pipe_gb == 2) else gb_q[0]
                    if fx.const_expr(g + n_pipe_gb < cfg.world):
                        gb_q[g & 1] = fx.Int32(
                            rocdl.ds_bpermute(
                                T.i32,
                                gb_bperm_idx.ir_value(),
                                raw_c[g + n_pipe_gb][1].ir_value(),
                            )
                        )
                    ew_val = fx.Int32(rocdl.readlane(T.i32, meta_dw.ir_value(), 8))
                    gb = (gb_dw >> gb_shift) & fx.Int32(0xFF)
                    step16d = _decode_step16d_f32(gb, ew_val)
                    step_pk = fx.Vector.from_elements([step16d, step16d], fx.Float32)
                    raw_pk = _decode_int4x8_raw_pk(nib_dw)
                    for j in fx.range_constexpr(4):
                        if fx.const_expr(g == 0):
                            acc_c[j] = raw_pk[j] * step_pk
                        else:
                            acc_c[j] = acc_c[j] + raw_pk[j] * step_pk
            return acc_c

        def _apply_residual_and_store(
            acc_c, v4_res, c_rt: fx.Int32, row_soff: fx.Int32
        ):
            res_words: list[fx.Int32] = []
            out_acc = []
            for w_i in fx.range_constexpr(4):
                r_lo, r_hi = _unpack_bf16x2(fx.Int32(v4_res[w_i]))
                r_pk = fx.Vector.from_elements([r_lo, r_hi], fx.Float32)
                h_pk = acc_c[w_i] + r_pk
                out_acc.append(h_pk)
                res_words.append(_pack_bf16x2(fx.Float32(h_pk[0]), fx.Float32(h_pk[1])))
            v4_res_out = fx.Vector.from_elements(res_words, fx.Int32)
            col_voff = c_rt * fx.Int32(1024) + lane * fx.Int32(16)
            if has_res_out:
                isa.buf_store_v4i32(
                    v4_res_out, res_out_rsrc, col_voff, row_soff, aux=isa.AUX_NT
                )
                if fx.const_expr(need_ag):
                    isa.buf_store_v4i32(
                        v4_res_out,
                        ag_self_res_rsrc,
                        col_voff,
                        row_soff,
                        aux=isa.AUX_SYS,
                    )
            return out_acc

        def _store_norm_or_raw(
            acc_c,
            c_rt: fx.Int32,
            row_soff: fx.Int32,
            v4_wt,
            rstd_pk,
        ) -> None:
            words: list[fx.Int32] = []
            if fx.const_expr(cfg.epi_mode == "raw_bf16"):
                for w_i in fx.range_constexpr(4):
                    words.append(
                        _pack_bf16x2(
                            fx.Float32(acc_c[w_i][0]), fx.Float32(acc_c[w_i][1])
                        )
                    )
            else:
                for w_i in fx.range_constexpr(4):
                    w_lo, w_hi = _unpack_bf16x2(fx.Int32(v4_wt[w_i]))
                    w_pk = fx.Vector.from_elements([w_lo, w_hi], fx.Float32)
                    if fx.const_expr(cfg.unit_offset_norm):
                        w_pk = w_pk + one_pk
                    out_pk = (acc_c[w_i] * rstd_pk) * w_pk
                    words.append(
                        _pack_bf16x2(fx.Float32(out_pk[0]), fx.Float32(out_pk[1]))
                    )
            v4_out = fx.Vector.from_elements(words, fx.Int32)
            col_voff = c_rt * fx.Int32(1024) + lane * fx.Int32(16)
            isa.buf_store_v4i32(v4_out, out_rsrc, col_voff, row_soff, aux=isa.AUX_NT)
            if fx.const_expr(need_ag):
                isa.buf_store_v4i32(
                    v4_out, ag_self_rsrc, col_voff, row_soff, aux=isa.AUX_SYS
                )

        use_2row_prefetch = (max_cpw <= 2) and (
            (n_loads_2c if max_cpw == 2 else n_loads_1c) <= 63
        )
        if fx.const_expr(use_2row_prefetch):
            c0 = wave_in_wg
            has_c0 = c0 < fx.Int32(n_chunks)
            c1 = wave_in_wg + fx.Int32(8)
            has_c1 = c1 < fx.Int32(n_chunks)
            z_raw = [(fx.Int32(0), fx.Int32(0))] * cfg.world
            z_v4 = fx.full(4, 0, fx.Int32)
            z_acc = [fx.full(2, 0.0, fx.Float32)] * 4

            if fx.const_expr(not cfg.dense_combine):
                w0_base_b, w0_rect_x, u0_col_b = _sparse_chunk_geom(c0)
                w1_base_b, w1_rect_x, u1_col_b = (
                    _sparse_chunk_geom(c1)
                    if fx.const_expr(max_cpw == 2)
                    else (fx.Int32(0), fx.Int32(0), fx.Int32(0))
                )

            def _issue_row_coop(r_idx: fx.Int32):
                row_soff = r_idx * fx.Int32(cfg.model_dim * 2)
                raw0 = list(z_raw)
                res0 = z_v4
                raw1 = list(z_raw)
                res1 = z_v4
                if fx.const_expr(cfg.dense_combine):
                    row_u = r_idx // fx.Int32(cfg.wire_unit_rows)
                    row_in_blk = r_idx % fx.Int32(cfg.wire_unit_rows)
                    nib_voff = row_in_blk * fx.Int32(256) + lane * fx.Int32(4)
                    meta_voff = is_gb_lane.select(
                        fx.Int32(1024) + row_in_blk * fx.Int32(32) + lane * fx.Int32(4),
                        is_ew_lane.select(
                            fx.Int32(1152) + row_in_blk * fx.Int32(4),
                            fx.Int32(cl.DROP_OFF),
                        ),
                    )
                    if has_c0:
                        raw0 = _issue_chunk_coop(c0, row_u, nib_voff, meta_voff)
                        if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
                            res0 = isa.buf_load_v4i32(
                                res_in_rsrc,
                                c0 * fx.Int32(1024) + lane * fx.Int32(16),
                                row_soff,
                                aux=isa.AUX_NT,
                            )
                    if fx.const_expr(max_cpw == 2):  # noqa: SIM102
                        if has_c1:
                            raw1 = _issue_chunk_coop(c1, row_u, nib_voff, meta_voff)
                            if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
                                res1 = isa.buf_load_v4i32(
                                    res_in_rsrc,
                                    c1 * fx.Int32(1024) + lane * fx.Int32(16),
                                    row_soff,
                                    aux=isa.AUX_NT,
                                )
                else:
                    g_hit_list: list[fx.Boolean] = []
                    g_row_u_list: list[fx.Int32] = []
                    g_nib_voff_list: list[fx.Int32] = []
                    g_meta_voff_list: list[fx.Int32] = []
                    hit_lane = fx.Int32(-1)
                    if fx.const_expr(disp_send_inv_va is not None):
                        if disp_send_inv_va != fx.Int64(0):
                            if (lane < fx.Int32(cfg.world)) & (
                                r_idx < valid_owner_rows_i32
                            ):
                                hit_lane = isa.agent_ld_u32(
                                    disp_send_inv_va
                                    + fx.Int64(r_idx * fx.Int32(cfg.world) + lane)
                                    * fx.Int64(4)
                                )
                        else:
                            for g in fx.range_constexpr(cfg.world):
                                cnt_g = sparse_cnts[g]
                                if (cnt_g > fx.Int32(0)) & (lane == fx.Int32(g)):
                                    idx_arr_va = disp_send_idx_va + fx.Int64(
                                        g
                                    ) * fx.Int64(l_rows_i32) * fx.Int64(4)
                                    hit_lane = _binary_search_sorted_i32(
                                        idx_arr_va, cnt_g, r_idx
                                    )
                    else:
                        for g in fx.range_constexpr(cfg.world):
                            cnt_g = sparse_cnts[g]
                            if (cnt_g > fx.Int32(0)) & (lane == fx.Int32(g)):
                                idx_arr_va = disp_send_idx_va + fx.Int64(g) * fx.Int64(
                                    l_rows_i32
                                ) * fx.Int64(4)
                                hit_lane = _binary_search_sorted_i32(
                                    idx_arr_va, cnt_g, r_idx
                                )
                    for g in fx.range_constexpr(cfg.world):
                        i_found = fx.Int32(
                            rocdl.readlane(T.i32, hit_lane.ir_value(), g)
                        )
                        hit_g = i_found >= fx.Int32(0)
                        safe_i = hit_g.select(i_found, fx.Int32(0))
                        g_ru = safe_i // fx.Int32(cfg.wire_unit_rows)
                        g_rib = safe_i % fx.Int32(cfg.wire_unit_rows)
                        g_nib = hit_g.select(
                            g_rib * fx.Int32(256) + lane * fx.Int32(4),
                            fx.Int32(cl.DROP_OFF),
                        )
                        g_meta = hit_g.select(
                            is_gb_lane.select(
                                fx.Int32(1024)
                                + g_rib * fx.Int32(32)
                                + lane * fx.Int32(4),
                                is_ew_lane.select(
                                    fx.Int32(1152) + g_rib * fx.Int32(4),
                                    fx.Int32(cl.DROP_OFF),
                                ),
                            ),
                            fx.Int32(cl.DROP_OFF),
                        )
                        g_hit_list.append(hit_g)
                        g_row_u_list.append(g_ru)
                        g_nib_voff_list.append(g_nib)
                        g_meta_voff_list.append(g_meta)
                    if has_c0:
                        raw0 = _issue_chunk_coop_sparse(
                            w0_base_b,
                            w0_rect_x,
                            u0_col_b,
                            g_hit_list,
                            g_row_u_list,
                            g_nib_voff_list,
                            g_meta_voff_list,
                        )
                        if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
                            res0 = isa.buf_load_v4i32(
                                res_in_rsrc,
                                c0 * fx.Int32(1024) + lane * fx.Int32(16),
                                row_soff,
                                aux=isa.AUX_NT,
                            )
                    if fx.const_expr(max_cpw == 2):  # noqa: SIM102
                        if has_c1:
                            raw1 = _issue_chunk_coop_sparse(
                                w1_base_b,
                                w1_rect_x,
                                u1_col_b,
                                g_hit_list,
                                g_row_u_list,
                                g_nib_voff_list,
                                g_meta_voff_list,
                            )
                            if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
                                res1 = isa.buf_load_v4i32(
                                    res_in_rsrc,
                                    c1 * fx.Int32(1024) + lane * fx.Int32(16),
                                    row_soff,
                                    aux=isa.AUX_NT,
                                )
                return raw0, raw1, res0, res1

            r_cur = remapped_wg
            if r_cur < valid_owner_rows_i32:
                raw0_cur, raw1_cur, res0_cur, res1_cur = _issue_row_coop(r_cur)
                rstd_par = fx.Int32(0)
                while r_cur < valid_owner_rows_i32:
                    r_nxt = r_cur + grid_x_epi
                    has_nxt = r_nxt < valid_owner_rows_i32
                    raw0_nxt = list(z_raw)
                    raw1_nxt = list(z_raw)
                    res0_nxt = z_v4
                    res1_nxt = z_v4
                    if has_nxt:
                        raw0_nxt, raw1_nxt, res0_nxt, res1_nxt = _issue_row_coop(r_nxt)
                        rocdl.sched_barrier(0)
                        if fx.const_expr(max_cpw == 2):
                            if has_c1:
                                isa.wait_vmcnt(n_loads_2c)
                            else:
                                isa.wait_vmcnt(n_loads_1c)
                        else:
                            if has_c0:
                                isa.wait_vmcnt(n_loads_1c)
                            else:
                                isa.wait_vmcnt(0)
                        rocdl.sched_barrier(0)
                    else:
                        rocdl.sched_barrier(0)
                        isa.wait_vmcnt(0)
                        rocdl.sched_barrier(0)

                    out_row_soff = r_cur * fx.Int32(cfg.out_row_bytes)
                    acc0 = list(z_acc)
                    acc1 = list(z_acc)
                    sq_w = fx.Float32(0.0)
                    if has_c0:
                        acc0 = _decode_chunk_pk(raw0_cur)
                        if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
                            acc0 = _apply_residual_and_store(
                                acc0, res0_cur, c0, out_row_soff
                            )
                        if fx.const_expr(cfg.epi_mode != "raw_bf16"):
                            for j in fx.range_constexpr(4):
                                e0 = fx.Float32(acc0[j][0])
                                e1 = fx.Float32(acc0[j][1])
                                sq_w = sq_w + e0 * e0 + e1 * e1
                    if fx.const_expr(max_cpw == 2):  # noqa: SIM102
                        if has_c1:
                            acc1 = _decode_chunk_pk(raw1_cur)
                            if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
                                acc1 = _apply_residual_and_store(
                                    acc1, res1_cur, c1, out_row_soff
                                )
                            if fx.const_expr(cfg.epi_mode != "raw_bf16"):
                                for j in fx.range_constexpr(4):
                                    e0 = fx.Float32(acc1[j][0])
                                    e1 = fx.Float32(acc1[j][1])
                                    sq_w = sq_w + e0 * e0 + e1 * e1

                    rstd_pk = one_pk
                    if fx.const_expr(cfg.epi_mode != "raw_bf16"):
                        w_sq = _wave_sum_f32(sq_w)
                        sq_slot_base = lds_sq_base + rstd_par * fx.Int32(32)
                        if lane == fx.Int32(0):
                            _lds_store_i32(
                                sq_slot_base + wave_in_wg * fx.Int32(4),
                                w_sq.bitcast(fx.Int32),
                            )
                        isa.wait_lgkmcnt(0)
                        rocdl.sched_barrier(0)
                        rocdl.s_barrier()
                        rocdl.sched_barrier(0)
                        total_sq = fx.Float32(0.0)
                        for wv in fx.range_constexpr(cl.WAVES_PER_WG):
                            total_sq = total_sq + _lds_load_i32(
                                sq_slot_base + fx.Int32(wv * 4)
                            ).bitcast(fx.Float32)
                        isa.wait_lgkmcnt(0)
                        rstd = fx.Float32(
                            fmath.rsqrt(
                                total_sq * fx.Float32(1.0 / float(cfg.model_dim))
                                + eps_f32
                            )
                        )
                        rstd_pk = fx.Vector.from_elements([rstd, rstd], fx.Float32)

                    if has_c0:
                        _store_norm_or_raw(
                            acc0,
                            c0,
                            out_row_soff,
                            (
                                wt_vecs[0]
                                if fx.const_expr(cfg.epi_mode != "raw_bf16")
                                else z_v4
                            ),
                            rstd_pk,
                        )
                    if fx.const_expr(max_cpw == 2):  # noqa: SIM102
                        if has_c1:
                            _store_norm_or_raw(
                                acc1,
                                c1,
                                out_row_soff,
                                (
                                    wt_vecs[1]
                                    if fx.const_expr(cfg.epi_mode != "raw_bf16")
                                    else z_v4
                                ),
                                rstd_pk,
                            )

                    r_cur = r_nxt
                    for g in fx.range_constexpr(cfg.world):
                        raw0_cur[g] = raw0_nxt[g]
                        if fx.const_expr(max_cpw == 2):
                            raw1_cur[g] = raw1_nxt[g]
                    res0_cur = res0_nxt
                    res1_cur = res1_nxt
                    rstd_par = rstd_par ^ fx.Int32(1)
        else:
            # Generic fallback for D > 8192 (max_cpw > 2)
            r_loc = remapped_wg
            while r_loc < valid_owner_rows_i32:
                row_u = r_loc // fx.Int32(cfg.wire_unit_rows)
                row_in_blk = r_loc % fx.Int32(cfg.wire_unit_rows)
                nib_voff = row_in_blk * fx.Int32(256) + lane * fx.Int32(4)
                meta_voff = is_gb_lane.select(
                    fx.Int32(1024) + row_in_blk * fx.Int32(32) + lane * fx.Int32(4),
                    is_ew_lane.select(
                        fx.Int32(1152) + row_in_blk * fx.Int32(4),
                        fx.Int32(cl.DROP_OFF),
                    ),
                )
                out_row_soff = r_loc * fx.Int32(cfg.out_row_bytes)
                sq_w = fx.Float32(0.0)
                for k in fx.range_constexpr(max_cpw):
                    ck = fx.Int32(k * 8) + wave_in_wg
                    if ck < fx.Int32(n_chunks):
                        raw_k = _issue_chunk_coop(ck, row_u, nib_voff, meta_voff)
                        res_k = (
                            isa.buf_load_v4i32(
                                res_in_rsrc,
                                ck * fx.Int32(1024) + lane * fx.Int32(16),
                                out_row_soff,
                                aux=isa.AUX_NT,
                            )
                            if fx.const_expr(cfg.epi_mode == "add_rmsnorm")
                            else fx.full(4, 0, fx.Int32)
                        )
                        rocdl.sched_barrier(0)
                        isa.wait_vmcnt(0)
                        rocdl.sched_barrier(0)
                        acc_k = _decode_chunk_pk(raw_k)
                        if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
                            acc_k = _apply_residual_and_store(
                                acc_k, res_k, ck, out_row_soff
                            )
                        if fx.const_expr(cfg.epi_mode == "raw_bf16"):
                            _store_norm_or_raw(
                                acc_k, ck, out_row_soff, fx.full(4, 0, fx.Int32), one_pk
                            )
                        else:
                            for j in fx.range_constexpr(4):
                                e0 = fx.Float32(acc_k[j][0])
                                e1 = fx.Float32(acc_k[j][1])
                                sq_w = sq_w + e0 * e0 + e1 * e1
                            v4_lo = fx.Vector.from_elements(
                                [
                                    fx.Float32(acc_k[0][0]).bitcast(fx.Int32),
                                    fx.Float32(acc_k[0][1]).bitcast(fx.Int32),
                                    fx.Float32(acc_k[1][0]).bitcast(fx.Int32),
                                    fx.Float32(acc_k[1][1]).bitcast(fx.Int32),
                                ],
                                fx.Int32,
                            )
                            v4_hi = fx.Vector.from_elements(
                                [
                                    fx.Float32(acc_k[2][0]).bitcast(fx.Int32),
                                    fx.Float32(acc_k[2][1]).bitcast(fx.Int32),
                                    fx.Float32(acc_k[3][0]).bitcast(fx.Int32),
                                    fx.Float32(acc_k[3][1]).bitcast(fx.Int32),
                                ],
                                fx.Int32,
                            )
                            c_lds = (
                                sq_stage_base
                                + ck * fx.Int32(2048)
                                + lane * fx.Int32(16)
                            )
                            _lds_store_v4i32(c_lds, v4_lo)
                            _lds_store_v4i32(c_lds + fx.Int32(1024), v4_hi)
                if fx.const_expr(cfg.epi_mode != "raw_bf16"):
                    w_sq = _wave_sum_f32(sq_w)
                    if lane == fx.Int32(0):
                        _lds_store_i32(
                            lds_sq_base + wave_in_wg * fx.Int32(4),
                            w_sq.bitcast(fx.Int32),
                        )
                    isa.wait_lgkmcnt(0)
                    isa.s_barrier()
                    total_sq = fx.Float32(0.0)
                    for wv in fx.range_constexpr(cl.WAVES_PER_WG):
                        total_sq = total_sq + _lds_load_i32(
                            lds_sq_base + fx.Int32(wv * 4)
                        ).bitcast(fx.Float32)
                    isa.wait_lgkmcnt(0)
                    rstd = fx.Float32(
                        fmath.rsqrt(
                            total_sq * fx.Float32(1.0 / float(cfg.model_dim)) + eps_f32
                        )
                    )
                    rstd_pk = fx.Vector.from_elements([rstd, rstd], fx.Float32)
                    for k in fx.range_constexpr(max_cpw):
                        ck = fx.Int32(k * 8) + wave_in_wg
                        if ck < fx.Int32(n_chunks):
                            c_lds = (
                                sq_stage_base
                                + ck * fx.Int32(2048)
                                + lane * fx.Int32(16)
                            )
                            v4_lo = _lds_load_v4i32(c_lds)
                            v4_hi = _lds_load_v4i32(c_lds + fx.Int32(1024))
                            isa.wait_lgkmcnt(0)
                            acc_k = [
                                fx.Vector.from_elements(
                                    [
                                        fx.Int32(v4_lo[0]).bitcast(fx.Float32),
                                        fx.Int32(v4_lo[1]).bitcast(fx.Float32),
                                    ],
                                    fx.Float32,
                                ),
                                fx.Vector.from_elements(
                                    [
                                        fx.Int32(v4_lo[2]).bitcast(fx.Float32),
                                        fx.Int32(v4_lo[3]).bitcast(fx.Float32),
                                    ],
                                    fx.Float32,
                                ),
                                fx.Vector.from_elements(
                                    [
                                        fx.Int32(v4_hi[0]).bitcast(fx.Float32),
                                        fx.Int32(v4_hi[1]).bitcast(fx.Float32),
                                    ],
                                    fx.Float32,
                                ),
                                fx.Vector.from_elements(
                                    [
                                        fx.Int32(v4_hi[2]).bitcast(fx.Float32),
                                        fx.Int32(v4_hi[3]).bitcast(fx.Float32),
                                    ],
                                    fx.Float32,
                                ),
                            ]
                            _store_norm_or_raw(
                                acc_k, ck, out_row_soff, wt_vecs[k], rstd_pk
                            )
                    isa.s_barrier()
                r_loc = r_loc + grid_x_epi
        return

    wg_x_epi = fx.Int32(gpu.block_id("x"))
    grid_x_epi = fx.Int32(gpu.grid_dim.x)
    total_waves_epi = grid_x_epi * fx.Int32(cl.WAVES_PER_WG)
    eff_r_start = fx.Int32(0) if row_start_i32 is None else fx.Int32(row_start_i32)
    eff_r_end = valid_owner_rows_i32 if row_end_i32 is None else fx.Int32(row_end_i32)
    r_loc = eff_r_start + wave_in_wg * grid_x_epi + wg_x_epi
    while r_loc < eff_r_end:
        if fx.const_expr(True):
            # Accumulate u[0..D] across g = 0 .. world - 1 in deterministic order
            v_row = [fx.Float32(0.0)] * (n_chunks * 8)
            inbox_rsrc = isa.buf_rsrc(comb_inbox_slot_va, 0x7FFFF000)
            sq_sum_pre = fx.Float32(0.0)

            if fx.const_expr(cfg.dense_combine):
                row_u = r_loc // fx.Int32(cfg.wire_unit_rows)
                row_in_blk = r_loc % fx.Int32(cfg.wire_unit_rows)
                n_loads_per_chunk = cfg.world * (1 if cfg.wire_format == "bf16" else 3)
                use_2ahead_p2 = (n_chunks - n_chunks_pre >= 3) and (
                    2 * n_loads_per_chunk <= 63
                )
                if fx.const_expr(use_2ahead_p2):

                    def _issue_chunk_p2(c_idx_p2: int):
                        raw_c = []
                        for g in fx.range_constexpr(cfg.world):
                            g_i32 = fx.Int32(g)
                            blk_soff = (g_i32 * l_rows_unit + row_u) * fx.Int32(
                                cfg.d_wire_pitch
                            ) + fx.Int32(c_idx_p2 * cfg.wire_unit_bytes)
                            raw_c.append(
                                _issue_wire_8_loads(
                                    inbox_rsrc,
                                    blk_soff,
                                    row_in_blk,
                                    lane,
                                    wire_format=cfg.wire_format,
                                )
                            )
                        return raw_c

                    raw_cur = _issue_chunk_p2(n_chunks_pre)
                    raw_nxt = _issue_chunk_p2(n_chunks_pre + 1)
                    for c in fx.range_constexpr(n_chunks_pre, n_chunks):
                        if fx.const_expr(c + 2 < n_chunks):
                            raw_nxt2 = _issue_chunk_p2(c + 2)
                            rocdl.sched_barrier(0)
                            isa.wait_vmcnt(2 * n_loads_per_chunk)
                            rocdl.sched_barrier(0)
                        elif fx.const_expr(c + 1 < n_chunks):
                            rocdl.sched_barrier(0)
                            isa.wait_vmcnt(n_loads_per_chunk)
                            rocdl.sched_barrier(0)
                        else:
                            rocdl.sched_barrier(0)
                            isa.wait_vmcnt(0)
                            rocdl.sched_barrier(0)
                        if fx.const_expr(cfg.wire_format == "int4"):
                            acc_c = [fx.full(2, 0.0, fx.Float32)] * 4
                            with fx.fastmath("contract"):
                                for g in fx.range_constexpr(cfg.world):
                                    nib_dw, gb_dw, ew_val = raw_cur[g]
                                    gb = (
                                        gb_dw
                                        >> (
                                            ((lane >> fx.Int32(1)) & fx.Int32(3))
                                            * fx.Int32(8)
                                        )
                                    ) & fx.Int32(0xFF)
                                    step16d = _decode_step16d_f32(gb, ew_val)
                                    step_pk = fx.Vector.from_elements(
                                        [step16d, step16d], fx.Float32
                                    )
                                    raw_pk = _decode_int4x8_raw_pk(nib_dw)
                                    for j in fx.range_constexpr(4):
                                        if fx.const_expr(g == 0):
                                            acc_c[j] = raw_pk[j] * step_pk
                                        else:
                                            acc_c[j] = acc_c[j] + raw_pk[j] * step_pk
                            for j in fx.range_constexpr(4):
                                v_row[c * 8 + 2 * j] = fx.Float32(acc_c[j][0])
                                v_row[c * 8 + 2 * j + 1] = fx.Float32(acc_c[j][1])
                        else:
                            for g in fx.range_constexpr(cfg.world):
                                dec = _unpack_wire_8_loads(
                                    raw_cur[g], lane, wire_format=cfg.wire_format
                                )
                                for e in fx.range_constexpr(8):
                                    if fx.const_expr(g == 0):
                                        v_row[c * 8 + e] = dec[e]
                                    else:
                                        v_row[c * 8 + e] = v_row[c * 8 + e] + dec[e]
                        if fx.const_expr(cfg.epi_mode == "rmsnorm_only"):
                            for e in fx.range_constexpr(8):
                                val_e = v_row[c * 8 + e]
                                sq_sum_pre = sq_sum_pre + val_e * val_e
                        if fx.const_expr(c + 2 < n_chunks):
                            raw_cur = raw_nxt
                            raw_nxt = raw_nxt2
                        elif fx.const_expr(c + 1 < n_chunks):
                            raw_cur = raw_nxt
                elif fx.const_expr(n_chunks > n_chunks_pre and n_loads_per_chunk <= 63):
                    raw_cur = []
                    for g in fx.range_constexpr(cfg.world):
                        g_i32 = fx.Int32(g)
                        blk_soff = (g_i32 * l_rows_unit + row_u) * fx.Int32(
                            cfg.d_wire_pitch
                        ) + fx.Int32(n_chunks_pre * cfg.wire_unit_bytes)
                        raw_cur.append(
                            _issue_wire_8_loads(
                                inbox_rsrc,
                                blk_soff,
                                row_in_blk,
                                lane,
                                wire_format=cfg.wire_format,
                            )
                        )
                    for c in fx.range_constexpr(n_chunks_pre, n_chunks):
                        if fx.const_expr(c + 1 < n_chunks):
                            raw_nxt = []
                            for g in fx.range_constexpr(cfg.world):
                                g_i32 = fx.Int32(g)
                                blk_soff = (g_i32 * l_rows_unit + row_u) * fx.Int32(
                                    cfg.d_wire_pitch
                                ) + fx.Int32((c + 1) * cfg.wire_unit_bytes)
                                raw_nxt.append(
                                    _issue_wire_8_loads(
                                        inbox_rsrc,
                                        blk_soff,
                                        row_in_blk,
                                        lane,
                                        wire_format=cfg.wire_format,
                                    )
                                )
                            isa.wait_vmcnt(n_loads_per_chunk)
                            rocdl.sched_barrier(0)
                        else:
                            isa.wait_vmcnt(0)
                            rocdl.sched_barrier(0)
                        if fx.const_expr(cfg.wire_format == "int4"):
                            acc_c = [fx.full(2, 0.0, fx.Float32)] * 4
                            with fx.fastmath("contract"):
                                for g in fx.range_constexpr(cfg.world):
                                    nib_dw, gb_dw, ew_val = raw_cur[g]
                                    gb = (
                                        gb_dw
                                        >> (
                                            ((lane >> fx.Int32(1)) & fx.Int32(3))
                                            * fx.Int32(8)
                                        )
                                    ) & fx.Int32(0xFF)
                                    step16d = _decode_step16d_f32(gb, ew_val)
                                    step_pk = fx.Vector.from_elements(
                                        [step16d, step16d], fx.Float32
                                    )
                                    raw_pk = _decode_int4x8_raw_pk(nib_dw)
                                    for j in fx.range_constexpr(4):
                                        if fx.const_expr(g == 0):
                                            acc_c[j] = raw_pk[j] * step_pk
                                        else:
                                            acc_c[j] = acc_c[j] + raw_pk[j] * step_pk
                                    rocdl.sched_barrier(0)
                            for j in fx.range_constexpr(4):
                                v_row[c * 8 + 2 * j] = fx.Float32(acc_c[j][0])
                                v_row[c * 8 + 2 * j + 1] = fx.Float32(acc_c[j][1])
                        else:
                            for g in fx.range_constexpr(cfg.world):
                                dec = _unpack_wire_8_loads(
                                    raw_cur[g], lane, wire_format=cfg.wire_format
                                )
                                for e in fx.range_constexpr(8):
                                    if fx.const_expr(g == 0):
                                        v_row[c * 8 + e] = dec[e]
                                    else:
                                        v_row[c * 8 + e] = v_row[c * 8 + e] + dec[e]
                                rocdl.sched_barrier(0)
                        if fx.const_expr(cfg.epi_mode == "rmsnorm_only"):
                            for e in fx.range_constexpr(8):
                                val_e = v_row[c * 8 + e]
                                sq_sum_pre = sq_sum_pre + val_e * val_e
                            rocdl.sched_barrier(0)
                        if fx.const_expr(c + 1 < n_chunks):
                            raw_cur = raw_nxt
                else:
                    for c in fx.range_constexpr(n_chunks_pre, n_chunks):
                        raw_list = []
                        for g in fx.range_constexpr(cfg.world):
                            g_i32 = fx.Int32(g)
                            blk_soff = (g_i32 * l_rows_unit + row_u) * fx.Int32(
                                cfg.d_wire_pitch
                            ) + fx.Int32(c * cfg.wire_unit_bytes)
                            raw_list.append(
                                _issue_wire_8_loads(
                                    inbox_rsrc,
                                    blk_soff,
                                    row_in_blk,
                                    lane,
                                    wire_format=cfg.wire_format,
                                )
                            )
                        isa.wait_vmcnt(0)
                        rocdl.sched_barrier(0)
                        for g in fx.range_constexpr(cfg.world):
                            dec = _unpack_wire_8_loads(
                                raw_list[g], lane, wire_format=cfg.wire_format
                            )
                            for e in fx.range_constexpr(8):
                                if fx.const_expr(g == 0):
                                    v_row[c * 8 + e] = dec[e]
                                else:
                                    v_row[c * 8 + e] = v_row[c * 8 + e] + dec[e]
                            rocdl.sched_barrier(0)
                        if fx.const_expr(cfg.epi_mode == "rmsnorm_only"):
                            for e in fx.range_constexpr(8):
                                val_e = v_row[c * 8 + e]
                                sq_sum_pre = sq_sum_pre + val_e * val_e
                            rocdl.sched_barrier(0)
            else:
                g_row_u_list_fb: list[fx.Int32] = []
                g_row_in_blk_list: list[fx.Int32] = []
                hit_lane_fb = fx.Int32(-1)
                if fx.const_expr(disp_send_inv_va is not None):
                    if disp_send_inv_va != fx.Int64(0):
                        if (lane < fx.Int32(cfg.world)) & (
                            r_loc < valid_owner_rows_i32
                        ):
                            hit_lane_fb = isa.agent_ld_u32(
                                disp_send_inv_va
                                + fx.Int64(r_loc * fx.Int32(cfg.world) + lane)
                                * fx.Int64(4)
                            )
                    else:
                        for g in fx.range_constexpr(cfg.world):
                            cnt_g = isa.agent_ld_u32(
                                disp_send_cnts_va + fx.Int64(g * 4)
                            )
                            if (cnt_g > fx.Int32(0)) & (lane == fx.Int32(g)):
                                idx_arr_va = disp_send_idx_va + fx.Int64(g) * fx.Int64(
                                    l_rows_i32
                                ) * fx.Int64(4)
                                hit_lane_fb = _binary_search_sorted_i32(
                                    idx_arr_va, cnt_g, r_loc
                                )
                else:
                    for g in fx.range_constexpr(cfg.world):
                        cnt_g = isa.agent_ld_u32(disp_send_cnts_va + fx.Int64(g * 4))
                        if (cnt_g > fx.Int32(0)) & (lane == fx.Int32(g)):
                            idx_arr_va = disp_send_idx_va + fx.Int64(g) * fx.Int64(
                                l_rows_i32
                            ) * fx.Int64(4)
                            hit_lane_fb = _binary_search_sorted_i32(
                                idx_arr_va, cnt_g, r_loc
                            )
                for g in fx.range_constexpr(cfg.world):
                    i_found = fx.Int32(rocdl.readlane(T.i32, hit_lane_fb.ir_value(), g))
                    g_ru = fx.Int32(-1)
                    g_rib = fx.Int32(0)
                    if i_found >= fx.Int32(0):
                        g_rib = i_found % fx.Int32(cfg.wire_unit_rows)
                        g_ru = i_found // fx.Int32(cfg.wire_unit_rows)
                    g_row_u_list_fb.append(g_ru)
                    g_row_in_blk_list.append(g_rib)

                win_widths_fb = (
                    cfg.windows
                    if cfg.windows is not None
                    else (cfg.bd_win,) * cfg.n_win
                )
                chunk_meta_fb: list[tuple[int, int, int]] = []
                cur_c_fb = 0
                for w_val_fb in win_widths_fb:
                    nc_fb = w_val_fb // 512
                    for uc_fb in range(nc_fb):
                        chunk_meta_fb.append((cur_c_fb, nc_fb, uc_fb))
                    cur_c_fb += nc_fb

                for c in fx.range_constexpr(n_chunks_pre, n_chunks):
                    c_w_start, c_w_nc, c_u_col = chunk_meta_fb[c]
                    w_base_fb = (
                        fx.Int32(c_w_start * cfg.world * cfg.wire_unit_bytes)
                        * l_rows_unit
                    )
                    w_rect_fb = fx.Int32(c_w_nc * cfg.wire_unit_bytes)
                    u_col_fb = fx.Int32(c_u_col * cfg.wire_unit_bytes)
                    raw_list = []
                    for g in fx.range_constexpr(cfg.world):
                        if fx.const_expr(cfg.wire_format == "bf16"):
                            raw_g = fx.Vector.from_elements(
                                [fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)],
                                fx.Int32,
                            )
                        else:
                            raw_g = (fx.Int32(0), fx.Int32(0), fx.Int32(0))
                        g_ru = g_row_u_list_fb[g]
                        if g_ru >= fx.Int32(0):
                            g_blk_soff = (
                                w_base_fb
                                + (fx.Int32(g) * l_rows_unit + g_ru) * w_rect_fb
                                + u_col_fb
                            )
                            raw_g = _issue_wire_8_loads(
                                inbox_rsrc,
                                g_blk_soff,
                                g_row_in_blk_list[g],
                                lane,
                                wire_format=cfg.wire_format,
                            )
                        rocdl.sched_barrier(0)
                        raw_list.append(raw_g)
                    isa.wait_vmcnt(0)
                    rocdl.sched_barrier(0)
                    if fx.const_expr(cfg.wire_format == "int4"):
                        acc_c = [fx.full(2, 0.0, fx.Float32)] * 4
                        with fx.fastmath("contract"):
                            for g in fx.range_constexpr(cfg.world):
                                if g_row_u_list_fb[g] >= fx.Int32(0):
                                    nib_dw, gb_dw, ew_val = raw_list[g]
                                    gb = (
                                        gb_dw
                                        >> (
                                            ((lane >> fx.Int32(1)) & fx.Int32(3))
                                            * fx.Int32(8)
                                        )
                                    ) & fx.Int32(0xFF)
                                    step16d = _decode_step16d_f32(gb, ew_val)
                                    step_pk = fx.Vector.from_elements(
                                        [step16d, step16d], fx.Float32
                                    )
                                    raw_pk = _decode_int4x8_raw_pk(nib_dw)
                                    for j in fx.range_constexpr(4):
                                        acc_c[j] = acc_c[j] + raw_pk[j] * step_pk
                                rocdl.sched_barrier(0)
                        for j in fx.range_constexpr(4):
                            v_row[c * 8 + 2 * j] = fx.Float32(acc_c[j][0])
                            v_row[c * 8 + 2 * j + 1] = fx.Float32(acc_c[j][1])
                    else:
                        for g in fx.range_constexpr(cfg.world):
                            if g_row_u_list_fb[g] >= fx.Int32(0):
                                dec = _unpack_wire_8_loads(
                                    raw_list[g], lane, wire_format=cfg.wire_format
                                )
                                for e in fx.range_constexpr(8):
                                    v_row[c * 8 + e] = v_row[c * 8 + e] + dec[e]
                            rocdl.sched_barrier(0)
                    if fx.const_expr(cfg.epi_mode == "rmsnorm_only"):
                        for e in fx.range_constexpr(8):
                            val_e = v_row[c * 8 + e]
                            sq_sum_pre = sq_sum_pre + val_e * val_e
                        rocdl.sched_barrier(0)

            # Optional residual add + residual_out store
            if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
                res_in_rsrc = isa.buf_rsrc(owner_residual_va, owner_res_bytes)
                res_out_rsrc = isa.buf_rsrc(owner_residual_out_va, owner_res_bytes)
                ag_self_res_rsrc = (
                    isa.buf_rsrc(ag_self_res_va, owner_res_bytes)
                    if need_ag
                    else res_out_rsrc
                )
                res_row_soff = r_loc * fx.Int32(cfg.model_dim * 2)
                for c in fx.range_constexpr(n_chunks_pre, n_chunks):
                    v4_res = isa.buf_load_v4i32(
                        res_in_rsrc,
                        fx.Int32(c * 1024) + lane * fx.Int32(16),
                        res_row_soff,
                        aux=isa.AUX_SC1,
                    )
                    isa.wait_vmcnt(0)
                    res_out_words: list[fx.Int32] = []
                    for w_i in fx.range_constexpr(4):
                        r_lo, r_hi = _unpack_bf16x2(fx.Int32(v4_res[w_i]))
                        h_lo = v_row[c * 8 + 2 * w_i] + r_lo
                        h_hi = v_row[c * 8 + 2 * w_i + 1] + r_hi
                        v_row[c * 8 + 2 * w_i] = h_lo
                        v_row[c * 8 + 2 * w_i + 1] = h_hi
                        res_out_words.append(_pack_bf16x2(h_lo, h_hi))
                    v4_res_out = fx.Vector.from_elements(res_out_words, fx.Int32)
                    isa.buf_store_v4i32(
                        v4_res_out,
                        res_out_rsrc,
                        fx.Int32(c * 1024) + lane * fx.Int32(16),
                        res_row_soff,
                        aux=isa.AUX_SC1,
                    )
                    if fx.const_expr(need_ag):
                        isa.buf_store_v4i32(
                            v4_res_out,
                            ag_self_res_rsrc,
                            fx.Int32(c * 1024) + lane * fx.Int32(16),
                            res_row_soff,
                            aux=isa.AUX_SYS,
                        )

            # Optional RMSNorm
            if fx.const_expr(cfg.epi_mode != "raw_bf16"):
                rocdl.sched_barrier(0)
                if fx.const_expr(pipelined_owner_reduce):
                    if fx.const_expr(cfg.epi_mode == "rmsnorm_only"):
                        sq_fin = sq_sum_pre
                    else:
                        sq_fin = fx.Float32(0.0)
                        for idx in fx.range_constexpr(n_chunks_pre * 8, n_chunks * 8):
                            sq_fin = sq_fin + v_row[idx] * v_row[idx]
                    total_sq = _wave_sum_f32(sq_fin)
                    sq_rsrc = isa.buf_rsrc(
                        owner_sq_va, valid_owner_rows_i32 * fx.Int32(64)
                    )
                    for w_pre in fx.range_constexpr(cfg.n_win - 1):
                        sq_w_i32 = isa.buf_load_i32(
                            sq_rsrc,
                            fx.Int32(w_pre * 4),
                            r_loc * fx.Int32(64),
                            aux=isa.AUX_SC1,
                        )
                        isa.wait_vmcnt(0)
                        total_sq = total_sq + sq_w_i32.bitcast(fx.Float32)
                elif fx.const_expr(
                    cfg.epi_mode == "rmsnorm_only" and cfg.dense_combine
                ):
                    sq_sum = sq_sum_pre
                    total_sq = _wave_sum_f32(sq_sum)
                else:
                    sq_sum = fx.Float32(0.0)
                    for idx in fx.range_constexpr(n_chunks * 8):
                        sq_sum = sq_sum + v_row[idx] * v_row[idx]
                    total_sq = _wave_sum_f32(sq_sum)
                rstd = fx.Float32(
                    fmath.rsqrt(
                        total_sq * fx.Float32(1.0 / float(cfg.model_dim)) + eps_f32
                    )
                )
                rocdl.sched_barrier(0)

            if fx.const_expr(pipelined_owner_reduce and (not direct_raw_bf16_pipe)):
                u_rsrc = isa.buf_rsrc(
                    u_owner_va, valid_owner_rows_i32 * fx.Int32(cfg.model_dim * 4)
                )
                u_row_soff = r_loc * fx.Int32(cfg.model_dim * 4)
                for c in fx.range_constexpr(n_chunks_pre):
                    voff_u = fx.Int32(c * 2048) + lane * fx.Int32(32)
                    v4_u0 = isa.buf_load_v4i32(
                        u_rsrc, voff_u, u_row_soff, aux=isa.AUX_SC1
                    )
                    v4_u1 = isa.buf_load_v4i32(
                        u_rsrc, voff_u + fx.Int32(16), u_row_soff, aux=isa.AUX_SC1
                    )
                    isa.wait_vmcnt(0)
                    for e in fx.range_constexpr(4):
                        v_row[c * 8 + e] = fx.Int32(v4_u0[e]).bitcast(fx.Float32)
                        v_row[c * 8 + 4 + e] = fx.Int32(v4_u1[e]).bitcast(fx.Float32)

            out_rsrc = isa.buf_rsrc(owner_out_va, owner_out_bytes)
            ag_self_rsrc = (
                isa.buf_rsrc(ag_self_va, owner_out_bytes) if need_ag else out_rsrc
            )
            out_row_soff = r_loc * fx.Int32(cfg.out_row_bytes)
            c_out_start = n_chunks_pre if direct_raw_bf16_pipe else 0
            fused_norm_bf16 = (
                (cfg.epi_mode != "raw_bf16")
                and (cfg.out_dtype == "bf16")
                and (not direct_raw_bf16_pipe)
            )
            if fx.const_expr(cfg.epi_mode != "raw_bf16"):
                rstd_pk = fx.Vector.from_elements([rstd, rstd], fx.Float32)
                one_pk = fx.full(2, 1.0, fx.Float32)
                v4_wt_cur = _lds_load_v4i32(eff_wt_lds + lane * fx.Int32(16))
                for c in fx.range_constexpr(n_chunks):
                    if fx.const_expr(c + 1 < n_chunks):
                        v4_wt_nxt = _lds_load_v4i32(
                            eff_wt_lds + fx.Int32((c + 1) * 1024) + lane * fx.Int32(16)
                        )
                        isa.wait_lgkmcnt(1)
                    else:
                        isa.wait_lgkmcnt(0)
                    words: list[fx.Int32] = []
                    for w_i in fx.range_constexpr(4):
                        w_lo, w_hi = _unpack_bf16x2(fx.Int32(v4_wt_cur[w_i]))
                        w_pk = fx.Vector.from_elements([w_lo, w_hi], fx.Float32)
                        if fx.const_expr(cfg.unit_offset_norm):
                            w_pk = w_pk + one_pk
                        v_pk = fx.Vector.from_elements(
                            [v_row[c * 8 + 2 * w_i], v_row[c * 8 + 2 * w_i + 1]],
                            fx.Float32,
                        )
                        out_pk = (v_pk * rstd_pk) * w_pk
                        if fx.const_expr(fused_norm_bf16):
                            words.append(
                                _pack_bf16x2(
                                    fx.Float32(out_pk[0]), fx.Float32(out_pk[1])
                                )
                            )
                        else:
                            v_row[c * 8 + 2 * w_i] = fx.Float32(out_pk[0])
                            v_row[c * 8 + 2 * w_i + 1] = fx.Float32(out_pk[1])
                    if fx.const_expr(fused_norm_bf16):
                        v4_out = fx.Vector.from_elements(words, fx.Int32)
                        isa.buf_store_v4i32(
                            v4_out,
                            out_rsrc,
                            fx.Int32(c * 1024) + lane * fx.Int32(16),
                            out_row_soff,
                            aux=isa.AUX_NT,
                        )
                        if fx.const_expr(need_ag):
                            isa.buf_store_v4i32(
                                v4_out,
                                ag_self_rsrc,
                                fx.Int32(c * 1024) + lane * fx.Int32(16),
                                out_row_soff,
                                aux=isa.AUX_SYS,
                            )
                    if fx.const_expr(c + 1 < n_chunks):
                        v4_wt_cur = v4_wt_nxt

            # Emit output (bf16 / fp8 / fp4) to out_rsrc (+ ag_self_rsrc / ag_self_scale_rsrc if need_ag)
            if fx.const_expr(cfg.out_dtype == "bf16" and not fused_norm_bf16):
                for c in fx.range_constexpr(c_out_start, n_chunks):
                    words = [
                        _pack_bf16x2(v_row[c * 8 + 0], v_row[c * 8 + 1]),
                        _pack_bf16x2(v_row[c * 8 + 2], v_row[c * 8 + 3]),
                        _pack_bf16x2(v_row[c * 8 + 4], v_row[c * 8 + 5]),
                        _pack_bf16x2(v_row[c * 8 + 6], v_row[c * 8 + 7]),
                    ]
                    v4_out = fx.Vector.from_elements(words, fx.Int32)
                    isa.buf_store_v4i32(
                        v4_out,
                        out_rsrc,
                        fx.Int32(c * 1024) + lane * fx.Int32(16),
                        out_row_soff,
                        aux=isa.AUX_NT,
                    )
                    if fx.const_expr(need_ag):
                        isa.buf_store_v4i32(
                            v4_out,
                            ag_self_rsrc,
                            fx.Int32(c * 1024) + lane * fx.Int32(16),
                            out_row_soff,
                            aux=isa.AUX_SYS,
                        )
            elif fx.const_expr(cfg.out_dtype == "fp8"):
                out_scale_rsrc = isa.buf_rsrc(owner_scale_va, owner_scale_bytes)
                ag_self_scale_rsrc = (
                    isa.buf_rsrc(ag_self_scale_va, owner_scale_bytes)
                    if need_ag
                    else out_scale_rsrc
                )
                sc_row_soff = r_loc * fx.Int32(cfg.model_dim // 32)
                for c in fx.range_constexpr(n_chunks):
                    amax = fx.Float32(0.0)
                    for e in fx.range_constexpr(8):
                        amax = amax.maximumf(fmath.absf(v_row[c * 8 + e]))
                    g_amax = _dpp_amax_4lane(amax)
                    e8m0, qscale = isa.e8m0_from_amax_fp8(g_amax)
                    w0 = isa.pack_fp8x4_f32(v_row[c * 8 : c * 8 + 4], qscale)
                    w1 = isa.pack_fp8x4_f32(v_row[c * 8 + 4 : c * 8 + 8], qscale)
                    isa.buf_store_i32(
                        w0,
                        out_rsrc,
                        fx.Int32(c * 512) + lane * fx.Int32(8),
                        out_row_soff,
                        aux=isa.AUX_SC1,
                    )
                    isa.buf_store_i32(
                        w1,
                        out_rsrc,
                        fx.Int32(c * 512) + lane * fx.Int32(8) + fx.Int32(4),
                        out_row_soff,
                        aux=isa.AUX_SC1,
                    )
                    if fx.const_expr(need_ag):
                        isa.buf_store_i32(
                            w0,
                            ag_self_rsrc,
                            fx.Int32(c * 512) + lane * fx.Int32(8),
                            out_row_soff,
                            aux=isa.AUX_SYS,
                        )
                        isa.buf_store_i32(
                            w1,
                            ag_self_rsrc,
                            fx.Int32(c * 512) + lane * fx.Int32(8) + fx.Int32(4),
                            out_row_soff,
                            aux=isa.AUX_SYS,
                        )
                    b0 = isa.dpp_row_share_b32(e8m0, 0)
                    b1 = isa.dpp_row_share_b32(e8m0, 4)
                    b2 = isa.dpp_row_share_b32(e8m0, 8)
                    b3 = isa.dpp_row_share_b32(e8m0, 12)
                    sc_dw = (
                        (b0 & fx.Int32(0xFF))
                        | ((b1 & fx.Int32(0xFF)) << fx.Int32(8))
                        | ((b2 & fx.Int32(0xFF)) << fx.Int32(16))
                        | ((b3 & fx.Int32(0xFF)) << fx.Int32(24))
                    )
                    if (lane & fx.Int32(15)) == fx.Int32(0):
                        isa.buf_store_i32(
                            sc_dw,
                            out_scale_rsrc,
                            fx.Int32(c * 16) + (lane >> fx.Int32(4)) * fx.Int32(4),
                            sc_row_soff,
                            aux=isa.AUX_SC1,
                        )
                        if fx.const_expr(need_ag):
                            isa.buf_store_i32(
                                sc_dw,
                                ag_self_scale_rsrc,
                                fx.Int32(c * 16) + (lane >> fx.Int32(4)) * fx.Int32(4),
                                sc_row_soff,
                                aux=isa.AUX_SYS,
                            )
            elif fx.const_expr(cfg.out_dtype == "fp4"):
                # fp4
                out_scale_rsrc = isa.buf_rsrc(owner_scale_va, owner_scale_bytes)
                ag_self_scale_rsrc = (
                    isa.buf_rsrc(ag_self_scale_va, owner_scale_bytes)
                    if need_ag
                    else out_scale_rsrc
                )
                sc_row_soff = r_loc * fx.Int32(cfg.model_dim // 32)
                for c in fx.range_constexpr(n_chunks):
                    amax = fx.Float32(0.0)
                    for e in fx.range_constexpr(8):
                        amax = amax.maximumf(fmath.absf(v_row[c * 8 + e]))
                    g_amax = _dpp_amax_4lane(amax)
                    e8m0, qscale = isa.e8m0_from_amax_fp4(g_amax)
                    pk4 = isa.pack_fp4x8_f32(v_row[c * 8 : c * 8 + 8], qscale)
                    isa.buf_store_i32(
                        pk4,
                        out_rsrc,
                        fx.Int32(c * 256) + lane * fx.Int32(4),
                        out_row_soff,
                        aux=isa.AUX_SC1,
                    )
                    if fx.const_expr(need_ag):
                        isa.buf_store_i32(
                            pk4,
                            ag_self_rsrc,
                            fx.Int32(c * 256) + lane * fx.Int32(4),
                            out_row_soff,
                            aux=isa.AUX_SYS,
                        )
                    b0 = isa.dpp_row_share_b32(e8m0, 0)
                    b1 = isa.dpp_row_share_b32(e8m0, 4)
                    b2 = isa.dpp_row_share_b32(e8m0, 8)
                    b3 = isa.dpp_row_share_b32(e8m0, 12)
                    sc_dw = (
                        (b0 & fx.Int32(0xFF))
                        | ((b1 & fx.Int32(0xFF)) << fx.Int32(8))
                        | ((b2 & fx.Int32(0xFF)) << fx.Int32(16))
                        | ((b3 & fx.Int32(0xFF)) << fx.Int32(24))
                    )
                    if (lane & fx.Int32(15)) == fx.Int32(0):
                        isa.buf_store_i32(
                            sc_dw,
                            out_scale_rsrc,
                            fx.Int32(c * 16) + (lane >> fx.Int32(4)) * fx.Int32(4),
                            sc_row_soff,
                            aux=isa.AUX_SC1,
                        )
                        if fx.const_expr(need_ag):
                            isa.buf_store_i32(
                                sc_dw,
                                ag_self_scale_rsrc,
                                fx.Int32(c * 16) + (lane >> fx.Int32(4)) * fx.Int32(4),
                                sc_row_soff,
                                aux=isa.AUX_SYS,
                            )
        r_loc = r_loc + total_waves_epi


def compile_combine_epi_8w(cfg: CombineEpiConfig):
    """Compile standalone ksum+send (P1) and Combine+Epilogue (P2) 8w kernels."""
    ksum_lds_bytes = max(
        16,
        cl.WAVES_PER_WG * _INT4_LDS_STRIDE_PER_WAVE if cfg.wire_format == "int4" else 0,
    )
    ksum_lds_words = (ksum_lds_bytes + 3) // 4
    use_coop8_p2 = can_use_coop8_p2(cfg)
    if use_coop8_p2:
        if cfg.epi_mode == "raw_bf16":
            epi_lds_bytes = 16
        elif cfg.model_dim <= 8192:
            epi_lds_bytes = 64
        else:
            epi_lds_bytes = (cfg.model_dim // 512) * 2048 + 64
    else:
        epi_lds_bytes = max(16, cfg.model_dim * 2 if cfg.epi_mode != "raw_bf16" else 0)
    epi_lds_words = (epi_lds_bytes + 3) // 4
    suffix = (
        f"D{cfg.model_dim}_B{cfg.bd_win}_W{cfg.world}"
        f"_k{cfg.topk}_{cfg.p_dtype}_{cfg.wire_format}"
        f"_{'dense' if cfg.dense_combine else 'sparse'}"
        f"_{'sp' if cfg.output_sp else 'ag'}"
        f"_{cfg.epi_mode}_{cfg.out_dtype}"
        f"{'_uoff' if cfg.unit_offset_norm else ''}"
        f"{'_isp' if cfg.input_sp else ''}"
        f"{'_sdma' if cfg.force_sdma else ''}"
        f"{f'_r{cfg.tp2_relays}' if cfg.tp2_relays > 0 else ''}"
    )

    @flyc.kernel(name=f"gm_combine_epi_p1_{suffix}", known_block_size=[512, 1, 1])
    def ksum_send_kernel(
        p_in_va: fx.Int64,
        s8_in_va: fx.Int64,
        tok_part_off_va: fx.Int64,
        disp_recv_order_va: fx.Int64,
        disp_peer_counts_va: fx.Int64,
        send_buf_va: fx.Int64,
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        handles_va: fx.Int64,
        ctrl_va: fx.Int64,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        epoch_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        relay_bounce_tab_va: fx.Int64,
        relay_poll_tab_va: fx.Int64,
        win_idx_i32: fx.Int32,
    ):
        @fx.struct
        class KsumSharedBuf:
            buf: fx.Array[fx.Int32, ksum_lds_words]

        lds = (
            fx.SharedAllocator()
            .allocate(KsumSharedBuf)
            .buf.peek()
            .view(fx.make_layout(ksum_lds_words, 1))
        )
        lds_base = fx.Int32(fx.ptrtoint(fx.get_iter(lds)))

        eff_recv_order_va = fx.Int64(0) if cfg.dense_combine else disp_recv_order_va
        eff_peer_counts_va = fx.Int64(0) if cfg.dense_combine else disp_peer_counts_va
        eff_rb_va = (
            relay_bounce_tab_va
            if (cfg.world == 2 and cfg.tp2_relays > 0)
            else fx.Int64(0)
        )
        eff_rp_va = (
            relay_poll_tab_va
            if (cfg.world == 2 and cfg.tp2_relays > 0)
            else fx.Int64(0)
        )

        if fx.const_expr(cfg.n_win > 1):
            m_part_rows = fx.Int32(0)
            part_tok_total = (
                fx.Int32(cfg.world) * l_rows_i32 if cfg.input_sp else t_global_i32
            )
            if tok_part_off_va != fx.Int64(0):
                m_part_rows = isa.agent_ld_u32(
                    tok_part_off_va + fx.Int64(part_tok_total) * fx.Int64(4)
                )
            else:
                m_part_rows = part_tok_total * fx.Int32(cfg.topk)

            p_win_stride = fx.Int64(cfg.bd_win * (1 if cfg.p_dtype == "fp8" else 2))
            s8_win_stride = fx.Int64(cl.s8_row_stride(cfg.bd_win))
            send_win_stride = (
                fx.Int64(cfg.world)
                * fx.Int64(l_rows_i32 // fx.Int32(cfg.wire_unit_rows))
                * fx.Int64(cfg.rect_x)
            )
            if fx.const_expr(
                cfg.dense_combine
                and cfg.wire_format == "int4"
                and (cfg.windows is None or len(set(cfg.windows)) == 1)
            ):
                tid = fx.Int32(gpu.thread_id("x"))
                wg_x = fx.Int32(gpu.block_id("x"))
                grid_x = fx.Int32(gpu.grid_dim.x)
                wave_in_wg = tid // fx.Int32(64)
                lane = tid % fx.Int32(64)
                remapped_wg = ((grid_x & fx.Int32(7)) == fx.Int32(0)).select(
                    (wg_x & fx.Int32(7)) * grid_x.shrui(fx.Int32(3))
                    + wg_x.shrui(fx.Int32(3)),
                    wg_x,
                )
                global_wave = remapped_wg * fx.Int32(cl.WAVES_PER_WG) + wave_in_wg
                total_waves = grid_x * fx.Int32(cl.WAVES_PER_WG)

                l_rows_unit = l_rows_i32 // fx.Int32(cfg.wire_unit_rows)
                n_unit_cols_rt = fx.Int32(cfg.bd_win // 512)
                rect_x_rt = n_unit_cols_rt * fx.Int32(cfg.wire_unit_bytes)
                chunks_per_band = l_rows_unit * n_unit_cols_rt
                n_bands = fx.Int32(cfg.n_win * cfg.world)
                total_chunks = n_bands * chunks_per_band

                slot = epoch_i32 & fx.Int32(1)
                ctrl_slot_va = ctrl_va + fx.Int64(slot) * fx.Int64(
                    cl.CTRL_WORDS_PER_SLOT * 4
                )
                eff_valid_per_rank = (
                    (fx.Int32(valid_rows_per_rank_i32) >= fx.Int32(0)).select(
                        fx.Int32(valid_rows_per_rank_i32), l_rows_i32
                    )
                    if cfg.input_sp
                    else l_rows_i32
                )
                raw_slot_bytes = (
                    fx.Int64(cfg.world)
                    * fx.Int64(l_rows_unit)
                    * fx.Int64(cfg.d_wire_pitch)
                )
                eff_comb_slot_bytes = (
                    (raw_slot_bytes + fx.Int64(4095)) // fx.Int64(4096)
                ) * fx.Int64(4096)
                comb_inbox_slot_off = (
                    fx.Int64(cl.FLAG_REGION_BYTES)
                    + fx.Int64(slot) * eff_comb_slot_bytes
                )
                lds_wave_base = lds_base + wave_in_wg * fx.Int32(
                    _INT4_LDS_STRIDE_PER_WAVE
                )

                if chunks_per_band > fx.Int32(0):
                    q_it = total_chunks // total_waves
                    rem_it = total_chunks % total_waves
                    item_start = global_wave * q_it + (global_wave < rem_it).select(
                        global_wave, rem_it
                    )
                    item_cnt = q_it + (global_wave < rem_it).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                    item_end = item_start + item_cnt

                    if item_cnt > fx.Int32(0):
                        if fx.const_expr(
                            cfg.world <= 1 or cfg.force_sdma or cfg.tp2_relays > 0
                        ):
                            use_cu_push_i32 = fx.Int32(0)
                        else:
                            max_pkt_bytes = cl.CU_PUSH_MAX_PHASE_BYTES // (
                                (cfg.world - 1) * cfg.n_win
                            )
                            use_cu_push_i32 = (
                                (l_rows_unit * rect_x_rt) <= fx.Int32(max_pkt_bytes)
                            ).select(fx.Int32(1), fx.Int32(0))

                        lane_mod32 = lane & fx.Int32(31)
                        is_hi_pair = lane >= fx.Int32(32)
                        r_sub01 = is_hi_pair.select(fx.Int32(1), fx.Int32(0))
                        r_sub23 = is_hi_pair.select(fx.Int32(3), fx.Int32(2))
                        bd_rt = fx.Int32(cfg.bd_win)

                        band_cur = item_start // chunks_per_band
                        band_end = (item_end - fx.Int32(1)) // chunks_per_band
                        while band_cur <= band_end:
                            w_cur = band_cur // fx.Int32(cfg.world)
                            step = band_cur % fx.Int32(cfg.world)
                            if fx.const_expr(cfg.world > 1):
                                b = (rank_i32 + fx.Int32(1) + step) % fx.Int32(
                                    cfg.world
                                )
                            else:
                                b = fx.Int32(0)
                            is_self = b == rank_i32
                            col_off_w = w_cur * fx.Int32(cfg.bd_win)

                            p_in_w = (
                                p_in_va
                                + fx.Int64(w_cur) * fx.Int64(m_part_rows) * p_win_stride
                            )
                            s8_in_w = (
                                s8_in_va
                                + fx.Int64(w_cur)
                                * fx.Int64(m_part_rows)
                                * s8_win_stride
                            )
                            send_buf_w = send_buf_va + fx.Int64(w_cur) * send_win_stride

                            dst_base_va = fx.Int64(0)
                            dst_pitch = fx.Int32(0)
                            if is_self:
                                dst_base_va = (
                                    ipc_me_va
                                    + comb_inbox_slot_off
                                    + fx.Int64(rank_i32)
                                    * fx.Int64(l_rows_unit)
                                    * fx.Int64(cfg.d_wire_pitch)
                                    + fx.Int64(col_off_w // fx.Int32(512))
                                    * fx.Int64(cfg.wire_unit_bytes)
                                )
                                dst_pitch = fx.Int32(cfg.d_wire_pitch)
                            elif use_cu_push_i32 != fx.Int32(0):
                                peer_ipc_va_k = isa.agent_ld_u64(
                                    peer_ipc_tab_va + fx.Int64(b) * fx.Int64(8)
                                )
                                dst_base_va = (
                                    peer_ipc_va_k
                                    + comb_inbox_slot_off
                                    + fx.Int64(rank_i32)
                                    * fx.Int64(l_rows_unit)
                                    * fx.Int64(cfg.d_wire_pitch)
                                    + fx.Int64(col_off_w // fx.Int32(512))
                                    * fx.Int64(cfg.wire_unit_bytes)
                                )
                                dst_pitch = fx.Int32(cfg.d_wire_pitch)
                            else:
                                dst_base_va = send_buf_w + fx.Int64(b) * fx.Int64(
                                    l_rows_unit
                                ) * fx.Int64(rect_x_rt)
                                dst_pitch = rect_x_rt

                            p_rsrc = isa.buf_rsrc(p_in_w, 0x7FFFF000)
                            s8_rsrc = (
                                isa.buf_rsrc(s8_in_w, 0x7FFFF000)
                                if cfg.p_dtype == "fp8"
                                else p_rsrc
                            )
                            dst_rsrc = isa.buf_rsrc(dst_base_va, 0x7FFFF000)

                            band_base = band_cur * chunks_per_band
                            c_start = (item_start > band_base).select(
                                item_start - band_base, fx.Int32(0)
                            )
                            band_hi = band_base + chunks_per_band
                            c_end = (item_end < band_hi).select(
                                item_end - band_base, chunks_per_band
                            )
                            c_done = c_end - c_start

                            p_aux_p1 = (
                                isa.AUX_SC1_NT if cfg.p_streaming_nt else isa.AUX_NT
                            )
                            sc_aux_p1 = (
                                isa.AUX_SC1
                                if p_aux_p1 == isa.AUX_SC1_NT
                                else isa.AUX_NONE
                            )
                            pipe_p1 = min(8, cfg.topk)
                            use_batched_s8_p1 = cfg.p_dtype == "fp8"
                            n_nxt_loads_p1 = (
                                (pipe_p1 + 1) if use_batched_s8_p1 else (pipe_p1 * 2)
                            )
                            s8_stride_p1 = (
                                ((bd_rt // fx.Int32(cl.MX_SCALE_GROUP)) + fx.Int32(15))
                                // fx.Int32(16)
                                * fx.Int32(16)
                            )
                            s8_r_off_p1 = lane_mod32 >> fx.Int32(2)
                            s8_dw_off_p1 = (lane_mod32 & fx.Int32(3)) << fx.Int32(2)
                            s8_bperm_base_p1 = (
                                (lane & fx.Int32(32)) + (lane_mod32 >> fx.Int32(3))
                            ) << fx.Int32(2)
                            s8_shift_p1 = (
                                (lane_mod32 >> fx.Int32(1)) & fx.Int32(3)
                            ) << fx.Int32(3)

                            def _issue_p1_batch(row_base: fx.Int32, col_b: fx.Int32):
                                if fx.const_expr(use_batched_s8_p1):
                                    p_v4s = [
                                        isa.buf_load_v4i32(
                                            p_rsrc,
                                            (row_base + fx.Int32(p)) * bd_rt + col_b,
                                            0,
                                            aux=p_aux_p1,
                                        )
                                        for p in fx.range_constexpr(pipe_p1)
                                    ]
                                    s8_col_b = (col_b >> fx.Int32(9)) << fx.Int32(4)
                                    s8_voff = (
                                        (s8_r_off_p1 < fx.Int32(pipe_p1)).select(
                                            (row_base + s8_r_off_p1) * s8_stride_p1
                                            + s8_col_b
                                            + s8_dw_off_p1,
                                            fx.Int32(cl.DROP_OFF),
                                        )
                                        if fx.const_expr(pipe_p1 < 8)
                                        else (
                                            (row_base + s8_r_off_p1) * s8_stride_p1
                                            + s8_col_b
                                            + s8_dw_off_p1
                                        )
                                    )
                                    s8_b = isa.buf_load_i32(
                                        s8_rsrc, s8_voff, 0, aux=sc_aux_p1
                                    )
                                    return p_v4s, s8_b
                                slots_bf = [
                                    _issue_partial_16_loads(
                                        p_rsrc,
                                        s8_rsrc,
                                        row_base + fx.Int32(p),
                                        col_b,
                                        bd_rt,
                                        p_dtype=cfg.p_dtype,
                                        aux=p_aux_p1,
                                    )
                                    for p in fx.range_constexpr(pipe_p1)
                                ]
                                return slots_bf, fx.Int32(0)

                            def _accum_p1_batch(
                                acc_pk, p_slots, s8_in: fx.Int32, col_b: fx.Int32
                            ):
                                out_pk = [acc_pk[i] for i in fx.range_constexpr(8)]
                                if fx.const_expr(use_batched_s8_p1):
                                    # Pipeline ds_bpermute 2-ahead (+2 VGPRs) to hide ~20-cycle LDS latency
                                    # behind 8x cvt_scalef32_pk_f32_fp8 + 8x v_pk_add_f32.
                                    n_sc_q = min(2, pipe_p1)
                                    sc_q = [
                                        fx.Int32(
                                            rocdl.ds_bpermute(
                                                T.i32,
                                                (
                                                    s8_bperm_base_p1 + fx.Int32(p * 16)
                                                ).ir_value(),
                                                s8_in.ir_value(),
                                            )
                                        )
                                        for p in fx.range_constexpr(n_sc_q)
                                    ]
                                    for p in fx.range_constexpr(pipe_p1):
                                        sc_dw_p = sc_q[p & 1]
                                        if fx.const_expr(p + 2 < pipe_p1):
                                            sc_q[p & 1] = fx.Int32(
                                                rocdl.ds_bpermute(
                                                    T.i32,
                                                    (
                                                        s8_bperm_base_p1
                                                        + fx.Int32((p + 2) * 16)
                                                    ).ir_value(),
                                                    s8_in.ir_value(),
                                                )
                                            )
                                        e8m0 = (sc_dw_p >> s8_shift_p1) & fx.Int32(0xFF)
                                        sc = (
                                            (e8m0 << fx.Int32(23))
                                            .bitcast(fx.Float32)
                                            .ir_value()
                                        )
                                        v4 = p_slots[p]
                                        for i in fx.range_constexpr(4):
                                            w = fx.Int32(v4[i]).ir_value()
                                            v_lo = fx.Vector(
                                                rocdl.cvt_scalef32_pk_f32_fp8(
                                                    T.vec(2, T.f32), w, sc, False
                                                )
                                            )
                                            v_hi = fx.Vector(
                                                rocdl.cvt_scalef32_pk_f32_fp8(
                                                    T.vec(2, T.f32), w, sc, True
                                                )
                                            )
                                            out_pk[2 * i] = out_pk[2 * i] + v_lo
                                            out_pk[2 * i + 1] = out_pk[2 * i + 1] + v_hi
                                    return out_pk
                                for p in fx.range_constexpr(pipe_p1):
                                    vals_pk = _unpack_partial_16_loads_pk(
                                        p_slots[p],
                                        col_b,
                                        p_dtype=cfg.p_dtype,
                                    )
                                    for i in fx.range_constexpr(8):
                                        out_pk[i] = out_pk[i] + vals_pk[i]
                                return out_pk

                            def _run_p1_chunk_body(
                                p_in,
                                s8_in: fx.Int32,
                                rs0: fx.Int32,
                                kc0: fx.Int32,
                                rs1: fx.Int32,
                                kc1: fx.Int32,
                                col_c: fx.Int32,
                                dst_soff_c: fx.Int32,
                                *,
                                prefetch_next: bool,
                                col_nxt: fx.Int32,
                            ):
                                acc0_pk = [fx.full(2, 0.0, fx.Float32)] * 8
                                acc1_pk = [fx.full(2, 0.0, fx.Float32)] * 8
                                p_cur_loc = [
                                    p_in[p] for p in fx.range_constexpr(pipe_p1)
                                ]
                                s8_cur_loc = s8_in
                                j0 = fx.Int32(pipe_p1)
                                while (j0 + fx.Int32(pipe_p1)) <= kc0:
                                    p_nxt, s8_nxt = _issue_p1_batch(rs0 + j0, col_c)
                                    rocdl.sched_barrier(0)
                                    isa.wait_vmcnt(n_nxt_loads_p1)
                                    rocdl.sched_barrier(0)
                                    res0_pk = _accum_p1_batch(
                                        acc0_pk, p_cur_loc, s8_cur_loc, col_c
                                    )
                                    for i in fx.range_constexpr(8):
                                        acc0_pk[i] = res0_pk[i]
                                    for p in fx.range_constexpr(pipe_p1):
                                        p_cur_loc[p] = p_nxt[p]
                                    s8_cur_loc = s8_nxt
                                    j0 = j0 + fx.Int32(pipe_p1)

                                # Prefetch Pair 1's first pipe_p1 slots while unpacking Pair 0's final slots
                                p_p1, s8_p1 = _issue_p1_batch(rs1, col_c)
                                rocdl.sched_barrier(0)
                                isa.wait_vmcnt(n_nxt_loads_p1)
                                rocdl.sched_barrier(0)
                                res0_pk = _accum_p1_batch(
                                    acc0_pk, p_cur_loc, s8_cur_loc, col_c
                                )
                                for i in fx.range_constexpr(8):
                                    acc0_pk[i] = res0_pk[i]
                                while j0 < kc0:
                                    raw_j0 = _issue_partial_16_loads(
                                        p_rsrc,
                                        s8_rsrc,
                                        rs0 + j0,
                                        col_c,
                                        bd_rt,
                                        p_dtype=cfg.p_dtype,
                                        aux=p_aux_p1,
                                    )
                                    isa.wait_vmcnt(0)
                                    vals_pk = _unpack_partial_16_loads_pk(
                                        raw_j0, col_c, p_dtype=cfg.p_dtype
                                    )
                                    for i in fx.range_constexpr(8):
                                        acc0_pk[i] = acc0_pk[i] + vals_pk[i]
                                    j0 = j0 + fx.Int32(1)

                                # Pair 1 main loop
                                j1 = fx.Int32(pipe_p1)
                                while (j1 + fx.Int32(pipe_p1)) <= kc1:
                                    p_nxt, s8_nxt = _issue_p1_batch(rs1 + j1, col_c)
                                    rocdl.sched_barrier(0)
                                    isa.wait_vmcnt(n_nxt_loads_p1)
                                    rocdl.sched_barrier(0)
                                    res1_pk = _accum_p1_batch(
                                        acc1_pk, p_p1, s8_p1, col_c
                                    )
                                    for i in fx.range_constexpr(8):
                                        acc1_pk[i] = res1_pk[i]
                                    for p in fx.range_constexpr(pipe_p1):
                                        p_p1[p] = p_nxt[p]
                                    s8_p1 = s8_nxt
                                    j1 = j1 + fx.Int32(pipe_p1)

                                # Inter-chunk prefetch: issue next col's Pair 0 first pipe_p1 loads BEFORE Pair 1 tail unpack + INT4 encode + AUX_SYS stores
                                if fx.const_expr(prefetch_next):
                                    p_next_p0, s8_next_p0 = _issue_p1_batch(
                                        rs0, col_nxt
                                    )
                                    rocdl.sched_barrier(0)
                                    isa.wait_vmcnt(n_nxt_loads_p1)
                                    rocdl.sched_barrier(0)
                                else:
                                    p_next_p0 = p_p1
                                    s8_next_p0 = s8_p1
                                    isa.wait_vmcnt(0)

                                res1_pk = _accum_p1_batch(acc1_pk, p_p1, s8_p1, col_c)
                                for i in fx.range_constexpr(8):
                                    acc1_pk[i] = res1_pk[i]
                                while j1 < kc1:
                                    raw_j1 = _issue_partial_16_loads(
                                        p_rsrc,
                                        s8_rsrc,
                                        rs1 + j1,
                                        col_c,
                                        bd_rt,
                                        p_dtype=cfg.p_dtype,
                                        aux=p_aux_p1,
                                    )
                                    isa.wait_vmcnt(0)
                                    vals_pk = _unpack_partial_16_loads_pk(
                                        raw_j1, col_c, p_dtype=cfg.p_dtype
                                    )
                                    for i in fx.range_constexpr(8):
                                        acc1_pk[i] = acc1_pk[i] + vals_pk[i]
                                    j1 = j1 + fx.Int32(1)

                                a0_f: list[fx.Float32] = []
                                a1_f: list[fx.Float32] = []
                                for i in fx.range_constexpr(8):
                                    a0_f.append(fx.Float32(acc0_pk[i][0]))
                                    a0_f.append(fx.Float32(acc0_pk[i][1]))
                                    a1_f.append(fx.Float32(acc1_pk[i][0]))
                                    a1_f.append(fx.Float32(acc1_pk[i][1]))
                                _encode_int4_block_to_dst(
                                    tuple(a0_f),
                                    tuple(a1_f),
                                    lane,
                                    lds_wave_base,
                                    dst_rsrc,
                                    dst_soff_c,
                                    aux=isa.AUX_SYS,
                                )
                                return p_next_p0, s8_next_p0

                            c_idx = c_start
                            while c_idx < c_end:
                                unit_row = c_idx // n_unit_cols_rt
                                unit_col = c_idx % n_unit_cols_rt
                                next_row_c = (unit_row + fx.Int32(1)) * n_unit_cols_rt
                                row_c_end = (next_row_c < c_end).select(
                                    next_row_c, c_end
                                )
                                row01 = unit_row * fx.Int32(4) + r_sub01
                                row23 = unit_row * fx.Int32(4) + r_sub23
                                t01 = b * l_rows_i32 + row01
                                v01 = (
                                    row01 < eff_valid_per_rank
                                    if cfg.input_sp
                                    else t01 < t_global_i32
                                )
                                t23 = b * l_rows_i32 + row23
                                v23 = (
                                    row23 < eff_valid_per_rank
                                    if cfg.input_sp
                                    else t23 < t_global_i32
                                )
                                all_v0123 = fx.Int64(
                                    rocdl.ballot(
                                        fx.Int64.ir_type, (v01 & v23).ir_value()
                                    )
                                ) == fx.Int64(-1)
                                if all_v0123:
                                    rs0_u = fx.Int32(0)
                                    kc0_u = fx.Int32(0)
                                    rs1_u = fx.Int32(0)
                                    kc1_u = fx.Int32(0)
                                    if tok_part_off_va != fx.Int64(0):
                                        rs0_u = isa.agent_ld_u32(
                                            tok_part_off_va
                                            + fx.Int64(t01) * fx.Int64(4)
                                        )
                                        re0_u = isa.agent_ld_u32(
                                            tok_part_off_va
                                            + fx.Int64(t01 + fx.Int32(1)) * fx.Int64(4)
                                        )
                                        kc0_u = re0_u - rs0_u
                                        rs1_u = isa.agent_ld_u32(
                                            tok_part_off_va
                                            + fx.Int64(t23) * fx.Int64(4)
                                        )
                                        re1_u = isa.agent_ld_u32(
                                            tok_part_off_va
                                            + fx.Int64(t23 + fx.Int32(1)) * fx.Int64(4)
                                        )
                                        kc1_u = re1_u - rs1_u
                                    else:
                                        rs0_u = t01 * fx.Int32(cfg.topk)
                                        kc0_u = fx.Int32(cfg.topk)
                                        rs1_u = t23 * fx.Int32(cfg.topk)
                                        kc1_u = fx.Int32(cfg.topk)

                                    all_pipe_ok = fx.Int64(
                                        rocdl.ballot(
                                            fx.Int64.ir_type,
                                            (
                                                (kc0_u >= fx.Int32(pipe_p1))
                                                & (kc1_u >= fx.Int32(pipe_p1))
                                            ).ir_value(),
                                        )
                                    ) == fx.Int64(-1)
                                    if fx.const_expr(pipe_p1 >= 2) and all_pipe_ok:
                                        col_c = unit_col * fx.Int32(
                                            512
                                        ) + lane_mod32 * fx.Int32(16)
                                        dst_soff_c = (
                                            unit_row * dst_pitch
                                            + unit_col * fx.Int32(cfg.wire_unit_bytes)
                                        )
                                        p_pipe, s8_pipe = _issue_p1_batch(rs0_u, col_c)
                                        while (c_idx + fx.Int32(1)) < row_c_end:
                                            col_nxt = col_c + fx.Int32(512)
                                            p_nxt_pipe, s8_nxt_pipe = (
                                                _run_p1_chunk_body(
                                                    p_pipe,
                                                    s8_pipe,
                                                    rs0_u,
                                                    kc0_u,
                                                    rs1_u,
                                                    kc1_u,
                                                    col_c,
                                                    dst_soff_c,
                                                    prefetch_next=True,
                                                    col_nxt=col_nxt,
                                                )
                                            )
                                            for p in fx.range_constexpr(pipe_p1):
                                                p_pipe[p] = p_nxt_pipe[p]
                                            s8_pipe = s8_nxt_pipe
                                            col_c = col_nxt
                                            dst_soff_c = dst_soff_c + fx.Int32(
                                                cfg.wire_unit_bytes
                                            )
                                            c_idx = c_idx + fx.Int32(1)
                                        _run_p1_chunk_body(
                                            p_pipe,
                                            s8_pipe,
                                            rs0_u,
                                            kc0_u,
                                            rs1_u,
                                            kc1_u,
                                            col_c,
                                            dst_soff_c,
                                            prefetch_next=False,
                                            col_nxt=col_c,
                                        )
                                        c_idx = c_idx + fx.Int32(1)
                                    else:
                                        while c_idx < row_c_end:
                                            uc = c_idx % n_unit_cols_rt
                                            col_in_512 = uc * fx.Int32(
                                                512
                                            ) + lane_mod32 * fx.Int32(16)
                                            dst_soff = (
                                                unit_row * dst_pitch
                                                + uc * fx.Int32(cfg.wire_unit_bytes)
                                            )
                                            a0_t, a1_t = _ksum_pair_16_elems(
                                                p_rsrc,
                                                s8_rsrc,
                                                tok_part_off_va,
                                                t01,
                                                t23,
                                                col_in_512,
                                                lane_mod32,
                                                bd_win=bd_rt,
                                                topk=cfg.topk,
                                                p_dtype=cfg.p_dtype,
                                                p_streaming_nt=cfg.p_streaming_nt,
                                                ep_size=cfg.ep_size,
                                            )
                                            _encode_int4_block_to_dst(
                                                a0_t,
                                                a1_t,
                                                lane,
                                                lds_wave_base,
                                                dst_rsrc,
                                                dst_soff,
                                                aux=isa.AUX_SYS,
                                            )
                                            c_idx = c_idx + fx.Int32(1)
                                else:
                                    while c_idx < row_c_end:
                                        uc = c_idx % n_unit_cols_rt
                                        col_in_512 = uc * fx.Int32(
                                            512
                                        ) + lane_mod32 * fx.Int32(16)
                                        dst_soff = unit_row * dst_pitch + uc * fx.Int32(
                                            cfg.wire_unit_bytes
                                        )
                                        acc0 = [fx.Float32(0.0)] * 16
                                        acc1 = [fx.Float32(0.0)] * 16
                                        if v01:
                                            acc0 = list(
                                                _ksum_row_16_elems(
                                                    p_rsrc,
                                                    s8_rsrc,
                                                    tok_part_off_va,
                                                    t01,
                                                    col_in_512,
                                                    lane_mod32,
                                                    bd_win=bd_rt,
                                                    topk=cfg.topk,
                                                    p_dtype=cfg.p_dtype,
                                                    p_streaming_nt=cfg.p_streaming_nt,
                                                )
                                            )
                                        if v23:
                                            acc1 = list(
                                                _ksum_row_16_elems(
                                                    p_rsrc,
                                                    s8_rsrc,
                                                    tok_part_off_va,
                                                    t23,
                                                    col_in_512,
                                                    lane_mod32,
                                                    bd_win=bd_rt,
                                                    topk=cfg.topk,
                                                    p_dtype=cfg.p_dtype,
                                                    p_streaming_nt=cfg.p_streaming_nt,
                                                )
                                            )
                                        _encode_int4_block_to_dst(
                                            tuple(acc0),
                                            tuple(acc1),
                                            lane,
                                            lds_wave_base,
                                            dst_rsrc,
                                            dst_soff,
                                            aux=isa.AUX_SYS,
                                        )
                                        c_idx = c_idx + fx.Int32(1)

                            if (cfg.world > 1) and (~is_self):
                                isa.wait_vmcnt(0)
                                done_va = ctrl_slot_va + (
                                    fx.Int64(cl.CTRL_BAND_ENC_DONE_BASE)
                                    + (
                                        (fx.Int64(w_cur) & fx.Int64(15)) * fx.Int64(8)
                                        + fx.Int64(step)
                                    )
                                    * fx.Int64(32)
                                ) * fx.Int64(4)
                                done_prev = _wave_atomic_add_i32(done_va, c_done, lane)
                                if ((done_prev + c_done) == chunks_per_band) & (
                                    lane == fx.Int32(0)
                                ):
                                    peer_ipc_va_t = isa.agent_ld_u64(
                                        peer_ipc_tab_va + fx.Int64(b) * fx.Int64(8)
                                    )
                                    send_band_va_t = send_buf_w + fx.Int64(
                                        b
                                    ) * fx.Int64(l_rows_unit) * fx.Int64(rect_x_rt)
                                    _trigger_band_transport(
                                        peer_rank=b,
                                        rank_i32=rank_i32,
                                        win_idx_i32=w_cur,
                                        epoch_i32=epoch_i32,
                                        l_rows_unit=l_rows_unit,
                                        t_act_unit=l_rows_unit,
                                        use_cu_push=(use_cu_push_i32 != fx.Int32(0)),
                                        send_band_va=send_band_va_t,
                                        peer_ipc_va=peer_ipc_va_t,
                                        ipc_me_va=ipc_me_va,
                                        handles_va=handles_va,
                                        comb_inbox_slot_off=comb_inbox_slot_off,
                                        col_off_i32=col_off_w,
                                        l_rows_i32=l_rows_i32,
                                        relay_bounce_tab_va=fx.Int64(eff_rb_va),
                                        relay_poll_tab_va=fx.Int64(eff_rp_va),
                                        cfg=cfg,
                                        rect_x_i32=rect_x_rt,
                                    )
                            band_cur = band_cur + fx.Int32(1)
                else:
                    if fx.const_expr(cfg.world > 1):
                        if (global_wave == fx.Int32(0)) & (lane == fx.Int32(0)):
                            w_cur = fx.Int32(0)
                            while w_cur < fx.Int32(cfg.n_win):
                                col_off_w = w_cur * fx.Int32(cfg.bd_win)
                                send_buf_w = (
                                    send_buf_va + fx.Int64(w_cur) * send_win_stride
                                )
                                step = fx.Int32(0)
                                while step < fx.Int32(cfg.world):
                                    b = (rank_i32 + fx.Int32(1) + step) % fx.Int32(
                                        cfg.world
                                    )
                                    if b != rank_i32:
                                        peer_ipc_va_t = isa.agent_ld_u64(
                                            peer_ipc_tab_va + fx.Int64(b) * fx.Int64(8)
                                        )
                                        _trigger_band_transport(
                                            peer_rank=b,
                                            rank_i32=rank_i32,
                                            win_idx_i32=w_cur,
                                            epoch_i32=epoch_i32,
                                            l_rows_unit=fx.Int32(0),
                                            t_act_unit=fx.Int32(0),
                                            use_cu_push=False,
                                            send_band_va=send_buf_w,
                                            peer_ipc_va=peer_ipc_va_t,
                                            ipc_me_va=ipc_me_va,
                                            handles_va=handles_va,
                                            comb_inbox_slot_off=comb_inbox_slot_off,
                                            col_off_i32=col_off_w,
                                            l_rows_i32=l_rows_i32,
                                            relay_bounce_tab_va=fx.Int64(eff_rb_va),
                                            relay_poll_tab_va=fx.Int64(eff_rp_va),
                                            cfg=cfg,
                                            rect_x_i32=rect_x_rt,
                                        )
                                    step = step + fx.Int32(1)
                                w_cur = w_cur + fx.Int32(1)
            else:
                w_cur = fx.Int32(0)
                while w_cur < fx.Int32(cfg.n_win):
                    p_in_w = (
                        p_in_va + fx.Int64(w_cur) * fx.Int64(m_part_rows) * p_win_stride
                    )
                    s8_in_w = (
                        s8_in_va
                        + fx.Int64(w_cur) * fx.Int64(m_part_rows) * s8_win_stride
                    )
                    send_buf_w = send_buf_va + fx.Int64(w_cur) * send_win_stride
                    emit_ksum_and_send_win_8w(
                        lds_base,
                        p_in_w,
                        s8_in_w,
                        tok_part_off_va,
                        eff_recv_order_va,
                        eff_peer_counts_va,
                        send_buf_w,
                        ipc_me_va,
                        peer_ipc_tab_va,
                        handles_va,
                        ctrl_va,
                        fx.Int64(0),
                        w_cur,
                        w_cur * fx.Int32(cfg.bd_win),
                        t_global_i32,
                        l_rows_i32,
                        rank_i32,
                        epoch_i32,
                        cfg=cfg,
                        valid_rows_per_rank_i32=valid_rows_per_rank_i32,
                        relay_bounce_tab_va=eff_rb_va,
                        relay_poll_tab_va=eff_rp_va,
                    )
                    w_cur = w_cur + fx.Int32(1)
        else:
            emit_ksum_and_send_win_8w(
                lds_base,
                p_in_va,
                s8_in_va,
                tok_part_off_va,
                eff_recv_order_va,
                eff_peer_counts_va,
                send_buf_va,
                ipc_me_va,
                peer_ipc_tab_va,
                handles_va,
                ctrl_va,
                fx.Int64(0),
                win_idx_i32,
                win_idx_i32 * fx.Int32(cfg.bd_win),
                t_global_i32,
                l_rows_i32,
                rank_i32,
                epoch_i32,
                cfg=cfg,
                valid_rows_per_rank_i32=valid_rows_per_rank_i32,
                relay_bounce_tab_va=eff_rb_va,
                relay_poll_tab_va=eff_rp_va,
            )

    @flyc.kernel(name=f"gm_combine_epi_p2_{suffix}", known_block_size=[512, 1, 1])
    def combine_epi_kernel(
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        handles_va: fx.Int64,
        disp_send_idx_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        residual_va: fx.Int64,
        residual_out_va: fx.Int64,
        norm_weight_va: fx.Int64,
        out_va: fx.Int64,
        out_scale_va: fx.Int64,
        ctrl_va: fx.Int64,
        err_va: fx.Int64,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        epoch_i32: fx.Int32,
        eps_f32: fx.Float32,
        valid_rows_per_rank_i32: fx.Int32,
    ):
        @fx.struct
        class EpiSharedBuf:
            buf: fx.Array[fx.Int32, epi_lds_words]

        lds = (
            fx.SharedAllocator()
            .allocate(EpiSharedBuf)
            .buf.peek()
            .view(fx.make_layout(epi_lds_words, 1))
        )
        lds_base = fx.Int32(fx.ptrtoint(fx.get_iter(lds)))

        emit_combine_and_epilogue_8w(
            lds_base,
            ipc_me_va,
            peer_ipc_tab_va,
            handles_va,
            disp_send_idx_va,
            disp_send_cnts_va,
            residual_va,
            residual_out_va,
            norm_weight_va,
            out_va,
            out_scale_va,
            ctrl_va,
            err_va,
            t_global_i32,
            l_rows_i32,
            valid_owner_rows_i32,
            rank_i32,
            epoch_i32,
            eps_f32,
            cfg=cfg,
            valid_rows_per_rank_i32=valid_rows_per_rank_i32,
        )

        # Clear next epoch's control slot unconditionally (when no separate AG kernel runs)
        if fx.const_expr(cfg.output_sp or cfg.world == 1):
            tid = fx.Int32(gpu.thread_id("x"))
            wg_x = fx.Int32(gpu.block_id("x"))
            grid_x = fx.Int32(gpu.grid_dim.x)
            next_slot = (epoch_i32 + fx.Int32(1)) & fx.Int32(1)
            next_ctrl_va = ctrl_va + fx.Int64(next_slot) * fx.Int64(
                cl.CTRL_WORDS_PER_SLOT * 4
            )
            clear_vecs = cl.CTRL_FULL_CLEAR_WORDS // 4
            next_ctrl_rsrc = isa.buf_rsrc(next_ctrl_va, cl.CTRL_FULL_CLEAR_WORDS * 4)
            z4 = fx.full(4, 0, fx.Int32)
            g_tid = wg_x * fx.Int32(cl.BLOCK_THREADS) + tid
            g_stride = grid_x * fx.Int32(cl.BLOCK_THREADS)
            idx = g_tid
            while idx < fx.Int32(clear_vecs):
                isa.buf_store_v4i32(
                    z4, next_ctrl_rsrc, idx * fx.Int32(16), 0, aux=isa.AUX_SC1
                )
                idx = idx + g_stride

    @flyc.jit
    def launch_ksum_send(
        p_in_va: fx.Int64,
        s8_in_va: fx.Int64,
        tok_part_off_va: fx.Int64,
        disp_recv_order_va: fx.Int64,
        disp_peer_counts_va: fx.Int64,
        send_buf_va: fx.Int64,
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        handles_va: fx.Int64,
        ctrl_va: fx.Int64,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        epoch_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        relay_bounce_tab_va: fx.Int64,
        relay_poll_tab_va: fx.Int64,
        win_idx_i32: fx.Int32,
        grid_x_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        ksum_send_kernel(
            p_in_va,
            s8_in_va,
            tok_part_off_va,
            disp_recv_order_va,
            disp_peer_counts_va,
            send_buf_va,
            ipc_me_va,
            peer_ipc_tab_va,
            handles_va,
            ctrl_va,
            t_global_i32,
            l_rows_i32,
            rank_i32,
            epoch_i32,
            valid_rows_per_rank_i32,
            relay_bounce_tab_va,
            relay_poll_tab_va,
            win_idx_i32,
        ).launch(grid=(grid_x_i32, 1, 1), block=(512, 1, 1), stream=stream)

    @flyc.jit
    def launch_combine_epi_p2(
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        handles_va: fx.Int64,
        disp_send_idx_va: fx.Int64,
        disp_send_cnts_va: fx.Int64,
        residual_va: fx.Int64,
        residual_out_va: fx.Int64,
        norm_weight_va: fx.Int64,
        out_va: fx.Int64,
        out_scale_va: fx.Int64,
        ctrl_va: fx.Int64,
        err_va: fx.Int64,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        rank_i32: fx.Int32,
        epoch_i32: fx.Int32,
        eps_f32: fx.Float32,
        valid_rows_per_rank_i32: fx.Int32,
        grid_x_i32: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        combine_epi_kernel(
            ipc_me_va,
            peer_ipc_tab_va,
            handles_va,
            disp_send_idx_va,
            disp_send_cnts_va,
            residual_va,
            residual_out_va,
            norm_weight_va,
            out_va,
            out_scale_va,
            ctrl_va,
            err_va,
            t_global_i32,
            l_rows_i32,
            valid_owner_rows_i32,
            rank_i32,
            epoch_i32,
            eps_f32,
            valid_rows_per_rank_i32,
        ).launch(grid=(grid_x_i32, 1, 1), block=(512, 1, 1), stream=stream)

    class _CombineEpiLauncher:
        def _split_args(self, args, kwargs):
            (
                p_in_va,
                s8_in_va,
                tok_part_off_va,
                disp_recv_order_va,
                disp_peer_counts_va,
                send_buf_va,
                ipc_me_va,
                peer_ipc_tab_va,
                handles_va,
                disp_send_idx_va,
                disp_send_cnts_va,
                residual_va,
                residual_out_va,
                norm_weight_va,
                out_va,
                out_scale_va,
                ctrl_va,
                err_va,
                t_global_i32,
                l_rows_i32,
                valid_owner_rows_i32,
                rank_i32,
                epoch_i32,
                eps_f32,
                grid_x_i32,
                *rest,
            ) = args
            valid_rows_per_rank_i32 = (
                rest[0]
                if len(rest) > 0
                else kwargs.get("valid_rows_per_rank_i32", _DEFAULT_I32_NEG1)
            )
            relay_bounce_tab_va = (
                rest[1]
                if len(rest) > 1
                else kwargs.get("relay_bounce_tab_va", _DEFAULT_I64_0)
            )
            relay_poll_tab_va = (
                rest[2]
                if len(rest) > 2
                else kwargs.get("relay_poll_tab_va", _DEFAULT_I64_0)
            )
            stream = rest[3] if len(rest) > 3 else kwargs.get("stream", _DEFAULT_STREAM)
            p1_grid_x = grid_x_i32
            if cfg.dense_combine and cfg.wire_format == "int4":
                try:
                    lr_int = int(l_rows_i32)
                    gx_int = int(grid_x_i32)
                    l_rows_u = lr_int // cfg.wire_unit_rows
                    total_chunks = (
                        cfg.n_win * cfg.world * l_rows_u * (cfg.bd_win // 512)
                    )
                    if gx_int > 0 and total_chunks >= gx_int * cl.WAVES_PER_WG:
                        p1_grid_x = gx_int * 2
                except (TypeError, ValueError):
                    p1_grid_x = grid_x_i32
            p1_args = (
                p_in_va,
                s8_in_va,
                tok_part_off_va,
                disp_recv_order_va,
                disp_peer_counts_va,
                send_buf_va,
                ipc_me_va,
                peer_ipc_tab_va,
                handles_va,
                ctrl_va,
                t_global_i32,
                l_rows_i32,
                rank_i32,
                epoch_i32,
                valid_rows_per_rank_i32,
                relay_bounce_tab_va,
                relay_poll_tab_va,
                0,
                p1_grid_x,
                stream,
            )
            p2_grid_x = grid_x_i32
            if use_coop8_p2:
                try:
                    vor_int = int(valid_owner_rows_i32)
                    gx_int = int(grid_x_i32)
                    if vor_int > 0 and gx_int > 0:
                        p2_grid_x = max(1, min(vor_int, gx_int * 2))
                except (TypeError, ValueError):
                    p2_grid_x = grid_x_i32
            p2_args = (
                ipc_me_va,
                peer_ipc_tab_va,
                handles_va,
                disp_send_idx_va,
                disp_send_cnts_va,
                residual_va,
                residual_out_va,
                norm_weight_va,
                out_va,
                out_scale_va,
                ctrl_va,
                err_va,
                t_global_i32,
                l_rows_i32,
                valid_owner_rows_i32,
                rank_i32,
                epoch_i32,
                eps_f32,
                valid_rows_per_rank_i32,
                p2_grid_x,
                stream,
            )
            return p1_args, p2_args

        def _compile_or_execute(self, args, kwargs, *, execute: bool = True):
            p1_args, p2_args = self._split_args(args, kwargs)
            if not execute:
                launch_ksum_send._compile_or_execute(p1_args, {}, execute=False)
                launch_combine_epi_p2._compile_or_execute(p2_args, {}, execute=False)
                return None
            return self(*args, **kwargs)

        def __call__(self, *args, **kwargs):
            from aiter.ops.flydsl.kernels import tensor_shim as _ts

            p1_args, p2_args = self._split_args(args, kwargs)
            _ts._run_compiled(launch_ksum_send, *p1_args)
            _ts._run_compiled(launch_combine_epi_p2, *p2_args)

    return _CombineEpiLauncher()


def compile_output_ag_8w(cfg: CombineEpiConfig):
    """Compile standalone post-epilogue 2nd-hop Output AG kernel (zero grid-barrier deadlock)."""
    kname = (
        f"gm_output_ag_D{cfg.model_dim}_B{cfg.bd_win}_W{cfg.world}"
        f"_{cfg.wire_format}_{cfg.out_dtype}"
        f"{'_isp' if cfg.input_sp else ''}"
    )

    @flyc.kernel(name=kname, known_block_size=[512, 1, 1])
    def output_ag_kernel(
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        handles_va: fx.Int64,
        out_va: fx.Int64,
        out_scale_va: fx.Int64,
        ctrl_va: fx.Int64,
        err_va: fx.Int64,
        epoch_ptr_va: fx.Int64,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        rank_i32: fx.Int32,
        epoch_i32: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wg_x = fx.Int32(gpu.block_id("x"))
        grid_x = fx.Int32(gpu.grid_dim.x)
        wave_in_wg = tid // fx.Int32(64)
        lane = tid % fx.Int32(64)

        slot = epoch_i32 & fx.Int32(1)
        l_rows_unit = l_rows_i32 // fx.Int32(cfg.wire_unit_rows)
        raw_comb_bytes = (
            fx.Int64(cfg.world) * fx.Int64(l_rows_unit) * fx.Int64(cfg.d_wire_pitch)
        )
        eff_comb_slot_bytes = (
            (raw_comb_bytes + fx.Int64(4095)) // fx.Int64(4096)
        ) * fx.Int64(4096)
        eff_ag_slot0 = (
            fx.Int64(cl.FLAG_REGION_BYTES) + fx.Int64(2) * eff_comb_slot_bytes
        )

        scale_row_bytes = cfg.model_dim // 32 if cfg.out_dtype in ("fp8", "fp4") else 0
        raw_ag_bytes = (
            fx.Int64(cfg.world)
            * fx.Int64(l_rows_i32)
            * fx.Int64(cfg.out_row_bytes + scale_row_bytes)
        )
        eff_ag_slot_bytes = (
            (raw_ag_bytes + fx.Int64(4095)) // fx.Int64(4096)
        ) * fx.Int64(4096)

        ag_inbox_slot_va = ipc_me_va + eff_ag_slot0 + fx.Int64(slot) * eff_ag_slot_bytes
        ag_self_va = ag_inbox_slot_va + fx.Int64(rank_i32) * fx.Int64(
            l_rows_i32
        ) * fx.Int64(cfg.out_row_bytes)
        ag_scale_base_off = (
            fx.Int64(cfg.world) * fx.Int64(l_rows_i32) * fx.Int64(cfg.out_row_bytes)
        )
        ag_self_scale_va = (
            ag_inbox_slot_va
            + ag_scale_base_off
            + fx.Int64(rank_i32) * fx.Int64(l_rows_i32) * fx.Int64(scale_row_bytes)
        )

        owner_out_bytes = valid_owner_rows_i32 * fx.Int32(cfg.out_row_bytes)
        owner_scale_bytes = valid_owner_rows_i32 * fx.Int32(scale_row_bytes)

        # 1. WGs 0 .. world-1 post SDMA puts for out (+ out_scale) to peers in parallel
        if fx.const_expr(cfg.world > 1):
            if (wg_x < fx.Int32(cfg.world)) & (tid == fx.Int32(0)):
                epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
                p_i32 = wg_x
                if p_i32 != rank_i32:
                    p_ipc_va = isa.agent_ld_u64(
                        peer_ipc_tab_va + fx.Int64(p_i32) * fx.Int64(8)
                    )
                    p_slot_va = (
                        p_ipc_va + eff_ag_slot0 + fx.Int64(slot) * eff_ag_slot_bytes
                    )
                    p_dst_va = p_slot_va + fx.Int64(rank_i32) * fx.Int64(
                        l_rows_i32
                    ) * fx.Int64(cfg.out_row_bytes)
                    p_flag_va = (
                        p_ipc_va
                        + (fx.Int64(cl.PH_COMB_AG) * fx.Int64(cl.MAX_IPC_SUB_IDX))
                        * fx.Int64(cl.MAX_WORLD_RANKS * 8)
                        + fx.Int64(rank_i32) * fx.Int64(8)
                    )
                    if fx.const_expr(scale_row_bytes > 0):
                        if owner_out_bytes > fx.Int32(0):
                            p_dst_scale_va = (
                                p_slot_va
                                + ag_scale_base_off
                                + fx.Int64(rank_i32)
                                * fx.Int64(l_rows_i32)
                                * fx.Int64(scale_row_bytes)
                            )
                            sdma.sdma_put_batched_1d(
                                handles_va,
                                p_i32,
                                [
                                    (ag_self_va, p_dst_va, owner_out_bytes),
                                    (
                                        ag_self_scale_va,
                                        p_dst_scale_va,
                                        owner_scale_bytes,
                                    ),
                                ],
                                p_flag_va,
                                epoch_u64,
                            )
                        else:
                            cond_va = ipc_me_va + (
                                fx.Int64(cl.IPC_COND_FLAGS_BASE)
                                + (
                                    (fx.Int64(slot) * fx.Int64(8) + fx.Int64(p_i32))
                                    * fx.Int64(cl.MAX_IPC_SUB_IDX)
                                    + fx.Int64(31)
                                )
                                * fx.Int64(4)
                            )
                            sdma.sdma_put_1d(
                                handles_va,
                                p_i32,
                                ag_self_va,
                                p_dst_va,
                                fx.Int32(0),
                                p_flag_va,
                                epoch_u64,
                                cond_flag_va=cond_va,
                            )
                    else:
                        cond_va = ipc_me_va + (
                            fx.Int64(cl.IPC_COND_FLAGS_BASE)
                            + (
                                (fx.Int64(slot) * fx.Int64(8) + fx.Int64(p_i32))
                                * fx.Int64(cl.MAX_IPC_SUB_IDX)
                                + fx.Int64(31)
                            )
                            * fx.Int64(4)
                        )
                        sdma.sdma_put_1d(
                            handles_va,
                            p_i32,
                            ag_self_va,
                            p_dst_va,
                            owner_out_bytes,
                            p_flag_va,
                            epoch_u64,
                            cond_flag_va=cond_va,
                        )

            # 2. Wait for all peers' PH_COMB_AG flags
            if wave_in_wg == fx.Int32(0):
                sdma.wait_ipc_flags_sys(
                    ipc_me_va,
                    cl.PH_COMB_AG,
                    0,
                    rank_i32,
                    epoch_i32,
                    cfg.world,
                    lane,
                    err_va,
                )
            isa.s_barrier()

            # 3. Cooperatively copy peers' valid rows (out + out_scale) from ag_inbox (4x dwordx4 pipelined)
            eff_valid_per_rank = (
                (valid_rows_per_rank_i32 >= fx.Int32(0)).select(
                    valid_rows_per_rank_i32, l_rows_i32
                )
                if cfg.input_sp
                else l_rows_i32
            )
            step_b = grid_x * fx.Int32(cl.BLOCK_THREADS * 16)
            stride4_b = step_b * fx.Int32(4)
            base_off_b = (wg_x * fx.Int32(cl.BLOCK_THREADS) + tid) * fx.Int32(16)
            for p in fx.range_constexpr(cfg.world):
                p_i32 = fx.Int32(p)
                if p_i32 != rank_i32:
                    if fx.const_expr(cfg.input_sp):
                        p_row_start = p_i32 * eff_valid_per_rank
                        valid_p = eff_valid_per_rank
                    else:
                        p_row_start = p_i32 * l_rows_i32
                        rem_p = t_global_i32 - p_row_start
                        valid_p = (rem_p > fx.Int32(0)).select(
                            _i32_min(rem_p, l_rows_i32), fx.Int32(0)
                        )
                    p_bytes = valid_p * fx.Int32(cfg.out_row_bytes)
                    if p_bytes > fx.Int32(0):
                        src_p_va = ag_inbox_slot_va + fx.Int64(p) * fx.Int64(
                            l_rows_i32
                        ) * fx.Int64(cfg.out_row_bytes)
                        dst_p_va = out_va + fx.Int64(p_row_start) * fx.Int64(
                            cfg.out_row_bytes
                        )
                        src_p_rsrc = isa.buf_rsrc(src_p_va, p_bytes)
                        dst_p_rsrc = isa.buf_rsrc(dst_p_va, p_bytes)
                        off_b = base_off_b
                        while off_b + step_b * fx.Int32(3) < p_bytes:
                            v0 = isa.buf_load_v4i32(
                                src_p_rsrc, off_b, 0, aux=isa.AUX_SYS
                            )
                            v1 = isa.buf_load_v4i32(
                                src_p_rsrc, off_b + step_b, 0, aux=isa.AUX_SYS
                            )
                            v2 = isa.buf_load_v4i32(
                                src_p_rsrc,
                                off_b + step_b * fx.Int32(2),
                                0,
                                aux=isa.AUX_SYS,
                            )
                            v3 = isa.buf_load_v4i32(
                                src_p_rsrc,
                                off_b + step_b * fx.Int32(3),
                                0,
                                aux=isa.AUX_SYS,
                            )
                            isa.wait_vmcnt(0)
                            isa.buf_store_v4i32(
                                v0, dst_p_rsrc, off_b, 0, aux=isa.AUX_SC1
                            )
                            isa.buf_store_v4i32(
                                v1, dst_p_rsrc, off_b + step_b, 0, aux=isa.AUX_SC1
                            )
                            isa.buf_store_v4i32(
                                v2,
                                dst_p_rsrc,
                                off_b + step_b * fx.Int32(2),
                                0,
                                aux=isa.AUX_SC1,
                            )
                            isa.buf_store_v4i32(
                                v3,
                                dst_p_rsrc,
                                off_b + step_b * fx.Int32(3),
                                0,
                                aux=isa.AUX_SC1,
                            )
                            off_b = off_b + stride4_b
                        while off_b < p_bytes:
                            v4_ag = isa.buf_load_v4i32(
                                src_p_rsrc, off_b, 0, aux=isa.AUX_SYS
                            )
                            isa.wait_vmcnt(0)
                            isa.buf_store_v4i32(
                                v4_ag, dst_p_rsrc, off_b, 0, aux=isa.AUX_SC1
                            )
                            off_b = off_b + step_b
                        if fx.const_expr(scale_row_bytes > 0):
                            p_sc_bytes = valid_p * fx.Int32(scale_row_bytes)
                            src_sc_va = (
                                ag_inbox_slot_va
                                + ag_scale_base_off
                                + fx.Int64(p)
                                * fx.Int64(l_rows_i32)
                                * fx.Int64(scale_row_bytes)
                            )
                            dst_sc_va = out_scale_va + fx.Int64(p_row_start) * fx.Int64(
                                scale_row_bytes
                            )
                            src_sc_rsrc = isa.buf_rsrc(src_sc_va, p_sc_bytes)
                            dst_sc_rsrc = isa.buf_rsrc(dst_sc_va, p_sc_bytes)
                            off_s = base_off_b
                            while off_s + step_b * fx.Int32(3) < p_sc_bytes:
                                s0 = isa.buf_load_v4i32(
                                    src_sc_rsrc, off_s, 0, aux=isa.AUX_SYS
                                )
                                s1 = isa.buf_load_v4i32(
                                    src_sc_rsrc, off_s + step_b, 0, aux=isa.AUX_SYS
                                )
                                s2 = isa.buf_load_v4i32(
                                    src_sc_rsrc,
                                    off_s + step_b * fx.Int32(2),
                                    0,
                                    aux=isa.AUX_SYS,
                                )
                                s3 = isa.buf_load_v4i32(
                                    src_sc_rsrc,
                                    off_s + step_b * fx.Int32(3),
                                    0,
                                    aux=isa.AUX_SYS,
                                )
                                isa.wait_vmcnt(0)
                                isa.buf_store_v4i32(
                                    s0, dst_sc_rsrc, off_s, 0, aux=isa.AUX_SC1
                                )
                                isa.buf_store_v4i32(
                                    s1, dst_sc_rsrc, off_s + step_b, 0, aux=isa.AUX_SC1
                                )
                                isa.buf_store_v4i32(
                                    s2,
                                    dst_sc_rsrc,
                                    off_s + step_b * fx.Int32(2),
                                    0,
                                    aux=isa.AUX_SC1,
                                )
                                isa.buf_store_v4i32(
                                    s3,
                                    dst_sc_rsrc,
                                    off_s + step_b * fx.Int32(3),
                                    0,
                                    aux=isa.AUX_SC1,
                                )
                                off_s = off_s + stride4_b
                            while off_s < p_sc_bytes:
                                v4_sc = isa.buf_load_v4i32(
                                    src_sc_rsrc, off_s, 0, aux=isa.AUX_SYS
                                )
                                isa.wait_vmcnt(0)
                                isa.buf_store_v4i32(
                                    v4_sc, dst_sc_rsrc, off_s, 0, aux=isa.AUX_SC1
                                )
                                off_s = off_s + step_b
            isa.wait_vmcnt(0)

        # 4. Clear next epoch's control slot unconditionally + advance *epoch_ptr_va
        next_slot = (epoch_i32 + fx.Int32(1)) & fx.Int32(1)
        next_ctrl_va = ctrl_va + fx.Int64(next_slot) * fx.Int64(
            cl.CTRL_WORDS_PER_SLOT * 4
        )
        g_tid = wg_x * fx.Int32(cl.BLOCK_THREADS) + tid
        g_stride = grid_x * fx.Int32(cl.BLOCK_THREADS)
        idx = g_tid
        while idx < fx.Int32(cl.CTRL_FULL_CLEAR_WORDS):
            isa.agent_st_u32(next_ctrl_va + fx.Int64(idx) * fx.Int64(4), fx.Int32(0))
            idx = idx + g_stride

        if (wg_x == fx.Int32(0)) & (tid == fx.Int32(0)) & (epoch_ptr_va != fx.Int64(0)):
            isa.agent_st_u32(epoch_ptr_va, epoch_i32 + fx.Int32(1))

    @flyc.jit
    def launch_output_ag(
        ipc_me_va: fx.Int64,
        peer_ipc_tab_va: fx.Int64,
        handles_va: fx.Int64,
        out_va: fx.Int64,
        out_scale_va: fx.Int64,
        ctrl_va: fx.Int64,
        err_va: fx.Int64,
        epoch_ptr_va: fx.Int64,
        t_global_i32: fx.Int32,
        l_rows_i32: fx.Int32,
        valid_owner_rows_i32: fx.Int32,
        valid_rows_per_rank_i32: fx.Int32,
        rank_i32: fx.Int32,
        epoch_i32: fx.Int32,
        grid_x_i32: fx.Int32 = _DEFAULT_I32_256,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        output_ag_kernel(
            ipc_me_va,
            peer_ipc_tab_va,
            handles_va,
            out_va,
            out_scale_va,
            ctrl_va,
            err_va,
            epoch_ptr_va,
            t_global_i32,
            l_rows_i32,
            valid_owner_rows_i32,
            valid_rows_per_rank_i32,
            rank_i32,
            epoch_i32,
        ).launch(grid=(grid_x_i32, 1, 1), block=(512, 1, 1), stream=stream)

    _fast_ag = isa.fast_launcher(launch_output_ag)

    class _OutputAgLauncher:
        def _compile_or_execute(self, args, kwargs, *, execute: bool = True):
            return launch_output_ag._compile_or_execute(args, kwargs, execute=execute)

        def __call__(self, *args, **kwargs):
            return _fast_ag(*args, **kwargs)

    return _OutputAgLauncher()


@flyc.jit
def emit_prenorm_win_int4_ag_reduce_win_8w(
    lds_base_i32: fx.Int32,
    comb_inbox_slot_va: fx.Int64,
    ag_self_va: fx.Int64,
    ctrl_slot_va: fx.Int64,
    peer_ipc_tab_va: fx.Int64,
    handles_va: fx.Int64,
    win_idx_i32: fx.Int32,
    col_off_i32: fx.Int32,
    bd_win_i32: fx.Int32,
    l_rows_i32: fx.Int32,
    valid_owner_rows_i32: fx.Int32,
    rank_i32: fx.Int32,
    epoch_i32: fx.Int32,
    wave_id_i32: fx.Int32,
    num_waves: int,
    *,
    cfg: CombineEpiConfig,
    ag_slot0_off: int,
    ag_slot_bytes: int,
    ag_wire_format: str | None = None,
) -> None:
    """Decode & sum 1st-hop window in registers, re-encode to ag_self (INT4 or MXFP8), and fire 1D AG on q_sub=1."""
    eff_ag_fmt = cfg.ag_wire_format if ag_wire_format is None else ag_wire_format
    if eff_ag_fmt not in ("int4", "mxfp8"):
        raise ValueError(f"Unsupported ag_wire_format={eff_ag_fmt!r}")
    ag_blk_bytes = cl.INT4_BLOCK_BYTES if eff_ag_fmt == "int4" else AG_MXFP8_BLOCK_BYTES

    tid = fx.Int32(gpu.thread_id("x"))
    wave_in_wg = tid // fx.Int32(64)
    lane = tid % fx.Int32(64)
    lane_mod32 = lane & fx.Int32(31)
    is_hi_pair = lane >= fx.Int32(32)
    lds_wave_base = lds_base_i32 + wave_in_wg * fx.Int32(_INT4_LDS_STRIDE_PER_WAVE)

    l_rows_u = (l_rows_i32 + fx.Int32(3)) // fx.Int32(4)
    valid_u_rows = (valid_owner_rows_i32 + fx.Int32(3)) // fx.Int32(4)
    n_chunks_all = cfg.model_dim // 512
    chunks_w = bd_win_i32 // fx.Int32(512)
    chunk_off_w = col_off_i32 // fx.Int32(512)
    total_tasks = valid_u_rows * chunks_w

    inbox_rsrc = isa.buf_rsrc(comb_inbox_slot_va, 0x7FFFF000)
    ag_self_win_va = ag_self_va + fx.Int64(l_rows_u) * fx.Int64(chunk_off_w) * fx.Int64(
        ag_blk_bytes
    )
    ag_self_win_bytes = valid_u_rows * chunks_w * fx.Int32(ag_blk_bytes)
    ag_self_rsrc = isa.buf_rsrc(ag_self_win_va, ag_self_win_bytes)

    r_sub01 = is_hi_pair.select(fx.Int32(1), fx.Int32(0))
    r_sub23 = is_hi_pair.select(fx.Int32(3), fx.Int32(2))

    # Fast 2-load/peer INT4 reader constants (ds_bpermute + readlane(8/40))
    is_gb_lane = lane_mod32 < fx.Int32(8)
    is_ew_lane = lane_mod32 == fx.Int32(8)
    gb_bperm_idx = ((lane & fx.Int32(32)) + (lane_mod32 >> fx.Int32(2))) << fx.Int32(2)
    gb_shift = (lane_mod32 & fx.Int32(3)) << fx.Int32(3)
    nib_voff_0 = r_sub01 * fx.Int32(256) + lane_mod32 * fx.Int32(8)
    nib_voff_1 = r_sub23 * fx.Int32(256) + lane_mod32 * fx.Int32(8)
    meta_voff_0 = is_gb_lane.select(
        fx.Int32(1024) + r_sub01 * fx.Int32(32) + lane_mod32 * fx.Int32(4),
        is_ew_lane.select(
            fx.Int32(1152) + r_sub01 * fx.Int32(4), fx.Int32(cl.DROP_OFF)
        ),
    )
    meta_voff_1 = is_gb_lane.select(
        fx.Int32(1024) + r_sub23 * fx.Int32(32) + lane_mod32 * fx.Int32(4),
        is_ew_lane.select(
            fx.Int32(1152) + r_sub23 * fx.Int32(4), fx.Int32(cl.DROP_OFF)
        ),
    )

    def _decode_int4_pair_pk(raw_pair):
        acc_pk = [fx.full(2, 0.0, fx.Float32)] * 8
        n_pipe_gb = 2 if cfg.world >= 2 else 1
        gb_q = [
            fx.Int32(
                rocdl.ds_bpermute(
                    T.i32, gb_bperm_idx.ir_value(), raw_pair[g][1].ir_value()
                )
            )
            for g in fx.range_constexpr(n_pipe_gb)
        ]
        with fx.fastmath("contract"):
            for g in fx.range_constexpr(cfg.world):
                nib_v2, meta_dw = raw_pair[g]
                gb_dw = gb_q[g & 1] if fx.const_expr(n_pipe_gb == 2) else gb_q[0]
                if fx.const_expr(g + n_pipe_gb < cfg.world):
                    gb_q[g & 1] = fx.Int32(
                        rocdl.ds_bpermute(
                            T.i32,
                            gb_bperm_idx.ir_value(),
                            raw_pair[g + n_pipe_gb][1].ir_value(),
                        )
                    )
                ew_lo = fx.Int32(rocdl.readlane(T.i32, meta_dw.ir_value(), 8))
                ew_hi = fx.Int32(rocdl.readlane(T.i32, meta_dw.ir_value(), 40))
                ew_val = is_hi_pair.select(ew_hi, ew_lo)
                gb = (gb_dw >> gb_shift) & fx.Int32(0xFF)
                step = _decode_step16d_f32(gb, ew_val)
                step_pk = fx.Vector.from_elements([step, step], fx.Float32)
                raw_pk = _decode_int4x8_raw_pk(
                    fx.Int32(nib_v2[0])
                ) + _decode_int4x8_raw_pk(fx.Int32(nib_v2[1]))
                for j in fx.range_constexpr(8):
                    if fx.const_expr(g == 0):
                        acc_pk[j] = raw_pk[j] * step_pk
                    else:
                        acc_pk[j] = acc_pk[j] + raw_pk[j] * step_pk
        return acc_pk

    # MXFP8 1st-hop reader constants (16 elems/lane, half-wave per row)
    is_mxfp8_sc_lane = lane_mod32 < fx.Int32(4)
    mxfp8_sc_bperm_idx = (
        (lane & fx.Int32(32)) + (lane_mod32 >> fx.Int32(3))
    ) << fx.Int32(2)
    mxfp8_sc_shift = ((lane_mod32 >> fx.Int32(1)) & fx.Int32(3)) << fx.Int32(3)

    task_idx = wave_id_i32
    while task_idx < total_tasks:
        row_u = task_idx // chunks_w
        c_w = task_idx % chunks_w
        chunk_idx = chunk_off_w + c_w

        if fx.const_expr(cfg.wire_format == "int4"):
            raw_p0 = []
            for g in fx.range_constexpr(cfg.world):
                blk_soff = (fx.Int32(g) * l_rows_u + row_u) * fx.Int32(
                    cfg.d_wire_pitch
                ) + chunk_idx * fx.Int32(cl.INT4_BLOCK_BYTES)
                nib0 = isa.buf_load_v2i32(
                    inbox_rsrc, nib_voff_0, blk_soff, aux=isa.AUX_SYS
                )
                meta0 = isa.buf_load_i32(
                    inbox_rsrc, meta_voff_0, blk_soff, aux=isa.AUX_SYS
                )
                raw_p0.append((nib0, meta0))

            # Overlap Pair 1's 2*world loads while decoding Pair 0
            raw_p1 = []
            for g in fx.range_constexpr(cfg.world):
                blk_soff = (fx.Int32(g) * l_rows_u + row_u) * fx.Int32(
                    cfg.d_wire_pitch
                ) + chunk_idx * fx.Int32(cl.INT4_BLOCK_BYTES)
                nib1 = isa.buf_load_v2i32(
                    inbox_rsrc, nib_voff_1, blk_soff, aux=isa.AUX_SYS
                )
                meta1 = isa.buf_load_i32(
                    inbox_rsrc, meta_voff_1, blk_soff, aux=isa.AUX_SYS
                )
                raw_p1.append((nib1, meta1))

            rocdl.sched_barrier(0)
            isa.wait_vmcnt(cfg.world * 2)
            rocdl.sched_barrier(0)
            acc0_pk = _decode_int4_pair_pk(raw_p0)
            rocdl.sched_barrier(0)
            isa.wait_vmcnt(0)
            rocdl.sched_barrier(0)
            acc1_pk = _decode_int4_pair_pk(raw_p1)
        else:
            # 1st-hop MXFP8 (wire_unit_rows == 1, 528 B/chunk)
            row01 = row_u * fx.Int32(4) + r_sub01
            row23 = row_u * fx.Int32(4) + r_sub23
            v01 = row01 < valid_owner_rows_i32
            v23 = row23 < valid_owner_rows_i32
            fp8_voff0 = v01.select(lane_mod32 * fx.Int32(16), fx.Int32(cl.DROP_OFF))
            sc_voff0 = (v01 & is_mxfp8_sc_lane).select(
                fx.Int32(512) + lane_mod32 * fx.Int32(4), fx.Int32(cl.DROP_OFF)
            )
            fp8_voff1 = v23.select(lane_mod32 * fx.Int32(16), fx.Int32(cl.DROP_OFF))
            sc_voff1 = (v23 & is_mxfp8_sc_lane).select(
                fx.Int32(512) + lane_mod32 * fx.Int32(4), fx.Int32(cl.DROP_OFF)
            )
            c_off_m = chunk_idx * fx.Int32(cl.MXFP8_CHUNK_BYTES)
            raw_m0 = []
            raw_m1 = []
            for g in fx.range_constexpr(cfg.world):
                soff0 = (fx.Int32(g) * l_rows_i32 + row01) * fx.Int32(
                    cfg.d_wire_pitch
                ) + c_off_m
                soff1 = (fx.Int32(g) * l_rows_i32 + row23) * fx.Int32(
                    cfg.d_wire_pitch
                ) + c_off_m
                raw_m0.append(
                    (
                        isa.buf_load_v4i32(
                            inbox_rsrc, fp8_voff0, soff0, aux=isa.AUX_SYS
                        ),
                        isa.buf_load_i32(inbox_rsrc, sc_voff0, soff0, aux=isa.AUX_SYS),
                    )
                )
                raw_m1.append(
                    (
                        isa.buf_load_v4i32(
                            inbox_rsrc, fp8_voff1, soff1, aux=isa.AUX_SYS
                        ),
                        isa.buf_load_i32(inbox_rsrc, sc_voff1, soff1, aux=isa.AUX_SYS),
                    )
                )
            isa.wait_vmcnt(0)
            rocdl.sched_barrier(0)
            acc0_pk = [fx.full(2, 0.0, fx.Float32)] * 8
            acc1_pk = [fx.full(2, 0.0, fx.Float32)] * 8
            for g in fx.range_constexpr(cfg.world):
                v4_0, sc_0 = raw_m0[g]
                sc_b0 = fx.Int32(
                    rocdl.ds_bpermute(
                        T.i32, mxfp8_sc_bperm_idx.ir_value(), sc_0.ir_value()
                    )
                )
                e8m0_0 = (sc_b0 >> mxfp8_sc_shift) & fx.Int32(0xFF)
                sc_f0 = (e8m0_0 << fx.Int32(23)).bitcast(fx.Float32).ir_value()
                for i in fx.range_constexpr(4):
                    w = fx.Int32(v4_0[i]).ir_value()
                    v_lo = fx.Vector(
                        rocdl.cvt_scalef32_pk_f32_fp8(T.vec(2, T.f32), w, sc_f0, False)
                    )
                    v_hi = fx.Vector(
                        rocdl.cvt_scalef32_pk_f32_fp8(T.vec(2, T.f32), w, sc_f0, True)
                    )
                    acc0_pk[2 * i] = acc0_pk[2 * i] + v_lo
                    acc0_pk[2 * i + 1] = acc0_pk[2 * i + 1] + v_hi

                v4_1, sc_1 = raw_m1[g]
                sc_b1 = fx.Int32(
                    rocdl.ds_bpermute(
                        T.i32, mxfp8_sc_bperm_idx.ir_value(), sc_1.ir_value()
                    )
                )
                e8m0_1 = (sc_b1 >> mxfp8_sc_shift) & fx.Int32(0xFF)
                sc_f1 = (e8m0_1 << fx.Int32(23)).bitcast(fx.Float32).ir_value()
                for i in fx.range_constexpr(4):
                    w = fx.Int32(v4_1[i]).ir_value()
                    v_lo = fx.Vector(
                        rocdl.cvt_scalef32_pk_f32_fp8(T.vec(2, T.f32), w, sc_f1, False)
                    )
                    v_hi = fx.Vector(
                        rocdl.cvt_scalef32_pk_f32_fp8(T.vec(2, T.f32), w, sc_f1, True)
                    )
                    acc1_pk[2 * i] = acc1_pk[2 * i] + v_lo
                    acc1_pk[2 * i + 1] = acc1_pk[2 * i + 1] + v_hi

        acc0 = [fx.Float32(acc0_pk[i // 2][i % 2]) for i in range(16)]
        acc1 = [fx.Float32(acc1_pk[i // 2][i % 2]) for i in range(16)]
        dst_soff = (row_u * chunks_w + c_w) * fx.Int32(ag_blk_bytes)
        if fx.const_expr(eff_ag_fmt == "int4"):
            _encode_int4_block_to_dst(
                tuple(acc0),
                tuple(acc1),
                lane,
                lds_wave_base,
                ag_self_rsrc,
                dst_soff,
                aux=isa.AUX_SYS,
            )
        else:
            _encode_mxfp8_block4_to_dst(
                tuple(acc0),
                tuple(acc1),
                lane,
                ag_self_rsrc,
                dst_soff,
                aux=isa.AUX_SYS,
            )
        task_idx = task_idx + fx.Int32(num_waves)

    isa.wait_vmcnt(0)
    if lane == fx.Int32(0):
        red_done_va = ctrl_slot_va + fx.Int64((cl.CTRL_RED_DONE_BASE + win_idx_i32) * 4)
        prev_red = isa.agent_atomic_add_i32(red_done_va, fx.Int32(1))
        if ((prev_red + fx.Int32(1)) == fx.Int32(num_waves)) & (
            handles_va != fx.Int64(0)
        ):
            slot = epoch_i32 & fx.Int32(1)
            epoch_u64 = fx.Int64(fx.Uint32(epoch_i32))
            nbytes_w = valid_u_rows * chunks_w * fx.Int32(ag_blk_bytes)
            for p in fx.range_constexpr(cfg.world):
                p_i32 = fx.Int32(p)
                if p_i32 != rank_i32:
                    p_ipc_va = isa.agent_ld_u64(
                        peer_ipc_tab_va + fx.Int64(p_i32) * fx.Int64(8)
                    )
                    p_slot_va = (
                        p_ipc_va
                        + fx.Int64(ag_slot0_off)
                        + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
                    )
                    p_dst_win_va = p_slot_va + (
                        fx.Int64(rank_i32) * fx.Int64(l_rows_u) * fx.Int64(n_chunks_all)
                        + fx.Int64(l_rows_u) * fx.Int64(chunk_off_w)
                    ) * fx.Int64(ag_blk_bytes)
                    p_flag_va = (
                        p_ipc_va
                        + (
                            fx.Int64(cl.PH_COMB_AG) * fx.Int64(cl.MAX_IPC_SUB_IDX)
                            + fx.Int64(win_idx_i32)
                        )
                        * fx.Int64(cl.MAX_WORLD_RANKS * 8)
                        + fx.Int64(rank_i32) * fx.Int64(8)
                    )
                    if nbytes_w > fx.Int32(0):
                        sdma.sdma_put_1d(
                            handles_va,
                            p_i32,
                            ag_self_win_va,
                            p_dst_win_va,
                            nbytes_w,
                            p_flag_va,
                            epoch_u64,
                            q_sub=1,
                        )
                    else:
                        isa.sys_st_u64(p_flag_va, epoch_u64)
                        isa.wait_vmcnt(0)


@flyc.jit
def emit_prenorm_win_int4_ag_coop8_epi_8w(
    lds_base_i32: fx.Int32,
    ag_inbox_slot_va: fx.Int64,
    ctrl_slot_va: fx.Int64,
    ipc_me_va: fx.Int64,
    residual_va: fx.Int64,
    residual_out_va: fx.Int64,
    norm_weight_va: fx.Int64,
    out_va: fx.Int64,
    err_va: fx.Int64,
    t_global_i32: fx.Int32,
    l_rows_i32: fx.Int32,
    valid_rows_per_rank_i32: fx.Int32,
    rank_i32: fx.Int32,
    epoch_i32: fx.Int32,
    eps_f32: fx.Float32,
    *,
    cfg: CombineEpiConfig,
    num_wgs: int = cl.NUM_CUS,
    ag_wire_format: str | None = None,
    wait_self_red_fin_count: int = 0,
) -> None:
    """All-ranks zero-barrier wave-per-row INT4/MXFP8 decode + raw_bf16/rmsnorm/add_rmsnorm overlapping AG(w_fin)."""
    del lds_base_i32
    eff_ag_fmt = cfg.ag_wire_format if ag_wire_format is None else ag_wire_format
    if eff_ag_fmt not in ("int4", "mxfp8"):
        raise ValueError(f"Unsupported ag_wire_format={eff_ag_fmt!r}")
    ag_blk_bytes = cl.INT4_BLOCK_BYTES if eff_ag_fmt == "int4" else AG_MXFP8_BLOCK_BYTES
    win_widths = cfg.windows if cfg.windows is not None else (cfg.bd_win,) * cfg.n_win
    eff_red_fin_target = (
        wait_self_red_fin_count
        if wait_self_red_fin_count > 0
        else (num_wgs * cl.WAVES_PER_WG)
    )

    tid = fx.Int32(gpu.thread_id("x"))
    wg_x = fx.Int32(gpu.block_id("x"))
    wave_in_wg = tid // fx.Int32(64)
    lane = tid % fx.Int32(64)
    wave_id = wg_x * fx.Int32(cl.WAVES_PER_WG) + wave_in_wg
    total_waves = fx.Int32(num_wgs * cl.WAVES_PER_WG)

    n_chunks = cfg.model_dim // 512
    n_chunks_pre = (cfg.model_dim - win_widths[-1]) // 512
    l_rows_u = (l_rows_i32 + fx.Int32(3)) // fx.Int32(4)

    # Precompute compile-time (win_c_off, win_chunks, c_in_win) for each chunk
    chunk_win_info: list[tuple[int, int, int]] = []
    cur_c = 0
    for bd_w in win_widths:
        nc_w = bd_w // 512
        for uc in range(nc_w):
            chunk_win_info.append((cur_c, nc_w, uc))
        cur_c += nc_w

    # Hoist norm_weight in VGPRs when n_chunks <= 8 (overlapping AG(0..n_win-2) wait)
    hoist_wt = (cfg.epi_mode != "raw_bf16") and (n_chunks <= 8)
    z_v4 = fx.full(4, 0, fx.Int32)
    wt_rsrc = (
        isa.buf_rsrc(norm_weight_va, cfg.model_dim * 2)
        if cfg.epi_mode != "raw_bf16"
        else isa.buf_rsrc(out_va, 16)
    )
    wt_vecs: list[fx.Vector] = []
    if fx.const_expr(hoist_wt):
        for c_w in fx.range_constexpr(n_chunks):
            wt_vecs.append(
                isa.buf_load_v4i32(
                    wt_rsrc,
                    fx.Int32(c_w * 1024) + lane * fx.Int32(16),
                    0,
                    aux=isa.AUX_NONE,
                )
            )

    if wave_in_wg == fx.Int32(0):
        for w_pre in fx.range_constexpr(cfg.n_win - 1):
            sdma.wait_ipc_flags_sys(
                ipc_me_va,
                cl.PH_COMB_AG,
                fx.Int32(w_pre),
                rank_i32,
                epoch_i32,
                cfg.world,
                lane,
                err_va,
            )

    if fx.const_expr(hoist_wt):
        isa.wait_vmcnt(0)
    isa.s_barrier()

    eff_valid_per_rank = (
        (valid_rows_per_rank_i32 >= fx.Int32(0)).select(
            valid_rows_per_rank_i32, l_rows_i32
        )
        if cfg.input_sp
        else l_rows_i32
    )
    owner_stride = eff_valid_per_rank if cfg.input_sp else l_rows_i32
    total_out_rows = (
        _i32_min(fx.Int32(cfg.world) * eff_valid_per_rank, t_global_i32)
        if cfg.input_sp
        else t_global_i32
    )

    ag_inbox_rsrc = isa.buf_rsrc(ag_inbox_slot_va, 0x7FFFF000)
    out_rsrc = isa.buf_rsrc(out_va, total_out_rows * fx.Int32(cfg.model_dim * 2))
    res_in_rsrc = (
        isa.buf_rsrc(residual_va, total_out_rows * fx.Int32(cfg.model_dim * 2))
        if cfg.epi_mode == "add_rmsnorm"
        else out_rsrc
    )
    res_out_rsrc = (
        isa.buf_rsrc(residual_out_va, total_out_rows * fx.Int32(cfg.model_dim * 2))
        if cfg.epi_mode == "add_rmsnorm"
        else out_rsrc
    )
    has_res_out = residual_out_va != fx.Int64(0)

    one_pk = fx.full(2, 1.0, fx.Float32)

    # Fast 2-load/chunk ag_inbox reader constants
    is_gb_lane = lane < fx.Int32(8)
    is_ew_lane = lane == fx.Int32(8)
    gb_bperm_idx = (lane >> fx.Int32(3)) << fx.Int32(2)
    gb_shift = ((lane >> fx.Int32(1)) & fx.Int32(3)) << fx.Int32(3)
    is_sc_lane = lane < fx.Int32(4)
    sc_bperm_idx = (lane >> fx.Int32(4)) << fx.Int32(2)
    sc_shift = ((lane >> fx.Int32(2)) & fx.Int32(3)) << fx.Int32(3)

    def _blk_soff_c(owner_peer: fx.Int32, row_u: fx.Int32, c_const: int) -> fx.Int32:
        w_off, w_nc, u_col = chunk_win_info[c_const]
        return (
            owner_peer * l_rows_u * fx.Int32(n_chunks)
            + l_rows_u * fx.Int32(w_off)
            + row_u * fx.Int32(w_nc)
            + fx.Int32(u_col)
        ) * fx.Int32(ag_blk_bytes)

    def _issue_ag_chunk_c(
        owner_peer: fx.Int32,
        row_u: fx.Int32,
        row_in_blk: fx.Int32,
        c_const: int,
        valid: fx.Boolean | None = None,
    ):
        blk_soff = _blk_soff_c(owner_peer, row_u, c_const)
        if fx.const_expr(eff_ag_fmt == "int4"):
            nib_voff = row_in_blk * fx.Int32(256) + lane * fx.Int32(4)
            meta_voff = is_gb_lane.select(
                fx.Int32(1024) + row_in_blk * fx.Int32(32) + lane * fx.Int32(4),
                is_ew_lane.select(
                    fx.Int32(1152) + row_in_blk * fx.Int32(4),
                    fx.Int32(cl.DROP_OFF),
                ),
            )
            if valid is not None:
                nib_voff = valid.select(nib_voff, fx.Int32(cl.DROP_OFF))
                meta_voff = valid.select(meta_voff, fx.Int32(cl.DROP_OFF))
            return (
                isa.buf_load_i32(ag_inbox_rsrc, nib_voff, blk_soff, aux=isa.AUX_SYS),
                isa.buf_load_i32(ag_inbox_rsrc, meta_voff, blk_soff, aux=isa.AUX_SYS),
            )
        fp8_voff = row_in_blk * fx.Int32(512) + lane * fx.Int32(8)
        sc_voff = is_sc_lane.select(
            fx.Int32(2048) + row_in_blk * fx.Int32(16) + lane * fx.Int32(4),
            fx.Int32(cl.DROP_OFF),
        )
        if valid is not None:
            fp8_voff = valid.select(fp8_voff, fx.Int32(cl.DROP_OFF))
            sc_voff = valid.select(sc_voff, fx.Int32(cl.DROP_OFF))
        return (
            isa.buf_load_v2i32(ag_inbox_rsrc, fp8_voff, blk_soff, aux=isa.AUX_SYS),
            isa.buf_load_i32(ag_inbox_rsrc, sc_voff, blk_soff, aux=isa.AUX_SYS),
        )

    def _decode_ag_chunk_pk(raw_c):
        if fx.const_expr(eff_ag_fmt == "int4"):
            nib_dw, meta_dw = raw_c
            gb_dw = fx.Int32(
                rocdl.ds_bpermute(T.i32, gb_bperm_idx.ir_value(), meta_dw.ir_value())
            )
            ew_val = fx.Int32(rocdl.readlane(T.i32, meta_dw.ir_value(), 8))
            gb = (gb_dw >> gb_shift) & fx.Int32(0xFF)
            step16d = _decode_step16d_f32(gb, ew_val)
            step_pk = fx.Vector.from_elements([step16d, step16d], fx.Float32)
            raw_pk = _decode_int4x8_raw_pk(nib_dw)
            return [raw_pk[j] * step_pk for j in fx.range_constexpr(4)]
        fp8_v2, sc_dw = raw_c
        sc_b = fx.Int32(
            rocdl.ds_bpermute(T.i32, sc_bperm_idx.ir_value(), sc_dw.ir_value())
        )
        e8m0 = (sc_b >> sc_shift) & fx.Int32(0xFF)
        sc = (e8m0 << fx.Int32(23)).bitcast(fx.Float32).ir_value()
        w0 = fx.Int32(fp8_v2[0]).ir_value()
        w1 = fx.Int32(fp8_v2[1]).ir_value()
        return [
            fx.Vector(rocdl.cvt_scalef32_pk_f32_fp8(T.vec(2, T.f32), w0, sc, False)),
            fx.Vector(rocdl.cvt_scalef32_pk_f32_fp8(T.vec(2, T.f32), w0, sc, True)),
            fx.Vector(rocdl.cvt_scalef32_pk_f32_fp8(T.vec(2, T.f32), w1, sc, False)),
            fx.Vector(rocdl.cvt_scalef32_pk_f32_fp8(T.vec(2, T.f32), w1, sc, True)),
        ]

    def _apply_res_ag_c(
        acc_c,
        v4_res,
        c_const: int,
        row_soff: fx.Int32,
        valid: fx.Boolean | None = None,
    ):
        res_words: list[fx.Int32] = []
        out_acc = []
        for w_i in fx.range_constexpr(4):
            r_lo, r_hi = _unpack_bf16x2(fx.Int32(v4_res[w_i]))
            r_pk = fx.Vector.from_elements([r_lo, r_hi], fx.Float32)
            h_pk = acc_c[w_i] + r_pk
            out_acc.append(h_pk)
            res_words.append(_pack_bf16x2(fx.Float32(h_pk[0]), fx.Float32(h_pk[1])))
        do_st = has_res_out if valid is None else (valid & has_res_out)
        if do_st:
            isa.buf_store_v4i32(
                fx.Vector.from_elements(res_words, fx.Int32),
                res_out_rsrc,
                fx.Int32(c_const * 1024) + lane * fx.Int32(16),
                row_soff,
                aux=isa.AUX_NT,
            )
        return out_acc

    def _store_ag_out_c(
        acc_c, c_const: int, row_soff: fx.Int32, v4_wt, rstd_pk
    ) -> None:
        out_words: list[fx.Int32] = []
        if fx.const_expr(cfg.epi_mode == "raw_bf16"):
            for w_i in fx.range_constexpr(4):
                out_words.append(
                    _pack_bf16x2(fx.Float32(acc_c[w_i][0]), fx.Float32(acc_c[w_i][1]))
                )
        else:
            for w_i in fx.range_constexpr(4):
                w_lo, w_hi = _unpack_bf16x2(fx.Int32(v4_wt[w_i]))
                w_pk = fx.Vector.from_elements([w_lo, w_hi], fx.Float32)
                if fx.const_expr(cfg.unit_offset_norm):
                    w_pk = w_pk + one_pk
                out_pk = (acc_c[w_i] * rstd_pk) * w_pk
                out_words.append(
                    _pack_bf16x2(fx.Float32(out_pk[0]), fx.Float32(out_pk[1]))
                )
        isa.buf_store_v4i32(
            fx.Vector.from_elements(out_words, fx.Int32),
            out_rsrc,
            fx.Int32(c_const * 1024) + lane * fx.Int32(16),
            row_soff,
            aux=isa.AUX_NT,
        )

    def _wait_w_fin_uniform() -> None:
        if wave_in_wg == fx.Int32(0):
            if lane == fx.Int32(0):
                self_fin_va = ctrl_slot_va + fx.Int64(
                    (cl.CTRL_RED_DONE_BASE + cfg.n_win - 1) * 4
                )
                while isa.agent_ld_u32(self_fin_va) < fx.Int32(eff_red_fin_target):
                    rocdl.s_sleep(1)
            sdma.wait_ipc_flags_sys(
                ipc_me_va,
                cl.PH_COMB_AG,
                fx.Int32(cfg.n_win - 1),
                rank_i32,
                epoch_i32,
                cfg.world,
                lane,
                err_va,
            )
        isa.s_barrier()

    z_raw_ag = (
        (fx.Int32(0), fx.Int32(0))
        if eff_ag_fmt == "int4"
        else (fx.full(2, 0, fx.Int32), fx.Int32(0))
    )

    # -----------------------------------------------------------------------
    # Path 1 (P2c): raw_bf16 — full-grid split sweep (Pass A overlaps AG(w_fin),
    # Pass B sweeps final window with 4-row VGPR lookahead; 0 barriers in loops)
    # -----------------------------------------------------------------------
    if fx.const_expr(cfg.epi_mode == "raw_bf16"):

        def _sweep_raw_bf16_range(c_start: int, c_end: int) -> None:
            n_c = c_end - c_start
            if fx.const_expr(n_c <= 0):
                return
            if fx.const_expr(n_c <= 2):
                # 4-row double-buffered prefetch (8 or 16 AUX_SYS loads in flight/wave)
                n_batch_loads = 4 * n_c * 2

                def _issue_4rows(r_base: fx.Int32):
                    raws = []
                    for k in fx.range_constexpr(4):
                        rk = r_base + fx.Int32(k) * total_waves
                        vk = rk < total_out_rows
                        srk = vk.select(rk, fx.Int32(0))
                        op = srk // owner_stride
                        orow = srk % owner_stride
                        ru = orow // fx.Int32(4)
                        rib = orow % fx.Int32(4)
                        for c_i in fx.range_constexpr(c_start, c_end):
                            raws.append(_issue_ag_chunk_c(op, ru, rib, c_i, valid=vk))
                    return tuple(raws)

                r_base = wave_id
                if r_base < total_out_rows:
                    cur_raws = _issue_4rows(r_base)
                    while r_base < total_out_rows:
                        r_base_nxt = r_base + fx.Int32(4) * total_waves
                        has_nxt = r_base_nxt < total_out_rows
                        nxt_raws = tuple(z_raw_ag for _ in range(4 * n_c))
                        if has_nxt:
                            nxt_raws = _issue_4rows(r_base_nxt)
                            rocdl.sched_barrier(0)
                            isa.wait_vmcnt(n_batch_loads)
                            rocdl.sched_barrier(0)
                        else:
                            rocdl.sched_barrier(0)
                            isa.wait_vmcnt(0)
                            rocdl.sched_barrier(0)

                        for k in fx.range_constexpr(4):
                            rk = r_base + fx.Int32(k) * total_waves
                            if rk < total_out_rows:
                                rsoff = rk * fx.Int32(cfg.model_dim * 2)
                                for i_c in fx.range_constexpr(n_c):
                                    c_i = c_start + i_c
                                    acc_k = _decode_ag_chunk_pk(cur_raws[k * n_c + i_c])
                                    _store_ag_out_c(acc_k, c_i, rsoff, z_v4, one_pk)

                        r_base = r_base_nxt
                        cur_raws = nxt_raws
            else:
                # 4-chunk rolling VGPR lookahead per row (8 AUX_SYS loads in flight/wave)
                k_pipe = min(4, n_c)
                r_cur = wave_id
                while r_cur < total_out_rows:
                    op = r_cur // owner_stride
                    orow = r_cur % owner_stride
                    ru = orow // fx.Int32(4)
                    rib = orow % fx.Int32(4)
                    rsoff = r_cur * fx.Int32(cfg.model_dim * 2)
                    q_raw = [
                        _issue_ag_chunk_c(op, ru, rib, c_start + j)
                        for j in fx.range_constexpr(k_pipe)
                    ]
                    for i_c in fx.range_constexpr(n_c):
                        c_i = c_start + i_c
                        raw_i = q_raw[i_c % k_pipe]
                        if fx.const_expr(i_c + k_pipe < n_c):
                            q_raw[i_c % k_pipe] = _issue_ag_chunk_c(
                                op, ru, rib, c_i + k_pipe
                            )
                        rem_loads = min(k_pipe, n_c - 1 - i_c)
                        stores_after = min(i_c, k_pipe)
                        rocdl.sched_barrier(0)
                        isa.wait_vmcnt(2 * rem_loads + stores_after)
                        rocdl.sched_barrier(0)
                        acc_i = _decode_ag_chunk_pk(raw_i)
                        _store_ag_out_c(acc_i, c_i, rsoff, z_v4, one_pk)
                    r_cur = r_cur + total_waves

        if fx.const_expr(n_chunks_pre > 0):
            _sweep_raw_bf16_range(0, n_chunks_pre)
        _wait_w_fin_uniform()
        _sweep_raw_bf16_range(n_chunks_pre, n_chunks)
        isa.wait_vmcnt_barrier(0)
        return

    # -----------------------------------------------------------------------
    # Path 2 (P2e): rmsnorm_only / add_rmsnorm — zero-barrier wave-per-row
    # with chunk lookahead + cross-row chunk-0 prefetch + step-0 AG(w_fin) overlap
    # -----------------------------------------------------------------------
    n_chunk_loads = 2 + (1 if cfg.epi_mode == "add_rmsnorm" else 0)
    z_acc = [fx.full(2, 0.0, fx.Float32)] * 4

    def _issue_chunk_with_res(
        owner_peer: fx.Int32,
        row_u: fx.Int32,
        row_in_blk: fx.Int32,
        row_soff: fx.Int32,
        c_const: int,
        valid: fx.Boolean | None = None,
    ):
        raw_c = _issue_ag_chunk_c(owner_peer, row_u, row_in_blk, c_const, valid=valid)
        if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
            rvoff = fx.Int32(c_const * 1024) + lane * fx.Int32(16)
            if valid is not None:
                rvoff = valid.select(rvoff, fx.Int32(cl.DROP_OFF))
            res_c = isa.buf_load_v4i32(res_in_rsrc, rvoff, row_soff, aux=isa.AUX_NT)
        else:
            res_c = z_v4
        return raw_c, res_c

    def _store_norm_row(row_acc, row_soff: fx.Int32, rstd_pk) -> None:
        if fx.const_expr(hoist_wt):
            for c_i in fx.range_constexpr(n_chunks):
                _store_ag_out_c(row_acc[c_i], c_i, row_soff, wt_vecs[c_i], rstd_pk)
        else:
            w_cur = isa.buf_load_v4i32(
                wt_rsrc, lane * fx.Int32(16), 0, aux=isa.AUX_NONE
            )
            for c_i in fx.range_constexpr(n_chunks):
                if fx.const_expr(c_i + 1 < n_chunks):
                    w_nxt = isa.buf_load_v4i32(
                        wt_rsrc,
                        fx.Int32((c_i + 1) * 1024) + lane * fx.Int32(16),
                        0,
                        aux=isa.AUX_NONE,
                    )
                    isa.wait_vmcnt(1)
                else:
                    isa.wait_vmcnt(0)
                _store_ag_out_c(row_acc[c_i], c_i, row_soff, w_cur, rstd_pk)
                if fx.const_expr(c_i + 1 < n_chunks):
                    w_cur = w_nxt

    # Step 0 (first num_wgs * 8 rows = 2048 rows): decode pre-w_fin chunks while
    # AG(w_fin) is in flight; keep _wait_w_fin_uniform() outside divergent branches!
    r0 = wave_id
    v0 = r0 < total_out_rows
    sr0 = v0.select(r0, fx.Int32(0))
    op0 = sr0 // owner_stride
    orow0 = sr0 % owner_stride
    ru0 = orow0 // fx.Int32(4)
    rib0 = orow0 % fx.Int32(4)
    rsoff0 = sr0 * fx.Int32(cfg.model_dim * 2)

    row_acc0 = [list(z_acc) for _ in range(n_chunks)]
    sq0 = fx.Float32(0.0)

    # Step 0 Stage A: pre-w_fin chunks [0 .. n_chunks_pre)
    if fx.const_expr(n_chunks_pre > 0):
        raw_cur0, res_cur0 = _issue_chunk_with_res(op0, ru0, rib0, rsoff0, 0, valid=v0)
        for c_i in fx.range_constexpr(n_chunks_pre):
            if fx.const_expr(c_i + 1 < n_chunks_pre):
                raw_nxt0, res_nxt0 = _issue_chunk_with_res(
                    op0, ru0, rib0, rsoff0, c_i + 1, valid=v0
                )
                rocdl.sched_barrier(0)
                isa.wait_vmcnt(n_chunk_loads)
                rocdl.sched_barrier(0)
            else:
                rocdl.sched_barrier(0)
                isa.wait_vmcnt(0)
                rocdl.sched_barrier(0)
            acc_c = _decode_ag_chunk_pk(raw_cur0)
            if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
                acc_c = _apply_res_ag_c(acc_c, res_cur0, c_i, rsoff0, valid=v0)
            for j in fx.range_constexpr(4):
                e0 = fx.Float32(acc_c[j][0])
                e1 = fx.Float32(acc_c[j][1])
                sq0 = sq0 + e0 * e0 + e1 * e1
            row_acc0[c_i] = acc_c
            if fx.const_expr(c_i + 1 < n_chunks_pre):
                raw_cur0 = raw_nxt0
                res_cur0 = res_nxt0

    # Step 0 Stage B: UNCONDITIONAL WG-uniform wait for CTRL_RED_DONE[w_fin] + AG(w_fin)
    _wait_w_fin_uniform()

    # Step 0 Stage C: final-window chunks [n_chunks_pre .. n_chunks)
    if fx.const_expr(n_chunks_pre < n_chunks):
        raw_cur0, res_cur0 = _issue_chunk_with_res(
            op0, ru0, rib0, rsoff0, n_chunks_pre, valid=v0
        )
        for c_i in fx.range_constexpr(n_chunks_pre, n_chunks):
            if fx.const_expr(c_i + 1 < n_chunks):
                raw_nxt0, res_nxt0 = _issue_chunk_with_res(
                    op0, ru0, rib0, rsoff0, c_i + 1, valid=v0
                )
                rocdl.sched_barrier(0)
                isa.wait_vmcnt(n_chunk_loads)
                rocdl.sched_barrier(0)
            else:
                rocdl.sched_barrier(0)
                isa.wait_vmcnt(0)
                rocdl.sched_barrier(0)
            acc_c = _decode_ag_chunk_pk(raw_cur0)
            if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
                acc_c = _apply_res_ag_c(acc_c, res_cur0, c_i, rsoff0, valid=v0)
            for j in fx.range_constexpr(4):
                e0 = fx.Float32(acc_c[j][0])
                e1 = fx.Float32(acc_c[j][1])
                sq0 = sq0 + e0 * e0 + e1 * e1
            row_acc0[c_i] = acc_c
            if fx.const_expr(c_i + 1 < n_chunks):
                raw_cur0 = raw_nxt0
                res_cur0 = res_nxt0

    total_sq0 = _wave_sum_f32(sq0)
    rstd0 = fx.Float32(
        fmath.rsqrt(total_sq0 * fx.Float32(1.0 / float(cfg.model_dim)) + eps_f32)
    )
    rstd0 = fx.Int32(
        rocdl.readfirstlane(T.i32, rstd0.bitcast(fx.Int32).ir_value())
    ).bitcast(fx.Float32)
    rstd_pk0 = fx.Vector.from_elements([rstd0, rstd0], fx.Float32)
    if v0:
        _store_norm_row(row_acc0, rsoff0, rstd_pk0)

    # Remaining rows: all windows ready -> zero-barrier wave-per-row with
    # intra-row chunk lookahead + cross-row chunk-0 prefetch
    r_cur = wave_id + total_waves
    if r_cur < total_out_rows:
        op_c = r_cur // owner_stride
        orow_c = r_cur % owner_stride
        ru_c = orow_c // fx.Int32(4)
        rib_c = orow_c % fx.Int32(4)
        rsoff_c = r_cur * fx.Int32(cfg.model_dim * 2)
        raw_c0_cur, res_c0_cur = _issue_chunk_with_res(op_c, ru_c, rib_c, rsoff_c, 0)

        while r_cur < total_out_rows:
            op_cur = r_cur // owner_stride
            orow_cur = r_cur % owner_stride
            ru_cur = orow_cur // fx.Int32(4)
            rib_cur = orow_cur % fx.Int32(4)
            rsoff_cur = r_cur * fx.Int32(cfg.model_dim * 2)

            r_nxt = r_cur + total_waves
            has_nxt = r_nxt < total_out_rows

            row_acc = [list(z_acc) for _ in range(n_chunks)]
            sq_sum = fx.Float32(0.0)
            raw_cur = raw_c0_cur
            res_cur = res_c0_cur
            raw_c0_nxt = z_raw_ag
            res_c0_nxt = z_v4

            for c_i in fx.range_constexpr(n_chunks):
                if fx.const_expr(c_i + 1 < n_chunks):
                    raw_nxt, res_nxt = _issue_chunk_with_res(
                        op_cur, ru_cur, rib_cur, rsoff_cur, c_i + 1
                    )
                    rocdl.sched_barrier(0)
                    isa.wait_vmcnt(n_chunk_loads)
                    rocdl.sched_barrier(0)
                else:
                    if has_nxt:
                        op_n = r_nxt // owner_stride
                        orow_n = r_nxt % owner_stride
                        ru_n = orow_n // fx.Int32(4)
                        rib_n = orow_n % fx.Int32(4)
                        rsoff_n = r_nxt * fx.Int32(cfg.model_dim * 2)
                        raw_c0_nxt, res_c0_nxt = _issue_chunk_with_res(
                            op_n, ru_n, rib_n, rsoff_n, 0
                        )
                        rocdl.sched_barrier(0)
                        isa.wait_vmcnt(n_chunk_loads)
                        rocdl.sched_barrier(0)
                    else:
                        rocdl.sched_barrier(0)
                        isa.wait_vmcnt(0)
                        rocdl.sched_barrier(0)

                acc_c = _decode_ag_chunk_pk(raw_cur)
                if fx.const_expr(cfg.epi_mode == "add_rmsnorm"):
                    acc_c = _apply_res_ag_c(acc_c, res_cur, c_i, rsoff_cur)
                for j in fx.range_constexpr(4):
                    e0 = fx.Float32(acc_c[j][0])
                    e1 = fx.Float32(acc_c[j][1])
                    sq_sum = sq_sum + e0 * e0 + e1 * e1
                row_acc[c_i] = acc_c
                if fx.const_expr(c_i + 1 < n_chunks):
                    raw_cur = raw_nxt
                    res_cur = res_nxt

            total_sq = _wave_sum_f32(sq_sum)
            rstd = fx.Float32(
                fmath.rsqrt(total_sq * fx.Float32(1.0 / float(cfg.model_dim)) + eps_f32)
            )
            rstd = fx.Int32(
                rocdl.readfirstlane(T.i32, rstd.bitcast(fx.Int32).ir_value())
            ).bitcast(fx.Float32)
            rstd_pk = fx.Vector.from_elements([rstd, rstd], fx.Float32)
            _store_norm_row(row_acc, rsoff_cur, rstd_pk)

            r_cur = r_nxt
            raw_c0_cur = raw_c0_nxt
            res_c0_cur = res_c0_nxt

    isa.wait_vmcnt_barrier(0)


@flyc.jit
def emit_direct_p2p_owner_reduce_8w(
    direct_comb_me_va: fx.Int64,
    topk_ids_va: fx.Int64,
    out_va: fx.Int64,
    valid_owner_rows_i32: fx.Int32,
    epoch_i32: fx.Int32,
    direct_comb_slot_bytes: fx.Int64,
    direct_comb_s8_off: fx.Int64,
    *,
    model_dim: int,
    topk: int,
    num_experts_total: int,
    world: int = 1,
    output_sp: bool = True,
    peer_ag_tab_va: fx.Int64 | int = 0,
    ag_slot0_off: int = 0,
    ag_slot_bytes: int = 0,
    l_rows_i32: fx.Int32 | int = 0,
    rank_i32: fx.Int32 | int = 0,
    ag_mode: str = "cu_c8_ipc",
) -> None:
    """k-slot owner reduce for Direct CU-P2P fp8_blockwise_1x32 combine.

    - ``output_sp=True``: flat over (row, 16-col chunk) writing BF16 to ``out_va``.
    - ``output_sp=False, ag_mode in ("cu_c8_ipc", "cu_c8_fg")``: flat over
      (row, 8-col chunk) so every lane writes ONE contiguous 16 B BF16 vector
      (1024 B/wave coalesced, zero gaps) to local ``out_va`` and ring-staggered
      over xGMI (``AUX_SYS_NT``) into remote peers' AG slot.
    - ``output_sp=False, ag_mode == "sdma_1d"``: flat over (row, 8-col chunk)
      writing coalesced 16 B BF16 with ``AUX_SYS`` to local ``out_va`` so the
      subsequent IOD SDMA ``sdma_put_1d`` reads coherent memory directly.
    """
    tid = fx.Int32(gpu.thread_id("x"))
    wg_x = fx.Int32(gpu.block_id("x"))
    grid_x = fx.Int32(gpu.grid_dim.x)

    slot = epoch_i32 & fx.Int32(1)
    slot_base_va = direct_comb_me_va + fx.Int64(slot) * fx.Int64(direct_comb_slot_bytes)
    fp8_rsrc = isa.buf_rsrc(slot_base_va, fx.Int32(direct_comb_s8_off))
    s8_rsrc = isa.buf_rsrc(
        slot_base_va + fx.Int64(direct_comb_s8_off),
        fx.Int32(direct_comb_slot_bytes - direct_comb_s8_off),
    )
    row_base_i64 = (
        fx.Int64(fx.Int32(rank_i32)) * fx.Int64(fx.Int32(l_rows_i32))
        if fx.const_expr(not output_sp)
        else fx.Int64(0)
    )
    out_bytes = valid_owner_rows_i32 * fx.Int32(model_dim * 2)
    out_rsrc = isa.buf_rsrc(
        out_va + row_base_i64 * fx.Int64(model_dim * 2),
        out_bytes,
    )
    ids_rsrc = isa.buf_rsrc(
        topk_ids_va + row_base_i64 * fx.Int64(topk * 4),
        valid_owner_rows_i32 * fx.Int32(topk * 4),
    )
    oob = fx.Int32(0x7FFFFF00)
    s8_row_bytes = model_dim // 32

    if fx.const_expr((not output_sp) and (world > 1)):
        # Coalesced 8-element (16 B BF16) per-lane layout: 64 lanes = 1024 B contiguous!
        do_cu_push = ag_mode in ("cu_c8_ipc", "cu_c8_fg")
        local_out_aux = isa.AUX_SYS if ag_mode == "sdma_1d" else isa.AUX_SC1
        if fx.const_expr(do_cu_push):
            ag_slot_off = (
                fx.Int64(ag_slot0_off)
                + fx.Int64(slot) * fx.Int64(ag_slot_bytes)
                + row_base_i64 * fx.Int64(model_dim * 2)
            )
            # Ring-staggered peer order: step s in 1..world-1 -> peer = (rank + s) % world
            # Eliminates N:1 incast onto rank 0!
            ag_peer_rsrcs = []
            for p_step in fx.range_constexpr(1, world):
                p_tgt = (fx.Int32(rank_i32) + fx.Int32(p_step)) % fx.Int32(world)
                p_base_va = isa._uni_i64(
                    isa.agent_ld_u64(
                        fx.Int64(peer_ag_tab_va) + fx.Int64(p_tgt) * fx.Int64(8)
                    )
                )
                ag_peer_rsrcs.append(isa.buf_rsrc(p_base_va + ag_slot_off, out_bytes))

        n_chunks_8 = model_dim // 8
        total_8 = valid_owner_rows_i32 * fx.Int32(n_chunks_8)
        g = wg_x * fx.Int32(cl.BLOCK_THREADS) + tid
        while g < total_8:
            r = g // fx.Int32(n_chunks_8)
            c8 = g - r * fx.Int32(n_chunks_8)
            s8_byte_in_row = c8 >> fx.Int32(2)
            s8_word_off = s8_byte_in_row & fx.Int32(~3)
            s8_byte_shift = (s8_byte_in_row & fx.Int32(3)) * fx.Int32(8)
            ids_off = r * fx.Int32(topk * 4)
            eids = []
            if fx.const_expr(topk % 4 == 0):
                for q in fx.range_constexpr(topk // 4):
                    v4 = isa.buf_load_v4i32(ids_rsrc, ids_off + fx.Int32(16 * q), 0)
                    for j in fx.range_constexpr(4):
                        eids.append(fx.Int32(v4[j]))
            else:
                for s in fx.range_constexpr(topk):
                    eids.append(
                        isa.buf_load_i32(ids_rsrc, ids_off + fx.Int32(4 * s), 0)
                    )
            isa.wait_vmcnt(0)
            v_fp8_0 = []
            v_fp8_1 = []
            v_s8 = []
            for s in fx.range_constexpr(topk):
                ok = fx.Uint32(eids[s]) < fx.Uint32(num_experts_total)
                slot_row = r * fx.Int32(topk) + fx.Int32(s)
                fp8_voff = ok.select(
                    slot_row * fx.Int32(model_dim) + c8 * fx.Int32(8), oob
                )
                s8_voff = ok.select(
                    slot_row * fx.Int32(s8_row_bytes) + s8_word_off, oob
                )
                v_fp8_0.append(isa.buf_load_i32(fp8_rsrc, fp8_voff, 0, aux=isa.AUX_SYS))
                v_fp8_1.append(
                    isa.buf_load_i32(
                        fp8_rsrc, fp8_voff + fx.Int32(4), 0, aux=isa.AUX_SYS
                    )
                )
                v_s8.append(isa.buf_load_i32(s8_rsrc, s8_voff, 0, aux=isa.AUX_SYS))
            isa.wait_vmcnt(0)
            acc = [fx.Float32(0.0)] * 8
            for s in fx.range_constexpr(topk):
                e8 = (v_s8[s].shrui(s8_byte_shift)) & fx.Int32(0xFF)
                sc_f32 = (e8 << fx.Int32(23)).bitcast(fx.Float32)
                vals0 = isa.unpack_fp8x4_f32(v_fp8_0[s], sc_f32)
                vals1 = isa.unpack_fp8x4_f32(v_fp8_1[s], sc_f32)
                for k_i in fx.range_constexpr(4):
                    acc[k_i] = acc[k_i] + vals0[k_i]
                    acc[4 + k_i] = acc[4 + k_i] + vals1[k_i]
            out_w = [_pack_bf16x2(acc[2 * j], acc[2 * j + 1]) for j in range(4)]
            v4_out = fx.Vector.from_elements(out_w, fx.Int32)
            out_voff = r * fx.Int32(model_dim * 2) + c8 * fx.Int32(16)
            isa.buf_store_v4i32(v4_out, out_rsrc, out_voff, 0, aux=local_out_aux)
            if fx.const_expr(do_cu_push):
                for p_idx in fx.range_constexpr(world - 1):
                    isa.buf_store_v4i32(
                        v4_out, ag_peer_rsrcs[p_idx], out_voff, 0, aux=isa.AUX_SYS_NT
                    )
            g = g + grid_x * fx.Int32(cl.BLOCK_THREADS)
        isa.wait_vmcnt(0)
        return

    n_chunks_16 = model_dim // 16
    total = valid_owner_rows_i32 * fx.Int32(n_chunks_16)
    g = wg_x * fx.Int32(cl.BLOCK_THREADS) + tid
    while g < total:
        r = g // fx.Int32(n_chunks_16)
        c16 = g - r * fx.Int32(n_chunks_16)
        s8_byte_in_row = c16 >> fx.Int32(1)
        s8_word_off = s8_byte_in_row & fx.Int32(~3)
        s8_byte_shift = (s8_byte_in_row & fx.Int32(3)) * fx.Int32(8)
        ids_off = r * fx.Int32(topk * 4)
        eids = []
        if fx.const_expr(topk % 4 == 0):
            for q in fx.range_constexpr(topk // 4):
                v4 = isa.buf_load_v4i32(ids_rsrc, ids_off + fx.Int32(16 * q), 0)
                for j in fx.range_constexpr(4):
                    eids.append(fx.Int32(v4[j]))
        else:
            for s in fx.range_constexpr(topk):
                eids.append(isa.buf_load_i32(ids_rsrc, ids_off + fx.Int32(4 * s), 0))
        isa.wait_vmcnt(0)
        v_fp8 = []
        v_s8 = []
        for s in fx.range_constexpr(topk):
            ok = fx.Uint32(eids[s]) < fx.Uint32(num_experts_total)
            slot_row = r * fx.Int32(topk) + fx.Int32(s)
            fp8_voff = ok.select(
                slot_row * fx.Int32(model_dim) + c16 * fx.Int32(16), oob
            )
            s8_voff = ok.select(slot_row * fx.Int32(s8_row_bytes) + s8_word_off, oob)
            v_fp8.append(isa.buf_load_v4i32(fp8_rsrc, fp8_voff, 0, aux=isa.AUX_SYS))
            v_s8.append(isa.buf_load_i32(s8_rsrc, s8_voff, 0, aux=isa.AUX_SYS))
        isa.wait_vmcnt(0)
        acc = [fx.Float32(0.0)] * 16
        for s in fx.range_constexpr(topk):
            e8 = (v_s8[s].shrui(s8_byte_shift)) & fx.Int32(0xFF)
            sc_f32 = (e8 << fx.Int32(23)).bitcast(fx.Float32)
            for w_i in fx.range_constexpr(4):
                vals4 = isa.unpack_fp8x4_f32(fx.Int32(v_fp8[s][w_i]), sc_f32)
                for k_i in fx.range_constexpr(4):
                    acc[w_i * 4 + k_i] = acc[w_i * 4 + k_i] + vals4[k_i]
        out_w = [_pack_bf16x2(acc[2 * j], acc[2 * j + 1]) for j in range(8)]
        v4_out0 = fx.Vector.from_elements(out_w[:4], fx.Int32)
        v4_out1 = fx.Vector.from_elements(out_w[4:], fx.Int32)
        out_voff = r * fx.Int32(model_dim * 2) + c16 * fx.Int32(32)
        isa.buf_store_v4i32(v4_out0, out_rsrc, out_voff, 0, aux=isa.AUX_SC1)
        isa.buf_store_v4i32(
            v4_out1, out_rsrc, out_voff + fx.Int32(16), 0, aux=isa.AUX_SC1
        )
        g = g + grid_x * fx.Int32(cl.BLOCK_THREADS)
    isa.wait_vmcnt(0)
