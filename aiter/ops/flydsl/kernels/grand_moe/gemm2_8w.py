# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Grand MoE Work Package C: 1x8-wave (known_block_size=512, agpr=0) GEMM2 engine."""

from __future__ import annotations

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.grand_moe import common_isa as isa
from aiter.ops.flydsl.kernels.grand_moe import ctrl_layout as cl


@dataclass(frozen=True)
class Gemm2Config:
    model_dim: int  # D
    inter_dim_loc: int  # I_loc (% 64 == 0)
    num_experts_loc: int  # E_loc
    topk: int  # k
    bd_win: int = 512  # 512 | 1024 | 2048 | D (in Mode C3)
    h_dtype: str = "fp4"  # "fp4" | "fp8"
    w2_dtype: str = "fp4"  # "fp4" | "fp8"
    p_dtype: str = "fp8"  # "fp8" | "bf16"
    mode: str = "auto"  # "short_k_w2_stat" | "long_k_pingpong" | "fused_lds_h" | "auto"
    bm_total: int = 64  # 32 | 64 (short_k/fused) | 128 | 256 (long_k)
    mfma_shape: str = "16x16x128"  # "16x16x128"
    compact_partials: bool = False  # False -> tok*k+slot; True -> route_dst_row[s_pos]
    p_streaming_nt: bool = False  # True -> AUX_SC1_NT, False -> AUX_SC1
    poll_hrdy_w0: bool = False
    hrdy_n_slices: int = 1
    block_m_sort: int = 64
    wait_g1_done_before_w1: bool = False
    n_prod_g1: int = 256
    direct_p2p_combine: bool = False
    # Non-SP direct P2P: sorted_ids already carry global token indices u in [0, t_global),
    # so owner = u // l_rows and orig_row = u % l_rows without reading dc_orig_rsrc.
    direct_p2p_no_orig: bool = False
    world: int = 1
    # Per-item overhead (claim, m-group load, end-of-item store drain) for the subtile
    # split chooser, in 1/4096 subtile: base + t_global * per_tok / tiles. 0 = ignore.
    item_ovh_base_q12: int = 0
    item_ovh_tok_q12: int = 0
    # Wide-N: both 4-wave halves share the tile's bm_total (<= 64) rows and each computes
    # its own 256-col N-subtile, so one K-loop pass covers two subtiles.
    wide_n: bool = False
    # Non-temporal streaming for single-tile W2 reads (avoids L2 thrashing at small T).
    w2_nt: bool = False


def resolve_gemm2_mode(cfg: Gemm2Config) -> str:
    """Resolve 'auto' mode into concrete operating mode."""
    if cfg.mode != "auto":
        return cfg.mode
    max_short_k_i = 384 if cfg.w2_dtype == "fp8" else 576
    if (
        cfg.inter_dim_loc <= max_short_k_i
        and cfg.bd_win in (512, 1024, 2048)
        and cfg.bm_total == 64
    ):
        return "short_k_w2_stat"
    return "long_k_pingpong"


def _validate_cfg(cfg: Gemm2Config) -> str:
    if cfg.inter_dim_loc <= 0 or cfg.inter_dim_loc % 64 != 0:
        raise ValueError(
            f"inter_dim_loc={cfg.inter_dim_loc} must be a positive multiple of 64"
        )
    if cfg.h_dtype not in ("fp4", "fp8"):
        raise ValueError(f"Unsupported h_dtype={cfg.h_dtype}")
    if cfg.w2_dtype not in ("fp4", "fp8"):
        raise ValueError(f"Unsupported w2_dtype={cfg.w2_dtype}")
    if cfg.p_dtype not in ("fp8", "bf16"):
        raise ValueError(f"Unsupported p_dtype={cfg.p_dtype}")
    if cfg.mfma_shape != "16x16x128":
        raise ValueError(
            f"Unsupported mfma_shape={cfg.mfma_shape}; only '16x16x128' is supported"
        )
    if cfg.poll_hrdy_w0:
        if cfg.hrdy_n_slices <= 0:
            raise ValueError(f"hrdy_n_slices must be >= 1, got {cfg.hrdy_n_slices}")
        if cfg.block_m_sort <= 0:
            raise ValueError(f"block_m_sort must be >= 1, got {cfg.block_m_sort}")
    mode = resolve_gemm2_mode(cfg)
    if mode not in ("short_k_w2_stat", "long_k_pingpong", "fused_lds_h"):
        raise ValueError(f"Unsupported mode={cfg.mode}")
    if cfg.direct_p2p_combine:
        if cfg.p_dtype != "fp8":
            raise ValueError("direct_p2p_combine requires p_dtype='fp8'")
        if mode != "long_k_pingpong":
            raise ValueError(
                f"direct_p2p_combine requires mode='long_k_pingpong', got {mode}"
            )
    if mode == "short_k_w2_stat":
        if cfg.bd_win <= 0 or cfg.bd_win % 512 != 0:
            raise ValueError(
                f"short_k_w2_stat requires bd_win to be a positive multiple of 512, got {cfg.bd_win}"
            )
        if cfg.bm_total != 64:
            raise ValueError(
                f"short_k_w2_stat requires bm_total=64, got {cfg.bm_total}"
            )
        if cfg.w2_dtype == "fp8" and cfg.inter_dim_loc > 384:
            raise ValueError(
                f"short_k_w2_stat with w2_dtype='fp8' requires inter_dim_loc <= 384, got {cfg.inter_dim_loc}"
            )
    else:
        if cfg.bd_win % 256 != 0:
            raise ValueError(f"bd_win={cfg.bd_win} must be a multiple of 256")
        if cfg.bm_total not in (32, 64, 128, 256):
            raise ValueError(
                f"Unsupported bm_total={cfg.bm_total}; must be >= 32 (32, 64, 128, 256)"
            )
    if cfg.wide_n and not (
        mode == "long_k_pingpong"
        and cfg.bm_total in (32, 64)
        and cfg.h_dtype == "fp4"
        and cfg.w2_dtype == "fp4"
        and cfg.direct_p2p_combine
        and cfg.bd_win % 512 == 0
    ):
        raise ValueError(
            "wide_n requires long_k_pingpong, bm_total in (32, 64), fp4 H/W2, "
            "direct_p2p_combine and an even number of 256-col subtiles"
        )
    return mode


def compute_lds_bytes(cfg: Gemm2Config, *, h_from_lds: bool = False) -> int:
    """Compute exact LDS byte budget for the given Gemm2Config."""
    mode = resolve_gemm2_mode(cfg)
    h_pack = 2 if cfg.h_dtype == "fp4" else 1
    w_pack = 2 if cfg.w2_dtype == "fp4" else 1
    if mode == "short_k_w2_stat":
        n_kb = (cfg.inter_dim_loc + 127) // 128
        if cfg.mfma_shape == "32x32x64":
            bk_bytes = 64 // h_pack
            h_slot = cfg.bm_total * ((cfg.inter_dim_loc + 63) // 64) * bk_bytes
        else:
            h_slot = cfg.bm_total * n_kb * (128 // h_pack)
        relay_pitch = 256 + 16 if cfg.p_dtype == "fp8" else 512 + 16
        relay_slot = 64 * relay_pitch
        n_relay_slots = 4 if (cfg.p_dtype == "fp8" or cfg.inter_dim_loc <= 384) else 2
        off_s8 = n_relay_slots * relay_slot
        off_h = off_s8 + (6144 if cfg.p_dtype == "fp8" else 0)
        off_dst = off_h + 2 * h_slot
        total = off_dst + 256 + 16
        return ((total + 255) // 256) * 256

    # Mode C2 / C3: (BM_total, BN_D=256, BK=128)
    bk = 64 if cfg.mfma_shape == "32x32x64" else 128
    n_sub_pass = 2 if cfg.wide_n else 1
    h_slot = cfg.bm_total * (bk // h_pack)
    w_slot = n_sub_pass * 256 * (bk // w_pack)
    relay_pitch = 256 + 16 if cfg.p_dtype == "fp8" else 512 + 16
    epi_lds = n_sub_pass * cfg.bm_total * relay_pitch
    s8_bytes = cfg.bm_total * 32 if cfg.p_dtype == "fp8" else 0
    k_stages_c2 = (
        3
        if ((not h_from_lds) and (3 * (h_slot + w_slot) + 256 + s8_bytes <= 159_744))
        else 2
    )
    k_loop_lds = (0 if h_from_lds else k_stages_c2 * h_slot) + k_stages_c2 * w_slot
    no_alias_relay = (
        (not h_from_lds)
        and (k_stages_c2 == 3)
        and (k_loop_lds + epi_lds + 256 + s8_bytes <= 159_744)
    )
    total = (
        (k_loop_lds + epi_lds if no_alias_relay else max(k_loop_lds, epi_lds))
        + 256
        + s8_bytes
    )
    return ((total + 255) // 256) * 256


# ---------------------------------------------------------------------------
# Low-level LDS / Scalar Helpers
# ---------------------------------------------------------------------------
def _lds_load_v4i32(lds_addr_i32: fx.Int32) -> fx.Vector:
    ptr = fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 16),
        fx.Int32(lds_addr_i32),
    )
    return fx.Vector(fx.ptr_load(ptr, result_type=T.vec(4, T.i32)))


def _lds_load_v4i32_asm(lds_addr_i32: fx.Int32) -> fx.Vector:
    return _lds_load_v4i32(lds_addr_i32)


def _lds_load_v2i32(lds_addr_i32: fx.Int32) -> fx.Vector:
    ptr = fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 8),
        fx.Int32(lds_addr_i32),
    )
    return fx.Vector(fx.ptr_load(ptr, result_type=T.vec(2, T.i32)))


def _lds_load_i32(lds_addr_i32: fx.Int32) -> fx.Int32:
    ptr = fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 4),
        fx.Int32(lds_addr_i32),
    )
    return fx.Int32(fx.ptr_load(ptr, result_type=T.i32))


def _lds_store_v4i32(lds_addr_i32: fx.Int32, val_v4i32) -> None:
    ptr = fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 16),
        fx.Int32(lds_addr_i32),
    )
    fx.ptr_store(isa._unwrap(val_v4i32), ptr)


def _lds_store_i32(lds_addr_i32: fx.Int32, val_i32: fx.Int32) -> None:
    ptr = fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 4),
        fx.Int32(lds_addr_i32),
    )
    fx.ptr_store(fx.Int32(val_i32).ir_value(), ptr)


def _lds_store_i16(lds_addr_i32: fx.Int32, val_i16: fx.Int16) -> None:
    ptr = fx.inttoptr(
        fx.PointerType.get(T.i16, fx.AddressSpace.Shared, 2),
        fx.Int32(lds_addr_i32),
    )
    fx.ptr_store(fx.Int16(val_i16).ir_value(), ptr)


def _lds_store_i8(lds_addr_i32: fx.Int32, val_i8: fx.Int8) -> None:
    ptr = fx.inttoptr(
        fx.PointerType.get(T.i8, fx.AddressSpace.Shared, 1),
        fx.Int32(lds_addr_i32),
    )
    fx.ptr_store(fx.Int8(val_i8).ir_value(), ptr)


def _f32_to_bf16_bits(val_f32: fx.Float32) -> fx.Int32:
    """Round-to-nearest-even float32 -> uint16 bf16 in low 16 bits of Int32."""
    bits = fx.Float32(val_f32).bitcast(fx.Int32)
    lsb = (bits.shrui(fx.Int32(16))) & fx.Int32(1)
    rounded = bits + fx.Int32(0x7FFF) + lsb
    return rounded.shrui(fx.Int32(16)) & fx.Int32(0xFFFF)


def _cvtfp8_scalar(val_f32: fx.Float32, scale_f32: fx.Float32) -> fx.Int8:
    """Convert 1 float32 -> 1 fp8_e4m3fn byte using hardware v_cvt_scalef32_pk_fp8_f32."""
    pk = isa.pack_fp8x4_f32(
        [val_f32, fx.Float32(0.0), fx.Float32(0.0), fx.Float32(0.0)], scale_f32
    )
    return fx.Int8(pk & fx.Int32(0xFF))


def _lds_swizzle_b16(row: fx.Int32, col_b: fx.Int32, row_bytes: int) -> fx.Int32:
    """XOR16 swizzle for bank-conflict-free 16B LDS access."""
    if row_bytes >= 64:
        mask = ((row & fx.Int32(3)) ^ ((row >> fx.Int32(2)) & fx.Int32(3))) << fx.Int32(
            4
        )
        return col_b ^ mask
    mask = (row & fx.Int32(1)) << fx.Int32(4)
    return col_b ^ mask


def _resolve_dst_row(
    sid_rsrc,
    route_rsrc,
    use_route_tbl: bool,
    s_pos: fx.Int32,
    t_valid_i32: fx.Int32,
    topk: int,
) -> fx.Int32:
    """Resolve destination row index in P8/P16 buffer (-1 if padded/invalid)."""
    if const_expr(use_route_tbl):
        return isa.buf_load_i32(route_rsrc, s_pos * fx.Int32(4), 0, aux=isa.AUX_NONE)
    sid = isa.buf_load_i32(sid_rsrc, s_pos * fx.Int32(4), 0, aux=isa.AUX_NONE)
    tok = sid & fx.Int32(0xFFFFFF)
    slot = sid.shrui(fx.Int32(24))
    valid = fx.Uint32(tok) < fx.Uint32(t_valid_i32)
    return valid.select(tok * fx.Int32(topk) + slot, fx.Int32(-1))


@flyc.jit
def _find_expert_for_tile(
    exp_offs_ptr,
    num_experts_loc: int,
    t_idx: fx.Int32,
) -> fx.Int32:
    """Binary search exp_tile_offs[0..E_loc] for e with exp_offs[e] <= t_idx < exp_offs[e+1]."""
    lo = fx.Int32(0)
    hi = fx.Int32(num_experts_loc)
    while lo + fx.Int32(1) < hi:
        mid = (lo + hi).shrui(fx.Int32(1))
        m_off = isa._uni_i32(fx.Int32(exp_offs_ptr[mid]))
        if m_off <= t_idx:
            lo = mid
        else:
            hi = mid
    return lo


@flyc.jit
def _claim_first_active_expert(
    num_active_exps_i32: fx.Int32,
    active_wgs_per_xcd: fx.Int32 | int | None = None,
) -> fx.Int32:
    """Lock-free static first-item assignment for (xcd_static, slot_in_xcd).

    Each WG in a grid_x (multiple of 8) claims item (v_start + slot_in_xcd) of its
    own XCD slice with zero atomics, zero global loads, and zero barriers.
    """
    wg_x = fx.Int32(gpu.block_id("x"))
    xcd_s = wg_x & fx.Int32(7)
    slot_s = wg_x.shrui(fx.Int32(3))
    q = fx.Uint32(num_active_exps_i32) // fx.Uint32(8)
    rem = fx.Uint32(num_active_exps_i32) % fx.Uint32(8)
    v_len = fx.Int32(q) + (fx.Uint32(xcd_s) < rem).select(fx.Int32(1), fx.Int32(0))
    v_start = fx.Int32(q) * xcd_s + (fx.Uint32(xcd_s) < rem).select(
        xcd_s, fx.Int32(rem)
    )
    if const_expr(active_wgs_per_xcd is None):
        cond = slot_s < v_len
    else:
        eff_per_xcd = fx.Int32(active_wgs_per_xcd)
        cond = (slot_s < v_len) & (slot_s < eff_per_xcd)
    return isa._uni_i32(cond.select(v_start + slot_s, fx.Int32(-1)))


@flyc.jit
def _claim_next_active_expert(
    ctrl_slot_va: fx.Int64,
    ctrl_cur_off_words: fx.Int32,
    num_active_exps_i32: fx.Int32,
    xcd_i32: fx.Int32,
    lds_claim_addr: fx.Int32,
    wave_i32: fx.Int32,
    lane_i32: fx.Int32,
    *,
    static_base_per_xcd: fx.Int32 | int = 0,
) -> fx.Int32:
    """Claim next active expert index via local XCD cursor + ring-order stealing.

    When static_base_per_xcd > 0, indices [0, static_base_per_xcd) of each XCD slice
    were already statically assigned, so dynamic claiming covers [static_base_per_xcd, v_len).
    Returns a wave-uniform active_expert index in [0, num_active_exps), or -1 if done.
    """
    base_i32 = fx.Int32(static_base_per_xcd)
    res = fx.Int32(-1)
    if num_active_exps_i32 > base_i32 * fx.Int32(8):
        if wave_i32 == fx.Int32(0):
            q = fx.Uint32(num_active_exps_i32) // fx.Uint32(8)
            rem = fx.Uint32(num_active_exps_i32) % fx.Uint32(8)
            # Fast path: try local XCD (d = 0) on lane 0 first to avoid remote cursor traffic.
            found_local = fx.Int32(-1)
            if lane_i32 == fx.Int32(0):
                v_len0 = fx.Int32(q) + (fx.Uint32(xcd_i32) < rem).select(
                    fx.Int32(1), fx.Int32(0)
                )
                dyn_len0 = v_len0 - base_i32
                if dyn_len0 > fx.Int32(0):
                    cur_addr0 = ctrl_slot_va + fx.Int64(
                        (ctrl_cur_off_words + fx.Int32(32) * xcd_i32) * fx.Int32(4)
                    )
                    if isa.agent_ld_u32(cur_addr0) < dyn_len0:
                        idx0 = isa.agent_atomic_add_i32(cur_addr0, fx.Int32(1))
                        if idx0 < dyn_len0:
                            v_start0 = fx.Int32(q) * xcd_i32 + (
                                fx.Uint32(xcd_i32) < rem
                            ).select(xcd_i32, fx.Int32(rem))
                            found_local = v_start0 + base_i32 + idx0
            found_u = isa._uni_i32(found_local)
            if found_u >= fx.Int32(0):
                if lane_i32 == fx.Int32(0):
                    _lds_store_i32(lds_claim_addr, found_u)
            else:
                # Local XCD exhausted: probe remaining 7 remote XCDs in parallel across lanes 1..7.
                is_probe = (lane_i32 >= fx.Int32(1)) & (lane_i32 < fx.Int32(8))
                vic_l = (xcd_i32 + (lane_i32 & fx.Int32(7))) & fx.Int32(7)
                v_len_l = fx.Int32(q) + (fx.Uint32(vic_l) < rem).select(
                    fx.Int32(1), fx.Int32(0)
                )
                dyn_len_l = v_len_l - base_i32
                has_work_l = fx.Boolean(False)
                if is_probe & (dyn_len_l > fx.Int32(0)):
                    cur_addr_l = ctrl_slot_va + fx.Int64(
                        (ctrl_cur_off_words + fx.Int32(32) * vic_l) * fx.Int32(4)
                    )
                    has_work_l = isa.agent_ld_u32(cur_addr_l) < dyn_len_l
                avail_mask = isa._uni_i32(
                    fx.Int32(
                        fx.Int64(isa.rocdl.ballot(T.i64, has_work_l.ir_value()))
                        & fx.Int64(0xFE)
                    )
                )
                if lane_i32 == fx.Int32(0):
                    found = fx.Int32(-1)
                    mask = avail_mask.shrui(fx.Int32(1))
                    d = fx.Int32(1)
                    while (mask != fx.Int32(0)) & (found == fx.Int32(-1)):
                        if (mask & fx.Int32(1)) != fx.Int32(0):
                            vic = (xcd_i32 + d) & fx.Int32(7)
                            v_len = fx.Int32(q) + (fx.Uint32(vic) < rem).select(
                                fx.Int32(1), fx.Int32(0)
                            )
                            v_start = fx.Int32(q) * vic + (fx.Uint32(vic) < rem).select(
                                vic, fx.Int32(rem)
                            )
                            dyn_len = v_len - base_i32
                            cur_addr = ctrl_slot_va + fx.Int64(
                                (ctrl_cur_off_words + fx.Int32(32) * vic) * fx.Int32(4)
                            )
                            idx = isa.agent_atomic_add_i32(cur_addr, fx.Int32(1))
                            if idx < dyn_len:
                                found = v_start + base_i32 + idx
                        mask = mask.shrui(fx.Int32(1))
                        d = d + fx.Int32(1)
                    _lds_store_i32(lds_claim_addr, found)
        isa.wait_lgkmcnt(0)
        isa.s_barrier()
        res = isa._uni_i32(_lds_load_i32(lds_claim_addr))
    return res


@flyc.jit
def _claim_next_active_expert_batch(
    ctrl_slot_va: fx.Int64,
    ctrl_cur_off_words: fx.Int32,
    num_active_exps_i32: fx.Int32,
    xcd_i32: fx.Int32,
    lds_claim_addr: fx.Int32,
    wave_i32: fx.Int32,
    lane_i32: fx.Int32,
    batch_i32: fx.Int32,
    *,
    static_base_per_xcd: fx.Int32 | int = 0,
) -> tuple[fx.Int32, fx.Int32]:
    """Claim up to batch_i32 (1 or 2) contiguous items via XCD cursor + ring stealing."""
    base_i32 = fx.Int32(static_base_per_xcd)
    res0 = fx.Int32(-1)
    res1 = fx.Int32(-1)
    if num_active_exps_i32 > base_i32 * fx.Int32(8):
        if wave_i32 == fx.Int32(0) and lane_i32 == fx.Int32(0):
            q = fx.Uint32(num_active_exps_i32) // fx.Uint32(8)
            rem = fx.Uint32(num_active_exps_i32) % fx.Uint32(8)
            found = fx.Int32(-1)
            d = fx.Int32(0)
            while d < fx.Int32(8) and found == fx.Int32(-1):
                vic = (xcd_i32 + d) & fx.Int32(7)
                v_len = fx.Int32(q) + (fx.Uint32(vic) < rem).select(
                    fx.Int32(1), fx.Int32(0)
                )
                v_start = fx.Int32(q) * vic + (fx.Uint32(vic) < rem).select(
                    vic, fx.Int32(rem)
                )
                dyn_len = v_len - base_i32
                if dyn_len > fx.Int32(0):
                    cur_addr = ctrl_slot_va + fx.Int64(
                        (ctrl_cur_off_words + fx.Int32(32) * vic) * fx.Int32(4)
                    )
                    if isa.agent_ld_u32(cur_addr) < dyn_len:
                        idx = isa.agent_atomic_add_i32(cur_addr, batch_i32)
                        if idx < dyn_len:
                            w0 = v_start + base_i32 + idx
                            has_nxt = (
                                (batch_i32 > fx.Int32(1))
                                & (idx + fx.Int32(1) < dyn_len)
                            ).select(fx.Int32(1), fx.Int32(0))
                            found = (w0 << fx.Int32(1)) | has_nxt
                d = d + fx.Int32(1)
            _lds_store_i32(lds_claim_addr, found)
        isa.wait_lgkmcnt(0)
        isa.s_barrier()
        packed = isa._uni_i32(_lds_load_i32(lds_claim_addr))
        if packed >= fx.Int32(0):
            res0 = isa._uni_i32(packed.shrui(fx.Int32(1)))
            if (packed & fx.Int32(1)) != fx.Int32(0):
                res1 = isa._uni_i32(res0 + fx.Int32(1))
    return res0, res1


def _emit_16x16_step(
    w_vec,
    h_vec,
    acc,
    ws_i32: fx.Int32,
    hs_i32: fx.Int32,
    *,
    w_fp8: bool,
    h_fp8: bool,
    opsel_w: int,
    opsel_h: int,
):
    return isa.mfma_scale_16x16x128(
        w_vec,
        h_vec,
        acc,
        ws_i32,
        hs_i32,
        w_fp8=w_fp8,
        x_fp8=h_fp8,
        opsel_w=opsel_w,
        opsel_x=opsel_h,
    )


def _emit_32x32_step(
    w_vec,
    h_vec,
    acc,
    ws_i32: fx.Int32,
    hs_i32: fx.Int32,
    *,
    w_fp8: bool,
    h_fp8: bool,
    opsel_w: int,
    opsel_h: int,
):
    return isa.mfma_scale_32x32x64(
        w_vec,
        h_vec,
        acc,
        ws_i32,
        hs_i32,
        w_fp8=w_fp8,
        x_fp8=h_fp8,
        opsel_w=opsel_w,
        opsel_x=opsel_h,
    )


@flyc.jit
def _wait_hrdy_sort_tiles(
    hrdy_epoch_va: fx.Int64,
    st_first: fx.Int32,
    n_st: int,
    n_slices: int,
    epoch_i32: fx.Int32,
    err_va: fx.Int64,
    tid: fx.Int32,
    *,
    st_end: fx.Int32 | None = None,
    wg_barrier: bool = True,
) -> None:
    """Spin-poll hrdy_epoch[st * n_slices + s] == epoch_i32.

    When wg_barrier=True (lockstep WG entry), tid==0 polls and all 512 threads
    synchronize via s_barrier(). When wg_barrier=False (inside C1's staggered
    4+4 half-group M-tile loop), lane 0 of each wave polls with no WG barrier
    so the 4+4 stagger is preserved.
    """
    del err_va
    is_poller = (
        tid == fx.Int32(0)
        if const_expr(wg_barrier)
        else ((tid & fx.Int32(63)) == fx.Int32(0))
    )
    if is_poller:
        st_off = fx.Int32(0)
        while st_off < fx.Int32(n_st):
            st = st_first + st_off
            st_valid = fx.Boolean(True) if const_expr(st_end is None) else (st < st_end)
            if st_valid:
                s = fx.Int32(0)
                while s < fx.Int32(n_slices):
                    addr = hrdy_epoch_va + fx.Int64(
                        (st * fx.Int32(n_slices) + s) * fx.Int32(4)
                    )
                    while isa.agent_ld_u32(addr) != epoch_i32:
                        isa.rocdl.s_sleep(1)
                    s = s + fx.Int32(1)
            st_off = st_off + fx.Int32(1)
    if const_expr(wg_barrier):
        isa.s_barrier()


@flyc.jit
def _wait_g1_done(
    ctrl_slot_va: fx.Int64,
    n_prod_g1: int,
    err_va: fx.Int64,
    tid: fx.Int32,
) -> None:
    """Wait until CTRL_G1_DONE >= n_prod_g1 on tid==0, then s_barrier()."""
    if tid == fx.Int32(0):
        g1_done_va = ctrl_slot_va + fx.Int64(cl.CTRL_G1_DONE * 4)
        t0 = isa.s_memrealtime()
        timed_out = fx.Int32(0)
        iters = fx.Int32(0)
        while (isa.agent_ld_u32(g1_done_va) < fx.Int32(n_prod_g1)) & (
            timed_out == fx.Int32(0)
        ):
            isa.rocdl.s_sleep(1)
            iters = iters + fx.Int32(1)
            if (iters & fx.Int32(63)) == fx.Int32(0):  # noqa: SIM102
                if (isa.s_memrealtime() - t0) > fx.Int64(cl.DEFAULT_TIMEOUT_TICKS):
                    timed_out = fx.Int32(1)
        if (timed_out != fx.Int32(0)) & (err_va != fx.Int64(0)):
            isa.sys_atomic_or_i32(err_va, fx.Int32(cl.ERR_CTRL))
    isa.s_barrier()


# ---------------------------------------------------------------------------
# Mode C1: Short-K W2-Stationary + 4+4 Column-Half Stagger (I_loc <= 576, BD % 512 == 0)
# ---------------------------------------------------------------------------
@flyc.jit
def _emit_mode_c1(
    lds_base_i32: fx.Int32,
    hq_va: fx.Int64,
    hss_va: fx.Int64,
    w2_va: fx.Int64,
    w2s_va: fx.Int64,
    sorted_ids_va: fx.Int64,
    sorted_weights_va: fx.Int64,
    exp_tile_offs_va: fx.Int64,
    active_exps_va: fx.Int64,
    num_active_exps_i32: fx.Int32,
    route_dst_row_va: fx.Int64,
    p_out_va: fx.Int64,
    s8_out_va: fx.Int64,
    ctrl_slot_va: fx.Int64,
    win_idx_i32: fx.Int32,
    col_off_i32: fx.Int32,
    m_partial_rows_i32: fx.Int32,
    t_valid_i32: fx.Int32,
    *,
    cfg: Gemm2Config,
    h_from_lds: bool,
    h_lds_off_i32: fx.Int32,
    hss_lds_off_i32: fx.Int32,
    bd_win_i32: fx.Int32 | int | None = None,
    active_wgs_per_xcd: fx.Int32 | int | None = None,
    h_aux: int = isa.AUX_SC1,
    hrdy_epoch_va: fx.Int64 | int | None = None,
    epoch_i32: fx.Int32 | int | None = None,
    err_va: fx.Int64 | int | None = None,
    use_g2_mgroup_tab: bool = False,
    g2_mgroup_tab_va: fx.Int64 | int = 0,
    total_g2_tiles_va: fx.Int64 | int = 0,
) -> None:
    tid = fx.Int32(gpu.thread_id("x"))
    lds_base_i32 = isa._uni_i32(lds_base_i32)
    wave = isa._uni_i32(tid.shrui(fx.Int32(6)))
    lane = tid & fx.Int32(63)
    lane16 = lane & fx.Int32(15)
    kgrp = lane.shrui(fx.Int32(4))  # 0..3
    half_grp = wave.shrui(fx.Int32(2))  # 0 (waves 0..3) or 1 (waves 4..7)
    w_rel = wave & fx.Int32(3)  # 0..3

    I_loc = cfg.inter_dim_loc
    C1_SUB_BD = 512
    single_sub_c = (cfg.bd_win == 512) and (bd_win_i32 is None)
    bd_rt = fx.Int32(cfg.bd_win) if bd_win_i32 is None else fx.Int32(bd_win_i32)
    n_sub_c_rt = (
        fx.Int32(1)
        if const_expr(single_sub_c)
        else isa._uni_i32(bd_rt.shrui(fx.Int32(9)))
    )
    h_fp8 = cfg.h_dtype == "fp8"
    w_fp8 = cfg.w2_dtype == "fp8"
    h_pack = 1 if h_fp8 else 2
    w_pack = 1 if w_fp8 else 2
    I_h_bytes = I_loc // h_pack
    I_w_bytes = I_loc // w_pack
    sn8_d = ((I_loc // 32) + 7) // 8
    use_32x32 = cfg.mfma_shape == "32x32x64"
    n_kb = (I_loc // 64) if use_32x32 else ((I_loc + 127) // 128)
    has_tail64 = (not use_32x32) and (I_loc % 128 == 64)

    p_aux = isa.AUX_SC1_NT if cfg.p_streaming_nt else isa.AUX_NT
    p_elem_bytes = 1 if cfg.p_dtype == "fp8" else 2
    p_row_bytes_rt = (
        fx.Int32(C1_SUB_BD * p_elem_bytes)
        if const_expr(single_sub_c)
        else (bd_rt * fx.Int32(p_elem_bytes))
    )
    s8_stride_rt = (
        fx.Int32(cl.s8_row_stride(C1_SUB_BD))
        if const_expr(single_sub_c)
        else (
            ((bd_rt // fx.Int32(cl.MX_SCALE_GROUP)) + fx.Int32(15))
            // fx.Int32(16)
            * fx.Int32(16)
        )
    )
    allow_m_split = (cfg.num_experts_loc <= 128) and (not w_fp8) and (I_loc <= 512)

    do_hrdy_c1 = (
        cfg.poll_hrdy_w0
        and (not h_from_lds)
        and (hrdy_epoch_va is not None)
        and (epoch_i32 is not None)
    )
    hrdy_va_c1 = fx.Int64(0) if hrdy_epoch_va is None else fx.Int64(hrdy_epoch_va)
    ep_i32_c1 = fx.Int32(0) if epoch_i32 is None else fx.Int32(epoch_i32)
    err_va_c1 = fx.Int64(0) if err_va is None else fx.Int64(err_va)
    n_st_c1 = max(1, 64 // cfg.block_m_sort)

    # LDS layout (double-buffer relay per half-group when it fits in 160KB to eliminate intra-half wave race)
    relay_pitch = 256 + 16 if cfg.p_dtype == "fp8" else 512 + 16
    relay_slot = 64 * relay_pitch
    double_relay = (cfg.p_dtype == "fp8") or (I_loc <= 384)
    off_relay_0_0 = lds_base_i32
    off_relay_0_1 = (
        off_relay_0_0 + fx.Int32(relay_slot) if double_relay else off_relay_0_0
    )
    off_relay_1_0 = off_relay_0_1 + fx.Int32(relay_slot)
    off_relay_1_1 = (
        off_relay_1_0 + fx.Int32(relay_slot) if double_relay else off_relay_1_0
    )
    off_s8_0 = off_relay_1_1 + fx.Int32(relay_slot)
    off_s8_1 = off_s8_0 + fx.Int32(2048 if cfg.p_dtype == "fp8" else 0)
    off_s8_2 = off_s8_1 + fx.Int32(2048 if cfg.p_dtype == "fp8" else 0)
    off_h_0 = off_s8_2 + fx.Int32(2048 if cfg.p_dtype == "fp8" else 0)
    h_kb_bytes = 64 * (64 // h_pack if use_32x32 else 128 // h_pack)
    h_slot_bytes = n_kb * h_kb_bytes
    off_h_1 = off_h_0 + fx.Int32(h_slot_bytes)
    off_dst_row = off_h_1 + fx.Int32(h_slot_bytes)
    off_claim = off_dst_row + fx.Int32(256)

    # Global SRDs (bounded <= 0x7FFFF000 so DROP_OFF = 0x7FFFFFF0 is hardware-OOB)
    hq_rsrc = isa.buf_rsrc(hq_va, 0x7FFFF000)
    hss_rsrc = isa.buf_rsrc(hss_va, 0x7FFFF000)
    sid_rsrc = isa.buf_rsrc(sorted_ids_va, 0x7FFFF000)
    rw_rsrc = isa.buf_rsrc(sorted_weights_va, 0x7FFFF000)
    use_route_tbl = cfg.compact_partials
    route_rsrc = (
        isa.buf_rsrc(route_dst_row_va, 0x7FFFF000) if use_route_tbl else sid_rsrc
    )
    p_num_rec = fx.Int64(m_partial_rows_i32) * fx.Int64(p_row_bytes_rt)
    p_rsrc = isa.buf_rsrc(p_out_va, p_num_rec)
    s8_num_rec = fx.Int64(m_partial_rows_i32) * fx.Int64(s8_stride_rt)
    s8_rsrc = isa.buf_rsrc(s8_out_va, s8_num_rec) if cfg.p_dtype == "fp8" else p_rsrc

    if const_expr(active_wgs_per_xcd is None):
        grid_x_c1 = fx.Int32(gpu.grid_dim.x)
        eff_total_wgs_c1 = grid_x_c1
        use_static_first_c1 = (grid_x_c1 & fx.Int32(7)) == fx.Int32(0)
        per_xcd_c1 = use_static_first_c1.select(
            grid_x_c1.shrui(fx.Int32(3)), fx.Int32(0)
        )
        xcd = use_static_first_c1.select(
            fx.Int32(gpu.block_id("x")) & fx.Int32(7), isa.hw_xcc_id()
        )
    else:
        eff_total_wgs_c1 = fx.Int32(active_wgs_per_xcd) * fx.Int32(cl.XCD_COUNT)
        use_static_first_c1 = fx.Boolean(True)
        per_xcd_c1 = fx.Int32(active_wgs_per_xcd)
        xcd = fx.Int32(gpu.block_id("x")) & fx.Int32(7)

    # N1 fix: disable static_first on w==0 when poll_hrdy_w0 is active so early WGs steal work
    if const_expr(cfg.poll_hrdy_w0):
        is_w0_c1 = win_idx_i32 == fx.Int32(0)
        use_static_first_c1 = use_static_first_c1 & (~is_w0_c1)
        per_xcd_c1 = use_static_first_c1.select(per_xcd_c1, fx.Int32(0))

    # Work-item count: chunked (e, t_start, t_end) table when use_g2_mgroup_tab=True,
    # otherwise fall back to active experts (with optional M-splitting for small E_loc).
    if const_expr(use_g2_mgroup_tab):
        tot_g2_ptr = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), total_g2_tiles_va
        )
        total_work_c1 = isa._uni_i32(fx.Int32(tot_g2_ptr[fx.Int32(0)]))
    elif const_expr(allow_m_split):
        if num_active_exps_i32 < eff_total_wgs_c1:
            raw_sp_c1 = fx.Int32(
                fx.Uint32(eff_total_wgs_c1) // fx.Uint32(num_active_exps_i32)
            )
            m_splits_c1 = isa._uni_i32(
                (raw_sp_c1 < fx.Int32(8)).select(raw_sp_c1, fx.Int32(8))
            )
        total_work_c1 = isa._uni_i32(num_active_exps_i32 * m_splits_c1)
    else:
        total_work_c1 = num_active_exps_i32

    # Work-claiming loop over active experts (or M-chunks when E_loc <= 128)
    w_id = fx.Int32(-1)
    if use_static_first_c1:
        w_id = _claim_first_active_expert(
            total_work_c1, active_wgs_per_xcd=active_wgs_per_xcd
        )
    else:
        w_id = _claim_next_active_expert(
            ctrl_slot_va,
            cl.CTRL_GEMM2_XCD_CUR_BASE
            + (win_idx_i32 & fx.Int32(cl.CTRL_MAX_WINS - 1)) * 256,
            total_work_c1,
            xcd,
            off_claim,
            wave,
            lane,
        )

    exp_offs_ptr = fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), exp_tile_offs_va
    )
    active_exps_ptr = fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), active_exps_va
    )

    # Precompute invariant LDS addresses (rel_wr_0 / rel_rd_0 only; slot 1 is +relay_slot)
    my_relay_0 = (half_grp == fx.Int32(0)).select(off_relay_0_0, off_relay_1_0)
    # In CShuffle: wave w_rel writes its 4 tiles (64 cols) at w_rel * 64 * p_elem_bytes
    # For each gi in 0..3, tt in 0..3: row = gi*16 + lane16, cols = w_rel*64 + tt*16 + 4*kgrp + [0..3]
    rel_wr_0 = (
        my_relay_0
        + lane16 * fx.Int32(relay_pitch)
        + w_rel * fx.Int32(64 * p_elem_bytes)
        + kgrp * fx.Int32(4 * p_elem_bytes)
    )
    # Merge read: w_rel owns 16 rows [w_rel*16 .. w_rel*16+15], m in 0..3 reads row 4*m + kgrp
    n_vecs_per_row = 1 if cfg.p_dtype == "fp8" else 2
    rel_rd_0 = (
        my_relay_0
        + (w_rel * fx.Int32(16) + kgrp) * fx.Int32(relay_pitch)
        + lane16 * fx.Int32(16 * n_vecs_per_row)
    )
    # DPP row_share lane for dst_row lookup: r=kgrp (0..3), m_lane = min(lane16, 3)
    m_lane = (lane16 < fx.Int32(3)).select(lane16, fx.Int32(3))
    my_dst_row_in_tile = w_rel * fx.Int32(16) + fx.Int32(4) * m_lane + kgrp

    n_t = 4  # 4 x 16-col tiles per wave = 64 cols/wave

    # Note on buf_dma_lds_16b: raw_ptr_buffer_load_async_lds takes wave-uniform lds_ptr + lane*16!
    # Group 0 (4 waves = 256 threads = 4096B/chunk) loads the 64-row H tile into h_lds_slot.
    use_h_swz_c1 = (
        (not h_from_lds)
        and (not h_fp8)
        and (not has_tail64)
        and (not use_32x32)
        and (I_h_bytes % 64 == 0)
    )
    kgrp_h_swz_off = (
        (kgrp ^ ((lane16 & fx.Int32(8)) >> fx.Int32(2))) * fx.Int32(16)
        if use_h_swz_c1
        else kgrp * fx.Int32(16)
    )

    def _load_h_tile_to_lds_and_meta(t_idx: fx.Int32, h_lds_slot: fx.Int32):
        row0 = t_idx * fx.Int32(64)
        total_bytes = 64 * I_h_bytes
        n_chunks = (total_bytes + 4095) // 4096
        tid_g0 = w_rel * fx.Int32(64) + lane
        for ch in range_constexpr(n_chunks):
            wave_byte_off = ch * 4096
            lds_dst_w = h_lds_slot + fx.Int32(wave_byte_off) + w_rel * fx.Int32(1024)
            t_byte = fx.Int32(wave_byte_off) + tid_g0 * fx.Int32(16)
            r_loc = t_byte // fx.Int32(I_h_bytes)
            c_byte = t_byte % fx.Int32(I_h_bytes)
            if const_expr(use_h_swz_c1):
                c_byte = c_byte ^ ((r_loc & fx.Int32(8)) << fx.Int32(2))
            in_bounds = t_byte < fx.Int32(total_bytes)
            g_voff = in_bounds.select(
                (row0 + r_loc) * fx.Int32(I_h_bytes) + c_byte, fx.Int32(cl.DROP_OFF)
            )
            isa.buf_dma_lds_16b(
                lds_dst_w, hq_rsrc, g_voff, 0, uniform_lds=True, aux=h_aux
            )

    # Helper to load hss [2*sn8_d], rw [4], dst_row [1] into Vectors/Int32
    def _load_hss_rw_dst(t_idx: fx.Int32):
        hs_flat = []
        if const_expr(h_from_lds):
            for rg in range_constexpr(2):
                for c in range_constexpr(sn8_d):
                    off = (
                        hss_lds_off_i32
                        + fx.Int32((rg * sn8_d + c) * 256)
                        + lane * fx.Int32(4)
                    )
                    hs_flat.append(_lds_load_i32(off))
        else:
            for rg in range_constexpr(2):
                for c in range_constexpr(sn8_d):
                    soff = (
                        t_idx * fx.Int32(2 * sn8_d) + fx.Int32(rg * sn8_d + c)
                    ) * fx.Int32(256)
                    hs_flat.append(
                        isa.buf_load_i32(hss_rsrc, lane * fx.Int32(4), soff, aux=h_aux)
                    )

        row0 = t_idx * fx.Int32(64)
        rw_flat = []
        for gi in range_constexpr(4):
            rw_flat.append(
                isa.buf_load_i32(
                    rw_rsrc,
                    (row0 + fx.Int32(gi * 16) + lane16) * fx.Int32(4),
                    0,
                    aux=isa.AUX_NONE,
                ).bitcast(fx.Float32)
            )
        dst_r = _resolve_dst_row(
            sid_rsrc,
            route_rsrc,
            use_route_tbl,
            row0 + my_dst_row_in_tile,
            t_valid_i32,
            cfg.topk,
        )
        return (
            fx.Vector.from_elements(hs_flat, fx.Int32),
            fx.Vector.from_elements(rw_flat, fx.Float32),
            dst_r,
        )

    # Helper to load W2[e] and W2s[e] for current half_grp + w_rel into VGPRs (512-col sub-pass)
    def _load_w2_vgpr(e_idx: fx.Int32, sub_c_i32: fx.Int32):
        col_base_i32 = (
            col_off_i32
            if const_expr(single_sub_c)
            else (col_off_i32 + sub_c_i32 * fx.Int32(C1_SUB_BD))
        )
        w2_e_va = (
            w2_va
            + fx.Int64(e_idx) * fx.Int64(cfg.model_dim * I_w_bytes)
            + fx.Int64(col_base_i32) * fx.Int64(I_w_bytes)
        )
        w2s_e_va = (
            w2s_va
            + fx.Int64(e_idx) * fx.Int64((cfg.model_dim // 32) * sn8_d * 256)
            + fx.Int64(col_base_i32.shrui(fx.Int32(5))) * fx.Int64(sn8_d * 256)
        )
        w2_rsrc = isa.buf_rsrc(w2_e_va, C1_SUB_BD * I_w_bytes)
        w2s_rsrc = isa.buf_rsrc(w2s_e_va, (C1_SUB_BD // 32) * sn8_d * 256)

        ws_list = []
        for q in range_constexpr(2):  # 2 x 32-col scale groups per 64-col wave
            q_list = []
            for c in range_constexpr(sn8_d):
                soff = (wave * fx.Int32(2) + fx.Int32(q)) * fx.Int32(
                    sn8_d * 256
                ) + fx.Int32(c * 256)
                q_list.append(
                    isa.buf_load_i32(
                        w2s_rsrc, lane * fx.Int32(4), soff, aux=isa.AUX_NONE
                    )
                )
            ws_list.append(q_list)

        w_list = []
        for kb in range_constexpr(n_kb):
            kb_list = []
            is_tail = has_tail64 and (kb == n_kb - 1)
            for tt in range_constexpr(n_t):
                n_tile_off = (wave * fx.Int32(n_t) + fx.Int32(tt)) * fx.Int32(
                    16 * I_w_bytes
                )
                if const_expr(not w_fp8):
                    k_off = fx.Int32(kb * 1024)
                    if const_expr(is_tail):
                        voff = (lane < fx.Int32(32)).select(
                            n_tile_off + k_off + lane * fx.Int32(16),
                            fx.Int32(cl.DROP_OFF),
                        )
                    else:
                        voff = n_tile_off + k_off + lane * fx.Int32(16)
                    kb_list.append(isa.buf_load_v4i32(w2_rsrc, voff, 0, aux=isa.AUX_NT))
                else:
                    k_off0 = fx.Int32(kb * 2048)
                    v0 = isa.buf_load_v4i32(
                        w2_rsrc,
                        n_tile_off + k_off0 + lane * fx.Int32(16),
                        0,
                        aux=isa.AUX_NT,
                    )
                    if const_expr(is_tail):
                        v1 = fx.full(4, 0, fx.Int32)
                    else:
                        v1 = isa.buf_load_v4i32(
                            w2_rsrc,
                            n_tile_off + k_off0 + fx.Int32(1024) + lane * fx.Int32(16),
                            0,
                            aux=isa.AUX_NT,
                        )
                    kb_list.append(v0.shuffle(v1, list(range(8))))
            w_list.append(kb_list)
        return w_list, ws_list

    # Helper to compute MFMAs for one M-tile from LDS H slot
    def _run_c1_mfma(w_list, ws_list, hs_list, h_lds_slot: fx.Int32):
        y_acc = [
            [fx.full(4, 0.0, fx.Float32) for _ in range_constexpr(n_t)]
            for _ in range_constexpr(4)
        ]
        h_base = h_lds_off_i32 if const_expr(h_from_lds) else h_lds_slot
        h_base_lane = h_base + lane16 * fx.Int32(I_h_bytes) + kgrp_h_swz_off
        gi_batch = 1 if (h_fp8 or (use_w2_prefetch and I_loc > 256)) else 4

        def _load_c1_h_frag(kb_v: int, gi_v: int):
            is_tail_v = has_tail64 and (kb_v == n_kb - 1)
            kb_byte_off_v = kb_v * (64 // h_pack if use_32x32 else 128 // h_pack)
            if const_expr(not h_fp8):
                imm_off = fx.Int32(gi_v * 16 * I_h_bytes + kb_byte_off_v)
                if const_expr(is_tail_v):
                    return (lane < fx.Int32(32)).select(
                        _lds_load_v4i32(h_base_lane + imm_off),
                        fx.full(4, 0, fx.Int32),
                    )
                return _lds_load_v4i32_asm(h_base_lane + imm_off)
            r_h = fx.Int32(gi_v * 16) + lane16
            c_h0 = fx.Int32(kb_byte_off_v) + kgrp * fx.Int32(16)
            v0 = _lds_load_v4i32_asm(h_base + r_h * fx.Int32(I_h_bytes) + c_h0)
            if const_expr(is_tail_v):
                v1 = fx.full(4, 0, fx.Int32)
            else:
                v1 = _lds_load_v4i32_asm(
                    h_base + r_h * fx.Int32(I_h_bytes) + c_h0 + fx.Int32(64)
                )
            return v0.shuffle(v1, list(range(8)))

        if const_expr(gi_batch == 1):
            steps = [(kb_i, gi_i) for kb_i in range(n_kb) for gi_i in range(4)]
            h_cur = _load_c1_h_frag(steps[0][0], steps[0][1])
            for s_i in range_constexpr(len(steps)):
                kb, gi = steps[s_i]
                if const_expr(s_i + 1 < len(steps)):
                    kb_n, gi_n = steps[s_i + 1]
                    is_tail_n = has_tail64 and (kb_n == n_kb - 1)
                    n_lds_n = 2 if (h_fp8 and not is_tail_n) else 1
                    h_nxt = _load_c1_h_frag(kb_n, gi_n)
                    isa.rocdl.sched_barrier(0)
                    isa.wait_lgkmcnt(n_lds_n)
                    isa.rocdl.sched_barrier(0)
                else:
                    isa.rocdl.sched_barrier(0)
                    isa.wait_lgkmcnt(0)
                    isa.rocdl.sched_barrier(0)
                hs_i32 = fx.Int32(hs_list[(gi // 2) * sn8_d + (kb // 2)])
                for tt in range_constexpr(n_t):
                    osa = (kb % 2) * 2 + (tt % 2)
                    osb = (kb % 2) * 2 + (gi % 2)
                    y_acc[gi][tt] = _emit_16x16_step(
                        w_list[kb][tt],
                        h_cur,
                        y_acc[gi][tt],
                        ws_list[tt // 2][kb // 2],
                        hs_i32,
                        w_fp8=w_fp8,
                        h_fp8=h_fp8,
                        opsel_w=osa,
                        opsel_h=osb,
                    )
                if const_expr(s_i + 1 < len(steps)):
                    h_cur = h_nxt
        else:
            for kb in range_constexpr(n_kb):
                for gi_base in range_constexpr(0, 4, gi_batch):
                    h_frags = [
                        _load_c1_h_frag(kb, gi_base + gi_off)
                        for gi_off in range_constexpr(gi_batch)
                    ]
                    isa.rocdl.sched_barrier(0)
                    isa.wait_lgkmcnt(0)
                    isa.rocdl.sched_barrier(0)
                    for gi_off in range_constexpr(gi_batch):
                        gi = gi_base + gi_off
                        hs_i32 = fx.Int32(hs_list[(gi // 2) * sn8_d + (kb // 2)])
                        for tt in range_constexpr(n_t):
                            osa = (kb % 2) * 2 + (tt % 2)
                            osb = (kb % 2) * 2 + (gi % 2)
                            y_acc[gi][tt] = _emit_16x16_step(
                                w_list[kb][tt],
                                h_frags[gi_off],
                                y_acc[gi][tt],
                                ws_list[tt // 2][kb // 2],
                                hs_i32,
                                w_fp8=w_fp8,
                                h_fp8=h_fp8,
                                opsel_w=osa,
                                opsel_h=osb,
                            )
        return y_acc

    # Helper to write C1 epilogue into LDS (scalar rw mul + permlane amax + CShuffle write)
    def _write_c1_lds(y_acc, rw_list, s8_lds_slot: fx.Int32, relay_par: fx.Int32):
        rel_wr_base = (
            rel_wr_0
            + (relay_par == fx.Int32(0)).select(fx.Int32(0), fx.Int32(relay_slot))
            if double_relay
            else rel_wr_0
        )
        # 1. Multiply by routing weight using scalar v_mul_f32 (0 v_pk_*_f32 in MFMA shadow!)
        for gi in range_constexpr(4):
            rw_gi = fx.Float32(rw_list[gi])
            for tt in range_constexpr(n_t):
                elems = [
                    isa.v_mul_f32_scalar(fx.Float32(y_acc[gi][tt][v]), rw_gi)
                    for v in range_constexpr(4)
                ]
                y_acc[gi][tt] = fx.Vector.from_elements(elems, fx.Float32)

        # 2. Quantize & write CShuffle LDS (+ S8 LDS for fp8)
        s8_col2 = w_rel * fx.Int32(2) + half_grp * fx.Int32(8)
        s8_wr_base = s8_lds_slot + lane16 * fx.Int32(32) + s8_col2
        for gi in range_constexpr(4):
            if const_expr(cfg.p_dtype == "fp8"):
                e8_pair = []
                for q in range_constexpr(2):
                    a0 = fmath.absf(fx.Float32(y_acc[gi][2 * q][0])).maximumf(
                        fmath.absf(fx.Float32(y_acc[gi][2 * q][1]))
                    )
                    a1 = fmath.absf(fx.Float32(y_acc[gi][2 * q][2])).maximumf(
                        fmath.absf(fx.Float32(y_acc[gi][2 * q][3]))
                    )
                    a2 = fmath.absf(fx.Float32(y_acc[gi][2 * q + 1][0])).maximumf(
                        fmath.absf(fx.Float32(y_acc[gi][2 * q + 1][1]))
                    )
                    a3 = fmath.absf(fx.Float32(y_acc[gi][2 * q + 1][2])).maximumf(
                        fmath.absf(fx.Float32(y_acc[gi][2 * q + 1][3]))
                    )
                    amax_loc = a0.maximumf(a1).maximumf(a2.maximumf(a3))
                    am_i = amax_loc.bitcast(fx.Int32)
                    p16_a, p16_b = isa.permlane16_swap_b32(am_i, am_i)
                    am16 = (
                        p16_a.bitcast(fx.Float32)
                        .maximumf(p16_b.bitcast(fx.Float32))
                        .bitcast(fx.Int32)
                    )
                    p32_a, p32_b = isa.permlane32_swap_b32(am16, am16)
                    amax32 = p32_a.bitcast(fx.Float32).maximumf(
                        p32_b.bitcast(fx.Float32)
                    )
                    e8, qscale = isa.e8m0_from_amax_fp8(amax32)
                    e8_pair.append(e8)
                    for j in range_constexpr(2):
                        pk4 = isa.pack_fp8x4_f32(
                            [
                                fx.Float32(y_acc[gi][2 * q + j][v])
                                for v in range_constexpr(4)
                            ],
                            qscale,
                        )
                        c_off = (2 * q + j) * 16
                        _lds_store_i32(
                            rel_wr_base + fx.Int32(gi * 16 * relay_pitch + c_off), pk4
                        )
                if kgrp == fx.Int32(0):
                    e8_pk16 = (e8_pair[0] & fx.Int32(0xFF)) | (
                        (e8_pair[1] & fx.Int32(0xFF)) << fx.Int32(8)
                    )
                    _lds_store_i16(
                        s8_wr_base + fx.Int32(gi * 16 * 32), fx.Int16(e8_pk16)
                    )
            else:
                for tt in range_constexpr(n_t):
                    b0 = _f32_to_bf16_bits(fx.Float32(y_acc[gi][tt][0]))
                    b1 = _f32_to_bf16_bits(fx.Float32(y_acc[gi][tt][1]))
                    b2 = _f32_to_bf16_bits(fx.Float32(y_acc[gi][tt][2]))
                    b3 = _f32_to_bf16_bits(fx.Float32(y_acc[gi][tt][3]))
                    w0 = b0 | (b1 << fx.Int32(16))
                    w1 = b2 | (b3 << fx.Int32(16))
                    c_off = tt * 16 * 2
                    _lds_store_i32(
                        rel_wr_base + fx.Int32(gi * 16 * relay_pitch + c_off), w0
                    )
                    _lds_store_i32(
                        rel_wr_base + fx.Int32(gi * 16 * relay_pitch + c_off + 4), w1
                    )
        isa.wait_lgkmcnt(0)

    # Helper to read CShuffle LDS and issue P8/P16 stores via DPP row_share:0..3
    def _issue_c1_p_stores(dst_r: fx.Int32, relay_par: fx.Int32, sub_c_i32: fx.Int32):
        rel_rd_base = (
            rel_rd_0
            + (relay_par == fx.Int32(0)).select(fx.Int32(0), fx.Int32(relay_slot))
            if double_relay
            else rel_rd_0
        )
        base_b = (
            dst_r * p_row_bytes_rt + half_grp * fx.Int32(256 * p_elem_bytes)
            if const_expr(single_sub_c)
            else (
                dst_r * p_row_bytes_rt
                + sub_c_i32 * fx.Int32(C1_SUB_BD * p_elem_bytes)
                + half_grp * fx.Int32(256 * p_elem_bytes)
            )
        )
        pairs = [(m_i, s_i) for m_i in range(4) for s_i in range(n_vecs_per_row)]
        v4_cur = _lds_load_v4i32_asm(
            rel_rd_base + fx.Int32(pairs[0][0] * 4 * relay_pitch + pairs[0][1] * 16)
        )
        for p_i in range_constexpr(len(pairs)):
            m, s_idx = pairs[p_i]
            if const_expr(p_i + 1 < len(pairs)):
                m_n, s_n = pairs[p_i + 1]
                v4_nxt = _lds_load_v4i32_asm(
                    rel_rd_base + fx.Int32(m_n * 4 * relay_pitch + s_n * 16)
                )
                isa.rocdl.sched_barrier(0)
                isa.wait_lgkmcnt(1)
                isa.rocdl.sched_barrier(0)
            else:
                isa.rocdl.sched_barrier(0)
                isa.wait_lgkmcnt(0)
                isa.rocdl.sched_barrier(0)
            r_m = isa.dpp_row_share_b32(dst_r, m)
            b_m = isa.dpp_row_share_b32(base_b, m) + lane16 * fx.Int32(
                16 * n_vecs_per_row
            )
            valid_r = (r_m >= fx.Int32(0)) & (r_m < m_partial_rows_i32)
            voff = valid_r.select(b_m + fx.Int32(s_idx * 16), fx.Int32(cl.DROP_OFF))
            isa.buf_store_v4i32(v4_cur, p_rsrc, voff, 0, aux=p_aux)
            if const_expr(p_i + 1 < len(pairs)):
                v4_cur = v4_nxt

    def _flush_c1_s8(t_flush: fx.Int32, s8_lds_slot: fx.Int32, sub_c_i32: fx.Int32):
        if (
            const_expr(cfg.p_dtype == "fp8")
            and half_grp == fx.Int32(0)
            and lane < fx.Int32(16)
        ):
            row_idx = t_flush * fx.Int32(64) + w_rel * fx.Int32(16) + lane
            s8_dst_r = _resolve_dst_row(
                sid_rsrc, route_rsrc, use_route_tbl, row_idx, t_valid_i32, cfg.topk
            )
            s8_v4 = _lds_load_v4i32_asm(
                s8_lds_slot + (w_rel * fx.Int32(16) + lane) * fx.Int32(32)
            )
            isa.rocdl.sched_barrier(0)
            isa.wait_lgkmcnt(0)
            isa.rocdl.sched_barrier(0)
            s8_valid = (s8_dst_r >= fx.Int32(0)) & (s8_dst_r < m_partial_rows_i32)
            s8_voff = s8_valid.select(
                (
                    s8_dst_r * s8_stride_rt
                    if const_expr(single_sub_c)
                    else (s8_dst_r * s8_stride_rt + sub_c_i32 * fx.Int32(16))
                ),
                fx.Int32(cl.DROP_OFF),
            )
            isa.buf_store_v4i32(s8_v4, s8_rsrc, s8_voff, 0, aux=p_aux)

    use_w2_prefetch = (not w_fp8) and (I_loc <= 384)

    def _decode_c1_work(wid: fx.Int32):
        if const_expr(use_g2_mgroup_tab):
            g2_mg_base = fx.Int64(g2_mgroup_tab_va) + fx.Int64(wid) * fx.Int64(16)
            e_c = isa._uni_i32(isa.agent_ld_u32(g2_mg_base))
            ts = isa._uni_i32(isa.agent_ld_u32(g2_mg_base + fx.Int64(4)))
            te = isa._uni_i32(isa.agent_ld_u32(g2_mg_base + fx.Int64(8)))
            return e_c, ts, te
        if const_expr(allow_m_split):
            a_c = isa._uni_i32(fx.Int32(fx.Uint32(wid) // fx.Uint32(m_splits_c1)))
            sp_c = isa._uni_i32(fx.Int32(fx.Uint32(wid) % fx.Uint32(m_splits_c1)))
            e_c = isa._uni_i32(fx.Int32(active_exps_ptr[a_c]))
            t0_e = isa._uni_i32(fx.Int32(exp_offs_ptr[e_c]))
            t1_e = isa._uni_i32(fx.Int32(exp_offs_ptr[e_c + fx.Int32(1)]))
            ts = t0_e
            te = t1_e
            if m_splits_c1 > fx.Int32(1):
                n_te = t1_e - t0_e
                chunk = (n_te + m_splits_c1 - fx.Int32(1)) // m_splits_c1
                ts_c = t0_e + sp_c * chunk
                ts = (ts_c < t1_e).select(ts_c, t1_e)
                te_c = ts + chunk
                te = (te_c < t1_e).select(te_c, t1_e)
            return e_c, ts, te
        e_c = isa._uni_i32(fx.Int32(active_exps_ptr[wid]))
        t0_e = isa._uni_i32(fx.Int32(exp_offs_ptr[e_c]))
        t1_e = isa._uni_i32(fx.Int32(exp_offs_ptr[e_c + fx.Int32(1)]))
        return e_c, t0_e, t1_e

    def _emit_c1_expert_tail(
        t_start: fx.Int32,
        t_end: fx.Int32,
        s8_idx: fx.Int32,
        dst_prev: fx.Int32,
        relay_par_prev: fx.Int32,
        sub_c_i32: fx.Int32,
        *,
        sync_vmcnt: bool,
    ):
        if half_grp == fx.Int32(0):
            isa.rocdl.s_barrier()
        isa.rocdl.s_barrier()
        # Issue final tile t_end - 1's P8/P16 stores & flush remaining S8 tiles
        _issue_c1_p_stores(dst_prev, relay_par_prev, sub_c_i32)
        if t_end - t_start >= fx.Int32(2):
            s8_m2_fin_idx = (s8_idx + fx.Int32(1)) % fx.Int32(3)
            s8_m2_fin_slot = (s8_m2_fin_idx == fx.Int32(0)).select(
                off_s8_0, (s8_m2_fin_idx == fx.Int32(1)).select(off_s8_1, off_s8_2)
            )
            _flush_c1_s8(t_end - fx.Int32(2), s8_m2_fin_slot, sub_c_i32)
        s8_m1_fin_idx = (s8_idx + fx.Int32(2)) % fx.Int32(3)
        s8_m1_fin_slot = (s8_m1_fin_idx == fx.Int32(0)).select(
            off_s8_0, (s8_m1_fin_idx == fx.Int32(1)).select(off_s8_1, off_s8_2)
        )
        _flush_c1_s8(t_end - fx.Int32(1), s8_m1_fin_slot, sub_c_i32)
        if const_expr(sync_vmcnt):
            isa.wait_vmcnt_barrier(0)

    # Main active-expert loop (with 512-col super-window sub_c loop inside each expert)
    if const_expr(use_w2_prefetch):
        if w_id >= fx.Int32(0):
            if const_expr(use_g2_mgroup_tab):
                e_init = isa._uni_i32(
                    isa.agent_ld_u32(
                        fx.Int64(g2_mgroup_tab_va) + fx.Int64(w_id) * fx.Int64(16)
                    )
                )
            elif const_expr(allow_m_split):
                a_init = isa._uni_i32(
                    fx.Int32(fx.Uint32(w_id) // fx.Uint32(m_splits_c1))
                )
                e_init = isa._uni_i32(fx.Int32(active_exps_ptr[a_init]))
            else:
                e_init = isa._uni_i32(fx.Int32(active_exps_ptr[w_id]))
            w_cur, ws_cur = _load_w2_vgpr(e_init, fx.Int32(0))
            while w_id >= fx.Int32(0):
                e_idx, t_start, t_end = _decode_c1_work(w_id)
                has_tiles = t_start < t_end
                if const_expr(do_hrdy_c1):  # noqa: SIM102
                    if (win_idx_i32 == fx.Int32(0)) & has_tiles:
                        _wait_hrdy_sort_tiles(
                            hrdy_va_c1,
                            t_start * fx.Int32(n_st_c1),
                            n_st_c1,
                            cfg.hrdy_n_slices,
                            ep_i32_c1,
                            err_va_c1,
                            tid,
                            wg_barrier=True,
                        )
                # Hoist H[t_start] DMA + hss/rw/dst for sub_c=0 BEFORE _claim_next_active_expert
                if has_tiles and half_grp == fx.Int32(0):
                    _load_h_tile_to_lds_and_meta(t_start, off_h_0)
                t_start_safe = has_tiles.select(t_start, fx.Int32(0))
                hs_cur, rw_cur, dst_cur = _load_hss_rw_dst(t_start_safe)
                # Claim next work item while all 8 waves are in lockstep (before stagger)
                w_nxt_id = _claim_next_active_expert(
                    ctrl_slot_va,
                    cl.CTRL_GEMM2_XCD_CUR_BASE
                    + (win_idx_i32 & fx.Int32(cl.CTRL_MAX_WINS - 1)) * 256,
                    total_work_c1,
                    xcd,
                    off_claim,
                    wave,
                    lane,
                    static_base_per_xcd=per_xcd_c1,
                )
                e_nxt = fx.Int32(-1)
                if w_nxt_id >= fx.Int32(0):
                    if const_expr(use_g2_mgroup_tab):
                        e_nxt = isa._uni_i32(
                            isa.agent_ld_u32(
                                fx.Int64(g2_mgroup_tab_va)
                                + fx.Int64(w_nxt_id) * fx.Int64(16)
                            )
                        )
                    elif const_expr(allow_m_split):
                        a_nxt = isa._uni_i32(
                            fx.Int32(fx.Uint32(w_nxt_id) // fx.Uint32(m_splits_c1))
                        )
                        e_nxt = isa._uni_i32(fx.Int32(active_exps_ptr[a_nxt]))
                    else:
                        e_nxt = isa._uni_i32(fx.Int32(active_exps_ptr[w_nxt_id]))
                w_nxt, ws_nxt = w_cur, ws_cur

                if has_tiles:
                    sub_c = fx.Int32(0)
                    while sub_c < n_sub_c_rt:
                        if sub_c > fx.Int32(0):
                            if half_grp == fx.Int32(0):
                                _load_h_tile_to_lds_and_meta(t_start, off_h_0)
                            hs_cur, rw_cur, dst_cur = _load_hss_rw_dst(t_start)
                        isa.wait_vmcnt(0)
                        isa.s_barrier()

                        # Group 1 enters 1-step stagger barrier so Group 0 leads by 1 half-step
                        if half_grp == fx.Int32(1):
                            isa.s_barrier()

                        t_m = t_start
                        slot_par = fx.Int32(0)
                        s8_idx = fx.Int32(0)
                        dst_prev = dst_cur
                        while (t_m + fx.Int32(1)) < t_end:
                            h_cur_slot = (slot_par == fx.Int32(0)).select(
                                off_h_0, off_h_1
                            )
                            h_nxt_slot = (slot_par == fx.Int32(0)).select(
                                off_h_1, off_h_0
                            )
                            s8_cur_slot = (s8_idx == fx.Int32(0)).select(
                                off_s8_0,
                                (s8_idx == fx.Int32(1)).select(off_s8_1, off_s8_2),
                            )
                            s8_m2_idx = (s8_idx + fx.Int32(1)) % fx.Int32(3)
                            s8_m2_slot = (s8_m2_idx == fx.Int32(0)).select(
                                off_s8_0,
                                (s8_m2_idx == fx.Int32(1)).select(off_s8_1, off_s8_2),
                            )

                            isa.s_setprio(1)
                            y_acc = _run_c1_mfma(w_cur, ws_cur, hs_cur, h_cur_slot)
                            isa.s_setprio(0)

                            # Stagger barrier: partner half has now finished Epi_write_LDS(t_m - 1)
                            isa.rocdl.s_barrier()

                            # Both halves have finished t_m - 2's S8 writes; flush t_m - 2's S8 before loads
                            if t_m >= t_start + fx.Int32(2):
                                _flush_c1_s8(t_m - fx.Int32(2), s8_m2_slot, sub_c)

                            t_nxt = t_m + fx.Int32(1)
                            # Poll hrdy_epoch on w==0, sub_c==0 ONLY (per-wave, no WG barrier!)
                            if const_expr(do_hrdy_c1):  # noqa: SIM102
                                if (win_idx_i32 == fx.Int32(0)) & (
                                    sub_c == fx.Int32(0)
                                ):
                                    _wait_hrdy_sort_tiles(
                                        hrdy_va_c1,
                                        t_nxt * fx.Int32(n_st_c1),
                                        n_st_c1,
                                        cfg.hrdy_n_slices,
                                        ep_i32_c1,
                                        err_va_c1,
                                        tid,
                                        wg_barrier=False,
                                    )
                            # Loads-before-stores: issue t_nxt loads BEFORE t_m - 1 P8/P16 stores!
                            if half_grp == fx.Int32(0):
                                _load_h_tile_to_lds_and_meta(t_nxt, h_nxt_slot)
                            hs_nxt, rw_nxt, dst_nxt = _load_hss_rw_dst(t_nxt)

                            # Issue t_m - 1 P8/P16 stores (from OFF_RELAY written before the barrier!)
                            if t_m > t_start:
                                _issue_c1_p_stores(
                                    dst_prev, slot_par ^ fx.Int32(1), sub_c
                                )

                            # Write t_m's CShuffle + S8 into LDS (safe after _issue_c1_p_stores read OFF_RELAY)
                            _write_c1_lds(y_acc, rw_cur, s8_cur_slot, slot_par)

                            # Drain t_nxt loads (vmcnt(0) because stores and loads can complete OOO)
                            isa.wait_vmcnt(0)

                            dst_prev = dst_cur
                            hs_cur, rw_cur, dst_cur = hs_nxt, rw_nxt, dst_nxt
                            t_m = t_nxt
                            slot_par = slot_par ^ fx.Int32(1)
                            s8_idx = (s8_idx + fx.Int32(1)) % fx.Int32(3)

                        # Peeled final M-tile (t_m == t_end - 1)
                        h_cur_slot = (slot_par == fx.Int32(0)).select(off_h_0, off_h_1)
                        s8_cur_slot = (s8_idx == fx.Int32(0)).select(
                            off_s8_0,
                            (s8_idx == fx.Int32(1)).select(off_s8_1, off_s8_2),
                        )
                        s8_m2_idx = (s8_idx + fx.Int32(1)) % fx.Int32(3)
                        s8_m2_slot = (s8_m2_idx == fx.Int32(0)).select(
                            off_s8_0,
                            (s8_m2_idx == fx.Int32(1)).select(off_s8_1, off_s8_2),
                        )
                        isa.s_setprio(1)
                        y_acc = _run_c1_mfma(w_cur, ws_cur, hs_cur, h_cur_slot)
                        isa.s_setprio(0)
                        isa.rocdl.s_barrier()
                        if t_m >= t_start + fx.Int32(2):
                            _flush_c1_s8(t_m - fx.Int32(2), s8_m2_slot, sub_c)
                        if t_m > t_start:
                            _issue_c1_p_stores(dst_prev, slot_par ^ fx.Int32(1), sub_c)
                        has_more_sub = (sub_c + fx.Int32(1)) < n_sub_c_rt
                        has_next_w2 = has_more_sub | (w_nxt_id >= fx.Int32(0))
                        if has_next_w2:
                            nxt_w2_e = has_more_sub.select(e_idx, e_nxt)
                            nxt_w2_sub = has_more_sub.select(
                                sub_c + fx.Int32(1), fx.Int32(0)
                            )
                            w_nxt, ws_nxt = _load_w2_vgpr(nxt_w2_e, nxt_w2_sub)
                        _write_c1_lds(y_acc, rw_cur, s8_cur_slot, slot_par)
                        dst_prev = dst_cur
                        slot_par = slot_par ^ fx.Int32(1)
                        s8_idx = (s8_idx + fx.Int32(1)) % fx.Int32(3)

                        _emit_c1_expert_tail(
                            t_start,
                            t_end,
                            s8_idx,
                            dst_prev,
                            slot_par ^ fx.Int32(1),
                            sub_c,
                            sync_vmcnt=False,
                        )
                        w_cur, ws_cur = w_nxt, ws_nxt
                        sub_c = sub_c + fx.Int32(1)
                else:
                    if w_nxt_id >= fx.Int32(0):
                        w_nxt, ws_nxt = _load_w2_vgpr(e_nxt, fx.Int32(0))
                    w_cur, ws_cur = w_nxt, ws_nxt

                w_id = w_nxt_id
            isa.wait_vmcnt(0)
    else:

        def _run_c1_noprefetch_sub(
            e_idx_s: fx.Int32,
            t_start_s: fx.Int32,
            t_end_s: fx.Int32,
            sub_c_s: fx.Int32,
        ):
            w_cur_s, ws_cur_s = _load_w2_vgpr(e_idx_s, sub_c_s)
            if const_expr(do_hrdy_c1):  # noqa: SIM102
                if (win_idx_i32 == fx.Int32(0)) & (sub_c_s == fx.Int32(0)):
                    _wait_hrdy_sort_tiles(
                        hrdy_va_c1,
                        t_start_s * fx.Int32(n_st_c1),
                        n_st_c1,
                        cfg.hrdy_n_slices,
                        ep_i32_c1,
                        err_va_c1,
                        tid,
                        wg_barrier=True,
                    )
            if half_grp == fx.Int32(0):
                _load_h_tile_to_lds_and_meta(t_start_s, off_h_0)
            hs_cur_s, rw_cur_s, dst_cur_s = _load_hss_rw_dst(t_start_s)
            isa.wait_vmcnt(0)
            isa.s_barrier()

            # Group 1 enters 1-step stagger barrier so Group 0 leads by 1 half-step
            if half_grp == fx.Int32(1):
                isa.s_barrier()

            t_m_s = t_start_s
            slot_par_s = fx.Int32(0)
            s8_idx_s = fx.Int32(0)
            dst_prev_s = dst_cur_s
            while t_m_s < t_end_s:
                h_cur_slot = (slot_par_s == fx.Int32(0)).select(off_h_0, off_h_1)
                h_nxt_slot = (slot_par_s == fx.Int32(0)).select(off_h_1, off_h_0)
                s8_cur_slot = (s8_idx_s == fx.Int32(0)).select(
                    off_s8_0,
                    (s8_idx_s == fx.Int32(1)).select(off_s8_1, off_s8_2),
                )
                s8_m2_idx = (s8_idx_s + fx.Int32(1)) % fx.Int32(3)
                s8_m2_slot = (s8_m2_idx == fx.Int32(0)).select(
                    off_s8_0,
                    (s8_m2_idx == fx.Int32(1)).select(off_s8_1, off_s8_2),
                )

                isa.s_setprio(1)
                y_acc_s = _run_c1_mfma(w_cur_s, ws_cur_s, hs_cur_s, h_cur_slot)
                isa.s_setprio(0)

                # Stagger barrier: partner half has now finished Epi_write_LDS(t_m - 1)
                isa.s_barrier()

                # Both halves have finished t_m - 2's S8 writes; flush t_m - 2's S8 before loads
                if t_m_s >= t_start_s + fx.Int32(2):
                    _flush_c1_s8(t_m_s - fx.Int32(2), s8_m2_slot, sub_c_s)

                t_nxt_s = t_m_s + fx.Int32(1)
                has_nxt_s = t_nxt_s < t_end_s
                t_load_s = has_nxt_s.select(t_nxt_s, t_m_s)
                if const_expr(do_hrdy_c1):  # noqa: SIM102
                    if (
                        (win_idx_i32 == fx.Int32(0))
                        & (sub_c_s == fx.Int32(0))
                        & has_nxt_s
                    ):
                        _wait_hrdy_sort_tiles(
                            hrdy_va_c1,
                            t_nxt_s * fx.Int32(n_st_c1),
                            n_st_c1,
                            cfg.hrdy_n_slices,
                            ep_i32_c1,
                            err_va_c1,
                            tid,
                            wg_barrier=False,
                        )
                # Loads-before-stores: issue t_nxt loads BEFORE t_m - 1 P8/P16 stores!
                if has_nxt_s and half_grp == fx.Int32(0):
                    _load_h_tile_to_lds_and_meta(t_nxt_s, h_nxt_slot)
                hs_nxt_s, rw_nxt_s, dst_nxt_s = _load_hss_rw_dst(t_load_s)

                # Issue t_m - 1 P8/P16 stores (from OFF_RELAY written before the barrier!)
                if t_m_s > t_start_s:
                    _issue_c1_p_stores(dst_prev_s, slot_par_s ^ fx.Int32(1), sub_c_s)

                # Write t_m's CShuffle + S8 into LDS (safe after _issue_c1_p_stores read OFF_RELAY)
                _write_c1_lds(y_acc_s, rw_cur_s, s8_cur_slot, slot_par_s)

                # Drain t_nxt loads (vmcnt(0) because loads/stores can complete OOO)
                isa.wait_vmcnt(0)

                dst_prev_s = dst_cur_s
                hs_cur_s, rw_cur_s, dst_cur_s = hs_nxt_s, rw_nxt_s, dst_nxt_s
                t_m_s = t_nxt_s
                slot_par_s = slot_par_s ^ fx.Int32(1)
                s8_idx_s = (s8_idx_s + fx.Int32(1)) % fx.Int32(3)

            _emit_c1_expert_tail(
                t_start_s,
                t_end_s,
                s8_idx_s,
                dst_prev_s,
                slot_par_s ^ fx.Int32(1),
                sub_c_s,
                sync_vmcnt=True,
            )

        while w_id >= fx.Int32(0):
            e_idx, t_start, t_end = _decode_c1_work(w_id)

            if t_start < t_end:
                if const_expr(single_sub_c):
                    _run_c1_noprefetch_sub(e_idx, t_start, t_end, fx.Int32(0))
                else:
                    sub_c = fx.Int32(0)
                    while sub_c < n_sub_c_rt:
                        _run_c1_noprefetch_sub(e_idx, t_start, t_end, sub_c)
                        sub_c = sub_c + fx.Int32(1)

            w_id = _claim_next_active_expert(
                ctrl_slot_va,
                cl.CTRL_GEMM2_XCD_CUR_BASE
                + (win_idx_i32 & fx.Int32(cl.CTRL_MAX_WINS - 1)) * 256,
                total_work_c1,
                xcd,
                off_claim,
                wave,
                lane,
                static_base_per_xcd=per_xcd_c1,
            )


# ---------------------------------------------------------------------------
# Mode C2 & C3: Long-K 4+4 M-Half Ping-Pong (BN_D=256, BK=128) & Fused LDS-H
# ---------------------------------------------------------------------------
@flyc.jit
def _choose_head_tail_split(
    total_tiles_i32: fx.Int32,
    n_subtiles_rt: fx.Int32,
    gx_u: fx.Uint32,
    *,
    allow_full_h: bool = True,
    even_only: bool = False,
) -> tuple[
    fx.Int32,
    fx.Int32,
    fx.Int32,
    fx.Int32,
    fx.Int32,
    fx.Int32,
    fx.Int32,
    fx.Int32,
]:
    # Choose 3-tier cascade (sub_h, ns_h, r_full_h, sub_m, mid_factor, r_full_m, sub_t, tail_factor)
    # minimizing (max_subtiles_per_wg, max_tile_calls_per_wg) with tie-break favoring larger sub_h/sub_m.
    # even_only (wide-N GEMM2): every item covers whole subtile pairs.
    min_sub = 2 if even_only else 1
    best_score = fx.Uint32(0xFFFFFFFF)
    best_h = fx.Int32(min_sub)
    best_ns_h = n_subtiles_rt if min_sub == 1 else n_subtiles_rt.shrui(fx.Int32(1))
    best_r_full_h = fx.Int32(0)
    best_sub_m = fx.Int32(min_sub)
    best_mf = fx.Int32(1)
    best_r_full_m = fx.Int32(0)
    best_sub_t = fx.Int32(min_sub)
    best_tf = fx.Int32(1)

    t_u = fx.Uint32(total_tiles_i32)
    s_u = fx.Uint32(n_subtiles_rt)
    has_full_round_possible = (t_u * s_u) >= gx_u
    half_s = ((n_subtiles_rt & fx.Int32(1)) == fx.Int32(0)).select(
        n_subtiles_rt.shrui(fx.Int32(1)), fx.Int32(0)
    )

    n_h_cands = 5 if allow_full_h else 3
    for cand_idx in range_constexpr(n_h_cands):
        if const_expr(allow_full_h):
            if const_expr(cand_idx == 0):
                h_cand = n_subtiles_rt
            elif const_expr(cand_idx == 1):
                h_cand = half_s
            elif const_expr(cand_idx == 2):
                h_cand = fx.Int32(4)
            elif const_expr(cand_idx == 3):
                h_cand = fx.Int32(2)
            else:
                h_cand = fx.Int32(1)
        else:
            if const_expr(cand_idx == 0):
                h_cand = fx.Int32(4)
            elif const_expr(cand_idx == 1):
                h_cand = fx.Int32(2)
            else:
                h_cand = fx.Int32(1)

        if (
            (h_cand >= fx.Int32(min_sub))
            & (h_cand <= n_subtiles_rt)
            & (((h_cand & fx.Int32(1)) == fx.Int32(0)) | (h_cand == fx.Int32(1)))
        ):
            h_u = fx.Uint32(h_cand)
            if (s_u % h_u) == fx.Uint32(0):
                ns_h_u = s_u // h_u
                tot_h_u = t_u * ns_h_u
                rf_h_u = tot_h_u // gx_u
                if const_expr(allow_full_h) or (
                    (~has_full_round_possible) | (rf_h_u >= fx.Uint32(1))
                ):
                    rem_h_u = tot_h_u - rf_h_u * gx_u
                    if rem_h_u == fx.Uint32(0):
                        sc = (rf_h_u * h_u) * fx.Uint32(256) + rf_h_u
                        if sc < best_score:
                            best_score = sc
                            best_h = h_cand
                            best_ns_h = fx.Int32(ns_h_u)
                            best_r_full_h = fx.Int32(rf_h_u)
                            best_sub_m = h_cand
                            best_mf = fx.Int32(1)
                            best_r_full_m = fx.Int32(0)
                            best_sub_t = h_cand
                            best_tf = fx.Int32(1)
                    else:
                        half_h = ((h_cand & fx.Int32(1)) == fx.Int32(0)).select(
                            h_cand.shrui(fx.Int32(1)), fx.Int32(0)
                        )
                        n_m_cands = 5 if allow_full_h else 1
                        for mc_idx in range_constexpr(n_m_cands):
                            if const_expr(allow_full_h):
                                if const_expr(mc_idx == 0):
                                    sm_cand = h_cand
                                elif const_expr(mc_idx == 1):
                                    sm_cand = half_h
                                elif const_expr(mc_idx == 2):
                                    sm_cand = fx.Int32(4)
                                elif const_expr(mc_idx == 3):
                                    sm_cand = fx.Int32(2)
                                else:
                                    sm_cand = fx.Int32(1)
                            else:
                                sm_cand = h_cand

                            if (sm_cand >= fx.Int32(min_sub)) & (sm_cand <= h_cand):
                                sm_u = fx.Uint32(sm_cand)
                                if (h_u % sm_u) == fx.Uint32(0):
                                    mf_u = h_u // sm_u
                                    mid_tot_u = rem_h_u * mf_u
                                    rf_m_u = mid_tot_u // gx_u
                                    if (sm_cand == h_cand) | (rf_m_u >= fx.Uint32(1)):
                                        rem_m_u = mid_tot_u - rf_m_u * gx_u
                                        if rem_m_u == fx.Uint32(0):
                                            sc = (
                                                (rf_h_u * h_u + rf_m_u * sm_u)
                                                * fx.Uint32(256)
                                                + rf_h_u
                                                + rf_m_u
                                            )
                                            if sc < best_score:
                                                best_score = sc
                                                best_h = h_cand
                                                best_ns_h = fx.Int32(ns_h_u)
                                                best_r_full_h = fx.Int32(rf_h_u)
                                                best_sub_m = sm_cand
                                                best_mf = fx.Int32(mf_u)
                                                best_r_full_m = fx.Int32(rf_m_u)
                                                best_sub_t = sm_cand
                                                best_tf = fx.Int32(1)
                                        else:
                                            for tc_idx in range_constexpr(4):
                                                if const_expr(tc_idx == 0):
                                                    st_cand = sm_cand
                                                elif const_expr(tc_idx == 1):
                                                    st_cand = fx.Int32(4)
                                                elif const_expr(tc_idx == 2):
                                                    st_cand = fx.Int32(2)
                                                else:
                                                    st_cand = fx.Int32(1)
                                                if (st_cand >= fx.Int32(min_sub)) & (
                                                    st_cand <= sm_cand
                                                ):
                                                    st_u = fx.Uint32(st_cand)
                                                    if (sm_u % st_u) == fx.Uint32(0):
                                                        tf_u = sm_u // st_u
                                                        t_work = rem_m_u * tf_u
                                                        t_rnds = (
                                                            t_work + gx_u - fx.Uint32(1)
                                                        ) // gx_u
                                                        t_sc = (
                                                            (
                                                                rf_h_u * h_u
                                                                + rf_m_u * sm_u
                                                                + t_rnds * st_u
                                                            )
                                                            * fx.Uint32(256)
                                                            + rf_h_u
                                                            + rf_m_u
                                                            + t_rnds
                                                        )
                                                        if t_sc < best_score:
                                                            best_score = t_sc
                                                            best_h = h_cand
                                                            best_ns_h = fx.Int32(ns_h_u)
                                                            best_r_full_h = fx.Int32(
                                                                rf_h_u
                                                            )
                                                            best_sub_m = sm_cand
                                                            best_mf = fx.Int32(mf_u)
                                                            best_r_full_m = fx.Int32(
                                                                rf_m_u
                                                            )
                                                            best_sub_t = st_cand
                                                            best_tf = fx.Int32(tf_u)

    return (
        isa._uni_i32(best_h),
        isa._uni_i32(best_ns_h),
        isa._uni_i32(best_r_full_h),
        isa._uni_i32(best_sub_m),
        isa._uni_i32(best_mf),
        isa._uni_i32(best_r_full_m),
        isa._uni_i32(best_sub_t),
        isa._uni_i32(best_tf),
    )


@flyc.jit
def _choose_subtile_split(
    total_tiles_i32: fx.Int32,
    n_subtiles_rt: fx.Int32,
    gx_u: fx.Uint32,
    item_ovh_q12: fx.Int32 | None = None,
    even_only: bool = False,
    ragged4: bool = False,
) -> tuple[fx.Int32, fx.Int32, fx.Int32]:
    # Choose largest sub_step in {n_subtiles_rt, 4, 2, 1} minimizing
    # (sub_step + item_overhead) * ceil(work / grid_x); overhead in 1/4096 subtile.
    def _cost(n_items_u: fx.Uint32, step) -> fx.Uint32:
        rounds = (n_items_u + gx_u - fx.Uint32(1)) // gx_u
        if const_expr(item_ovh_q12 is not None):
            return rounds * (
                fx.Uint32(step) * fx.Uint32(4096) + fx.Uint32(item_ovh_q12)
            )
        if const_expr(isinstance(step, int) and step == 1):
            return rounds
        return rounds * fx.Uint32(step)

    sub_step_l = n_subtiles_rt
    n_splits_l = fx.Int32(1)
    best_cost_l = _cost(fx.Uint32(total_tiles_i32), n_subtiles_rt)
    if (n_subtiles_rt >= fx.Int32(8)) & (
        ((n_subtiles_rt & fx.Int32(3)) == fx.Int32(0))
        | (fx.Boolean(ragged4) & ((n_subtiles_rt & fx.Int32(1)) == fx.Int32(0)))
    ):
        # ragged4: the last split of each tile may hold 2 subtiles (callers clamp ns1).
        ns4 = (n_subtiles_rt + fx.Int32(3)).shrui(fx.Int32(2))
        w4 = fx.Uint32(total_tiles_i32) * fx.Uint32(ns4)
        c4 = _cost(w4, 4)
        if c4 < best_cost_l:
            best_cost_l = c4
            sub_step_l = fx.Int32(4)
            n_splits_l = ns4
    if (n_subtiles_rt >= fx.Int32(4)) & ((n_subtiles_rt & fx.Int32(1)) == fx.Int32(0)):
        ns2 = n_subtiles_rt.shrui(fx.Int32(1))
        w2 = fx.Uint32(total_tiles_i32) * fx.Uint32(ns2)
        c2 = _cost(w2, 2)
        if c2 < best_cost_l:
            best_cost_l = c2
            sub_step_l = fx.Int32(2)
            n_splits_l = ns2
    if const_expr(not even_only) and n_subtiles_rt >= fx.Int32(2):
        ns1 = n_subtiles_rt
        w1 = fx.Uint32(total_tiles_i32) * fx.Uint32(ns1)
        c1 = _cost(w1, 1)
        if c1 < best_cost_l:
            best_cost_l = c1
            sub_step_l = fx.Int32(1)
            n_splits_l = ns1
    total_work_l = isa._uni_i32(total_tiles_i32 * n_splits_l)
    return sub_step_l, n_splits_l, total_work_l


@flyc.jit
def _emit_mode_c2_or_c3(
    lds_base_i32: fx.Int32,
    hq_va: fx.Int64,
    hss_va: fx.Int64,
    w2_va: fx.Int64,
    w2s_va: fx.Int64,
    sorted_ids_va: fx.Int64,
    sorted_weights_va: fx.Int64,
    exp_tile_offs_va: fx.Int64,
    active_exps_va: fx.Int64,
    num_active_exps_i32: fx.Int32,
    route_dst_row_va: fx.Int64,
    p_out_va: fx.Int64,
    s8_out_va: fx.Int64,
    ctrl_slot_va: fx.Int64,
    win_idx_i32: fx.Int32,
    col_off_i32: fx.Int32,
    m_partial_rows_i32: fx.Int32,
    t_valid_i32: fx.Int32,
    *,
    cfg: Gemm2Config,
    h_from_lds: bool,
    h_lds_off_i32: fx.Int32,
    hss_lds_off_i32: fx.Int32,
    s_tile_i32: fx.Int32 | int | None = None,
    expert_id_i32: fx.Int32 | int | None = None,
    use_g2_mgroup_tab: bool = False,
    g2_mgroup_tab_va: fx.Int64 | int = 0,
    total_g2_tiles_va: fx.Int64 | int = 0,
    bd_win_i32: fx.Int32 | int | None = None,
    active_wgs_per_xcd: fx.Int32 | int | None = None,
    h_aux: int = isa.AUX_SC1,
    hrdy_epoch_va: fx.Int64 | int | None = None,
    epoch_i32: fx.Int32 | int | None = None,
    err_va: fx.Int64 | int | None = None,
    direct_comb_me_va: fx.Int64 | int = 0,
    peer_direct_comb_tab_va: fx.Int64 | int = 0,
    direct_comb_slot_bytes: fx.Int64 | int = 0,
    direct_comb_s8_off: fx.Int64 | int = 0,
    direct_comb_orig_row_off: fx.Int64 | int = 0,
    l_rows_i32: fx.Int32 | int = 0,
    t_global_i32: fx.Int32 | None = None,
) -> None:
    tid = fx.Int32(gpu.thread_id("x"))
    lds_base_i32 = isa._uni_i32(lds_base_i32)
    wave = isa._uni_i32(tid.shrui(fx.Int32(6)))
    lane = tid & fx.Int32(63)
    lane16 = lane & fx.Int32(15)
    kgrp = lane.shrui(fx.Int32(4))
    m_half = wave.shrui(fx.Int32(2))  # 0 (waves 0..3) or 1 (waves 4..7)
    w_rel = wave & fx.Int32(3)  # 0..3 -> 64 cols/wave inside BN_D=256

    I_loc = cfg.inter_dim_loc
    BD = cfg.bd_win
    bd_rt = fx.Int32(BD) if bd_win_i32 is None else fx.Int32(bd_win_i32)
    BM_total = cfg.bm_total
    wide_n = cfg.wide_n
    sub_pass = 2 if wide_n else 1
    if const_expr(wide_n):
        BM_half = BM_total
    else:
        BM_half = max(16, BM_total // 2) if BM_total >= 32 else BM_total
    # Data-row offset of wave half 1 (wide-N halves share rows, split N instead).
    half_row_stride = 0 if wide_n else BM_half
    m_chunks = max(1, BM_half // 16)
    BN_D = 256
    n_subtiles_rt = bd_rt // fx.Int32(BN_D)
    n_t = 4  # 4 x 16-col tiles per wave = 64 cols/wave

    h_fp8 = cfg.h_dtype == "fp8"
    w_fp8 = cfg.w2_dtype == "fp8"
    h_pack = 1 if h_fp8 else 2
    w_pack = 1 if w_fp8 else 2
    I_h_bytes = I_loc // h_pack
    I_w_bytes = I_loc // w_pack
    sn8_d = ((I_loc // 32) + 7) // 8

    bk = 64 if cfg.mfma_shape == "32x32x64" else 128
    n_kb = (I_loc // 64) if cfg.mfma_shape == "32x32x64" else ((I_loc + 127) // 128)
    has_tail64 = (cfg.mfma_shape != "32x32x64") and (I_loc % 128 == 64)
    bk_h_bytes = bk // h_pack
    bk_w_bytes = bk // w_pack

    p_aux = isa.AUX_SC1_NT if cfg.p_streaming_nt else isa.AUX_NONE
    s8_aux = isa.AUX_SC1 if cfg.p_streaming_nt else isa.AUX_NONE
    p_elem_bytes = 1 if cfg.p_dtype == "fp8" else 2
    s8_stride_rt = (
        ((bd_rt // fx.Int32(cl.MX_SCALE_GROUP)) + fx.Int32(15))
        // fx.Int32(16)
        * fx.Int32(16)
    )

    # LDS layout (K-loop aliases CShuffle relay when needed to stay <= 156 KiB)
    h_slot_bytes = BM_total * bk_h_bytes
    w_slot_bytes = sub_pass * BN_D * bk_w_bytes
    relay_pitch = 256 + 16 if cfg.p_dtype == "fp8" else 512 + 16
    epi_lds_bytes = sub_pass * BM_total * relay_pitch
    s8_lds_bytes = BM_total * 32 if cfg.p_dtype == "fp8" else 0
    k_stages_c2 = (
        3
        if (
            (not h_from_lds)
            and (3 * (h_slot_bytes + w_slot_bytes) + 256 + s8_lds_bytes <= 159_744)
        )
        else 2
    )
    off_w_0 = lds_base_i32
    off_h_0 = off_w_0 + fx.Int32(k_stages_c2 * w_slot_bytes)

    k_loop_bytes = (
        0 if h_from_lds else k_stages_c2 * h_slot_bytes
    ) + k_stages_c2 * w_slot_bytes
    no_alias_relay_c2 = (
        (not h_from_lds)
        and (k_stages_c2 == 3)
        and (k_loop_bytes + epi_lds_bytes + 256 + s8_lds_bytes <= 159_744)
    )
    off_relay = (
        lds_base_i32 + fx.Int32(k_loop_bytes) if no_alias_relay_c2 else lds_base_i32
    )
    if const_expr(wide_n and not no_alias_relay_c2):
        raise ValueError("wide_n requires a non-aliased GEMM2 relay")

    # Global SRDs (bounded <= 0x7FFFF000 so DROP_OFF = 0x7FFFFFF0 is hardware-OOB)
    hq_rsrc = isa.buf_rsrc(hq_va, 0x7FFFF000)
    hss_rsrc = isa.buf_rsrc(hss_va, 0x7FFFF000)
    use_route_tbl = cfg.compact_partials

    if const_expr(cfg.direct_p2p_combine):
        dc_slot = fx.Int32(epoch_i32) & fx.Int32(1)
        dc_slot_off = fx.Int64(dc_slot) * fx.Int64(direct_comb_slot_bytes)
        if const_expr(not cfg.direct_p2p_no_orig):
            dc_orig_base_va = (
                fx.Int64(direct_comb_me_va)
                + dc_slot_off
                + fx.Int64(direct_comb_orig_row_off)
            )
            dc_orig_rsrc = isa.buf_rsrc(dc_orig_base_va, 0x7FFFF000)
        dc_peer_rsrcs = []
        for p_dc in range_constexpr(cfg.world):
            p_dc_va = (
                isa._uni_i64(
                    isa.agent_ld_u64(
                        fx.Int64(peer_direct_comb_tab_va) + fx.Int64(p_dc * 8)
                    )
                )
                + dc_slot_off
            )
            dc_peer_rsrcs.append(
                isa.buf_rsrc(p_dc_va, fx.Int32(direct_comb_slot_bytes))
            )

    rows_per_wave = max(4, BM_half // 4)
    m_quads_per_wave = min(4, max(1, rows_per_wave // 4))
    m_lane = (lane16 < fx.Int32(m_quads_per_wave - 1)).select(
        lane16, fx.Int32(m_quads_per_wave - 1)
    )

    def _load_w2_to_lds_half(
        w2_rsrc,
        kb_idx: fx.Int32,
        w_slot_off: fx.Int32 | int,
        half_idx: int,
        n_col_abs: fx.Int32,
        lds_wb: fx.Int32,
        ch_only: int | None = None,
    ):
        # Load half of [BN_D=256, bk_w_bytes] from preshuffled W2 into LDS using 4 waves.
        total_bytes = BN_D * bk_w_bytes
        n_chunks = total_bytes // 4096
        # Wide-N: each half loads its own whole subtile into its half of the slot.
        half_chunks = n_chunks if wide_n else n_chunks // 2
        k16_per_kb = bk_w_bytes // 16
        tid_g = w_rel * fx.Int32(64) + lane
        chunk_base = 0 if wide_n else half_idx * half_chunks * 4096
        lds_half_off = half_idx * total_bytes if wide_n else 0
        n_col_byte_off = n_col_abs * fx.Int32(I_w_bytes)

        def _emit_w2_chunk(wave_off_v: fx.Int32, lds_dst_w: fx.Int32):
            t_byte = wave_off_v + tid_g * fx.Int32(16)
            tile_idx = t_byte.shrui(fx.Int32(4))  # 16B unit index
            row16 = tile_idx & fx.Int32(15)
            k16_u = (tile_idx.shrui(fx.Int32(4))) % fx.Int32(k16_per_kb)
            n16_u = tile_idx // fx.Int32(16 * k16_per_kb)
            g_voff_base = (
                n_col_byte_off
                + n16_u * fx.Int32(16 * I_w_bytes)
                + (kb_idx * fx.Int32(k16_per_kb) + k16_u) * fx.Int32(256)
                + row16 * fx.Int32(16)
            )
            if const_expr(has_tail64):
                is_tail_oop = (kb_idx == fx.Int32(n_kb - 1)) & (
                    k16_u >= fx.Int32(k16_per_kb // 2)
                )
                g_voff_seq = is_tail_oop.select(fx.Int32(cl.DROP_OFF), g_voff_base)
            else:
                g_voff_seq = g_voff_base
            isa.buf_dma_lds_16b(
                lds_dst_w,
                w2_rsrc,
                g_voff_seq,
                0,
                uniform_lds=True,
                aux=isa.AUX_NT if const_expr(cfg.w2_nt) else isa.AUX_SC0,
            )

        for ch in range_constexpr(half_chunks):
            if const_expr(ch_only is None or ch == ch_only):
                wave_off = chunk_base + ch * 4096
                _emit_w2_chunk(
                    fx.Int32(wave_off),
                    lds_wb + fx.Int32(w_slot_off) + fx.Int32(lds_half_off + wave_off),
                )

    use_h_swz_c2 = (
        (not h_from_lds) and (not h_fp8) and (not has_tail64) and (bk_h_bytes == 64)
    )
    use_h_swz_fp8_c2 = (
        (not h_from_lds)
        and h_fp8
        and (not has_tail64)
        and (bk_h_bytes == 128)
        and (BM_half % 16 == 0)
    )
    kgrp_h_swz_off_c2 = (
        (kgrp ^ ((lane16 & fx.Int32(8)) >> fx.Int32(2))) * fx.Int32(16)
        if use_h_swz_c2
        else kgrp * fx.Int32(16)
    )
    kgrp_h_swz_fp8_0 = (
        (kgrp ^ ((lane16 >> fx.Int32(1)) & fx.Int32(7))) * fx.Int32(16)
        if use_h_swz_fp8_c2
        else kgrp * fx.Int32(16)
    )
    kgrp_h_swz_fp8_1 = (
        ((kgrp ^ fx.Int32(4)) ^ ((lane16 >> fx.Int32(1)) & fx.Int32(7))) * fx.Int32(16)
        if use_h_swz_fp8_c2
        else kgrp * fx.Int32(16) + fx.Int32(64)
    )

    def _load_h_to_lds_half(
        row0: fx.Int32,
        row_end: fx.Int32,
        kb_idx: fx.Int32,
        h_slot_off: fx.Int32 | int,
        half_idx: int,
        lds_wb: fx.Int32,
        ch_only: int | None = None,
    ):
        # Wide-N: half 0 loads the shared H rows; half 1 issues nothing.
        if const_expr((not h_from_lds) and not (wide_n and half_idx == 1)):
            half_bytes = BM_half * bk_h_bytes
            n_chunks = (half_bytes + 4095) // 4096
            tid_g = w_rel * fx.Int32(64) + lane
            h_half_off = fx.Int32(h_slot_off) + fx.Int32(half_idx * half_bytes)
            row_half_base = row0 + fx.Int32(half_idx * BM_half)

            def _emit_h_chunk(wave_off_v: fx.Int32, lds_dst_w: fx.Int32):
                t_byte = wave_off_v + tid_g * fx.Int32(16)
                r_loc = t_byte // fx.Int32(bk_h_bytes)
                c_loc = t_byte % fx.Int32(bk_h_bytes)
                if const_expr(use_h_swz_c2):
                    c_loc = c_loc ^ ((r_loc & fx.Int32(8)) << fx.Int32(2))
                elif const_expr(use_h_swz_fp8_c2):
                    c_loc = c_loc ^ (
                        ((r_loc >> fx.Int32(1)) & fx.Int32(7)) << fx.Int32(4)
                    )
                r_abs = row_half_base + r_loc
                in_b = (t_byte < fx.Int32(half_bytes)) & (r_abs < row_end)
                g_voff = in_b.select(
                    r_abs * fx.Int32(I_h_bytes) + kb_idx * fx.Int32(bk_h_bytes) + c_loc,
                    fx.Int32(cl.DROP_OFF),
                )
                isa.buf_dma_lds_16b(
                    lds_dst_w,
                    hq_rsrc,
                    g_voff,
                    0,
                    uniform_lds=True,
                    aux=h_aux,
                )

            for ch in range_constexpr(n_chunks):
                if const_expr(ch_only is None or ch == ch_only):
                    wave_off = ch * 4096
                    need_wave_guard = (ch + 1) * 4096 > half_bytes
                    if const_expr(need_wave_guard):
                        if fx.Int32(wave_off) + w_rel * fx.Int32(1024) < fx.Int32(
                            half_bytes
                        ):
                            _emit_h_chunk(
                                fx.Int32(wave_off),
                                lds_wb + h_half_off + fx.Int32(wave_off),
                            )
                    else:
                        _emit_h_chunk(
                            fx.Int32(wave_off),
                            lds_wb + h_half_off + fx.Int32(wave_off),
                        )

    def _load_scales_c2(
        w2s_e_rsrc,
        kb_idx: fx.Int32,
        row0: fx.Int32,
        row_end: fx.Int32,
        half_idx: int,
        n_col_abs: fx.Int32,
    ):
        kb_half = kb_idx.shrui(fx.Int32(1))
        w2s_col_off = (n_col_abs // fx.Int32(32)) * fx.Int32(sn8_d * 256)
        ws_list = []
        for q in range_constexpr(2):
            soff = (
                w2s_col_off
                + (w_rel * fx.Int32(2) + fx.Int32(q)) * fx.Int32(sn8_d * 256)
                + kb_half * fx.Int32(256)
            )
            ws_list.append(
                isa.buf_load_i32(
                    w2s_e_rsrc, lane * fx.Int32(4) + soff, 0, aux=isa.AUX_NONE
                )
            )

        hs_list = []
        row0_s_base = (
            row0 // fx.Int32(32) + fx.Int32(half_idx * (half_row_stride // 32))
        ) * fx.Int32(sn8_d * 256)
        for rg in range_constexpr(max(1, BM_half // 32)):
            if const_expr(h_from_lds):
                rg_abs = fx.Int32(half_idx * (half_row_stride // 32) + rg)
                off = (
                    hss_lds_off_i32
                    + (rg_abs * fx.Int32(sn8_d) + kb_half) * fx.Int32(256)
                    + lane * fx.Int32(4)
                )
                hs_list.append(_lds_load_i32(off))
            else:
                r_hss = row0 + fx.Int32(half_idx * half_row_stride + rg * 32)
                soff = (
                    row0_s_base + fx.Int32(rg * sn8_d * 256) + kb_half * fx.Int32(256)
                )
                hss_voff = (r_hss < row_end).select(
                    lane * fx.Int32(4) + soff, fx.Int32(cl.DROP_OFF)
                )
                hs_list.append(isa.buf_load_i32(hss_rsrc, hss_voff, 0, aux=h_aux))
        return ws_list, hs_list

    def _load_one_scale_c2(
        w2s_e_rsrc,
        kb_idx: fx.Int32,
        row0: fx.Int32,
        row_end: fx.Int32,
        half_idx: int,
        n_col_abs: fx.Int32,
        kind: str,
        idx: int,
    ):
        kb_half = kb_idx.shrui(fx.Int32(1))
        if const_expr(kind == "ws"):
            w2s_col_off = (n_col_abs // fx.Int32(32)) * fx.Int32(sn8_d * 256)
            soff = (
                w2s_col_off
                + (w_rel * fx.Int32(2) + fx.Int32(idx)) * fx.Int32(sn8_d * 256)
                + kb_half * fx.Int32(256)
            )
            return isa.buf_load_i32(
                w2s_e_rsrc, lane * fx.Int32(4) + soff, 0, aux=isa.AUX_NONE
            )
        row0_s_base = (
            row0 // fx.Int32(32) + fx.Int32(half_idx * (half_row_stride // 32))
        ) * fx.Int32(sn8_d * 256)
        r_hss = row0 + fx.Int32(half_idx * half_row_stride + idx * 32)
        soff = row0_s_base + fx.Int32(idx * sn8_d * 256) + kb_half * fx.Int32(256)
        hss_voff = (r_hss < row_end).select(
            lane * fx.Int32(4) + soff, fx.Int32(cl.DROP_OFF)
        )
        return isa.buf_load_i32(hss_rsrc, hss_voff, 0, aux=h_aux)

    def _resolve_dst_row_c2(s_pos: fx.Int32) -> fx.Int32:
        if const_expr(use_route_tbl):
            route_ptr = fx.inttoptr(
                fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
                route_dst_row_va,
            )
            return fx.Int32(route_ptr[s_pos])
        sid_ptr = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), sorted_ids_va
        )
        sid = fx.Int32(sid_ptr[s_pos])
        tok = sid & fx.Int32(0xFFFFFF)
        slot = sid.shrui(fx.Int32(24))
        valid = fx.Uint32(tok) < fx.Uint32(t_valid_i32)
        return valid.select(tok * fx.Int32(cfg.topk) + slot, fx.Int32(-1))

    def _resolve_direct_p2p_dst(s_pos: fx.Int32) -> tuple[fx.Int32, fx.Int32]:
        sid_ptr = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), sorted_ids_va
        )
        sid = fx.Int32(sid_ptr[s_pos])
        u = sid & fx.Int32(0xFFFFFF)
        topk_slot = sid.shrui(fx.Int32(24))
        valid_u = (fx.Uint32(u) < fx.Uint32(t_valid_i32)) & (
            fx.Uint32(topk_slot) < fx.Uint32(cfg.topk)
        )
        owner_raw = fx.Int32(fx.Uint32(u) // fx.Uint32(fx.Int32(l_rows_i32)))
        owner_rank = valid_u.select(owner_raw, fx.Int32(-1))
        if const_expr(cfg.direct_p2p_no_orig):
            orig_row = u - owner_raw * fx.Int32(l_rows_i32)
        else:
            orig_voff = valid_u.select(u * fx.Int32(4), fx.Int32(cl.DROP_OFF))
            orig_row = isa.buf_load_i32(dc_orig_rsrc, orig_voff, 0, aux=isa.AUX_SYS)
        dst_slot_row = valid_u.select(
            orig_row * fx.Int32(cfg.topk) + fx.Int32(topk_slot), fx.Int32(-1)
        )
        return owner_rank, dst_slot_row

    def _process_tile_c2(
        e_idx: fx.Int32,
        row0: fx.Int32,
        row_end: fx.Int32,
        *,
        n_sub_start: fx.Int32 | None = None,
        n_sub_end: fx.Int32 | None = None,
    ):
        if const_expr(  # noqa: SIM102
            cfg.poll_hrdy_w0
            and (not h_from_lds)
            and (hrdy_epoch_va is not None)
            and (epoch_i32 is not None)
        ):
            if win_idx_i32 == fx.Int32(0):
                st_first_c2 = row0 // fx.Int32(cfg.block_m_sort)
                st_end_c2 = (row_end + fx.Int32(cfg.block_m_sort - 1)) // fx.Int32(
                    cfg.block_m_sort
                )
                n_st_c2 = max(1, BM_total // cfg.block_m_sort)
                _wait_hrdy_sort_tiles(
                    fx.Int64(hrdy_epoch_va),
                    st_first_c2,
                    n_st_c2,
                    cfg.hrdy_n_slices,
                    fx.Int32(epoch_i32),
                    fx.Int64(0) if err_va is None else fx.Int64(err_va),
                    tid,
                    st_end=st_end_c2,
                    wg_barrier=True,
                )
        n_sub_s = fx.Int32(0) if n_sub_start is None else fx.Int32(n_sub_start)
        n_sub_e = n_subtiles_rt if n_sub_end is None else fx.Int32(n_sub_end)
        w2_e_rsrc = isa.buf_rsrc(
            w2_va + fx.Int64(e_idx) * fx.Int64(cfg.model_dim * I_w_bytes),
            cfg.model_dim * I_w_bytes,
        )
        w2s_e_rsrc = isa.buf_rsrc(
            w2s_va + fx.Int64(e_idx) * fx.Int64((cfg.model_dim // 32) * sn8_d * 256),
            (cfg.model_dim // 32) * sn8_d * 256,
        )

        gi_batch = (
            1 if (h_fp8 and m_chunks >= 8) else (2 if m_chunks >= 8 else m_chunks)
        )
        half_bytes_c2 = BM_half * bk_h_bytes
        use_3stage_c2_tile = (
            (k_stages_c2 == 3)
            and (not h_from_lds)
            and (n_kb >= 4)
            and (n_kb % 2 == 0)
            and (half_bytes_c2 % 4096 == 0)
        )
        cross_sub_prefetch_c2 = use_3stage_c2_tile and no_alias_relay_c2
        n_hs_c2 = max(1, BM_half // 32)
        rw_rsrc = isa.buf_rsrc(sorted_weights_va, 0x7FFFF000)
        # Relay rows are per wave half; data rows are shared by both halves in wide-N.
        half_row_base = m_half * fx.Int32(BM_half)
        data_row_base = fx.Int32(0) if wide_n else half_row_base
        lds_wb_tile = isa._uni_i32(lds_base_i32 + w_rel * fx.Int32(1024))
        h_arena_off_tile = k_stages_c2 * w_slot_bytes

        # Hoist tile-invariant route_dst_row lookups once per M-tile (deduplicated when P and S8 share the same 16 rows/wave)
        n_row_quads = max(1, rows_per_wave // 16)
        s8_rows_per_wave = max(1, BM_total // 8)
        dedup_dst_r_c2 = (
            (cfg.p_dtype == "fp8")
            and (not cfg.direct_p2p_combine)
            and (n_row_quads == 1)
            and (rows_per_wave == 16)
            and (s8_rows_per_wave == 16)
        )
        dedup_rw_c2 = cross_sub_prefetch_c2 and (m_chunks == 4)
        rw_packed_i32 = fx.Int32(0)
        rw_tile_vals = []
        ws_c0 = fx.Int32(0)
        ws_c1 = fx.Int32(0)
        hs_c0 = fx.Int32(0)
        hs_c1 = fx.Int32(0)
        if const_expr(cross_sub_prefetch_c2 and (not h_fp8)):
            if n_sub_s < n_sub_e:
                n_col_init = col_off_i32 + n_sub_s * fx.Int32(BN_D)
                n_col_init_1 = (
                    n_col_init + fx.Int32(BN_D) if const_expr(wide_n) else n_col_init
                )
                if m_half == fx.Int32(0):
                    _load_w2_to_lds_half(
                        w2_e_rsrc, fx.Int32(0), 0, 0, n_col_init, lds_wb_tile
                    )
                    _load_h_to_lds_half(
                        row0, row_end, fx.Int32(0), h_arena_off_tile, 0, lds_wb_tile
                    )
                    ws_i0, hs_i0 = _load_scales_c2(
                        w2s_e_rsrc, fx.Int32(0), row0, row_end, 0, n_col_init
                    )
                    ws_c0 = ws_i0[0]
                    ws_c1 = ws_i0[1]
                    hs_c0 = hs_i0[0]
                    if const_expr(n_hs_c2 > 1):
                        hs_c1 = hs_i0[1]
                else:
                    _load_w2_to_lds_half(
                        w2_e_rsrc, fx.Int32(0), 0, 1, n_col_init_1, lds_wb_tile
                    )
                    _load_h_to_lds_half(
                        row0, row_end, fx.Int32(0), h_arena_off_tile, 1, lds_wb_tile
                    )
                    ws_i0, hs_i0 = _load_scales_c2(
                        w2s_e_rsrc, fx.Int32(0), row0, row_end, 1, n_col_init_1
                    )
                    ws_c0 = ws_i0[0]
                    ws_c1 = ws_i0[1]
                    hs_c0 = hs_i0[0]
                    if const_expr(n_hs_c2 > 1):
                        hs_c1 = hs_i0[1]

        p_dst_r_tile = []
        p_owner_r_tile = []
        if const_expr(not dedup_dst_r_c2):
            for rq in range_constexpr(n_row_quads):
                row_in_half_t = (
                    w_rel * fx.Int32(rows_per_wave)
                    + fx.Int32(rq * 16)
                    + fx.Int32(4) * m_lane
                    + kgrp
                )
                r_abs_c_t = row0 + data_row_base + row_in_half_t
                if const_expr(cfg.direct_p2p_combine):
                    own_r_t = fx.Int32(-1)
                    dst_r_t = fx.Int32(-1)
                    if r_abs_c_t < row_end:
                        own_r_t, dst_r_t = _resolve_direct_p2p_dst(r_abs_c_t)
                    p_owner_r_tile.append(own_r_t)
                    p_dst_r_tile.append(dst_r_t)
                else:
                    dst_r_t = fx.Int32(-1)
                    if r_abs_c_t < row_end:
                        dst_r_t = _resolve_dst_row_c2(r_abs_c_t)
                    p_dst_r_tile.append(dst_r_t)

        s8_owner_r_tile = fx.Int32(-1)
        s8_dst_r_tile = fx.Int32(-1)
        if const_expr(cfg.p_dtype == "fp8"):
            if wave * fx.Int32(s8_rows_per_wave) + lane < fx.Int32(
                BM_total
            ) and lane < fx.Int32(s8_rows_per_wave):
                r_s8_t = wave * fx.Int32(s8_rows_per_wave) + lane
                r_s8_abs_t = row0 + r_s8_t
                if r_s8_abs_t < row_end:
                    if const_expr(cfg.direct_p2p_combine):
                        s8_owner_r_tile, s8_dst_r_tile = _resolve_direct_p2p_dst(
                            r_s8_abs_t
                        )
                    else:
                        s8_dst_r_tile = _resolve_dst_row_c2(r_s8_abs_t)

        # Hoist tile-invariant rw_vals + initial n_sub_rt=0 slot 0 DMA/scales before N-subtile loop
        if const_expr(cross_sub_prefetch_c2):
            if const_expr(dedup_rw_c2):
                r_rw_all = row0 + data_row_base + lane
                rw_voff_all = (r_rw_all < row_end).select(
                    r_rw_all * fx.Int32(4), fx.Int32(cl.DROP_OFF)
                )
                rw_packed_i32 = isa.buf_load_i32(
                    rw_rsrc, rw_voff_all, 0, aux=isa.AUX_NONE
                )
            else:
                for gi_rw in range_constexpr(m_chunks):
                    r_rw = row0 + data_row_base + fx.Int32(gi_rw * 16) + lane16
                    rw_voff = (r_rw < row_end).select(
                        r_rw * fx.Int32(4), fx.Int32(cl.DROP_OFF)
                    )
                    rw_tile_vals.append(
                        isa.buf_load_i32(rw_rsrc, rw_voff, 0, aux=isa.AUX_NONE).bitcast(
                            fx.Float32
                        )
                    )
            if const_expr(h_fp8):
                if n_sub_s < n_sub_e:
                    n_col_init = col_off_i32 + n_sub_s * fx.Int32(BN_D)
                    if m_half == fx.Int32(0):
                        _load_w2_to_lds_half(
                            w2_e_rsrc, fx.Int32(0), 0, 0, n_col_init, lds_wb_tile
                        )
                        _load_h_to_lds_half(
                            row0, row_end, fx.Int32(0), h_arena_off_tile, 0, lds_wb_tile
                        )
                        ws_i0, hs_i0 = _load_scales_c2(
                            w2s_e_rsrc, fx.Int32(0), row0, row_end, 0, n_col_init
                        )
                        ws_c0 = ws_i0[0]
                        ws_c1 = ws_i0[1]
                        hs_c0 = hs_i0[0]
                        if const_expr(n_hs_c2 > 1):
                            hs_c1 = hs_i0[1]
                    else:
                        _load_w2_to_lds_half(
                            w2_e_rsrc, fx.Int32(0), 0, 1, n_col_init, lds_wb_tile
                        )
                        _load_h_to_lds_half(
                            row0, row_end, fx.Int32(0), h_arena_off_tile, 1, lds_wb_tile
                        )
                        ws_i0, hs_i0 = _load_scales_c2(
                            w2s_e_rsrc, fx.Int32(0), row0, row_end, 1, n_col_init
                        )
                        ws_c0 = ws_i0[0]
                        ws_c1 = ws_i0[1]
                        hs_c0 = hs_i0[0]
                        if const_expr(n_hs_c2 > 1):
                            hs_c1 = hs_i0[1]

        n_sub_rt = n_sub_s
        while n_sub_rt < n_sub_e:
            n_col_abs = col_off_i32 + n_sub_rt * fx.Int32(BN_D)
            y_rmem = [
                fx.make_rmem_tensor(4, fx.Float32)
                for _ in range_constexpr(m_chunks * n_t)
            ]
            for idx_y in range_constexpr(m_chunks * n_t):
                y_rmem[idx_y].store(fx.full(4, 0.0, fx.Float32))

            def _emit_kb_loop_for_half(
                half_idx: int,
                n_col_h: fx.Int32 = n_col_abs,
                y_h=y_rmem,
                ws0_in: fx.Int32 = ws_c0,
                ws1_in: fx.Int32 = ws_c1,
                hs0_in: fx.Int32 = hs_c0,
                hs1_in: fx.Int32 = hs_c1,
            ):
                lds_wb_h = isa._uni_i32(lds_base_i32 + w_rel * fx.Int32(1024))
                use_3stage_c2 = use_3stage_c2_tile
                h_arena_off = k_stages_c2 * w_slot_bytes

                def _run_c2_mfma_half(
                    kb_val: fx.Int32,
                    kb_par_c: int,
                    is_tail_c: bool,
                    slot_c: fx.Int32 | int,
                    ws_in,
                    hs_in,
                    *,
                    dma_kb: fx.Int32 | None = None,
                    dma_slot: fx.Int32 | int | None = None,
                    scale_kb: fx.Int32 | None = None,
                    use_prio: bool = True,
                    dma_after: bool = False,
                ):
                    w_cur_off = fx.Int32(slot_c) * fx.Int32(w_slot_bytes)
                    h_cur_off = fx.Int32(h_arena_off) + fx.Int32(slot_c) * fx.Int32(
                        h_slot_bytes
                    )
                    ws_out = None
                    hs_out = None
                    w_base_lane = (
                        lds_base_i32
                        + w_rel * fx.Int32(n_t * 16 * bk_w_bytes)
                        + w_cur_off
                        + lane * fx.Int32(16)
                    )
                    if const_expr(wide_n):
                        w_base_lane = w_base_lane + fx.Int32(
                            half_idx * BN_D * bk_w_bytes
                        )
                    h_base_lane_c2 = (
                        lds_base_i32
                        + (fx.Int32(half_idx * half_row_stride) + lane16)
                        * fx.Int32(bk_h_bytes)
                        + h_cur_off
                        + kgrp_h_swz_off_c2
                    )
                    if const_expr(use_h_swz_fp8_c2):
                        h_row_base_fp8 = (
                            lds_base_i32
                            + (fx.Int32(half_idx * half_row_stride) + lane16)
                            * fx.Int32(bk_h_bytes)
                            + h_cur_off
                        )
                        h_base_lane_fp8_0 = h_row_base_fp8 + kgrp_h_swz_fp8_0
                        h_base_lane_fp8_1 = h_row_base_fp8 + kgrp_h_swz_fp8_1

                    def _load_w_q(q_t_val: int):
                        w_q = []
                        for j_t in range_constexpr(2):
                            tt = q_t_val * 2 + j_t
                            tt_imm = fx.Int32(tt * 16 * bk_w_bytes)
                            if const_expr(not w_fp8):
                                w_v4 = (
                                    (lane < fx.Int32(32)).select(
                                        _lds_load_v4i32(w_base_lane + tt_imm),
                                        fx.full(4, 0, fx.Int32),
                                    )
                                    if is_tail_c
                                    else _lds_load_v4i32_asm(w_base_lane + tt_imm)
                                )
                                w_q.append(w_v4)
                            else:
                                v0 = _lds_load_v4i32_asm(w_base_lane + tt_imm)
                                v1 = (
                                    fx.full(4, 0, fx.Int32)
                                    if is_tail_c
                                    else _lds_load_v4i32_asm(
                                        w_base_lane + tt_imm + fx.Int32(1024)
                                    )
                                )
                                w_q.append(v0.shuffle(v1, list(range(8))))
                        return w_q

                    def _load_h_batch(gi_start: int, count: int):
                        h_b = []
                        for gi_off in range_constexpr(count):
                            gi = gi_start + gi_off
                            if const_expr((not h_from_lds) and (not h_fp8)):
                                gi_imm = fx.Int32(gi * 16 * bk_h_bytes)
                                h_frag = (
                                    (lane < fx.Int32(32)).select(
                                        _lds_load_v4i32(h_base_lane_c2 + gi_imm),
                                        fx.full(4, 0, fx.Int32),
                                    )
                                    if is_tail_c
                                    else _lds_load_v4i32_asm(h_base_lane_c2 + gi_imm)
                                )
                            elif const_expr(use_h_swz_fp8_c2 and (not is_tail_c)):
                                gi_imm = fx.Int32(gi * 16 * bk_h_bytes)
                                hv0 = _lds_load_v4i32_asm(h_base_lane_fp8_0 + gi_imm)
                                hv1 = _lds_load_v4i32_asm(h_base_lane_fp8_1 + gi_imm)
                                h_frag = hv0.shuffle(hv1, list(range(8)))
                            elif const_expr((not h_from_lds) and h_fp8):
                                gi_imm = fx.Int32(gi * 16 * bk_h_bytes)
                                hv0 = _lds_load_v4i32_asm(h_base_lane_c2 + gi_imm)
                                hv1 = (
                                    fx.full(4, 0, fx.Int32)
                                    if is_tail_c
                                    else _lds_load_v4i32_asm(
                                        h_base_lane_c2 + gi_imm + fx.Int32(64)
                                    )
                                )
                                h_frag = hv0.shuffle(hv1, list(range(8)))
                            else:
                                h_row = (
                                    fx.Int32(half_idx * half_row_stride + gi * 16)
                                    + lane16
                                )
                                h_base_gi = (
                                    h_lds_off_i32
                                    + h_row * fx.Int32(I_h_bytes)
                                    + kb_val * fx.Int32(bk_h_bytes)
                                )
                                if const_expr(not h_fp8):
                                    h_frag = (
                                        (lane < fx.Int32(32)).select(
                                            _lds_load_v4i32(
                                                h_base_gi + kgrp_h_swz_off_c2
                                            ),
                                            fx.full(4, 0, fx.Int32),
                                        )
                                        if is_tail_c
                                        else _lds_load_v4i32(
                                            h_base_gi + kgrp_h_swz_off_c2
                                        )
                                    )
                                else:
                                    hv0 = _lds_load_v4i32(
                                        h_base_gi + kgrp * fx.Int32(16)
                                    )
                                    hv1 = (
                                        fx.full(4, 0, fx.Int32)
                                        if is_tail_c
                                        else _lds_load_v4i32(
                                            h_base_gi
                                            + kgrp * fx.Int32(16)
                                            + fx.Int32(64)
                                        )
                                    )
                                    h_frag = hv0.shuffle(hv1, list(range(8)))
                            h_b.append(h_frag)
                        return h_b

                    if const_expr(gi_batch == m_chunks):
                        pace_vmem = (
                            (((not h_fp8) and (not w_fp8)) or (h_fp8 and w_fp8))
                            and (not is_tail_c)
                            and (not h_from_lds)
                            and (not dma_after)
                            and m_chunks >= 2
                        )
                        n_w2_ch = (BN_D * bk_w_bytes) // (4096 if wide_n else 8192)
                        n_h_ch = (
                            0
                            if (wide_n and half_idx == 1)
                            else (BM_half * bk_h_bytes + 4095) // 4096
                        )
                        dma_items = (
                            [("w2", ch) for ch in range(n_w2_ch)]
                            + [("h", ch) for ch in range(n_h_ch)]
                            if (pace_vmem and dma_kb is not None)
                            else []
                        )
                        scale_items = (
                            [("ws", 0), ("ws", 1)]
                            + [("hs", rg) for rg in range(max(1, BM_half // 32))]
                            if (pace_vmem and scale_kb is not None)
                            else []
                        )
                        if const_expr(pace_vmem and scale_kb is not None):
                            ws_out = []
                            hs_out = []

                        def _emit_one_dma(kind: str, ch: int):
                            w_off_d = fx.Int32(dma_slot) * fx.Int32(w_slot_bytes)
                            h_off_d = fx.Int32(h_arena_off) + fx.Int32(
                                dma_slot
                            ) * fx.Int32(h_slot_bytes)
                            if const_expr(kind == "w2"):
                                _load_w2_to_lds_half(
                                    w2_e_rsrc,
                                    dma_kb,
                                    w_off_d,
                                    half_idx,
                                    n_col_h,
                                    lds_wb_h,
                                    ch_only=ch,
                                )
                            else:
                                _load_h_to_lds_half(
                                    row0,
                                    row_end,
                                    dma_kb,
                                    h_off_d,
                                    half_idx,
                                    lds_wb_h,
                                    ch_only=ch,
                                )

                        if const_expr((not is_tail_c) and m_chunks >= 2):
                            n_ds_h = 2 if h_fp8 else 1
                            n_ds_w = 4 if w_fp8 else 2
                            lgkm_mask = 0x2 | 0x4
                            h_loc = [None] * m_chunks
                            if const_expr((not h_fp8) or pace_vmem):
                                isa.rocdl.sched_barrier(0)
                            if const_expr(dma_after and use_prio):
                                isa.s_setprio(1)
                                isa.rocdl.sched_barrier(0)
                            h_loc[0] = _load_h_batch(0, 1)[0]
                            w_q0 = _load_w_q(0)
                            if const_expr((not dma_after) and (not pace_vmem)):
                                if const_expr(dma_kb is not None):
                                    if const_expr(h_fp8):
                                        _issue_w2_dma(dma_kb, dma_slot)
                                    else:
                                        _issue_slot_dma(dma_kb, dma_slot)
                                if const_expr((not h_fp8) and (scale_kb is not None)):
                                    ws_out, hs_out = _load_scales_c2(
                                        w2s_e_rsrc,
                                        scale_kb,
                                        row0,
                                        row_end,
                                        half_idx,
                                        n_col_h,
                                    )
                            if const_expr((not dma_after) and use_prio):
                                isa.s_setprio(1)
                                isa.rocdl.sched_barrier(0)
                            h_loc[1] = _load_h_batch(1, 1)[0]
                            isa.rocdl.sched_barrier(lgkm_mask)
                            isa.wait_lgkmcnt(n_ds_h)
                            isa.rocdl.sched_barrier(lgkm_mask)
                            for gi in range_constexpr(m_chunks):
                                if const_expr(gi + 2 < m_chunks):
                                    h_loc[gi + 2] = _load_h_batch(gi + 2, 1)[0]
                                elif const_expr(gi + 2 == m_chunks):
                                    w_q1 = _load_w_q(1)
                                has_dma_gi = gi < len(dma_items)
                                if const_expr(has_dma_gi):
                                    _emit_one_dma(dma_items[gi][0], dma_items[gi][1])
                                hs_i32 = hs_in[gi // 2] if BM_half >= 32 else hs_in[0]
                                opsel_h_val = (
                                    kb_par_c * 2 + (gi % 2)
                                    if BM_half >= 32
                                    else kb_par_c * 2 + half_idx
                                )
                                for j_t in range_constexpr(2):
                                    idx_y = gi * n_t + j_t
                                    y_h[idx_y].store(
                                        _emit_16x16_step(
                                            w_q0[j_t],
                                            h_loc[gi],
                                            y_h[idx_y].load(),
                                            ws_in[0],
                                            hs_i32,
                                            w_fp8=w_fp8,
                                            h_fp8=h_fp8,
                                            opsel_w=kb_par_c * 2 + (j_t % 2),
                                            opsel_h=opsel_h_val,
                                        )
                                    )
                                if const_expr(gi + 2 < m_chunks):
                                    isa.rocdl.sched_mfma(1)
                                    isa.rocdl.sched_dsrd(n_ds_h)
                                    if const_expr(has_dma_gi):
                                        isa.rocdl.sched_vmem(1)
                                    isa.rocdl.sched_mfma(1)
                                    isa.rocdl.sched_barrier(lgkm_mask)
                                    isa.wait_lgkmcnt(n_ds_h)
                                    isa.rocdl.sched_barrier(lgkm_mask)
                                elif const_expr(gi + 2 == m_chunks):
                                    isa.rocdl.sched_mfma(1)
                                    isa.rocdl.sched_dsrd(n_ds_w)
                                    if const_expr(has_dma_gi):
                                        isa.rocdl.sched_vmem(1)
                                    isa.rocdl.sched_mfma(1)
                                    isa.rocdl.sched_barrier(lgkm_mask)
                                    isa.wait_lgkmcnt(n_ds_w)
                                    isa.rocdl.sched_barrier(lgkm_mask)
                                else:
                                    if const_expr(has_dma_gi):
                                        isa.rocdl.sched_mfma(1)
                                        isa.rocdl.sched_vmem(1)
                                        isa.rocdl.sched_mfma(1)
                                    isa.rocdl.sched_barrier(lgkm_mask)
                                    isa.wait_lgkmcnt(0)
                                    isa.rocdl.sched_barrier(lgkm_mask)
                                if const_expr(
                                    h_fp8
                                    and (not pace_vmem)
                                    and (not dma_after)
                                    and (dma_kb is not None)
                                    and (gi == (m_chunks // 2 - 1))
                                ):
                                    _issue_h_dma(dma_kb, dma_slot)
                            if const_expr(
                                h_fp8
                                and (not pace_vmem)
                                and (not dma_after)
                                and (scale_kb is not None)
                            ):
                                ws_out, hs_out = _load_scales_c2(
                                    w2s_e_rsrc,
                                    scale_kb,
                                    row0,
                                    row_end,
                                    half_idx,
                                    n_col_h,
                                )
                        else:
                            if const_expr(use_prio):
                                isa.s_setprio(1)
                            # Load all H chunks + q_t=0 W2 once, then pipeline q_t=1 W2 under q_t=0 MFMAs
                            isa.rocdl.sched_barrier(0)
                            h_loc = _load_h_batch(0, m_chunks)
                            w_q0 = _load_w_q(0)
                            isa.rocdl.sched_barrier(0)
                            isa.wait_lgkmcnt(0)
                            isa.rocdl.sched_barrier(0)
                            w_q1 = _load_w_q(1)
                            for gi in range_constexpr(m_chunks):
                                has_dma_gi = gi < len(dma_items)
                                if const_expr(has_dma_gi):
                                    _emit_one_dma(dma_items[gi][0], dma_items[gi][1])
                                hs_i32 = hs_in[gi // 2] if BM_half >= 32 else hs_in[0]
                                opsel_h_val = (
                                    kb_par_c * 2 + (gi % 2)
                                    if BM_half >= 32
                                    else kb_par_c * 2 + half_idx
                                )
                                for j_t in range_constexpr(2):
                                    idx_y = gi * n_t + j_t
                                    y_h[idx_y].store(
                                        _emit_16x16_step(
                                            w_q0[j_t],
                                            h_loc[gi],
                                            y_h[idx_y].load(),
                                            ws_in[0],
                                            hs_i32,
                                            w_fp8=w_fp8,
                                            h_fp8=h_fp8,
                                            opsel_w=kb_par_c * 2 + (j_t % 2),
                                            opsel_h=opsel_h_val,
                                        )
                                    )
                                if const_expr(has_dma_gi):
                                    isa.rocdl.sched_mfma(1)
                                    isa.rocdl.sched_vmem(1)
                                    isa.rocdl.sched_mfma(1)
                                    isa.rocdl.sched_barrier(0)
                            isa.rocdl.sched_barrier(0)
                            isa.wait_lgkmcnt(0)
                            isa.rocdl.sched_barrier(0)
                        rem_dma_items = dma_items[m_chunks:]
                        for gi in range_constexpr(m_chunks):
                            has_d_gi = gi < len(rem_dma_items)
                            if const_expr(has_d_gi):
                                _emit_one_dma(
                                    rem_dma_items[gi][0], rem_dma_items[gi][1]
                                )
                            has_s_gi = gi < len(scale_items)
                            if const_expr(has_s_gi):
                                s_val = _load_one_scale_c2(
                                    w2s_e_rsrc,
                                    scale_kb,
                                    row0,
                                    row_end,
                                    half_idx,
                                    n_col_h,
                                    scale_items[gi][0],
                                    scale_items[gi][1],
                                )
                                if const_expr(scale_items[gi][0] == "ws"):
                                    ws_out.append(s_val)
                                else:
                                    hs_out.append(s_val)
                            hs_i32 = hs_in[gi // 2] if BM_half >= 32 else hs_in[0]
                            opsel_h_val = (
                                kb_par_c * 2 + (gi % 2)
                                if BM_half >= 32
                                else kb_par_c * 2 + half_idx
                            )
                            for j_t in range_constexpr(2):
                                tt = 2 + j_t
                                idx_y = gi * n_t + tt
                                y_h[idx_y].store(
                                    _emit_16x16_step(
                                        w_q1[j_t],
                                        h_loc[gi],
                                        y_h[idx_y].load(),
                                        ws_in[1],
                                        hs_i32,
                                        w_fp8=w_fp8,
                                        h_fp8=h_fp8,
                                        opsel_w=kb_par_c * 2 + (tt % 2),
                                        opsel_h=opsel_h_val,
                                    )
                                )
                            if const_expr(has_s_gi or has_d_gi):
                                isa.rocdl.sched_mfma(1)
                                isa.rocdl.sched_vmem(
                                    (1 if has_s_gi else 0) + (1 if has_d_gi else 0)
                                )
                                isa.rocdl.sched_mfma(1)
                                isa.rocdl.sched_barrier(0)
                        if const_expr(len(rem_dma_items) > m_chunks):
                            for d_rem in range_constexpr(m_chunks, len(rem_dma_items)):
                                _emit_one_dma(
                                    rem_dma_items[d_rem][0], rem_dma_items[d_rem][1]
                                )
                        if const_expr(len(scale_items) > m_chunks):
                            for s_rem in range_constexpr(m_chunks, len(scale_items)):
                                s_val = _load_one_scale_c2(
                                    w2s_e_rsrc,
                                    scale_kb,
                                    row0,
                                    row_end,
                                    half_idx,
                                    n_col_h,
                                    scale_items[s_rem][0],
                                    scale_items[s_rem][1],
                                )
                                if const_expr(scale_items[s_rem][0] == "ws"):
                                    ws_out.append(s_val)
                                else:
                                    hs_out.append(s_val)
                        if const_expr((not h_fp8) or pace_vmem):
                            isa.rocdl.sched_barrier(0)
                        if const_expr(use_prio):
                            if const_expr(h_fp8 and (not pace_vmem)):
                                isa.rocdl.sched_barrier(0)
                            isa.s_setprio(0)
                        if const_expr(
                            dma_after
                            and (not h_fp8)
                            and (not w_fp8)
                            and (not is_tail_c)
                            and m_chunks >= 2
                        ):
                            if const_expr(dma_kb is not None):
                                _issue_slot_dma(dma_kb, dma_slot)
                            if const_expr(scale_kb is not None):
                                ws_out, hs_out = _load_scales_c2(
                                    w2s_e_rsrc,
                                    scale_kb,
                                    row0,
                                    row_end,
                                    half_idx,
                                    n_col_h,
                                )
                    else:
                        if const_expr(use_prio):
                            isa.s_setprio(1)
                        for q_t in range_constexpr(2):
                            w_loc = _load_w_q(q_t)
                            gi_bases = list(range(0, m_chunks, gi_batch))
                            h_cur = _load_h_batch(gi_bases[0], gi_batch)
                            n_lds_h = gi_batch * (2 if (h_fp8 and not is_tail_c) else 1)
                            for b_i in range_constexpr(len(gi_bases)):
                                gi_base = gi_bases[b_i]
                                if const_expr(b_i + 1 < len(gi_bases)):
                                    h_nxt = _load_h_batch(gi_bases[b_i + 1], gi_batch)
                                    isa.wait_lgkmcnt(n_lds_h)
                                else:
                                    isa.wait_lgkmcnt(0)
                                for gi_off in range_constexpr(gi_batch):
                                    gi = gi_base + gi_off
                                    hs_i32 = (
                                        hs_in[gi // 2] if BM_half >= 32 else hs_in[0]
                                    )
                                    for j_t in range_constexpr(2):
                                        tt = q_t * 2 + j_t
                                        idx_y = gi * n_t + tt
                                        opsel_h_val = (
                                            kb_par_c * 2 + (gi % 2)
                                            if BM_half >= 32
                                            else kb_par_c * 2 + half_idx
                                        )
                                        y_h[idx_y].store(
                                            _emit_16x16_step(
                                                w_loc[j_t],
                                                h_cur[gi_off],
                                                y_h[idx_y].load(),
                                                ws_in[tt // 2],
                                                hs_i32,
                                                w_fp8=w_fp8,
                                                h_fp8=h_fp8,
                                                opsel_w=kb_par_c * 2 + (tt % 2),
                                                opsel_h=opsel_h_val,
                                            )
                                        )
                                if const_expr(b_i + 1 < len(gi_bases)):
                                    h_cur = h_nxt
                        if const_expr(use_prio):
                            isa.s_setprio(0)
                    return ws_out, hs_out

                def _issue_w2_dma(kb_v: fx.Int32, slot_v: fx.Int32 | int):
                    w_off = fx.Int32(slot_v) * fx.Int32(w_slot_bytes)
                    _load_w2_to_lds_half(
                        w2_e_rsrc, kb_v, w_off, half_idx, n_col_h, lds_wb_h
                    )

                def _issue_h_dma(kb_v: fx.Int32, slot_v: fx.Int32 | int):
                    h_off = fx.Int32(h_arena_off) + fx.Int32(slot_v) * fx.Int32(
                        h_slot_bytes
                    )
                    _load_h_to_lds_half(row0, row_end, kb_v, h_off, half_idx, lds_wb_h)

                def _issue_slot_dma(kb_v: fx.Int32, slot_v: fx.Int32 | int):
                    _issue_w2_dma(kb_v, slot_v)
                    _issue_h_dma(kb_v, slot_v)

                def _next_slot3_c2(s: fx.Int32) -> fx.Int32:
                    return (s == fx.Int32(2)).select(fx.Int32(0), s + fx.Int32(1))

                if const_expr(use_3stage_c2):
                    n_w2_vmem = (BN_D * bk_w_bytes) // (4096 if wide_n else 8192)
                    n_h_vmem_min = (
                        0
                        if (wide_n and half_idx == 1)
                        else (BM_half * bk_h_bytes) // 4096
                    )
                    n_s_vmem_c2 = 2 + max(1, BM_half // 32)
                    vmcnt_keep_dma = n_w2_vmem + n_h_vmem_min
                    vmcnt_keep_dma_s = n_w2_vmem + n_h_vmem_min + n_s_vmem_c2

                    ws_cur_h = [ws0_in, ws1_in]
                    hs_cur_h = [hs0_in, hs1_in] if const_expr(n_hs_c2 > 1) else [hs0_in]
                    if const_expr(not cross_sub_prefetch_c2):
                        _issue_slot_dma(fx.Int32(0), 0)
                        ws_cur_h, hs_cur_h = _load_scales_c2(
                            w2s_e_rsrc, fx.Int32(0), row0, row_end, half_idx, n_col_h
                        )
                    _issue_slot_dma(fx.Int32(1), 1)
                    isa.wait_vmcnt_barrier(vmcnt_keep_dma)

                    kb_rt = fx.Int32(0)
                    slot_0 = fx.Int32(0)
                    if const_expr(
                        (gi_batch == m_chunks)
                        and ((not w_fp8) or h_fp8)
                        and (m_chunks >= 2)
                    ):
                        # 2x-unrolled 3-stage loop with alternating scale register sets
                        # and early DMA+scale issue for both wave halves (2-step global window).
                        n_kb_main4 = ((n_kb - 2) // 4) * 4
                        while kb_rt < fx.Int32(n_kb_main4):
                            slot_1 = _next_slot3_c2(slot_0)
                            slot_2 = _next_slot3_c2(slot_1)
                            ws_b_h, hs_b_h = _run_c2_mfma_half(
                                kb_rt,
                                0,
                                False,
                                slot_0,
                                ws_cur_h,
                                hs_cur_h,
                                dma_kb=kb_rt + fx.Int32(2),
                                dma_slot=slot_2,
                                scale_kb=kb_rt + fx.Int32(2),
                                use_prio=False,
                                dma_after=False,
                            )
                            isa.wait_vmcnt_barrier(vmcnt_keep_dma_s)

                            _run_c2_mfma_half(
                                kb_rt + fx.Int32(1),
                                1,
                                False,
                                slot_1,
                                ws_cur_h,
                                hs_cur_h,
                                dma_kb=kb_rt + fx.Int32(3),
                                dma_slot=slot_0,
                                use_prio=False,
                                dma_after=False,
                            )
                            isa.wait_vmcnt_barrier(vmcnt_keep_dma)

                            # Second 2-step half: consumes (ws_b_h, hs_b_h), loads (ws_cur_h, hs_cur_h)
                            ws_cur_h, hs_cur_h = _run_c2_mfma_half(
                                kb_rt + fx.Int32(2),
                                0,
                                False,
                                slot_2,
                                ws_b_h,
                                hs_b_h,
                                dma_kb=kb_rt + fx.Int32(4),
                                dma_slot=slot_1,
                                scale_kb=kb_rt + fx.Int32(4),
                                use_prio=False,
                                dma_after=False,
                            )
                            isa.wait_vmcnt_barrier(vmcnt_keep_dma_s)

                            _run_c2_mfma_half(
                                kb_rt + fx.Int32(3),
                                1,
                                False,
                                slot_0,
                                ws_b_h,
                                hs_b_h,
                                dma_kb=kb_rt + fx.Int32(5),
                                dma_slot=slot_2,
                                use_prio=False,
                                dma_after=False,
                            )
                            isa.wait_vmcnt_barrier(vmcnt_keep_dma)

                            slot_0 = slot_1
                            kb_rt = kb_rt + fx.Int32(4)

                        if const_expr((n_kb - 2) % 4 != 0):
                            slot_1 = _next_slot3_c2(slot_0)
                            slot_2 = _next_slot3_c2(slot_1)
                            ws_nxt_h, hs_nxt_h = _run_c2_mfma_half(
                                fx.Int32(n_kb - 4),
                                0,
                                False,
                                slot_0,
                                ws_cur_h,
                                hs_cur_h,
                                dma_kb=fx.Int32(n_kb - 2),
                                dma_slot=slot_2,
                                scale_kb=fx.Int32(n_kb - 2),
                                use_prio=False,
                                dma_after=False,
                            )
                            isa.wait_vmcnt_barrier(vmcnt_keep_dma_s)

                            _run_c2_mfma_half(
                                fx.Int32(n_kb - 3),
                                1,
                                False,
                                slot_1,
                                ws_cur_h,
                                hs_cur_h,
                                dma_kb=fx.Int32(n_kb - 1),
                                dma_slot=slot_0,
                                use_prio=False,
                                dma_after=False,
                            )
                            ws_cur_h, hs_cur_h = ws_nxt_h, hs_nxt_h
                            isa.wait_vmcnt_barrier(vmcnt_keep_dma)
                            slot_0 = slot_2
                    else:
                        while kb_rt < fx.Int32(n_kb - 2):
                            slot_1 = _next_slot3_c2(slot_0)
                            slot_2 = _next_slot3_c2(slot_1)
                            _issue_slot_dma(kb_rt + fx.Int32(2), slot_2)
                            ws_nxt_h, hs_nxt_h = _load_scales_c2(
                                w2s_e_rsrc,
                                kb_rt + fx.Int32(2),
                                row0,
                                row_end,
                                half_idx,
                                n_col_h,
                            )
                            _run_c2_mfma_half(
                                kb_rt,
                                0,
                                False,
                                slot_0,
                                ws_cur_h,
                                hs_cur_h,
                                use_prio=False,
                            )
                            isa.wait_vmcnt_barrier(vmcnt_keep_dma_s)
                            _issue_slot_dma(kb_rt + fx.Int32(3), slot_0)
                            _run_c2_mfma_half(
                                kb_rt + fx.Int32(1),
                                1,
                                False,
                                slot_1,
                                ws_cur_h,
                                hs_cur_h,
                                use_prio=False,
                            )
                            ws_cur_h, hs_cur_h = ws_nxt_h, hs_nxt_h
                            isa.wait_vmcnt_barrier(vmcnt_keep_dma)

                            slot_0 = slot_2
                            kb_rt = kb_rt + fx.Int32(2)

                    # Tail: n_kb - 2 and n_kb - 1
                    slot_1 = _next_slot3_c2(slot_0)
                    very_early_cross_sub_dma_c2 = (
                        cross_sub_prefetch_c2
                        and (not h_fp8)
                        and (n_kb >= 4)
                        and (n_kb % 2 == 0)
                        and ((((n_kb - 2) // 2) % 3) == 2)
                    )
                    early_cross_sub_dma_c2 = (
                        cross_sub_prefetch_c2
                        and (n_kb >= 4)
                        and (n_kb % 2 == 0)
                        and ((((n_kb - 2) // 2) % 3) != 1)
                    )
                    if const_expr(very_early_cross_sub_dma_c2):
                        if n_sub_rt + fx.Int32(sub_pass) < n_sub_e:  # noqa: B023
                            n_col_nxt_sub_k = n_col_h + fx.Int32(sub_pass * BN_D)
                            _load_w2_to_lds_half(
                                w2_e_rsrc,
                                fx.Int32(0),
                                0,
                                half_idx,
                                n_col_nxt_sub_k,
                                lds_wb_h,
                            )
                            _load_h_to_lds_half(
                                row0,
                                row_end,
                                fx.Int32(0),
                                h_arena_off,
                                half_idx,
                                lds_wb_h,
                            )
                        _run_c2_mfma_half(
                            fx.Int32(n_kb - 2),
                            0,
                            False,
                            slot_0,
                            ws_cur_h,
                            hs_cur_h,
                            use_prio=False,
                        )
                        isa.rocdl.sched_barrier(0)
                        if n_sub_rt + fx.Int32(sub_pass) < n_sub_e:  # noqa: B023
                            isa.wait_vmcnt_barrier(vmcnt_keep_dma)
                        else:
                            isa.wait_vmcnt_barrier(0)
                    else:
                        _run_c2_mfma_half(
                            fx.Int32(n_kb - 2),
                            0,
                            False,
                            slot_0,
                            ws_cur_h,
                            hs_cur_h,
                            use_prio=False,
                        )
                        isa.wait_vmcnt_barrier(0)
                        if const_expr(early_cross_sub_dma_c2):  # noqa: SIM102
                            if n_sub_rt + fx.Int32(sub_pass) < n_sub_e:  # noqa: B023
                                n_col_nxt_sub_k = n_col_h + fx.Int32(sub_pass * BN_D)
                                _load_w2_to_lds_half(
                                    w2_e_rsrc,
                                    fx.Int32(0),
                                    0,
                                    half_idx,
                                    n_col_nxt_sub_k,
                                    lds_wb_h,
                                )
                                _load_h_to_lds_half(
                                    row0,
                                    row_end,
                                    fx.Int32(0),
                                    h_arena_off,
                                    half_idx,
                                    lds_wb_h,
                                )
                    _run_c2_mfma_half(
                        fx.Int32(n_kb - 1),
                        1,
                        has_tail64,
                        slot_1,
                        ws_cur_h,
                        hs_cur_h,
                        use_prio=False,
                    )
                    if const_expr(not cross_sub_prefetch_c2):
                        isa.s_barrier()
                else:
                    _issue_slot_dma(fx.Int32(0), 0)
                    ws_cur_h, hs_cur_h = _load_scales_c2(
                        w2s_e_rsrc, fx.Int32(0), row0, row_end, half_idx, n_col_h
                    )
                    isa.wait_vmcnt_barrier(0)
                    if const_expr(h_from_lds):
                        isa.wait_lgkmcnt(0)

                    def _emit_kb_step_h(
                        kb_val: fx.Int32,
                        kb_par_c: int,
                        is_tail_c: bool,
                        ws_in,
                        hs_in,
                        *,
                        known_has_next: bool = False,
                    ):
                        nxt_slot = 1 if kb_par_c == 0 else 0
                        ws_nxt, hs_nxt = ws_in, hs_in

                        # Issue nxt_slot DMA at TOP of Phase A for BOTH half_idx == 0 and 1
                        if const_expr(known_has_next):
                            _issue_slot_dma(kb_val + fx.Int32(1), nxt_slot)
                        elif kb_val + fx.Int32(1) < fx.Int32(n_kb):
                            _issue_slot_dma(kb_val + fx.Int32(1), nxt_slot)
                            if const_expr(kb_par_c == 1):
                                ws_nxt, hs_nxt = _load_scales_c2(
                                    w2s_e_rsrc,
                                    kb_val + fx.Int32(1),
                                    row0,
                                    row_end,
                                    half_idx,
                                    n_col_h,
                                )

                        if const_expr(half_idx == 0):
                            _run_c2_mfma_half(
                                kb_val, kb_par_c, is_tail_c, kb_par_c, ws_in, hs_in
                            )
                            isa.s_barrier()
                        else:
                            isa.s_barrier()
                            _run_c2_mfma_half(
                                kb_val, kb_par_c, is_tail_c, kb_par_c, ws_in, hs_in
                            )
                        isa.wait_vmcnt_barrier(0)
                        if const_expr(h_from_lds and kb_par_c == 1):
                            isa.wait_lgkmcnt(0)
                        return ws_nxt, hs_nxt

                    n_kb_even = (n_kb // 2) * 2
                    kb_rt = fx.Int32(0)
                    while kb_rt < fx.Int32(n_kb_even):
                        ws_cur_h, hs_cur_h = _emit_kb_step_h(
                            kb_rt, 0, False, ws_cur_h, hs_cur_h, known_has_next=True
                        )
                        ws_cur_h, hs_cur_h = _emit_kb_step_h(
                            kb_rt + fx.Int32(1), 1, False, ws_cur_h, hs_cur_h
                        )
                        kb_rt = kb_rt + fx.Int32(2)
                    if const_expr(n_kb % 2 == 1):
                        _, _ = _emit_kb_step_h(
                            fx.Int32(n_kb - 1), 0, has_tail64, ws_cur_h, hs_cur_h
                        )

            if m_half == fx.Int32(0):
                _emit_kb_loop_for_half(0)
            else:
                _emit_kb_loop_for_half(
                    1,
                    n_col_h=(
                        n_col_abs + fx.Int32(BN_D) if const_expr(wide_n) else n_col_abs
                    ),
                )

            early_cross_sub_dma_ep = (
                cross_sub_prefetch_c2
                and use_3stage_c2_tile
                and (n_kb >= 4)
                and (n_kb % 2 == 0)
                and ((((n_kb - 2) // 2) % 3) != 1)
            )
            if const_expr(cross_sub_prefetch_c2 and (not h_fp8)):  # noqa: SIM102
                if n_sub_rt + fx.Int32(sub_pass) < n_sub_e:
                    n_col_nxt_sub = col_off_i32 + (
                        n_sub_rt + fx.Int32(sub_pass)
                    ) * fx.Int32(BN_D)
                    n_col_nxt_sub_1 = (
                        n_col_nxt_sub + fx.Int32(BN_D)
                        if const_expr(wide_n)
                        else n_col_nxt_sub
                    )
                    if m_half == fx.Int32(0):
                        if const_expr(not early_cross_sub_dma_ep):
                            _load_w2_to_lds_half(
                                w2_e_rsrc, fx.Int32(0), 0, 0, n_col_nxt_sub, lds_wb_tile
                            )
                            _load_h_to_lds_half(
                                row0,
                                row_end,
                                fx.Int32(0),
                                h_arena_off_tile,
                                0,
                                lds_wb_tile,
                            )
                        ws_ns, hs_ns = _load_scales_c2(
                            w2s_e_rsrc, fx.Int32(0), row0, row_end, 0, n_col_nxt_sub
                        )
                        ws_c0 = ws_ns[0]
                        ws_c1 = ws_ns[1]
                        hs_c0 = hs_ns[0]
                        if const_expr(n_hs_c2 > 1):
                            hs_c1 = hs_ns[1]
                    else:
                        if const_expr(not early_cross_sub_dma_ep):
                            _load_w2_to_lds_half(
                                w2_e_rsrc,
                                fx.Int32(0),
                                0,
                                1,
                                n_col_nxt_sub_1,
                                lds_wb_tile,
                            )
                            _load_h_to_lds_half(
                                row0,
                                row_end,
                                fx.Int32(0),
                                h_arena_off_tile,
                                1,
                                lds_wb_tile,
                            )
                        ws_ns, hs_ns = _load_scales_c2(
                            w2s_e_rsrc, fx.Int32(0), row0, row_end, 1, n_col_nxt_sub_1
                        )
                        ws_c0 = ws_ns[0]
                        ws_c1 = ws_ns[1]
                        hs_c0 = hs_ns[0]
                        if const_expr(n_hs_c2 > 1):
                            hs_c1 = hs_ns[1]

            # Epilogue for this N-subtile (all 8 waves synchronous; non-aliasing relay when it fits)
            off_s8_half = (
                off_relay + fx.Int32(epi_lds_bytes + 64)
                if no_alias_relay_c2
                else lds_base_i32
                + fx.Int32(max(k_loop_bytes, BM_total * relay_pitch) + 64)
            )
            p_num_rec = fx.Int64(m_partial_rows_i32) * fx.Int64(
                bd_rt * fx.Int32(p_elem_bytes)
            )
            s8_num_rec = fx.Int64(m_partial_rows_i32) * fx.Int64(s8_stride_rt)
            p_rsrc = isa.buf_rsrc(p_out_va, p_num_rec)
            s8_rsrc = (
                isa.buf_rsrc(s8_out_va, s8_num_rec) if cfg.p_dtype == "fp8" else p_rsrc
            )
            row_bytes = bd_rt * fx.Int32(p_elem_bytes)
            n_vecs_per_row = 1 if cfg.p_dtype == "fp8" else 2
            if const_expr(dedup_rw_c2):
                rw_vals = [
                    fx.Int32(
                        isa.rocdl.ds_bpermute(
                            T.i32,
                            ((fx.Int32(gi * 16) + lane16) << fx.Int32(2)).ir_value(),
                            rw_packed_i32.ir_value(),
                        )
                    ).bitcast(fx.Float32)
                    for gi in range_constexpr(m_chunks)
                ]
            elif const_expr(cross_sub_prefetch_c2):
                rw_vals = rw_tile_vals
            else:
                rw_vals = []
                for gi in range_constexpr(m_chunks):
                    r_rw = row0 + data_row_base + fx.Int32(gi * 16) + lane16
                    rw_voff = (r_rw < row_end).select(
                        r_rw * fx.Int32(4), fx.Int32(cl.DROP_OFF)
                    )
                    rw_vals.append(
                        isa.buf_load_i32(rw_rsrc, rw_voff, 0, aux=isa.AUX_NONE).bitcast(
                            fx.Float32
                        )
                    )
            isa.rocdl.sched_barrier(0)
            for gi in range_constexpr(m_chunks):
                rw_gi = rw_vals[gi]
                y_gi = []
                for tt in range_constexpr(n_t):
                    yv = y_rmem[gi * n_t + tt].load()
                    elems = [fx.Float32(yv[v]) * rw_gi for v in range_constexpr(4)]
                    y_gi.append(fx.Vector.from_elements(elems, fx.Float32))

                # Write CShuffle to off_relay + (half_row_base + gi*16 + lane16) * relay_pitch
                wr_base = (
                    off_relay
                    + (half_row_base + fx.Int32(gi * 16) + lane16)
                    * fx.Int32(relay_pitch)
                    + w_rel * fx.Int32(64 * p_elem_bytes)
                    + kgrp * fx.Int32(4 * p_elem_bytes)
                )
                if const_expr(cfg.p_dtype == "fp8"):
                    e8_pair_c2 = []
                    for q in range_constexpr(2):
                        m0 = isa.v_max3_abs_f32(
                            fx.Float32(y_gi[2 * q][0]),
                            fx.Float32(y_gi[2 * q][1]),
                            fx.Float32(y_gi[2 * q][2]),
                        )
                        m1 = isa.v_max3_abs_f32(
                            fx.Float32(y_gi[2 * q][3]),
                            fx.Float32(y_gi[2 * q + 1][0]),
                            fx.Float32(y_gi[2 * q + 1][1]),
                        )
                        m2 = isa.v_max3_abs_f32(
                            fx.Float32(y_gi[2 * q + 1][2]),
                            fx.Float32(y_gi[2 * q + 1][3]),
                            m0,
                        )
                        amax_loc = m1.maximumf(m2)
                        am_i = amax_loc.bitcast(fx.Int32)
                        p16_a, p16_b = isa.permlane16_swap_b32(am_i, am_i)
                        am16 = (
                            p16_a.bitcast(fx.Float32)
                            .maximumf(p16_b.bitcast(fx.Float32))
                            .bitcast(fx.Int32)
                        )
                        p32_a, p32_b = isa.permlane32_swap_b32(am16, am16)
                        amax32 = p32_a.bitcast(fx.Float32).maximumf(
                            p32_b.bitcast(fx.Float32)
                        )
                        e8, qscale = isa.e8m0_from_amax_fp8(amax32)
                        e8_pair_c2.append(e8)
                        for j in range_constexpr(2):
                            pk4 = isa.pack_fp8x4_f32(
                                [
                                    fx.Float32(y_gi[2 * q + j][v])
                                    for v in range_constexpr(4)
                                ],
                                qscale,
                            )
                            _lds_store_i32(wr_base + fx.Int32((2 * q + j) * 16), pk4)
                    if kgrp == fx.Int32(0):
                        s8_r = data_row_base + fx.Int32(gi * 16) + lane16
                        s8_sub_par = m_half if const_expr(wide_n) else n_sub_rt
                        s8_c0 = (s8_sub_par & fx.Int32(1)) * fx.Int32(
                            8
                        ) + w_rel * fx.Int32(2)
                        e8_pk16_c2 = (e8_pair_c2[0] & fx.Int32(0xFF)) | (
                            (e8_pair_c2[1] & fx.Int32(0xFF)) << fx.Int32(8)
                        )
                        _lds_store_i16(
                            off_s8_half + s8_r * fx.Int32(32) + s8_c0,
                            fx.Int16(e8_pk16_c2),
                        )
                else:
                    for tt in range_constexpr(n_t):
                        b0 = _f32_to_bf16_bits(fx.Float32(y_gi[tt][0]))
                        b1 = _f32_to_bf16_bits(fx.Float32(y_gi[tt][1]))
                        b2 = _f32_to_bf16_bits(fx.Float32(y_gi[tt][2]))
                        b3 = _f32_to_bf16_bits(fx.Float32(y_gi[tt][3]))
                        w0 = b0 | (b1 << fx.Int32(16))
                        w1 = b2 | (b3 << fx.Int32(16))
                        _lds_store_i32(wr_base + fx.Int32(tt * 16 * 2), w0)
                        _lds_store_i32(wr_base + fx.Int32(tt * 16 * 2 + 4), w1)

            isa.wait_lgkmcnt(0)
            isa.rocdl.s_barrier()

            # Cross-N-subtile prologue prefetch: issue next subtile's slot 0 DMA + scales BEFORE P stores
            if const_expr(cross_sub_prefetch_c2 and h_fp8):  # noqa: SIM102
                if n_sub_rt + fx.Int32(1) < n_sub_e:
                    n_col_nxt_sub = col_off_i32 + (n_sub_rt + fx.Int32(1)) * fx.Int32(
                        BN_D
                    )
                    if m_half == fx.Int32(0):
                        if const_expr(not early_cross_sub_dma_ep):
                            _load_w2_to_lds_half(
                                w2_e_rsrc, fx.Int32(0), 0, 0, n_col_nxt_sub, lds_wb_tile
                            )
                            _load_h_to_lds_half(
                                row0,
                                row_end,
                                fx.Int32(0),
                                h_arena_off_tile,
                                0,
                                lds_wb_tile,
                            )
                        ws_ns, hs_ns = _load_scales_c2(
                            w2s_e_rsrc, fx.Int32(0), row0, row_end, 0, n_col_nxt_sub
                        )
                        ws_c0 = ws_ns[0]
                        ws_c1 = ws_ns[1]
                        hs_c0 = hs_ns[0]
                        if const_expr(n_hs_c2 > 1):
                            hs_c1 = hs_ns[1]
                    else:
                        if const_expr(not early_cross_sub_dma_ep):
                            _load_w2_to_lds_half(
                                w2_e_rsrc, fx.Int32(0), 0, 1, n_col_nxt_sub, lds_wb_tile
                            )
                            _load_h_to_lds_half(
                                row0,
                                row_end,
                                fx.Int32(0),
                                h_arena_off_tile,
                                1,
                                lds_wb_tile,
                            )
                        ws_ns, hs_ns = _load_scales_c2(
                            w2s_e_rsrc, fx.Int32(0), row0, row_end, 1, n_col_nxt_sub
                        )
                        ws_c0 = ws_ns[0]
                        ws_c1 = ws_ns[1]
                        hs_c0 = hs_ns[0]
                        if const_expr(n_hs_c2 > 1):
                            hs_c1 = hs_ns[1]

            s8_dst_r_ep = (
                fx.Int32(
                    isa._llvm.inline_asm(
                        T.i32,
                        [fx.Int32(s8_dst_r_tile).ir_value()],
                        "",
                        "=v,0",
                        has_side_effects=True,
                    )
                )
                if (not h_fp8)
                else s8_dst_r_tile
            )

            # Read CShuffle & store via DPP row_share:0..m_quads_per_wave-1
            for rq in range_constexpr(n_row_quads):
                if const_expr(dedup_dst_r_c2):
                    dst_r = fx.Int32(
                        isa.rocdl.ds_bpermute(
                            T.i32,
                            ((fx.Int32(4) * m_lane + kgrp) << fx.Int32(2)).ir_value(),
                            s8_dst_r_ep.ir_value(),
                        )
                    )
                else:
                    dst_r = (
                        fx.Int32(
                            isa._llvm.inline_asm(
                                T.i32,
                                [fx.Int32(p_dst_r_tile[rq]).ir_value()],
                                "",
                                "=v,0",
                                has_side_effects=True,
                            )
                        )
                        if (not h_fp8)
                        else p_dst_r_tile[rq]
                    )
                n_sub_st = n_sub_rt + m_half if const_expr(wide_n) else n_sub_rt
                base_b = dst_r * fx.Int32(row_bytes) + n_sub_st * fx.Int32(
                    BN_D * p_elem_bytes
                )
                v4_c2 = []
                for m in range_constexpr(m_quads_per_wave):
                    lds_r = (
                        half_row_base
                        + w_rel * fx.Int32(rows_per_wave)
                        + fx.Int32(rq * 16 + m * 4)
                        + kgrp
                    )
                    for s_idx in range_constexpr(n_vecs_per_row):
                        v4_c2.append(
                            _lds_load_v4i32_asm(
                                off_relay
                                + lds_r * fx.Int32(relay_pitch)
                                + lane16 * fx.Int32(16 * n_vecs_per_row)
                                + fx.Int32(s_idx * 16)
                            )
                        )
                tot_c2 = m_quads_per_wave * n_vecs_per_row
                if const_expr(cfg.direct_p2p_combine):
                    own_r = p_owner_r_tile[rq]
                    for m in range_constexpr(m_quads_per_wave):
                        o_m = isa.dpp_row_share_b32(own_r, m)
                        r_m = isa.dpp_row_share_b32(dst_r, m)
                        b_m = isa.dpp_row_share_b32(base_b, m) + lane16 * fx.Int32(16)
                        valid_r = (o_m >= fx.Int32(0)) & (r_m >= fx.Int32(0))
                        isa.rocdl.sched_barrier(0)
                        isa.wait_lgkmcnt(tot_c2 - 1 - m)
                        isa.rocdl.sched_barrier(0)
                        for p_dc in range_constexpr(cfg.world):
                            is_p = valid_r & (o_m == fx.Int32(p_dc))
                            mask_p = isa._uni_i64(
                                fx.Int64(isa.rocdl.ballot(T.i64, is_p.ir_value()))
                            )
                            if mask_p != fx.Int64(0):
                                voff = is_p.select(b_m, fx.Int32(cl.DROP_OFF))
                                isa.buf_store_v4i32(
                                    v4_c2[m],
                                    dc_peer_rsrcs[p_dc],
                                    voff,
                                    0,
                                    aux=isa.AUX_SYS_NT,
                                )
                else:
                    for m in range_constexpr(m_quads_per_wave):
                        r_m = isa.dpp_row_share_b32(dst_r, m)
                        b_m = isa.dpp_row_share_b32(base_b, m) + lane16 * fx.Int32(
                            16 * n_vecs_per_row
                        )
                        valid_r = (r_m >= fx.Int32(0)) & (r_m < m_partial_rows_i32)
                        for s_idx in range_constexpr(n_vecs_per_row):
                            idx_c2 = m * n_vecs_per_row + s_idx
                            isa.rocdl.sched_barrier(0)
                            isa.wait_lgkmcnt(tot_c2 - 1 - idx_c2)
                            isa.rocdl.sched_barrier(0)
                            voff = valid_r.select(
                                b_m + fx.Int32(s_idx * 16), fx.Int32(cl.DROP_OFF)
                            )
                            isa.buf_store_v4i32(
                                v4_c2[idx_c2], p_rsrc, voff, 0, aux=p_aux
                            )

            # Flush S8 in 16B chunks (every 2 N-subtiles = 16 B, or final subtile; 8B when single-subtile split)
            # off_s8_half was already synchronized by the CShuffle barrier above.
            if const_expr(cfg.p_dtype == "fp8") and (  # noqa: SIM102
                ((n_sub_rt & fx.Int32(1)) == fx.Int32(1))
                | (n_sub_rt == (n_sub_e - fx.Int32(1)))
                | fx.Boolean(wide_n)
            ):
                if wave * fx.Int32(s8_rows_per_wave) + lane < fx.Int32(
                    BM_total
                ) and lane < fx.Int32(s8_rows_per_wave):
                    r_s8 = wave * fx.Int32(s8_rows_per_wave) + lane
                    s8_dst_r = s8_dst_r_ep
                    if const_expr(cfg.direct_p2p_combine):
                        s8_valid = (s8_owner_r_tile >= fx.Int32(0)) & (
                            s8_dst_r >= fx.Int32(0)
                        )
                    else:
                        s8_valid = (s8_dst_r >= fx.Int32(0)) & (
                            s8_dst_r < m_partial_rows_i32
                        )
                    if const_expr(cfg.direct_p2p_combine):
                        if (~fx.Boolean(wide_n)) & (
                            (n_sub_rt == n_sub_s)
                            | (
                                ((n_sub_rt & fx.Int32(1)) == fx.Int32(0))
                                & (n_sub_rt == (n_sub_e - fx.Int32(1)))
                            )
                        ):
                            s8_lds_b_dc = (
                                off_s8_half
                                + r_s8 * fx.Int32(32)
                                + (n_sub_rt & fx.Int32(1)) * fx.Int32(8)
                            )
                            s8_w0_dc = _lds_load_i32(s8_lds_b_dc)
                            s8_w1_dc = _lds_load_i32(s8_lds_b_dc + fx.Int32(4))
                            isa.wait_lgkmcnt(0)
                            s8_base8 = (
                                fx.Int32(direct_comb_s8_off)
                                + s8_dst_r * s8_stride_rt
                                + n_sub_rt * fx.Int32(8)
                            )
                            for p_dc in range_constexpr(cfg.world):
                                is_p = s8_valid & (s8_owner_r_tile == fx.Int32(p_dc))
                                mask_p = isa._uni_i64(
                                    fx.Int64(isa.rocdl.ballot(T.i64, is_p.ir_value()))
                                )
                                if mask_p != fx.Int64(0):
                                    s8_off0 = is_p.select(
                                        s8_base8, fx.Int32(cl.DROP_OFF)
                                    )
                                    s8_off1 = is_p.select(
                                        s8_base8 + fx.Int32(4), fx.Int32(cl.DROP_OFF)
                                    )
                                    isa.buf_store_i32(
                                        s8_w0_dc,
                                        dc_peer_rsrcs[p_dc],
                                        s8_off0,
                                        0,
                                        aux=isa.AUX_SYS_NT,
                                    )
                                    isa.buf_store_i32(
                                        s8_w1_dc,
                                        dc_peer_rsrcs[p_dc],
                                        s8_off1,
                                        0,
                                        aux=isa.AUX_SYS_NT,
                                    )
                        else:
                            s8_v4_dc = _lds_load_v4i32_asm(
                                off_s8_half + r_s8 * fx.Int32(32)
                            )
                            isa.rocdl.sched_barrier(0)
                            isa.wait_lgkmcnt(0)
                            isa.rocdl.sched_barrier(0)
                            s8_base = (
                                fx.Int32(direct_comb_s8_off)
                                + s8_dst_r * s8_stride_rt
                                + (n_sub_rt.shrui(fx.Int32(1))) * fx.Int32(16)
                            )
                            for p_dc in range_constexpr(cfg.world):
                                is_p = s8_valid & (s8_owner_r_tile == fx.Int32(p_dc))
                                mask_p = isa._uni_i64(
                                    fx.Int64(isa.rocdl.ballot(T.i64, is_p.ir_value()))
                                )
                                if mask_p != fx.Int64(0):
                                    s8_voff = is_p.select(
                                        s8_base, fx.Int32(cl.DROP_OFF)
                                    )
                                    isa.buf_store_v4i32(
                                        s8_v4_dc,
                                        dc_peer_rsrcs[p_dc],
                                        s8_voff,
                                        0,
                                        aux=isa.AUX_SYS_NT,
                                    )
                    else:
                        if (n_sub_rt == n_sub_s) | (
                            ((n_sub_rt & fx.Int32(1)) == fx.Int32(0))
                            & (n_sub_rt == (n_sub_e - fx.Int32(1)))
                        ):
                            s8_lds_b = (
                                off_s8_half
                                + r_s8 * fx.Int32(32)
                                + (n_sub_rt & fx.Int32(1)) * fx.Int32(8)
                            )
                            s8_v2 = _lds_load_v2i32(s8_lds_b)
                            isa.wait_lgkmcnt(0)
                            s8_off0 = s8_valid.select(
                                s8_dst_r * s8_stride_rt + n_sub_rt * fx.Int32(8),
                                fx.Int32(cl.DROP_OFF),
                            )
                            isa.buf_store_v2i32(s8_v2, s8_rsrc, s8_off0, 0, aux=s8_aux)
                        else:
                            s8_v4 = _lds_load_v4i32_asm(
                                off_s8_half + r_s8 * fx.Int32(32)
                            )
                            isa.rocdl.sched_barrier(0)
                            isa.wait_lgkmcnt(0)
                            isa.rocdl.sched_barrier(0)
                            s8_voff = s8_valid.select(
                                s8_dst_r * s8_stride_rt
                                + (n_sub_rt.shrui(fx.Int32(1))) * fx.Int32(16),
                                fx.Int32(cl.DROP_OFF),
                            )
                            isa.buf_store_v4i32(s8_v4, s8_rsrc, s8_voff, 0, aux=s8_aux)

            if const_expr(not cross_sub_prefetch_c2):  # noqa: SIM114
                isa.s_barrier()
            elif n_sub_rt + fx.Int32(sub_pass) >= n_sub_e:
                isa.s_barrier()
            n_sub_rt = n_sub_rt + fx.Int32(sub_pass)

    exp_offs_ptr = fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), exp_tile_offs_va
    )
    active_exps_ptr = fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), active_exps_va
    )

    if const_expr(h_from_lds):
        # Single M-tile fused LDS-H invocation for (expert_id_i32, s_tile_i32)
        if const_expr(s_tile_i32 is not None and expert_id_i32 is not None):
            r0_s = isa._uni_i32(fx.Int32(s_tile_i32)) * fx.Int32(BM_total)
            _process_tile_c2(
                isa._uni_i32(fx.Int32(expert_id_i32)),
                r0_s,
                r0_s + fx.Int32(BM_total),
            )
        else:
            if num_active_exps_i32 > fx.Int32(0):
                e_idx_fb = isa._uni_i32(fx.Int32(active_exps_ptr[fx.Int32(0)]))
                t_start_fb = isa._uni_i32(fx.Int32(exp_offs_ptr[e_idx_fb]))
                r0_s_fb = t_start_fb * fx.Int32(BM_total)
                _process_tile_c2(e_idx_fb, r0_s_fb, r0_s_fb + fx.Int32(BM_total))
        return

    if const_expr(active_wgs_per_xcd is None):
        grid_x_c2 = fx.Int32(gpu.grid_dim.x)
        use_static_first_c2 = (grid_x_c2 & fx.Int32(7)) == fx.Int32(0)
        per_xcd_c2 = use_static_first_c2.select(
            grid_x_c2.shrui(fx.Int32(3)), fx.Int32(0)
        )
        xcd = use_static_first_c2.select(
            fx.Int32(gpu.block_id("x")) & fx.Int32(7), isa.hw_xcc_id()
        )
    else:
        use_static_first_c2 = fx.Boolean(True)
        per_xcd_c2 = fx.Int32(active_wgs_per_xcd)
        xcd = fx.Int32(gpu.block_id("x")) & fx.Int32(7)
    if const_expr(cfg.poll_hrdy_w0):
        is_w0_c2 = win_idx_i32 == fx.Int32(0)
        use_static_first_c2 = use_static_first_c2 & (~is_w0_c2)
        per_xcd_c2 = use_static_first_c2.select(per_xcd_c2, fx.Int32(0))
    off_claim = (
        off_relay + fx.Int32(epi_lds_bytes)
        if no_alias_relay_c2
        else off_h_0 + fx.Int32(0 if h_from_lds else k_stages_c2 * h_slot_bytes)
    )
    gx_u = (
        fx.Uint32(gpu.grid_dim.x)
        if const_expr(active_wgs_per_xcd is None)
        else fx.Uint32(fx.Int32(active_wgs_per_xcd) * fx.Int32(cl.XCD_COUNT))
    )

    if const_expr(use_g2_mgroup_tab):
        tot_g2_ptr = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), total_g2_tiles_va
        )
        total_g2_tiles_i32 = isa._uni_i32(fx.Int32(tot_g2_ptr[fx.Int32(0)]))
        cur_off_c2 = (
            cl.CTRL_GEMM2_XCD_CUR_BASE
            + (win_idx_i32 & fx.Int32(cl.CTRL_MAX_WINS - 1)) * 256
        )
        sub_h = fx.Int32(1)
        n_splits_h = n_subtiles_rt
        r_full_h = fx.Int32(0)
        sub_m = fx.Int32(1)
        mid_factor = fx.Int32(1)
        r_full_m = fx.Int32(0)
        sub_t = fx.Int32(1)
        tail_factor = fx.Int32(1)
        ht_factor = fx.Int32(1)
        head_items = fx.Int32(0)
        mid_items = fx.Int32(0)
        mid_t_off = fx.Int32(0)
        tail_items = fx.Int32(0)
        v_start_h = fx.Int32(0)
        v_start_m = fx.Int32(0)
        v_start_t = fx.Int32(0)
        r_full_t = fx.Int32(0)
        static_base_t = fx.Int32(0)
        single_static_t = fx.Boolean(False)
        slot_s = fx.Int32(0)
        r_st = fx.Int32(0)
        r_st_m = fx.Int32(0)
        r_st_t = fx.Int32(0)
        sub_step = fx.Int32(1)
        n_splits = n_subtiles_rt
        total_work_g2 = fx.Int32(0)
        w_id = fx.Int32(-1)
        pending_w_id = fx.Int32(-1)
        batch_w0 = fx.Int32(1)
        g2_idx = fx.Int32(-1)
        ns0 = fx.Int32(0)
        ns1 = fx.Int32(0)
        use_s10_fast = fx.Boolean(False)
        s10_mode = fx.Int32(0)
        s10_step = fx.Int32(0)
        s10_t_start = fx.Int32(0)
        s10_t_len = fx.Int32(0)
        s10_n_d4 = fx.Int32(0)
        s10_r_c2 = fx.Int32(0)
        s10_half_p = fx.Int32(0)

        if use_static_first_c2:
            wg_x_s = fx.Int32(gpu.block_id("x"))
            xcd_s = wg_x_s & fx.Int32(7)
            slot_s = wg_x_s.shrui(fx.Int32(3))
            t_max_x = (total_g2_tiles_i32 + fx.Int32(7)).shrui(fx.Int32(3))
            s10_half_p = per_xcd_c2.shrui(fx.Int32(1))
            use_s10_fast = (
                (
                    (n_subtiles_rt == fx.Int32(10))
                    & (total_g2_tiles_i32 > fx.Int32(0))
                    & (per_xcd_c2 >= fx.Int32(2))
                    & ((per_xcd_c2 & fx.Int32(1)) == fx.Int32(0))
                    & (
                        (t_max_x <= s10_half_p)
                        | (fx.Int32(3) * (t_max_x - s10_half_p) <= per_xcd_c2)
                    )
                )
                if const_expr(h_fp8)
                else fx.Boolean(False)
            )
            if const_expr(h_fp8) and use_s10_fast:
                q_e = fx.Uint32(total_g2_tiles_i32) // fx.Uint32(8)
                rem_e = fx.Uint32(total_g2_tiles_i32) % fx.Uint32(8)
                s10_t_len = isa._uni_i32(
                    fx.Int32(q_e)
                    + (fx.Uint32(xcd_s) < rem_e).select(fx.Int32(1), fx.Int32(0))
                )
                s10_t_start = isa._uni_i32(
                    fx.Int32(q_e) * xcd_s
                    + (fx.Uint32(xcd_s) < rem_e).select(xcd_s, fx.Int32(rem_e))
                )
                if s10_t_len * fx.Int32(2) <= per_xcd_c2:
                    s10_mode = fx.Int32(0)
                    if (slot_s < per_xcd_c2) & (slot_s < s10_t_len * fx.Int32(2)):
                        g2_idx = isa._uni_i32(s10_t_start + slot_s.shrui(fx.Int32(1)))
                        ns0 = isa._uni_i32((slot_s & fx.Int32(1)) * fx.Int32(5))
                        ns1 = isa._uni_i32(ns0 + fx.Int32(5))
                        s10_step = fx.Int32(1)
                elif s10_t_len * fx.Int32(5) <= per_xcd_c2 * fx.Int32(4):
                    s10_mode = fx.Int32(1)
                    s10_n_d4 = isa._uni_i32(s10_t_len * fx.Int32(2) - per_xcd_c2)
                    s10_r_c2 = isa._uni_i32(per_xcd_c2 - s10_n_d4)
                    if slot_s < per_xcd_c2:
                        g2_idx = isa._uni_i32(s10_t_start + slot_s.shrui(fx.Int32(1)))
                        ns0 = isa._uni_i32((slot_s & fx.Int32(1)) * fx.Int32(4))
                        ns1 = isa._uni_i32(ns0 + fx.Int32(4))
                        s10_step = fx.Int32(1)
                else:
                    s10_mode = fx.Int32(2)
                    if slot_s < per_xcd_c2:
                        g2_idx = isa._uni_i32(s10_t_start + slot_s.shrui(fx.Int32(1)))
                        ns0 = isa._uni_i32((slot_s & fx.Int32(1)) * fx.Int32(5))
                        ns1 = isa._uni_i32(ns0 + fx.Int32(5))
                        s10_step = fx.Int32(1)
            else:
                (
                    sub_h,
                    n_splits_h,
                    r_full_h,
                    sub_m,
                    mid_factor,
                    r_full_m,
                    sub_t,
                    tail_factor,
                ) = _choose_head_tail_split(
                    total_g2_tiles_i32,
                    n_subtiles_rt,
                    gx_u,
                    allow_full_h=h_fp8,
                    even_only=wide_n,
                )
                ht_factor = (
                    isa._uni_i32(mid_factor * tail_factor)
                    if const_expr(h_fp8)
                    else tail_factor
                )
                head_per_xcd = isa._uni_i32(r_full_h * per_xcd_c2)
                head_items = isa._uni_i32(head_per_xcd * fx.Int32(8))
                v_start_h = isa._uni_i32(xcd_s * head_per_xcd)
                total_h_items = isa._uni_i32(total_g2_tiles_i32 * n_splits_h)
                rem_h_items = isa._uni_i32(total_h_items - head_items)
                if const_expr(h_fp8):
                    mid_total_items = isa._uni_i32(rem_h_items * mid_factor)
                    mid_per_xcd = isa._uni_i32(r_full_m * per_xcd_c2)
                    mid_items = isa._uni_i32(mid_per_xcd * fx.Int32(8))
                    v_start_m = isa._uni_i32(xcd_s * mid_per_xcd)
                    rem_m_items = isa._uni_i32(mid_total_items - mid_items)
                    mid_t_off = isa._uni_i32(mid_items * tail_factor)
                    tail_items = isa._uni_i32(rem_m_items * tail_factor)
                else:
                    r_full_m = fx.Int32(0)
                    mid_t_off = fx.Int32(0)
                    tail_items = isa._uni_i32(rem_h_items * tail_factor)
                q_t = fx.Uint32(tail_items) // fx.Uint32(8)
                rem_t = fx.Uint32(tail_items) % fx.Uint32(8)
                v_len_t = isa._uni_i32(
                    fx.Int32(q_t)
                    + (fx.Uint32(xcd_s) < rem_t).select(fx.Int32(1), fx.Int32(0))
                )
                v_start_t = isa._uni_i32(
                    fx.Int32(q_t) * xcd_s
                    + (fx.Uint32(xcd_s) < rem_t).select(xcd_s, fx.Int32(rem_t))
                )
                r_full_t = isa._uni_i32(fx.Int32(q_t) // per_xcd_c2)
                static_base_t = isa._uni_i32(r_full_t * per_xcd_c2)
                single_static_t = (
                    (
                        (r_full_h == fx.Int32(0))
                        & (r_full_m == fx.Int32(0))
                        & (r_full_t == fx.Int32(0))
                        & (fx.Uint32(tail_items) <= gx_u)
                    )
                    if const_expr(h_fp8)
                    else fx.Boolean(False)
                )
                if (slot_s < per_xcd_c2) & (r_full_h > fx.Int32(0)):
                    w0_h = isa._uni_i32(v_start_h + slot_s)
                    g2_idx = isa._uni_i32(
                        fx.Int32(fx.Uint32(w0_h) // fx.Uint32(n_splits_h))
                    )
                    sp_h = isa._uni_i32(
                        fx.Int32(fx.Uint32(w0_h) % fx.Uint32(n_splits_h))
                    )
                    ns0 = isa._uni_i32(sp_h * sub_h)
                    ns1 = isa._uni_i32(ns0 + sub_h)
                    r_st = fx.Int32(1)
                    r_st_m = fx.Int32(0)
                    r_st_t = fx.Int32(0)
                elif const_expr(h_fp8) and (
                    (slot_s < per_xcd_c2) & (r_full_m > fx.Int32(0))
                ):
                    m0 = isa._uni_i32(v_start_m + slot_s)
                    c_id = isa._uni_i32(
                        head_items + fx.Int32(fx.Uint32(m0) // fx.Uint32(mid_factor))
                    )
                    s_in_h = isa._uni_i32(
                        fx.Int32(fx.Uint32(m0) % fx.Uint32(mid_factor))
                    )
                    g2_idx = isa._uni_i32(
                        fx.Int32(fx.Uint32(c_id) // fx.Uint32(n_splits_h))
                    )
                    sp_h = isa._uni_i32(
                        fx.Int32(fx.Uint32(c_id) % fx.Uint32(n_splits_h))
                    )
                    ns0 = isa._uni_i32(sp_h * sub_h + s_in_h * sub_m)
                    ns1 = isa._uni_i32(ns0 + sub_m)
                    r_st = r_full_h
                    r_st_m = fx.Int32(1)
                    r_st_t = fx.Int32(0)
                elif (slot_s < per_xcd_c2) & (r_full_t > fx.Int32(0)):
                    t0 = (
                        isa._uni_i32(mid_t_off + v_start_t + slot_s)
                        if const_expr(h_fp8)
                        else isa._uni_i32(v_start_t + slot_s)
                    )
                    c_id = isa._uni_i32(
                        head_items + fx.Int32(fx.Uint32(t0) // fx.Uint32(ht_factor))
                    )
                    s_in_c = isa._uni_i32(
                        fx.Int32(fx.Uint32(t0) % fx.Uint32(ht_factor))
                    )
                    g2_idx = isa._uni_i32(
                        fx.Int32(fx.Uint32(c_id) // fx.Uint32(n_splits_h))
                    )
                    sp_h = isa._uni_i32(
                        fx.Int32(fx.Uint32(c_id) % fx.Uint32(n_splits_h))
                    )
                    ns0 = isa._uni_i32(sp_h * sub_h + s_in_c * sub_t)
                    ns1 = isa._uni_i32(ns0 + sub_t)
                    r_st = r_full_h
                    r_st_m = r_full_m
                    r_st_t = fx.Int32(1)
                elif slot_s < per_xcd_c2:
                    r_st = r_full_h
                    r_st_m = r_full_m
                    r_st_t = r_full_t
                    if const_expr(h_fp8) and single_static_t:
                        if slot_s < v_len_t:
                            t0 = isa._uni_i32(mid_t_off + v_start_t + slot_s)
                            c_id = isa._uni_i32(
                                head_items
                                + fx.Int32(fx.Uint32(t0) // fx.Uint32(ht_factor))
                            )
                            s_in_c = isa._uni_i32(
                                fx.Int32(fx.Uint32(t0) % fx.Uint32(ht_factor))
                            )
                            g2_idx = isa._uni_i32(
                                fx.Int32(fx.Uint32(c_id) // fx.Uint32(n_splits_h))
                            )
                            sp_h = isa._uni_i32(
                                fx.Int32(fx.Uint32(c_id) % fx.Uint32(n_splits_h))
                            )
                            ns0 = isa._uni_i32(sp_h * sub_h + s_in_c * sub_t)
                            ns1 = isa._uni_i32(ns0 + sub_t)
                    else:
                        t0_raw = _claim_next_active_expert(
                            ctrl_slot_va,
                            cur_off_c2,
                            tail_items,
                            xcd,
                            off_claim,
                            wave,
                            lane,
                            static_base_per_xcd=static_base_t,
                        )
                        if t0_raw >= fx.Int32(0):
                            t0 = (
                                isa._uni_i32(mid_t_off + t0_raw)
                                if const_expr(h_fp8)
                                else t0_raw
                            )
                            c_id = isa._uni_i32(
                                head_items
                                + fx.Int32(fx.Uint32(t0) // fx.Uint32(ht_factor))
                            )
                            s_in_c = isa._uni_i32(
                                fx.Int32(fx.Uint32(t0) % fx.Uint32(ht_factor))
                            )
                            g2_idx = isa._uni_i32(
                                fx.Int32(fx.Uint32(c_id) // fx.Uint32(n_splits_h))
                            )
                            sp_h = isa._uni_i32(
                                fx.Int32(fx.Uint32(c_id) % fx.Uint32(n_splits_h))
                            )
                            ns0 = isa._uni_i32(sp_h * sub_h + s_in_c * sub_t)
                            ns1 = isa._uni_i32(ns0 + sub_t)
        else:
            item_ovh_q12 = None
            if const_expr(cfg.item_ovh_base_q12 > 0 and t_global_i32 is not None):
                tiles_nz_g2 = fx.Uint32(
                    (total_g2_tiles_i32 > fx.Int32(0)).select(
                        total_g2_tiles_i32, fx.Int32(1)
                    )
                )
                item_ovh_q12 = isa._uni_i32(
                    fx.Int32(cfg.item_ovh_base_q12)
                    + fx.Int32(
                        fx.Uint32(t_global_i32 * fx.Int32(cfg.item_ovh_tok_q12))
                        // tiles_nz_g2
                    )
                )
            sub_step, n_splits, total_work_g2 = _choose_subtile_split(
                total_g2_tiles_i32,
                n_subtiles_rt,
                gx_u,
                item_ovh_q12,
                even_only=wide_n,
                ragged4=True,
            )
            gx_i32 = fx.Int32(gx_u)
            batch_w0 = isa._uni_i32(
                (total_work_g2 >= gx_i32 * fx.Int32(2)).select(fx.Int32(2), fx.Int32(1))
            )
            w_id, pending_w_id = _claim_next_active_expert_batch(
                ctrl_slot_va,
                cur_off_c2,
                total_work_g2,
                xcd,
                off_claim,
                wave,
                lane,
                batch_w0,
            )
            if w_id >= fx.Int32(0):
                g2_idx = isa._uni_i32(fx.Int32(fx.Uint32(w_id) // fx.Uint32(n_splits)))
                sp = isa._uni_i32(fx.Int32(fx.Uint32(w_id) % fx.Uint32(n_splits)))
                ns0 = isa._uni_i32(sp * sub_step)
                ns1 = isa._uni_i32(
                    (ns0 + sub_step < n_subtiles_rt).select(
                        ns0 + sub_step, n_subtiles_rt
                    )
                )

        while g2_idx >= fx.Int32(0):
            g2_mg_base = fx.Int64(g2_mgroup_tab_va) + fx.Int64(g2_idx) * fx.Int64(16)
            if const_expr(h_aux == isa.AUX_NONE):
                g2_mg_ptr = fx.inttoptr(
                    fx.PointerType.get(T.i32, fx.AddressSpace.Global, 16),
                    g2_mg_base,
                )
                mg_v4 = fx.Vector(fx.ptr_load(g2_mg_ptr, result_type=T.vec(4, T.i32)))
                e_idx = isa._uni_i32(fx.Int32(mg_v4[0]))
                row0 = isa._uni_i32(fx.Int32(mg_v4[1]))
                row_end = isa._uni_i32(fx.Int32(mg_v4[2]))
            else:
                e_idx = isa._uni_i32(isa.agent_ld_u32(g2_mg_base))
                row0 = isa._uni_i32(isa.agent_ld_u32(g2_mg_base + fx.Int64(4)))
                row_end = isa._uni_i32(isa.agent_ld_u32(g2_mg_base + fx.Int64(8)))
            _process_tile_c2(e_idx, row0, row_end, n_sub_start=ns0, n_sub_end=ns1)
            if const_expr(h_fp8) and use_s10_fast:
                g2_idx = fx.Int32(-1)
                if s10_mode == fx.Int32(1):
                    if s10_step == fx.Int32(1):
                        if slot_s < s10_n_d4:
                            k4_1 = isa._uni_i32(per_xcd_c2 + slot_s)
                            g2_idx = isa._uni_i32(s10_t_start + k4_1.shrui(fx.Int32(1)))
                            ns0 = isa._uni_i32((k4_1 & fx.Int32(1)) * fx.Int32(4))
                            ns1 = isa._uni_i32(ns0 + fx.Int32(4))
                        else:
                            j_c2 = isa._uni_i32(slot_s - s10_n_d4)
                            if j_c2 < s10_t_len:
                                g2_idx = isa._uni_i32(s10_t_start + j_c2)
                                ns0 = fx.Int32(8)
                                ns1 = fx.Int32(10)
                        s10_step = fx.Int32(2)
                    elif s10_step == fx.Int32(2):
                        if slot_s >= s10_n_d4:
                            j_c2 = isa._uni_i32(s10_r_c2 + slot_s - s10_n_d4)
                            if j_c2 < s10_t_len:
                                g2_idx = isa._uni_i32(s10_t_start + j_c2)
                                ns0 = fx.Int32(8)
                                ns1 = fx.Int32(10)
                        s10_step = fx.Int32(3)
                elif s10_mode == fx.Int32(2):
                    if s10_step == fx.Int32(1):
                        rem_t_x = isa._uni_i32(s10_t_len - s10_half_p)
                        if slot_s < rem_t_x * fx.Int32(3):
                            i_c = isa._uni_i32(
                                fx.Int32(fx.Uint32(slot_s) // fx.Uint32(3))
                            )
                            c_c = isa._uni_i32(
                                fx.Int32(fx.Uint32(slot_s) % fx.Uint32(3))
                            )
                            g2_idx = isa._uni_i32(s10_t_start + s10_half_p + i_c)
                            ns0 = isa._uni_i32(
                                (c_c == fx.Int32(0)).select(
                                    fx.Int32(0),
                                    (c_c == fx.Int32(1)).select(
                                        fx.Int32(4), fx.Int32(8)
                                    ),
                                )
                            )
                            ns1 = isa._uni_i32(
                                (c_c == fx.Int32(2)).select(
                                    fx.Int32(10), ns0 + fx.Int32(4)
                                )
                            )
                        s10_step = fx.Int32(2)
            elif use_static_first_c2:
                if r_st < r_full_h:
                    wn_h = isa._uni_i32(v_start_h + slot_s + r_st * per_xcd_c2)
                    g2_idx = isa._uni_i32(
                        fx.Int32(fx.Uint32(wn_h) // fx.Uint32(n_splits_h))
                    )
                    sp_h = isa._uni_i32(
                        fx.Int32(fx.Uint32(wn_h) % fx.Uint32(n_splits_h))
                    )
                    ns0 = isa._uni_i32(sp_h * sub_h)
                    ns1 = isa._uni_i32(ns0 + sub_h)
                    r_st = r_st + fx.Int32(1)
                elif const_expr(h_fp8) and (r_st_m < r_full_m):
                    mn = isa._uni_i32(v_start_m + slot_s + r_st_m * per_xcd_c2)
                    c_id = isa._uni_i32(
                        head_items + fx.Int32(fx.Uint32(mn) // fx.Uint32(mid_factor))
                    )
                    s_in_h = isa._uni_i32(
                        fx.Int32(fx.Uint32(mn) % fx.Uint32(mid_factor))
                    )
                    g2_idx = isa._uni_i32(
                        fx.Int32(fx.Uint32(c_id) // fx.Uint32(n_splits_h))
                    )
                    sp_h = isa._uni_i32(
                        fx.Int32(fx.Uint32(c_id) % fx.Uint32(n_splits_h))
                    )
                    ns0 = isa._uni_i32(sp_h * sub_h + s_in_h * sub_m)
                    ns1 = isa._uni_i32(ns0 + sub_m)
                    r_st_m = r_st_m + fx.Int32(1)
                elif r_st_t < r_full_t:
                    tn = (
                        isa._uni_i32(
                            mid_t_off + v_start_t + slot_s + r_st_t * per_xcd_c2
                        )
                        if const_expr(h_fp8)
                        else isa._uni_i32(v_start_t + slot_s + r_st_t * per_xcd_c2)
                    )
                    c_id = isa._uni_i32(
                        head_items + fx.Int32(fx.Uint32(tn) // fx.Uint32(ht_factor))
                    )
                    s_in_c = isa._uni_i32(
                        fx.Int32(fx.Uint32(tn) % fx.Uint32(ht_factor))
                    )
                    g2_idx = isa._uni_i32(
                        fx.Int32(fx.Uint32(c_id) // fx.Uint32(n_splits_h))
                    )
                    sp_h = isa._uni_i32(
                        fx.Int32(fx.Uint32(c_id) % fx.Uint32(n_splits_h))
                    )
                    ns0 = isa._uni_i32(sp_h * sub_h + s_in_c * sub_t)
                    ns1 = isa._uni_i32(ns0 + sub_t)
                    r_st_t = r_st_t + fx.Int32(1)
                elif const_expr(h_fp8) and single_static_t:
                    g2_idx = fx.Int32(-1)
                else:
                    tn_raw = _claim_next_active_expert(
                        ctrl_slot_va,
                        cur_off_c2,
                        tail_items,
                        xcd,
                        off_claim,
                        wave,
                        lane,
                        static_base_per_xcd=static_base_t,
                    )
                    if tn_raw >= fx.Int32(0):
                        tn = (
                            isa._uni_i32(mid_t_off + tn_raw)
                            if const_expr(h_fp8)
                            else tn_raw
                        )
                        c_id = isa._uni_i32(
                            head_items + fx.Int32(fx.Uint32(tn) // fx.Uint32(ht_factor))
                        )
                        s_in_c = isa._uni_i32(
                            fx.Int32(fx.Uint32(tn) % fx.Uint32(ht_factor))
                        )
                        g2_idx = isa._uni_i32(
                            fx.Int32(fx.Uint32(c_id) // fx.Uint32(n_splits_h))
                        )
                        sp_h = isa._uni_i32(
                            fx.Int32(fx.Uint32(c_id) % fx.Uint32(n_splits_h))
                        )
                        ns0 = isa._uni_i32(sp_h * sub_h + s_in_c * sub_t)
                        ns1 = isa._uni_i32(ns0 + sub_t)
                    else:
                        g2_idx = fx.Int32(-1)
            else:
                if pending_w_id >= fx.Int32(0):
                    w_id = pending_w_id
                    pending_w_id = fx.Int32(-1)
                else:
                    w_id, pending_w_id = _claim_next_active_expert_batch(
                        ctrl_slot_va,
                        cur_off_c2,
                        total_work_g2,
                        xcd,
                        off_claim,
                        wave,
                        lane,
                        batch_w0,
                    )
                if w_id >= fx.Int32(0):
                    g2_idx = isa._uni_i32(
                        fx.Int32(fx.Uint32(w_id) // fx.Uint32(n_splits))
                    )
                    sp = isa._uni_i32(fx.Int32(fx.Uint32(w_id) % fx.Uint32(n_splits)))
                    ns0 = isa._uni_i32(sp * sub_step)
                    ns1 = isa._uni_i32(
                        (ns0 + sub_step < n_subtiles_rt).select(
                            ns0 + sub_step, n_subtiles_rt
                        )
                    )
                else:
                    g2_idx = fx.Int32(-1)
        return

    total_m_tiles = isa._uni_i32(fx.Int32(exp_offs_ptr[fx.Int32(cfg.num_experts_loc)]))
    sub_step, n_splits, total_work_c2 = _choose_subtile_split(
        total_m_tiles, n_subtiles_rt, gx_u, even_only=wide_n
    )
    w_id = fx.Int32(-1)
    if use_static_first_c2:
        w_id = _claim_first_active_expert(
            total_work_c2, active_wgs_per_xcd=active_wgs_per_xcd
        )
    else:
        w_id = _claim_next_active_expert(
            ctrl_slot_va,
            cl.CTRL_GEMM2_XCD_CUR_BASE
            + (win_idx_i32 & fx.Int32(cl.CTRL_MAX_WINS - 1)) * 256,
            total_work_c2,
            xcd,
            off_claim,
            wave,
            lane,
        )
    while w_id >= fx.Int32(0):
        t_m = isa._uni_i32(fx.Int32(fx.Uint32(w_id) // fx.Uint32(n_splits)))
        sp = isa._uni_i32(fx.Int32(fx.Uint32(w_id) % fx.Uint32(n_splits)))
        ns0 = isa._uni_i32(sp * sub_step)
        ns1 = isa._uni_i32(ns0 + sub_step)
        e_idx = _find_expert_for_tile(exp_offs_ptr, cfg.num_experts_loc, t_m)
        r0_m = t_m * fx.Int32(BM_total)
        _process_tile_c2(
            e_idx, r0_m, r0_m + fx.Int32(BM_total), n_sub_start=ns0, n_sub_end=ns1
        )
        w_id = _claim_next_active_expert(
            ctrl_slot_va,
            cl.CTRL_GEMM2_XCD_CUR_BASE
            + (win_idx_i32 & fx.Int32(cl.CTRL_MAX_WINS - 1)) * 256,
            total_work_c2,
            xcd,
            off_claim,
            wave,
            lane,
            static_base_per_xcd=per_xcd_c2,
        )


@flyc.jit
def emit_gemm2_win_8w_body(
    lds_base_i32: fx.Int32,
    hq_va: fx.Int64,
    hss_va: fx.Int64,
    w2_va: fx.Int64,
    w2s_va: fx.Int64,
    sorted_ids_va: fx.Int64,
    sorted_weights_va: fx.Int64,
    sorted_eids_va: fx.Int64,
    exp_tile_offs_va: fx.Int64,
    active_exps_va: fx.Int64,
    num_active_exps_va: fx.Int64,
    route_dst_row_va: fx.Int64,
    p_out_va: fx.Int64,
    s8_out_va: fx.Int64,
    ctrl_va: fx.Int64,
    win_idx_i32: fx.Int32,
    col_off_i32: fx.Int32,
    m_partial_rows_i32: fx.Int32,
    t_valid_i32: fx.Int32,
    *,
    cfg: Gemm2Config,
    publish_win_ready: bool = True,
    h_from_lds: bool = False,
    h_lds_off_i32: fx.Int32 | int = 0,
    hss_lds_off_i32: fx.Int32 | int = 0,
    s_tile_i32: fx.Int32 | int | None = None,
    expert_id_i32: fx.Int32 | int | None = None,
    active_wg_pred: fx.Boolean | bool = True,
    wg_limit_per_xcd: fx.Int32 | int | None = None,
    use_g2_mgroup_tab: bool = False,
    g2_mgroup_tab_va: fx.Int64 | int = 0,
    total_g2_tiles_va: fx.Int64 | int = 0,
    bd_win_i32: fx.Int32 | int | None = None,
    active_wgs_per_xcd: fx.Int32 | int | None = None,
    h_aux: int = isa.AUX_SC1,
    hrdy_epoch_va: fx.Int64 | int | None = None,
    epoch_i32: fx.Int32 | int | None = None,
    err_va: fx.Int64 | int | None = None,
    direct_comb_me_va: fx.Int64 | int = 0,
    peer_direct_comb_tab_va: fx.Int64 | int = 0,
    direct_comb_slot_bytes: fx.Int64 | int = 0,
    direct_comb_s8_off: fx.Int64 | int = 0,
    direct_comb_orig_row_off: fx.Int64 | int = 0,
    l_rows_i32: fx.Int32 | int = 0,
    t_global_i32: fx.Int32 | None = None,
) -> None:
    """Emit 1x8-wave GEMM2 window body (Mode C1, C2, or C3)."""
    _ = sorted_eids_va
    mode = _validate_cfg(cfg)
    tid = fx.Int32(gpu.thread_id("x"))

    def _run_body() -> None:
        num_act_ptr = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), num_active_exps_va
        )
        num_active_exps_i32 = isa._uni_i32(fx.Int32(num_act_ptr[fx.Int32(0)]))

        if num_active_exps_i32 > fx.Int32(0):
            if const_expr(mode == "short_k_w2_stat" and not h_from_lds):
                _emit_mode_c1(
                    lds_base_i32,
                    hq_va,
                    hss_va,
                    w2_va,
                    w2s_va,
                    sorted_ids_va,
                    sorted_weights_va,
                    exp_tile_offs_va,
                    active_exps_va,
                    num_active_exps_i32,
                    route_dst_row_va,
                    p_out_va,
                    s8_out_va,
                    ctrl_va,
                    win_idx_i32,
                    col_off_i32,
                    m_partial_rows_i32,
                    t_valid_i32,
                    cfg=cfg,
                    h_from_lds=h_from_lds,
                    h_lds_off_i32=fx.Int32(h_lds_off_i32),
                    hss_lds_off_i32=fx.Int32(hss_lds_off_i32),
                    bd_win_i32=bd_win_i32,
                    active_wgs_per_xcd=active_wgs_per_xcd,
                    h_aux=h_aux,
                    hrdy_epoch_va=hrdy_epoch_va,
                    epoch_i32=epoch_i32,
                    err_va=err_va,
                    use_g2_mgroup_tab=use_g2_mgroup_tab,
                    g2_mgroup_tab_va=g2_mgroup_tab_va,
                    total_g2_tiles_va=total_g2_tiles_va,
                )
            else:
                _emit_mode_c2_or_c3(
                    lds_base_i32,
                    hq_va,
                    hss_va,
                    w2_va,
                    w2s_va,
                    sorted_ids_va,
                    sorted_weights_va,
                    exp_tile_offs_va,
                    active_exps_va,
                    num_active_exps_i32,
                    route_dst_row_va,
                    p_out_va,
                    s8_out_va,
                    ctrl_va,
                    win_idx_i32,
                    col_off_i32,
                    m_partial_rows_i32,
                    t_valid_i32,
                    cfg=cfg,
                    h_from_lds=h_from_lds,
                    h_lds_off_i32=fx.Int32(h_lds_off_i32),
                    hss_lds_off_i32=fx.Int32(hss_lds_off_i32),
                    s_tile_i32=s_tile_i32,
                    expert_id_i32=expert_id_i32,
                    use_g2_mgroup_tab=use_g2_mgroup_tab,
                    g2_mgroup_tab_va=g2_mgroup_tab_va,
                    total_g2_tiles_va=total_g2_tiles_va,
                    bd_win_i32=bd_win_i32,
                    active_wgs_per_xcd=active_wgs_per_xcd,
                    h_aux=h_aux,
                    hrdy_epoch_va=hrdy_epoch_va,
                    epoch_i32=epoch_i32,
                    err_va=err_va,
                    direct_comb_me_va=direct_comb_me_va,
                    peer_direct_comb_tab_va=peer_direct_comb_tab_va,
                    direct_comb_slot_bytes=direct_comb_slot_bytes,
                    direct_comb_s8_off=direct_comb_s8_off,
                    direct_comb_orig_row_off=direct_comb_orig_row_off,
                    l_rows_i32=l_rows_i32,
                    t_global_i32=t_global_i32,
                )

        if const_expr(publish_win_ready):
            isa.wait_vmcnt_barrier(0)
            if tid == fx.Int32(0):
                win_ready_va = ctrl_va + fx.Int64(
                    (cl.CTRL_WIN_READY_BASE + win_idx_i32) * 4
                )
                isa.agent_atomic_add_i32(win_ready_va, fx.Int32(1))

    if const_expr(wg_limit_per_xcd is not None):
        slot_in_xcd = fx.Int32(gpu.block_id("x")) // fx.Int32(cl.XCD_COUNT)
        limit_pred = slot_in_xcd < fx.Int32(wg_limit_per_xcd)
        wg_active = (
            limit_pred
            if const_expr(isinstance(active_wg_pred, bool) and active_wg_pred)
            else (limit_pred & active_wg_pred)
        )
        if wg_active:
            _run_body()
    elif const_expr(isinstance(active_wg_pred, bool)):
        if const_expr(active_wg_pred):
            _run_body()
    else:
        if active_wg_pred:
            _run_body()


@flyc.jit
def emit_gemm2_single_tile_lds_8w(
    lds_base_i32: fx.Int32,
    lds_hq_off_i32: fx.Int32,
    lds_hss_off_i32: fx.Int32,
    w2_va: fx.Int64,
    w2s_va: fx.Int64,
    sorted_ids_va: fx.Int64,
    sorted_weights_va: fx.Int64,
    route_dst_row_va: fx.Int64,
    p_out_va: fx.Int64,
    s8_out_va: fx.Int64,
    s_tile_i32: fx.Int32,
    expert_id_i32: fx.Int32,
    m_partial_rows_i32: fx.Int32,
    t_valid_i32: fx.Int32,
    *,
    cfg: Gemm2Config,
    col_off_i32: fx.Int32 | int = 0,
) -> None:
    """Mode C3 single-tile helper: sweep bd_win (e.g. full model_dim) for (expert_id_i32, s_tile_i32)
    whose (hq, hss) are already staged in LDS at (lds_hq_off_i32, lds_hss_off_i32)."""
    _validate_cfg(cfg)
    _emit_mode_c2_or_c3(
        lds_base_i32,
        fx.Int64(0),
        fx.Int64(0),
        w2_va,
        w2s_va,
        sorted_ids_va,
        sorted_weights_va,
        fx.Int64(0),
        fx.Int64(0),
        fx.Int32(1),
        route_dst_row_va,
        p_out_va,
        s8_out_va,
        fx.Int64(0),
        fx.Int32(0),
        fx.Int32(col_off_i32),
        m_partial_rows_i32,
        t_valid_i32,
        cfg=cfg,
        h_from_lds=True,
        h_lds_off_i32=lds_hq_off_i32,
        hss_lds_off_i32=lds_hss_off_i32,
        s_tile_i32=s_tile_i32,
        expert_id_i32=expert_id_i32,
    )


@flyc.jit
def emit_gemm2_persistent_wins_8w(
    lds_base_i32: fx.Int32,
    hq_va: fx.Int64,
    hss_va: fx.Int64,
    w2_va: fx.Int64,
    w2s_va: fx.Int64,
    sorted_ids_va: fx.Int64,
    sorted_weights_va: fx.Int64,
    sorted_eids_va: fx.Int64,
    exp_tile_offs_va: fx.Int64,
    active_exps_va: fx.Int64,
    num_active_exps_va: fx.Int64,
    route_dst_row_va: fx.Int64,
    p_out_0_va: fx.Int64,
    p_out_1_va: fx.Int64,
    s8_out_0_va: fx.Int64,
    s8_out_1_va: fx.Int64,
    ctrl_slot_va: fx.Int64,
    n_win_i32: fx.Int32,
    m_partial_rows_i32: fx.Int32,
    t_valid_i32: fx.Int32,
    k_gemm2_i32: fx.Int32,
    *,
    cfg: Gemm2Config,
    active_wg_pred: fx.Boolean | bool = True,
    use_g2_mgroup_tab: bool = False,
    g2_mgroup_tab_va: fx.Int64 | int = 0,
    total_g2_tiles_va: fx.Int64 | int = 0,
    win_widths: tuple[int, ...] | None = None,
    start_win: int = 0,
    h_aux: int = isa.AUX_SC1,
    hrdy_epoch_va: fx.Int64 | int | None = None,
    epoch_i32: fx.Int32 | int | None = None,
    err_va: fx.Int64 | int | None = None,
    trace_phases: bool = False,
    trace_pt_va: fx.Int64 | int = 0,
) -> None:
    """Persistent Phase-2 GEMM2 window loop for a subset of WGs per XCD (slot_in_xcd < k_gemm2_i32).

    Loops w = 0 .. n_win_i32 - 1, waiting on CTRL_SLOT_CREDITS_BASE + (w & 1) * 32
    when w >= 2, and atomically incrementing CTRL_WIN_READY_BASE + w as each of
    the k_gemm2_i32 * 8 producer WGs finishes window w.
    """
    _validate_cfg(cfg)
    tid = fx.Int32(gpu.thread_id("x"))
    err_va_i64 = fx.Int64(0) if err_va is None else fx.Int64(err_va)
    slot_in_xcd = fx.Int32(gpu.block_id("x")) // fx.Int32(cl.XCD_COUNT)
    limit_pred = slot_in_xcd < k_gemm2_i32
    is_prod = (
        limit_pred
        if const_expr(isinstance(active_wg_pred, bool) and active_wg_pred)
        else (limit_pred & active_wg_pred)
    )
    if is_prod:

        def _pt_prod(slot_idx: int) -> None:
            if const_expr(trace_phases):  # noqa: SIM102
                if tid == fx.Int32(0):
                    ts = isa.s_memrealtime()
                    pt64 = fx.Int64(trace_pt_va)
                    if fx.Int32(gpu.block_id("x")) == fx.Int32(0):
                        isa.agent_st_u64(pt64 + fx.Int64(slot_idx * 8), ts)
                    isa.agent_atomic_max_u64(
                        pt64 + fx.Int64((2 * 64 + slot_idx) * 8), ts
                    )

        _pt_prod(6)
        w = fx.Int32(start_win)
        while w < n_win_i32:
            if const_expr(cfg.wait_g1_done_before_w1):  # noqa: SIM102
                if w == fx.Int32(1):
                    _wait_g1_done(ctrl_slot_va, cfg.n_prod_g1, err_va_i64, tid)
                    _pt_prod(8)
            if w >= fx.Int32(2):
                if tid == fx.Int32(0):
                    cred_slot = w & fx.Int32(1)
                    cred_va = ctrl_slot_va + fx.Int64(
                        (cl.CTRL_SLOT_CREDITS_BASE + cred_slot * fx.Int32(32)) * 4
                    )
                    need_cred = w.shrui(fx.Int32(1))
                    while isa.agent_ld_u32(cred_va) < need_cred:
                        pass
                isa.s_barrier()
                if w == fx.Int32(2):
                    _pt_prod(10)
            is_even = (w & fx.Int32(1)) == fx.Int32(0)
            p_win_va = is_even.select(p_out_0_va, p_out_1_va)
            s8_win_va = is_even.select(s8_out_0_va, s8_out_1_va)
            if const_expr(win_widths is None or len(set(win_widths)) == 1):
                col_off_w = w * fx.Int32(cfg.bd_win)
                bd_w = fx.Int32(cfg.bd_win)
            else:
                col_off_w = fx.Int32(0)
                bd_w = fx.Int32(win_widths[0])
                cur_off = 0
                for wi, w_val in enumerate(win_widths):
                    is_w = w == fx.Int32(wi)
                    col_off_w = is_w.select(fx.Int32(cur_off), col_off_w)
                    bd_w = is_w.select(fx.Int32(w_val), bd_w)
                    cur_off += w_val
            eff_wgs_per_xcd = (w == fx.Int32(0)).select(
                fx.Int32(cl.CUS_PER_XCD), k_gemm2_i32
            )
            emit_gemm2_win_8w_body(
                lds_base_i32,
                hq_va,
                hss_va,
                w2_va,
                w2s_va,
                sorted_ids_va,
                sorted_weights_va,
                sorted_eids_va,
                exp_tile_offs_va,
                active_exps_va,
                num_active_exps_va,
                route_dst_row_va,
                p_win_va,
                s8_win_va,
                ctrl_slot_va,
                w,
                col_off_w,
                m_partial_rows_i32,
                t_valid_i32,
                cfg=cfg,
                publish_win_ready=True,
                bd_win_i32=bd_w,
                use_g2_mgroup_tab=use_g2_mgroup_tab,
                g2_mgroup_tab_va=g2_mgroup_tab_va,
                total_g2_tiles_va=total_g2_tiles_va,
                active_wgs_per_xcd=eff_wgs_per_xcd,
                h_aux=h_aux,
                hrdy_epoch_va=hrdy_epoch_va,
                epoch_i32=epoch_i32,
                err_va=err_va,
            )
            if w == fx.Int32(0):
                _pt_prod(7)
            elif w == fx.Int32(1):
                _pt_prod(9)
            elif w == fx.Int32(2):
                _pt_prod(11)
            w = w + fx.Int32(1)


def compile_gemm2_8w(cfg: Gemm2Config):
    """Compile standalone 1x8-wave GEMM2 window kernel for unit testing & ISA/VGPR verification."""
    mode = _validate_cfg(cfg)
    lds_bytes = compute_lds_bytes(cfg)
    lds_dwords = lds_bytes // 4
    kname = (
        f"gm_gemm2_{mode}_d{cfg.model_dim}_i{cfg.inter_dim_loc}"
        f"_bd{cfg.bd_win}_{cfg.h_dtype}{cfg.w2_dtype}_{cfg.p_dtype}"
        f"_bm{cfg.bm_total}_{cfg.mfma_shape}_cp{int(cfg.compact_partials)}"
    )

    @flyc.kernel(name=kname, known_block_size=[cl.BLOCK_THREADS, 1, 1])
    def gemm2_kernel(
        hq: fx.Tensor,
        hss: fx.Tensor,
        w2: fx.Tensor,
        w2s: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_weights: fx.Tensor,
        sorted_eids: fx.Tensor,
        exp_tile_offs: fx.Tensor,
        active_exps: fx.Tensor,
        num_active_exps: fx.Tensor,
        route_dst_row: fx.Tensor,
        p_out: fx.Tensor,
        s8_out: fx.Tensor,
        ctrl: fx.Tensor,
        win_idx: fx.Int32,
        col_off: fx.Int32,
        m_partial_rows: fx.Int32,
        t_valid: fx.Int32,
        epoch: fx.Int32,
    ):
        @fx.struct
        class SharedArena:
            buf: fx.Array[fx.Int32, lds_dwords]

        lds = (
            fx.SharedAllocator()
            .allocate(SharedArena)
            .buf.peek()
            .view(fx.make_layout(lds_dwords, 1))
        )
        lds_base = fx.Int32(ptrtoint(fx.get_iter(lds)))

        slot_off = (epoch & fx.Int32(1)) * fx.Int32(cl.CTRL_WORDS_PER_SLOT * 4)
        ctrl_slot_va = fx.Int64(ptrtoint(fx.get_iter(ctrl))) + fx.Int64(slot_off)
        route_va = (
            fx.Int64(ptrtoint(fx.get_iter(route_dst_row)))
            if const_expr(cfg.compact_partials)
            else fx.Int64(0)
        )
        s8_va = (
            fx.Int64(ptrtoint(fx.get_iter(s8_out)))
            if const_expr(cfg.p_dtype == "fp8")
            else fx.Int64(0)
        )

        emit_gemm2_win_8w_body(
            lds_base,
            fx.Int64(ptrtoint(fx.get_iter(hq))),
            fx.Int64(ptrtoint(fx.get_iter(hss))),
            fx.Int64(ptrtoint(fx.get_iter(w2))),
            fx.Int64(ptrtoint(fx.get_iter(w2s))),
            fx.Int64(ptrtoint(fx.get_iter(sorted_ids))),
            fx.Int64(ptrtoint(fx.get_iter(sorted_weights))),
            fx.Int64(ptrtoint(fx.get_iter(sorted_eids))),
            fx.Int64(ptrtoint(fx.get_iter(exp_tile_offs))),
            fx.Int64(ptrtoint(fx.get_iter(active_exps))),
            fx.Int64(ptrtoint(fx.get_iter(num_active_exps))),
            route_va,
            fx.Int64(ptrtoint(fx.get_iter(p_out))),
            s8_va,
            ctrl_slot_va,
            win_idx,
            col_off,
            m_partial_rows,
            t_valid,
            cfg=cfg,
            publish_win_ready=True,
            h_aux=isa.AUX_NONE,
        )

    @flyc.jit
    def launch_gemm2(
        hq: fx.Tensor,
        hss: fx.Tensor,
        w2: fx.Tensor,
        w2s: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_weights: fx.Tensor,
        sorted_eids: fx.Tensor,
        exp_tile_offs: fx.Tensor,
        active_exps: fx.Tensor,
        num_active_exps: fx.Tensor,
        route_dst_row: fx.Tensor,
        p_out: fx.Tensor,
        s8_out: fx.Tensor,
        ctrl: fx.Tensor,
        win_idx: fx.Int32,
        col_off: fx.Int32,
        m_partial_rows: fx.Int32,
        t_valid: fx.Int32,
        epoch: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        gemm2_kernel(
            hq,
            hss,
            w2,
            w2s,
            sorted_ids,
            sorted_weights,
            sorted_eids,
            exp_tile_offs,
            active_exps,
            num_active_exps,
            route_dst_row,
            p_out,
            s8_out,
            ctrl,
            win_idx,
            col_off,
            m_partial_rows,
            t_valid,
            epoch,
        ).launch(grid=(cl.NUM_CUS, 1, 1), block=(cl.BLOCK_THREADS, 1, 1), stream=stream)

    return isa.fast_launcher(launch_gemm2)
