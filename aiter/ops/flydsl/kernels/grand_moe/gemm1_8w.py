# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Work Package B: 1x8-wave (512 threads, agpr=0) GEMM1 + Activation + MX Quant."""

from __future__ import annotations

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import act as _act
from aiter.ops.flydsl.kernels.grand_moe import common_isa as isa
from aiter.ops.flydsl.kernels.grand_moe import ctrl_layout as cl
from aiter.ops.flydsl.kernels.grand_moe import sdma_device as sdma


@dataclass(frozen=True)
class Gemm1Config:
    model_dim: int  # D in {2048,2560,3584,4096,5120,6144,7168,8192}
    inter_dim_loc: int  # I_loc (% 64 == 0, in [64, 3072])
    num_experts_loc: int  # E_loc = E_total // ep_size
    a_dtype: str = "fp8"  # "fp4" | "fp8"
    w1_dtype: str = "fp4"  # "fp4" | "fp8"
    h_dtype: str = "fp4"  # "fp4" | "fp8"
    act: str = "situ_glu"  # "silu_glu" | "situ_glu" | "clamped_swiglu" | "silu_clamped"
    tile_mode: str = "auto"  # "auto" | "l2_sweep" | "m2_nt1" | "m4_nt1" | "small_m"
    mfma_shape: str = "16x16x128"  # "16x16x128"
    is_guinterleave: bool = False
    keep_h_in_lds: bool = False
    disp_group_sync: bool = False
    experts_per_disp_group: int = 16
    world: int = 8
    hss_preshuffled: bool = True


def resolve_tile_params(cfg: Gemm1Config) -> dict:
    """Resolve (BM_total, BN_I, w1_aux, tile_mode) for a Gemm1Config."""
    if cfg.model_dim % 512 != 0:
        raise ValueError(f"model_dim={cfg.model_dim} must be divisible by 512")
    if cfg.inter_dim_loc % 64 != 0 or not (64 <= cfg.inter_dim_loc <= 3072):
        raise ValueError(
            f"inter_dim_loc={cfg.inter_dim_loc} must be a multiple of 64 in [64, 3072]"
        )
    if cfg.a_dtype not in ("fp4", "fp8"):
        raise ValueError(f"Unsupported a_dtype={cfg.a_dtype}")
    if cfg.w1_dtype not in ("fp4", "fp8"):
        raise ValueError(f"Unsupported w1_dtype={cfg.w1_dtype}")
    if cfg.h_dtype not in ("fp4", "fp8"):
        raise ValueError(f"Unsupported h_dtype={cfg.h_dtype}")
    if cfg.mfma_shape != "16x16x128":
        raise ValueError(
            f"Unsupported mfma_shape={cfg.mfma_shape}; only '16x16x128' is supported"
        )

    mode = cfg.tile_mode
    if mode == "auto":
        if cfg.keep_h_in_lds:
            mode = "small_m"
        elif cfg.inter_dim_loc <= 384:
            mode = "l2_sweep"
        else:
            mode = "m2_nt1"

    is_a8w8 = cfg.a_dtype == "fp8" and cfg.w1_dtype == "fp8"
    if mode == "l2_sweep":
        bm_total = 64
        if is_a8w8:
            bn_i = 192 if cfg.inter_dim_loc == 384 else min(cfg.inter_dim_loc, 256)
        else:
            bn_i = min(cfg.inter_dim_loc, 384)
        w1_aux = isa.AUX_SC0
    elif mode == "l2_sweep_192":
        bm_total = 64
        bn_i = min(cfg.inter_dim_loc, 192)
        w1_aux = isa.AUX_SC0
    elif mode == "m2_nt1":
        bm_total = 128
        bn_i = min(cfg.inter_dim_loc, 192)
        w1_aux = isa.AUX_SC0
    elif mode == "m4_nt1":
        bm_total = 256
        bn_i = min(cfg.inter_dim_loc, 128)
        w1_aux = isa.AUX_NT
    elif mode == "small_m":
        bm_total = 32
        if is_a8w8:
            bn_i = 192 if cfg.inter_dim_loc == 384 else min(cfg.inter_dim_loc, 256)
        else:
            bn_i = min(cfg.inter_dim_loc, 384)
        w1_aux = isa.AUX_NONE if is_a8w8 else isa.AUX_NT
    else:
        raise ValueError(f"Unsupported tile_mode={cfg.tile_mode}")

    return {
        "tile_mode": mode,
        "bm_total": bm_total,
        "bn_i": bn_i,
        "w1_aux": w1_aux,
    }


def _resolve_kloop_lds_plan(cfg: Gemm1Config) -> dict:
    """Resolve K-loop stage count (2 or 3) and XS preload strategy within MAX_LDS_BYTES."""
    tp = resolve_tile_params(cfg)
    bm_total = tp["bm_total"]
    bm_half = bm_total // 2
    bn_i = tp["bn_i"]
    bk = 128
    kh_x = bk if cfg.a_dtype == "fp8" else bk // 2
    kh_w = bk if cfg.w1_dtype == "fp8" else bk // 2

    sx_stage_bytes = bm_total * kh_x
    sw_stage_bytes = 2 * bn_i * kh_w
    stage_bytes = sx_stage_bytes + sw_stage_bytes

    xs_dma_calls = max(1, (bm_half + 63) // 64)
    xs_chunks_16b = cfg.model_dim // 512
    xs_preload_bytes = 2 * xs_dma_calls * xs_chunks_16b * 1024
    xs_grp_bytes = max(bm_half, 64) * 16
    xs_stream_bytes = 2 * 2 * xs_grp_bytes

    n_tiles_i = bn_i // 16
    uniform_dma = n_tiles_i % 4 == 0

    w_stages = 2
    xs_in_reg = False
    if not cfg.keep_h_in_lds:
        if (
            uniform_dma
            and xs_preload_bytes <= 24576
            and (3 * stage_bytes + xs_preload_bytes) <= cl.MAX_LDS_BYTES
        ):
            k_stages = 3
            w_stages = 3
            full_xs_preload = True
            s_xs_bytes = xs_preload_bytes
        elif (
            uniform_dma
            and (3 * stage_bytes + xs_stream_bytes) <= cl.MAX_LDS_BYTES
        ):
            k_stages = 3
            w_stages = 3
            full_xs_preload = False
            s_xs_bytes = xs_stream_bytes
        elif (
            uniform_dma
            and bm_half <= 64
            and cfg.w1_dtype != "fp8"
            and (2 * sx_stage_bytes + 3 * sw_stage_bytes) <= cl.MAX_LDS_BYTES
        ):
            k_stages = 2
            w_stages = 3
            full_xs_preload = False
            xs_in_reg = True
            s_xs_bytes = 0
        elif (
            xs_preload_bytes <= 24576
            and (2 * stage_bytes + xs_preload_bytes) <= cl.MAX_LDS_BYTES
        ):
            k_stages = 2
            w_stages = 2
            full_xs_preload = True
            s_xs_bytes = xs_preload_bytes
        else:
            k_stages = 2
            w_stages = 2
            full_xs_preload = False
            s_xs_bytes = xs_stream_bytes
    else:
        k_stages = 2
        w_stages = 2
        full_xs_preload = False
        s_xs_bytes = xs_stream_bytes

    return {
        "k_stages": k_stages,
        "w_stages": w_stages,
        "full_xs_preload": full_xs_preload,
        "xs_in_reg": xs_in_reg,
        "sx_stage_bytes": sx_stage_bytes,
        "sw_stage_bytes": sw_stage_bytes,
        "s_xs_bytes": s_xs_bytes,
        "xs_dma_calls": xs_dma_calls,
        "xs_chunks_16b": xs_chunks_16b,
        "xs_grp_bytes": xs_grp_bytes,
        "kloop_bytes": k_stages * sx_stage_bytes + w_stages * sw_stage_bytes + s_xs_bytes,
    }


def _resolve_claim_lds_plan(
    cfg: Gemm1Config, lds_plan: dict, epi_bytes: int
) -> tuple[int, bool]:
    """Return (claim_lds_off, claim_needs_post_barrier) for _claim_next_work."""
    base_bytes = max(lds_plan["kloop_bytes"], epi_bytes)
    total_bytes = compute_gemm1_lds_bytes(cfg)
    aligned_off = ((base_bytes + 15) // 16) * 16
    if total_bytes >= aligned_off + 16:
        return aligned_off, False
    off_sw0 = (
        lds_plan["s_xs_bytes"] + lds_plan["k_stages"] * lds_plan["sx_stage_bytes"]
    )
    stage2_sw_off = off_sw0 + 2 * lds_plan["sw_stage_bytes"]
    if lds_plan["w_stages"] >= 3 and stage2_sw_off >= epi_bytes:
        return stage2_sw_off, False
    return 0, True


def compute_gemm1_lds_bytes(cfg: Gemm1Config) -> int:
    """Compute peak LDS bytes required by emit_gemm1_8w_body."""
    tp = resolve_tile_params(cfg)
    bm_total = tp["bm_total"]
    bn_i = tp["bn_i"]
    plan = _resolve_kloop_lds_plan(cfg)
    kloop_bytes = plan["kloop_bytes"]

    # Epilogue arena: [h_f32 (BM_total * (BN_I + 4) * 4) | hss_lds (BM_total * (BN_I // 32))]
    epi_bytes = bm_total * (bn_i + 4) * 4 + bm_total * (bn_i // 32)
    base_bytes = max(kloop_bytes, epi_bytes)

    # Optional fused LDS-H output area (survives across N_SLICES)
    if cfg.keep_h_in_lds:
        h_row_bytes = (
            cfg.inter_dim_loc if cfg.h_dtype == "fp8" else cfg.inter_dim_loc // 2
        )
        sn8_d = ((cfg.inter_dim_loc // 32) + 7) // 8
        h_bytes = bm_total * h_row_bytes + ((bm_total + 31) // 32) * sn8_d * 256
        return base_bytes + h_bytes
    # Reserve 16B dedicated non-aliasing work-claim slot when it does not exceed
    # MAX_LDS_BYTES or cross the 2-WG/CU half-LDS boundary.
    aligned_claim = ((base_bytes + 15) // 16) * 16 + 16
    half_lds = cl.MAX_LDS_BYTES // 2
    if aligned_claim <= cl.MAX_LDS_BYTES and not (
        base_bytes <= half_lds < aligned_claim
    ):
        return aligned_claim
    return base_bytes


def build_expert_tile_metadata(
    sorted_expert_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    num_experts_loc: int,
    block_m: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build (expert_tile_offs, active_experts, num_active_exps) on GPU without host sync."""
    device = sorted_expert_ids.device
    num_tiles = sorted_expert_ids.numel()
    # Each entry in sorted_expert_ids corresponds to a block_m-row tile.
    # Valid tiles are ceil(num_valid_ids / block_m).
    valid_tiles = (
        num_valid_ids.reshape(-1)[0].to(torch.int64) + block_m - 1
    ) // block_m
    tile_idx = torch.arange(num_tiles, device=device, dtype=torch.int64)
    in_range = tile_idx < valid_tiles
    eids = sorted_expert_ids.to(torch.int64)
    valid_mask = in_range & (eids >= 0) & (eids < num_experts_loc)

    counts = torch.zeros(num_experts_loc, device=device, dtype=torch.int32)
    ones = valid_mask.to(torch.int32)
    safe_eids = torch.where(valid_mask, eids, torch.zeros_like(eids))
    counts.scatter_add_(0, safe_eids, ones)

    expert_tile_offs = torch.zeros(
        num_experts_loc + 1, device=device, dtype=torch.int32
    )
    expert_tile_offs[1:] = torch.cumsum(counts, dim=0, dtype=torch.int32)

    active_mask = counts > 0
    active_experts = torch.zeros(num_experts_loc, device=device, dtype=torch.int32)
    num_active = active_mask.sum(dtype=torch.int32).reshape(1)
    # Compact active expert IDs using stable argsort on (~active_mask)
    order = torch.argsort((~active_mask).to(torch.int32), stable=True)
    active_experts = torch.where(
        torch.arange(num_experts_loc, device=device, dtype=torch.int32) < num_active[0],
        order.to(torch.int32),
        torch.zeros(num_experts_loc, device=device, dtype=torch.int32),
    )
    return expert_tile_offs, active_experts, num_active


def _lds_ptr_i8(lds_base_i32: fx.Int32, off_i32: fx.Int32):
    ptr_ty = fx.PointerType.get(T.i8, fx.AddressSpace.Shared)
    return fx.to_llvm_ptr(fx.inttoptr(ptr_ty, fx.Int32(lds_base_i32 + off_i32)))


def _lds_ld_i32(lds_base_i32: fx.Int32, byte_off_i32: fx.Int32) -> fx.Int32:
    ptr_ty = fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 4)
    ptr = fx.inttoptr(ptr_ty, fx.Int32(lds_base_i32 + byte_off_i32))
    return fx.Int32(fx.ptr_load(ptr, result_type=T.i32))


def _lds_ld_u8(lds_base_i32: fx.Int32, byte_off_i32: fx.Int32) -> fx.Int32:
    ptr_ty = fx.PointerType.get(T.i8, fx.AddressSpace.Shared, 1)
    ptr = fx.inttoptr(ptr_ty, fx.Int32(lds_base_i32 + byte_off_i32))
    b = fx.ptr_load(ptr, result_type=T.i8)
    return fx.Int32(fx.Uint8(b))


def _lds_ld_v4i32(lds_base_i32: fx.Int32, byte_off_i32: fx.Int32) -> fx.Vector:
    ptr_ty = fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 16)
    ptr = fx.inttoptr(ptr_ty, fx.Int32(lds_base_i32 + byte_off_i32))
    return fx.Vector(fx.ptr_load(ptr, result_type=T.vec(4, T.i32)))


def _lds_ld_v4f32(lds_base_i32: fx.Int32, byte_off_i32: fx.Int32) -> fx.Vector:
    ptr_ty = fx.PointerType.get(T.f32, fx.AddressSpace.Shared, 16)
    ptr = fx.inttoptr(ptr_ty, fx.Int32(lds_base_i32 + byte_off_i32))
    return fx.Vector(fx.ptr_load(ptr, result_type=T.vec(4, T.f32)))


def _lds_ld_f32(lds_base_i32: fx.Int32, byte_off_i32: fx.Int32) -> fx.Float32:
    ptr_ty = fx.PointerType.get(T.f32, fx.AddressSpace.Shared, 4)
    ptr = fx.inttoptr(ptr_ty, fx.Int32(lds_base_i32 + byte_off_i32))
    return fx.Float32(fx.ptr_load(ptr, result_type=T.f32))


def _lds_st_f32(
    lds_base_i32: fx.Int32, byte_off_i32: fx.Int32, val: fx.Float32
) -> None:
    ptr_ty = fx.PointerType.get(T.f32, fx.AddressSpace.Shared, 4)
    ptr = fx.inttoptr(ptr_ty, fx.Int32(lds_base_i32 + byte_off_i32))
    fx.ptr_store(fx.Float32(val), ptr)


def _lds_st_v4f32(
    lds_base_i32: fx.Int32, byte_off_i32: fx.Int32, vals: list[fx.Float32]
) -> None:
    ptr_ty = fx.PointerType.get(T.f32, fx.AddressSpace.Shared, 16)
    ptr = fx.inttoptr(ptr_ty, fx.Int32(lds_base_i32 + byte_off_i32))
    fx.ptr_store(fx.Vector.from_elements(vals, fx.Float32), ptr)


def _lds_st_i32(lds_base_i32: fx.Int32, byte_off_i32: fx.Int32, val: fx.Int32) -> None:
    ptr_ty = fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 4)
    ptr = fx.inttoptr(ptr_ty, fx.Int32(lds_base_i32 + byte_off_i32))
    fx.ptr_store(fx.Int32(val), ptr)


def _lds_st_i8(lds_base_i32: fx.Int32, byte_off_i32: fx.Int32, val: fx.Int32) -> None:
    ptr_ty = fx.PointerType.get(T.i8, fx.AddressSpace.Shared, 1)
    ptr = fx.inttoptr(ptr_ty, fx.Int32(lds_base_i32 + byte_off_i32))
    fx.ptr_store(fx.Int8(val & fx.Int32(0xFF)), ptr)


def _lds_swizzle_x(row: fx.Int32, a_dtype: str) -> fx.Int32:
    if const_expr(a_dtype == "fp8"):
        return (row & fx.Int32(7)) << fx.Int32(4)
    return (row & fx.Int32(6)) << fx.Int32(3)


def _g_i32_ld(addr_i64: fx.Int64) -> fx.Int32:
    return fx.Int32(
        fx.ptr_load(
            fx.inttoptr(
                fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
                fx.Int64(addr_i64),
            ),
            result_type=T.i32,
        )
    )


def _buf_store_i16(
    val_i32: fx.Int32,
    rsrc,
    voff_i32: fx.Int32,
    soff_i32: fx.Int32 | int = 0,
    *,
    aux: int = isa.AUX_NONE,
) -> None:
    rocdl.raw_ptr_buffer_store(
        fx.Int16(val_i32 & fx.Int32(0xFFFF)).ir_value(),
        rsrc,
        fx.Int32(voff_i32).ir_value(),
        fx.Int32(soff_i32).ir_value(),
        aux=isa._attr_i32(aux),
    )


@flyc.jit
def emit_gemm1_8w_body(
    lds_base_i32: fx.Int32,
    xq_va: fx.Int64,
    xs_va: fx.Int64,
    w1_va: fx.Int64,
    w1s_va: fx.Int64,
    sorted_ids_va: fx.Int64,
    sorted_eids_va: fx.Int64,
    mgroup_tab_va: fx.Int64,
    total_m_tiles_va: fx.Int64,
    hq_va: fx.Int64,
    hss_va: fx.Int64,
    ctrl_va: fx.Int64,
    ipc_me_va: fx.Int64,
    err_va: fx.Int64,
    t_in_i32: fx.Int32,
    max_tiles_i32: fx.Int32,
    rank_i32: fx.Int32,
    epoch_i32: fx.Int32,
    situ_beta1: fx.Float32,
    situ_beta2: fx.Float32,
    clamp_limit: fx.Float32,
    *,
    cfg: Gemm1Config,
) -> None:
    del sorted_eids_va
    tp = resolve_tile_params(cfg)
    BM_TOTAL = tp["bm_total"]
    BM_HALF = BM_TOTAL // 2
    BN_I = tp["bn_i"]
    W1_AUX = tp["w1_aux"]

    D = cfg.model_dim
    I_LOC = cfg.inter_dim_loc
    E_LOC = cfg.num_experts_loc
    A_FP8 = cfg.a_dtype == "fp8"
    W_FP8 = cfg.w1_dtype == "fp8"
    H_FP8 = cfg.h_dtype == "fp8"

    BK = 128
    K_STEPS = D // BK
    KH_X = BK if A_FP8 else BK // 2
    KH_W = BK if W_FP8 else BK // 2
    A_ROW_BYTES = D if A_FP8 else D // 2
    XS_ROW_BYTES = D // 32
    W1_ROW_BYTES = D if W_FP8 else D // 2
    W1_EXP_BYTES = 2 * I_LOC * W1_ROW_BYTES
    W1S_K_PAD8 = ((D // 32 + 7) // 8) * 8
    W1S_EXP_BYTES = (2 * I_LOC) * W1S_K_PAD8

    N_SLICES = (I_LOC + BN_I - 1) // BN_I
    NR = BN_I // 64  # number of 16-col tiles per wave in a 4-wave group
    M_CHUNKS = BM_HALF // 16

    H_ROW_BYTES = I_LOC if H_FP8 else I_LOC // 2
    SN8_D = ((I_LOC // 32) + 7) // 8
    HSS_CHUNK_DW = SN8_D * 64

    # LDS partition: [SXS | SX | SW] so SXS and SX remain completely under 64 KiB
    lds_plan = _resolve_kloop_lds_plan(cfg)
    K_STAGES = lds_plan["k_stages"]
    W_STAGES = lds_plan["w_stages"]
    FULL_XS_PRELOAD = lds_plan["full_xs_preload"]
    XS_IN_REG = lds_plan["xs_in_reg"]
    XS_CHUNKS_16B = lds_plan["xs_chunks_16b"]
    OFF_SXS0 = 0
    OFF_SX0 = lds_plan["s_xs_bytes"]
    SX_STAGE_BYTES = lds_plan["sx_stage_bytes"]
    OFF_SW0 = OFF_SX0 + K_STAGES * SX_STAGE_BYTES
    SW_STAGE_BYTES = lds_plan["sw_stage_bytes"]
    XS_GRP_BYTES = lds_plan["xs_grp_bytes"]
    SXS_STAGE_BYTES = 2 * XS_GRP_BYTES

    # Epilogue LDS partition: [h_f32 | hss_lds]
    EPI_STRIDE_F32 = BN_I + 4
    OFF_HSS_LDS = BM_TOTAL * EPI_STRIDE_F32 * 4
    N_GRP32 = BN_I // 32
    EPI_BYTES = OFF_HSS_LDS + BM_TOTAL * N_GRP32
    CLAIM_LDS_OFF, CLAIM_NEEDS_POST_BARRIER = _resolve_claim_lds_plan(
        cfg, lds_plan, EPI_BYTES
    )

    tid = fx.Int32(fx.thread_idx.x)
    lds_base_i32 = isa._uni_i32(lds_base_i32)
    wave = isa._uni_i32(tid >> fx.Int32(6))
    lane = tid & fx.Int32(63)
    grp = wave >> fx.Int32(2)  # 0 or 1
    w_in_grp = wave & fx.Int32(3)  # 0..3
    lane_div_16 = lane >> fx.Int32(4)
    lane_mod_16 = lane & fx.Int32(15)

    # Early exit if 0 active m-groups (1 scalar load, 0 loops)
    total_m_tiles = isa._uni_i32(isa.agent_ld_u32(total_m_tiles_va))
    total_work = total_m_tiles * fx.Int32(N_SLICES)

    claim_lds_off = fx.Int32(CLAIM_LDS_OFF)
    xq_rsrc = isa.buf_rsrc(xq_va, fx.Int64(t_in_i32) * fx.Int64(A_ROW_BYTES))

    def _claim_next_work() -> fx.Int32:
        if (wave == fx.Int32(7)) & (lane == fx.Int32(0)):
            got = fx.Int32(-1)
            slot_base = (epoch_i32 & fx.Int32(1)) * fx.Int32(cl.CTRL_WORDS_PER_SLOT)
            xcd = isa.hw_xcc_id()
            if const_expr(N_SLICES == 1):
                q = total_work // fx.Int32(cl.XCD_COUNT)
                rem = total_work & fx.Int32(cl.XCD_COUNT - 1)
                d = fx.Int32(0)
                while (d < fx.Int32(cl.XCD_COUNT)) & (got < fx.Int32(0)):
                    cur_xcd = (xcd + d) & fx.Int32(cl.XCD_COUNT - 1)
                    xcd_start = cur_xcd * q + (cur_xcd < rem).select(cur_xcd, rem)
                    xcd_len = q + (cur_xcd < rem).select(fx.Int32(1), fx.Int32(0))
                    cur_addr = ctrl_va + (
                        fx.Int64(slot_base)
                        + fx.Int64(cl.CTRL_GEMM1_XCD_CUR_BASE)
                        + fx.Int64(cur_xcd) * fx.Int64(32)
                    ) * fx.Int64(4)
                    off = isa.agent_atomic_add_i32(cur_addr, fx.Int32(1))
                    if off < xcd_len:
                        got = xcd_start + off
                    d = d + fx.Int32(1)
            else:
                qm = total_m_tiles // fx.Int32(cl.XCD_COUNT)
                rm = total_m_tiles & fx.Int32(cl.XCD_COUNT - 1)
                d = fx.Int32(0)
                while (d < fx.Int32(cl.XCD_COUNT)) & (got < fx.Int32(0)):
                    cur_xcd = (xcd + d) & fx.Int32(cl.XCD_COUNT - 1)
                    xcd_m_start = cur_xcd * qm + (cur_xcd < rm).select(cur_xcd, rm)
                    xcd_m_len = qm + (cur_xcd < rm).select(fx.Int32(1), fx.Int32(0))
                    xcd_len = xcd_m_len * fx.Int32(N_SLICES)
                    cur_addr = ctrl_va + (
                        fx.Int64(slot_base)
                        + fx.Int64(cl.CTRL_GEMM1_XCD_CUR_BASE)
                        + fx.Int64(cur_xcd) * fx.Int64(32)
                    ) * fx.Int64(4)
                    off = isa.agent_atomic_add_i32(cur_addr, fx.Int32(1))
                    if off < xcd_len:
                        wgs_per_xcd = (
                            (cl.NUM_CUS * 2) // cl.XCD_COUNT
                            if compute_gemm1_lds_bytes(cfg) <= (cl.MAX_LDS_BYTES // 2)
                            else cl.NUM_CUS // cl.XCD_COUNT
                        )
                        chunk_m = max(1, wgs_per_xcd // N_SLICES)
                        full_chunks = xcd_m_len // fx.Int32(chunk_m)
                        full_work = full_chunks * fx.Int32(chunk_m * N_SLICES)
                        mt_loc = fx.Int32(0)
                        ns_loc = fx.Int32(0)
                        if off < full_work:
                            c_idx = off // fx.Int32(chunk_m * N_SLICES)
                            rem_c = off % fx.Int32(chunk_m * N_SLICES)
                            ns_loc = rem_c // fx.Int32(chunk_m)
                            mt_loc = (
                                xcd_m_start
                                + c_idx * fx.Int32(chunk_m)
                                + (rem_c % fx.Int32(chunk_m))
                            )
                        else:
                            tail_m = xcd_m_len - full_chunks * fx.Int32(chunk_m)
                            rem_t = off - full_work
                            ns_loc = rem_t // tail_m
                            mt_loc = (
                                xcd_m_start
                                + full_chunks * fx.Int32(chunk_m)
                                + (rem_t % tail_m)
                            )
                        got = (mt_loc << fx.Int32(8)) | ns_loc
                    d = d + fx.Int32(1)
            _lds_st_i32(lds_base_i32, claim_lds_off, got)
        isa.s_barrier()
        wid = isa._uni_i32(_lds_ld_i32(lds_base_i32, claim_lds_off))
        if const_expr(CLAIM_NEEDS_POST_BARRIER):
            isa.s_barrier()
        return wid

    lanes_per_row_x = KH_X // 16
    rows_per_dma_x = 64 // lanes_per_row_x
    x_dma_calls = max(1, (BM_HALF + 4 * rows_per_dma_x - 1) // (4 * rows_per_dma_x))
    xs_dma_calls = max(1, (BM_HALF + 63) // 64)
    W1_TILE16_BYTES = W1_ROW_BYTES * 16
    W1_KSTEP_BYTES = 2048 if W_FP8 else 1024
    N_TILES_I = BN_I // 16
    W1_HALF_BYTES = N_TILES_I * KH_W * 16

    work_id = fx.Int32(-1)
    if total_m_tiles > fx.Int32(0):
        work_id = _claim_next_work()
    last_disp_grp = fx.Int32(-1)

    while work_id >= fx.Int32(0):
        m_tile = work_id if const_expr(N_SLICES == 1) else (work_id >> fx.Int32(8))
        n_slice_tile_base = (
            fx.Int32(0)
            if const_expr(N_SLICES == 1)
            else (work_id & fx.Int32(0xFF)) * fx.Int32(BN_I // 16)
        )

        # O(1) lookup of (e, m_row, row_end) from flat mgroup_tab[m_tile, 4] (coherent via AUX_SC1)
        mg_base = mgroup_tab_va + fx.Int64(m_tile) * fx.Int64(16)
        e = isa._uni_i32(isa.agent_ld_u32(mg_base))
        m_row = isa._uni_i32(isa.agent_ld_u32(mg_base + fx.Int64(4)))
        row_end = isa._uni_i32(isa.agent_ld_u32(mg_base + fx.Int64(8)))

        if (e >= fx.Int32(0)) & (e < fx.Int32(E_LOC)):
            m_pack = ((m_row >> fx.Int32(5)) & fx.Int32(0xFFFF)) | (
                (row_end >> fx.Int32(5)) << fx.Int32(16)
            )
            if const_expr(cfg.disp_group_sync and cfg.world > 1):
                disp_grp = e // fx.Int32(cfg.experts_per_disp_group)
                if disp_grp != last_disp_grp:
                    if wave == fx.Int32(0):
                        sdma.wait_ipc_flags_sys(
                            ipc_me_va,
                            cl.PH_DISP_DATA,
                            disp_grp,
                            rank_i32,
                            epoch_i32,
                            cfg.world,
                            lane,
                            err_va,
                        )
                    isa.s_barrier()
                    last_disp_grp = disp_grp

            # 64-bit per-expert weight base addresses (safe for > 4 GiB weights)
            w1_rsrc = isa.buf_rsrc(
                w1_va + fx.Int64(e) * fx.Int64(W1_EXP_BYTES), W1_EXP_BYTES
            )
            w1s_rsrc = isa.buf_rsrc(
                w1s_va + fx.Int64(e) * fx.Int64(W1S_EXP_BYTES), W1S_EXP_BYTES
            )

            # Resolve M-rows for this wave's 4-wave group (BM_HALF rows)
            # Pack uniform 16-row MFMA-group validity into one SGPR bitmask
            m_half_base = m_row + grp * fx.Int32(BM_HALF)
            if const_expr(BM_HALF <= 64):
                # Single coalesced sorted_ids load per wave feeds row_valid_mask, xs_voffs, and x_voffs
                r_abs_l = m_half_base + lane
                in_half_l = (lane < fx.Int32(BM_HALF)) & (r_abs_l < row_end)
                safe_rl = in_half_l.select(r_abs_l, fx.Int32(0))
                sid_l = _g_i32_ld(sorted_ids_va + fx.Int64(safe_rl) * fx.Int64(4))
                tok_l = sid_l & fx.Int32(0xFFFFFF)
                ok_l = in_half_l & (tok_l < t_in_i32)
                ok_ballot = fx.Int64(rocdl.ballot(fx.Int64.ir_type, ok_l.ir_value()))
                row_valid_mask = fx.Int32(0)
                for gi in range_constexpr(M_CHUNKS):
                    chunk_b = (ok_ballot >> fx.Int64(gi * 16)) & fx.Int64(0xFFFF)
                    bit = (chunk_b != fx.Int64(0)).select(
                        fx.Int32(1 << gi), fx.Int32(0)
                    )
                    row_valid_mask = row_valid_mask | isa._uni_i32(bit)

                tok_or_neg1 = ok_l.select(tok_l, fx.Int32(-1))
                x_voffs: list[fx.Int32] = []
                for dc in range_constexpr(x_dma_calls):
                    row_in_half = (fx.Int32(dc * 4) + w_in_grp) * fx.Int32(
                        rows_per_dma_x
                    ) + (lane // fx.Int32(lanes_per_row_x))
                    in_half_x = row_in_half < fx.Int32(BM_HALF)
                    safe_r = in_half_x.select(row_in_half, fx.Int32(0))
                    tok_x = fx.Int32(
                        rocdl.ds_bpermute(
                            T.i32,
                            (safe_r << fx.Int32(2)).ir_value(),
                            tok_or_neg1.ir_value(),
                        )
                    )
                    ok_x = in_half_x & (tok_x >= fx.Int32(0))
                    swz = _lds_swizzle_x(safe_r, cfg.a_dtype)
                    col_x = ((lane % fx.Int32(lanes_per_row_x)) * fx.Int32(16)) ^ swz
                    voff = ok_x.select(
                        tok_x * fx.Int32(A_ROW_BYTES) + col_x,
                        fx.Int32(cl.DROP_OFF),
                    )
                    x_voffs.append(voff)

                xs_voffs: list[fx.Int32] = [
                    ok_l.select(tok_l * fx.Int32(XS_ROW_BYTES), fx.Int32(cl.DROP_OFF))
                ]
                xs_reg_voffs: list[fx.Int32] = []
                if const_expr(XS_IN_REG):
                    for gi in range_constexpr(M_CHUNKS):
                        row_gi = fx.Int32(gi * 16) + lane_mod_16
                        tok_gi = fx.Int32(
                            rocdl.ds_bpermute(
                                T.i32,
                                (row_gi << fx.Int32(2)).ir_value(),
                                tok_or_neg1.ir_value(),
                            )
                        )
                        ok_gi = tok_gi >= fx.Int32(0)
                        xs_reg_voffs.append(
                            ok_gi.select(
                                tok_gi * fx.Int32(XS_ROW_BYTES),
                                fx.Int32(cl.DROP_OFF),
                            )
                        )
            else:
                xs_reg_voffs: list[fx.Int32] = []
                row_valid_mask = fx.Int32(0)
                for gi in range_constexpr(M_CHUNKS):
                    r_probe = m_half_base + fx.Int32(gi * 16) + (lane & fx.Int32(15))
                    in_exp_p = r_probe < row_end
                    safe_rp = in_exp_p.select(r_probe, fx.Int32(0))
                    sid_p = _g_i32_ld(sorted_ids_va + fx.Int64(safe_rp) * fx.Int64(4))
                    tok_p = sid_p & fx.Int32(0xFFFFFF)
                    v_p = in_exp_p & (tok_p < t_in_i32)
                    any_v = fx.Int64(rocdl.ballot(fx.Int64.ir_type, v_p.ir_value()))
                    bit = (any_v != fx.Int64(0)).select(fx.Int32(1 << gi), fx.Int32(0))
                    row_valid_mask = row_valid_mask | isa._uni_i32(bit)

                x_voffs: list[fx.Int32] = []
                for dc in range_constexpr(x_dma_calls):
                    row_in_half = (fx.Int32(dc * 4) + w_in_grp) * fx.Int32(
                        rows_per_dma_x
                    ) + (lane // fx.Int32(lanes_per_row_x))
                    r_abs = m_half_base + row_in_half
                    in_half = (row_in_half < fx.Int32(BM_HALF)) & (r_abs < row_end)
                    safe_r_abs = in_half.select(r_abs, fx.Int32(0))
                    sid = _g_i32_ld(
                        sorted_ids_va + fx.Int64(safe_r_abs) * fx.Int64(4)
                    )
                    tok = sid & fx.Int32(0xFFFFFF)
                    ok = in_half & (tok < t_in_i32)
                    safe_r = in_half.select(row_in_half, fx.Int32(0))
                    swz = _lds_swizzle_x(safe_r, cfg.a_dtype)
                    col_x = ((lane % fx.Int32(lanes_per_row_x)) * fx.Int32(16)) ^ swz
                    voff = ok.select(
                        tok * fx.Int32(A_ROW_BYTES) + col_x,
                        fx.Int32(cl.DROP_OFF),
                    )
                    x_voffs.append(voff)

                # Precompute XS gather voffsets (16B = 4 K-steps per row, 64 rows per DMA)
                xs_voffs: list[fx.Int32] = []
                for xc in range_constexpr(xs_dma_calls):
                    r_in_half = fx.Int32(xc * 64) + lane
                    r_abs = m_half_base + r_in_half
                    in_half = (r_in_half < fx.Int32(BM_HALF)) & (r_abs < row_end)
                    safe_r_abs = in_half.select(r_abs, fx.Int32(0))
                    sid = _g_i32_ld(
                        sorted_ids_va + fx.Int64(safe_r_abs) * fx.Int64(4)
                    )
                    tok = sid & fx.Int32(0xFFFFFF)
                    ok = in_half & (tok < t_in_i32)
                    xs_voffs.append(
                        ok.select(
                            tok * fx.Int32(XS_ROW_BYTES), fx.Int32(cl.DROP_OFF)
                        )
                    )

            # Helper: issue X + XS + W1 DMA for a given k_step into stage slot

            def _issue_x_dma(
                k_step: fx.Int32,
                slot_i: fx.Int32 | int,
                *,
                unconditional: bool = False,
            ) -> None:
                lds_base_s = fx.Int32(lds_base_i32 + OFF_SX0) + fx.Int32(
                    slot_i
                ) * fx.Int32(SX_STAGE_BYTES)
                soff_x = k_step * fx.Int32(KH_X)
                for dc in range_constexpr(x_dma_calls):
                    r_w = (fx.Int32(dc * 4) + w_in_grp) * fx.Int32(rows_per_dma_x)
                    need_r_chk = (dc * 4 + 3) * rows_per_dma_x >= BM_HALF

                    def _emit_x_one(rw=r_w, dc_c=dc) -> None:
                        x_lds_off = grp * fx.Int32(BM_HALF * KH_X) + (
                            fx.Int32(dc_c * 4) + w_in_grp
                        ) * fx.Int32(rows_per_dma_x * KH_X)
                        if const_expr(unconditional):
                            # Unconditional issue for uniform per-wave vmcnt; DROP_OFF drops OOB rows in HW
                            isa.buf_dma_lds_16b(
                                lds_base_s + x_lds_off,
                                xq_rsrc,
                                x_voffs[dc_c],  # noqa: B023
                                soff_x,
                                uniform_lds=True,
                                aux=isa.AUX_SC0,
                            )
                        else:
                            gi_w = rw >> fx.Int32(4)
                            if (
                                row_valid_mask & (fx.Int32(1) << gi_w)  # noqa: B023
                            ) != fx.Int32(0):
                                isa.buf_dma_lds_16b(
                                    lds_base_s + x_lds_off,
                                    xq_rsrc,
                                    x_voffs[dc_c],  # noqa: B023
                                    soff_x,
                                    uniform_lds=True,
                                    aux=isa.AUX_SC0,
                                )

                    if const_expr(need_r_chk):
                        if r_w < fx.Int32(BM_HALF):
                            _emit_x_one()
                    else:
                        _emit_x_one()

            def _preload_all_xs() -> None:
                xs_rsrc = isa.buf_rsrc(
                    xs_va, fx.Int64(t_in_i32) * fx.Int64(XS_ROW_BYTES)
                )
                lds_base_s = fx.Int32(lds_base_i32 + OFF_SXS0)
                n_kc_passes = (XS_CHUNKS_16B + 3) // 4
                for kp in range_constexpr(n_kc_passes):
                    kc = fx.Int32(kp * 4) + w_in_grp
                    need_kc_chk = (kp * 4 + 3) >= XS_CHUNKS_16B

                    def _emit_kc(kc_v=kc) -> None:
                        soff_xs = kc_v * fx.Int32(16)
                        for xc in range_constexpr(xs_dma_calls):
                            xs_lds_off = (
                                grp * fx.Int32(XS_CHUNKS_16B * xs_dma_calls * 1024)
                                + (kc_v * fx.Int32(xs_dma_calls) + fx.Int32(xc))
                                * fx.Int32(1024)
                            )
                            isa.buf_dma_lds_16b(
                                lds_base_s + xs_lds_off,
                                xs_rsrc,
                                xs_voffs[xc],  # noqa: B023
                                soff_xs,
                                uniform_lds=True,
                                aux=isa.AUX_NONE,
                            )

                    if const_expr(need_kc_chk):
                        if kc < fx.Int32(XS_CHUNKS_16B):
                            _emit_kc()
                    else:
                        _emit_kc()

            def _issue_xs_dma(k_chunk4: fx.Int32, slot_i: fx.Int32) -> None:
                xs_rsrc = isa.buf_rsrc(
                    xs_va, fx.Int64(t_in_i32) * fx.Int64(XS_ROW_BYTES)
                )
                lds_base_s = fx.Int32(lds_base_i32 + OFF_SXS0) + slot_i * fx.Int32(
                    SXS_STAGE_BYTES
                )
                soff_xs = k_chunk4 * fx.Int32(16)
                for xc in range_constexpr(xs_dma_calls):
                    # Only wave xc of each group issues this 64-row DMA
                    if w_in_grp == fx.Int32(xc):
                        xs_lds_off = grp * fx.Int32(XS_GRP_BYTES) + fx.Int32(xc * 1024)
                        isa.buf_dma_lds_16b(
                            lds_base_s + xs_lds_off,
                            xs_rsrc,
                            xs_voffs[xc],  # noqa: B023
                            soff_xs,
                            uniform_lds=True,
                            aux=isa.AUX_NONE,
                        )

            def _issue_w1_dma_grp(
                k_step: fx.Int32,
                slot_i: fx.Int32 | int,
                my_grp: fx.Int32,
                pass_start: int = 0,
                pass_end: int | None = None,
            ) -> None:
                lds_base_s = (
                    fx.Int32(lds_base_i32 + OFF_SW0)
                    + fx.Int32(slot_i) * fx.Int32(SW_STAGE_BYTES)
                    + my_grp * fx.Int32(W1_HALF_BYTES)
                )
                soff_k = k_step * fx.Int32(W1_KSTEP_BYTES)
                # 4 waves in my_grp share N_TILES_I 16-row tiles
                n_passes = (N_TILES_I + 3) // 4
                p_end = n_passes if pass_end is None else min(pass_end, n_passes)
                if const_expr(pass_start >= p_end):
                    return
                w1_step_bytes = 4 * W1_TILE16_BYTES * (2 if cfg.is_guinterleave else 1)
                if const_expr(cfg.is_guinterleave):
                    n_tb = n_slice_tile_base + w_in_grp  # noqa: B023
                    base_tile_0 = (n_tb * fx.Int32(2) + my_grp) * fx.Int32(
                        W1_TILE16_BYTES
                    )
                else:
                    base_tile_0 = (
                        my_grp * fx.Int32(I_LOC // 16)
                        + n_slice_tile_base  # noqa: B023
                        + w_in_grp
                    ) * fx.Int32(W1_TILE16_BYTES)
                for np in range_constexpr(pass_start, p_end):
                    t_local = fx.Int32(np * 4) + w_in_grp
                    need_t_chk = (np * 4 + 3) >= N_TILES_I

                    def _emit_w1_tile(t_loc=t_local, np_c=np) -> None:
                        n_tile_g = n_slice_tile_base + t_loc  # noqa: B023
                        need_i_chk = (I_LOC % BN_I) != 0
                        in_i = (
                            (n_tile_g < fx.Int32(I_LOC // 16))
                            if const_expr(need_i_chk)
                            else None
                        )
                        lds_tile_off = t_loc * fx.Int32(16 * KH_W)
                        lane_off = lane * fx.Int32(16) + fx.Int32(np_c * w1_step_bytes)
                        if const_expr(W_FP8):
                            for kh in range_constexpr(2):
                                raw_voff = base_tile_0 + lane_off + fx.Int32(kh * 1024)
                                voff = (
                                    in_i.select(raw_voff, fx.Int32(cl.DROP_OFF))
                                    if const_expr(need_i_chk)
                                    else raw_voff
                                )
                                isa.buf_dma_lds_16b(
                                    lds_base_s + lds_tile_off + fx.Int32(kh * 1024),
                                    w1_rsrc,  # noqa: B023
                                    voff,
                                    soff_k,
                                    uniform_lds=True,
                                    aux=W1_AUX,
                                )
                        else:
                            raw_voff = base_tile_0 + lane_off
                            voff = (
                                in_i.select(raw_voff, fx.Int32(cl.DROP_OFF))
                                if const_expr(need_i_chk)
                                else raw_voff
                            )
                            isa.buf_dma_lds_16b(
                                lds_base_s + lds_tile_off,
                                w1_rsrc,  # noqa: B023
                                voff,
                                soff_k,
                                uniform_lds=True,
                                aux=W1_AUX,
                            )

                    if const_expr(need_t_chk):
                        if t_local < fx.Int32(N_TILES_I):
                            _emit_w1_tile()
                    else:
                        _emit_w1_tile()

            def _load_w1_scales(
                k_step: fx.Int32,
                idx_start: int = 0,
                idx_end: int | None = None,
            ) -> tuple[list[fx.Int32], list[fx.Int32]]:
                # Returns (ws_gate, ws_up) for this wave's NR tiles (or a slice [idx_start, idx_end)).
                # When not guinterleave and NR is even, each i32 holds both (j even, j odd).
                k256 = k_step >> fx.Int32(1)
                n_k256 = W1S_K_PAD8 // 8
                soff_s = k256 * fx.Int32(256)
                sg: list[fx.Int32] = []
                su: list[fx.Int32] = []
                n_sb = n_slice_tile_base  # noqa: B023
                if const_expr((not cfg.is_guinterleave) and (NR % 2 == 0)):
                    n_tot = NR // 2
                    i_end = n_tot if idx_end is None else min(idx_end, n_tot)
                    if const_expr(idx_start < i_end):
                        n32_0 = (n_sb + w_in_grp * fx.Int32(NR)) >> fx.Int32(1)
                        voff_0 = n32_0 * fx.Int32(n_k256 * 256) + lane * fx.Int32(4)
                        for j2 in range_constexpr(idx_start, i_end):
                            n_tile_g = n_sb + w_in_grp * fx.Int32(NR) + fx.Int32(j2 * 2)
                            in_i = n_tile_g < fx.Int32(I_LOC // 16)
                            raw_g = voff_0 + fx.Int32(j2 * n_k256 * 256)
                            raw_u = raw_g + fx.Int32((I_LOC // 32) * n_k256 * 256)
                            off_g = (
                                in_i.select(raw_g, fx.Int32(cl.DROP_OFF))
                                if const_expr((I_LOC % BN_I) != 0)
                                else raw_g
                            )
                            off_u = (
                                in_i.select(raw_u, fx.Int32(cl.DROP_OFF))
                                if const_expr((I_LOC % BN_I) != 0)
                                else raw_u
                            )
                            sg.append(
                                isa.buf_load_i32(
                                    w1s_rsrc,  # noqa: B023
                                    off_g,
                                    soff_s,
                                    aux=isa.AUX_NONE,
                                )
                            )
                            su.append(
                                isa.buf_load_i32(
                                    w1s_rsrc,  # noqa: B023
                                    off_u,
                                    soff_s,
                                    aux=isa.AUX_NONE,
                                )
                            )
                elif const_expr(not cfg.is_guinterleave):
                    # Odd NR (e.g. NR=3): load only (NR//2)+1 unique dwords per gate/up
                    # without shifting/packing here so loads overlap the current MFMAs.
                    n_tot = (NR // 2) + 1
                    i_end = n_tot if idx_end is None else min(idx_end, n_tot)
                    if const_expr(idx_start < i_end):
                        need_i_chk = (I_LOC % BN_I) != 0
                        n32_0 = (n_sb + w_in_grp * fx.Int32(NR)) >> fx.Int32(1)
                        voff_0 = n32_0 * fx.Int32(n_k256 * 256) + lane * fx.Int32(4)
                        for d in range_constexpr(idx_start, i_end):
                            in_i = (
                                ((n32_0 + fx.Int32(d)) < fx.Int32(I_LOC // 32))
                                if const_expr(need_i_chk)
                                else None
                            )
                            raw_g = voff_0 + fx.Int32(d * n_k256 * 256)
                            raw_u = raw_g + fx.Int32((I_LOC // 32) * n_k256 * 256)
                            off_g = (
                                in_i.select(raw_g, fx.Int32(cl.DROP_OFF))
                                if const_expr(need_i_chk)
                                else raw_g
                            )
                            off_u = (
                                in_i.select(raw_u, fx.Int32(cl.DROP_OFF))
                                if const_expr(need_i_chk)
                                else raw_u
                            )
                            sg.append(
                                isa.buf_load_i32(
                                    w1s_rsrc,  # noqa: B023
                                    off_g,
                                    soff_s,
                                    aux=isa.AUX_NONE,
                                )
                            )
                            su.append(
                                isa.buf_load_i32(
                                    w1s_rsrc,  # noqa: B023
                                    off_u,
                                    soff_s,
                                    aux=isa.AUX_NONE,
                                )
                            )
                else:
                    n_tot = NR
                    i_end = n_tot if idx_end is None else min(idx_end, n_tot)
                    if const_expr(idx_start < i_end):
                        need_i_chk = (I_LOC % BN_I) != 0
                        for j in range_constexpr(idx_start, i_end):
                            n_tile_g = n_sb + w_in_grp * fx.Int32(NR) + fx.Int32(j)
                            in_i = (
                                (n_tile_g < fx.Int32(I_LOC // 16))
                                if const_expr(need_i_chk)
                                else None
                            )
                            raw_off = n_tile_g * fx.Int32(
                                n_k256 * 256
                            ) + lane * fx.Int32(4)
                            off = (
                                in_i.select(raw_off, fx.Int32(cl.DROP_OFF))
                                if const_expr(need_i_chk)
                                else raw_off
                            )
                            v = isa.buf_load_i32(
                                w1s_rsrc,  # noqa: B023
                                off,
                                soff_s,
                                aux=isa.AUX_NONE,
                            )
                            sg.append(v)
                            su.append(v)
                return sg, su

            def _pack_odd_w1_scales(
                raw_g: list[fx.Int32], raw_u: list[fx.Int32]
            ) -> tuple[list[fx.Int32], list[fx.Int32]]:
                if const_expr(cfg.is_guinterleave or (NR % 2 == 0)):
                    return raw_g, raw_u
                n_tile_0 = n_slice_tile_base + w_in_grp * fx.Int32(NR)  # noqa: B023
                is_odd = (n_tile_0 & fx.Int32(1)) != fx.Int32(0)
                sh = (n_tile_0 & fx.Int32(1)) * fx.Int32(8)
                mask02 = fx.Int32(0x00FF00FF)
                sg: list[fx.Int32] = []
                su: list[fx.Int32] = []
                for k2 in range_constexpr(NR // 2):
                    pg_odd = (
                        fx.Int32(fx.Uint32(raw_g[k2]) >> fx.Uint32(8)) & mask02
                    ) | ((raw_g[k2 + 1] & mask02) << fx.Int32(8))
                    pu_odd = (
                        fx.Int32(fx.Uint32(raw_u[k2]) >> fx.Uint32(8)) & mask02
                    ) | ((raw_u[k2 + 1] & mask02) << fx.Int32(8))
                    sg.append(is_odd.select(pg_odd, raw_g[k2]))
                    su.append(is_odd.select(pu_odd, raw_u[k2]))
                sg.append(fx.Int32(fx.Uint32(raw_g[NR // 2]) >> fx.Uint32(sh)))
                su.append(fx.Int32(fx.Uint32(raw_u[NR // 2]) >> fx.Uint32(sh)))
                return sg, su

            def _mfma_pair_in_tile(
                wg_f: fx.Vector,
                wu_f: fx.Vector,
                a_f: fx.Vector,
                acc_g_t,
                acc_u_t,
                ws_g_i: fx.Int32,
                ws_u_i: fx.Int32,
                xs_i: fx.Int32,
                n_odd: fx.Int32,
                k_half_c: int,
            ) -> None:
                if const_expr(cfg.is_guinterleave):
                    op_g = k_half_c * 2
                    op_u = k_half_c * 2 + 1
                    acc_g_t.store(
                        isa.mfma_scale_16x16x128(
                            wg_f,
                            a_f,
                            acc_g_t.load(),
                            ws_g_i,
                            xs_i,
                            w_fp8=W_FP8,
                            x_fp8=A_FP8,
                            opsel_w=op_g,
                            opsel_x=0,
                        )
                    )
                    acc_u_t.store(
                        isa.mfma_scale_16x16x128(
                            wu_f,
                            a_f,
                            acc_u_t.load(),
                            ws_u_i,
                            xs_i,
                            w_fp8=W_FP8,
                            x_fp8=A_FP8,
                            opsel_w=op_u,
                            opsel_x=0,
                        )
                    )
                else:
                    op0 = k_half_c * 2
                    op1 = k_half_c * 2 + 1
                    if n_odd == fx.Int32(0):
                        acc_g_t.store(
                            isa.mfma_scale_16x16x128(
                                wg_f,
                                a_f,
                                acc_g_t.load(),
                                ws_g_i,
                                xs_i,
                                w_fp8=W_FP8,
                                x_fp8=A_FP8,
                                opsel_w=op0,
                                opsel_x=0,
                            )
                        )
                        acc_u_t.store(
                            isa.mfma_scale_16x16x128(
                                wu_f,
                                a_f,
                                acc_u_t.load(),
                                ws_u_i,
                                xs_i,
                                w_fp8=W_FP8,
                                x_fp8=A_FP8,
                                opsel_w=op0,
                                opsel_x=0,
                            )
                        )
                    else:
                        acc_g_t.store(
                            isa.mfma_scale_16x16x128(
                                wg_f,
                                a_f,
                                acc_g_t.load(),
                                ws_g_i,
                                xs_i,
                                w_fp8=W_FP8,
                                x_fp8=A_FP8,
                                opsel_w=op1,
                                opsel_x=0,
                            )
                        )
                        acc_u_t.store(
                            isa.mfma_scale_16x16x128(
                                wu_f,
                                a_f,
                                acc_u_t.load(),
                                ws_u_i,
                                xs_i,
                                w_fp8=W_FP8,
                                x_fp8=A_FP8,
                                opsel_w=op1,
                                opsel_x=0,
                            )
                        )

            def _do_mfma_step(
                k_in_4: fx.Int32,
                k_half_c: int,
                slot_i: fx.Int32 | int,
                xs_slot_i: fx.Int32,
                acc_g,
                acc_u,
                ws_g: list[fx.Int32],
                ws_u: list[fx.Int32],
                *,
                branchless: bool = False,
                on_pre_wait=None,
                on_j_mid=None,
                vmem_per_j: tuple[int, ...] | None = None,
                use_sched_group: bool = False,
                slot_w_i: fx.Int32 | int | None = None,
                xs_vals_override: list[fx.Int32] | None = None,
            ) -> None:
                sx_base = fx.Int32(lds_base_i32 + OFF_SX0) + fx.Int32(
                    slot_i
                ) * fx.Int32(SX_STAGE_BYTES)
                sw_base = fx.Int32(lds_base_i32 + OFF_SW0) + fx.Int32(
                    slot_i if slot_w_i is None else slot_w_i
                ) * fx.Int32(SW_STAGE_BYTES)
                if const_expr(FULL_XS_PRELOAD):
                    sxs_base = (
                        fx.Int32(lds_base_i32 + OFF_SXS0)
                        + grp * fx.Int32(XS_CHUNKS_16B * xs_dma_calls * 1024)
                        + xs_slot_i * fx.Int32(xs_dma_calls * 1024)
                    )
                else:
                    sxs_base = fx.Int32(lds_base_i32 + OFF_SXS0) + xs_slot_i * fx.Int32(
                        SXS_STAGE_BYTES
                    )

                if const_expr(M_CHUNKS > 4):
                    if on_pre_wait is not None:
                        on_pre_wait()
                    if on_j_mid is not None:
                        for j_cb in range_constexpr(NR):
                            on_j_mid(j_cb)
                    # Large-M (e.g. m4_nt1: M_CHUNKS=8, NR=2): keep W1 tiles in regs
                    # and stream 1 M-chunk of X at a time (8 VGPRs vs 64 VGPRs).
                    wg_frags: list[fx.Vector] = []
                    wu_frags: list[fx.Vector] = []
                    for j in range_constexpr(NR):
                        t_local = w_in_grp * fx.Int32(NR) + fx.Int32(j)
                        g_off = sw_base + t_local * fx.Int32(16 * KH_W)
                        u_off = (
                            sw_base
                            + fx.Int32(W1_HALF_BYTES)
                            + t_local * fx.Int32(16 * KH_W)
                        )
                        if const_expr(W_FP8):
                            lo_off = lane_div_16 * fx.Int32(
                                256
                            ) + lane_mod_16 * fx.Int32(16)
                            hi_off = lo_off + fx.Int32(1024)
                            wg_frags.append(
                                _lds_ld_v4i32(g_off, lo_off).shuffle(
                                    _lds_ld_v4i32(g_off, hi_off), list(range(8))
                                )
                            )
                            wu_frags.append(
                                _lds_ld_v4i32(u_off, lo_off).shuffle(
                                    _lds_ld_v4i32(u_off, hi_off), list(range(8))
                                )
                            )
                        else:
                            c_off = lane_div_16 * fx.Int32(
                                256
                            ) + lane_mod_16 * fx.Int32(16)
                            wg_frags.append(_lds_ld_v4i32(g_off, c_off))
                            wu_frags.append(_lds_ld_v4i32(u_off, c_off))

                    rocdl.sched_barrier(0)
                    isa.s_setprio(1)
                    packed_ws = not cfg.is_guinterleave

                    def _mfma_gi(gi: int) -> None:
                        row_lds = fx.Int32(gi * 16) + lane_mod_16
                        row_grp_lds = grp * fx.Int32(BM_HALF) + row_lds
                        swz = _lds_swizzle_x(row_grp_lds, cfg.a_dtype)
                        row_off = sx_base + row_grp_lds * fx.Int32(KH_X)
                        if const_expr(A_FP8):
                            lo_c = (lane_div_16 * fx.Int32(16)) ^ swz
                            hi_c = (lane_div_16 * fx.Int32(16) + fx.Int32(64)) ^ swz
                            a_frag = _lds_ld_v4i32(row_off, lo_c).shuffle(
                                _lds_ld_v4i32(row_off, hi_c), list(range(8))
                            )
                        else:
                            c = (lane_div_16 * fx.Int32(16)) ^ swz
                            a_frag = _lds_ld_v4i32(row_off, c)
                        if const_expr(FULL_XS_PRELOAD):
                            xs_off = (
                                fx.Int32((gi >> 2) * 1024 + ((gi & 3) * 16) * 16)
                                + lane_mod_16 * fx.Int32(16)
                                + k_in_4 * fx.Int32(4)
                                + lane_div_16
                            )
                        else:
                            xs_off = (
                                grp * fx.Int32(XS_GRP_BYTES)
                                + row_lds * fx.Int32(16)
                                + k_in_4 * fx.Int32(4)
                                + lane_div_16
                            )
                        xs_val = _lds_ld_u8(sxs_base, xs_off)
                        for j in range_constexpr(NR):
                            ws_idx = j // 2 if packed_ws else j
                            op_g = k_half_c * 2 + ((j & 1) if packed_ws else 0)
                            op_u = k_half_c * 2 + (
                                1
                                if cfg.is_guinterleave
                                else ((j & 1) if packed_ws else 0)
                            )
                            acc_g[gi][j].store(
                                isa.mfma_scale_16x16x128(
                                    wg_frags[j],
                                    a_frag,
                                    acc_g[gi][j].load(),
                                    ws_g[ws_idx],
                                    xs_val,
                                    w_fp8=W_FP8,
                                    x_fp8=A_FP8,
                                    opsel_w=op_g,
                                    opsel_x=0,
                                )
                            )
                            acc_u[gi][j].store(
                                isa.mfma_scale_16x16x128(
                                    wu_frags[j],
                                    a_frag,
                                    acc_u[gi][j].load(),
                                    ws_u[ws_idx],
                                    xs_val,
                                    w_fp8=W_FP8,
                                    x_fp8=A_FP8,
                                    opsel_w=op_u,
                                    opsel_x=0,
                                )
                            )
                        rocdl.sched_barrier(0)

                    if const_expr(branchless):
                        for gi in range_constexpr(M_CHUNKS):
                            _mfma_gi(gi)
                    else:
                        for gi in range_constexpr(M_CHUNKS):
                            if (
                                row_valid_mask & fx.Int32(1 << gi)  # noqa: B023
                            ) != fx.Int32(0):
                                _mfma_gi(gi)
                    isa.s_setprio(0)
                    rocdl.sched_barrier(0)
                    isa.wait_lgkmcnt(0)
                else:
                    # Load X fragments & X scales from LDS upfront
                    a_frags: list[fx.Vector] = []
                    xs_vals: list[fx.Int32] = []
                    row_grp_base = grp * fx.Int32(BM_HALF) + lane_mod_16
                    swz = _lds_swizzle_x(row_grp_base, cfg.a_dtype)
                    sx_row0 = sx_base + row_grp_base * fx.Int32(KH_X)
                    if const_expr(A_FP8):
                        lo_c = (lane_div_16 * fx.Int32(16)) ^ swz
                        hi_c = (lane_div_16 * fx.Int32(16) + fx.Int32(64)) ^ swz
                        sx_lo_base = sx_row0 + lo_c
                        sx_hi_base = sx_row0 + hi_c
                    else:
                        c = (lane_div_16 * fx.Int32(16)) ^ swz
                        sx_c_base = sx_row0 + c

                    for gi in range_constexpr(M_CHUNKS):
                        gi_x_imm = fx.Int32(gi * 16 * KH_X)
                        if const_expr(A_FP8):
                            a_frags.append(
                                _lds_ld_v4i32(sx_lo_base, gi_x_imm).shuffle(
                                    _lds_ld_v4i32(sx_hi_base, gi_x_imm),
                                    list(range(8)),
                                )
                            )
                        else:
                            a_frags.append(_lds_ld_v4i32(sx_c_base, gi_x_imm))
                        if xs_vals_override is not None:
                            xs_vals.append(xs_vals_override[gi])
                        else:
                            row_lds = fx.Int32(gi * 16) + lane_mod_16
                            if const_expr(FULL_XS_PRELOAD):
                                xs_off = (
                                    fx.Int32((gi >> 2) * 1024 + ((gi & 3) * 16) * 16)
                                    + lane_mod_16 * fx.Int32(16)
                                    + k_in_4 * fx.Int32(4)
                                    + lane_div_16
                                )
                            else:
                                xs_off = (
                                    grp * fx.Int32(XS_GRP_BYTES)
                                    + row_lds * fx.Int32(16)
                                    + k_in_4 * fx.Int32(4)
                                    + lane_div_16
                                )
                            xs_vals.append(_lds_ld_u8(sxs_base, xs_off))

                    sw_grp_base = sw_base + w_in_grp * fx.Int32(NR * 16 * KH_W)
                    c_off = lane_div_16 * fx.Int32(256) + lane_mod_16 * fx.Int32(16)
                    sw_lane_base = sw_grp_base + c_off

                    def _load_w_pair(j_idx: int) -> tuple[fx.Vector, fx.Vector]:
                        g_imm = fx.Int32(j_idx * 16 * KH_W)
                        u_imm = fx.Int32(W1_HALF_BYTES + j_idx * 16 * KH_W)
                        if const_expr(W_FP8):
                            return (
                                _lds_ld_v4i32(sw_lane_base, g_imm).shuffle(
                                    _lds_ld_v4i32(
                                        sw_lane_base, g_imm + fx.Int32(1024)
                                    ),
                                    list(range(8)),
                                ),
                                _lds_ld_v4i32(sw_lane_base, u_imm).shuffle(
                                    _lds_ld_v4i32(
                                        sw_lane_base, u_imm + fx.Int32(1024)
                                    ),
                                    list(range(8)),
                                ),
                            )
                        return (
                            _lds_ld_v4i32(sw_lane_base, g_imm),
                            _lds_ld_v4i32(sw_lane_base, u_imm),
                        )

                    # Preload j=0 W1 pair alongside X/xs so a single lgkmcnt(0) drains step 0
                    wg_c, wu_c = _load_w_pair(0)
                    if on_pre_wait is not None:
                        rocdl.sched_barrier(0)
                        on_pre_wait()
                    isa.wait_lgkmcnt(0)
                    rocdl.sched_barrier(0)
                    isa.s_setprio(1)
                    packed_ws = not cfg.is_guinterleave

                    for j in range_constexpr(NR):
                        if const_expr(j + 1 < NR):
                            wg_nxt, wu_nxt = _load_w_pair(j + 1)
                        ws_idx = j // 2 if packed_ws else j
                        op_g = k_half_c * 2 + ((j & 1) if packed_ws else 0)
                        op_u = k_half_c * 2 + (
                            1
                            if cfg.is_guinterleave
                            else ((j & 1) if packed_ws else 0)
                        )
                        mid_gi = M_CHUNKS // 2 - 1
                        for gi in range_constexpr(M_CHUNKS):
                            if const_expr(branchless):
                                acc_g[gi][j].store(
                                    isa.mfma_scale_16x16x128(
                                        wg_c,
                                        a_frags[gi],
                                        acc_g[gi][j].load(),
                                        ws_g[ws_idx],
                                        xs_vals[gi],
                                        w_fp8=W_FP8,
                                        x_fp8=A_FP8,
                                        opsel_w=op_g,
                                        opsel_x=0,
                                    )
                                )
                                if const_expr(M_CHUNKS == 1) and on_j_mid is not None:
                                    on_j_mid(j)
                                acc_u[gi][j].store(
                                    isa.mfma_scale_16x16x128(
                                        wu_c,
                                        a_frags[gi],
                                        acc_u[gi][j].load(),
                                        ws_u[ws_idx],
                                        xs_vals[gi],
                                        w_fp8=W_FP8,
                                        x_fp8=A_FP8,
                                        opsel_w=op_u,
                                        opsel_x=0,
                                    )
                                )
                                if const_expr(M_CHUNKS > 1 and gi == mid_gi) and on_j_mid is not None:
                                    on_j_mid(j)
                            else:
                                if (
                                    row_valid_mask & fx.Int32(1 << gi)  # noqa: B023
                                ) != fx.Int32(0):
                                    acc_g[gi][j].store(
                                        isa.mfma_scale_16x16x128(
                                            wg_c,
                                            a_frags[gi],
                                            acc_g[gi][j].load(),
                                            ws_g[ws_idx],
                                            xs_vals[gi],
                                            w_fp8=W_FP8,
                                            x_fp8=A_FP8,
                                            opsel_w=op_g,
                                            opsel_x=0,
                                        )
                                    )
                                    acc_u[gi][j].store(
                                        isa.mfma_scale_16x16x128(
                                            wu_c,
                                            a_frags[gi],
                                            acc_u[gi][j].load(),
                                            ws_u[ws_idx],
                                            xs_vals[gi],
                                            w_fp8=W_FP8,
                                            x_fp8=A_FP8,
                                            opsel_w=op_u,
                                            opsel_x=0,
                                        )
                                    )
                                if const_expr(gi == max(mid_gi, 0)) and on_j_mid is not None:
                                    on_j_mid(j)
                        if const_expr(j + 1 < NR):
                            wg_c, wu_c = wg_nxt, wu_nxt

                    if const_expr(
                        branchless and use_sched_group and M_CHUNKS >= 2 and not W_FP8
                    ):
                        m_per_j = 2 * M_CHUNKS
                        for j in range_constexpr(NR):
                            nv = 0 if vmem_per_j is None else vmem_per_j[j]
                            if const_expr(j + 1 < NR):
                                rocdl.sched_dsrd(1)
                                rocdl.sched_mfma(1)
                                rocdl.sched_dsrd(1)
                                rocdl.sched_mfma(1)
                                rem_m = m_per_j - 2
                            else:
                                rem_m = m_per_j
                            if const_expr(nv > 0 and rem_m > 0):
                                for vi in range_constexpr(nv):
                                    m_s = (vi * rem_m) // nv
                                    m_e = ((vi + 1) * rem_m) // nv
                                    if const_expr(m_e > m_s):
                                        rocdl.sched_mfma(m_e - m_s)
                                    rocdl.sched_vmem(1)
                            elif const_expr(rem_m > 0):
                                rocdl.sched_mfma(rem_m)

                    isa.s_setprio(0)
                    rocdl.sched_barrier(0)
                    isa.wait_lgkmcnt(0)

            def _do_mfma_step_pp(
                k_in_4: fx.Int32,
                k_half_c: int,
                slot_i: fx.Int32 | int,
                xs_slot_i: fx.Int32,
                acc_g,
                acc_u,
                ws_g: list[fx.Int32],
                ws_u: list[fx.Int32],
                *,
                branchless: bool,
                dma_after: bool,
                on_pre=None,
                on_dma=None,
                slot_w_i: fx.Int32 | int | None = None,
                xs_vals_override: list[fx.Int32] | None = None,
            ) -> None:
                sx_base = fx.Int32(lds_base_i32 + OFF_SX0) + fx.Int32(
                    slot_i
                ) * fx.Int32(SX_STAGE_BYTES)
                if const_expr(FULL_XS_PRELOAD):
                    sxs_base = (
                        fx.Int32(lds_base_i32 + OFF_SXS0)
                        + grp * fx.Int32(XS_CHUNKS_16B * xs_dma_calls * 1024)
                        + xs_slot_i * fx.Int32(xs_dma_calls * 1024)
                    )
                else:
                    sxs_base = fx.Int32(lds_base_i32 + OFF_SXS0) + xs_slot_i * fx.Int32(
                        SXS_STAGE_BYTES
                    )
                w_slot = slot_i if slot_w_i is None else slot_w_i
                sw_base = fx.Int32(lds_base_i32 + OFF_SW0) + fx.Int32(
                    w_slot
                ) * fx.Int32(SW_STAGE_BYTES)

                row_grp_base = grp * fx.Int32(BM_HALF) + lane_mod_16
                swz = _lds_swizzle_x(row_grp_base, cfg.a_dtype)
                sx_row0 = sx_base + row_grp_base * fx.Int32(KH_X)
                if const_expr(A_FP8):
                    lo_c = (lane_div_16 * fx.Int32(16)) ^ swz
                    hi_c = (lane_div_16 * fx.Int32(16) + fx.Int32(64)) ^ swz
                    sx_lo_base = sx_row0 + lo_c
                    sx_hi_base = sx_row0 + hi_c
                else:
                    c_swz = (lane_div_16 * fx.Int32(16)) ^ swz
                    sx_c_base = sx_row0 + c_swz

                sw_grp_base = sw_base + w_in_grp * fx.Int32(NR * 16 * KH_W)
                c_off = lane_div_16 * fx.Int32(256) + lane_mod_16 * fx.Int32(16)
                sw_lane_base = sw_grp_base + c_off

                def _load_a_one(gi: int) -> tuple[fx.Vector, fx.Int32]:
                    gi_x_imm = fx.Int32(gi * 16 * KH_X)
                    if const_expr(A_FP8):
                        af = _lds_ld_v4i32(sx_lo_base, gi_x_imm).shuffle(
                            _lds_ld_v4i32(sx_hi_base, gi_x_imm),
                            list(range(8)),
                        )
                    else:
                        af = _lds_ld_v4i32(sx_c_base, gi_x_imm)
                    if const_expr(xs_vals_override is not None):
                        return af, xs_vals_override[gi]
                    row_lds = fx.Int32(gi * 16) + lane_mod_16
                    if const_expr(FULL_XS_PRELOAD):
                        xs_off = (
                            fx.Int32((gi >> 2) * 1024 + ((gi & 3) * 16) * 16)
                            + lane_mod_16 * fx.Int32(16)
                            + k_in_4 * fx.Int32(4)
                            + lane_div_16
                        )
                    else:
                        xs_off = (
                            grp * fx.Int32(XS_GRP_BYTES)
                            + row_lds * fx.Int32(16)
                            + k_in_4 * fx.Int32(4)
                            + lane_div_16
                        )
                    return af, _lds_ld_u8(sxs_base, xs_off)

                def _load_w_pair(j_idx: int) -> tuple[fx.Vector, fx.Vector]:
                    g_imm = fx.Int32(j_idx * 16 * KH_W)
                    u_imm = fx.Int32(W1_HALF_BYTES + j_idx * 16 * KH_W)
                    if const_expr(W_FP8):
                        return (
                            _lds_ld_v4i32(sw_lane_base, g_imm).shuffle(
                                _lds_ld_v4i32(sw_lane_base, g_imm + fx.Int32(1024)),
                                list(range(8)),
                            ),
                            _lds_ld_v4i32(sw_lane_base, u_imm).shuffle(
                                _lds_ld_v4i32(sw_lane_base, u_imm + fx.Int32(1024)),
                                list(range(8)),
                            ),
                        )
                    return (
                        _lds_ld_v4i32(sw_lane_base, g_imm),
                        _lds_ld_v4i32(sw_lane_base, u_imm),
                    )

                if const_expr((not dma_after) and (on_dma is not None)):
                    # grp == 1: issue VMEM DMAs + scales at prio=0 while grp == 0 runs MFMAs
                    on_dma()
                if const_expr(on_pre is not None):
                    on_pre()

                a_frags: list[fx.Vector] = []
                xs_vals: list[fx.Int32] = []
                for gi in range_constexpr(M_CHUNKS):
                    af, xv = _load_a_one(gi)
                    a_frags.append(af)
                    xs_vals.append(xv)
                wg_c, wu_c = _load_w_pair(0)
                isa.wait_lgkmcnt(0)
                rocdl.sched_barrier(0)
                isa.s_setprio(1)
                packed_ws = not cfg.is_guinterleave

                for j in range_constexpr(NR):
                    if const_expr(j + 1 < NR):
                        wg_nxt, wu_nxt = _load_w_pair(j + 1)
                    ws_idx = j // 2 if packed_ws else j
                    op_g = k_half_c * 2 + ((j & 1) if packed_ws else 0)
                    op_u = k_half_c * 2 + (
                        1 if cfg.is_guinterleave else ((j & 1) if packed_ws else 0)
                    )
                    for gi in range_constexpr(M_CHUNKS):
                        if const_expr(branchless):
                            acc_g[gi][j].store(
                                isa.mfma_scale_16x16x128(
                                    wg_c,
                                    a_frags[gi],
                                    acc_g[gi][j].load(),
                                    ws_g[ws_idx],
                                    xs_vals[gi],
                                    w_fp8=W_FP8,
                                    x_fp8=A_FP8,
                                    opsel_w=op_g,
                                    opsel_x=0,
                                )
                            )
                            acc_u[gi][j].store(
                                isa.mfma_scale_16x16x128(
                                    wu_c,
                                    a_frags[gi],
                                    acc_u[gi][j].load(),
                                    ws_u[ws_idx],
                                    xs_vals[gi],
                                    w_fp8=W_FP8,
                                    x_fp8=A_FP8,
                                    opsel_w=op_u,
                                    opsel_x=0,
                                )
                            )
                        else:
                            if (
                                row_valid_mask & fx.Int32(1 << gi)  # noqa: B023
                            ) != fx.Int32(0):
                                acc_g[gi][j].store(
                                    isa.mfma_scale_16x16x128(
                                        wg_c,
                                        a_frags[gi],
                                        acc_g[gi][j].load(),
                                        ws_g[ws_idx],
                                        xs_vals[gi],
                                        w_fp8=W_FP8,
                                        x_fp8=A_FP8,
                                        opsel_w=op_g,
                                        opsel_x=0,
                                    )
                                )
                                acc_u[gi][j].store(
                                    isa.mfma_scale_16x16x128(
                                        wu_c,
                                        a_frags[gi],
                                        acc_u[gi][j].load(),
                                        ws_u[ws_idx],
                                        xs_vals[gi],
                                        w_fp8=W_FP8,
                                        x_fp8=A_FP8,
                                        opsel_w=op_u,
                                        opsel_x=0,
                                    )
                                )
                    if const_expr(j + 1 < NR):
                        wg_c, wu_c = wg_nxt, wu_nxt

                if const_expr(branchless and M_CHUNKS >= 2 and not W_FP8):
                    m_per_j = 2 * M_CHUNKS
                    for j in range_constexpr(NR):
                        if const_expr(j + 1 < NR):
                            rocdl.sched_dsrd(1)
                            rocdl.sched_mfma(1)
                            rocdl.sched_dsrd(1)
                            rocdl.sched_mfma(1)
                            rocdl.sched_mfma(m_per_j - 2)
                        else:
                            rocdl.sched_mfma(m_per_j)

                isa.s_setprio(0)
                rocdl.sched_barrier(0)
                isa.wait_lgkmcnt(0)

                if const_expr(dma_after and (on_dma is not None)):
                    on_dma()

            n_x_min = sum(
                1
                for dc in range(x_dma_calls)
                if (dc * 4 + 3) * rows_per_dma_x < BM_HALF
            )
            n_w1_vmem = (N_TILES_I // 4) * (2 if W_FP8 else 1)
            n_ws_vmem = NR if cfg.is_guinterleave else (2 * ((NR + 1) // 2))
            vmcnt_keep_dma = n_x_min + n_w1_vmem
            vmcnt_keep_dma_ws = n_x_min + n_w1_vmem + n_ws_vmem

            def _next_slot3(s: fx.Int32) -> fx.Int32:
                return (s == fx.Int32(2)).select(fx.Int32(0), s + fx.Int32(1))

            situ_rcp1 = fx.Float32(1.0) / situ_beta1
            situ_rcp2 = fx.Float32(1.0) / situ_beta2
            situ_p = _act.situ_params(
                situ_beta1, situ_rcp1, situ_beta2, situ_rcp2, clamp_limit
            )
            act_mode = (
                "situv2"
                if cfg.act == "situ_glu"
                else ("swiglu" if cfg.act == "clamped_swiglu" else cfg.act)
            )

            # Precomputed SiTU-GLU constants hoisted outside activation loop
            _LOG2E_F32 = 1.4426950408889634
            situ_c_g = fx.Float32(-2.0 * _LOG2E_F32) * fx.Float32(
                fmath.absf(situ_rcp1)
            )
            situ_c_u = fx.Float32(-2.0 * _LOG2E_F32) * fx.Float32(
                fmath.absf(situ_rcp2)
            )
            situ_c_s = fx.Float32(-_LOG2E_F32)
            situ_beta_prod = situ_beta1 * situ_beta2
            situ_neg_clamp = -clamp_limit

            def _situ_glu_batch_inline(
                gs: list[fx.Float32], us: list[fx.Float32]
            ) -> list[fx.Float32]:
                n = len(gs)
                gcs = [-fx.max(-gs[v], situ_neg_clamp) for v in range_constexpr(n)]
                ucs = [
                    fx.Float32(
                        rocdl.fmed3(
                            T.f32,
                            us[v].ir_value(),
                            situ_neg_clamp.ir_value(),
                            clamp_limit.ir_value(),
                        )
                    )
                    for v in range_constexpr(n)
                ]
                egs = [
                    fx.exp2(
                        fx.Float32(fmath.absf(gcs[v])) * situ_c_g, fastmath="afn"
                    )
                    for v in range_constexpr(n)
                ]
                eus = [
                    fx.exp2(
                        fx.Float32(fmath.absf(ucs[v])) * situ_c_u, fastmath="afn"
                    )
                    for v in range_constexpr(n)
                ]
                ess = [
                    fx.exp2(gcs[v] * situ_c_s, fastmath="afn")
                    for v in range_constexpr(n)
                ]
                one = fx.Float32(1.0)
                rgs = [
                    fx.Float32(rocdl.rcp(T.f32, (one + egs[v]).ir_value()))
                    for v in range_constexpr(n)
                ]
                rus = [
                    fx.Float32(rocdl.rcp(T.f32, (one + eus[v]).ir_value()))
                    for v in range_constexpr(n)
                ]
                rss = [
                    fx.Float32(rocdl.rcp(T.f32, (one + ess[v]).ir_value()))
                    for v in range_constexpr(n)
                ]
                sign_mask = fx.Int32(0x80000000)
                out: list[fx.Float32] = []
                for v in range_constexpr(n):
                    tg = (one - egs[v]) * rgs[v]
                    tu = (one - eus[v]) * rus[v]
                    mag = (situ_beta_prod * tg) * (tu * rss[v])
                    sgn = (
                        gcs[v].bitcast(fx.Int32) ^ ucs[v].bitcast(fx.Int32)
                    ) & sign_mask
                    out.append((mag.bitcast(fx.Int32) ^ sgn).bitcast(fx.Float32))
                return out

            def _compute_tile_to_lds(branchless: bool) -> None:
                use_3stage = K_STAGES == 3
                use_3w_2x = (K_STAGES == 2) and (W_STAGES == 3) and XS_IN_REG
                xs_byte_shift = lane_div_16 << fx.Int32(3)

                def _load_xs_reg_one(k_even: fx.Int32, gi: int) -> fx.Vector:
                    xs_rsrc = isa.buf_rsrc(
                        xs_va, fx.Int64(t_in_i32) * fx.Int64(XS_ROW_BYTES)
                    )
                    return isa.buf_load_v2i32(
                        xs_rsrc,
                        xs_reg_voffs[gi],
                        k_even * fx.Int32(4),
                        aux=isa.AUX_NONE,
                    )

                def _unpack_xs_reg(
                    xs_raw: list[fx.Vector],
                ) -> tuple[list[fx.Int32], list[fx.Int32]]:
                    ev = [
                        fx.Int32(xs_raw[gi][0]) >> xs_byte_shift
                        for gi in range_constexpr(M_CHUNKS)
                    ]
                    od = [
                        fx.Int32(xs_raw[gi][1]) >> xs_byte_shift
                        for gi in range_constexpr(M_CHUNKS)
                    ]
                    return ev, od

                # Prologue: 3-stage / 3w2x uses unconditional X DMA (DROP_OFF drops OOB rows in HW)
                xs_even_init: list[fx.Int32] = []
                xs_odd_init: list[fx.Int32] = []
                if const_expr(use_3w_2x):
                    _issue_x_dma(fx.Int32(0), 0, unconditional=True)
                    _issue_w1_dma_grp(fx.Int32(0), 0, grp)
                    ws_g_cur, ws_u_cur = _load_w1_scales(fx.Int32(0))
                    xs_raw_0 = [
                        _load_xs_reg_one(fx.Int32(0), gi)
                        for gi in range_constexpr(M_CHUNKS)
                    ]
                    _issue_w1_dma_grp(fx.Int32(1), 1, grp)
                    isa.wait_vmcnt_barrier(n_w1_vmem)
                    ws_g_cur, ws_u_cur = _pack_odd_w1_scales(ws_g_cur, ws_u_cur)
                    xs_even_init, xs_odd_init = _unpack_xs_reg(xs_raw_0)
                else:
                    if const_expr(FULL_XS_PRELOAD):
                        _preload_all_xs()
                    else:
                        _issue_xs_dma(fx.Int32(0), fx.Int32(0))
                    _issue_x_dma(fx.Int32(0), 0, unconditional=use_3stage)
                    _issue_w1_dma_grp(fx.Int32(0), 0, grp)
                    ws_g_cur, ws_u_cur = _load_w1_scales(fx.Int32(0))
                    if const_expr(use_3stage):
                        _issue_x_dma(fx.Int32(1), 1, unconditional=True)
                        _issue_w1_dma_grp(fx.Int32(1), 1, grp)
                        isa.wait_vmcnt_barrier(vmcnt_keep_dma)
                    else:
                        isa.wait_vmcnt_barrier(0)
                        isa.wait_vmcnt(0)
                    ws_g_cur, ws_u_cur = _pack_odd_w1_scales(ws_g_cur, ws_u_cur)

                # Allocate accumulators inside branchless/masked region so acc_g/acc_u
                # never cross an scf.if boundary (LLVM ties MFMA dst==src2 in-place).
                mem_4x1_loc = fx.make_layout(4, 1)
                acc_g_loc = [
                    [
                        fx.make_rmem_tensor(mem_4x1_loc, fx.Float32)
                        for _ in range_constexpr(NR)
                    ]
                    for _ in range_constexpr(M_CHUNKS)
                ]
                acc_u_loc = [
                    [
                        fx.make_rmem_tensor(mem_4x1_loc, fx.Float32)
                        for _ in range_constexpr(NR)
                    ]
                    for _ in range_constexpr(M_CHUNKS)
                ]
                for gi in range_constexpr(M_CHUNKS):
                    for j in range_constexpr(NR):
                        acc_g_loc[gi][j].store(fx.full(4, 0.0, fx.Float32))
                        acc_u_loc[gi][j].store(fx.full(4, 0.0, fx.Float32))

                def _run_k_loop(
                    ws_g_init: list[fx.Int32],
                    ws_u_init: list[fx.Int32],
                ) -> None:
                    ws_g_c, ws_u_c = ws_g_init, ws_u_init
                    n_passes = (N_TILES_I + 3) // 4
                    n_ws_grps = (
                        NR
                        if cfg.is_guinterleave
                        else ((NR // 2) if (NR % 2 == 0) else ((NR // 2) + 1))
                    )
                    if const_expr(use_3stage):
                        if const_expr(M_CHUNKS >= 4):
                            def _run_3stage_pp(
                                ws_g_start: list[fx.Int32],
                                ws_u_start: list[fx.Int32],
                                *,
                                dma_after: bool,
                            ) -> None:
                                ws_g_l, ws_u_l = ws_g_start, ws_u_start
                                k_base = fx.Int32(0)
                                slot_0 = fx.Int32(0)
                                while k_base < fx.Int32(K_STEPS - 2):
                                    xs_cur = (
                                        (k_base >> fx.Int32(2))
                                        if const_expr(FULL_XS_PRELOAD)
                                        else ((k_base >> fx.Int32(2)) & fx.Int32(1))
                                    )
                                    xs_nxt = xs_cur ^ fx.Int32(1)
                                    k_hi2 = k_base & fx.Int32(2)
                                    slot_1 = _next_slot3(slot_0)
                                    slot_2 = _next_slot3(slot_1)

                                    # ks_sub == 0: compute k_base in slot_0, prefetch k_base+2 into slot_2 + ws_nxt
                                    k_p2 = k_base + fx.Int32(2)
                                    ws_g_nxt: list[fx.Int32] = []
                                    ws_u_nxt: list[fx.Int32] = []

                                    def _dma_3s_0() -> None:
                                        if const_expr(not FULL_XS_PRELOAD):
                                            if (k_p2 & fx.Int32(3)) == fx.Int32(0):
                                                _issue_xs_dma(k_p2 >> fx.Int32(2), xs_nxt)
                                        _issue_x_dma(k_p2, slot_2, unconditional=True)
                                        _issue_w1_dma_grp(k_p2, slot_2, grp)
                                        sg, su = _load_w1_scales(k_p2)
                                        ws_g_nxt.extend(sg)
                                        ws_u_nxt.extend(su)

                                    _do_mfma_step_pp(
                                        k_hi2,
                                        0,
                                        slot_0,
                                        xs_cur,
                                        acc_g_loc,
                                        acc_u_loc,
                                        ws_g_l,
                                        ws_u_l,
                                        branchless=branchless,
                                        dma_after=dma_after,
                                        on_dma=_dma_3s_0,
                                    )
                                    isa.wait_vmcnt_barrier(vmcnt_keep_dma_ws)

                                    # ks_sub == 1: compute k_base+1 in slot_1, prefetch k_base+3 into slot_0 (no ws load)
                                    k_p3 = k_base + fx.Int32(3)

                                    def _dma_3s_1() -> None:
                                        _issue_x_dma(k_p3, slot_0, unconditional=True)
                                        _issue_w1_dma_grp(k_p3, slot_0, grp)

                                    _do_mfma_step_pp(
                                        k_hi2 + fx.Int32(1),
                                        1,
                                        slot_1,
                                        xs_cur,
                                        acc_g_loc,
                                        acc_u_loc,
                                        ws_g_l,
                                        ws_u_l,
                                        branchless=branchless,
                                        dma_after=dma_after,
                                        on_dma=_dma_3s_1,
                                    )
                                    isa.wait_vmcnt_barrier(vmcnt_keep_dma)
                                    ws_g_l, ws_u_l = _pack_odd_w1_scales(ws_g_nxt, ws_u_nxt)

                                    slot_0 = slot_2
                                    k_base = k_base + fx.Int32(2)

                                # Tail: K_STEPS - 2 and K_STEPS - 1
                                xs_tail = (
                                    fx.Int32((K_STEPS - 2) >> 2)
                                    if const_expr(FULL_XS_PRELOAD)
                                    else fx.Int32(((K_STEPS - 2) >> 2) & 1)
                                )
                                k_hi2_tail = fx.Int32((K_STEPS - 2) & 2)
                                slot_1 = _next_slot3(slot_0)
                                _do_mfma_step_pp(
                                    k_hi2_tail,
                                    0,
                                    slot_0,
                                    xs_tail,
                                    acc_g_loc,
                                    acc_u_loc,
                                    ws_g_l,
                                    ws_u_l,
                                    branchless=branchless,
                                    dma_after=dma_after,
                                )
                                isa.wait_vmcnt_barrier(0)
                                _do_mfma_step_pp(
                                    k_hi2_tail + fx.Int32(1),
                                    1,
                                    slot_1,
                                    xs_tail,
                                    acc_g_loc,
                                    acc_u_loc,
                                    ws_g_l,
                                    ws_u_l,
                                    branchless=branchless,
                                    dma_after=dma_after,
                                )
                                isa.wait_vmcnt_barrier(0)
                                isa.wait_vmcnt(0)

                            if grp == fx.Int32(0):
                                _run_3stage_pp(ws_g_c, ws_u_c, dma_after=True)
                            else:
                                _run_3stage_pp(ws_g_c, ws_u_c, dma_after=False)
                        else:
                            k_base = fx.Int32(0)
                            slot_0 = fx.Int32(0)
                            while k_base < fx.Int32(K_STEPS - 2):
                                xs_cur = (
                                    (k_base >> fx.Int32(2))
                                    if const_expr(FULL_XS_PRELOAD)
                                    else ((k_base >> fx.Int32(2)) & fx.Int32(1))
                                )
                                xs_nxt = xs_cur ^ fx.Int32(1)
                                k_hi2 = k_base & fx.Int32(2)
                                slot_1 = _next_slot3(slot_0)
                                slot_2 = _next_slot3(slot_1)

                                k_p2 = k_base + fx.Int32(2)
                                ws_g_nxt: list[fx.Int32] = []
                                ws_u_nxt: list[fx.Int32] = []

                                def _pre_3s_0() -> None:
                                    if const_expr(not FULL_XS_PRELOAD):
                                        if (k_p2 & fx.Int32(3)) == fx.Int32(0):
                                            _issue_xs_dma(k_p2 >> fx.Int32(2), xs_nxt)
                                    _issue_x_dma(k_p2, slot_2, unconditional=True)

                                def _mid_3s_0(j_idx: int) -> None:
                                    p_s = (j_idx * n_passes) // NR
                                    p_e = ((j_idx + 1) * n_passes) // NR
                                    if const_expr(p_s < p_e):
                                        _issue_w1_dma_grp(k_p2, slot_2, grp, p_s, p_e)
                                    w_s = (j_idx * n_ws_grps) // NR
                                    w_e = ((j_idx + 1) * n_ws_grps) // NR
                                    if const_expr(w_s < w_e):
                                        sg, su = _load_w1_scales(k_p2, w_s, w_e)
                                        ws_g_nxt.extend(sg)
                                        ws_u_nxt.extend(su)

                                vmem_3s_0 = tuple(
                                    (
                                        (((j_i + 1) * n_passes) // NR - (j_i * n_passes) // NR)
                                        * (2 if W_FP8 else 1)
                                        + (((j_i + 1) * n_ws_grps) // NR - (j_i * n_ws_grps) // NR)
                                        * (1 if cfg.is_guinterleave else 2)
                                    )
                                    for j_i in range(NR)
                                )
                                _do_mfma_step(
                                    k_hi2,
                                    0,
                                    slot_0,
                                    xs_cur,
                                    acc_g_loc,
                                    acc_u_loc,
                                    ws_g_c,
                                    ws_u_c,
                                    branchless=branchless,
                                    on_pre_wait=_pre_3s_0,
                                    on_j_mid=_mid_3s_0,
                                    vmem_per_j=vmem_3s_0,
                                    use_sched_group=True,
                                )
                                isa.wait_vmcnt_barrier(vmcnt_keep_dma_ws)

                                k_p3 = k_base + fx.Int32(3)

                                def _pre_3s_1() -> None:
                                    _issue_x_dma(k_p3, slot_0, unconditional=True)

                                def _mid_3s_1(j_idx: int) -> None:
                                    p_s = (j_idx * n_passes) // NR
                                    p_e = ((j_idx + 1) * n_passes) // NR
                                    if const_expr(p_s < p_e):
                                        _issue_w1_dma_grp(k_p3, slot_0, grp, p_s, p_e)

                                vmem_3s_1 = tuple(
                                    (
                                        (((j_i + 1) * n_passes) // NR - (j_i * n_passes) // NR)
                                        * (2 if W_FP8 else 1)
                                    )
                                    for j_i in range(NR)
                                )
                                _do_mfma_step(
                                    k_hi2 + fx.Int32(1),
                                    1,
                                    slot_1,
                                    xs_cur,
                                    acc_g_loc,
                                    acc_u_loc,
                                    ws_g_c,
                                    ws_u_c,
                                    branchless=branchless,
                                    on_pre_wait=_pre_3s_1,
                                    on_j_mid=_mid_3s_1,
                                    vmem_per_j=vmem_3s_1,
                                    use_sched_group=True,
                                )
                                isa.wait_vmcnt_barrier(vmcnt_keep_dma)
                                ws_g_c, ws_u_c = _pack_odd_w1_scales(ws_g_nxt, ws_u_nxt)

                                slot_0 = slot_2
                                k_base = k_base + fx.Int32(2)

                            xs_tail = (
                                fx.Int32((K_STEPS - 2) >> 2)
                                if const_expr(FULL_XS_PRELOAD)
                                else fx.Int32(((K_STEPS - 2) >> 2) & 1)
                            )
                            k_hi2_tail = fx.Int32((K_STEPS - 2) & 2)
                            slot_1 = _next_slot3(slot_0)
                            _do_mfma_step(
                                k_hi2_tail,
                                0,
                                slot_0,
                                xs_tail,
                                acc_g_loc,
                                acc_u_loc,
                                ws_g_c,
                                ws_u_c,
                                branchless=branchless,
                            )
                            isa.wait_vmcnt_barrier(0)
                            _do_mfma_step(
                                k_hi2_tail + fx.Int32(1),
                                1,
                                slot_1,
                                xs_tail,
                                acc_g_loc,
                                acc_u_loc,
                                ws_g_c,
                                ws_u_c,
                                branchless=branchless,
                            )
                            isa.wait_vmcnt_barrier(0)
                            isa.wait_vmcnt(0)
                    elif const_expr(use_3w_2x):
                        xs_ev_c, xs_od_c = xs_even_init, xs_odd_init
                        k_base = fx.Int32(0)
                        slot_0 = fx.Int32(0)
                        vmcnt_keep_3w_0 = n_w1_vmem + n_ws_vmem + M_CHUNKS
                        while k_base < fx.Int32(K_STEPS - 2):
                            slot_1 = _next_slot3(slot_0)
                            slot_2 = _next_slot3(slot_1)
                            k_p1 = k_base + fx.Int32(1)
                            k_p2 = k_base + fx.Int32(2)
                            k_p3 = k_base + fx.Int32(3)
                            ws_g_nxt: list[fx.Int32] = []
                            ws_u_nxt: list[fx.Int32] = []
                            xs_raw_nxt: list[fx.Vector] = []

                            def _pre_3w_0() -> None:
                                _issue_x_dma(k_p1, 1, unconditional=True)

                            def _mid_3w_0(j_idx: int) -> None:
                                p_s = (j_idx * n_passes) // NR
                                p_e = ((j_idx + 1) * n_passes) // NR
                                if const_expr(p_s < p_e):
                                    _issue_w1_dma_grp(k_p2, slot_2, grp, p_s, p_e)
                                w_s = (j_idx * n_ws_grps) // NR
                                w_e = ((j_idx + 1) * n_ws_grps) // NR
                                if const_expr(w_s < w_e):
                                    sg, su = _load_w1_scales(k_p2, w_s, w_e)
                                    ws_g_nxt.extend(sg)
                                    ws_u_nxt.extend(su)
                                xs_s = (j_idx * M_CHUNKS) // NR
                                xs_e = ((j_idx + 1) * M_CHUNKS) // NR
                                for gi_x in range_constexpr(xs_s, xs_e):
                                    xs_raw_nxt.append(_load_xs_reg_one(k_p2, gi_x))

                            vmem_3w_0 = tuple(
                                (
                                    (((j_i + 1) * n_passes) // NR - (j_i * n_passes) // NR)
                                    * (2 if W_FP8 else 1)
                                    + (((j_i + 1) * n_ws_grps) // NR - (j_i * n_ws_grps) // NR)
                                    * (1 if cfg.is_guinterleave else 2)
                                    + (((j_i + 1) * M_CHUNKS) // NR - (j_i * M_CHUNKS) // NR)
                                )
                                for j_i in range(NR)
                            )
                            _do_mfma_step(
                                fx.Int32(0),
                                0,
                                0,
                                fx.Int32(0),
                                acc_g_loc,
                                acc_u_loc,
                                ws_g_c,
                                ws_u_c,
                                branchless=branchless,
                                on_pre_wait=_pre_3w_0,
                                on_j_mid=_mid_3w_0,
                                vmem_per_j=vmem_3w_0,
                                use_sched_group=True,
                                slot_w_i=slot_0,
                                xs_vals_override=xs_ev_c,
                            )
                            isa.wait_vmcnt_barrier(vmcnt_keep_3w_0)

                            def _pre_3w_1() -> None:
                                _issue_x_dma(k_p2, 0, unconditional=True)

                            def _mid_3w_1(j_idx: int) -> None:
                                p_s = (j_idx * n_passes) // NR
                                p_e = ((j_idx + 1) * n_passes) // NR
                                if const_expr(p_s < p_e):
                                    _issue_w1_dma_grp(k_p3, slot_0, grp, p_s, p_e)

                            vmem_3w_1 = tuple(
                                (
                                    (((j_i + 1) * n_passes) // NR - (j_i * n_passes) // NR)
                                    * (2 if W_FP8 else 1)
                                )
                                for j_i in range(NR)
                            )
                            _do_mfma_step(
                                fx.Int32(0),
                                1,
                                1,
                                fx.Int32(0),
                                acc_g_loc,
                                acc_u_loc,
                                ws_g_c,
                                ws_u_c,
                                branchless=branchless,
                                on_pre_wait=_pre_3w_1,
                                on_j_mid=_mid_3w_1,
                                vmem_per_j=vmem_3w_1,
                                use_sched_group=True,
                                slot_w_i=slot_1,
                                xs_vals_override=xs_od_c,
                            )
                            isa.wait_vmcnt_barrier(n_w1_vmem)
                            ws_g_c, ws_u_c = _pack_odd_w1_scales(ws_g_nxt, ws_u_nxt)
                            xs_ev_c, xs_od_c = _unpack_xs_reg(xs_raw_nxt)
                            slot_0 = slot_2
                            k_base = k_base + fx.Int32(2)

                        slot_1 = _next_slot3(slot_0)

                        def _pre_3w_tail() -> None:
                            _issue_x_dma(fx.Int32(K_STEPS - 1), 1, unconditional=True)

                        _do_mfma_step(
                            fx.Int32(0),
                            0,
                            0,
                            fx.Int32(0),
                            acc_g_loc,
                            acc_u_loc,
                            ws_g_c,
                            ws_u_c,
                            branchless=branchless,
                            on_pre_wait=_pre_3w_tail,
                            use_sched_group=True,
                            slot_w_i=slot_0,
                            xs_vals_override=xs_ev_c,
                        )
                        isa.wait_vmcnt_barrier(0)
                        _do_mfma_step(
                            fx.Int32(0),
                            1,
                            1,
                            fx.Int32(0),
                            acc_g_loc,
                            acc_u_loc,
                            ws_g_c,
                            ws_u_c,
                            branchless=branchless,
                            use_sched_group=True,
                            slot_w_i=slot_1,
                            xs_vals_override=xs_od_c,
                        )
                        isa.wait_vmcnt_barrier(0)
                        isa.wait_vmcnt(0)
                    else:
                        k_base = fx.Int32(0)
                        while k_base < fx.Int32(K_STEPS):
                            xs_cur = (
                                (k_base >> fx.Int32(2))
                                if const_expr(FULL_XS_PRELOAD)
                                else ((k_base >> fx.Int32(2)) & fx.Int32(1))
                            )
                            xs_nxt = xs_cur ^ fx.Int32(1)
                            k_hi2 = k_base & fx.Int32(2)

                            # ks_sub == 0: odd k_nxt -> skip redundant _load_w1_scales!
                            k_nxt_0 = k_base + fx.Int32(1)
                            _issue_x_dma(k_nxt_0, 1)
                            _issue_w1_dma_grp(k_nxt_0, 1, grp)
                            _do_mfma_step(
                                k_hi2,
                                0,
                                0,
                                xs_cur,
                                acc_g_loc,
                                acc_u_loc,
                                ws_g_c,
                                ws_u_c,
                                branchless=branchless,
                                use_sched_group=True,
                            )
                            isa.wait_vmcnt_barrier(0)

                            # ks_sub == 1: even k_nxt -> prefetch W1 scales unconditionally (clamped on last iter)
                            k_nxt_1 = k_base + fx.Int32(2)
                            has_nxt = k_nxt_1 < fx.Int32(K_STEPS)
                            if has_nxt:
                                _issue_x_dma(k_nxt_1, 0)
                                _issue_w1_dma_grp(k_nxt_1, 0, grp)
                                if const_expr(not FULL_XS_PRELOAD):
                                    if (k_nxt_1 & fx.Int32(3)) == fx.Int32(0):
                                        _issue_xs_dma(k_nxt_1 >> fx.Int32(2), xs_nxt)
                            k_ws_clamped = has_nxt.select(k_nxt_1, fx.Int32(0))
                            ws_g_nxt_2, ws_u_nxt_2 = _load_w1_scales(k_ws_clamped)
                            _do_mfma_step(
                                k_hi2 + fx.Int32(1),
                                1,
                                1,
                                xs_cur,
                                acc_g_loc,
                                acc_u_loc,
                                ws_g_c,
                                ws_u_c,
                                branchless=branchless,
                                use_sched_group=True,
                            )
                            isa.wait_vmcnt_barrier(0)
                            ws_g_c, ws_u_c = _pack_odd_w1_scales(ws_g_nxt_2, ws_u_nxt_2)
                            k_base = k_base + fx.Int32(2)

                _run_k_loop(ws_g_cur, ws_u_cur)

                # Activation -> LDS (anchor base post-K-loop to prevent address hoisting)
                epi_base_raw = (
                    lds_base_i32
                    + (
                        (grp * fx.Int32(BM_HALF) + lane_mod_16)
                        * fx.Int32(EPI_STRIDE_F32)
                        + w_in_grp * fx.Int32(NR * 16)
                        + lane_div_16 * fx.Int32(4)
                    )
                    * fx.Int32(4)
                )
                epi_base = isa.opaque_vgpr_i32(
                    epi_base_raw, side_effects=True
                ) & fx.Int32(-16)
                for gi in range_constexpr(M_CHUNKS):
                    if const_expr(branchless):
                        for j in range_constexpr(NR):
                            g_vec = acc_g_loc[gi][j].load()
                            u_vec = acc_u_loc[gi][j].load()
                            gs = [fx.Float32(g_vec[v]) for v in range_constexpr(4)]
                            us = [fx.Float32(u_vec[v]) for v in range_constexpr(4)]
                            if const_expr(cfg.act == "situ_glu"):
                                hs = _situ_glu_batch_inline(gs, us)
                            else:
                                hs = _act.gate_up_act(act_mode, gs, us, situ_p)
                            if const_expr(H_FP8):
                                hs = [hv.to(fx.BFloat16).to(fx.Float32) for hv in hs]
                            off = fx.Int32((gi * 16 * EPI_STRIDE_F32 + j * 16) * 4)
                            _lds_st_v4f32(epi_base, off, hs)
                        rocdl.sched_barrier(0)
                    else:
                        if (row_valid_mask & fx.Int32(1 << gi)) != fx.Int32(0):
                            for j in range_constexpr(NR):
                                g_vec = acc_g_loc[gi][j].load()
                                u_vec = acc_u_loc[gi][j].load()
                                gs = [fx.Float32(g_vec[v]) for v in range_constexpr(4)]
                                us = [fx.Float32(u_vec[v]) for v in range_constexpr(4)]
                                if const_expr(cfg.act == "situ_glu"):
                                    hs = _situ_glu_batch_inline(gs, us)
                                else:
                                    hs = _act.gate_up_act(act_mode, gs, us, situ_p)
                                if const_expr(H_FP8):
                                    hs = [
                                        hv.to(fx.BFloat16).to(fx.Float32) for hv in hs
                                    ]
                                off = fx.Int32((gi * 16 * EPI_STRIDE_F32 + j * 16) * 4)
                                _lds_st_v4f32(epi_base, off, hs)
                            rocdl.sched_barrier(0)

            def _compute_tile_to_lds_empty() -> None:
                # Empty half-tile (row_valid_mask == 0): keep only shared W1 LDS DMAs
                # and matching K-step barriers; skip X/XS DMAs, w1s loads, ds_reads, MFMAs, and activation.
                use_3stage = W_STAGES == 3
                _issue_w1_dma_grp(fx.Int32(0), 0, grp)
                if const_expr(use_3stage):
                    _issue_w1_dma_grp(fx.Int32(1), 1, grp)
                    isa.wait_vmcnt_barrier(n_w1_vmem)
                    k_base = fx.Int32(0)
                    slot_0 = fx.Int32(0)
                    while k_base < fx.Int32(K_STEPS - 2):
                        slot_1 = _next_slot3(slot_0)
                        slot_2 = _next_slot3(slot_1)
                        _issue_w1_dma_grp(k_base + fx.Int32(2), slot_2, grp)
                        isa.wait_vmcnt_barrier(n_w1_vmem)
                        _issue_w1_dma_grp(k_base + fx.Int32(3), slot_0, grp)
                        isa.wait_vmcnt_barrier(n_w1_vmem)
                        slot_0 = slot_2
                        k_base = k_base + fx.Int32(2)
                    isa.wait_vmcnt_barrier(0)
                    isa.wait_vmcnt_barrier(0)
                else:
                    isa.wait_vmcnt_barrier(0)
                    k_base = fx.Int32(0)
                    while k_base < fx.Int32(K_STEPS):
                        _issue_w1_dma_grp(k_base + fx.Int32(1), 1, grp)
                        isa.wait_vmcnt_barrier(0)
                        k_nxt_1 = k_base + fx.Int32(2)
                        if k_nxt_1 < fx.Int32(K_STEPS):
                            _issue_w1_dma_grp(k_nxt_1, 0, grp)
                        isa.wait_vmcnt_barrier(0)
                        k_base = k_base + fx.Int32(2)

            if const_expr(M_CHUNKS == 1):
                if row_valid_mask != fx.Int32(0):
                    _compute_tile_to_lds(True)
                else:
                    _compute_tile_to_lds_empty()
            elif const_expr(M_CHUNKS <= 2):
                if row_valid_mask == fx.Int32((1 << M_CHUNKS) - 1):
                    _compute_tile_to_lds(True)
                elif row_valid_mask == fx.Int32(0):
                    _compute_tile_to_lds_empty()
                else:
                    _compute_tile_to_lds(False)
            else:
                if row_valid_mask == fx.Int32((1 << M_CHUNKS) - 1):
                    _compute_tile_to_lds(True)
                else:
                    _compute_tile_to_lds(False)
            isa.s_barrier()

            # Now all 8 waves read 32-column groups from LDS and quantize via DPP!
            m_row = (m_pack & fx.Int32(0xFFFF)) << fx.Int32(5)
            row_end = fx.Int32(fx.Uint32(m_pack) >> fx.Uint32(16)) << fx.Int32(5)
            n_slice = (
                fx.Int32(0) if const_expr(N_SLICES == 1) else (work_id & fx.Int32(0xFF))
            )
            total_tasks = BM_TOTAL * N_GRP32

            hq_rsrc = isa.buf_rsrc(
                hq_va + fx.Int64(m_row) * fx.Int64(H_ROW_BYTES),
                fx.Int64(BM_TOTAL * H_ROW_BYTES),
            )

            need_col_chk = (I_LOC % BN_I) != 0
            if const_expr(not H_FP8):
                # 4-lane quad owns one 32-element MXFP4 group (8 floats/lane via 2x ds_read_b128):
                # incremental (r_loc, g32_loc) induction (0 div/mod in loop), SGPR trip count when
                # total_tasks % 128 == 0, v_max3_f32 + folded v_max_f32_dpp, skip invalid rows.
                quad_id = tid >> fx.Int32(2)  # 0..127
                q_lane = tid & fx.Int32(3)  # 0..3
                r_loc = quad_id // fx.Int32(N_GRP32)
                g32_loc = quad_id % fx.Int32(N_GRP32)
                STEP_R = 128 // N_GRP32
                STEP_G = 128 % N_GRP32

                def _emit_quad_step(
                    r_cur: fx.Int32, g32_cur: fx.Int32
                ) -> None:
                    col_g = (
                        g32_cur * fx.Int32(32)
                        if const_expr(N_SLICES == 1)
                        else (n_slice * fx.Int32(BN_I) + g32_cur * fx.Int32(32))
                    )
                    in_row = (m_row + r_cur) < row_end
                    in_col = (
                        (col_g < fx.Int32(I_LOC)) if const_expr(need_col_chk) else None
                    )
                    in_rc = (in_row & in_col) if const_expr(need_col_chk) else in_row
                    sc_val = fx.Int32(0x7F)
                    if in_rc:
                        lds_r_off = r_cur * fx.Int32(EPI_STRIDE_F32 * 4) + (
                            g32_cur * fx.Int32(32) + q_lane * fx.Int32(8)
                        ) * fx.Int32(4)
                        v_lo = _lds_ld_v4f32(lds_base_i32, lds_r_off)
                        v_hi = _lds_ld_v4f32(lds_base_i32, lds_r_off + fx.Int32(16))
                        f8 = [fx.Float32(v_lo[k]) for k in range_constexpr(4)] + [
                            fx.Float32(v_hi[k]) for k in range_constexpr(4)
                        ]
                        m0 = isa.v_max3_abs_f32(f8[0], f8[1], f8[2])
                        m1 = isa.v_max3_abs_f32(f8[3], f8[4], f8[5])
                        m2 = isa.v_max3_abs_f32(f8[6], f8[7], m0)
                        loc_amax = m1.maximumf(m2)
                        amax_32 = isa.dpp_amax_4(loc_amax, nonneg=True)
                        e8, sc = isa.e8m0_from_amax_fp4(amax_32)
                        sc_val = e8
                        pk = isa.pack_fp4x8_f32(f8, sc)
                        h_off = (
                            r_cur * fx.Int32(H_ROW_BYTES)
                            + (col_g >> fx.Int32(1))
                            + q_lane * fx.Int32(4)
                        )
                        isa.buf_store_i32(pk, hq_rsrc, h_off, 0, aux=isa.AUX_SC1_NT)
                    if q_lane == fx.Int32(0):
                        _lds_st_i8(
                            lds_base_i32,
                            fx.Int32(OFF_HSS_LDS) + r_cur * fx.Int32(N_GRP32) + g32_cur,
                            sc_val,
                        )

                t_idx = quad_id
                while t_idx < fx.Int32(total_tasks):
                    _emit_quad_step(r_loc, g32_loc)
                    t_idx = t_idx + fx.Int32(128)
                    if const_expr(STEP_G == 0):
                        r_loc = r_loc + fx.Int32(STEP_R)
                    else:
                        g_next = g32_loc + fx.Int32(STEP_G)
                        wrap = g_next >= fx.Int32(N_GRP32)
                        g32_loc = wrap.select(g_next - fx.Int32(N_GRP32), g_next)
                        r_loc = r_loc + wrap.select(
                            fx.Int32(STEP_R + 1), fx.Int32(STEP_R)
                        )
            else:
                sub_id = tid >> fx.Int32(4)  # 0..31
                c_in_16 = tid & fx.Int32(15)
                t_idx = sub_id
                while t_idx < fx.Int32(total_tasks):
                    r_loc = t_idx // fx.Int32(N_GRP32)
                    g32_loc = t_idx % fx.Int32(N_GRP32)
                    col_g = (
                        g32_loc * fx.Int32(32)
                        if const_expr(N_SLICES == 1)
                        else (n_slice * fx.Int32(BN_I) + g32_loc * fx.Int32(32))
                    )
                    in_row = (m_row + r_loc) < row_end
                    in_col = (
                        (col_g < fx.Int32(I_LOC)) if const_expr(need_col_chk) else None
                    )
                    in_rc = (in_row & in_col) if const_expr(need_col_chk) else in_row

                    # Read 2 floats per lane -> 32 floats across 16 lanes
                    lds_r_off = r_loc * fx.Int32(EPI_STRIDE_F32 * 4) + (
                        g32_loc * fx.Int32(32) + c_in_16 * fx.Int32(2)
                    ) * fx.Int32(4)
                    v0 = _lds_ld_f32(lds_base_i32, lds_r_off)
                    v1 = _lds_ld_f32(lds_base_i32, lds_r_off + fx.Int32(4))
                    v0 = in_rc.select(v0, fx.Float32(0.0))
                    v1 = in_rc.select(v1, fx.Float32(0.0))

                    pair_abs = v0.maximumf(-v0).maximumf(v1.maximumf(-v1))
                    amax_32 = isa.dpp_amax_16(pair_abs)
                    e8, sc = isa.e8m0_from_amax_fp8(amax_32)

                    # Stage scale byte in LDS (0 byte stores, 0 buffer_wbl2)
                    if c_in_16 == fx.Int32(0):
                        sc_val = in_rc.select(e8, fx.Int32(0x7F))
                        _lds_st_i8(
                            lds_base_i32,
                            fx.Int32(OFF_HSS_LDS) + r_loc * fx.Int32(N_GRP32) + g32_loc,
                            sc_val,
                        )

                    if in_rc:
                        if c_in_16 < fx.Int32(8):
                            base4 = r_loc * fx.Int32(EPI_STRIDE_F32 * 4) + (
                                g32_loc * fx.Int32(32) + c_in_16 * fx.Int32(4)
                            ) * fx.Int32(4)
                            f4 = [
                                _lds_ld_f32(lds_base_i32, base4 + fx.Int32(k * 4))
                                for k in range_constexpr(4)
                            ]
                            pk = isa.pack_fp8x4_f32(f4, sc)
                            h_off = (
                                r_loc * fx.Int32(H_ROW_BYTES)
                                + col_g
                                + c_in_16 * fx.Int32(4)
                            )
                            isa.buf_store_i32(pk, hq_rsrc, h_off, 0, aux=isa.AUX_SC1_NT)
                    t_idx = t_idx + fx.Int32(32)

            isa.s_barrier()

            # Coalesced dword / short hss stores from LDS staging (0 byte stores, 0 buffer_wbl2)
            N_CHUNK32 = max(1, BM_TOTAL // 32)
            if const_expr(cfg.hss_preshuffled):
                hss_rsrc = isa.buf_rsrc(
                    hss_va
                    + fx.Int64(m_row >> fx.Int32(5)) * fx.Int64(HSS_CHUNK_DW * 4),
                    fx.Int64(N_CHUNK32 * HSS_CHUNK_DW * 4),
                )
                if const_expr(N_SLICES == 1 or (BN_I % 256) == 0):
                    N_KU = (N_GRP32 + 7) // 8
                    total_dw = N_CHUNK32 * N_KU * 64
                    dw_i = tid
                    while dw_i < fx.Int32(total_dw):
                        c32 = dw_i // fx.Int32(N_KU * 64)
                        rem_dw = dw_i % fx.Int32(N_KU * 64)
                        ku_loc = rem_dw >> fx.Int32(6)
                        in_ku = rem_dw & fx.Int32(63)
                        k_in_4 = in_ku >> fx.Int32(4)
                        r_in_16 = in_ku & fx.Int32(15)
                        r0 = c32 * fx.Int32(32) + r_in_16
                        if (m_row + r0) < row_end:
                            r1 = r0 + fx.Int32(16)
                            k0 = ku_loc * fx.Int32(8) + k_in_4
                            k1 = k0 + fx.Int32(4)
                            b0 = (k0 < fx.Int32(N_GRP32)).select(
                                _lds_ld_u8(
                                    lds_base_i32,
                                    fx.Int32(OFF_HSS_LDS) + r0 * fx.Int32(N_GRP32) + k0,
                                ),
                                fx.Int32(0x7F),
                            )
                            b1 = (k0 < fx.Int32(N_GRP32)).select(
                                _lds_ld_u8(
                                    lds_base_i32,
                                    fx.Int32(OFF_HSS_LDS) + r1 * fx.Int32(N_GRP32) + k0,
                                ),
                                fx.Int32(0x7F),
                            )
                            b2 = (k1 < fx.Int32(N_GRP32)).select(
                                _lds_ld_u8(
                                    lds_base_i32,
                                    fx.Int32(OFF_HSS_LDS) + r0 * fx.Int32(N_GRP32) + k1,
                                ),
                                fx.Int32(0x7F),
                            )
                            b3 = (k1 < fx.Int32(N_GRP32)).select(
                                _lds_ld_u8(
                                    lds_base_i32,
                                    fx.Int32(OFF_HSS_LDS) + r1 * fx.Int32(N_GRP32) + k1,
                                ),
                                fx.Int32(0x7F),
                            )
                            pk_sc = (
                                b0
                                | (b1 << fx.Int32(8))
                                | (b2 << fx.Int32(16))
                                | (b3 << fx.Int32(24))
                            )
                            ku_g = n_slice * fx.Int32(N_GRP32 // 8) + ku_loc
                            dw_off = (
                                c32 * fx.Int32(HSS_CHUNK_DW)
                                + ku_g * fx.Int32(64)
                                + k_in_4 * fx.Int32(16)
                                + r_in_16
                            )
                            isa.buf_store_i32(
                                pk_sc,
                                hss_rsrc,
                                dw_off * fx.Int32(4),
                                0,
                                aux=isa.AUX_SC1,
                            )
                        dw_i = dw_i + fx.Int32(cl.BLOCK_THREADS)
                else:
                    # Multiple N-slices with BN_I % 256 != 0: each n_slice owns disjoint 16-bit halves
                    tail_pad_cols = SN8_D * 8 - (I_LOC // 32)
                    n_k_cols = N_GRP32 + tail_pad_cols
                    total_h = N_CHUNK32 * n_k_cols * 16
                    h_i = tid
                    while h_i < fx.Int32(total_h):
                        c32 = h_i // fx.Int32(n_k_cols * 16)
                        rem_h = h_i % fx.Int32(n_k_cols * 16)
                        k_loc = rem_h >> fx.Int32(4)
                        r_in_16 = rem_h & fx.Int32(15)
                        r0 = c32 * fx.Int32(32) + r_in_16
                        is_main = k_loc < fx.Int32(N_GRP32)
                        is_tail = (n_slice == fx.Int32(N_SLICES - 1)) & (
                            k_loc >= fx.Int32(N_GRP32)
                        )
                        n_col_32 = n_slice * fx.Int32(N_GRP32) + k_loc
                        if (
                            ((m_row + r0) < row_end)
                            & (is_main | is_tail)
                            & (n_col_32 < fx.Int32(SN8_D * 8))
                        ):
                            r1 = r0 + fx.Int32(16)
                            b0 = is_main.select(
                                _lds_ld_u8(
                                    lds_base_i32,
                                    fx.Int32(OFF_HSS_LDS)
                                    + r0 * fx.Int32(N_GRP32)
                                    + is_main.select(k_loc, fx.Int32(0)),
                                ),
                                fx.Int32(0x7F),
                            )
                            b1 = is_main.select(
                                _lds_ld_u8(
                                    lds_base_i32,
                                    fx.Int32(OFF_HSS_LDS)
                                    + r1 * fx.Int32(N_GRP32)
                                    + is_main.select(k_loc, fx.Int32(0)),
                                ),
                                fx.Int32(0x7F),
                            )
                            pk16 = b0 | (b1 << fx.Int32(8))
                            ku_g = n_col_32 >> fx.Int32(3)
                            k_in_4 = n_col_32 & fx.Int32(3)
                            k_half = (n_col_32 >> fx.Int32(2)) & fx.Int32(1)
                            dw_off = (
                                c32 * fx.Int32(HSS_CHUNK_DW)
                                + ku_g * fx.Int32(64)
                                + k_in_4 * fx.Int32(16)
                                + r_in_16
                            )
                            _buf_store_i16(
                                pk16,
                                hss_rsrc,
                                dw_off * fx.Int32(4) + k_half * fx.Int32(2),
                                0,
                                aux=isa.AUX_SC1,
                            )
                        h_i = h_i + fx.Int32(cl.BLOCK_THREADS)
            else:
                stride_s = ((I_LOC // 32 + 15) // 16) * 16
                hss_rsrc = isa.buf_rsrc(
                    hss_va + fx.Int64(m_row) * fx.Int64(stride_s),
                    fx.Int64(BM_TOTAL * stride_s),
                )
                if const_expr((N_GRP32 % 4) == 0):
                    n_dw_row = N_GRP32 // 4
                    total_dw = BM_TOTAL * n_dw_row
                    dw_i = tid
                    while dw_i < fx.Int32(total_dw):
                        r_loc = dw_i // fx.Int32(n_dw_row)
                        d_loc = dw_i % fx.Int32(n_dw_row)
                        if (m_row + r_loc) < row_end:
                            base_l = (
                                fx.Int32(OFF_HSS_LDS)
                                + r_loc * fx.Int32(N_GRP32)
                                + d_loc * fx.Int32(4)
                            )
                            pk_sc = (
                                _lds_ld_u8(lds_base_i32, base_l)
                                | (
                                    _lds_ld_u8(lds_base_i32, base_l + fx.Int32(1))
                                    << fx.Int32(8)
                                )
                                | (
                                    _lds_ld_u8(lds_base_i32, base_l + fx.Int32(2))
                                    << fx.Int32(16)
                                )
                                | (
                                    _lds_ld_u8(lds_base_i32, base_l + fx.Int32(3))
                                    << fx.Int32(24)
                                )
                            )
                            off_b = (
                                r_loc * fx.Int32(stride_s)
                                + n_slice * fx.Int32(N_GRP32)
                                + d_loc * fx.Int32(4)
                            )
                            isa.buf_store_i32(
                                pk_sc, hss_rsrc, off_b, 0, aux=isa.AUX_SC1
                            )
                        dw_i = dw_i + fx.Int32(cl.BLOCK_THREADS)
                else:
                    n_h_row = N_GRP32 // 2
                    total_h = BM_TOTAL * n_h_row
                    h_i = tid
                    while h_i < fx.Int32(total_h):
                        r_loc = h_i // fx.Int32(n_h_row)
                        d_loc = h_i % fx.Int32(n_h_row)
                        if (m_row + r_loc) < row_end:
                            base_l = (
                                fx.Int32(OFF_HSS_LDS)
                                + r_loc * fx.Int32(N_GRP32)
                                + d_loc * fx.Int32(2)
                            )
                            pk16 = _lds_ld_u8(lds_base_i32, base_l) | (
                                _lds_ld_u8(lds_base_i32, base_l + fx.Int32(1))
                                << fx.Int32(8)
                            )
                            off_b = (
                                r_loc * fx.Int32(stride_s)
                                + n_slice * fx.Int32(N_GRP32)
                                + d_loc * fx.Int32(2)
                            )
                            _buf_store_i16(pk16, hss_rsrc, off_b, 0, aux=isa.AUX_SC1)
                        h_i = h_i + fx.Int32(cl.BLOCK_THREADS)

            if const_expr(CLAIM_NEEDS_POST_BARRIER):
                isa.s_barrier()
        else:
            if const_expr(not CLAIM_NEEDS_POST_BARRIER):
                isa.s_barrier()

        work_id = _claim_next_work()


@flyc.jit
def emit_gemm1_single_tile_lds_8w(
    lds_base_i32: fx.Int32,
    lds_out_hq_off: fx.Int32,
    lds_out_hss_off: fx.Int32,
    xq_va: fx.Int64,
    xs_va: fx.Int64,
    w1_va: fx.Int64,
    w1s_va: fx.Int64,
    sorted_ids_va: fx.Int64,
    sorted_eids_va: fx.Int64,
    s_tile_i32: fx.Int32,
    t_in_i32: fx.Int32,
    situ_beta1: fx.Float32,
    situ_beta2: fx.Float32,
    clamp_limit: fx.Float32,
    *,
    cfg: Gemm1Config,
) -> None:
    """Compute one sorted tile (bm_total in {32, 64}) s_tile and write (hq, hss) directly to LDS.

    Zero global hq/hss traffic. Caller must allocate LDS >= compute_gemm1_lds_bytes
    with lds_out_hq_off and lds_out_hss_off placed after max(kloop_bytes, epi_bytes).
    """
    if cfg.inter_dim_loc > 1024:
        raise ValueError(
            f"emit_gemm1_single_tile_lds_8w requires inter_dim_loc <= 1024, got {cfg.inter_dim_loc}"
        )
    eff_mode = (
        cfg.tile_mode
        if cfg.tile_mode in ("small_m", "l2_sweep", "l2_sweep_192")
        else ("small_m" if cfg.keep_h_in_lds else "l2_sweep")
    )
    lds_cfg = Gemm1Config(
        model_dim=cfg.model_dim,
        inter_dim_loc=cfg.inter_dim_loc,
        num_experts_loc=cfg.num_experts_loc,
        a_dtype=cfg.a_dtype,
        w1_dtype=cfg.w1_dtype,
        h_dtype=cfg.h_dtype,
        act=cfg.act,
        tile_mode=eff_mode,
        mfma_shape=cfg.mfma_shape,
        is_guinterleave=cfg.is_guinterleave,
        keep_h_in_lds=True,
        hss_preshuffled=cfg.hss_preshuffled,
    )
    tp = resolve_tile_params(lds_cfg)
    BM_TOTAL = tp["bm_total"]
    BM_HALF = BM_TOTAL // 2
    BN_I = tp["bn_i"]
    W1_AUX = tp["w1_aux"]

    D = cfg.model_dim
    I_LOC = cfg.inter_dim_loc
    E_LOC = cfg.num_experts_loc
    A_FP8 = cfg.a_dtype == "fp8"
    W_FP8 = cfg.w1_dtype == "fp8"
    H_FP8 = cfg.h_dtype == "fp8"

    BK = 128
    K_STEPS = D // BK
    KH_X = BK if A_FP8 else BK // 2
    KH_W = BK if W_FP8 else BK // 2
    A_ROW_BYTES = D if A_FP8 else D // 2
    XS_ROW_BYTES = D // 32
    W1_ROW_BYTES = D if W_FP8 else D // 2
    W1_EXP_BYTES = 2 * I_LOC * W1_ROW_BYTES
    W1S_K_PAD8 = ((D // 32 + 7) // 8) * 8
    W1S_EXP_BYTES = (2 * I_LOC) * W1S_K_PAD8

    N_SLICES = (I_LOC + BN_I - 1) // BN_I
    NR = BN_I // 64
    M_CHUNKS = BM_HALF // 16

    H_ROW_BYTES = I_LOC if H_FP8 else I_LOC // 2
    SN8_D = ((I_LOC // 32) + 7) // 8
    HSS_CHUNK_DW = SN8_D * 64

    OFF_SX0 = 0
    SX_STAGE_BYTES = BM_TOTAL * KH_X
    OFF_SX1 = OFF_SX0 + SX_STAGE_BYTES
    OFF_SW0 = OFF_SX1 + SX_STAGE_BYTES
    SW_STAGE_BYTES = 2 * BN_I * KH_W
    OFF_SW1 = OFF_SW0 + SW_STAGE_BYTES
    OFF_SXS0 = OFF_SW1 + SW_STAGE_BYTES
    XS_GRP_BYTES = max(BM_HALF, 64) * 16
    SXS_STAGE_BYTES = 2 * XS_GRP_BYTES
    EPI_STRIDE_F32 = BN_I + 4

    tid = fx.Int32(fx.thread_idx.x)
    wave = tid >> fx.Int32(6)
    lane = tid & fx.Int32(63)
    grp = wave >> fx.Int32(2)
    w_in_grp = wave & fx.Int32(3)
    lane_div_16 = lane >> fx.Int32(4)
    lane_mod_16 = lane & fx.Int32(15)

    e = isa._uni_i32(_g_i32_ld(sorted_eids_va + fx.Int64(s_tile_i32) * fx.Int64(4)))
    if (e >= fx.Int32(0)) & (e < fx.Int32(E_LOC)):
        m_row = s_tile_i32 * fx.Int32(BM_TOTAL)
        m_half_base = m_row + grp * fx.Int32(BM_HALF)

        xq_rsrc = isa.buf_rsrc(xq_va, fx.Int64(t_in_i32) * fx.Int64(A_ROW_BYTES))
        xs_rsrc = isa.buf_rsrc(xs_va, fx.Int64(t_in_i32) * fx.Int64(XS_ROW_BYTES))
        w1_rsrc = isa.buf_rsrc(
            w1_va + fx.Int64(e) * fx.Int64(W1_EXP_BYTES), W1_EXP_BYTES
        )
        w1s_rsrc = isa.buf_rsrc(
            w1s_va + fx.Int64(e) * fx.Int64(W1S_EXP_BYTES), W1S_EXP_BYTES
        )

        row_valid_mask = fx.Int32(0)
        for gi in range_constexpr(M_CHUNKS):
            r_probe = m_half_base + fx.Int32(gi * 16) + (lane & fx.Int32(15))
            sid_p = _g_i32_ld(sorted_ids_va + fx.Int64(r_probe) * fx.Int64(4))
            tok_p = sid_p & fx.Int32(0xFFFFFF)
            any_v = fx.Int64(
                rocdl.ballot(fx.Int64.ir_type, (tok_p < t_in_i32).ir_value())
            )
            bit = (any_v != fx.Int64(0)).select(fx.Int32(1 << gi), fx.Int32(0))
            row_valid_mask = row_valid_mask | isa._uni_i32(bit)

        lanes_per_row_x = KH_X // 16
        rows_per_dma_x = 64 // lanes_per_row_x
        x_dma_calls = max(1, (BM_HALF + 4 * rows_per_dma_x - 1) // (4 * rows_per_dma_x))
        W1_TILE16_BYTES = W1_ROW_BYTES * 16
        W1_KSTEP_BYTES = 2048 if W_FP8 else 1024
        N_TILES_I = BN_I // 16
        W1_HALF_BYTES = N_TILES_I * KH_W * 16

        x_voffs: list[fx.Int32] = []
        for dc in range_constexpr(x_dma_calls):
            row_in_half = (fx.Int32(dc * 4) + w_in_grp) * fx.Int32(rows_per_dma_x) + (
                lane // fx.Int32(lanes_per_row_x)
            )
            in_half = row_in_half < fx.Int32(BM_HALF)
            safe_r = in_half.select(row_in_half, fx.Int32(0))
            sid = _g_i32_ld(
                sorted_ids_va + fx.Int64(m_half_base + safe_r) * fx.Int64(4)
            )
            tok = sid & fx.Int32(0xFFFFFF)
            ok = in_half & (tok < t_in_i32)
            swz = _lds_swizzle_x(safe_r, cfg.a_dtype)
            col_x = ((lane % fx.Int32(lanes_per_row_x)) * fx.Int32(16)) ^ swz
            x_voffs.append(
                ok.select(tok * fx.Int32(A_ROW_BYTES) + col_x, fx.Int32(cl.DROP_OFF))
            )

        r_in_half_xs = lane
        in_half_xs = r_in_half_xs < fx.Int32(BM_HALF)
        safe_r_xs = in_half_xs.select(r_in_half_xs, fx.Int32(0))
        sid_xs = _g_i32_ld(
            sorted_ids_va + fx.Int64(m_half_base + safe_r_xs) * fx.Int64(4)
        )
        tok_xs = sid_xs & fx.Int32(0xFFFFFF)
        xs_voff = (in_half_xs & (tok_xs < t_in_i32)).select(
            tok_xs * fx.Int32(XS_ROW_BYTES), fx.Int32(cl.DROP_OFF)
        )

        def _issue_x_dma(k_step: fx.Int32, slot_i: int) -> None:
            lds_base_s = fx.Int32(lds_base_i32 + (OFF_SX0 if slot_i == 0 else OFF_SX1))
            soff_x = k_step * fx.Int32(KH_X)
            for dc in range_constexpr(x_dma_calls):
                r_w = (fx.Int32(dc * 4) + w_in_grp) * fx.Int32(rows_per_dma_x)
                if r_w < fx.Int32(BM_HALF):
                    gi_w = r_w >> fx.Int32(4)
                    if (row_valid_mask & (fx.Int32(1) << gi_w)) != fx.Int32(0):
                        x_lds_off = grp * fx.Int32(BM_HALF * KH_X) + (
                            fx.Int32(dc * 4) + w_in_grp
                        ) * fx.Int32(rows_per_dma_x * KH_X)
                        isa.buf_dma_lds_16b(
                            lds_base_s + x_lds_off,
                            xq_rsrc,
                            x_voffs[dc],
                            soff_x,
                            uniform_lds=True,
                            aux=isa.AUX_NONE,
                        )

        def _issue_xs_dma(k_chunk4: fx.Int32, slot_i: fx.Int32) -> None:
            lds_base_s = fx.Int32(lds_base_i32 + OFF_SXS0) + slot_i * fx.Int32(
                SXS_STAGE_BYTES
            )
            if w_in_grp == fx.Int32(0):
                isa.buf_dma_lds_16b(
                    lds_base_s + grp * fx.Int32(XS_GRP_BYTES),
                    xs_rsrc,
                    xs_voff,
                    k_chunk4 * fx.Int32(16),
                    uniform_lds=True,
                    aux=isa.AUX_NONE,
                )

        mem_4x1 = fx.make_layout(4, 1)
        for n_slice_c in range_constexpr(N_SLICES):
            n_slice_tile_base = fx.Int32(n_slice_c * (BN_I // 16))

            def _issue_w1_dma_grp(
                k_step: fx.Int32, slot_i: int, my_grp: fx.Int32
            ) -> None:
                lds_base_s = fx.Int32(
                    lds_base_i32 + (OFF_SW0 if slot_i == 0 else OFF_SW1)
                ) + my_grp * fx.Int32(W1_HALF_BYTES)
                soff_k = k_step * fx.Int32(W1_KSTEP_BYTES)
                n_passes = (N_TILES_I + 3) // 4
                for np in range_constexpr(n_passes):
                    t_local = fx.Int32(np * 4) + w_in_grp
                    if t_local < fx.Int32(N_TILES_I):
                        n_tile_g = n_slice_tile_base + t_local  # noqa: B023
                        in_i = n_tile_g < fx.Int32(I_LOC // 16)
                        if const_expr(cfg.is_guinterleave):
                            phys_tile = n_tile_g * fx.Int32(2) + my_grp
                        else:
                            phys_tile = my_grp * fx.Int32(I_LOC // 16) + n_tile_g
                        base_tile_off = phys_tile * fx.Int32(W1_TILE16_BYTES)
                        lds_tile_off = t_local * fx.Int32(16 * KH_W)
                        if const_expr(W_FP8):
                            for kh in range_constexpr(2):
                                voff = in_i.select(
                                    base_tile_off
                                    + fx.Int32(kh * 1024)
                                    + lane * fx.Int32(16),
                                    fx.Int32(cl.DROP_OFF),
                                )
                                isa.buf_dma_lds_16b(
                                    lds_base_s + lds_tile_off + fx.Int32(kh * 1024),
                                    w1_rsrc,
                                    voff,
                                    soff_k,
                                    uniform_lds=True,
                                    aux=W1_AUX,
                                )
                        else:
                            voff = in_i.select(
                                base_tile_off + lane * fx.Int32(16),
                                fx.Int32(cl.DROP_OFF),
                            )
                            isa.buf_dma_lds_16b(
                                lds_base_s + lds_tile_off,
                                w1_rsrc,
                                voff,
                                soff_k,
                                uniform_lds=True,
                                aux=W1_AUX,
                            )

            def _load_w1_scales(
                k_step: fx.Int32,
            ) -> tuple[list[fx.Int32], list[fx.Int32]]:
                k256 = k_step >> fx.Int32(1)
                n_k256 = W1S_K_PAD8 // 8
                sg: list[fx.Int32] = []
                su: list[fx.Int32] = []
                for j in range_constexpr(NR):
                    n_tile_g = (
                        n_slice_tile_base  # noqa: B023
                        + w_in_grp * fx.Int32(NR)
                        + fx.Int32(j)
                    )
                    in_i = n_tile_g < fx.Int32(I_LOC // 16)
                    sh = (n_tile_g & fx.Int32(1)) * fx.Int32(8)
                    if const_expr(cfg.is_guinterleave):
                        off = (n_tile_g * fx.Int32(n_k256) + k256) * fx.Int32(
                            256
                        ) + lane * fx.Int32(4)
                        v = isa.buf_load_i32(
                            w1s_rsrc,
                            in_i.select(off, fx.Int32(cl.DROP_OFF)),
                            0,
                            aux=W1_AUX,
                        )
                        sg.append(v)
                        su.append(v)
                    else:
                        n32_g = n_tile_g >> fx.Int32(1)
                        n32_u = fx.Int32(I_LOC // 32) + n32_g
                        off_g = (n32_g * fx.Int32(n_k256) + k256) * fx.Int32(
                            256
                        ) + lane * fx.Int32(4)
                        off_u = (n32_u * fx.Int32(n_k256) + k256) * fx.Int32(
                            256
                        ) + lane * fx.Int32(4)
                        vg = isa.buf_load_i32(
                            w1s_rsrc,
                            in_i.select(off_g, fx.Int32(cl.DROP_OFF)),
                            0,
                            aux=W1_AUX,
                        )
                        vu = isa.buf_load_i32(
                            w1s_rsrc,
                            in_i.select(off_u, fx.Int32(cl.DROP_OFF)),
                            0,
                            aux=W1_AUX,
                        )
                        sg.append(fx.Int32(fx.Uint32(vg) >> fx.Uint32(sh)))
                        su.append(fx.Int32(fx.Uint32(vu) >> fx.Uint32(sh)))
                return sg, su

            def _do_mfma_step(
                k_in_4: fx.Int32,
                k_half_c: int,
                slot_i: int,
                xs_slot_i: fx.Int32,
                acc_g,
                acc_u,
                ws_g: list[fx.Int32],
                ws_u: list[fx.Int32],
            ) -> None:
                sx_base = fx.Int32(lds_base_i32 + (OFF_SX0 if slot_i == 0 else OFF_SX1))
                sw_base = fx.Int32(lds_base_i32 + (OFF_SW0 if slot_i == 0 else OFF_SW1))
                sxs_base = fx.Int32(lds_base_i32 + OFF_SXS0) + xs_slot_i * fx.Int32(
                    SXS_STAGE_BYTES
                )
                a_frags: list[fx.Vector] = []
                xs_vals: list[fx.Int32] = []
                for gi in range_constexpr(M_CHUNKS):
                    row_lds = fx.Int32(gi * 16) + lane_mod_16
                    row_grp_lds = grp * fx.Int32(BM_HALF) + row_lds
                    swz = _lds_swizzle_x(row_grp_lds, cfg.a_dtype)
                    row_off = sx_base + row_grp_lds * fx.Int32(KH_X)
                    if const_expr(A_FP8):
                        lo_c = (lane_div_16 * fx.Int32(16)) ^ swz
                        hi_c = (lane_div_16 * fx.Int32(16) + fx.Int32(64)) ^ swz
                        a_frags.append(
                            _lds_ld_v4i32(row_off, lo_c).shuffle(
                                _lds_ld_v4i32(row_off, hi_c), list(range(8))
                            )
                        )
                    else:
                        c = (lane_div_16 * fx.Int32(16)) ^ swz
                        a_frags.append(_lds_ld_v4i32(row_off, c))
                    xs_off = (
                        grp * fx.Int32(XS_GRP_BYTES)
                        + row_lds * fx.Int32(16)
                        + k_in_4 * fx.Int32(4)
                        + lane_div_16
                    )
                    xs_vals.append(_lds_ld_u8(sxs_base, xs_off))

                def _load_w_pair_lds(j_idx: int) -> tuple[fx.Vector, fx.Vector]:
                    t_local = w_in_grp * fx.Int32(NR) + fx.Int32(j_idx)
                    g_off = sw_base + t_local * fx.Int32(16 * KH_W)
                    u_off = (
                        sw_base
                        + fx.Int32(W1_HALF_BYTES)
                        + t_local * fx.Int32(16 * KH_W)
                    )
                    if const_expr(W_FP8):
                        lo_off = lane_div_16 * fx.Int32(256) + lane_mod_16 * fx.Int32(
                            16
                        )
                        hi_off = lo_off + fx.Int32(1024)
                        return (
                            _lds_ld_v4i32(g_off, lo_off).shuffle(
                                _lds_ld_v4i32(g_off, hi_off), list(range(8))
                            ),
                            _lds_ld_v4i32(u_off, lo_off).shuffle(
                                _lds_ld_v4i32(u_off, hi_off), list(range(8))
                            ),
                        )
                    c_off = lane_div_16 * fx.Int32(256) + lane_mod_16 * fx.Int32(16)
                    return (
                        _lds_ld_v4i32(g_off, c_off),
                        _lds_ld_v4i32(u_off, c_off),
                    )

                wg_cur, wu_cur = _load_w_pair_lds(0)
                isa.wait_lgkmcnt(0)
                rocdl.sched_barrier(0)
                isa.s_setprio(1)
                for j in range_constexpr(NR):
                    if const_expr(j + 1 < NR):
                        wg_nxt, wu_nxt = _load_w_pair_lds(j + 1)
                    op_g = k_half_c * 2
                    op_u = k_half_c * 2 + (1 if cfg.is_guinterleave else 0)
                    for gi in range_constexpr(M_CHUNKS):
                        if (row_valid_mask & fx.Int32(1 << gi)) != fx.Int32(0):
                            acc_g[gi][j].store(
                                isa.mfma_scale_16x16x128(
                                    wg_cur,
                                    a_frags[gi],
                                    acc_g[gi][j].load(),
                                    ws_g[j],
                                    xs_vals[gi],
                                    w_fp8=W_FP8,
                                    x_fp8=A_FP8,
                                    opsel_w=op_g,
                                    opsel_x=0,
                                )
                            )
                            acc_u[gi][j].store(
                                isa.mfma_scale_16x16x128(
                                    wu_cur,
                                    a_frags[gi],
                                    acc_u[gi][j].load(),
                                    ws_u[j],
                                    xs_vals[gi],
                                    w_fp8=W_FP8,
                                    x_fp8=A_FP8,
                                    opsel_w=op_u,
                                    opsel_x=0,
                                )
                            )
                    if const_expr(j + 1 < NR):
                        wg_cur, wu_cur = wg_nxt, wu_nxt
                    rocdl.sched_barrier(0)
                isa.s_setprio(0)
                rocdl.sched_barrier(0)

            acc_g = [
                [fx.make_rmem_tensor(mem_4x1, fx.Float32) for _ in range_constexpr(NR)]
                for _ in range_constexpr(M_CHUNKS)
            ]
            acc_u = [
                [fx.make_rmem_tensor(mem_4x1, fx.Float32) for _ in range_constexpr(NR)]
                for _ in range_constexpr(M_CHUNKS)
            ]
            for gi in range_constexpr(M_CHUNKS):
                for j in range_constexpr(NR):
                    acc_g[gi][j].store(fx.full(4, 0.0, fx.Float32))
                    acc_u[gi][j].store(fx.full(4, 0.0, fx.Float32))

            _issue_x_dma(fx.Int32(0), 0)
            _issue_xs_dma(fx.Int32(0), fx.Int32(0))
            _issue_w1_dma_grp(fx.Int32(0), 0, grp)
            ws_g_cur, ws_u_cur = _load_w1_scales(fx.Int32(0))
            isa.wait_vmcnt_barrier(0)
            isa.wait_vmcnt(0)

            if grp == fx.Int32(0):
                k_base = fx.Int32(0)
                xs_cur = fx.Int32(0)
                while k_base < fx.Int32(K_STEPS):
                    xs_nxt = xs_cur ^ fx.Int32(1)
                    k_hi2 = k_base & fx.Int32(2)
                    for ks_sub in range_constexpr(2):
                        cur_slot = ks_sub & 1
                        nxt_slot = (ks_sub + 1) & 1
                        k_half_c = ks_sub & 1
                        k_in_4 = k_hi2 + fx.Int32(ks_sub)
                        k_nxt = k_base + fx.Int32(ks_sub + 1)
                        has_next = k_nxt < fx.Int32(K_STEPS)
                        need_xs_dma = has_next & ((k_nxt & fx.Int32(3)) == fx.Int32(0))
                        _do_mfma_step(
                            k_in_4,
                            k_half_c,
                            cur_slot,
                            xs_cur,
                            acc_g,
                            acc_u,
                            ws_g_cur,
                            ws_u_cur,
                        )
                        isa.s_barrier()
                        if has_next:
                            _issue_x_dma(k_nxt, nxt_slot)
                            _issue_w1_dma_grp(k_nxt, nxt_slot, grp)
                            if const_expr(ks_sub == 1):  # noqa: SIM102
                                if need_xs_dma:
                                    _issue_xs_dma(k_nxt >> fx.Int32(2), xs_nxt)
                            ws_g_cur, ws_u_cur = _load_w1_scales(k_nxt)
                        isa.wait_vmcnt_barrier(0)
                        isa.wait_vmcnt(0)
                    k_base = k_base + fx.Int32(2)
                    xs_cur = (k_base >> fx.Int32(2)) & fx.Int32(1)
            else:
                k_base = fx.Int32(0)
                xs_cur = fx.Int32(0)
                while k_base < fx.Int32(K_STEPS):
                    xs_nxt = xs_cur ^ fx.Int32(1)
                    k_hi2 = k_base & fx.Int32(2)
                    for ks_sub in range_constexpr(2):
                        cur_slot = ks_sub & 1
                        nxt_slot = (ks_sub + 1) & 1
                        k_half_c = ks_sub & 1
                        k_in_4 = k_hi2 + fx.Int32(ks_sub)
                        k_nxt = k_base + fx.Int32(ks_sub + 1)
                        has_next = k_nxt < fx.Int32(K_STEPS)
                        need_xs_dma = has_next & ((k_nxt & fx.Int32(3)) == fx.Int32(0))
                        ws_g_nxt, ws_u_nxt = ws_g_cur, ws_u_cur
                        if has_next:
                            _issue_x_dma(k_nxt, nxt_slot)
                            _issue_w1_dma_grp(k_nxt, nxt_slot, grp)
                            if const_expr(ks_sub == 1):  # noqa: SIM102
                                if need_xs_dma:
                                    _issue_xs_dma(k_nxt >> fx.Int32(2), xs_nxt)
                            ws_g_nxt, ws_u_nxt = _load_w1_scales(k_nxt)
                        isa.s_barrier()
                        _do_mfma_step(
                            k_in_4,
                            k_half_c,
                            cur_slot,
                            xs_cur,
                            acc_g,
                            acc_u,
                            ws_g_cur,
                            ws_u_cur,
                        )
                        ws_g_cur, ws_u_cur = ws_g_nxt, ws_u_nxt
                        isa.wait_vmcnt_barrier(0)
                        isa.wait_vmcnt(0)
                    k_base = k_base + fx.Int32(2)
                    xs_cur = (k_base >> fx.Int32(2)) & fx.Int32(1)

            situ_rcp1 = fx.Float32(1.0) / situ_beta1
            situ_rcp2 = fx.Float32(1.0) / situ_beta2
            situ_p = _act.situ_params(
                situ_beta1, situ_rcp1, situ_beta2, situ_rcp2, clamp_limit
            )
            act_mode = (
                "situv2"
                if cfg.act == "situ_glu"
                else ("swiglu" if cfg.act == "clamped_swiglu" else cfg.act)
            )

            for gi in range_constexpr(M_CHUNKS):
                if (row_valid_mask & fx.Int32(1 << gi)) != fx.Int32(0):
                    row_local = (
                        grp * fx.Int32(BM_HALF) + fx.Int32(gi * 16) + lane_mod_16
                    )
                    for j in range_constexpr(NR):
                        col_base = (
                            w_in_grp * fx.Int32(NR * 16)
                            + fx.Int32(j * 16)
                            + lane_div_16 * fx.Int32(4)
                        )
                        g_vec = acc_g[gi][j].load()
                        u_vec = acc_u[gi][j].load()
                        gs = [fx.Float32(g_vec[v]) for v in range_constexpr(4)]
                        us = [fx.Float32(u_vec[v]) for v in range_constexpr(4)]
                        hs = _act.gate_up_act(act_mode, gs, us, situ_p)
                        if const_expr(H_FP8):
                            hs = [hv.to(fx.BFloat16).to(fx.Float32) for hv in hs]
                        for v in range_constexpr(4):
                            off = (
                                row_local * fx.Int32(EPI_STRIDE_F32)
                                + col_base
                                + fx.Int32(v)
                            ) * fx.Int32(4)
                            _lds_st_f32(lds_base_i32, off, hs[v])
                        rocdl.sched_barrier(0)
            isa.s_barrier()

            N_GRP32 = BN_I // 32
            total_tasks = BM_TOTAL * N_GRP32
            sub_id = tid >> fx.Int32(4)
            c_in_16 = tid & fx.Int32(15)
            t_idx = sub_id
            while t_idx < fx.Int32(total_tasks):
                r_loc = t_idx // fx.Int32(N_GRP32)
                g32_loc = t_idx % fx.Int32(N_GRP32)
                col_g = fx.Int32(n_slice_c * BN_I) + g32_loc * fx.Int32(32)
                in_col = col_g < fx.Int32(I_LOC)

                lds_r_off = r_loc * fx.Int32(EPI_STRIDE_F32 * 4) + (
                    g32_loc * fx.Int32(32) + c_in_16 * fx.Int32(2)
                ) * fx.Int32(4)
                v0 = _lds_ld_f32(lds_base_i32, lds_r_off)
                v1 = _lds_ld_f32(lds_base_i32, lds_r_off + fx.Int32(4))
                v0 = in_col.select(v0, fx.Float32(0.0))
                v1 = in_col.select(v1, fx.Float32(0.0))

                pair_abs = v0.maximumf(-v0).maximumf(v1.maximumf(-v1))
                amax_32 = isa.dpp_amax_16(pair_abs)
                if const_expr(H_FP8):
                    e8, sc = isa.e8m0_from_amax_fp8(amax_32)
                else:
                    e8, sc = isa.e8m0_from_amax_fp4(amax_32)

                if c_in_16 == fx.Int32(0):
                    sc_val = in_col.select(e8, fx.Int32(0x7F))
                    n_col_32 = col_g >> fx.Int32(5)
                    if const_expr(cfg.hss_preshuffled):
                        if n_col_32 < fx.Int32(SN8_D * 8):
                            chunk32 = r_loc >> fx.Int32(5)
                            r_in_32 = r_loc & fx.Int32(31)
                            ku = n_col_32 >> fx.Int32(3)
                            k_in_4 = n_col_32 & fx.Int32(3)
                            k_half = (n_col_32 >> fx.Int32(2)) & fx.Int32(1)
                            r_in_16 = r_in_32 & fx.Int32(15)
                            r_half = r_in_32 >> fx.Int32(4)
                            dw_off = (
                                chunk32 * fx.Int32(HSS_CHUNK_DW)
                                + ku * fx.Int32(64)
                                + k_in_4 * fx.Int32(16)
                                + r_in_16
                            )
                            byte_pos = (k_half << fx.Int32(1)) | r_half
                            _lds_st_i8(
                                lds_base_i32,
                                lds_out_hss_off + dw_off * fx.Int32(4) + byte_pos,
                                sc_val,
                            )
                    else:
                        stride_s = ((I_LOC // 32 + 15) // 16) * 16
                        _lds_st_i8(
                            lds_base_i32,
                            lds_out_hss_off + r_loc * fx.Int32(stride_s) + n_col_32,
                            sc_val,
                        )

                if in_col:
                    if const_expr(H_FP8):
                        if c_in_16 < fx.Int32(8):
                            base4 = r_loc * fx.Int32(EPI_STRIDE_F32 * 4) + (
                                g32_loc * fx.Int32(32) + c_in_16 * fx.Int32(4)
                            ) * fx.Int32(4)
                            f4 = [
                                _lds_ld_f32(lds_base_i32, base4 + fx.Int32(k * 4))
                                for k in range_constexpr(4)
                            ]
                            pk = isa.pack_fp8x4_f32(f4, sc)
                            h_off = (
                                lds_out_hq_off
                                + r_loc * fx.Int32(H_ROW_BYTES)
                                + col_g
                                + c_in_16 * fx.Int32(4)
                            )
                            _lds_st_i32(lds_base_i32, h_off, pk)
                    else:
                        if c_in_16 < fx.Int32(4):
                            base8 = r_loc * fx.Int32(EPI_STRIDE_F32 * 4) + (
                                g32_loc * fx.Int32(32) + c_in_16 * fx.Int32(8)
                            ) * fx.Int32(4)
                            f8 = [
                                _lds_ld_f32(lds_base_i32, base8 + fx.Int32(k * 4))
                                for k in range_constexpr(8)
                            ]
                            pk = isa.pack_fp4x8_f32(f8, sc)
                            h_off = (
                                lds_out_hq_off
                                + r_loc * fx.Int32(H_ROW_BYTES)
                                + (col_g >> fx.Int32(1))
                                + c_in_16 * fx.Int32(4)
                            )
                            _lds_st_i32(lds_base_i32, h_off, pk)
                t_idx = t_idx + fx.Int32(32)

            if const_expr(
                n_slice_c == N_SLICES - 1
                and cfg.hss_preshuffled
                and (I_LOC // 32) < SN8_D * 8
            ):
                tail_cols = SN8_D * 8 - (I_LOC // 32)
                total_tail = BM_TOTAL * tail_cols
                if tid < fx.Int32(total_tail):
                    tr = tid // fx.Int32(tail_cols)
                    tc = fx.Int32(I_LOC // 32) + (tid % fx.Int32(tail_cols))
                    chunk32 = tr >> fx.Int32(5)
                    r_in_32 = tr & fx.Int32(31)
                    ku = tc >> fx.Int32(3)
                    k_in_4 = tc & fx.Int32(3)
                    k_half = (tc >> fx.Int32(2)) & fx.Int32(1)
                    r_in_16 = r_in_32 & fx.Int32(15)
                    r_half = r_in_32 >> fx.Int32(4)
                    dw_off = (
                        chunk32 * fx.Int32(HSS_CHUNK_DW)
                        + ku * fx.Int32(64)
                        + k_in_4 * fx.Int32(16)
                        + r_in_16
                    )
                    byte_pos = (k_half << fx.Int32(1)) | r_half
                    _lds_st_i8(
                        lds_base_i32,
                        lds_out_hss_off + dw_off * fx.Int32(4) + byte_pos,
                        fx.Int32(0x7F),
                    )
            isa.s_barrier()


def compile_gemm1_8w(cfg: Gemm1Config):
    """Compile standalone 1x8-wave GEMM1+Act+MXQuant kernel (grid=(256,1,1), block=(512,1,1))."""
    lds_bytes = compute_gemm1_lds_bytes(cfg)
    if lds_bytes > cl.MAX_LDS_BYTES:
        raise ValueError(
            f"LDS requirement {lds_bytes} B exceeds {cl.MAX_LDS_BYTES} B for {cfg}"
        )

    kname = (
        f"grand_moe_gemm1_8w_{cfg.a_dtype}_{cfg.w1_dtype}_{cfg.h_dtype}_"
        f"{cfg.act}_{resolve_tile_params(cfg)['tile_mode']}_"
        f"D{cfg.model_dim}_I{cfg.inter_dim_loc}_E{cfg.num_experts_loc}"
    )

    @fx.struct
    class SharedStorage:
        __annotations__ = {"arena": fx.Array[fx.Int8, lds_bytes, 16]}

    @flyc.kernel(name=kname, known_block_size=[cl.BLOCK_THREADS, 1, 1])
    def _gemm1_kernel(
        xq_va: fx.Int64,
        xs_va: fx.Int64,
        w1_va: fx.Int64,
        w1s_va: fx.Int64,
        sorted_ids_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        mgroup_tab_va: fx.Int64,
        total_m_tiles_va: fx.Int64,
        hq_va: fx.Int64,
        hss_va: fx.Int64,
        ctrl_va: fx.Int64,
        ipc_me_va: fx.Int64,
        err_va: fx.Int64,
        t_in_i32: fx.Int32,
        max_tiles_i32: fx.Int32,
        rank_i32: fx.Int32,
        epoch_i32: fx.Int32,
        situ_beta1: fx.Float32,
        situ_beta2: fx.Float32,
        clamp_limit: fx.Float32,
    ):
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_base_i32 = fx.Int32(fx.ptrtoint(lds.arena.ptr))
        emit_gemm1_8w_body(
            lds_base_i32,
            xq_va,
            xs_va,
            w1_va,
            w1s_va,
            sorted_ids_va,
            sorted_eids_va,
            mgroup_tab_va,
            total_m_tiles_va,
            hq_va,
            hss_va,
            ctrl_va,
            ipc_me_va,
            err_va,
            t_in_i32,
            max_tiles_i32,
            rank_i32,
            epoch_i32,
            situ_beta1,
            situ_beta2,
            clamp_limit,
            cfg=cfg,
        )

    @flyc.jit
    def _launch(
        xq_va: fx.Int64,
        xs_va: fx.Int64,
        w1_va: fx.Int64,
        w1s_va: fx.Int64,
        sorted_ids_va: fx.Int64,
        sorted_eids_va: fx.Int64,
        mgroup_tab_va: fx.Int64,
        total_m_tiles_va: fx.Int64,
        hq_va: fx.Int64,
        hss_va: fx.Int64,
        ctrl_va: fx.Int64,
        ipc_me_va: fx.Int64,
        err_va: fx.Int64,
        t_in_i32: fx.Int32,
        max_tiles_i32: fx.Int32,
        rank_i32: fx.Int32,
        epoch_i32: fx.Int32,
        situ_beta1: fx.Float32,
        situ_beta2: fx.Float32,
        clamp_limit: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        grid_cus = cl.NUM_CUS * 2 if lds_bytes <= (cl.MAX_LDS_BYTES // 2) else cl.NUM_CUS
        _gemm1_kernel(
            xq_va,
            xs_va,
            w1_va,
            w1s_va,
            sorted_ids_va,
            sorted_eids_va,
            mgroup_tab_va,
            total_m_tiles_va,
            hq_va,
            hss_va,
            ctrl_va,
            ipc_me_va,
            err_va,
            t_in_i32,
            max_tiles_i32,
            rank_i32,
            epoch_i32,
            situ_beta1,
            situ_beta2,
            clamp_limit,
        ).launch(
            grid=(grid_cus, 1, 1),
            block=(cl.BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return isa.fast_launcher(_launch)
