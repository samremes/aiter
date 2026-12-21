# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shared constants, ABI offsets, and layout helpers for Grand MoE."""

from __future__ import annotations

import math
import os

# ---------------------------------------------------------------------------
# Hardware, Workgroup & MX Quantization Constants (gfx950 / CDNA4)
# ---------------------------------------------------------------------------
NUM_CUS = 256
XCD_COUNT = 8
CUS_PER_XCD = 32
WAVE_LANES = 64
WAVES_PER_WG = 8
BLOCK_THREADS = 512
MAX_VGPRS_8W = 256
MAX_LDS_BYTES = 163_840

MX_SCALE_GROUP = 32
INT4_BLOCK_ELEMS = 2048
INT4_BLOCK_BYTES = 1168
MXFP8_CHUNK_ELEMS = 512
MXFP8_CHUNK_BYTES = 528

EVEN_SDMA_ENGINE_MASK = 0x55555555
Q_PER_PEER = 2
SDMA_RING_BYTES = 262_144
SDMA_SLOT_BYTES = 128
SDMA_BATCH_SLOT_BYTES = 256
CU_PUSH_MAX_PHASE_BYTES = 4 * 1024 * 1024
REALTIME_HZ = 100_000_000
DEFAULT_TIMEOUT_S = float(os.environ.get("GRAND_MOE_TIMEOUT_S", "60.0"))
DEFAULT_TIMEOUT_TICKS = max(1, int(DEFAULT_TIMEOUT_S * REALTIME_HZ))
DROP_OFF = 0x7FFFFFF0

SUPPORTED_MODEL_DIMS = (2048, 2560, 3584, 4096, 4608, 5120, 6144, 7168, 8192)

# ---------------------------------------------------------------------------
# Sticky Error Bitmasks (written via system-scope atomic OR)
# ---------------------------------------------------------------------------
ERR_RING_FULL = 1
ERR_COMMIT = 2
ERR_QUIET = 4
ERR_FLAG = 8
ERR_CTRL = 16

# ---------------------------------------------------------------------------
# H_* 128-Byte (16 x int64) User-Mode SDMA Queue Handle Table ABI
# ---------------------------------------------------------------------------
MAX_QUEUES = 16
H_WORDS_PER_QUEUE = 16
H_ROW_BYTES = H_WORDS_PER_QUEUE * 8

H_RING = 0
H_RING_BYTES = 1
H_RPTR = 2
H_WPTR = 3
H_DOORBELL = 4
H_RESERVE = 5
H_COMMIT = 6
H_RPTR_CACHE = 7
H_QUIET_ADDR = 8
H_QUIET_SEQ = 9
H_ENGINE = 10
H_PEER = 11
H_SHADOW = 12
H_VALID = 13
H_ERR = 14
H_POLL_READY = 15

# ---------------------------------------------------------------------------
# 2-Slot (epoch & 1) Device Control Buffer (int32 words)
# ---------------------------------------------------------------------------
CTRL_MAX_WINS = 16
CTRL_MAX_DISP_GRPS = 16
CTRL_WORDS_PER_SLOT = 131_072
CTRL_SLOTS = 2
CTRL_TOTAL_WORDS = CTRL_WORDS_PER_SLOT * CTRL_SLOTS
CTRL_CLEAR_PREFIX_WORDS = 16_384

CTRL_P1_WGS_DONE = 0
CTRL_ALL_DONE = 1
CTRL_ACTIVE_TILES = 2
CTRL_M_LOCAL = 3
CTRL_UNPACK_DONE = 4
CTRL_G1_DONE = 5
CTRL_P2_DONE = 6
CTRL_AG_BAND_DONE_BASE = 16
CTRL_ERR = 31

CTRL_WIN_READY_BASE = 32
CTRL_DISP_GRP_READY_BASE = 48
CTRL_ENC_DONE_BASE = 64
CTRL_RED_DONE_BASE = 80
CTRL_COMB_BAND_DONE_BASE = 96

CTRL_ENC_CLAIM_BASE = 128
CTRL_RED_CLAIM_BASE = 640
CTRL_EPI_XCD_CUR_BASE = 1152
CTRL_GEMM1_XCD_CUR_BASE = 1408
CTRL_GEMM2_XCD_CUR_BASE = 1664
CTRL_BAND_ENC_DONE_BASE = 5760
CTRL_SLOT_CREDITS_BASE = 9856
CTRL_TRACK1_BASE = 9_920  # 9920..11099 reserved for Track 1 (Phase 2 / GEMM2)
CTRL_TRACK2_BASE = 11_100  # 11100..12287 reserved for Track 2 (EP preamble)
CTRL_T2_META_DONE = CTRL_TRACK2_BASE + 0  # [8] peer meta push WG-done counters
CTRL_T2_PLAN_DONE = CTRL_TRACK2_BASE + 16  # [8] multi-WG pack_plan done counters
CTRL_T2_PLAN_READY = CTRL_TRACK2_BASE + 32  # [8] multi-WG pack_plan scan-ready flags
CTRL_T2_PLAN_WG_CNT = CTRL_TRACK2_BASE + 64  # [8 * 32] per-(peer, wg) hit counts
CTRL_T2_PLAN_WG_OFF = (
    CTRL_TRACK2_BASE + 320
)  # [8 * 64] per-(peer, wg) exclusive offs + total
CTRL_T2_QP_DONE = CTRL_TRACK2_BASE + 832  # [16] per-stripe quant_pack WG-done counters
CTRL_T2_SDMA_STAGE = CTRL_TRACK2_BASE + 848  # [1] in-order stripe SDMA commit cursor
CTRL_GEMM1_GRP_XCD_CUR_BASE = 12_288  # 16 groups * 8 XCDs * 32 words = 4096 words
CTRL_HRDY_BASE = 16_384
CTRL_FULL_CLEAR_WORDS = CTRL_HRDY_BASE + CTRL_MAX_WINS * 16 * 32

# ---------------------------------------------------------------------------
# 128 x int64 (1 KiB) Call-Args Descriptor Table ABI (1-Pointer Kernel ABI)
# Slots 0..34, 62..63: static GrandMoeContext VAs (written once in __init__)
# Slots 35..61: dynamic per-call VAs & scalars (written by build_tile_meta)
# Slots 64..95: reserved for Track 1 (Phase 2 / GEMM2)
# Slots 96..127: reserved for Track 2 (EP preamble / dispatch / sort)
# ---------------------------------------------------------------------------
CA_NUM_SLOTS = 128

CA_HQ = 0
CA_HSS = 1
CA_SORTED_IDS = 2
CA_SORTED_WEIGHTS = 3
CA_NUM_VALID_IDS = 4
CA_ROUTE_DST_ROW = 5
CA_P_BUF0 = 6
CA_P_BUF1 = 7
CA_S8_BUF0 = 8
CA_S8_BUF1 = 9
CA_TOK_PART_OFF = 10
CA_DISP_RECV_ORDER = 11
CA_DISP_PEER_COUNTS = 12
CA_SEND_BUF = 13
CA_PEER_IPC_TAB = 14
CA_SDMA_HANDLES = 15
CA_ERR = 16
CA_RELAY_BOUNCE_TAB = 17
CA_RELAY_POLL_TAB = 18
CA_G2_MGROUP_TAB = 19
CA_TOTAL_G2_TILES = 20
CA_U_OWNER = 21
CA_OWNER_SQ = 22
CA_MGROUP_TAB = 23
CA_TOTAL_M_TILES = 24
CA_EXP_TILE_OFFS_G2 = 25
CA_ACTIVE_EXPS_G2 = 26
CA_NUM_ACTIVE_EXPS_G2 = 27
CA_DISP_SEND_IDX = 28
CA_DISP_SEND_CNTS = 29
CA_CTRL = 30
CA_IPC_ME = 31
CA_EPOCH = 32
CA_HRDY_EPOCH = 33
CA_SORTED_EIDS = 34

CA_XQ = 35
CA_XS = 36
CA_W1 = 37
CA_W1S = 38
CA_W2 = 39
CA_W2S = 40
CA_OUT = 41
CA_OUT_SCALE = 42
CA_RESIDUAL = 43
CA_RESIDUAL_OUT = 44
CA_NORM_WEIGHT = 45
CA_T_IN = 46
CA_T_GLOBAL = 47
CA_L_ROWS = 48
CA_VALID_OWNER_ROWS = 49
CA_VALID_ROWS_PER_RANK = 50
CA_M_PARTIAL_ROWS = 51
CA_MAX_TILES_G1 = 52
CA_XQ_B = 53
CA_XS_B = 54
CA_RANK = 55
CA_USE_ROUTE = 56
CA_USE_S8 = 57
CA_SITU_BETA1 = 58
CA_SITU_BETA2 = 59
CA_CLAMP_LIMIT = 60
CA_EPS = 61
CA_DISP_SEND_INV = 62
CA_PHASE_TRACE = 63
CA_TRACK1_BASE = 64  # 64..95 reserved for Track 1
CA_DIRECT_COMB_ME = CA_TRACK1_BASE + 0
CA_PEER_DIRECT_COMB_TAB = CA_TRACK1_BASE + 1
CA_TOPK_IDS = CA_TRACK1_BASE + 2
CA_DIRECT_COMB_SLOT_BYTES = CA_TRACK1_BASE + 3
CA_DIRECT_COMB_S8_OFF = CA_TRACK1_BASE + 4
CA_DIRECT_COMB_ORIG_ROW_OFF = CA_TRACK1_BASE + 5
CA_TRACK2_BASE = 96  # 96..127 reserved for Track 2
CA_DISP_PAY_ME = CA_TRACK2_BASE + 0
CA_PEER_DISP_PAY_TAB = CA_TRACK2_BASE + 1
CA_DISP_GRP_TILE_OFFS = CA_TRACK2_BASE + 2


# ---------------------------------------------------------------------------
# Frozen disp_inbox SoA Plane Offsets (for CUDAGraph-safe device-epoch parity)
#
# Per-parity-slot layout at B = disp_pay_me + disp_slot0_off + (epoch & 1)*disp_slot_bytes:
#   XQ           : [0, R*xq_b)                   row stride xq_b
#   XS           : [R*xq_b, +R*xs_b)             row stride xs_b
#   IDs          : [R*(xq_b+xs_b), +R*4*k)       row stride 4*k
#   Weights      : [..., +R*4*k)                 row stride 4*k
#   Return-order : [..., +R*4)                   row stride 4 (maps h -> d)
#
# Permutations (do NOT conflate h and d):
#   h = ascending-owner-hit index in disp_send_idx[p*L+h] / disp_send_inv[r*world+p]
#   d = expert-group-packed slot in pack_src_row[p*L+d] / wire_return_order[p*L+h]=d
#   u = src*L + d is the packed row index in sorted_ids (low 24 bits).
# ---------------------------------------------------------------------------
def disp_inbox_plane_offsets(
    world_l_rows: int, xq_b: int, xs_b: int, topk: int
) -> tuple[int, int, int, int, int]:
    """Return byte offsets (xq, xs, ids, weights, recv_order) inside a disp_inbox slot."""
    ids_b = topk * 4
    off_xq = 0
    off_xs = world_l_rows * xq_b
    off_ids = off_xs + world_l_rows * xs_b
    off_w = off_ids + world_l_rows * ids_b
    off_ord = off_w + world_l_rows * ids_b
    return off_xq, off_xs, off_ids, off_w, off_ord


# ---------------------------------------------------------------------------
# Uncached IPC Arena Header [0 .. 65536)
# ---------------------------------------------------------------------------
FLAG_REGION_BYTES = 65_536

PH_DISP_CNT = 0
PH_DISP_DATA = 1
PH_COMB_1HOP = 2
PH_COMB_AG = 3
PH_TP2_HOP1 = 4
PH_TP2_HOP2 = 5
NUM_IPC_PHASES = 6
MAX_IPC_SUB_IDX = 128
MAX_WORLD_RANKS = 8
N_AG_BANDS = 4
PH_COMB_1HOP_BAND_BASE = 64
PH_SP_HALO_SUB_IDX = 3
MAX_HALO_ROWS = 8
HALO_SLOTS = 4

IPC_EPOCH_FLAGS_BASE = 0
IPC_DISP_COUNTS_BASE = 49_152
IPC_COND_FLAGS_BASE = 50_176
IPC_POLL_TRIGGERS_BASE = 58_368


def flag_byte_offset(phase: int, sub_idx: int, src_rank: int) -> int:
    """Byte offset into the uncached IPC header for a uint64 epoch flag."""
    if not (0 <= phase < NUM_IPC_PHASES):
        raise ValueError(f"phase out of range: {phase}")
    if not (0 <= sub_idx < MAX_IPC_SUB_IDX):
        raise ValueError(f"sub_idx out of range: {sub_idx}")
    if not (0 <= src_rank < MAX_WORLD_RANKS):
        raise ValueError(f"src_rank out of range: {src_rank}")
    return ((phase * MAX_IPC_SUB_IDX + sub_idx) * MAX_WORLD_RANKS + src_rank) * 8


def disp_count_byte_offset(slot: int, src_rank: int, exp_grp: int) -> int:
    """Byte offset for uint32 disp_counts[slot=0..1][src_rank=0..7][exp_grp=0..15]."""
    if not (0 <= slot < 2 and 0 <= src_rank < 8 and 0 <= exp_grp < 16):
        raise ValueError(f"invalid disp_count index: ({slot}, {src_rank}, {exp_grp})")
    return IPC_DISP_COUNTS_BASE + ((slot * 8 + src_rank) * 16 + exp_grp) * 4


def cond_flag_byte_offset(slot: int, peer: int, sub_idx: int) -> int:
    """Byte offset for uint32 cond_flags[slot=0..1][peer=0..7][sub_idx=0..127]."""
    if not (0 <= slot < 2 and 0 <= peer < 8 and 0 <= sub_idx < MAX_IPC_SUB_IDX):
        raise ValueError(f"invalid cond_flag index: ({slot}, {peer}, {sub_idx})")
    return IPC_COND_FLAGS_BASE + ((slot * 8 + peer) * MAX_IPC_SUB_IDX + sub_idx) * 4


def poll_trigger_byte_offset(slot: int, idx: int) -> int:
    """Byte offset for uint32 poll_triggers[slot=0..1][idx=0..127]."""
    if not (0 <= slot < 2 and 0 <= idx < 128):
        raise ValueError(f"invalid poll_trigger index: ({slot}, {idx})")
    return IPC_POLL_TRIGGERS_BASE + (slot * 128 + idx) * 4


def disp_inbox_offset(slot: int, disp_slot_bytes: int) -> int:
    """4 KiB-aligned byte offset of the dispatch inbox for slot in {0, 1}."""
    if slot not in (0, 1):
        raise ValueError(f"slot must be 0 or 1, got {slot}")
    return FLAG_REGION_BYTES + slot * disp_slot_bytes


def comb_inbox_offset(slot: int, disp_end: int, comb_slot_bytes: int) -> int:
    """4 KiB-aligned byte offset of the 1-hop combine inbox for slot in {0, 1}."""
    if slot not in (0, 1):
        raise ValueError(f"slot must be 0 or 1, got {slot}")
    return disp_end + slot * comb_slot_bytes


def ag_inbox_offset(slot: int, comb_end: int, ag_slot_bytes: int) -> int:
    """4 KiB-aligned byte offset of the allgather inbox for slot in {0, 1}."""
    if slot not in (0, 1):
        raise ValueError(f"slot must be 0 or 1, got {slot}")
    return comb_end + slot * ag_slot_bytes


def s8_row_stride(bd: int) -> int:
    """Row stride in bytes for FP8 E8M0 scale buffer S8_w (16B-aligned)."""
    return ((bd // MX_SCALE_GROUP) + 15) // 16 * 16


def t_bucket_for_tokens(t_global: int) -> int:
    """Deterministic T-bucket from t_global (identical across all ranks)."""
    if t_global <= 1024:
        return 1024
    if t_global <= 4096:
        return 4096
    if t_global <= 8192:
        return 8192
    if t_global <= 16384:
        return 16384
    return 32768


def select_bd_windows(
    model_dim: int,
    num_tokens: int,
    small_t_fused: bool = False,
    *,
    inter_dim_loc: int | None = None,
    ep_size: int = 1,
    tp_size: int = 1,
    topk: int = 16,
    p_elem_bytes: int = 1,
    i_loc_bytes_per_row: int = 0,
) -> tuple[int, int, tuple[int, ...]]:
    """Select max window width BD, window count N_win, and MALL-aware window tuple."""
    if model_dim not in SUPPORTED_MODEL_DIMS:
        raise ValueError(
            f"Unsupported model_dim={model_dim}; expected one of {SUPPORTED_MODEL_DIMS}"
        )
    if small_t_fused:
        return model_dim, 1, (model_dim,)

    win_override = os.environ.get("GRAND_MOE_WIN_OVERRIDE")
    if win_override:
        win_override = win_override.strip()
        if win_override:
            wins_ov = tuple(
                int(x.strip()) for x in win_override.split(",") if x.strip()
            )
            if (
                not wins_ov
                or len(wins_ov) > CTRL_MAX_WINS
                or sum(wins_ov) != model_dim
                or any(w <= 0 or w % 512 != 0 for w in wins_ov)
            ):
                raise ValueError(
                    f"Invalid GRAND_MOE_WIN_OVERRIDE={win_override!r} for model_dim={model_dim}"
                )
            return max(wins_ov), len(wins_ov), wins_ov

    if num_tokens <= 1024 and 1024 <= model_dim <= 4096:
        w0 = ((model_dim // 2 + 511) // 512) * 512
        w1 = model_dim - w0
        if w1 > 0:
            return w0, 2, (w0, w1)

    mall_budget = 240 * 1024 * 1024
    m_part_est = (num_tokens * topk + ep_size - 1) // ep_size
    if i_loc_bytes_per_row > 0:
        h_bytes_est = m_part_est * i_loc_bytes_per_row
    elif inter_dim_loc is not None:
        h_bytes_est = m_part_est * (inter_dim_loc // 2)
    else:
        h_bytes_est = 0

    def _fits_mall(w0: int, w1: int) -> bool:
        return (
            m_part_est * (w0 + w1) * p_elem_bytes + h_bytes_est <= mall_budget
            and m_part_est * max(w0, w1) * p_elem_bytes <= 0x7FFF0000
        )

    if ep_size in (4, 8) and tp_size == 1 and model_dim == 4608:
        # Measured EP4/EP8 (TP1): a 512-wide last window shortens the exposed final
        # ksum + SDMA tail, and at T >= 8k narrower leading windows shorten the
        # GEMM2 head; 1536-wide pairs win at T=16k/32k despite the MALL estimate.
        if num_tokens <= 4096:
            return 2560, 3, (2560, 1536, 512)
        return 1536, 4, (1536, 1536, 1024, 512)

    if ep_size >= 4:
        if model_dim == 5120 and _fits_mall(2560, 2560):
            return 2560, 2, (2560, 2560)
        if model_dim == 4608 and _fits_mall(2560, 2048):
            return 2560, 2, (2560, 2048)
        if model_dim == 4608 and _fits_mall(1536, 1536):
            return 1536, 3, (1536, 1536, 1536)
        if model_dim == 3584 and _fits_mall(2048, 1536):
            return 2048, 2, (2048, 1536)
        if model_dim == 3584 and _fits_mall(2048, 1024):
            return 2048, 3, (2048, 1024, 512)
        if model_dim == 4096 and _fits_mall(2048, 2048):
            return 2048, 2, (2048, 2048)
        if model_dim == 4096 and _fits_mall(2048, 1024):
            return 2048, 3, (2048, 1024, 1024)
        if inter_dim_loc is not None and inter_dim_loc >= 640:
            rem = model_dim
            wins: list[int] = []
            for w in (2048, 1024, 512):
                while rem >= w:
                    wins.append(w)
                    rem -= w
            assert rem == 0 and wins
            return max(wins), len(wins), tuple(wins)

    if model_dim == 4608:
        if _fits_mall(1536, 1536):
            return 1536, 3, (1536, 1536, 1536)
        if _fits_mall(1024, 1024):
            return 1024, 5, (1024, 1024, 1024, 1024, 512)

    if model_dim == 4096 and topk <= 8 and ep_size == 1:
        if num_tokens <= 8192 and _fits_mall(2048, 1024):
            return 2048, 3, (2048, 1024, 1024)
        if _fits_mall(1024, 1024):
            return 1024, 4, (1024, 1024, 1024, 1024)

    if (ep_size == 2 and _fits_mall(1024, 1024)) or (
        ep_size == 1
        and topk > 8
        and num_tokens <= 8192
        and m_part_est * 1024 * p_elem_bytes <= 0x7FFF0000
    ):
        n_1024 = model_dim // 1024
        rem = model_dim - n_1024 * 1024
        wins_1024 = [1024] * n_1024 + ([rem] if rem > 0 else [])
        return max(wins_1024), len(wins_1024), tuple(wins_1024)

    if model_dim <= 4096 or (inter_dim_loc is not None and inter_dim_loc <= 576):
        bd = 512
    else:
        bd = 1024
    n_win = model_dim // bd
    rem = model_dim - n_win * bd
    wins_fb = [bd] * n_win + ([rem] if rem > 0 else [])
    return bd, len(wins_fb), tuple(wins_fb)


def p_hit_ep_group(num_experts: int, topk: int, ep_size: int) -> float:
    """Exact uniform probability that at least one routed expert hits an EP group."""
    if ep_size <= 1:
        return 1.0
    if num_experts % ep_size != 0:
        raise ValueError(
            f"num_experts={num_experts} must be divisible by ep_size={ep_size}"
        )
    e_loc = num_experts // ep_size
    if num_experts - e_loc < topk:
        return 1.0
    return 1.0 - (math.comb(num_experts - e_loc, topk) / math.comb(num_experts, topk))


def sp_owner_rows(
    t_global: int, world: int, rank: int | None = None
) -> int | tuple[int, int, int]:
    """Compute 32-row-padded owner slice rows L_rows (and optional rank slice)."""
    if world < 1:
        raise ValueError(f"world must be >= 1, got {world}")
    t_per_rank = (t_global + world - 1) // world
    l_rows = ((t_per_rank + 31) // 32) * 32
    if rank is None:
        return l_rows
    if not (0 <= rank < world):
        raise ValueError(f"rank={rank} out of range for world={world}")
    row_start = rank * l_rows
    valid_rows = max(0, min(l_rows, t_global - row_start))
    return row_start, valid_rows, l_rows


def validate_ctrl_layout() -> None:
    """Assert disjointness, 32-word alignment, and 4 KiB page alignment."""
    assert H_ROW_BYTES == 128
    assert CTRL_MAX_WINS == 16
    assert CTRL_TOTAL_WORDS == CTRL_SLOTS * CTRL_WORDS_PER_SLOT
    assert (CTRL_CLEAR_PREFIX_WORDS * 4) % 4096 == 0
    assert (CTRL_FULL_CLEAR_WORDS * 4) % 4096 == 0
    assert CTRL_FULL_CLEAR_WORDS <= CTRL_WORDS_PER_SLOT
    assert CTRL_WORDS_PER_SLOT - CTRL_HRDY_BASE >= 65_536
    assert FLAG_REGION_BYTES % 4096 == 0

    # Control buffer regions [start, end) in int32 words
    ctrl_regions = [
        ("scalar_header", 0, 32),
        ("win_ready", CTRL_WIN_READY_BASE, CTRL_WIN_READY_BASE + CTRL_MAX_WINS),
        (
            "disp_grp_ready",
            CTRL_DISP_GRP_READY_BASE,
            CTRL_DISP_GRP_READY_BASE + CTRL_MAX_WINS,
        ),
        ("enc_done", CTRL_ENC_DONE_BASE, CTRL_ENC_DONE_BASE + CTRL_MAX_WINS),
        ("red_done", CTRL_RED_DONE_BASE, CTRL_RED_DONE_BASE + CTRL_MAX_WINS),
        (
            "comb_band_done",
            CTRL_COMB_BAND_DONE_BASE,
            CTRL_COMB_BAND_DONE_BASE + N_AG_BANDS * MAX_WORLD_RANKS,
        ),
        (
            "enc_claim",
            CTRL_ENC_CLAIM_BASE,
            CTRL_ENC_CLAIM_BASE + CTRL_MAX_WINS * 32,
        ),
        (
            "red_claim",
            CTRL_RED_CLAIM_BASE,
            CTRL_RED_CLAIM_BASE + CTRL_MAX_WINS * 32,
        ),
        ("epi_xcd_cur", CTRL_EPI_XCD_CUR_BASE, CTRL_EPI_XCD_CUR_BASE + 8 * 32),
        ("gemm1_xcd_cur", CTRL_GEMM1_XCD_CUR_BASE, CTRL_GEMM1_XCD_CUR_BASE + 8 * 32),
        (
            "gemm2_xcd_cur",
            CTRL_GEMM2_XCD_CUR_BASE,
            CTRL_GEMM2_XCD_CUR_BASE + CTRL_MAX_WINS * 8 * 32,
        ),
        (
            "band_enc_done",
            CTRL_BAND_ENC_DONE_BASE,
            CTRL_BAND_ENC_DONE_BASE + CTRL_MAX_WINS * 8 * 32,
        ),
        ("slot_credits", CTRL_SLOT_CREDITS_BASE, CTRL_SLOT_CREDITS_BASE + 2 * 32),
        (
            "gemm1_grp_xcd_cur",
            CTRL_GEMM1_GRP_XCD_CUR_BASE,
            CTRL_GEMM1_GRP_XCD_CUR_BASE + CTRL_MAX_DISP_GRPS * 8 * 32,
        ),
        ("hrdy", CTRL_HRDY_BASE, CTRL_WORDS_PER_SLOT),
    ]
    for name, start, end in ctrl_regions:
        assert start < end <= CTRL_WORDS_PER_SLOT, f"bad range {name}: {(start, end)}"
        if start >= 128:
            assert start % 32 == 0, f"unaligned 128B cursor base {name}: {start}"
    for i in range(len(ctrl_regions) - 1):
        n0, _, e0 = ctrl_regions[i]
        n1, s1, _ = ctrl_regions[i + 1]
        assert e0 <= s1, f"ctrl overlap between {n0} (end={e0}) and {n1} (start={s1})"
    assert CTRL_SLOT_CREDITS_BASE + 2 * 32 <= CTRL_CLEAR_PREFIX_WORDS
    assert CTRL_CLEAR_PREFIX_WORDS <= CTRL_HRDY_BASE

    # IPC header regions [start, end) in bytes
    epoch_end = NUM_IPC_PHASES * MAX_IPC_SUB_IDX * MAX_WORLD_RANKS * 8
    disp_cnt_end = IPC_DISP_COUNTS_BASE + 2 * 8 * 16 * 4
    cond_end = IPC_COND_FLAGS_BASE + 2 * 8 * MAX_IPC_SUB_IDX * 4
    poll_end = IPC_POLL_TRIGGERS_BASE + 2 * 128 * 4
    assert epoch_end == IPC_DISP_COUNTS_BASE
    assert disp_cnt_end == IPC_COND_FLAGS_BASE
    assert cond_end == IPC_POLL_TRIGGERS_BASE
    assert poll_end <= FLAG_REGION_BYTES


validate_ctrl_layout()
