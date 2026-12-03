# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shared constants, ABI offsets, and layout helpers for Grand MoE."""

from __future__ import annotations

import math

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
Q_PER_PEER = 1
SDMA_RING_BYTES = 262_144
SDMA_SLOT_BYTES = 128
SDMA_BATCH_SLOT_BYTES = 256
CU_PUSH_MAX_PHASE_BYTES = 4 * 1024 * 1024
DEFAULT_TIMEOUT_TICKS = 200_000_000
DROP_OFF = 0x7FFFFFF0

SUPPORTED_MODEL_DIMS = (2048, 2560, 3584, 4096, 5120, 6144, 7168, 8192)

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
CTRL_WORDS_PER_SLOT = 131_072
CTRL_SLOTS = 2
CTRL_TOTAL_WORDS = CTRL_WORDS_PER_SLOT * CTRL_SLOTS
CTRL_CLEAR_PREFIX_WORDS = 12_288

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
CTRL_HRDY_BASE = 12_288
CTRL_FULL_CLEAR_WORDS = CTRL_HRDY_BASE + CTRL_MAX_WINS * 16 * 32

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


def select_bd_windows(
    model_dim: int,
    num_tokens: int,
    small_t_fused: bool = False,
    *,
    inter_dim_loc: int | None = None,
    ep_size: int = 1,
) -> tuple[int, int, tuple[int, ...]]:
    """Select max window width BD, window count N_win, and window tuple."""
    if model_dim not in SUPPORTED_MODEL_DIMS:
        raise ValueError(
            f"Unsupported model_dim={model_dim}; expected one of {SUPPORTED_MODEL_DIMS}"
        )
    if small_t_fused or num_tokens <= 1024:
        return model_dim, 1, (model_dim,)
    if ep_size >= 4 and (inter_dim_loc is not None and inter_dim_loc >= 640):
        # Coarser power-of-two windows (2048, 1024, 512) cut HQ re-reads and K-loop prologues
        rem = model_dim
        wins: list[int] = []
        for w in (2048, 1024, 512):
            while rem >= w:
                wins.append(w)
                rem -= w
        assert rem == 0 and wins
        return max(wins), len(wins), tuple(wins)
    if model_dim <= 4096 or (inter_dim_loc is not None and inter_dim_loc <= 576):
        bd = 512
    else:
        bd = 1024
    n_win = model_dim // bd
    return bd, n_win, (bd,) * n_win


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
