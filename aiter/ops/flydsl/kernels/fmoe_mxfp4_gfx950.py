# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa: B023  (the per-tile closures are traced within their iteration)

"""Fused MXFP4 (a4w4) g1u1 silu MoE on gfx950, one persistent launch.

The MXFP4 sibling of ``fmoe_blockscale_gfx950``: gate/up GEMM, silu(gate) * up,
a per-token 1x32 MXFP4 requant, the down GEMM and the routed bf16 merge into
the output, per ``ROWS``-row (64 or 128) sorted block and ``slices * cols``
intermediate columns.

===========  ===============================  ================================
operand      shape                            notes
===========  ===============================  ================================
``X``        ``[T, D/2]`` fp4x2               token order
``XS``       ``[pad32(S), pad8(D/32)]`` e8m0  sorted rows, mx_scale_shuffle_idx
``GU``       ``[E, 2I, D/2]`` fp4x2           gate rows, then up; shuffle_weight 16x16
``GS``       ``e8m0_shuffle([E*2I, D/32])``
``DW``       ``[E, D, I/2]`` fp4x2            shuffle_weight 16x16
``DS``       ``e8m0_shuffle([E*D, I/32])``
``O``        ``[T, D]`` bf16                  pre-zeroed; routed rows add atomically
===========  ===============================  ================================

``X`` and ``XS`` are ``fused_dynamic_mxfp4_quant_moe_sort`` of the bf16 tokens
over the ``moe_sorting`` (block ``ROWS``) of the routing: ``sorted_ids`` holds
``token | slot << 24`` (padding rows hold token T), ``sorted_expert_ids`` one
expert per row block and ``num_valid_ids[0]`` the sorted row count.

MFMA. ``V_MFMA_SCALE_F32_16X16X128_F8F6F4`` with fp4 on both sides: the weights
are A, the tokens B, and the e8m0 block scales go to the hardware, so the
products accumulate in C directly. An fp4 operand is 4 VGPRs: lane l holds row
``l % 16``, K ``[32 g, 32 g + 32)`` with ``g = l // 16``. Both scale layouts
(``e8m0_shuffle`` for the weights, the sorted token scales) store a 256-byte
block per (32 rows, 256 K): dword ``16 (k % 4) + row % 16`` (the MFMA lane),
byte ``2 (k // 4 % 2) + row // 16 % 2``. So one dword per lane covers two
16-row tiles and two 128-K MFMAs, which opsel picks: ``2 half + row half``.

Work split. A tile is (row block, ``slices`` column slices of ``cols`` = 256):
gate/up runs slice by slice, each leaving its quantized h in its own LDS panel,
then one down pass contracts over all of them (K = ``slices * cols``), so the
output atomics happen once a tile. Four waves split the columns in 32-row
pairs: wave w owns the 16-column tiles ``128 (j // 2) + 32 w + 16 (j % 2)``,
so one scale dword feeds both tiles of a pair and the requant's 1x32 amax
stays in the wave. C lane l holds token ``l % 16`` and the weight rows
``4 (l // 16) + r``.

Token panel (LDS). One K step is 512 fp4: two 256-K halves (kh) of
``ROWS / 16`` 16-token groups, a 128-byte row per token (16 KiB at 64 rows),
double buffered: the fp8 kernel's panel and DMA. MFMA ``m = 2 kh + mm`` reads
chunk ``4 mm + kgrp``. The step's token scales (1 KiB per 64 rows) ride in
LDS with it.

Gate/up weights. A step is four phases (kh, gate then up); a ring of ``ring``
phase buffers holds each phase's weights and scales, and phase p issues the
loads of phase ``p + ring - 1``, so the in-flight window is ``ring - 1``
phases (``ring`` 4 at 64 rows, 2 at 128 where the accumulators take half the
register file). The next step's token DMA is issued just before its first
weight loads, so the step wait is always ``vmcnt((ring - 1) * loads/phase)``.

h. The quantized h of a slice is a panel in the same layout (the down B
operand), its scales a block per (512 K, group) in the MFMA B-scale layout
(byte ``kb % 4`` of dword ``16 kblk + token``), read into VGPRs once a tile.

Down, relay, atomics and admission are the fp8 kernel's, in ``TURN_N``-column
turns; the routing weight scales the f32 result before the bf16 pack. LDS
addresses past the 16-bit ds offset (64 KiB) use per-slot opaque VGPR bases;
constant offsets there make the compiler hoist one address VGPR per offset
(the 128-row build spilled 82-138 VGPRs that way).

Stored partials. Slots below ``stored`` skip the atomics: their rows go to
a ``[T, stored, D]`` bf16 buffer that a reduce pass adds into O, which moves
the output from the L2 atomic units (~1 bf16 pair per clock and channel,
1465 us of atomics alone at DeepSeek 16k) to HBM write bandwidth. A store
covers ``64 / lpr`` whole relay rows at 16 bytes a lane (ds_read_b128 from the
relay); a row pair mixing stored and atomic slots goes out a dword at a time.
``admit`` 16 drops the admission semaphore, which only throttles stores.

Profiling knockouts (``FMOE_KO``, ``FMOE_AUX``; wrong results, tagged in the
kernel name) remove parts of the kernel to measure their cost.
"""

import math
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import BFloat16, Constexpr, Float32, Int8, Int16, Int32, T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.kernels_common import LOG2E, format_kernel_name
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import _e8m0_from_amax

WAVE = 64
THREADS = 256
LDS_BYTES = 160 * 1024  # gfx950 LDS a CU
STEP_K = 512  # K per gate/up step: two 256-K halves, four MFMAs
ADMIT_WAIT = 5000  # longest down-admission wait, 100 MHz ticks (50 us)
COLS = (256,)  # columns of one slice
ROW_TILES = (64, 128)  # sorted rows per tile (the moe_sorting block)
TURNS = (128, 256)  # down output columns per turn
RINGS = (2, 4)  # gate/up weight buffers, one phase (kh, projection) each
# Profiling knockouts (wrong results): FMOE_KO=gu_mfma,gu_w,gu_dma,dn_mfma,dn_w,atomic,store
# (store: plain bf16 stores in place of the output atomics; hot: all output to
# token rows 0..127, an L2-resident target; sorted: partials at the sorted row;
# narrow: stored partials a dword a lane, not 16 bytes; phot: wide partial
# stores to token rows 0..15, an L2-resident target; pring: wide partial
# stores to a private 4-row ring a workgroup; wait: barrier waits)
KO = set(filter(None, os.environ.get("FMOE_KO", "").split(",")))
AUX = int(os.environ.get("FMOE_AUX", "-1"))  # raw atomic cache-policy bits
SAUX = int(os.environ.get("FMOE_SAUX", "0"))  # partial-store cache-policy bits


def h_kq(cols, slices):
    """512-K blocks of the down GEMM: one h-scale dword (four bytes) each."""
    return (slices * cols + 511) // 512


def lds_map(rows, turn_n, cols, slices, ws=0):
    """LDS offsets, bytes. The down relay overlays the gate/up token panels,
    which are dead by then; at offset 0 every relay access folds its constant
    part into the 16-bit ds offset. Under ``ws`` the relay is live during
    gate/up (the output waves drain the last turn during the next tile's
    first step; ``ws`` 2 runs down beside gate/up), so it sits above the
    panels. The token scales, h panels and h scales sit above both; ``ws`` 2
    double-buffers h."""
    panel = rows * 256  # one token panel: (kh 2, group rows/16, token 16, 128 B)
    pitch = turn_n + 8  # bf16 per relay row; the pad staggers banks
    relay = rows * pitch * 2
    off_relay = 2 * panel if ws else 0
    # The token scales of a step, (buffer 2, block rows/16, 256 B), DMA'd with
    # the panels. Outside the relay: a wave's next-tile DMA may overtake
    # another's last merge.
    off_xs = max(off_relay + 2 * relay, 2 * panel)
    off_stage = off_xs + 2 * (rows // 16) * 256  # one h panel per column slice
    h_panel = cols // 256 * rows * 128  # (group rows/16, token 16, 128 B) per 256 K
    nh = 2 if ws == 2 else 1
    off_hs = off_stage + nh * slices * h_panel
    hs_bytes = h_kq(cols, slices) * (rows // 16) * 256
    end = off_hs + nh * hs_bytes
    assert off_stage % 1024 == 0
    return {
        "panel": panel,
        "pitch": pitch,
        "relay": relay,
        "off_relay": off_relay,
        "off_xs": off_xs,
        "off_stage": off_stage,
        "h_panel": h_panel,
        "off_hs": off_hs,
        "hs_bytes": hs_bytes,
        "end": end,
    }


def lds_bytes(cols, slices, rows=64, turn_n=256, ws=0):
    return lds_map(rows, turn_n, cols, slices, ws)["end"]


def pp_rates(slices, turn_n):
    """``ws`` 2: barriers a gate/up step and a down turn, so both roles pass
    the same count a tile (slices * n_steps * a == n_turns * b) with the down
    turns spread evenly over the gate/up steps."""
    k = slices * turn_n  # down turns per gate/up step, times STEP_K
    if k % STEP_K == 0:
        return 1, k // STEP_K
    assert STEP_K % k == 0 and STEP_K // k in (2, 4)
    return STEP_K // k, 1


def down_group(slices, dn_depth):
    """Turns unrolled per down-loop iteration: even (the relay slots
    alternate) and a whole number of weight-buffer cycles."""
    return math.lcm(2, dn_depth // math.gcd(dn_depth, slices))


def step_plan(ring, last):
    """Per phase of a gate/up step: the loads it issues, ``(step offset,
    phase, with the next step's DMA first)``. Phase ph loads phase
    ph + ring - 1; the next step's DMA goes just before the first load into
    that step, so the loads issued after it (the ones a step's wait leaves in
    flight) are ring - 1 phases' worth, as after the prologue."""
    plan = []
    for ph in range(4):
        tgt = ph + ring - 1
        if tgt < 4:
            plan.append([(0, tgt, False)])
        elif last:
            plan.append([])
        else:
            plan.append([(1, tgt - 4, tgt == 4)])
    return plan


def check_config(
    model_dim,
    inter_dim,
    cols,
    slices=1,
    dn_depth=2,
    rows=64,
    turn_n=256,
    ring=4,
    ws=0,
):
    if rows not in ROW_TILES or turn_n not in TURNS or ring not in RINGS:
        raise ValueError(f"rows {rows}, turn {turn_n}, ring {ring}: unsupported")
    if cols not in COLS:
        raise ValueError(f"cols {cols}: the slice width is one of {COLS}")
    if slices < 1 or inter_dim % (cols * slices):
        raise ValueError(
            f"inter_dim {inter_dim} does not split into {slices} slices of {cols} columns"
        )
    if lds_bytes(cols, slices, rows, turn_n, ws) > 160 * 1024:
        raise ValueError(f"{slices} slices of {cols} columns do not fit LDS")
    if model_dim % (2 * STEP_K):
        # Even step count: a slice's last step and the next prologue use
        # different panel buffers; the down turns pair up.
        raise ValueError(f"model_dim {model_dim} is not a multiple of {2 * STEP_K}")
    if dn_depth not in (2, 4) or (model_dim // turn_n) % down_group(slices, dn_depth):
        raise ValueError(
            f"down depth {dn_depth} does not fit {model_dim // turn_n} turns"
        )


@flyc.jit
def launch_fmoe_mxfp4(
    arg_o: fx.Pointer,
    arg_x: fx.Pointer,
    arg_gu: fx.Pointer,
    arg_dw: fx.Pointer,
    arg_ids: fx.Pointer,
    arg_rw: fx.Pointer,
    arg_eids: fx.Pointer,
    arg_nvalid: fx.Pointer,
    arg_xs: fx.Pointer,
    arg_gs: fx.Pointer,
    arg_ds: fx.Pointer,
    arg_sem: fx.Pointer,
    arg_p: fx.Pointer,
    i32_tokens: fx.Int32,
    i32_experts: fx.Int32,
    stream: fx.Stream,
    D: Constexpr[int],
    I: Constexpr[int],
    cols: Constexpr[int],
    slices: Constexpr[int],
    grid: Constexpr[int],
    admit: Constexpr[int],
    dn_depth: Constexpr[int],
    ROWS: Constexpr[int],
    TURN_N: Constexpr[int],
    ring: Constexpr[int],
    stored: Constexpr[int],
    occ: Constexpr[int],
    ws: Constexpr[int],
):
    check_config(D, I, cols, slices, dn_depth, ROWS, TURN_N, ring, ws)
    lm = lds_map(ROWS, TURN_N, cols, slices, ws)
    assert occ in (1, 2) and lm["end"] * occ <= LDS_BYTES, "workgroups a CU"
    assert ws in (0, 1, 2) and not (ws and occ > 1), "eight waves at one WG a CU"
    pp = ws == 2  # ping-pong: gate/up waves 0-3, down + output waves 4-7
    threads = THREADS * (2 if ws else 1)  # four more waves after waves 0-3
    HS_BYTES = lm["hs_bytes"]
    PANEL = lm["panel"]
    RELAY_PITCH = lm["pitch"]
    RELAY = lm["relay"]
    OFF_RELAY = lm["off_relay"]
    OFF_XS = lm["off_xs"]
    OFF_STAGE = lm["off_stage"]
    h_panel = lm["h_panel"]  # bytes of one slice's h panel
    off_hs = lm["off_hs"]
    ARENA = lm["end"]
    n_group = down_group(slices, dn_depth)
    ps_deno = I // (cols * slices)  # column tiles per row block
    assert grid % 16 == 0 and grid % ps_deno == 0
    # Workgroups let into down at once, in grid / 16 (0: the fp8 rule).
    down_limit = (
        grid * admit // 16
        if admit
        else grid * (2 * TURN_N + slices * cols) // (8 * TURN_N)
    )
    if pp:
        down_limit = grid  # down never waits on gate/up: no admission
    n_steps = D // STEP_K
    n_turns = D // TURN_N
    # ws 2: barriers a gate/up step (pp_a) and a down turn (pp_b); both roles
    # pass n_pp a round (+1: the h handoff).
    pp_a, pp_b = pp_rates(slices, TURN_N) if pp else (1, 1)
    n_pp = n_turns * pp_b + 1
    assert not pp or slices * n_steps * pp_a == n_turns * pp_b
    n_j = cols // 64  # 16-column MFMA tiles per wave
    n_pairs = n_j // 2  # their 32-row scale groups
    n_t = TURN_N // 64  # 16-column down tiles per wave
    n_groups = ROWS // 16
    rpw = ROWS // 4  # relay rows (tokens) a wave merges; also its DMA rows
    n_dw = TURN_N // 128  # relay dwords per row and lane
    lpr = TURN_N // 8  # lanes a relay row in 16-byte pieces
    rpi = WAVE // lpr  # relay rows one 16-byte store covers
    wide = stored > 0 and "narrow" not in KO
    n_xsb = ROWS // 64  # token-scale blocks a wave DMAs per step
    n_kb = cols // 128  # 128-K down MFMAs per column slice
    n_kq = h_kq(cols, slices)
    sn8_x = D // 256  # 256-K scale chunks per 32-row group, D-wide
    sn8_d = I // 256  # likewise, I-wide (the down weights)
    kernel_name = format_kernel_name(
        f"fmoe_mxfp4_g1u1_silu_{ROWS}x{cols}x{slices}_t{TURN_N}_r{ring}_d{D}_i{I}"
        + (f"_p{stored}" if stored else "")
        + (f"_o{occ}" if occ > 1 else "")
        + ("_ws" if ws == 1 else "_pp" if ws == 2 else "")
        + (f"_ko{'_'.join(sorted(KO))}_aux{AUX}" if KO or AUX >= 0 else "")
        + (f"_saux{SAUX}" if SAUX else "")
    )

    @fx.struct
    class Arena:
        data: fx.Array[Int8, ARENA, 16]

    @flyc.kernel(name=kernel_name, known_block_size=[threads, 1, 1])
    def kernel_fmoe(
        arg_o: fx.Int64,
        arg_x: fx.Int64,
        arg_gu: fx.Int64,
        arg_dw: fx.Int64,
        arg_ids: fx.Int64,
        arg_rw: fx.Int64,
        arg_eids: fx.Int64,
        arg_nvalid: fx.Int64,
        arg_xs: fx.Int64,
        arg_gs: fx.Int64,
        arg_ds: fx.Int64,
        arg_sem: fx.Int64,
        arg_p: fx.Int64,
        i32_tokens: fx.Int32,
        i32_experts: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        wave = rocdl.readfirstlane(T.i32, tid // WAVE)
        lane = tid % WAVE
        lane16 = lane % 16
        kgrp = lane // 16
        # The wave's index in its role (waves 4-7 are the output waves under
        # ws 1, the down waves under ws 2), and the wave whose relay rows it
        # merges: under ws 1, output wave 4 + w merges compute wave w's rows.
        cw = wave % 4 if const_expr(ws) else wave
        mw = cw

        def _buffer(base, elem, align, nbytes):
            ptr_ty = fx.PointerType.get(
                elem, address_space=fx.AddressSpace.Global, alignment=align
            )
            view = fx.make_view(fx.inttoptr(ptr_ty, base), fx.make_layout(1 << 30, 1))
            buf = fx.rocdl.make_buffer_tensor(
                fx.Tensor(view), max_size=False, num_records_bytes=nbytes
            )
            return fx.logical_divide(buf, fx.make_layout(1, 1))

        tokens64 = fx.Int64(i32_tokens)
        x_src = _buffer(arg_x, T.i8, 16, tokens64 * (D // 2))  # padding token reads 0
        xs_src = _buffer(arg_xs, T.i32, 4, fx.Int64(1 << 30))
        ids_src = _buffer(arg_ids, T.i32, 4, fx.Int64(1 << 30))
        rw_src = _buffer(arg_rw, T.f32, 4, fx.Int64(1 << 30))
        eids_src = _buffer(arg_eids, T.i32, 4, fx.Int64(1 << 30))
        nvalid_src = _buffer(arg_nvalid, T.i32, 4, fx.Int64(4))
        o_dst = _buffer(arg_o, T.bf16, 4, tokens64 * (D * 2))  # padding rows drop
        # Stored partials P[T, stored, D] (slots below ``stored``): the slot
        # rides in soffset, the token in voffset, so padding rows drop as in O.
        p_dst = _buffer(arg_p, T.bf16, 4, tokens64 * (max(stored, 1) * D * 2))
        p_dst2 = _buffer(arg_p, T.bf16, 4, fx.Int64((1 << 31) - 1))
        p_i32 = _buffer(arg_p, T.i32, 16, tokens64 * (max(stored, 1) * D * 2))

        def sload(src, idx):
            return rocdl.s_buffer_load(fx.get_iter(src), idx)

        load_i32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Int32)
        load_f32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Float32)
        load_w = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), 32)
        dma16 = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)
        dma4 = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS32b(), 32)
        read16 = fx.make_copy_atom(fx.UniversalCopy128b(), Int32)
        write8 = fx.make_copy_atom(fx.UniversalCopy64b(), BFloat16)
        atomic_bf16x2 = fx.make_copy_atom(
            fx.rocdl.BufferAtomicPkAdd(BFloat16), BFloat16
        )
        store_bf16x2 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(SAUX), BFloat16)
        store_x4 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(SAUX), 32)
        if const_expr("store" in KO):
            atomic_bf16x2 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), BFloat16)

        def vload(atom, src, idx, elem):
            frag = fx.make_rmem_tensor(1, elem)
            fx.copy(atom, fx.slice(src, (None, idx)), frag)
            return frag.load()[0]

        lds = fx.SharedAllocator().allocate(Arena).peek()
        lds_i8 = fx.recast_iter(
            fx.PointerType.get(Int8.ir_type, fx.AddressSpace.Shared, 512), lds.data.ptr
        )
        lds_u8 = fx.recast_iter(Int8, lds.data.ptr)
        lds_i16 = fx.recast_iter(Int16, lds.data.ptr)
        lds_i32 = fx.recast_iter(Int32, lds.data.ptr)
        lds_bf16 = fx.recast_iter(
            fx.PointerType.get(BFloat16.ir_type, fx.AddressSpace.Shared, 8),
            lds.data.ptr,
        )

        # Token panel: dense (token 16, byte 128) rows under Swizzle(3, 4, 4);
        # groups, halves and buffers stack above bit 10, which the swizzle
        # leaves alone, so only the in-group offset goes through the layout.
        panel_swz = fx.make_composed_layout(
            fx.static(fx.SwizzleType.get(3, 4, 4)),
            fx.make_ordered_layout((16, 128), (1, 0)),
        )

        def panel_off(t, byte):
            return fx.get_scalar(fx.crd2idx((t, byte), panel_swz))

        def stack_off(kh, gi):
            return kh * (ROWS * 128) + gi * 2048

        # B reads: token lane16, 16-byte chunk 4 mm + kgrp of the 128-byte row.
        b_off = [
            panel_off(lane16, mm * 64 + kgrp * 16) // 4 for mm in range_constexpr(2)
        ]
        # DMA: lane l lands on token 8 b + (l >> 3), physical chunk l & 7;
        # the swizzle is an involution, so it names the logical chunk too.
        dma_byte = [
            panel_off(8 * b + lane // 8, lane % 8 * 16) % 128
            for b in range_constexpr(2)
        ]

        def read_frag(off_i32):
            frag = fx.make_rmem_tensor(4, Int32)
            fx.copy(
                read16,
                fx.make_view(fx.add_offset(lds_i32, off_i32), fx.make_layout(4, 1)),
                frag,
            )
            return fx.memref_load_vec(frag)

        def opaque(v):
            """``v`` in a VGPR the optimizer can't see through: constants added
            to it then fold into the 16-bit ds offset instead of each becoming a
            hoisted address register."""
            return Int32(
                llvm.inline_asm(
                    T.i32, [Int32(v).ir_value()], "v_mov_b32 $0, $1", "=v,v"
                )
            )

        # LDS past 64 KiB goes through per-lane bases. The h panels: B reads
        # (chunk half mm) and the requant's 2-byte writes (column pair p: chunk
        # 4 p + w, byte 2 kgrp; the odd tile of the pair is 8 bytes on).
        def h_bases(hb):
            """The h panel and h scale bases of h buffer ``hb`` (0 but under
            ws 2): B reads, requant writes, scale writes and reads."""
            hp = hb * (slices * h_panel // 4)  # i32
            hq = hb * (HS_BYTES // 4)
            st_b = [
                opaque(OFF_STAGE // 4 + hp + b_off[mm]) for mm in range_constexpr(2)
            ]
            st_w = [
                opaque(
                    (OFF_STAGE + panel_off(lane16, p * 64 + wave * 16 + kgrp * 2)) // 2
                    + hp * 2
                )
                for p in range_constexpr(n_pairs)
            ]
            hs_w = opaque(off_hs + hq * 4 + (wave * 16 + lane16) * 4)  # bytes
            hs_r = opaque(off_hs // 4 + hq + lane)
            return st_b, st_w, hs_w, hs_r

        if const_expr(not pp):
            h_base0 = h_bases(0)
        xs_r = opaque(OFF_XS // 4 + lane)
        # One base per relay slot: past the first slot a 128-row relay's
        # offsets overflow the 16-bit ds offset.
        relay_w = [
            opaque(
                (OFF_RELAY + slot * RELAY) // 2
                + lane16 * RELAY_PITCH
                + cw * 32
                + kgrp * 4
            )
            for slot in range_constexpr(2)
        ]
        relay_r = [
            opaque(
                (OFF_RELAY + slot * RELAY) // 4 + mw * (rpw * RELAY_PITCH // 2) + lane
            )
            for slot in range_constexpr(2)
        ]

        # Wide partial stores: 16 bytes a lane, lpr lanes a relay row, so one
        # store covers rpi whole rows (rows lane_row of the instruction).
        lane_row = lane // lpr
        relay_r4 = [
            opaque(
                (OFF_RELAY + slot * RELAY) // 4
                + mw * (rpw * RELAY_PITCH // 2)
                + lane_row * (RELAY_PITCH // 2)
                + lane % lpr * 4
            )
            for slot in range_constexpr(2)
        ]

        atoms = {
            (osa, osb): fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(
                    16,
                    16,
                    128,
                    fx.Float4E2M1FN,
                    fx.Float4E2M1FN,
                    opsel_a=osa,
                    opsel_b=osb,
                )
            )
            for osa in range_constexpr(4)
            for osb in range_constexpr(4)
        }

        def mfma(c_out, a, b, c_in, osa, osb, sa, sb):
            fx.gemm(atoms[(osa, osb)], c_out, a, b, c_in, scale_a=sa, scale_b=sb)

        def mfma_run(jobs, side=(), pre=None):
            """Issues the MFMA thunks ``jobs``; the ``side`` thunks (loads)
            spread evenly between them, so a full memory queue stalls them
            rather than the MFMAs. ``pre[i]`` runs just before job i."""
            n_side = len(side)
            for i, job in enumerate(jobs):
                if const_expr(pre is not None and i in pre):
                    pre[i]()
                for k in range_constexpr(
                    n_side * i // len(jobs), n_side * (i + 1) // len(jobs)
                ):
                    side[k]()
                job()

        # Registers that live across the loops.
        zero = fx.make_rmem_tensor(4, Float32)
        zero.store(fx.full(4, 0.0, Float32))
        acc_g = [
            [fx.make_rmem_tensor(4, Float32) for _ in range_constexpr(n_groups)]
            for _ in range_constexpr(n_j)
        ]
        acc_u = [
            [fx.make_rmem_tensor(4, Float32) for _ in range_constexpr(n_groups)]
            for _ in range_constexpr(n_j)
        ]
        y = [
            [fx.make_rmem_tensor(4, Float32) for _ in range_constexpr(n_groups)]
            for _ in range_constexpr(n_t)
        ]  # [t][gi]
        b_dn = [
            [fx.make_rmem_tensor(4, Int32) for _ in range_constexpr(n_kb)]
            for _ in range_constexpr(2)
        ]  # [buffer][kb]
        # The gate/up weight ring: one phase (kh, projection) of a step a
        # buffer, its two 128-K MFMAs per tile and one scale dword per pair.
        w_r = [
            [
                [fx.make_rmem_tensor(4, Int32) for _ in range_constexpr(2)]
                for _ in range_constexpr(n_j)
            ]
            for _ in range_constexpr(ring)
        ]  # [buffer][j][mm]
        s_r = [
            [fx.make_rmem_tensor(1, Int32) for _ in range_constexpr(n_pairs)]
            for _ in range_constexpr(ring)
        ]  # [buffer][pair]
        w_d = [
            [
                [fx.make_rmem_tensor(4, Int32) for _ in range_constexpr(n_kb)]
                for _ in range_constexpr(n_t)
            ]
            for _ in range_constexpr(dn_depth)
        ]  # [buffer][t][kb]
        s_d = [
            [
                [fx.make_rmem_tensor(1, Int32) for _ in range_constexpr(n_kb // 2)]
                for _ in range_constexpr(n_t // 2)
            ]
            for _ in range_constexpr(dn_depth)
        ]  # [buffer][pair][chunk]

        # Persistent walk: pid % 8 picks the XCD; each XCD takes a contiguous
        # run of (row block, column tile) pairs, column tile fastest. The last,
        # partial round goes to every other slot of all XCDs alike.
        xcd = bid % 8
        slot = bid // 8
        lin = xcd * (grid // 8) + slot
        n_valid = sload(nvalid_src, 0)
        n_work = (n_valid + (ROWS - 1)) // ROWS * ps_deno
        full = n_work // grid
        tail = slot % 2 * (grid // 2) + xcd * (grid // 16) + slot // 2
        n_tiles = full + (tail < n_work - full * grid).select(fx.Int32(1), fx.Int32(0))

        def now():
            """The 100 MHz constant clock, low word."""
            return Int32(
                llvm.inline_asm(
                    T.i32,
                    [],
                    "s_memrealtime s[0:1]\ns_waitcnt lgkmcnt(0)\ns_mov_b32 $0, s0",
                    "=s,~{s0},~{s1}",
                    has_side_effects=True,
                )
            )

        # Down admission: a device-wide count of workgroups in their down phase.
        sem = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), arg_sem.ir_value())

        def barrier():
            """``gpu.barrier`` that is never merged into an adjacent one (the
            canonicalizer drops back-to-back barriers): under ``ws`` the output
            waves count the compute waves' barriers one for one."""
            if const_expr("wait" in KO):
                t_in = now()
            llvm.inline_asm(None, [], "", "", has_side_effects=True)
            gpu.barrier()
            if const_expr("wait" in KO):  # noqa: SIM102
                # Barrier wait ticks of waves 0 and 4, summed over the launch.
                if tid % THREADS == 0:
                    at = arg_sem + fx.Int64(16 + 16384 + bid * 2 + tid // THREADS) * 4
                    llvm.atomicrmw(
                        llvm.AtomicBinOp.add,
                        llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), at.ir_value()),
                        (now() - t_in).ir_value(),
                        llvm.AtomicOrdering.monotonic,
                        syncscope="agent",
                        alignment=4,
                    )

        def step_barrier():
            """The gate/up step and down turn barrier: unmergeable under ws 2,
            where the two roles count each other's barriers."""
            if const_expr(pp):
                barrier()
            else:
                gpu.barrier()

        def idle(n):
            """ws 2: a role with no tile this round passes the other's barriers."""
            for _ in range(n):
                barrier()

        def trace(it, k):
            """KO=trace: the clock at point k of tile it, at sem[16 + ...]."""
            if const_expr("trace" in KO):
                at = arg_sem + fx.Int64((bid * 16 + it) * 4 + k + 16) * 4
                llvm.store(
                    now().ir_value(),
                    llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), at.ir_value()),
                )

        def sem_add(v):
            llvm.atomicrmw(
                llvm.AtomicBinOp.add,
                sem,
                fx.Int32(v).ir_value(),
                llvm.AtomicOrdering.monotonic,
                syncscope="agent",
                alignment=4,
            )

        def sem_load():
            return Int32(
                llvm.load(
                    T.i32,
                    sem,
                    ordering=llvm.AtomicOrdering.monotonic,
                    syncscope="agent",
                    alignment=4,
                )
            )

        def make_merge(row0):
            """The merge of a tile's relay turns into O (or P), for relay
            rows ``rpw mw ..``: by the compute waves, or by the output waves
            under ``ws``."""
            # The wave's rpw relay rows: lane l holds the token of row l % rpw,
            # read out wave-uniform per row.
            out_id_v = vload(load_i32, ids_src, row0 + mw * rpw + lane % rpw, Int32)
            out_tok_v = out_id_v & 0xFFFFFF

            def out_tok(r):
                return Int32(rocdl.readlane(T.i32, out_tok_v.ir_value(), r))

            def out_slot(r):
                return Int32(rocdl.readlane(T.i32, out_id_v.ir_value(), r)) >> 24

            def merge(turn, slot, part, n_part):
                """Adds part ``part`` of ``n_part`` of the wave's relay rows into O:
                n_dw dwords a row a lane, each atomic one contiguous 256-byte run."""
                if const_expr(wide):
                    n_q = rpw // rpi
                    qs = list(range(n_q))[
                        part * n_q // n_part : (part + 1) * n_q // n_part
                    ]
                    if const_expr(len(qs) > 1):
                        merge_batch(turn, slot, qs)
                    else:
                        for q in qs:
                            merge_wide(turn, slot, q)
                    return
                n_item = rpw * n_dw
                sel = list(range(n_item))[
                    part * n_item // n_part : (part + 1) * n_item // n_part
                ]
                pairs = [
                    fx.ptr_load(
                        fx.add_offset(
                            lds_i32,
                            relay_r[slot]
                            + (i // n_dw * (RELAY_PITCH // 2) + i % n_dw * 64),
                        )
                    )
                    for i in sel
                ]
                # The turn offset rides in soffset; the token row stays in
                # voffset, the only part the range check sees.
                atom = atomic_bf16x2.set_value("soffset", turn * TURN_N)
                for i, pair in zip(sel, pairs):
                    if const_expr("atomic" in KO):
                        continue
                    col = (i % n_dw) * 128 + lane * 2
                    frag = fx.make_rmem_tensor(2, BFloat16)
                    frag.store(
                        Vec.from_elements([Int32(pair)], dtype=Int32).bitcast(BFloat16)
                    )
                    tok = out_tok(i // n_dw)
                    if const_expr("hot" in KO):
                        tok = tok & 127
                    if const_expr(AUX >= 0):
                        vd = Vec.from_elements([Int32(pair)], dtype=Int32).bitcast(
                            BFloat16
                        )
                        rocdl.raw_ptr_buffer_atomic_fadd(
                            vd,
                            rocdl.get_buffer_rsrc(fx.get_iter(o_dst)),
                            (tok * D + col) * 2,
                            Int32(turn * TURN_N * 2),
                            aux=AUX,
                        )
                    elif const_expr(stored == 0):
                        fx.copy(atom, frag, fx.slice(o_dst, (None, tok * D + col)))
                    else:
                        out_part(
                            atom, frag, tok, out_slot(i // n_dw), col, turn, i // n_dw
                        )

            def merge_batch(turn, slot, qs):
                """merge_wide over ``qs`` with every relay read issued before
                the first store when all the rows are stored slots: the stores
                then leave back to back, not one per LDS round trip."""
                rows = [q * rpi + j for q in qs for j in range_constexpr(rpi)]
                all_st = out_slot(rows[0]) < stored
                for r in rows[1:]:
                    all_st = all_st & (out_slot(r) < stored)
                if all_st:
                    batch_stores(turn, slot, qs)
                else:
                    for q in qs:
                        merge_wide(turn, slot, q)

            def batch_stores(turn, slot, qs):
                frags = []
                for q in qs:
                    frag = fx.make_rmem_tensor(4, Int32)
                    fx.copy(
                        read16,
                        fx.make_view(
                            fx.add_offset(
                                lds_i32, relay_r4[slot] + q * rpi * (RELAY_PITCH // 2)
                            ),
                            fx.make_layout(4, 1),
                        ),
                        frag,
                    )
                    frags.append(frag)
                st = store_x4.set_value("soffset", turn * (TURN_N // 2))
                for q, frag in zip(qs, frags):
                    tok = out_tok(q * rpi)
                    sl_l = out_slot(q * rpi)
                    for j in range_constexpr(1, rpi):
                        tok = (lane_row == j).select(out_tok(q * rpi + j), tok)
                        sl_l = (lane_row == j).select(out_slot(q * rpi + j), sl_l)
                    p_at = fx.slice(
                        p_i32, (None, p_row(tok, sl_l) * (D // 2) + lane % lpr * 4)
                    )
                    fx.copy(st, frag, p_at)

            def p_row(tok, sl_l):
                """The partial row of (token, slot); KO=phot folds it into
                token rows 0..15 (shared by all workgroups), KO=pring into
                four rows of the workgroup's own (57 KB, L2-resident)."""
                if const_expr("phot" in KO):
                    tok = tok & 15
                if const_expr("pring" in KO):
                    return bid * 4 + (sl_l & 3)
                return tok * stored + sl_l

            def merge_wide(turn, slot, q):
                """Relay rows rpi q .. rpi q + rpi - 1 of the wave, one 16-byte
                store a lane when all of them are stored slots; otherwise the
                rows go out a dword at a time (stores or atomics)."""
                rows = [q * rpi + j for j in range_constexpr(rpi)]
                toks = [out_tok(r) for r in rows]
                slots = [out_slot(r) for r in rows]
                tok, sl_l = toks[0], slots[0]
                all_st = slots[0] < stored
                for j in range_constexpr(1, rpi):
                    tok = (lane_row == j).select(toks[j], tok)
                    sl_l = (lane_row == j).select(slots[j], sl_l)
                    all_st = all_st & (slots[j] < stored)
                frag = fx.make_rmem_tensor(4, Int32)
                fx.copy(
                    read16,
                    fx.make_view(
                        fx.add_offset(
                            lds_i32, relay_r4[slot] + q * rpi * (RELAY_PITCH // 2)
                        ),
                        fx.make_layout(4, 1),
                    ),
                    frag,
                )
                st = store_x4.set_value("soffset", turn * (TURN_N // 2))
                p_at = fx.slice(
                    p_i32, (None, p_row(tok, sl_l) * (D // 2) + lane % lpr * 4)
                )
                if all_st:
                    fx.copy(st, frag, p_at)
                else:
                    merge_rows(turn, slot, rows, toks, slots)

            def merge_rows(turn, slot, rows, toks, slots):
                """Relay rows ``rows`` a dword a lane: stores or atomics."""
                atom = atomic_bf16x2.set_value("soffset", turn * TURN_N)
                for j in range_constexpr(len(rows)):
                    for d in range_constexpr(n_dw):
                        pair = fx.ptr_load(
                            fx.add_offset(
                                lds_i32,
                                relay_r[slot] + (rows[j] * (RELAY_PITCH // 2) + d * 64),
                            )
                        )
                        f2 = fx.make_rmem_tensor(2, BFloat16)
                        f2.store(
                            Vec.from_elements([Int32(pair)], dtype=Int32).bitcast(
                                BFloat16
                            )
                        )
                        col = d * 128 + lane * 2
                        out_part(atom, f2, toks[j], slots[j], col, turn, rows[j])

            def out_part(atom, frag, tok, slot, col, turn, r):
                """Slots below ``stored`` store into their P plane, the rest
                add into O (a wave-uniform branch)."""
                st = store_bf16x2.set_value("soffset", slot * D + turn * TURN_N)
                p_at = fx.slice(p_dst, (None, tok * (stored * D) + col))
                if const_expr("sorted" in KO):
                    st = store_bf16x2.set_value("soffset", turn * TURN_N)
                    p_at = fx.slice(p_dst2, (None, (row0 + mw * rpw + r) * D + col))
                o_at = fx.slice(o_dst, (None, tok * D + col))
                if slot < stored:
                    fx.copy(st, frag, p_at)
                else:
                    fx.copy(atom, frag, o_at)

            return merge

        def compute_tile(eb, nb, row0, it, gu=True, dn=True, hb=0):
            """Tile (eb, nb): gate/up and requant (``gu``) into h buffer
            ``hb``, then down and the output (``dn``); ws 2 splits the roles."""
            expert = sload(eids_src, eb)
            e64 = fx.Int64(expert)
            gu_w = _buffer(arg_gu + e64 * (I * D), T.i32, 16, fx.Int64(I * D))
            dw_w = _buffer(arg_dw + e64 * (D * I // 2), T.i32, 16, fx.Int64(D * I // 2))
            # Scale bytes: 32 rows x pad8(K/32) per row group.
            gs_w = _buffer(
                arg_gs + e64 * (2 * I * D // 32), T.i32, 4, fx.Int64(2 * I * D // 32)
            )
            ds_w = _buffer(
                arg_ds + e64 * (D * I // 32), T.i32, 4, fx.Int64(D * I // 32)
            )

            if const_expr(pp):
                st_b, st_w, hs_w, hs_r = h_bases(hb)
            else:
                st_b, st_w, hs_w, hs_r = h_base0
            # Wave w gathers rows rpw w + 8 b + (l >> 3).
            dma_src = []
            for b in range_constexpr(rpw // 8 * gu):
                tok = (
                    vload(
                        load_i32, ids_src, row0 + wave * rpw + b * 8 + lane // 8, Int32
                    )
                    & 0xFFFFFF
                )
                dma_src.append(tok * (D // 2) + dma_byte[b % 2])
            # Routing weights of the B lanes, group gi.
            rw_b = [
                vload(load_f32, rw_src, row0 + gi * 16 + lane16, Float32)
                for gi in range_constexpr(n_groups * dn)
            ]
            # Wave w's token-scale blocks bi = n_xsb w + i of the step: 32-row
            # group bi // 2, chunk bi % 2 (i32 units, wave-uniform).
            xs_wave = [
                (
                    (row0 // 32 + (n_xsb * wave + i) // 2) * sn8_x
                    + (n_xsb * wave + i) % 2
                )
                * 64
                for i in range_constexpr(n_xsb * gu)
            ]

            def issue_tokens(s, buf):
                if const_expr("gu_dma" in KO):
                    return
                for kh in range_constexpr(2):
                    for b in range_constexpr(rpw // 8):
                        lds_off = (
                            buf * PANEL + stack_off(kh, 0) + wave * rpw * 128 + b * 1024
                        )
                        dst = fx.make_view(
                            fx.add_offset(lds_i8, rocdl.readfirstlane(T.i32, lds_off)),
                            fx.make_layout(1, 1),
                        )
                        fx.copy(
                            dma16.set_value("soffset", (s * 2 + kh) * 128),
                            fx.slice(x_src, (None, dma_src[b])),
                            dst,
                        )
                for i in range_constexpr(n_xsb):
                    xs_dst = fx.make_view(
                        fx.add_offset(
                            lds_i32,
                            rocdl.readfirstlane(
                                T.i32,
                                OFF_XS // 4 + (buf * n_groups + n_xsb * wave + i) * 64,
                            ),
                        ),
                        fx.make_layout(1, 1),
                    )
                    fx.copy(
                        dma4.set_value("soffset", xs_wave[i] + s * 128),
                        fx.slice(xs_src, (None, lane)),
                        xs_dst,
                    )

            # Weight operand of lane l: 16-row tile rt, 128-K block kb at
            # rt * 16 * K/2 + kb * 1024 + 16 l (bytes). All but the lane term is
            # wave-uniform and rides in soffset.
            lane_w = lane * 4  # i32

            def load_weight(src, rt, k_half, kb, frag):
                atom = load_w.set_value("soffset", rt * (4 * k_half) + kb * 256)
                fx.copy(atom, fx.slice(src, (None, lane_w)), frag)

            def load_scale(src, rg, sn8, c, frag):
                atom = load_i32.set_value("soffset", (rg * sn8 + c) * 64)
                fx.copy(atom, fx.slice(src, (None, lane)), frag)

            def phase_loads(s, ph, cs):
                """The weights and scales of phase ``ph`` (kh ph // 2, gate or
                up by ph % 2) of step ``s``, into ring buffer ph % ring, in
                MFMA order."""
                kh, up = ph // 2, ph % 2
                w, sc = w_r[ph % ring], s_r[ph % ring]
                rt0 = cs * (cols // 16) + (I // 16 if up else 0) + 2 * wave
                out = []
                if const_expr("gu_w" in KO):
                    return out
                for p in range_constexpr(n_pairs):
                    out.append(
                        lambda p=p: load_scale(
                            gs_w, rt0 // 2 + 4 * p, sn8_x, s * 2 + kh, sc[p]
                        )
                    )
                for mm in range_constexpr(2):
                    for j in range_constexpr(n_j):
                        rt = rt0 + 8 * (j // 2) + j % 2
                        out.append(
                            lambda j=j, mm=mm, rt=rt: load_weight(
                                gu_w, rt, D // 2, s * 4 + 2 * kh + mm, w[j][mm]
                            )
                        )
                return out

            def down_loads(turn, cs, buf):
                rt0 = turn * (TURN_N // 16) + 2 * cw
                out = []
                if const_expr("dn_w" in KO):
                    return out
                for kb in range_constexpr(n_kb):
                    if const_expr(kb % 2 == 0):
                        for p in range_constexpr(n_t // 2):
                            out.append(
                                lambda p=p, kb=kb: load_scale(
                                    ds_w,
                                    rt0 // 2 + 4 * p,
                                    sn8_d,
                                    cs * (cols // 256) + kb // 2,
                                    s_d[buf][p][kb // 2],
                                )
                            )
                    for t in range_constexpr(n_t):
                        rt = rt0 + 8 * (t // 2) + t % 2
                        out.append(
                            lambda t=t, kb=kb, rt=rt: load_weight(
                                dw_w, rt, I // 2, cs * n_kb + kb, w_d[buf][t][kb]
                            )
                        )
                return out

            def load_down(turn, cs, buf):
                for f in down_loads(turn, cs, buf):
                    f()

            # The token B operands of a phase, (m, group) in MFMA order: kh's
            # two MFMAs. Each is read from the panel one group ahead and lives
            # for its n_j MFMAs only; the gate and up phases each read it.
            def b_order(kh):
                return [
                    (2 * kh + mm, gi)
                    for mm in range_constexpr(2)
                    for gi in range_constexpr(n_groups)
                ]

            def read_tok(buf, m, gi):
                frag = fx.make_rmem_tensor(4, Int32)
                frag.store(
                    read_frag((buf * PANEL + stack_off(m // 2, gi)) // 4 + b_off[m % 2])
                )
                return frag

            def phase(ph, xs, side, buf, b0, b_next):
                """Phase ``ph``'s MFMAs: ``b0`` is its first B, already read;
                returns ``b_next()``, read during its last group."""
                kh, up = ph // 2, ph % 2
                acc = acc_u if const_expr(up) else acc_g
                w, sc = w_r[ph % ring], s_r[ph % ring]
                order = b_order(kh)
                frags = {0: b0}

                def ahead(q):
                    def f():
                        if const_expr(q + 1 < len(order)):
                            frags[q + 1] = read_tok(buf, *order[q + 1])
                        else:
                            frags["next"] = b_next()

                    return f

                def job(q, j):
                    m, gi = order[q]

                    def f():
                        if const_expr("gu_mfma" in KO):
                            return
                        mfma(
                            acc[j][gi],
                            w[j][m % 2],
                            frags[q],
                            acc[j][gi],
                            (m % 2) * 2 + j % 2,
                            (m % 2) * 2 + gi % 2,
                            sc[j // 2].load()[0],
                            xs[gi // 2][kh],
                        )

                    return f

                mfma_run(
                    [
                        job(q, j)
                        for q in range_constexpr(len(order))
                        for j in range_constexpr(n_j)
                    ],
                    side,
                    {q * n_j: ahead(q) for q in range_constexpr(len(order))},
                )
                return frags["next"]

            # Loads one phase issues (step_plan has the schedule).
            n_phase_loads = 0 if const_expr("gu_w" in KO) else 2 * n_j + n_pairs

            def gate_up_prologue(cs):
                issue_tokens(0, 0)
                rocdl.sched_barrier(0)
                for ph in range_constexpr(ring - 1):
                    for f in phase_loads(0, ph, cs):
                        f()

            def gate_up_step(s, last, cs):
                buf = s % 2
                # vmcnt is in order: waiting for the step's DMA means waiting
                # until only the loads issued after it are in flight.
                rocdl.s_waitcnt(vmcnt=(ring - 1) * n_phase_loads)
                step_barrier()
                xs = [
                    [
                        fx.ptr_load(
                            fx.add_offset(
                                lds_i32, xs_r + (buf * n_groups + rg * 2 + c) * 64
                            )
                        )
                        for c in range_constexpr(2)
                    ]
                    for rg in range_constexpr(n_groups // 2)
                ]
                b0 = read_tok(buf, 0, 0)
                plan = step_plan(ring, last)
                for ph in range_constexpr(4):
                    side = [
                        f
                        for ds, tp, dma in plan[ph]
                        for f in ([lambda: issue_tokens(s + 1, 1 - buf)] if dma else [])
                        + phase_loads(s + ds, tp, cs)
                    ]
                    b_next = [
                        lambda kh=(ph + 1) // 2: read_tok(buf, 2 * kh, 0),
                        lambda: None,
                    ][ph // 3]
                    if const_expr(pp and ph > 0 and ph % (4 // pp_a) == 0):
                        barrier()  # ws 2: one down turn a 4 / pp_a phases
                    rocdl.sched_barrier(0)
                    b0 = phase(ph, xs, side, buf, b0, b_next)

            if const_expr(gu):
                gate_up_prologue(nb * slices)
                for sl in range_constexpr(slices):
                    cs = nb * slices + sl
                    for j in range_constexpr(n_j):
                        for gi in range_constexpr(n_groups):
                            acc_g[j][gi].store(fx.full(4, 0.0, Float32))
                            acc_u[j][gi].store(fx.full(4, 0.0, Float32))
                    for s in range(n_steps - 1):
                        gate_up_step(s, False, cs)
                    gate_up_step(n_steps - 1, True, cs)

                    # h = silu(g) * u.
                    h = [[None] * n_groups for _ in range_constexpr(n_j)]
                    for j in range_constexpr(n_j):
                        for gi in range_constexpr(n_groups):
                            g = acc_g[j][gi].load()
                            u = acc_u[j][gi].load()
                            vals = []
                            for r in range_constexpr(4):
                                e = fx.exp2(g[r] * fx.Float32(-LOG2E), fastmath="afn")
                                sig = Float32(
                                    rocdl.rcp(T.f32, (fx.Float32(1.0) + e).ir_value())
                                )
                                vals.append(g[r] * sig * u[r])
                            h[j][gi] = vals
                    # The next slice's first loads, or the first down weights, land
                    # during the requant.
                    rocdl.sched_barrier(0)
                    if const_expr(sl + 1 < slices):
                        gate_up_prologue(cs + 1)
                    else:
                        # Units (turn, slice) 0 .. dn_depth - 2, unit u in buffer u.
                        for q in range_constexpr((dn_depth - 1) * dn):
                            load_down(
                                fx.Int32(q // slices), nb * slices + q % slices, q
                            )
                    rocdl.sched_barrier(0)
                    # The per-token 1x32 requant: the pair's two tiles hold the 32
                    # columns 128 p + 32 w + [0, 32) of the slice, 8 a lane.
                    for p in range_constexpr(n_pairs):
                        kb = sl * n_kb + p  # the down GEMM's 128-K block
                        for gi in range_constexpr(n_groups):
                            m = fx.Float32(0.0)
                            for j in range_constexpr(2 * p, 2 * p + 2):
                                for r in range_constexpr(4):
                                    m = fx.maxnumf(
                                        m, fx.maxnumf(h[j][gi][r], -h[j][gi][r])
                                    )
                            m = fx.maxnumf(m, m.shuffle_xor(16, WAVE))
                            m = fx.maxnumf(m, m.shuffle_xor(32, WAVE))
                            e8, qs = _e8m0_from_amax(m)
                            # Byte kb % 4 of the (kq, gi) dword of token lane16,
                            # K block w; the four kgrp lanes store the same byte.
                            fx.ptr_store(
                                e8.to(Int8),
                                fx.add_offset(
                                    lds_u8,
                                    hs_w + ((kb // 4) * n_groups + gi) * 256 + kb % 4,
                                ),
                            )
                            for jj in range_constexpr(2):
                                v = h[2 * p + jj][gi]
                                pk = rocdl.cvt_scalef32_pk_fp4_f32(
                                    T.i32,
                                    fx.Int32(0).ir_value(),
                                    v[0].ir_value(),
                                    v[1].ir_value(),
                                    qs.ir_value(),
                                    0,
                                )
                                pk = rocdl.cvt_scalef32_pk_fp4_f32(
                                    T.i32,
                                    pk,
                                    v[2].ir_value(),
                                    v[3].ir_value(),
                                    qs.ir_value(),
                                    1,
                                )
                                off = (
                                    st_w[p]
                                    + (sl * h_panel + stack_off(0, gi) + jj * 8) // 2
                                )
                                fx.ptr_store(
                                    Int32(pk).to(Int16), fx.add_offset(lds_i16, off)
                                )
                step_barrier()  # ws 2: h of this tile handed to the down waves

            if const_expr(dn):
                # Admission: wait (bounded) while down_limit workgroups are in down.
                # (admit 16 lets every workgroup in: no semaphore at all.)
                if const_expr(down_limit < grid):  # noqa: SIM102 (trace-time if)
                    if tid == 0:
                        t_dead = now() + ADMIT_WAIT
                        while (sem_load() >= down_limit) & (now() - t_dead < 0):
                            llvm.inline_asm(
                                None, [], "s_sleep 2", "", has_side_effects=True
                            )
                        sem_add(1)
                if const_expr(not pp):
                    barrier()
                if const_expr("trace" in KO and not pp):  # noqa: SIM102
                    if tid == 0:
                        trace(it, 1)
                if const_expr(not gu):
                    # ws 2: the first down weights (gate/up issues them
                    # during its requant otherwise).
                    for q in range_constexpr(dn_depth - 1):
                        load_down(fx.Int32(q // slices), nb * slices + q % slices, q)

                # The h scales, the down B scale: dword (kq, gi), byte kb % 4.
                hs = [
                    [
                        fx.ptr_load(
                            fx.add_offset(lds_i32, hs_r + (kq * n_groups + gi) * 64)
                        )
                        for gi in range_constexpr(n_groups)
                    ]
                    for kq in range_constexpr(n_kq)
                ]
                if const_expr(ws != 1):
                    merge = make_merge(row0)

                def epilogue(slot, gi):
                    """Group gi's results, times the routing weight, into the relay."""
                    for t in range_constexpr(n_t):
                        v = y[t][gi].load() * Vec.filled(4, rw_b[gi], Float32)
                        frag = fx.make_rmem_tensor(4, BFloat16)
                        frag.store(v.to(BFloat16))
                        idx = relay_w[slot] + (
                            gi * 16 * RELAY_PITCH + 128 * (t // 2) + 16 * (t % 2)
                        )
                        fx.copy(
                            write8,
                            frag,
                            fx.make_view(
                                fx.add_offset(lds_bf16, idx), fx.make_layout(4, 1)
                            ),
                        )

                def down_turn(turn, slot, u0, prev):
                    """MFMAs of ``turn`` into relay ``slot``, one unit per column slice
                    (K = cols), the weights of unit u in buffer u % dn_depth;
                    meanwhile loads the weights dn_depth - 1 units ahead and merges
                    turn ``prev`` (the other slot)."""
                    for sl in range_constexpr(slices):
                        u = u0 + sl
                        ahead = sl + dn_depth - 1
                        nxt = turn + ahead // slices
                        if const_expr(ahead >= slices):
                            # Past the last turn: re-read it (an L2 hit), unused.
                            nxt = (nxt < n_turns).select(nxt, fx.Int32(n_turns - 1))
                        side = down_loads(
                            nxt,
                            nb * slices + ahead % slices,
                            (u + dn_depth - 1) % dn_depth,
                        )
                        w = w_d[u % dn_depth]
                        sw = s_d[u % dn_depth]

                        def read_dn(gi, frags):
                            for kb in range_constexpr(n_kb):
                                frags[kb].store(
                                    read_frag(
                                        st_b[kb % 2]
                                        + (sl * h_panel + stack_off(kb // 2, gi)) // 4
                                    )
                                )

                        def job(gi, kb, t, b):
                            k = sl * n_kb + kb  # 128-K block of the down GEMM

                            def f():
                                if const_expr("dn_mfma" in KO):
                                    return
                                mfma(
                                    y[t][gi],
                                    w[t][kb],
                                    b[kb],
                                    zero if const_expr(k == 0) else y[t][gi],
                                    (kb % 2) * 2 + t % 2,
                                    k % 4,
                                    sw[t // 2][kb // 2].load()[0],
                                    hs[k // 4][gi],
                                )

                            return f

                        # Token group major: a group's B is read from the h panel one
                        # group ahead and lives for its MFMAs only.
                        read_dn(0, b_dn[0])
                        n_side = len(side)
                        for gi in range_constexpr(n_groups):
                            if const_expr(gi + 1 < n_groups):
                                read_dn(gi + 1, b_dn[(gi + 1) % 2])
                            b = b_dn[gi % 2]
                            mfma_run(
                                [
                                    job(gi, kb, t, b)
                                    for kb in range_constexpr(n_kb)
                                    for t in range_constexpr(n_t)
                                ],
                                side[
                                    n_side
                                    * gi
                                    // n_groups : n_side
                                    * (gi + 1)
                                    // n_groups
                                ],
                            )
                            if const_expr(sl + 1 == slices and gi > 0):
                                epilogue(slot, gi - 1)
                            if const_expr(prev is not None and ws != 1):
                                merge(
                                    prev,
                                    1 - slot,
                                    sl * n_groups + gi,
                                    n_groups * slices,
                                )
                        if const_expr(sl + 1 == slices):
                            epilogue(slot, n_groups - 1)
                        elif const_expr(pp and (sl + 1) % (slices // pp_b) == 0):
                            barrier()  # ws 2: one gate/up step a slices / pp_b units
                    step_barrier()

                # Turns go in groups of n_group so the relay slots alternate and the
                # weight buffers cycle; turn t's merge runs under turn t + 1's MFMAs.
                def down_group_turns(t0, first):
                    for i in range_constexpr(n_group):
                        prev = None if const_expr(first and i == 0) else t0 + (i - 1)
                        down_turn(t0 + i, i % 2, (i * slices) % dn_depth, prev)

                down_group_turns(fx.Int32(0), True)
                for grp in range(1, n_turns // n_group):
                    down_group_turns(grp * n_group, False)
                if const_expr(ws != 1):
                    merge(fx.Int32(n_turns - 1), 1, 0, 1)
                if const_expr(pp):
                    barrier()  # matches gate/up's h handoff
                if const_expr(down_limit < grid):  # noqa: SIM102 (trace-time if)
                    if tid == 0:
                        sem_add(-1)

        def output_tile(row0):
            """The output waves (``ws``): one barrier per compute barrier, and
            turn t's relay slot merged in turn t + 1 (the last turn under the
            next tile's first step), so the compute waves' vmcnt never counts
            a store."""
            merge = make_merge(row0)
            for _ in range(slices * n_steps + 2):
                barrier()
            barrier()  # down turn 0
            merge(fx.Int32(0), 0, 0, 1)
            barrier()
            for g in range(1, n_turns // 2):
                merge(g * 2 - 1, 1, 0, 1)
                barrier()
                merge(g * 2, 0, 0, 1)
                barrier()
            merge(fx.Int32(n_turns - 1), 1, 0, 1)

        def tile_at(it):
            w_idx = (it < full).select(it * grid + lin, full * grid + tail)
            return w_idx // ps_deno, w_idx % ps_deno

        if const_expr(pp):
            # Round r: waves 0-3 run gate/up of tile r into h buffer r % 2,
            # waves 4-7 down and the output of tile r - 1, both passing n_pp
            # barriers.
            for it in range(n_tiles + 1):
                eb, nb = tile_at(it)
                eb_d, nb_d = tile_at(it - 1)
                if wave < 4:
                    if const_expr("trace" in KO):  # noqa: SIM102
                        if tid == 0:
                            trace(it, 0)
                    if it < n_tiles:
                        compute_tile(eb, nb, eb * ROWS, it, dn=False, hb=it % 2)
                    else:
                        idle(n_pp)
                    if const_expr("trace" in KO):  # noqa: SIM102
                        if tid == 0:
                            trace(it, 1)
                else:
                    if const_expr("trace" in KO):  # noqa: SIM102
                        if tid == THREADS:
                            trace(it, 2)
                    if it > 0:
                        compute_tile(
                            eb_d, nb_d, eb_d * ROWS, it, gu=False, hb=(it - 1) % 2
                        )
                    else:
                        idle(n_pp)
                    if const_expr("trace" in KO):  # noqa: SIM102
                        if tid == THREADS:
                            trace(it, 3)
        else:
            for it in range(n_tiles):
                eb, nb = tile_at(it)
                row0 = eb * ROWS
                if const_expr("trace" in KO):  # noqa: SIM102 (trace-time if)
                    if tid == 0:
                        trace(it, 0)
                if const_expr(ws):
                    if wave < 4:
                        compute_tile(eb, nb, row0, it)
                    else:
                        output_tile(row0)
                else:
                    compute_tile(eb, nb, row0, it)
                if const_expr("trace" in KO):
                    if tid == 0:
                        trace(it, 2)
                    if tid == THREADS:
                        trace(it, 3)

    kernel_fmoe(
        fx.Int64(fx.ptrtoint(arg_o)),
        fx.Int64(fx.ptrtoint(arg_x)),
        fx.Int64(fx.ptrtoint(arg_gu)),
        fx.Int64(fx.ptrtoint(arg_dw)),
        fx.Int64(fx.ptrtoint(arg_ids)),
        fx.Int64(fx.ptrtoint(arg_rw)),
        fx.Int64(fx.ptrtoint(arg_eids)),
        fx.Int64(fx.ptrtoint(arg_nvalid)),
        fx.Int64(fx.ptrtoint(arg_xs)),
        fx.Int64(fx.ptrtoint(arg_gs)),
        fx.Int64(fx.ptrtoint(arg_ds)),
        fx.Int64(fx.ptrtoint(arg_sem)),
        fx.Int64(fx.ptrtoint(arg_p)),
        i32_tokens,
        i32_experts,
        value_attrs={"rocdl.waves_per_eu": occ * (2 if ws else 1)},
    ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)
