# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa: B023  (the per-tile closures are traced within their iteration)

"""Fused MXFP4 (a4w4) g1u1 silu MoE on gfx950, one persistent launch.

The MXFP4 sibling of ``fmoe_blockscale_gfx950``: gate/up GEMM, silu(gate) * up,
a per-token 1x32 MXFP4 requant, the down GEMM and the routed bf16 merge into
the output, per 64-row sorted block and ``slices * cols`` intermediate columns.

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
over the ``moe_sorting`` (block 64) of the routing: ``sorted_ids`` holds
``token | slot << 24`` (padding rows hold token T), ``sorted_expert_ids`` one
expert per 64-row block and ``num_valid_ids[0]`` the sorted row count.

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

Token panel (LDS). One K step is 512 fp4: two 256-K halves (kh) of four
16-token groups, a 128-byte row per token, 16 KiB, double buffered: the fp8
kernel's panel and DMA unchanged. MFMA ``m = 2 kh + mm`` reads chunk
``4 mm + kgrp``. The step's token scales (1 KiB) ride in LDS with it.

h. The quantized h of a slice is a panel in the same layout (the down B
operand), its scales a block per (512 K, group) in the MFMA B-scale layout
(byte ``kb % 4`` of dword ``16 kblk + token``), read into VGPRs once a tile.

Down, relay, atomics and admission are the fp8 kernel's; the routing weight
scales the f32 result before the bf16 pack.
"""

import math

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
ROWS = 64  # sorted rows per tile (moe_sorting block)
STEP_K = 512  # K per gate/up step: two 256-K halves, four MFMAs
TURN_N = 256  # down output columns per turn
ADMIT_WAIT = 5000  # longest down-admission wait, 100 MHz ticks (50 us)

# LDS map, bytes. The down relay overlays the gate/up token panels, which are
# dead by then; at offset 0 every relay access folds its constant part into the
# 16-bit ds offset. The token scales, h panels and h scales sit above it.
PANEL = 16 * 1024  # one token panel: (kh 2, group 4, token 16, 128 B)
RELAY_PITCH = TURN_N + 8  # bf16 per relay row; the pad staggers banks
OFF_RELAY = 0
RELAY = ROWS * RELAY_PITCH * 2
# The token scales of a step, (buffer 2, wave 4, 256 B), DMA'd with the panels.
# Outside the relay: a wave's next-tile DMA may overtake another's last merge.
OFF_XS = OFF_RELAY + 2 * RELAY
OFF_STAGE = OFF_XS + 2 * 4 * 256  # one h panel per column slice
H_BLOCK = 8 * 1024  # 256 K of an h panel: (group 4, token 16, 128 B)
assert OFF_STAGE % 1024 == 0
COLS = (256,)  # columns of one slice


def h_kq(cols, slices):
    """512-K blocks of the down GEMM: one h-scale dword (four bytes) each."""
    return (slices * cols + 511) // 512


def lds_bytes(cols, slices):
    return OFF_STAGE + slices * (cols // 256) * H_BLOCK + h_kq(cols, slices) * 1024


def down_group(slices, dn_depth):
    """Turns unrolled per down-loop iteration: even (the relay slots
    alternate) and a whole number of weight-buffer cycles."""
    return math.lcm(2, dn_depth // math.gcd(dn_depth, slices))


def check_config(model_dim, inter_dim, cols, slices=1, dn_depth=2):
    if cols not in COLS:
        raise ValueError(f"cols {cols}: the slice width is one of {COLS}")
    if slices < 1 or inter_dim % (cols * slices):
        raise ValueError(
            f"inter_dim {inter_dim} does not split into {slices} slices of {cols} columns"
        )
    if lds_bytes(cols, slices) > 160 * 1024:
        raise ValueError(f"{slices} slices of {cols} columns do not fit LDS")
    if model_dim % (2 * STEP_K):
        # Even step count: a slice's last step and the next prologue use
        # different panel buffers; the down turns pair up.
        raise ValueError(f"model_dim {model_dim} is not a multiple of {2 * STEP_K}")
    if dn_depth not in (2, 4) or (model_dim // TURN_N) % down_group(slices, dn_depth):
        raise ValueError(
            f"down depth {dn_depth} does not fit {model_dim // TURN_N} turns"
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
):
    check_config(D, I, cols, slices, dn_depth)
    n_group = down_group(slices, dn_depth)
    ps_deno = I // (cols * slices)  # column tiles per row block
    ARENA = lds_bytes(cols, slices)
    assert grid % 16 == 0 and grid % ps_deno == 0
    # Workgroups let into down at once, in grid / 16 (0: the fp8 rule).
    down_limit = (
        grid * admit // 16
        if admit
        else grid * (2 * TURN_N + slices * cols) // (8 * TURN_N)
    )
    n_steps = D // STEP_K
    n_turns = D // TURN_N
    n_j = cols // 64  # 16-column MFMA tiles per wave
    n_pairs = n_j // 2  # their 32-row scale groups
    n_groups = ROWS // 16
    n_kb = cols // 128  # 128-K down MFMAs per column slice
    n_kq = h_kq(cols, slices)
    h_panel = cols // 256 * H_BLOCK  # bytes of one slice's h panel
    off_hs = OFF_STAGE + slices * h_panel
    sn8_x = D // 256  # 256-K scale chunks per 32-row group, D-wide
    sn8_d = I // 256  # likewise, I-wide (the down weights)
    kernel_name = format_kernel_name(
        f"fmoe_mxfp4_g1u1_silu_{ROWS}x{cols}x{slices}_d{D}_i{I}"
    )

    @fx.struct
    class Arena:
        data: fx.Array[Int8, ARENA, 16]

    @flyc.kernel(name=kernel_name, known_block_size=[THREADS, 1, 1])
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
        i32_tokens: fx.Int32,
        i32_experts: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        wave = rocdl.readfirstlane(T.i32, tid // WAVE)
        lane = tid % WAVE
        lane16 = lane % 16
        kgrp = lane // 16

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
            return kh * 8192 + gi * 2048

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
        st_b = [opaque(OFF_STAGE // 4 + b_off[mm]) for mm in range_constexpr(2)]
        st_w = [
            opaque((OFF_STAGE + panel_off(lane16, p * 64 + wave * 16 + kgrp * 2)) // 2)
            for p in range_constexpr(n_pairs)
        ]
        hs_w = opaque(off_hs + (wave * 16 + lane16) * 4)  # bytes
        hs_r = opaque(off_hs // 4 + lane)
        xs_r = opaque(OFF_XS // 4 + lane)
        relay_w = opaque(OFF_RELAY // 2 + lane16 * RELAY_PITCH + wave * 32 + kgrp * 4)
        relay_r = opaque(OFF_RELAY // 4 + wave * (16 * RELAY_PITCH // 2) + lane)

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
            for _ in range_constexpr(4)
        ]  # [t][gi]
        b_dn = [
            [fx.make_rmem_tensor(4, Int32) for _ in range_constexpr(n_kb)]
            for _ in range_constexpr(2)
        ]  # [buffer][kb]
        w_g = [
            [fx.make_rmem_tensor(4, Int32) for _ in range_constexpr(4)]
            for _ in range_constexpr(n_j)
        ]  # [j][m]
        w_u = [
            [fx.make_rmem_tensor(4, Int32) for _ in range_constexpr(4)]
            for _ in range_constexpr(n_j)
        ]
        s_g = [
            [fx.make_rmem_tensor(1, Int32) for _ in range_constexpr(2)]
            for _ in range_constexpr(n_pairs)
        ]  # [pair][256-K chunk]
        s_u = [
            [fx.make_rmem_tensor(1, Int32) for _ in range_constexpr(2)]
            for _ in range_constexpr(n_pairs)
        ]
        w_d = [
            [
                [fx.make_rmem_tensor(4, Int32) for _ in range_constexpr(n_kb)]
                for _ in range_constexpr(4)
            ]
            for _ in range_constexpr(dn_depth)
        ]  # [buffer][t][kb]
        s_d = [
            [
                [fx.make_rmem_tensor(1, Int32) for _ in range_constexpr(n_kb // 2)]
                for _ in range_constexpr(2)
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

        for it in range(n_tiles):
            w_idx = (it < full).select(it * grid + lin, full * grid + tail)
            eb = w_idx // ps_deno
            nb = w_idx % ps_deno
            row0 = eb * ROWS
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

            # Wave w gathers token group w: rows 16 w + 8 b + (l >> 3).
            dma_src = []
            for b in range_constexpr(2):
                tok = (
                    vload(
                        load_i32, ids_src, row0 + wave * 16 + b * 8 + lane // 8, Int32
                    )
                    & 0xFFFFFF
                )
                dma_src.append(tok * (D // 2) + dma_byte[b])
            # Routing weights of the B lanes, group gi.
            rw_b = [
                vload(load_f32, rw_src, row0 + gi * 16 + lane16, Float32)
                for gi in range_constexpr(n_groups)
            ]
            # Wave w's token-scale block: 32-row group w // 2, chunk w % 2 of
            # the step (i32 units, wave-uniform).
            xs_wave = ((row0 // 32 + wave // 2) * sn8_x + wave % 2) * 64

            def issue_tokens(s, buf):
                for kh in range_constexpr(2):
                    for b in range_constexpr(2):
                        lds_off = (
                            buf * PANEL + stack_off(kh, 0) + wave * 2048 + b * 1024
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
                xs_dst = fx.make_view(
                    fx.add_offset(
                        lds_i32,
                        rocdl.readfirstlane(T.i32, OFF_XS // 4 + (buf * 4 + wave) * 64),
                    ),
                    fx.make_layout(1, 1),
                )
                fx.copy(
                    dma4.set_value("soffset", xs_wave + s * 128),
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

            def matrix_loads(w, sc, s, up, cs):
                """A step's weights and scales of gate or up, in MFMA order."""
                rt0 = cs * (cols // 16) + (I // 16 if up else 0) + 2 * wave
                out = []
                for m in range_constexpr(4):
                    if const_expr(m % 2 == 0):
                        for p in range_constexpr(n_pairs):
                            out.append(
                                lambda p=p, m=m: load_scale(
                                    gs_w,
                                    rt0 // 2 + 4 * p,
                                    sn8_x,
                                    s * 2 + m // 2,
                                    sc[p][m // 2],
                                )
                            )
                    for j in range_constexpr(n_j):
                        rt = rt0 + 8 * (j // 2) + j % 2
                        out.append(
                            lambda j=j, m=m, rt=rt: load_weight(
                                gu_w, rt, D // 2, s * 4 + m, w[j][m]
                            )
                        )
                return out

            def load_matrix(w, sc, s, up, cs):
                for f in matrix_loads(w, sc, s, up, cs):
                    f()

            def down_loads(turn, cs, buf):
                rt0 = turn * (TURN_N // 16) + 2 * wave
                out = []
                for kb in range_constexpr(n_kb):
                    if const_expr(kb % 2 == 0):
                        for p in range_constexpr(2):
                            out.append(
                                lambda p=p, kb=kb: load_scale(
                                    ds_w,
                                    rt0 // 2 + 4 * p,
                                    sn8_d,
                                    cs * (cols // 256) + kb // 2,
                                    s_d[buf][p][kb // 2],
                                )
                            )
                    for t in range_constexpr(4):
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

            # The token B operands of a step, (m, group) in MFMA order. Each
            # is read from the panel one group ahead and lives for its n_j
            # MFMAs only; the gate and up sweeps each read the panel once.
            b_order = [
                (m, gi) for m in range_constexpr(4) for gi in range_constexpr(n_groups)
            ]

            def read_tok(buf, q):
                m, gi = b_order[q]
                frag = fx.make_rmem_tensor(4, Int32)
                frag.store(
                    read_frag((buf * PANEL + stack_off(m // 2, gi)) // 4 + b_off[m % 2])
                )
                return frag

            def sweep(w, sc, acc, xs, side, buf, b0, b_next):
                """One projection's MFMAs over the step: ``b0`` is its first B,
                already read; returns ``b_next()``, read during its last group."""
                frags = {0: b0}

                def ahead(q):
                    def f():
                        if const_expr(q + 1 < len(b_order)):
                            frags[q + 1] = read_tok(buf, q + 1)
                        else:
                            frags["next"] = b_next()

                    return f

                def job(q, j):
                    m, gi = b_order[q]

                    def f():
                        mfma(
                            acc[j][gi],
                            w[j][m],
                            frags[q],
                            acc[j][gi],
                            (m % 2) * 2 + j % 2,
                            (m % 2) * 2 + gi % 2,
                            sc[j // 2][m // 2].load()[0],
                            xs[gi // 2][m // 2],
                        )

                    return f

                mfma_run(
                    [
                        job(q, j)
                        for q in range_constexpr(len(b_order))
                        for j in range_constexpr(n_j)
                    ],
                    side,
                    {q * n_j: ahead(q) for q in range_constexpr(len(b_order))},
                )
                return frags["next"]

            # Loads issued after a step's DMA, which its wait leaves in flight.
            n_gate_loads = 4 * n_j + 2 * n_pairs

            def gate_up_prologue(cs):
                # Gate weights run a step ahead and land during the up MFMAs;
                # the up weights land during the gate MFMAs. The DMA goes
                # first: the step's wait then covers it alone.
                issue_tokens(0, 0)
                rocdl.sched_barrier(0)
                load_matrix(w_g, s_g, 0, False, cs)

            def gate_up_step(s, last, cs):
                buf = s % 2
                # vmcnt is in order: waiting for the step's DMA means waiting
                # until only the gate loads issued after it are in flight.
                rocdl.s_waitcnt(vmcnt=n_gate_loads)
                gpu.barrier()
                b0 = read_tok(buf, 0)
                side_g = matrix_loads(w_u, s_u, s, True, cs)
                side_u = []
                if const_expr(not last):
                    side_g.append(lambda: issue_tokens(s + 1, 1 - buf))
                    side_u = matrix_loads(w_g, s_g, s + 1, False, cs)
                xs = [
                    [
                        fx.ptr_load(
                            fx.add_offset(lds_i32, xs_r + (buf * 4 + rg * 2 + c) * 64)
                        )
                        for c in range_constexpr(2)
                    ]
                    for rg in range_constexpr(2)
                ]
                rocdl.sched_barrier(0)
                b0 = sweep(
                    w_g, s_g, acc_g, xs, side_g, buf, b0, lambda: read_tok(buf, 0)
                )
                rocdl.sched_barrier(0)
                sweep(w_u, s_u, acc_u, xs, side_u, buf, b0, lambda: None)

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
                    for q in range_constexpr(dn_depth - 1):
                        load_down(fx.Int32(q // slices), nb * slices + q % slices, q)
                rocdl.sched_barrier(0)
                # The per-token 1x32 requant: the pair's two tiles hold the 32
                # columns 128 p + 32 w + [0, 32) of the slice, 8 a lane.
                for p in range_constexpr(n_pairs):
                    kb = sl * n_kb + p  # the down GEMM's 128-K block
                    for gi in range_constexpr(n_groups):
                        m = fx.Float32(0.0)
                        for j in range_constexpr(2 * p, 2 * p + 2):
                            for r in range_constexpr(4):
                                m = fx.maxnumf(m, fx.maxnumf(h[j][gi][r], -h[j][gi][r]))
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
            gpu.barrier()

            # Admission: wait (bounded) while down_limit workgroups are in down.
            if tid == 0:
                t_dead = now() + ADMIT_WAIT
                while (sem_load() >= down_limit) & (now() - t_dead < 0):
                    llvm.inline_asm(None, [], "s_sleep 2", "", has_side_effects=True)
                sem_add(1)
            gpu.barrier()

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
            # The wave's 16 relay rows: its token ids, wave-uniform.
            out_tok = [
                sload(ids_src, row0 + wave * 16 + i) & 0xFFFFFF
                for i in range_constexpr(16)
            ]

            def merge(turn, slot, part, n_part):
                """Adds part ``part`` of ``n_part`` of the wave's relay rows into O:
                two dwords a row a lane, each atomic one contiguous 256-byte run."""
                sel = list(range(32))[part * 32 // n_part : (part + 1) * 32 // n_part]
                pairs = [
                    fx.ptr_load(
                        fx.add_offset(
                            lds_i32,
                            relay_r
                            + (
                                slot * RELAY // 4
                                + i // 2 * (RELAY_PITCH // 2)
                                + i % 2 * 64
                            ),
                        )
                    )
                    for i in sel
                ]
                # The turn offset rides in soffset; the token row stays in
                # voffset, the only part the range check sees.
                atom = atomic_bf16x2.set_value("soffset", turn * TURN_N)
                for i, pair in zip(sel, pairs):
                    col = (i % 2) * 128 + lane * 2
                    frag = fx.make_rmem_tensor(2, BFloat16)
                    frag.store(
                        Vec.from_elements([Int32(pair)], dtype=Int32).bitcast(BFloat16)
                    )
                    fx.copy(
                        atom, frag, fx.slice(o_dst, (None, out_tok[i // 2] * D + col))
                    )

            def epilogue(slot, gi):
                """Group gi's results, times the routing weight, into the relay."""
                for t in range_constexpr(4):
                    v = y[t][gi].load() * Vec.filled(4, rw_b[gi], Float32)
                    frag = fx.make_rmem_tensor(4, BFloat16)
                    frag.store(v.to(BFloat16))
                    idx = relay_w + (
                        slot * RELAY // 2
                        + gi * 16 * RELAY_PITCH
                        + 128 * (t // 2)
                        + 16 * (t % 2)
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
                        nxt, nb * slices + ahead % slices, (u + dn_depth - 1) % dn_depth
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
                                for t in range_constexpr(4)
                            ],
                            side[
                                n_side * gi // n_groups : n_side * (gi + 1) // n_groups
                            ],
                        )
                        if const_expr(sl + 1 == slices and gi > 0):
                            epilogue(slot, gi - 1)
                        if const_expr(prev is not None):
                            merge(prev, 1 - slot, sl * 4 + gi, 4 * slices)
                    if const_expr(sl + 1 == slices):
                        epilogue(slot, n_groups - 1)
                gpu.barrier()

            # Turns go in groups of n_group so the relay slots alternate and the
            # weight buffers cycle; turn t's merge runs under turn t + 1's MFMAs.
            def down_group_turns(t0, first):
                for i in range_constexpr(n_group):
                    prev = None if const_expr(first and i == 0) else t0 + (i - 1)
                    down_turn(t0 + i, i % 2, (i * slices) % dn_depth, prev)

            down_group_turns(fx.Int32(0), True)
            for grp in range(1, n_turns // n_group):
                down_group_turns(grp * n_group, False)
            merge(fx.Int32(n_turns - 1), 1, 0, 1)
            if tid == 0:
                sem_add(-1)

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
        i32_tokens,
        i32_experts,
        value_attrs={"rocdl.waves_per_eu": 1},
    ).launch(grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream)
