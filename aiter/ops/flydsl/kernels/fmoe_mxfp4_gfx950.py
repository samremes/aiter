# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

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

# The implementation lives in the ``fmoe_mxfp4`` package (trace-time helpers);
# this module keeps the original import path.
from .fmoe_mxfp4 import *
from .fmoe_mxfp4 import __all__  # noqa: F401
