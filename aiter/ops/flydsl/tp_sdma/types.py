# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shared call and result types of the TP MXFP4 MoE layer with an SDMA all-reduce.

``tp_sdma.layer`` (producer launch + standalone combine, ``fuse=2``) and
``tp_sdma.fused`` (one launch, ``fuse=1``) both take a ``TpMoeCall`` and return
a ``TpMoeOut``, so the layer dispatches on ``knobs.fuse`` without adapting
arguments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from torch import Tensor


@dataclass
class TpMoeCall:
    """One rank's inputs for one TP MoE layer call.

    ``x``: ``[T, D]`` bf16 activations (replicated across ranks).
    ``topk_ids`` / ``topk_weights``: ``[T, k]`` routing (replicated).
    ``w1`` ``[E, 2I, D/2]`` / ``w2`` ``[E, D, I/2]`` fp4x2 preshuffled (16, 16) and
    ``w1_scale`` / ``w2_scale`` ``e8m0_shuffle``d: this rank's I shard.
    ``residual``: ``[T, D]`` bf16, replicated; the layer returns the updated copy.
    ``norm_weight``: ``[D]`` RMSNorm weight; ``gemma`` selects GemmaRMSNorm.
    ``col_scales``: ``[D]`` fp32 column scales for ``out=int16_atomic`` (from
    ``fmoe_mxfp4.calibrate_int16_scales``); ignored otherwise.
    """

    x: Tensor
    topk_ids: Tensor
    topk_weights: Tensor
    w1: Tensor
    w2: Tensor
    w1_scale: Tensor
    w2_scale: Tensor
    residual: Tensor
    norm_weight: Tensor
    eps: float = 1e-6
    gemma: bool = False
    col_scales: Optional[Tensor] = None

    @property
    def tokens(self) -> int:
        return self.x.shape[0]

    @property
    def model_dim(self) -> int:
        return self.x.shape[1]

    @property
    def topk(self) -> int:
        return self.topk_ids.shape[1]


@dataclass
class TpMoeOut:
    """``out``: normed ``[T, D]`` bf16. ``residual_out``: ``residual + sum over
    ranks of the MoE output``. With ``epi_out=mxfp4`` also ``x_q`` / ``x_s`` in
    the ``gemm_a4w4`` layout (``per_1x32_f4_quant_hip(shuffle=True)``)."""

    out: Tensor
    residual_out: Tensor
    x_q: Optional[Tensor] = None
    x_s: Optional[Tensor] = None
