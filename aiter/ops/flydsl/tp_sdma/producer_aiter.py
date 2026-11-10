# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``prod=aiter``: aiter's two-stage a4w4 MXFP4 MoE writing the per-(token, slot)
partials P for a downstream TP combine, without the top-k reduce.

Route: the ordinary ``fused_moe`` front end (tuned config lookup, ``moe_sorting``,
fused X quant + scale sort, stage 1) runs unchanged through ``_fused_moe_impl``.
Two internal hooks of that function (also used by ``comm_fused_moe_runtime``)
select the stage-2 behaviour:

- ``_metadata_transform`` swaps the tuned stage-2 kernel for a layout GEMM2 with
  the ``reduce`` epilogue. That epilogue stores
  ``out[token * topk + slot] = w[token, slot] * (h @ W2[e].T)`` in bf16, which is
  P[T, k, D] token-major (plan section 9.4). The tuned ds rows use the ``scatter``
  epilogue, which writes *unweighted* rows in sorted order.
- ``_stage2_override`` launches that GEMM2 into P and skips the top-k reduction
  (``_run_moe_reduction`` / ``mxfp4_moe_scatter_reduce``).

``layout='sorted'`` keeps the tuned ``scatter`` GEMM2 and returns its sorted-order
rows plus the maps a consumer needs to gather them (:class:`AiterPSorted`); it is
the cheapest stage 2 where it applies, but it is not the section 9.4 layout.

Every launch goes to ``torch.cuda.current_stream()``. A combine launched on the same
stream after this function returns reads complete P with no extra signal; a combine
on another stream must wait on an event recorded on this stream after the call.
Graph capture works as for ``fused_moe``; pass ``out`` so P has a fixed address.

``sum(P, dim=1)`` equals stock ``fused_moe`` up to the order and rounding of the
top-k sum (P rows are rounded to bf16 before the sum).
"""

from __future__ import annotations

import functools
import re
from dataclasses import replace
from typing import NamedTuple

import torch

from aiter import ActivationType, QuantType

_EPILOG_RE = re.compile(r"_(atomic|reduce|scatter)(?=_|$)")
_LAYOUT_PFX = "flydsl_moe2_layout_afp4_wfp4_bf16_"

P_DTYPES = ("bf16", "fp8_1x32")
LAYOUTS = ("token", "sorted")

# Tuned stage 2 -> the reduce-epilogue GEMM2 that writes P fastest. Measured on
# MI355X (gfx950), paired medians, 2026-11-10: ds_8k 306 vs 321 us, ds_16k
# 572 vs 603 us for the plain epilogue swap (identical output). Shapes not listed
# keep the tuned tile with the epilogue swapped.
P_STAGE2_PREFERRED = {
    _LAYOUT_PFX
    + "t128x256x256_scatter_sbm128": _LAYOUT_PFX
    + "t128x256x128_reduce_sbm128",
}

# Kernel names chosen by the last call, for logs and notes.
last_selection: dict = {}


class AiterP8(NamedTuple):
    """fp8 P from the stage-2 fp8 route-out rows (``p_dtype='fp8_1x32'``).

    ``raw`` is uint8 ``[T * k, row_bytes]``: D float8_e4m3fn values, then D/32 e8m0
    scales, padded to a 64 B pitch. ``p8`` / ``s8`` are strided views of it shaped
    ``[T, k, D]`` and ``[T, k, D/32]``; value = ``fp8 * 2^(e - 127)``. The routing
    weights are NOT applied (aiter's fp8 route-out defers them to the reduce), so
    the consumer multiplies slot ``s`` of token ``t`` by ``topk_weights[t, s]``.
    """

    p8: torch.Tensor
    s8: torch.Tensor
    raw: torch.Tensor
    row_bytes: int
    weighted: bool = False


class AiterPSorted(NamedTuple):
    """Sorted-order partials from the ``scatter`` GEMM2 (``layout='sorted'``).

    ``p`` is bf16 ``[max_sorted, D]``, unweighted, one row per sorted route
    (padding rows are garbage). ``reverse_sorted`` is int32 ``[T, k]``: the row of
    ``p`` holding slot ``s`` of token ``t``, or < 0 for none. ``sorted_weights``
    is fp32 ``[max_sorted]``. Token ``t``'s output is
    ``sum_s sorted_weights[r] * p[r]`` with ``r = reverse_sorted[t, s]``.
    """

    p: torch.Tensor
    reverse_sorted: torch.Tensor
    sorted_weights: torch.Tensor
    weighted: bool = False


def _parse(name):
    from aiter.ops.flydsl.mxfp4_kname import parse_flydsl_v2_gemm2_kernel

    return parse_flydsl_v2_gemm2_kernel(name)


def p_stage2_kernel(kernel_name: str, layout: str = "token") -> str:
    """The layout GEMM2 that writes P for a tuned (or requested) stage-2 name."""
    cfg = _parse(kernel_name)
    if cfg is None:
        raise NotImplementedError(
            "produce_p_aiter needs a flydsl_moe2_layout_* stage 2; the tuned row "
            f"selected {kernel_name!r}"
        )
    if layout == "sorted":
        if cfg["tile_m"] != 128:
            raise NotImplementedError(
                f"layout='sorted' needs the BM=128 scatter GEMM2, got {kernel_name!r}"
            )
        name = re.sub(r"_persist", "", kernel_name)
        name = _EPILOG_RE.sub("_scatter", name, count=1)
        want = "scatter"
    else:
        name = P_STAGE2_PREFERRED.get(kernel_name)
        if name is None:
            name = _EPILOG_RE.sub("_reduce", kernel_name, count=1)
        want = "reduce"
    if _parse(name)["epilog"] != want:
        raise AssertionError(f"failed to rewrite {kernel_name!r} to {want}")
    return name


def _stage2_name_key(stage2) -> str:
    kw = getattr(stage2, "keywords", None) or {}
    return "kernelName2" if "kernelName2" in kw else "kernelName"


def _stage1_name(stage1) -> str:
    kw = getattr(stage1, "keywords", None) or {}
    return str(kw.get("kernelName1", kw.get("kernelName", "")))


def p_row_bytes(model_dim: int, p_dtype: str) -> int:
    """Bytes of one P row (one token-slot)."""
    if p_dtype == "bf16":
        return 2 * model_dim
    from aiter.ops.flydsl.kernels.mxfp4_gemm_common import (
        FP8OUT_PITCH_ALIGN,
        fp8out_row_bytes,
        fp8out_scale_blk,
    )

    return fp8out_row_bytes(
        model_dim,
        scale_blk=fp8out_scale_blk(model_dim),
        pitch_align=FP8OUT_PITCH_ALIGN,
    )


def max_sorted_rows(token_num: int, topk: int, num_experts: int, block_m: int) -> int:
    """Rows of ``moe_sorting``'s padded sorted layout (``layout='sorted'`` P rows)."""
    padded = token_num * topk + num_experts * block_m - topk
    return (padded + block_m - 1) // block_m * block_m


def alloc_p(
    token_num: int,
    topk: int,
    model_dim: int,
    p_dtype: str = "bf16",
    device=None,
    *,
    layout: str = "token",
    num_experts: int = 0,
    block_m: int = 128,
) -> torch.Tensor:
    """Allocate the P buffer ``produce_p_aiter(out=...)`` accepts."""
    if layout == "sorted":
        rows = max_sorted_rows(token_num, topk, num_experts, block_m)
        return torch.empty((rows, model_dim), dtype=torch.bfloat16, device=device)
    if p_dtype == "bf16":
        return torch.empty(
            (token_num, topk, model_dim), dtype=torch.bfloat16, device=device
        )
    return torch.empty(
        (token_num * topk, p_row_bytes(model_dim, p_dtype)),
        dtype=torch.uint8,
        device=device,
    )


def launch_gemm2(
    kernel_name: str,
    stage2_args: tuple,
    stage2_kwargs: dict,
    out: torch.Tensor,
    *,
    out_dtype: str = "bf16",
) -> torch.Tensor:
    """Launch one layout GEMM2 on ``fused_moe_2stages``' stage-2 arguments.

    ``reduce`` writes token-major ``out[T * k, ...]``; ``scatter`` writes unweighted
    rows in sorted order (``out[max_sorted, D]``); no top-k reduction runs.
    """
    from aiter.fused_moe import _mxfp4_scale_u8
    from aiter.ops.flydsl.kernels.mxmoe_dispatcher import (
        _validate_v2_gemm2_dtypes,
        mxfp4_moe_gemm2,
    )

    a2, w1, w2, sorted_ids, sorted_expert_ids, num_valid_ids, moe_out, topk = (
        stage2_args
    )
    cfg = _parse(kernel_name)
    _validate_v2_gemm2_dtypes(cfg["a_dtype"], cfg["b_dtype"])
    block_m = stage2_kwargs.get("block_m")
    sbm = cfg["sort_block_m"] or (int(block_m) if block_m else cfg["tile_m"])
    if block_m is not None and int(block_m) != sbm:
        raise ValueError(
            f"{kernel_name!r} expects sort_block_m={sbm}, sorting used {block_m}"
        )
    if stage2_kwargs.get("bias2") is not None:
        raise NotImplementedError("produce_p_aiter does not support a stage-2 bias")
    if stage2_kwargs.get("expert_mask") is not None:
        raise NotImplementedError("produce_p_aiter does not support EP masks")
    sorted_weights = stage2_kwargs.get("sorted_weights")
    if sorted_weights is None:
        raise NotImplementedError("doweight_stage1=True is not supported")
    if w2.element_size() == 1 and w2.dtype != torch.uint8:
        w2 = w2.view(torch.uint8)
    mxfp4_moe_gemm2(
        inter_sorted_quant=_mxfp4_scale_u8(a2),
        inter_sorted_shuffled_scale=_mxfp4_scale_u8(stage2_kwargs["a2_scale"]),
        w2_u8=w2,
        w2_scale_u8=_mxfp4_scale_u8(stage2_kwargs["w2_scale"]),
        sorted_expert_ids=sorted_expert_ids,
        cumsum_tensor=num_valid_ids,
        sorted_token_ids=sorted_ids,
        sorted_weights=sorted_weights,
        out=out,
        M_logical=moe_out.shape[0],
        max_sorted=a2.shape[0],
        NE=w2.shape[0],
        D_HIDDEN=w2.shape[1],
        D_INTER=w1.shape[1] // 2,
        topk=topk,
        BM=cfg["tile_m"],
        BN=cfg["tile_n"],
        BK=cfg["tile_k"],
        use_nt=cfg["use_nt"],
        a_dtype=cfg["a_dtype"],
        b_dtype=cfg["b_dtype"],
        epilog=cfg["epilog"],
        SBM=sbm,
        persist=cfg["persist"],
        g2_bf16_lds=cfg["bf16_lds"],
        g2_spart=cfg["spart"],
        out_dtype=out_dtype,
    )
    return out


def _check_out(out, shape, dtype):
    if tuple(out.shape) != tuple(shape) or out.dtype != dtype:
        raise ValueError(
            f"out must be {dtype} {tuple(shape)}, got {out.dtype} {tuple(out.shape)}"
        )
    if not out.is_contiguous():
        raise ValueError("out must be contiguous")


def produce_p_aiter(
    x_bf16: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    p_dtype: str = "bf16",
    stored: int | None = None,
    layout: str = "token",
    out: torch.Tensor | None = None,
    stage2_kernel: str | None = None,
    activation: ActivationType = ActivationType.Silu,
):
    """Run aiter's a4w4 two-stage MoE and return the unreduced partials.

    Args:
        x_bf16: ``[T, D]`` bf16 activations (quantized to MXFP4 inside, as stock).
        w1, w2, w1_scale, w2_scale: the weights ``fused_moe`` takes
            (``shuffle_weight(w, (16, 16))``, ``e8m0_shuffle`` scales).
        topk_ids, topk_weights: ``[T, k]`` routing.
        p_dtype: ``'bf16'``: P ``[T, k, D]`` bf16, row ``t * k + slot``, routing
            weights applied. ``'fp8_1x32'``: :class:`AiterP8` (weights deferred).
        stored: number of stored slots; only ``k`` (the default) is supported.
        layout: ``'token'`` (section 9.4) or ``'sorted'`` (:class:`AiterPSorted`,
            bf16 only, sorting block 128 only).
        out: optional preallocated P (see :func:`alloc_p`), e.g. a buffer the
            combine has registered.
        stage2_kernel: optional layout-GEMM2 name replacing the tuned stage 2;
            its epilogue is rewritten for ``layout``.

    The stage-1 kernel, sorting block and quant path are those of the tuned
    config ``fused_moe`` uses for the shape.
    """
    from aiter.fused_moe import _fused_moe_impl

    if p_dtype not in P_DTYPES:
        raise ValueError(f"p_dtype={p_dtype!r} not in {P_DTYPES}")
    if layout not in LAYOUTS:
        raise ValueError(f"layout={layout!r} not in {LAYOUTS}")
    if layout == "sorted" and p_dtype != "bf16":
        raise NotImplementedError("layout='sorted' has no fp8 output in aiter")
    token_num, topk = topk_ids.shape
    model_dim = w2.shape[1]
    if stored is not None and stored != topk:
        # The reduce epilogue has a single compile-time destination rule
        # (row token * topk + slot); stored slots plus an atomic O would need a
        # second epilogue in the same kernel, which aiter's GEMM2 lacks.
        raise NotImplementedError(
            f"stored={stored} < k={topk}: the hybrid layout is not available "
            "from aiter's stage-2 kernels"
        )
    if layout == "token":
        from aiter.fhmoe_contract import FHMOE_BUFFER_MAX_BYTES

        p_bytes = token_num * topk * p_row_bytes(model_dim, p_dtype)
        if p_bytes > FHMOE_BUFFER_MAX_BYTES:
            # The GEMM2 epilogue addresses P through a buffer descriptor with
            # 32-bit byte offsets.
            raise NotImplementedError(
                f"P is {p_bytes} bytes, over the 4 GiB stage-2 addressing limit"
            )
        if out is None:
            out = alloc_p(token_num, topk, model_dim, p_dtype, device=x_bf16.device)
        elif p_dtype == "bf16":
            _check_out(out, (token_num, topk, model_dim), torch.bfloat16)
        else:
            _check_out(
                out,
                (token_num * topk, p_row_bytes(model_dim, p_dtype)),
                torch.uint8,
            )

    selection = {}
    result = {}

    def metadata_transform(metadata):
        key = _stage2_name_key(metadata.stage2)
        tuned = str(metadata.stage2.keywords.get(key, ""))
        name = p_stage2_kernel(stage2_kernel or tuned, layout)
        selection.update(
            stage1=_stage1_name(metadata.stage1),
            stage2_tuned=tuned,
            stage2_p=name,
            block_m=int(metadata.block_m),
        )
        if name == tuned:
            return metadata
        stage2 = functools.partial(
            metadata.stage2.func,
            *metadata.stage2.args,
            **{**metadata.stage2.keywords, key: name},
        )
        return replace(metadata, stage2=stage2)

    def stage2_override(*, ordinary_stage2, stage2_args, stage2_kwargs):
        name = ordinary_stage2.keywords[_stage2_name_key(ordinary_stage2)]
        if layout == "token":
            return launch_gemm2(
                name,
                stage2_args,
                stage2_kwargs,
                out.view(token_num * topk, -1),
                out_dtype="bf16" if p_dtype == "bf16" else "fp8",
            )
        reverse_sorted = stage2_kwargs.get("reverse_sorted")
        if reverse_sorted is None:
            raise NotImplementedError("layout='sorted' needs the aux sort's maps")
        rows = stage2_args[0].shape[0]
        target = out
        if target is None:
            target = torch.empty(
                (rows, model_dim), dtype=torch.bfloat16, device=x_bf16.device
            )
        else:
            _check_out(target, (rows, model_dim), torch.bfloat16)
        launch_gemm2(name, stage2_args, stage2_kwargs, target)
        result["sorted"] = AiterPSorted(
            p=target,
            reverse_sorted=reverse_sorted.view(token_num, topk),
            sorted_weights=stage2_kwargs["sorted_weights"],
        )
        return target

    _fused_moe_impl(
        hidden_states=x_bf16,
        w1=w1,
        w2=w2,
        topk_weight=topk_weights,
        topk_ids=topk_ids,
        activation=activation.value,
        quant_type=QuantType.per_1x32.value,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        _metadata_transform=metadata_transform,
        _stage2_override=stage2_override,
    )
    last_selection.clear()
    last_selection.update(selection)
    if layout == "sorted":
        return result["sorted"]
    if p_dtype == "bf16":
        return out
    row_bytes = out.shape[1]
    raw3 = out.view(token_num, topk, row_bytes)
    return AiterP8(
        p8=raw3[..., :model_dim].view(torch.float8_e4m3fn),
        s8=raw3[..., model_dim : model_dim + model_dim // 32],
        raw=out,
        row_bytes=row_bytes,
    )


def p_to_token_f32(p, topk_weights: torch.Tensor | None = None) -> torch.Tensor:
    """Weighted fp32 ``[T, k, D]`` from any producer output (test/debug helper; the
    combine decodes in-kernel). ``topk_weights`` is needed for :class:`AiterP8`."""
    if isinstance(p, torch.Tensor):
        return p.float()
    if isinstance(p, AiterPSorted):
        r = p.reverse_sorted.long()
        valid = (r >= 0).unsqueeze(-1)
        r = r.clamp(min=0)
        v = p.p[r].float() * p.sorted_weights[r].unsqueeze(-1)
        return torch.where(valid, v, torch.zeros_like(v))
    v = p.p8.float()
    s = torch.exp2(p.s8.float() - 127.0)
    v = (v.view(*v.shape[:-1], -1, 32) * s.unsqueeze(-1)).view(v.shape)
    return v * topk_weights.float().unsqueeze(-1)
