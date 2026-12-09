# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Canonical AITER op test and perf sweep for Grand MoE (gfx950)."""

from __future__ import annotations

import argparse
import itertools
import math

import pandas as pd
import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import (
    benchmark,
    checkAllclose,
    run_perftest,
)
from aiter.utility.fp4_utils import f32_to_mxfp4, mxfp4_to_f32

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950"]


def _quant_mx_ref(x: torch.Tensor, q_dtype: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent 1x32 MX quant reference (RCEIL E8M0)."""
    orig_shape = x.shape
    k = orig_shape[-1]
    xb = x.float().reshape(-1, k // 32, 32)
    amax = xb.abs().amax(dim=-1)
    max_norm = 448.0 if q_dtype == "fp8" else 6.0
    inv = amax / max_norm
    bexp = ((inv.view(torch.int32) + 0x7FFFFF) >> 23) & 0xFF
    e8m0 = torch.clamp(bexp, 0, 254).to(torch.uint8)
    scale = (e8m0.to(torch.int32) << 23).view(torch.float32).unsqueeze(-1)
    scaled = torch.where(scale > 0, xb / scale, torch.zeros_like(xb))
    if q_dtype == "fp8":
        q = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q.reshape(orig_shape), e8m0.reshape(*orig_shape[:-1], k // 32)
    q = f32_to_mxfp4(scaled.reshape(-1, k)).view(torch.uint8)
    return q.reshape(*orig_shape[:-1], k // 2), e8m0.reshape(*orig_shape[:-1], k // 32)


def _dequant_mx_ref(q: torch.Tensor, scale: torch.Tensor, q_dtype: str) -> torch.Tensor:
    """Independent 1x32 MX dequant reference to FP32."""
    if q_dtype == "fp8":
        vals = q.view(torch.float8_e4m3fn).float()
    else:
        q2d = q.view(torch.uint8).reshape(-1, q.shape[-1])
        vals = mxfp4_to_f32(q2d).float().reshape(*q.shape[:-1], q.shape[-1] * 2)
    k = vals.shape[-1]
    sc = (scale.to(torch.int32) << 23).view(torch.float32).reshape(-1, k // 32, 1)
    return (vals.reshape(-1, k // 32, 32) * sc).reshape(*vals.shape)


def _act_fp32(
    g: torch.Tensor,
    u: torch.Tensor,
    act: str,
    beta1: float = 4.0,
    beta2: float = 25.0,
    clamp_limit: float = float("inf"),
) -> torch.Tensor:
    if act == "silu_glu":
        return F.silu(g) * u
    if act == "clamped_swiglu":
        gc = torch.clamp(g, max=clamp_limit)
        uc = torch.clamp(u, min=-clamp_limit, max=clamp_limit)
        return gc * torch.sigmoid(1.702 * gc) * (uc + 1.0)
    if act == "situ_glu":
        gc = torch.clamp(g, max=clamp_limit)
        uc = torch.clamp(u, min=-clamp_limit, max=clamp_limit)
        sg = beta1 * torch.tanh(gc / beta1) * torch.sigmoid(gc)
        su = beta2 * torch.tanh(uc / beta2)
        return sg * su
    raise ValueError(f"Unsupported act={act!r}")


def run_torch(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1_f32: torch.Tensor,
    w2_f32: torch.Tensor,
    *,
    act: str,
    epi_mode: str,
    unit_offset_norm: bool,
    a_dtype: str = "fp8",
    h_dtype: str = "fp4",
    clamp_limit: float = float("inf"),
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    dtype: torch.dtype = dtypes.bf16,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Vectorized, host-sync-free independent FP32 reference for Grand MoE."""
    t_num, d_model = x.shape
    e_num = w1_f32.shape[0]
    i_loc = w1_f32.shape[1] // 2
    xq_ref, xs_ref = _quant_mx_ref(x.float(), a_dtype)
    x_f32 = _dequant_mx_ref(xq_ref, xs_ref, a_dtype)
    acc = torch.zeros((t_num, d_model), dtype=torch.float32, device=x.device)

    for e in range(e_num):
        w_e = torch.where(
            topk_ids == e, topk_weights.float(), torch.zeros_like(topk_weights.float())
        ).sum(dim=1, keepdim=True)
        gu = x_f32 @ w1_f32[e].t()
        h = _act_fp32(gu[:, :i_loc], gu[:, i_loc:], act, clamp_limit=clamp_limit)
        hq_ref, hs_ref = _quant_mx_ref(h, h_dtype)
        h_deq = _dequant_mx_ref(hq_ref, hs_ref, h_dtype)
        acc = acc + (h_deq @ w2_f32[e].t()) * w_e

    res_out = None
    if epi_mode == "raw_bf16":
        return acc.to(dtype), None

    if epi_mode == "add_rmsnorm":
        assert residual is not None
        acc = acc + residual.float()
        res_out = acc.to(dtype)

    rms = torch.rsqrt(acc.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = acc * rms
    if norm_weight is not None:
        nw = norm_weight.float()
        if unit_offset_norm:
            nw = nw + 1.0
        out = out * nw.unsqueeze(0)
    return out.to(dtype), res_out


@benchmark()
def test_grand_moe_op(
    t_num: int,
    d_model: int,
    i_loc: int,
    e_num: int,
    topk: int,
    quant_mode: str,
    act: str,
    epi_mode: str,
    wire_format: str,
    unit_offset_norm: bool,
    dtype: torch.dtype,
    clamp_limit: float = float("inf"),
    zero_token_experts: bool = False,
    gate_mode: str = "separated",
):
    from aiter.ops.flydsl.grand_moe import (
        GrandMoeContext,
        grand_moe,
        prepare_grand_moe_weights,
    )

    a_dtype, w_dtype = {
        "A4W4": ("fp4", "fp4"),
        "A8W4": ("fp8", "fp4"),
        "A8W8": ("fp8", "fp8"),
    }[quant_mode]
    h_dtype = "fp8" if quant_mode == "A8W8" else "fp4"

    g = torch.Generator(device="cuda").manual_seed(42 + t_num + i_loc + d_model)
    x = torch.randn((t_num, d_model), dtype=torch.float32, generator=g).to(dtype)

    # Deterministic routing (optionally leaving upper experts with 0 tokens)
    active_e = max(topk, e_num // 2) if zero_token_experts else e_num
    topk_ids = torch.empty((t_num, topk), dtype=torch.int32)
    for t in range(t_num):
        perm = torch.randperm(active_e, generator=g, device="cuda")[:topk]
        topk_ids[t] = perm.to(torch.int32)
    topk_weights = F.softmax(
        torch.randn((t_num, topk), dtype=torch.float32, generator=g), dim=-1
    )

    w1_raw_f32 = torch.randn(
        (e_num, 2 * i_loc, d_model), dtype=torch.float32, generator=g
    ) / math.sqrt(d_model)
    w2_raw_f32 = torch.randn(
        (e_num, d_model, i_loc), dtype=torch.float32, generator=g
    ) / math.sqrt(i_loc)

    w1_q, w1_s = _quant_mx_ref(w1_raw_f32, w_dtype)
    w2_q, w2_s = _quant_mx_ref(w2_raw_f32, w_dtype)
    w1_f32 = _dequant_mx_ref(w1_q, w1_s, w_dtype)
    w2_f32 = _dequant_mx_ref(w2_q, w2_s, w_dtype)

    w1_shuf, w2_shuf, w1s_shuf, w2s_shuf = prepare_grand_moe_weights(
        w1_q, w2_q, w1_s, w2_s, gate_mode=gate_mode
    )

    residual = (
        torch.randn((t_num, d_model), dtype=torch.float32, generator=g).to(dtype) * 0.5
        if epi_mode == "add_rmsnorm"
        else None
    )
    norm_weight = (
        torch.randn((d_model,), dtype=torch.float32, generator=g).to(dtype) * 0.2 + 1.0
        if epi_mode != "raw_bf16"
        else None
    )

    ref_out, ref_res = run_torch(
        x,
        topk_ids,
        topk_weights,
        w1_f32,
        w2_f32,
        act=act,
        epi_mode=epi_mode,
        unit_offset_norm=unit_offset_norm,
        a_dtype=a_dtype,
        h_dtype=h_dtype,
        clamp_limit=clamp_limit,
        residual=residual,
        norm_weight=norm_weight,
        dtype=dtype,
    )

    ctx = GrandMoeContext(
        None,
        tp_size=1,
        ep_size=1,
        max_tokens=max(t_num, 2048),
        model_dim=d_model,
        inter_dim_total=i_loc,
        num_experts_total=e_num,
        topk=topk,
    )
    out = torch.full((t_num, d_model), float("nan"), dtype=dtype)
    res_out = (
        torch.full((t_num, d_model), float("nan"), dtype=dtype)
        if epi_mode == "add_rmsnorm"
        else None
    )

    def _run():
        return grand_moe(
            x,
            topk_ids,
            topk_weights,
            w1_shuf,
            w2_shuf,
            w1s_shuf,
            w2s_shuf,
            ctx=ctx,
            tp_size=1,
            ep_size=1,
            a_dtype=a_dtype,
            h_dtype=h_dtype,
            p_dtype="fp8",
            wire_format=wire_format,
            act=act,
            clamp_limit=clamp_limit,
            epi_mode=epi_mode,
            out_dtype="bf16",
            residual=residual,
            norm_weight=norm_weight,
            unit_offset_norm=unit_offset_norm,
            gate_mode=gate_mode,
            out=out,
            residual_out=res_out,
        )

    candidates = {"grand_moe": _run}

    # FLOPs: 2 * T * topk * (2 * D * I_loc + D * I_loc) = 6 * T * topk * D * I_loc
    flops = 6 * t_num * topk * d_model * i_loc
    nbytes = (
        t_num * d_model * x.element_size()
        + e_num * (3 * i_loc * d_model // (2 if w_dtype == "fp4" else 1))
        + t_num * d_model * out.element_size()
    )

    ret = {"gfx": get_gfx_runtime()}
    # Principled 1x32 MX quantization tolerances (all elements must pass: assert err == 0)
    # Note: h_dtype="fp4" (E2M1) has a 50% step (4->6) at boundary flips (amplified by 1/rms in norm),
    # so we also assert SQNR >= 18 dB across the entire tensor.
    if wire_format == "int4" or quant_mode in ("A4W4", "A8W4"):
        rtol, atol = (0.50, 15.0 if epi_mode != "raw_bf16" else 5.0)
    else:
        rtol, atol = (0.20, 0.25)

    try:
        for name, fn in candidates.items():
            res, us = run_perftest(fn)
            ctx.check_error()
            err = checkAllclose(
                ref_out.to(dtypes.fp32),
                res.out.to(dtypes.fp32),
                rtol=rtol,
                atol=atol,
                msg=f"{name}: {quant_mode} {act} {epi_mode}",
            )
            assert err == 0, f"{name}: {err:.2%} elements outside tol"
            rf = ref_out.float()
            ef = rf - res.out.float()
            sqnr = 10.0 * math.log10(
                max(float((rf * rf).sum().item()), 1e-12)
                / max(float((ef * ef).sum().item()), 1e-12)
            )
            assert sqnr >= 18.0, f"{name}: SQNR={sqnr:.2f} dB < 18.0"
            if ref_res is not None and res.residual_out is not None:
                res_err = checkAllclose(
                    ref_res.to(dtypes.fp32),
                    res.residual_out.to(dtypes.fp32),
                    rtol=rtol,
                    atol=atol,
                    msg=f"{name}: residual_out",
                )
                assert res_err == 0, f"{name} residual_out: {res_err:.2%} outside tol"
            ret[f"{name} us"] = us
            ret[f"{name} TFLOPS"] = flops / us / 1e6
            ret[f"{name} TB/s"] = nbytes / us / 1e6
            ret[f"{name} err"] = err
            ret[f"{name} SQNR"] = sqnr
    finally:
        ctx.close()

    return ret


def test_cudagraph_and_varying_t() -> None:
    """Verify CUDAGraph capture+replay (odd & even epochs) and varying-T ctx reuse."""
    from aiter.ops.flydsl.grand_moe import (
        GrandMoeContext,
        grand_moe,
        prepare_grand_moe_weights,
    )

    d_model, i_loc, e_num, topk = 2048, 320, 8, 2
    g = torch.Generator(device="cuda").manual_seed(777)
    w1_raw = torch.randn(
        (e_num, 2 * i_loc, d_model), dtype=torch.float32, generator=g
    ) / math.sqrt(d_model)
    w2_raw = torch.randn(
        (e_num, d_model, i_loc), dtype=torch.float32, generator=g
    ) / math.sqrt(i_loc)
    w1_q, w1_s = _quant_mx_ref(w1_raw, "fp4")
    w2_q, w2_s = _quant_mx_ref(w2_raw, "fp4")
    w1_f32 = _dequant_mx_ref(w1_q, w1_s, "fp4")
    w2_f32 = _dequant_mx_ref(w2_q, w2_s, "fp4")
    w1_shuf, w2_shuf, w1s_shuf, w2s_shuf = prepare_grand_moe_weights(
        w1_q, w2_q, w1_s, w2_s
    )

    ctx = GrandMoeContext(
        None,
        tp_size=1,
        ep_size=1,
        max_tokens=2048,
        model_dim=d_model,
        inter_dim_total=i_loc,
        num_experts_total=e_num,
        topk=topk,
    )
    try:
        # 1. Varying-T reuse: T=1536 -> T=64 -> T=1536
        for t_num in (1536, 64, 1536):
            x = torch.randn((t_num, d_model), dtype=torch.float32, generator=g).to(
                dtypes.bf16
            )
            topk_ids = torch.stack(
                [
                    torch.randperm(e_num, generator=g, device="cuda")[:topk]
                    for _ in range(t_num)
                ]
            ).to(torch.int32)
            topk_w = F.softmax(
                torch.randn((t_num, topk), dtype=torch.float32, generator=g), dim=-1
            )
            ref_out, _ = run_torch(
                x,
                topk_ids,
                topk_w,
                w1_f32,
                w2_f32,
                act="situ_glu",
                epi_mode="raw_bf16",
                unit_offset_norm=False,
            )
            out = torch.full((t_num, d_model), float("nan"), dtype=dtypes.bf16)
            grand_moe(
                x,
                topk_ids,
                topk_w,
                w1_shuf,
                w2_shuf,
                w1s_shuf,
                w2s_shuf,
                ctx=ctx,
                tp_size=1,
                ep_size=1,
                wire_format="mxfp8",
                epi_mode="raw_bf16",
                out=out,
            )
            ctx.check_error()
            err = checkAllclose(
                ref_out.float(),
                out.float(),
                rtol=0.5,
                atol=5.0,
                msg=f"varying_T={t_num}",
            )
            assert err == 0
            rf = ref_out.float()
            ef = rf - out.float()
            sqnr = 10.0 * math.log10(
                max(float((rf * rf).sum().item()), 1e-12)
                / max(float((ef * ef).sum().item()), 1e-12)
            )
            assert sqnr >= 18.0, f"varying_T={t_num}: SQNR={sqnr:.2f} dB < 18.0"

        # 2. CUDAGraph capture + 6 replays (odd & even epochs) on non-default stream
        t_cg = 64
        x_cg = torch.randn((t_cg, d_model), dtype=torch.float32, generator=g).to(
            dtypes.bf16
        )
        ids_cg = torch.stack(
            [
                torch.randperm(e_num, generator=g, device="cuda")[:topk]
                for _ in range(t_cg)
            ]
        ).to(torch.int32)
        w_cg = F.softmax(
            torch.randn((t_cg, topk), dtype=torch.float32, generator=g), dim=-1
        )
        ref_cg, _ = run_torch(
            x_cg,
            ids_cg,
            w_cg,
            w1_f32,
            w2_f32,
            act="situ_glu",
            epi_mode="raw_bf16",
            unit_offset_norm=False,
        )
        out_cg = torch.full((t_cg, d_model), float("nan"), dtype=dtypes.bf16)

        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            grand_moe(
                x_cg,
                ids_cg,
                w_cg,
                w1_shuf,
                w2_shuf,
                w1s_shuf,
                w2s_shuf,
                ctx=ctx,
                tp_size=1,
                ep_size=1,
                wire_format="mxfp8",
                epi_mode="raw_bf16",
                out=out_cg,
            )
        s.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s):
            grand_moe(
                x_cg,
                ids_cg,
                w_cg,
                w1_shuf,
                w2_shuf,
                w1s_shuf,
                w2s_shuf,
                ctx=ctx,
                tp_size=1,
                ep_size=1,
                wire_format="mxfp8",
                epi_mode="raw_bf16",
                out=out_cg,
            )

        for step in range(6):
            out_cg.fill_(float("nan"))
            graph.replay()
            ctx.check_error()
            err = checkAllclose(
                ref_cg.float(),
                out_cg.float(),
                rtol=0.5,
                atol=5.0,
                msg=f"cudagraph step={step}",
            )
            assert err == 0
            rf = ref_cg.float()
            ef = rf - out_cg.float()
            sqnr = 10.0 * math.log10(
                max(float((rf * rf).sum().item()), 1e-12)
                / max(float((ef * ef).sum().item()), 1e-12)
            )
            assert sqnr >= 18.0, f"cudagraph step={step}: SQNR={sqnr:.2f} dB < 18.0"
    finally:
        ctx.close()


def test_empty_t_global() -> None:
    """Verify collective t_global == 0 returns empty tensors without launching or advancing epoch."""
    from aiter.ops.flydsl.grand_moe import (
        GrandMoeContext,
        grand_moe,
        prepare_grand_moe_weights,
    )

    d_model, i_loc, e_num, topk = 4608, 2304, 48, 8
    g = torch.Generator(device="cuda").manual_seed(999)
    w1_q, w1_s = _quant_mx_ref(
        torch.randn((e_num, 2 * i_loc, d_model), dtype=torch.float32, generator=g),
        "fp8",
    )
    w2_q, w2_s = _quant_mx_ref(
        torch.randn((e_num, d_model, i_loc), dtype=torch.float32, generator=g),
        "fp8",
    )
    w1_shuf, w2_shuf, w1s_shuf, w2s_shuf = prepare_grand_moe_weights(
        w1_q, w2_q, w1_s, w2_s, gate_mode="interleave"
    )
    ctx = GrandMoeContext(
        None,
        tp_size=1,
        ep_size=1,
        max_tokens=2048,
        model_dim=d_model,
        inter_dim_total=i_loc,
        num_experts_total=e_num,
        topk=topk,
    )
    try:
        epoch_before = int(ctx.epoch_buf.item())
        x0 = torch.empty((0, d_model), dtype=dtypes.bf16)
        ids0 = torch.empty((0, topk), dtype=torch.int32)
        w0 = torch.empty((0, topk), dtype=torch.float32)
        res = grand_moe(
            x0,
            ids0,
            w0,
            w1_shuf,
            w2_shuf,
            w1s_shuf,
            w2s_shuf,
            ctx=ctx,
            tp_size=1,
            ep_size=1,
            a_dtype="fp8",
            h_dtype="fp8",
            epi_mode="raw_bf16",
            gate_mode="interleave",
            t_global=0,
        )
        assert res.out.shape == (0, d_model)
        assert res.out.dtype == dtypes.bf16
        assert res.valid_rows == 0
        assert res.padded_rows == 0
        assert int(ctx.epoch_buf.item()) == epoch_before
    finally:
        ctx.close()


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning("grand_moe unsupported on %s; skipping", get_gfx_runtime())
        return

    try:
        import flydsl  # noqa: F401
    except ImportError:
        aiter.logger.warning("flydsl unavailable; skipping test_grand_moe")
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="Grand MoE op test and perf sweep",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        nargs="*",
        default=[dtypes.bf16],
        help="Input/output activation dtype (e.g. bf16)",
    )
    parser.add_argument(
        "-b",
        "--batch",
        type=int,
        nargs="*",
        default=[13, 1536],
        help="Token counts T to sweep (includes odd T and >1024 windowed path)",
    )
    parser.add_argument(
        "-s",
        "--mnk",
        type=dtypes.str2tuple,
        nargs="*",
        default=[
            (2048, 320, 8, 2),
        ],
        help="Shape tuples (D, I_loc, E, topk)",
    )
    parser.add_argument(
        "--quant-mode",
        type=str,
        nargs="*",
        default=["A8W4", "A4W4"],
        help="Quantization modes",
    )
    parser.add_argument(
        "--act",
        type=str,
        nargs="*",
        default=["situ_glu", "silu_glu"],
        help="Activation functions",
    )
    parser.add_argument(
        "--epi-mode",
        type=str,
        nargs="*",
        default=["raw_bf16", "rmsnorm_only"],
        help="Epilogue modes",
    )
    parser.add_argument(
        "--wire-format",
        type=str,
        nargs="*",
        default=["mxfp8", "int4"],
        help="Wire formats",
    )
    args = parser.parse_args()

    for dtype in args.dtype:
        rows = []
        # Full itertools.product over the CLI sweep lists
        for t_num, (d_model, i_loc, e_num, topk), qm, act, epi, wf in itertools.product(
            args.batch,
            args.mnk,
            args.quant_mode,
            args.act,
            args.epi_mode,
            args.wire_format,
        ):
            rows.append(
                test_grand_moe_op(
                    t_num,
                    d_model,
                    i_loc,
                    e_num,
                    topk,
                    qm,
                    act,
                    epi,
                    wf,
                    epi == "rmsnorm_only",
                    dtype,
                )
            )
        # Additional shapes, A8W8, add_rmsnorm, finite clamp_limit, 0-token experts, wide D=5120 (n_win=10)
        for d_m, i_l, e_n, tk in [
            (3584, 384, 8, 2),
            (2048, 576, 8, 2),
            (2048, 1536, 8, 2),
        ]:
            rows.append(
                test_grand_moe_op(
                    64,
                    d_m,
                    i_l,
                    e_n,
                    tk,
                    "A8W4",
                    "situ_glu",
                    "raw_bf16",
                    "mxfp8",
                    False,
                    dtype,
                )
            )
        rows.append(
            test_grand_moe_op(
                512,
                2048,
                1024,
                8,
                2,
                "A8W4",
                "situ_glu",
                "raw_bf16",
                "mxfp8",
                False,
                dtype,
            )
        )
        rows.append(
            test_grand_moe_op(
                64,
                2048,
                320,
                8,
                2,
                "A8W8",
                "situ_glu",
                "add_rmsnorm",
                "mxfp8",
                False,
                dtype,
            )
        )
        rows.append(
            test_grand_moe_op(
                64,
                2048,
                320,
                8,
                2,
                "A8W4",
                "clamped_swiglu",
                "raw_bf16",
                "mxfp8",
                False,
                dtype,
                clamp_limit=7.0,
            )
        )
        rows.append(
            test_grand_moe_op(
                64,
                2048,
                320,
                8,
                2,
                "A8W4",
                "situ_glu",
                "raw_bf16",
                "mxfp8",
                False,
                dtype,
                clamp_limit=7.0,
            )
        )
        rows.append(
            test_grand_moe_op(
                64,
                2048,
                320,
                8,
                2,
                "A8W4",
                "situ_glu",
                "raw_bf16",
                "mxfp8",
                False,
                dtype,
                zero_token_experts=True,
            )
        )
        rows.append(
            test_grand_moe_op(
                1536,
                5120,
                320,
                8,
                2,
                "A8W4",
                "situ_glu",
                "raw_bf16",
                "mxfp8",
                False,
                dtype,
            )
        )
        # Inkling-2-Small shape (D=4608, I=2304, E=48, k=8): separated A4W4 + interleave A8W8/A4W4
        for qm, gm in [
            ("A4W4", "separated"),
            ("A8W8", "interleave"),
            ("A4W4", "interleave"),
        ]:
            rows.append(
                test_grand_moe_op(
                    64,
                    4608,
                    2304,
                    48,
                    8,
                    qm,
                    "situ_glu",
                    "raw_bf16",
                    "mxfp8",
                    False,
                    dtype,
                    gate_mode=gm,
                )
            )
        test_cudagraph_and_varying_t()
        test_empty_t_global()
        df = pd.DataFrame(rows)
        aiter.logger.info(
            "grand_moe summary (markdown):\n%s", df.to_markdown(index=False)
        )


if __name__ == "__main__":
    main()
