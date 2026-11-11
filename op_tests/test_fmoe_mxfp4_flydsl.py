# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""FlyDSL fused MXFP4 (a4w4) g1u1 silu MoE vs aiter's tuned 2-stage fused_moe and a torch reference."""

import argparse

import torch

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import fused_moe, fused_topk, moe_sorting
from aiter.ops.quant import fused_dynamic_mxfp4_quant_moe_sort, per_1x32_f4_quant
from aiter.ops.shuffle import shuffle_weight
from aiter.utility import fp4_utils

torch.set_default_device("cuda")


def _dq(q, s):
    """Dequantize MXFP4 [..., K/2] with e8m0 scales [prod(...), K/32] to f32 [..., K]."""
    v = fp4_utils.mxfp4_to_f32(q.view(torch.uint8))
    sc = fp4_utils.e8m0_to_f32(s.view(torch.uint8)).view(*v.shape[:-1], -1)
    return (v.view(*v.shape[:-1], -1, 32) * sc.unsqueeze(-1)).view(v.shape)


def make_case(token, E, topk, model_dim, inter_dim, seed=0):
    torch.manual_seed(seed)
    dtype = dtypes.bf16
    x = torch.randn((token, model_dim), dtype=dtype)
    w1 = torch.randn((E, 2 * inter_dim, model_dim), dtype=dtype) / 10
    w2 = torch.randn((E, model_dim, inter_dim), dtype=dtype) / 10
    score = torch.randn((token, E), dtype=dtype)
    topk_weights, topk_ids = fused_topk(x, score, topk, True)
    w1_q, w1_s = per_1x32_f4_quant(w1)  # [E, 2I, D/2], [E*2I, D/32]
    w2_q, w2_s = per_1x32_f4_quant(w2)  # [E, D, I/2], [E*D, I/32]
    del w1, w2
    return {
        "x": x,
        "w1_q": w1_q,
        "w1_s": w1_s,
        "w2_q": w2_q,
        "w2_s": w2_s,
        "w1_sh": shuffle_weight(w1_q, (16, 16)),
        "w2_sh": shuffle_weight(w2_q, (16, 16)),
        "w1_ss": fp4_utils.e8m0_shuffle(w1_s),
        "w2_ss": fp4_utils.e8m0_shuffle(w2_s),
        "topk_weights": topk_weights,
        "topk_ids": topk_ids,
        "E": E,
        "topk": topk,
        "model_dim": model_dim,
        "inter_dim": inter_dim,
    }


def torch_ref(c):
    """f32 reference with MXFP4-quantized X and h (as the a4w4 kernels see them)."""
    T_, D = c["x"].shape
    E, I = c["E"], c["inter_dim"]
    xq, xs = per_1x32_f4_quant(c["x"])
    x = _dq(xq, xs)
    out = torch.zeros((T_, D), dtype=torch.float32)
    for e in range(E):
        tok, slot = torch.nonzero(c["topk_ids"] == e, as_tuple=True)
        if tok.numel() == 0:
            continue
        w1 = _dq(c["w1_q"][e], c["w1_s"].view(E, -1)[e])
        w2 = _dq(c["w2_q"][e], c["w2_s"].view(E, -1)[e])
        gu = x[tok] @ w1.t()
        h = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
        hq, hs = per_1x32_f4_quant(h)
        h = _dq(hq, hs)
        out.index_add_(
            0, tok, (h @ w2.t()) * c["topk_weights"][tok, slot].unsqueeze(-1)
        )
    return out.to(dtypes.bf16)


def torch_ref_partials(c):
    """``torch_ref`` per routing slot: f32 [T, topk, D] (weights applied)."""
    T_, D = c["x"].shape
    E, I = c["E"], c["inter_dim"]
    xq, xs = per_1x32_f4_quant(c["x"])
    x = _dq(xq, xs)
    out = torch.zeros((T_, c["topk"], D), dtype=torch.float32)
    for e in range(E):
        tok, slot = torch.nonzero(c["topk_ids"] == e, as_tuple=True)
        if tok.numel() == 0:
            continue
        w1 = _dq(c["w1_q"][e], c["w1_s"].view(E, -1)[e])
        w2 = _dq(c["w2_q"][e], c["w2_s"].view(E, -1)[e])
        gu = x[tok] @ w1.t()
        h = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
        hq, hs = per_1x32_f4_quant(h)
        h = _dq(hq, hs)
        out[tok, slot] = (h @ w2.t()) * c["topk_weights"][tok, slot].unsqueeze(-1)
    return out


def fp8_1x32_emulate(p):
    """The fp8 1x32 partial format applied to f32 partials [..., D]: e8m0
    scale 2^ceil(log2(amax / 448)) per 32 columns, e4m3fn round to nearest."""
    g = p.reshape(*p.shape[:-1], -1, 32)
    am = g.abs().amax(-1, keepdim=True).clamp_min(2.0**-126)
    s = torch.exp2(torch.ceil(torch.log2(am / 448.0)))
    return ((g / s).to(torch.float8_e4m3fn).float() * s).view(p.shape)


def run_aiter(c):
    """The whole op as aiter dispatches it: sort, X quant + scale sort, stage1, stage2."""
    return fused_moe(
        c["x"],
        c["w1_sh"],
        c["w2_sh"],
        c["topk_weights"],
        c["topk_ids"],
        w1_scale=c["w1_ss"],
        w2_scale=c["w2_ss"],
        quant_type=QuantType.per_1x32,
        activation=ActivationType.Silu,
    )


def aiter_kernels(c):
    """Per-stage launch callables captured from one fused_moe call (stage1, stage2 only)."""
    calls = []
    aiter.fused_moe.kernel_bench_callable = calls
    try:
        run_aiter(c)
    finally:
        aiter.fused_moe.kernel_bench_callable = None
    return calls


def sq_rows(sq):
    """The sorting block of a sort_quant result."""
    return sq[0].shape[0] // sq[2].shape[0]


def sort_quant(c, block_m=64):
    """Our front end: moe_sorting (zeroes the output), then the X quant with the
    sorted scale shuffle, as fused_moe runs it."""
    sti, sw, sei, nvi, out = moe_sorting(
        c["topk_ids"], c["topk_weights"], c["E"], c["model_dim"], dtypes.bf16, block_m
    )
    xq, xs = fused_dynamic_mxfp4_quant_moe_sort(
        c["x"],
        sorted_ids=sti,
        num_valid_ids=nvi,
        token_num=c["x"].shape[0],
        topk=c["topk"],
        block_size=block_m,
        sorted_weights=sw,
        num_experts_upper_bound=c["E"],
    )
    return sti, sw, sei, nvi, out, xq, xs


def run_kernel(c, sq, slices=None, admit=0, **kw):
    """The fused kernel alone, on a prepared sort + quant (``out`` re-zeroed)."""
    from aiter.ops.flydsl.fmoe_mxfp4 import fmoe_mxfp4_g1u1_flydsl

    sti, sw, sei, nvi, out, xq, xs = sq
    out.zero_()
    kw.setdefault("rows", sq_rows(sq))
    kw.setdefault("topk", c["topk"])
    return fmoe_mxfp4_g1u1_flydsl(
        out,
        xq,
        c["w1_sh"],
        c["w2_sh"],
        sti,
        sw,
        sei,
        nvi,
        xs,
        c["w1_ss"],
        c["w2_ss"],
        slices=slices,
        admit=admit,
        **kw,
    )


def run_flydsl(c, slices=None, admit=0, **kw):
    """End to end: sort, quant + scale sort, fused kernel."""
    from aiter.ops.flydsl.fmoe_mxfp4 import fmoe_mxfp4_g1u1_flydsl

    sti, sw, sei, nvi, out, xq, xs = sort_quant(c, kw.get("rows", 64))
    kw.setdefault("topk", c["topk"])
    return fmoe_mxfp4_g1u1_flydsl(
        out,
        xq,
        c["w1_sh"],
        c["w2_sh"],
        sti,
        sw,
        sei,
        nvi,
        xs,
        c["w1_ss"],
        c["w2_ss"],
        slices=slices,
        admit=admit,
        **kw,
    )


def report(name, out, ref):
    """rel-RMS and max error in bf16 ULPs of the reference absmax."""
    out, ref = out.float(), ref.float()
    ulp = 2.0 ** (torch.floor(torch.log2(ref.abs().max())).item() - 7)
    err = (out - ref).abs().max().item()
    rel = ((out - ref).norm() / ref.norm()).item()
    ok = rel <= 2e-2 and torch.isfinite(out).all().item()
    print(
        f"[check] {name}: rel-RMS {rel:.4e}, max err {err:.4g} = {err / ulp:.2f} ULPs {'ok' if ok else 'FAILED'}"
    )
    return ok


def time_pair(fns, rounds=21, iters=20, warmup=3):
    """Paired alternating rounds with CUDA events; returns per-fn list of per-launch us."""
    for f in fns:
        for _ in range(warmup):
            f()
    torch.cuda.synchronize()
    res = [[] for _ in fns]
    for r in range(rounds):
        order = list(range(len(fns)))
        if r % 2:
            order.reverse()
        for i in order:
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            s.record()
            for _ in range(iters):
                fns[i]()
            e.record()
            e.synchronize()
            res[i].append(s.elapsed_time(e) * 1000 / iters)
    return res


def med(x):
    return sorted(x)[len(x) // 2]


# (T, E, topk, model_dim, inter_dim); a4w4 Silu rows tuned in aiter/configs/model_configs
ROWS = {
    "small": (128, 8, 2, 1024, 256),
    "ds_4k": (4096, 256, 8, 7168, 256),  # dsv3_fp4 (DeepSeek-R1 MXFP4, TP8)
    "ds_8k": (8192, 256, 8, 7168, 256),
    "ds_16k": (16384, 256, 8, 7168, 256),
    "ds_shared_16k": (16384, 257, 9, 7168, 256),
    "ds_tp4_16k": (16384, 256, 8, 7168, 512),
    "ds_ep8_16k": (16384, 33, 8, 7168, 2048),
    "kimik2_16k": (16384, 384, 8, 7168, 256),
    "q38_16k": (16384, 512, 10, 8192, 256),  # TP8 E 512, top-10, D 8192
    "odd_4k": (4093, 256, 8, 7168, 256),  # odd T: a partial last row block
    "odd_small": (517, 33, 6, 2048, 256),
}

# TP output-mode checks (--mode tpcheck): name -> wrapper kwargs; "k" in a
# value means topk, "k-3" topk - 3 (the hybrid). Every knob value appears.
TP_CASES = {
    "p_bf16_ws2": {"ws": 2, "stored": "k"},
    "p_bf16_ws0": {"ws": 0, "stored": "k"},
    "hybrid_ws2": {"ws": 2, "stored": "k-3"},
    # fp8 e4m3 partials carry ~2.65e-2 relRMS by format (an emulation of the
    # format on the f32 reference gives the same), above the 2e-2 bound: the
    # bound is reported as failing, and the kernel is checked against the
    # emulated format instead.
    "p_fp8_ws2": {"ws": 2, "stored": "k", "p_dtype": "fp8_1x32"},
    "p_fp8_ws0": {"ws": 0, "stored": "k", "p_dtype": "fp8_1x32"},
    "int16_ws2": {"ws": 2, "out_mode": "int16_atomic"},
    "int16_ws0": {"ws": 0, "out_mode": "int16_atomic"},
    "colwin_2p_2048": {"ws": 2, "stored": "k", "overlap": "colwin", "colwin_n": 2048},
    "colwin_2p_4096": {"ws": 2, "stored": "k", "overlap": "colwin", "colwin_n": 4096},
    "colwin_pp_2048": {
        "ws": 2,
        "stored": "k",
        "overlap": "colwin",
        "colwin_n": 2048,
        "colwin_mode": "pp_first",
    },
    "colwin_pp_4096": {
        "ws": 2,
        "stored": "k",
        "overlap": "colwin",
        "colwin_n": 4096,
        "colwin_mode": "pp_first",
    },
    "colwin_int16": {
        "ws": 2,
        "out_mode": "int16_atomic",
        "overlap": "colwin",
        "colwin_n": 2048,
    },
    "colwin_fp8_pp": {
        "ws": 2,
        "stored": "k",
        "p_dtype": "fp8_1x32",
        "overlap": "colwin",
        "colwin_n": 2048,
        "colwin_mode": "pp_first",
    },
    "colwin_hybrid": {"ws": 2, "stored": "k-3", "overlap": "colwin", "colwin_n": 4096},
    # Producer schedule knobs: wave priority and the split tail round.
    "p_bf16_ws2_prio_bmma": {"ws": 2, "stored": "k", "prio": "bmma"},
    "p_bf16_ws2_prio_bmmam_tail": {
        "ws": 2,
        "stored": "k",
        "prio": "bmma_merge",
        "tail": "split2",
    },
    "p_fp8_ws2_prio_b_tail": {
        "ws": 2,
        "stored": "k",
        "p_dtype": "fp8_1x32",
        "prio": "b",
        "tail": "split2",
    },
    "int16_ws2_tail": {"ws": 2, "out_mode": "int16_atomic", "tail": "split2"},
    # pub tile: one ctrl release a tile (the default releases once a WG).
    "p_bf16_ws2_pubtile": {"ws": 2, "stored": "k", "pub": "tile"},
    "int16_ws0_pubtile": {"ws": 0, "out_mode": "int16_atomic", "pub": "tile"},
    "colwin_pp_pubtile": {
        "ws": 2,
        "stored": "k",
        "overlap": "colwin",
        "colwin_n": 2048,
        "colwin_mode": "pp_first",
        "pub": "tile",
    },
    # KO-1 / KO-2 (design doc 11): window 0 paced under the ping-pong, then
    # decoupled 4-wave roles (down of windows 1.. | E + R of windows 0..W-2
    # into a scratch); "auto" windows (D/2, D/2 - 1024, 1024).
    "ko_paced_dec": {
        "ws": 2,
        "stored": "k",
        "p_dtype": "fp8_1x32",
        "overlap": "colwin",
        "colwin_mode": "pp_paced",
        "colwin_cols": "auto",
        "p2": "dec",
    },
    "ko_paced_dec_dyn_aux_bmma": {
        "ws": 2,
        "stored": "k",
        "p_dtype": "fp8_1x32",
        "overlap": "colwin",
        "colwin_mode": "pp_paced",
        "colwin_cols": "auto",
        "p2": "dec",
        "p2_steal": "xcd_dyn",
        "p2_aux": 2,
        "p2_unroll": 2,
        "prio": "bmma",
    },
    "ko_paced_dec_dyn1": {
        "ws": 2,
        "stored": "k",
        "p_dtype": "fp8_1x32",
        "overlap": "colwin",
        "colwin_mode": "pp_paced",
        "colwin_cols": "auto",
        "p2": "dec",
        "p2_steal": "xcd_dyn1",
    },
    "ko_first_donly_dyn": {
        "ws": 2,
        "stored": "k",
        "p_dtype": "fp8_1x32",
        "overlap": "colwin",
        "colwin_mode": "pp_first",
        "colwin_cols": "auto",
        "p2": "donly",
        "p2_steal": "xcd_dyn",
    },
}


def auto_cols(model_dim):
    """KO windows (D/2, D/2 - 1024, 1024): 3584x2560x1024 at D 7168."""
    h = model_dim // 2
    return f"{h}x{h - 1024}x1024"


def resolve_stored(c, kw):
    """``stored`` "k" is topk, "k-3" topk - 3; ``colwin_cols`` "auto"."""
    if kw.get("colwin_cols") == "auto":
        kw["colwin_cols"] = auto_cols(c["model_dim"])
    st = kw.get("stored", 0)
    if isinstance(st, str):
        kw["stored"] = c["topk"] - int(st[2:]) if st != "k" else c["topk"]
    return kw


def tp_kwargs(c, case):
    kw = dict(TP_CASES[case]) if isinstance(case, str) else dict(case)
    kw["tp"] = True
    return resolve_stored(c, kw)


def tp_decode(res, kw):
    """The f32 [T, D] sum the combine would compute from a TP output."""
    from aiter.ops.flydsl.fmoe_mxfp4 import decode_fp8_partials, decode_int16

    if res.o32 is not None:
        return decode_int16(res.o32, kw["col_scales"])
    if res.p8 is not None:
        return decode_fp8_partials(res.p8, res.s8).sum(1)
    o = res.p.float().sum(1)
    if res.o is not None:
        o = o + res.o.float()
    return o


def int16_scales(c, sq, kw):
    """Column scales for the int16 output from a bf16 P sample of every slot."""
    from aiter.ops.flydsl.fmoe_mxfp4 import calibrate_int16_scales

    base = {k: v for k, v in kw.items() if k in ("ws", "rows")}
    res = run_kernel(c, sq, tp=True, stored=c["topk"], **base)
    return calibrate_int16_scales(res.p, c["topk"])


def check_ctrl(name, res, kw, sq):
    """ctrl[0] == ctrl[8] == the tile count, every window too; no int16 overflow."""
    from aiter.ops.flydsl.fmoe_mxfp4 import colwin_windows, fmoe_grid

    rows = kw.get("rows", 64)
    n_work = (int(sq[3][0].item()) + rows - 1) // rows
    if kw.get("tail") == "split2":
        # A last round of at most half the grid counts each tile twice
        # (stored rows: one column tile, so the grid of I = 256, 1 slice).
        grid = fmoe_grid(sq[0].device, 256, 1)
        n_tail = n_work % grid
        n_work += n_tail if n_tail <= grid // 2 else 0
    ctrl = res.ctrl.cpu().tolist()
    ok = ctrl[0] == ctrl[8] == n_work
    n_win = 0
    if kw.get("overlap") == "colwin":
        n_win = colwin_windows(
            sq[5].shape[1] * 2, kw.get("colwin_n", 2048), kw.get("colwin_cols", "")
        )
        ok = ok and all(ctrl[1 + w] == n_work for w in range(n_win))
    if res.o32 is not None:
        ok = ok and ctrl[15] == 0
    if kw.get("p2", "none") != "none":
        ok = ok and ctrl[63] == 0  # no E/R wait timed out
    print(
        f"[check] {name} ctrl: tiles {ctrl[0]}/{ctrl[8]} (expect {n_work}), "
        f"windows {ctrl[1:1 + n_win]}, ovf {ctrl[15]} {'ok' if ok else 'FAILED'}"
    )
    return ok


def poison_partials():
    """NaN / junk into the shared partial scratch, so a case cannot pass on
    partials an earlier case left behind."""
    from aiter.ops.flydsl import fmoe_mxfp4 as fm

    for buf in fm._PARTIAL.values():
        buf.fill_(float("nan"))
    for (name, _), buf in fm._SCRATCH.items():
        if name == "s8":
            buf.fill_(0xFE)


def run_tp(c, sq, case, **extra):
    """One TP-mode launch of ``case`` on a prepared sort + quant; returns
    (decoded f32 [T, D], TpOutput, kwargs)."""
    kw = tp_kwargs(c, case)
    kw.update(extra)
    if kw.get("out_mode") == "int16_atomic" and "col_scales" not in kw:
        kw["col_scales"] = int16_scales(c, sq, kw)
    poison_partials()
    res = run_kernel(c, sq, **kw)
    return tp_decode(res, kw), res, kw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", nargs="*", default=["small"])
    p.add_argument("--shape", type=int, nargs=5, help="T E topk model_dim inter_dim")
    p.add_argument(
        "--mode",
        choices=["check", "bench", "baseline", "tpcheck", "tpbench"],
        default="check",
        help="tpcheck: every TP output-mode knob vs the reference; tpbench: "
        "paired kernel times of --configs (TP mode, no reduce)",
    )
    p.add_argument("--cases", nargs="*", help="tpcheck cases (default: all)")
    p.add_argument(
        "--configs",
        nargs="*",
        help="tpbench configs, e.g. ws=2,stored=k p_dtype=fp8_1x32,ws=2,stored=k",
    )
    p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--slices", type=int, help="column slices per tile")
    p.add_argument("--admit", type=int, default=0, help="down admission, grid/16")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tile-rows", type=int, default=64, choices=[64, 128])
    p.add_argument("--turn-n", type=int, choices=[128, 256])
    p.add_argument("--ring", type=int, choices=[2, 4])
    p.add_argument(
        "--stored", type=int, default=0, help="slots stored to partials, then reduced"
    )
    p.add_argument("--occ", type=int, default=1, choices=[1, 2], help="WGs per CU")
    p.add_argument(
        "--ws",
        type=int,
        default=0,
        choices=[0, 1, 2],
        help="1 output waves, 2 ping-pong",
    )
    a = p.parse_args()
    kw = {
        "rows": a.tile_rows,
        "turn_n": a.turn_n,
        "ring": a.ring,
        "stored": a.stored,
        "occ": a.occ,
        "ws": a.ws,
    }
    rows = {"custom": tuple(a.shape)} if a.shape else {r: ROWS[r] for r in a.rows}
    if a.mode in ("tpcheck", "tpbench"):
        ok = True
        for name, shape in rows.items():
            c = make_case(*shape, seed=a.seed)
            ok &= (tp_check if a.mode == "tpcheck" else tp_bench)(name, c, a)
        if not ok:
            raise SystemExit(1)
        return
    for name, shape in rows.items():
        c = make_case(*shape, seed=a.seed)
        ref = torch_ref(c) if shape[0] * shape[2] <= 4096 * 8 else None
        o_ai = run_aiter(c).clone()
        if ref is not None:
            report(f"{name} aiter vs ref", o_ai, ref)
        if a.mode == "baseline":
            calls = aiter_kernels(c)
            fns = [lambda c=c: run_aiter(c)] + [f for _, f in calls]
            t = time_pair(fns, rounds=a.rounds)
            parts = ", ".join(f"{n} {med(x):.1f}" for (n, _), x in zip(calls, t[1:]))
            print(
                f"[baseline] {name} {shape}: fused_moe end-to-end {med(t[0]):.1f} us ({parts} us)"
            )
            continue
        o_fly = run_flydsl(c, a.slices, a.admit, **kw).clone()
        if ref is not None:
            report(f"{name} flydsl vs ref", o_fly, ref)
        report(f"{name} flydsl vs aiter", o_fly, o_ai)
        if a.mode == "bench":
            sq = sort_quant(c, a.tile_rows)
            calls = aiter_kernels(c)
            fns = [
                lambda c=c: run_aiter(c),
                lambda c=c: run_flydsl(c, a.slices, a.admit, **kw),
                lambda c=c, sq=sq: run_kernel(c, sq, a.slices, a.admit, **kw),
            ] + [f for _, f in calls]
            t = time_pair(fns, rounds=a.rounds)
            ratios = sorted(f / s for f, s in zip(t[1], t[0]))
            wins = sum(r < 1 for r in ratios)
            stages = sum(med(x) for x in t[3:])
            print(
                f"[bench] {name} {shape}: aiter {med(t[0]):.1f} us, flydsl {med(t[1]):.1f} us, "
                f"paired median {100 * (ratios[len(ratios) // 2] - 1):+.2f}% "
                f"(flydsl faster {wins}/{len(ratios)}); kernel {med(t[2]):.1f} us "
                f"vs aiter stages {stages:.1f} us"
            )


def tp_check(name, c, a):
    """Every TP knob value (or ``--cases``) vs the reference (aiter past 32k
    routed rows); relRMS <= 2e-2, the tolerance of the standalone checks."""
    big = c["x"].shape[0] * c["topk"] > 4096 * 8
    ref = run_aiter(c).clone() if big else torch_ref(c)
    ref8 = None
    sq = sort_quant(c, a.tile_rows)
    ok = True
    for case in a.cases or TP_CASES:
        if TP_CASES[case].get("overlap") == "colwin" and c["model_dim"] < 4096:
            continue
        o, res, kw = run_tp(c, sq, case, rows=a.tile_rows)
        what = f"{name} tp {case} vs {'aiter' if big else 'ref'}"
        if kw.get("p_dtype") == "fp8_1x32":
            report(what + " (format over the bound, reported)", o, ref)
            if not big:
                if ref8 is None:
                    ref8 = fp8_1x32_emulate(torch_ref_partials(c)).sum(1)
                ok &= report(f"{name} tp {case} vs emulated fp8 1x32 ref", o, ref8)
        else:
            ok &= report(what, o, ref)
        ok &= check_ctrl(f"{name} tp {case}", res, kw, sq)
    return ok


def parse_config(c, text):
    kw = {}
    for item in filter(None, text.split(",")):
        k, v = item.split("=")
        kw[k] = int(v) if v.lstrip("-").isdigit() else v
    if kw.pop("tp", 1):
        return tp_kwargs(c, kw)
    return resolve_stored(c, kw)


def tp_bench(name, c, a):
    """Paired kernel-only times (TP mode: no reduce, ctrl memset included)."""
    sq = sort_quant(c, a.tile_rows)
    cfgs = a.configs or ["ws=2,stored=k", "ws=2,stored=k,p_dtype=fp8_1x32"]
    kws = []
    for text in cfgs:
        kw = parse_config(c, text)
        if kw.get("out_mode") == "int16_atomic":
            kw["col_scales"] = int16_scales(c, sq, kw)
        run_kernel(c, sq, **kw)
        kws.append(kw)
    fns = [lambda kw=kw: run_kernel(c, sq, **kw) for kw in kws]
    t = time_pair(fns, rounds=a.rounds)
    for text, x in zip(cfgs, t):
        ratios = sorted(y / b for y, b in zip(x, t[0]))
        print(
            f"[tpbench] {name} {text}: {med(x):.1f} us, paired vs first "
            f"{100 * (ratios[len(ratios) // 2] - 1):+.2f}%"
        )
    return True


if __name__ == "__main__":
    main()
