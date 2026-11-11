# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Public TP MXFP4 MoE layer with an in-kernel SDMA all-reduce.

``tp_moe_layer(call, knobs, ctx) -> TpMoeOut`` runs one TP rank's MoE layer:

- ``fuse=2``: the producer (``prod=ours``: the FlyDSL fused MXFP4 MoE in its TP
  output mode; ``prod=aiter``: aiter's two-stage a4w4 with stage 2 writing P),
  then the standalone TP combine (top-k sum, INT4 reduce-scatter / all-gather
  over SDMA, residual add + (Gemma)RMSNorm (+MXFP4)), both on the current
  stream;
- ``fuse=1``: ``aiter.ops.flydsl.tp_sdma.fused.tp_moe_fused(call, knobs, ctx)``
  (one launch), imported lazily.

``TpMoeContext`` (one per TP group and shape family) owns everything that must
not be allocated per call or under graph capture: the combine's IPC inboxes,
flags and SDMA queues (``TpCombineContext``, reachable as ``ctx.cmb`` and
through attribute delegation), the producers' P scratch sized for
``max_tokens``, and the producer control words. Build it outside graph
capture, call the layer once eagerly at the largest T (compiles every kernel
and grows the producer scratch), then capture.

Knob semantics specific to ``fuse=2`` (plan section 8.2):

- ``overlap``: ``rowseg`` / ``both`` run the combine with ``seg_split`` row
  segments (the transport of segment s hides under segment s+1's work);
  ``none`` / ``colwin`` run it unsegmented (``u1``). ``colwin`` / ``both``
  also make our producer write window-outer (only useful under ``fuse=1``).
- ``stored`` (a layer argument, not a knob: our producer only): ``m < k``
  stores m slots in P and adds the rest atomically into O (hybrid).

Tuned configs: ``pick_config(...)`` reads ``tuned_tp_moe.csv`` next to this
file (one row per (E, k, D, I, T bucket, TP)); ``tp_moe_layer(call, None,
ctx)`` uses it.
"""

from __future__ import annotations

import csv
import os
import re
from dataclasses import fields, replace

import torch

from .context import TpCombineContext
from .knobs import TpMoeKnobs
from .types import TpMoeCall, TpMoeOut

# Sorting block (row tile) of our producer.
OURS_ROWS = 64
# Our producer's wave specialization in the TP output mode (ws 0 or 2).
OURS_WS = 2

TUNED_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tuned_tp_moe.csv")


def max_sorted_rows(tokens: int, topk: int, experts: int, block_m: int) -> int:
    """Rows of ``moe_sorting``'s padded sorted layout."""
    padded = tokens * topk + experts * block_m - topk
    return -(-padded // block_m) * block_m


def ours_geometry(
    model_dim: int,
    inter_dim: int,
    *,
    topk: int,
    p_dtype: str = "bf16",
    out: str = "stored",
    stored: int | None = None,
    overlap: str = "none",
    colwin_n: int = 2048,
    colwin_mode: str = "two_phase",
    pub: str = "wg",
    ws: int = OURS_WS,
    rows: int = OURS_ROWS,
):
    """``(slices, turn_n, ring)`` for our producer in the TP output mode, or a
    ``ValueError`` naming why no geometry fits. Stored partials need a tile to
    own a token's whole sum (``slices * 256 == I``); at I 1024 under ws 2 that
    fits LDS only with 128-column down turns."""
    from ..fmoe_mxfp4 import COLS
    from ..kernels.fmoe_mxfp4_gfx950 import check_config

    kind = (
        "int16_atomic"
        if out == "int16_atomic"
        else "fp8_1x32" if p_dtype == "fp8_1x32" else "bf16"
    )
    st = 0 if kind == "int16_atomic" else (topk if stored is None else int(stored))
    if kind == "fp8_1x32":
        st = topk
    ring = 2 if ws else 4
    errs = []
    n = inter_dim // COLS
    slices_opts = [n] if st else [s for s in range(min(n, 8), 0, -1) if n % s == 0]
    for slices in slices_opts:
        for turn_n in (256, 128):
            if kind == "fp8_1x32" and turn_n != 256:
                # fp8 1x32 partials come out NaN with 128-column down turns
                # (I 1024 under ws 2; measured 2026-11-10, layer-notes.md).
                errs.append(
                    f"slices {slices} turn {turn_n}: fp8 needs 256-column turns"
                )
                continue
            try:
                check_config(
                    model_dim,
                    inter_dim,
                    COLS,
                    slices,
                    2,
                    rows,
                    turn_n,
                    ring,
                    ws,
                    kind,
                    st,
                    topk,
                    overlap,
                    colwin_n if overlap == "colwin" else 0,
                    colwin_mode,
                    1,
                    pub,
                )
                return slices, turn_n, ring, st
            except ValueError as exc:
                errs.append(f"slices {slices} turn {turn_n}: {exc}")
    raise ValueError(
        f"prod=ours has no TP geometry for D {model_dim}, I {inter_dim}, k {topk}, "
        f"{kind}, stored {st}: " + "; ".join(errs)
    )


def check_layer_knobs(
    knobs: TpMoeKnobs,
    *,
    model_dim: int,
    inter_dim: int,
    topk: int,
    stored: int | None = None,
    capturing: bool = False,
) -> None:
    """Every layer-level rule on top of ``TpMoeKnobs.validate`` (raises)."""
    knobs.validate(model_dim)
    bad = []
    if knobs.epi == "none":
        bad.append("the layer returns the normed output: epi=none is combine-only")
    if capturing and knobs.xport == "host_gated":
        bad.append("xport=host_gated arms host copies per call and is eager only")
    if stored is not None and int(stored) != topk:
        if knobs.prod != "ours":
            bad.append("stored < k (hybrid) is our producer only")
        if knobs.out != "stored" or knobs.p_dtype != "bf16":
            bad.append("stored < k (hybrid) needs out=stored, p_dtype=bf16")
        if not 0 < int(stored) < topk:
            bad.append(f"stored={stored} must be in [1, k)")
    if knobs.fuse == 1 and stored is not None and int(stored) != topk:
        bad.append("fuse=1 has no hybrid (stored < k) path")
    if bad:
        raise ValueError(f"illegal layer config {knobs}: " + "; ".join(bad))
    if knobs.prod == "ours":
        ours_geometry(
            model_dim,
            inter_dim,
            topk=topk,
            p_dtype=knobs.p_dtype,
            out=knobs.out,
            stored=stored,
            overlap="colwin" if knobs.overlap in ("colwin", "both") else "none",
            colwin_n=knobs.colwin_n,
            colwin_mode=knobs.colwin_mode,
            pub=knobs.pub,
        )


def combine_knobs(knobs: TpMoeKnobs) -> TpMoeKnobs:
    """The knobs the standalone combine runs with: ``overlap`` none/colwin
    means one row segment."""
    if knobs.overlap in ("none", "colwin") and knobs.seg_split != "u1":
        return replace(knobs, seg_split="u1")
    return knobs


class TpMoeContext:
    """Per-TP-group state of the layer. Collective (IPC exchange); build it
    outside graph capture.

    Args:
        group: gloo process group over the TP ranks.
        device: this rank's device.
        max_tokens: largest T of any call.
        model_dim, topk, num_experts, inter_dim: the shape (I is this rank's
            shard).
        prods: producers to provision (``"ours"``, ``"aiter"``).
        sdma: SDMA transports to create (``"own_pkt"``, ``"host_gated"``).
        q_per_peer: ``own_pkt`` queues per peer.
        wires: wire formats the inboxes hold (``"int4"``, ``"bf16"``).
        peer_devices: HIP ordinal of every rank's GPU (default rank r on r).
    """

    def __init__(
        self,
        *,
        group,
        device,
        max_tokens: int,
        model_dim: int,
        topk: int,
        num_experts: int,
        inter_dim: int,
        prods=("ours", "aiter"),
        sdma=("own_pkt",),
        q_per_peer: int = 1,
        wires=("int4",),
        peer_devices=None,
    ):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("TpMoeContext must be built outside graph capture")
        self.device = torch.device(device)
        self.max_tokens = int(max_tokens)
        self.model_dim = int(model_dim)
        self.topk = int(topk)
        self.num_experts = int(num_experts)
        self.inter_dim = int(inter_dim)
        self.prods = tuple(prods)
        self.cmb = TpCombineContext(
            group=group,
            device=self.device,
            max_rows=self.max_tokens,
            model_dim=self.model_dim,
            wires=tuple(wires),
            sdma=tuple(sdma),
            q_per_peer=q_per_peer,
            peer_devices=peer_devices,
        )
        T, k, D = self.max_tokens, self.topk, self.model_dim
        self.p_aiter = None
        try:
            with torch.cuda.device(self.device):
                if "aiter" in self.prods:
                    from .producer_aiter import alloc_p

                    self.p_aiter = alloc_p(T, k, D, "bf16", device=self.device)
                if "ours" in self.prods:
                    from .. import fmoe_mxfp4 as fm

                    rows = max(
                        T * k, max_sorted_rows(T, k, self.num_experts, OURS_ROWS)
                    )
                    fm._partial(self.device, rows * D)
                    fm._scratch("s8", self.device, T * k * D // 32, torch.uint8)
                    fm._scratch("ctrl", self.device, 64, torch.int32)
                torch.cuda.synchronize(self.device)
        except Exception:
            self.cmb.close()
            raise
        self.last_prod = None

    def __getattr__(self, name):
        # TpCombineContext attributes (peer_tab, ctrl, err, epoch, xh_for, ...)
        # for callers (the fused launch) written against the combine context.
        cmb = self.__dict__.get("cmb")
        if cmb is None:
            raise AttributeError(name)
        return getattr(cmb, name)

    def check_error(self) -> None:
        """Raise on a combine timeout, a transport error or an int16 overflow
        of the last call (synchronizes)."""
        self.cmb.check_error()
        lp = self.last_prod
        if lp is not None and getattr(lp, "o32", None) is not None:
            ovf = int(lp.ctrl[15].item())
            if ovf:
                raise RuntimeError(
                    f"rank {self.cmb.rank}: out=int16_atomic overflowed the "
                    f"calibrated column scales ({ovf} contributions); recalibrate"
                )

    def close(self) -> None:
        self.p_aiter = None
        self.last_prod = None
        self.cmb.close()


def _sort_quant_ours(call: TpMoeCall, experts: int, zero_o: bool):
    from aiter import dtypes
    from aiter.fused_moe import moe_sorting
    from aiter.ops.quant import fused_dynamic_mxfp4_quant_moe_sort

    sti, sw, sei, nvi, moe_buf = moe_sorting(
        call.topk_ids,
        call.topk_weights,
        experts,
        call.model_dim,
        dtypes.bf16,
        OURS_ROWS,
        accumulate=zero_o,
    )
    xq, xs = fused_dynamic_mxfp4_quant_moe_sort(
        call.x,
        sorted_ids=sti,
        num_valid_ids=nvi,
        token_num=call.tokens,
        topk=call.topk,
        block_size=OURS_ROWS,
        sorted_weights=sw,
        num_experts_upper_bound=experts,
    )
    return sti, sw, sei, nvi, moe_buf, xq, xs


def produce_ours(call: TpMoeCall, knobs: TpMoeKnobs, stored: int | None = None):
    """Sort + quant once, then our fused kernel in the TP output mode. Returns
    ``(combine_inputs: dict, TpOutput)``."""
    from ..fmoe_mxfp4 import fmoe_mxfp4_g1u1_flydsl

    E = call.w2.shape[0]
    D, k = call.model_dim, call.topk
    inter = call.w2.shape[2] * 2
    overlap = "colwin" if knobs.overlap in ("colwin", "both") else "none"
    slices, turn_n, ring, st = ours_geometry(
        D,
        inter,
        topk=k,
        p_dtype=knobs.p_dtype,
        out=knobs.out,
        stored=stored,
        overlap=overlap,
        colwin_n=knobs.colwin_n,
        colwin_mode=knobs.colwin_mode,
        pub=knobs.pub,
    )
    if knobs.out == "int16_atomic" and call.col_scales is None:
        raise ValueError("out=int16_atomic needs call.col_scales")
    # moe_buf ([T, D] bf16) is zeroed only when the kernel accumulates into it:
    # the hybrid's atomic slots and, viewed as int32 [T, D/2], the int16
    # accumulator. With every slot stored it is never read.
    sti, sw, sei, nvi, moe_buf, xq, xs = _sort_quant_ours(
        call, E, zero_o=knobs.out == "int16_atomic" or st < k
    )
    res = fmoe_mxfp4_g1u1_flydsl(
        moe_buf,
        xq,
        call.w1,
        call.w2,
        sti,
        sw,
        sei,
        nvi,
        xs,
        call.w1_scale,
        call.w2_scale,
        slices=slices,
        rows=OURS_ROWS,
        turn_n=turn_n,
        ring=ring,
        stored=st,
        topk=k,
        ws=OURS_WS,
        tp=True,
        p_dtype=knobs.p_dtype,
        out_mode=knobs.out,
        col_scales=call.col_scales,
        overlap=overlap,
        colwin_n=knobs.colwin_n,
        colwin_mode=knobs.colwin_mode,
        pub=knobs.pub,
        prio=knobs.prio,
        tail=knobs.tail,
    )
    if res.o32 is not None:
        kw = {"p": None, "o": res.o32, "sc": call.col_scales.float().contiguous()}
    elif res.p8 is not None:
        kw = {"p": res.p8, "s8": res.s8}
    elif res.o is not None:
        kw = {"p": res.p, "o": res.o, "stored": st}
    else:
        kw = {"p": res.p}
    return kw, res


def produce_aiter(call: TpMoeCall, knobs: TpMoeKnobs, ctx: TpMoeContext):
    """aiter's two-stage a4w4 (sort + quant + stage 1 + stage 2 into P)."""
    from .producer_aiter import produce_p_aiter

    if ctx.p_aiter is None:
        raise ValueError("the context was built without prod=aiter")
    T = call.tokens
    key = (T, *call.w2.shape, call.topk)
    args = (
        call.x,
        call.w1,
        call.w2,
        call.w1_scale,
        call.w2_scale,
        call.topk_ids,
        call.topk_weights,
    )
    s2 = _AITER_STAGE2.get(key)
    try:
        p = produce_p_aiter(
            *args, p_dtype="bf16", out=ctx.p_aiter[:T], stage2_kernel=s2
        )
    except NotImplementedError as exc:
        # Untuned shapes (e.g. I 1024 / 512 at TP2 / TP4) select aiter's
        # non-layout stage 2, which has no per-slot output. The selection
        # fails before any launch; retry with the layout GEMM2 of the same
        # sort block.
        m = _NONLAYOUT_RE.search(str(exc))
        if s2 is not None or m is None or int(m.group(1)) not in _LAYOUT_FALLBACK:
            raise
        s2 = _AITER_STAGE2[key] = _LAYOUT_FALLBACK[int(m.group(1))]
        p = produce_p_aiter(
            *args, p_dtype="bf16", out=ctx.p_aiter[:T], stage2_kernel=s2
        )
    return {"p": p}, None


# Stage-2 fallback of produce_aiter by sort block (tile_m) for shapes whose
# tuned (or default) stage 2 is not a layout GEMM2.
_LAYOUT_FALLBACK = {
    64: "flydsl_moe2_layout_afp4_wfp4_bf16_t64x256x128_reduce_sbm64",
    128: "flydsl_moe2_layout_afp4_wfp4_bf16_t128x256x128_reduce_sbm128",
}
_NONLAYOUT_RE = re.compile(r"flydsl_moe2_afp4_wfp4_bf16_t(\d+)x")
_AITER_STAGE2: dict = {}


def tp_moe_layer(
    call: TpMoeCall,
    knobs: TpMoeKnobs | None,
    ctx: TpMoeContext,
    *,
    stored: int | None = None,
    inplace: bool = False,
    out: torch.Tensor | None = None,
    mx_keep_bf16: bool = False,
) -> TpMoeOut:
    """One TP rank's MoE layer: MoE + TP all-reduce + residual add + RMSNorm.

    ``knobs`` None picks the tuned config for the shape (``pick_config``).
    ``stored``: hybrid slots of our producer (default all k).
    ``inplace``: update ``call.residual`` in place (default: a new tensor).
    Everything runs on the current stream; nothing synchronizes. Check
    ``ctx.check_error()`` when convenient (it synchronizes).
    """
    T, D, k = call.tokens, call.model_dim, call.topk
    inter = call.w2.shape[2] * 2
    if knobs is None:
        # The tuned lossless row (fp8 / int16 rows need allow_lossy).
        knobs, stored = pick_config(
            experts=call.w2.shape[0],
            topk=k,
            model_dim=D,
            inter_dim=inter,
            tokens=T,
            tp=ctx.cmb.world,
        )
    capturing = torch.cuda.is_current_stream_capturing()
    check_layer_knobs(
        knobs,
        model_dim=D,
        inter_dim=inter,
        topk=k,
        stored=stored,
        capturing=capturing,
    )
    if T > ctx.max_tokens or D != ctx.model_dim or k != ctx.topk:
        raise ValueError(
            f"call (T {T}, D {D}, k {k}) does not fit the context "
            f"(max T {ctx.max_tokens}, D {ctx.model_dim}, k {ctx.topk})"
        )
    if knobs.fuse == 1:
        try:
            from .fused import tp_moe_fused
        except ImportError as exc:
            raise NotImplementedError(
                "fuse=1 needs aiter.ops.flydsl.tp_sdma.fused.tp_moe_fused "
                f"(the single-launch path), which is not available: {exc}"
            ) from exc
        ctx.last_prod = None
        return tp_moe_fused(call, knobs, ctx)
    if knobs.prod == "ours":
        if "ours" not in ctx.prods:
            raise ValueError("the context was built without prod=ours")
        kw, ctx.last_prod = produce_ours(call, knobs, stored)
    else:
        kw, ctx.last_prod = produce_aiter(call, knobs, ctx)
    from .combine import tp_combine

    res_out = call.residual if inplace else torch.empty_like(call.residual)
    p = kw.pop("p")
    outs = tp_combine(
        p,
        call.residual,
        call.norm_weight,
        call.eps,
        combine_knobs(knobs),
        ctx.cmb,
        topk=k,
        gemma=call.gemma,
        residual_out=res_out,
        out=out,
        mx_keep_bf16=mx_keep_bf16,
        **kw,
    )
    if knobs.epi_out == "mxfp4":
        return TpMoeOut(out=outs[0], residual_out=outs[1], x_q=outs[2], x_s=outs[3])
    return TpMoeOut(out=outs[0], residual_out=outs[1])


# --------------------------------------------------------------------------
# Tuned configs

_KNOB_FIELDS = [f.name for f in fields(TpMoeKnobs)]
_KEY_FIELDS = ("experts", "topk", "model_dim", "inter_dim", "tp")
_TUNED: dict = {}


def _knob_value(name: str, text: str):
    if name in ("colwin_n", "fuse", "q_per_peer", "epi_rows", "e_unroll", "cmb_waves"):
        return int(text)
    if name == "cmb_ctas":
        return text if text == "all" else int(text)
    return text


def load_tuned(path: str = TUNED_CSV) -> list:
    """Rows of the tuned CSV as dicts (cached per path)."""
    rows = _TUNED.get(path)
    if rows is None:
        rows = []
        if os.path.exists(path):
            with open(path, newline="") as fh:
                for r in csv.DictReader(fh):
                    rows.append(r)
        _TUNED[path] = rows
    return rows


def pick_config(
    *,
    experts: int,
    topk: int,
    model_dim: int,
    inter_dim: int,
    tokens: int,
    tp: int,
    allow_lossy: bool = False,
    epi_out: str | None = None,
    path: str = TUNED_CSV,
):
    """``(TpMoeKnobs, stored)`` of the tuned row for the shape whose
    ``tokens`` bucket is nearest (log scale) to ``tokens``; the knob defaults
    when no row matches. Rows with ``lossy=1`` (fp8 partials, int16 atomics:
    within the layer accuracy bound but not eval-gated) are used only with
    ``allow_lossy``. ``epi_out`` overrides the row's output format."""
    want = (experts, topk, model_dim, inter_dim, tp)
    best = None
    for r in load_tuned(path):
        if tuple(int(r[f]) for f in _KEY_FIELDS) != want:
            continue
        if int(r.get("lossy") or 0) != int(bool(allow_lossy)):
            continue
        d = max(int(r["tokens"]), tokens) / max(min(int(r["tokens"]), tokens), 1)
        if best is None or d < best[0]:
            best = (d, r)
    if best is None:
        kn = TpMoeKnobs()
        return (replace(kn, epi_out=epi_out) if epi_out else kn), None
    r = best[1]
    # A knob column a row leaves empty (added after the row was tuned) takes
    # its default.
    kn = TpMoeKnobs(
        **{f: _knob_value(f, r[f]) for f in _KNOB_FIELDS if r.get(f, "") != ""}
    )
    if epi_out:
        kn = replace(kn, epi_out=epi_out)
    st = r.get("stored", "")
    return kn, (int(st) if st not in ("", "k") else None)


def write_tuned(rows: list, path: str = TUNED_CSV) -> None:
    """Write tuned rows (dicts with the key fields, ``tokens``, every knob,
    ``stored`` and measured columns), replacing rows with the same key."""

    def key(r):
        return (tuple(r[f] for f in _KEY_FIELDS), r["tokens"], r.get("lossy", "0"))

    old = {key(r): r for r in load_tuned(path)}
    for r in rows:
        r = {k: str(v) for k, v in r.items()}
        old[key(r)] = r
    cols = [
        *_KEY_FIELDS,
        "tokens",
        "lossy",
        *_KNOB_FIELDS,
        "stored",
        "layer_us",
        "stock_us",
    ]
    extra = sorted({k for r in old.values() for k in r} - set(cols))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols + extra, extrasaction="ignore")
        w.writeheader()
        for k in sorted(old, key=lambda kk: (kk[0], int(kk[1]), kk[2])):
            w.writerow({c: old[k].get(c, "") for c in cols + extra})
    _TUNED.pop(path, None)


__all__ = [
    "TpMoeContext",
    "check_layer_knobs",
    "combine_knobs",
    "load_tuned",
    "ours_geometry",
    "pick_config",
    "produce_aiter",
    "produce_ours",
    "tp_moe_layer",
    "write_tuned",
]
