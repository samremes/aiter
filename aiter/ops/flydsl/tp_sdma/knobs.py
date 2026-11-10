# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compile-time knobs of the TP MXFP4 MoE layer with an SDMA all-reduce.

Every knob selects a path at trace time (a Python ``if`` on a ``Constexpr``),
so unselected paths cost nothing in the compiled kernel. Every knob value must
appear in the kernel name (``TpMoeKnobs.name_suffix``): FlyDSL's disk cache
keys on the name, not the body. Plan of record:
``~/dev/docs/quilt-fmoe-cursor/10-tp8-sdma-fused-moe-plan.md`` (sections 8, 9).

Tuning knobs must always produce correct output (within the fp32-oracle bound).
Profiling knockouts that give wrong results stay environment variables
(``FMOE_KO`` and friends) and are not knobs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

# Producer: our fused ws=2 kernel, or aiter's two-stage a4w4 with stage 2 writing P.
PROD = ("ours", "aiter")
# Dtype of the stored partials P[T, k, D].
P_DTYPE = ("bf16", "fp8_1x32")
# Local k-reduce: stored partials (summed by the combine) or packed int16 atomics.
OUT = ("stored", "int16_atomic")
# What the SDMA transport hides under.
OVERLAP = ("none", "rowseg", "colwin", "both")
# Row-segment weights for overlap in ("rowseg", "both"); see SEG_SPLITS.
SEG_SPLIT = ("u1", "u2", "u4", "d3", "d4", "d5", "d6")
SEG_SPLITS = {
    "u1": (1,),
    "u2": (1, 1),
    "u4": (1, 1, 1, 1),
    "d3": (3, 2, 1),
    "d4": (4, 3, 2, 1),
    "d5": (5, 4, 3, 2, 1),
    "d6": (6, 5, 4, 3, 2, 1),
}
COLWIN_N = (2048, 4096)
# pp_first: window 0 under the ws=2 ping-pong, later windows windowed down over h.
# two_phase: all gate/up (h materialized) first, then window-outer down.
COLWIN_MODE = ("pp_first", "two_phase")
# Workgroups doing combine work: "all" (grid-stride) or a dedicated count.
CMB_CTAS = ("all", 4, 8, 16, 32)
# after_barrier: combine starts after the producer's grid-wide done counter.
# idle_a: in a fused launch, the idle gate/up waves of the last ws=2 round start
# segment 0 early.
# idle_wg (appended by FUSED): idle_a without the last-round gate/up waves,
# only the WGs that finish a tile early pre-encode (fused-notes.md).
CMB_START = ("after_barrier", "idle_a", "idle_wg")
# 1: combine appended to the producer kernel; 2: producer then a standalone combine.
FUSE = (1, 2)
# Transport: own SDMA packets written by the kernel, MORI CCO put, Nico's
# host-pre-queued signal-gated copies (eager only), or CU stores (control).
# cu_direct (appended by COMBINE): the producing waves store the payload straight
# into the peer inboxes (QuickReduce style) and the put only publishes the flag.
XPORT = ("own_pkt", "cco_put", "host_gated", "cu_push", "cu_direct")
# Who issues the per-peer puts: one lane per peer of the last arriving WG, or one wave.
ISSUER = ("last_arriver", "one_wave")
# Completion: an SDMA atomic packet on a peer flag word, or a 4 B flag copy behind the data.
SIGNAL = ("atomic_pkt", "flag_copy")
Q_PER_PEER = (1, 2)
PREPOST = ("off", "ag_only")
# Epilogue: per row segment (needs whole rows in a segment), a separate pass, or none
# (return the packed gathered result).
EPI = ("inline_seg", "separate", "none")
EPI_OUT = ("bf16", "mxfp4")
# Wire format of RS and AG.
WIRE = ("int4", "bf16")
# Producer publish granularity of ctrl[0] / ctrl[1 + w] (our producer): one
# release a workgroup by its tile count when its last tile (of a window) is
# out, or one release a tile (a drain + L2 writeback each: +9% kernel time at
# ds_16k stored 8, measured 2026-11-10).
PUB = ("wg", "tile")
# Rows per epilogue iteration of a combine WG (appended by FUSED-PERF): the
# loads of every row are issued before one joint RMS barrier, so a WG keeps
# several rows of AG-inbox / residual loads in flight. The fused kernel runs
# the combine at one 4-wave WG per CU, where the one-row loop is latency-bound.
EPI_ROWS = (1, 2, 4)
# The combine's chunked E loop (the SDMA transports) unrolled by this many
# blocks: e_unroll - 1 blocks' k-sum loads in flight, no back-edge copies.
E_UNROLL = (1, 2, 3, 4)
# Our ws 2 producer's wave priority: s_setprio 1 for the down/output waves
# around their MFMA runs ("bmma"), also around their merges ("bmma_merge"),
# or for the whole loop ("b") (appended by CLIMB; see fmoe_mxfp4 PRIOS).
PRIO = ("none", "bmma", "bmma_merge", "b")
# Our ws 2 producer's last round: "split2" runs a round that fills at most
# half the grid as half-tiles (down turns split) on two workgroups each
# (appended by CLIMB; see fmoe_mxfp4 TAILS).
TAIL = ("none", "split2")
# Waves of the fused kernel (fuse=1) that run the combine's E stages: 4 (waves
# 0-3, the rest end after the producer) or 8 (waves 4-7 join every E stage in
# lockstep, then end; needs e_unroll >= 2 and at most 2 row segments)
# (appended by CLIMB).
CMB_WAVES = (4, 8)

_CHOICES = {
    "prod": PROD,
    "p_dtype": P_DTYPE,
    "out": OUT,
    "overlap": OVERLAP,
    "seg_split": SEG_SPLIT,
    "colwin_n": COLWIN_N,
    "colwin_mode": COLWIN_MODE,
    "cmb_ctas": CMB_CTAS,
    "cmb_start": CMB_START,
    "fuse": FUSE,
    "xport": XPORT,
    "issuer": ISSUER,
    "signal": SIGNAL,
    "q_per_peer": Q_PER_PEER,
    "prepost": PREPOST,
    "epi": EPI,
    "epi_out": EPI_OUT,
    "wire": WIRE,
    "pub": PUB,
    "epi_rows": EPI_ROWS,
    "e_unroll": E_UNROLL,
    "prio": PRIO,
    "tail": TAIL,
    "cmb_waves": CMB_WAVES,
}

_ABBR = {
    "prod": "pr",
    "p_dtype": "pd",
    "out": "ou",
    "overlap": "ov",
    "seg_split": "ss",
    "colwin_n": "cw",
    "colwin_mode": "cm",
    "cmb_ctas": "cc",
    "cmb_start": "cs",
    "fuse": "fu",
    "xport": "xp",
    "issuer": "is",
    "signal": "sg",
    "q_per_peer": "qp",
    "prepost": "pp",
    "epi": "ep",
    "epi_out": "eo",
    "wire": "wi",
    "pub": "pb",
    "epi_rows": "er",
    "e_unroll": "eu",
    "prio": "pr",
    "tail": "tl",
    "cmb_waves": "cw",
}


@dataclass(frozen=True)
class TpMoeKnobs:
    """Defaults: the measured-best legal layer config (layer-notes.md)."""

    prod: str = "ours"
    p_dtype: str = "bf16"
    out: str = "stored"
    overlap: str = "rowseg"
    seg_split: str = "u2"
    colwin_n: int = 2048
    colwin_mode: str = "two_phase"
    cmb_ctas: object = "all"
    cmb_start: str = "after_barrier"
    fuse: int = 2
    xport: str = "own_pkt"
    issuer: str = "last_arriver"
    signal: str = "flag_copy"
    q_per_peer: int = 1
    prepost: str = "off"
    epi: str = "inline_seg"
    epi_out: str = "bf16"
    wire: str = "int4"
    pub: str = "wg"
    epi_rows: int = 1
    e_unroll: int = 1
    prio: str = "none"
    tail: str = "none"
    cmb_waves: int = 4

    def __post_init__(self):
        for f in fields(self):
            v = getattr(self, f.name)
            if v not in _CHOICES[f.name]:
                raise ValueError(f"{f.name}={v!r} not in {_CHOICES[f.name]}")

    def validate(self, model_dim: int) -> TpMoeKnobs:
        """Reject illegal combinations. Extend this as paths land; never let an
        illegal combination compile."""
        bad = []
        # Under fuse=2 the combine starts after the producer kernel, so O32 is
        # complete and the combine's row segments apply to it as to P.
        if (
            self.out == "int16_atomic"
            and self.fuse == 1
            and self.overlap not in ("none", "colwin")
        ):
            bad.append(
                "int16 atomics finish O_r only at the end of an expert-major walk"
            )
        if self.prod == "aiter" and self.p_dtype == "fp8_1x32":
            bad.append(
                "aiter's fp8 P rows are unweighted with a padded pitch (scales "
                "inline); the combine reads weighted [T, k, D] fp8 + separate "
                "S8 (needs a row-pitch and deferred-weight path in ksum_issue)"
            )
        if self.prepost != "off":
            bad.append("prepost is not built into the combine")
        if self.out == "int16_atomic" and self.p_dtype != "bf16":
            bad.append("p_dtype applies to stored partials only")
        if self.prod == "aiter" and (self.out != "stored" or self.fuse != 2):
            bad.append(
                "the aiter producer stores bf16/fp8 P and runs as its own launch"
            )
        if self.overlap in ("colwin", "both") and self.prod != "ours":
            bad.append("column windows need our producer")
        if self.prio != "none" and self.prod != "ours":
            bad.append("prio is a knob of our producer")
        if self.tail != "none" and (
            self.prod != "ours" or self.overlap in ("colwin", "both")
        ):
            bad.append("tail split2 is a knob of our producer without colwin")
        if self.cmb_waves == 8 and (
            self.fuse != 1
            or self.cmb_start != "after_barrier"
            or self.e_unroll < 2
            or self.xport not in ("own_pkt", "host_gated")
            or self.overlap in ("colwin", "both")
            or (self.overlap == "rowseg" and self.seg_split not in ("u1", "u2"))
        ):
            bad.append(
                "cmb_waves=8 needs fuse=1, cmb_start=after_barrier, e_unroll >= 2, "
                "an SDMA xport and at most 2 row segments"
            )
        if self.cmb_start in ("idle_a", "idle_wg") and self.fuse != 1:
            bad.append(f"{self.cmb_start} needs the fused single launch")
        # epi=inline_seg works at any D: the combine's row segments are whole
        # rows and whole codec blocks per owner (combine.row_unit).
        if self.xport in ("cu_push", "cu_direct") and (
            self.q_per_peer != 1 or self.prepost != "off"
        ):
            bad.append("queue knobs apply to SDMA transports only")
        if self.signal == "atomic_pkt" and self.xport in (
            "host_gated",
            "cu_push",
            "cu_direct",
        ):
            bad.append("atomic_pkt needs a device-written SDMA queue")
        if self.prepost != "off" and self.xport not in ("own_pkt", "cco_put"):
            bad.append("prepost needs a device-written SDMA queue")
        if self.xport == "cco_put":
            bad.append(
                "cco_put is not built: it needs MORI's cco host runtime and device "
                "bitcode, which are not installed; own_pkt writes the same packets "
                "(xport-notes.md)"
            )
        if self.xport == "host_gated" and self.q_per_peer != 1:
            bad.append(
                "host_gated copies run on ROCr's engines; q_per_peer does not apply"
            )
        if self.pub != "wg" and self.prod != "ours":
            bad.append("pub applies to our producer only")
        bad += self._fused_rules(model_dim)
        if bad:
            raise ValueError(f"illegal knob combination {self}: " + "; ".join(bad))
        return self

    def _fused_rules(self, model_dim: int) -> list:
        """fuse=1 (``tp_sdma/fused.py``, one persistent producer + combine)."""
        bad = []
        if self.fuse != 1:
            return bad
        if self.cmb_ctas != "all":
            bad.append("fuse=1 runs the combine on every producer WG (cmb_ctas=all)")
        if self.xport == "host_gated":
            bad.append("fuse=1 does not arm host_gated copies")
        if self.epi == "none":
            bad.append("fuse=1 returns the epilogue outputs (epi=none is fuse=2)")
        if self.pub != "wg":
            bad.append("fuse=1 needs pub=wg")
        if self.cmb_start != "after_barrier" and self.overlap in ("colwin", "both"):
            bad.append(
                "idle_a pre-encodes row segment 0; with column windows E starts "
                "per window (ctrl[1 + w]) instead"
            )
        if self.overlap in ("colwin", "both"):
            nwin = -(-int(model_dim) // int(self.colwin_n))
            nrs = len(SEG_SPLITS[self.seg_split]) if self.overlap == "both" else 1
            if nwin * nrs > 8:
                bad.append(
                    f"{nwin} windows x {nrs} row segments exceed the combine's 8 segments"
                )
        return bad

    def name_suffix(self) -> str:
        """Kernel-name suffix covering every knob (FlyDSL caches by name)."""
        parts = []
        for k, v in asdict(self).items():
            parts.append(f"{_ABBR[k]}{str(v).replace('_', '')}")
        return "_".join(parts)

    def asdict(self) -> dict:
        return asdict(self)
