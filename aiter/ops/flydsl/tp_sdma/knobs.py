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
CMB_START = ("after_barrier", "idle_a")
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
}


@dataclass(frozen=True)
class TpMoeKnobs:
    prod: str = "ours"
    p_dtype: str = "bf16"
    out: str = "stored"
    overlap: str = "rowseg"
    seg_split: str = "d4"
    colwin_n: int = 2048
    colwin_mode: str = "two_phase"
    cmb_ctas: object = "all"
    cmb_start: str = "after_barrier"
    fuse: int = 2
    xport: str = "cu_push"
    issuer: str = "last_arriver"
    signal: str = "flag_copy"
    q_per_peer: int = 1
    prepost: str = "off"
    epi: str = "separate"
    epi_out: str = "bf16"
    wire: str = "int4"
    pub: str = "wg"

    def __post_init__(self):
        for f in fields(self):
            v = getattr(self, f.name)
            if v not in _CHOICES[f.name]:
                raise ValueError(f"{f.name}={v!r} not in {_CHOICES[f.name]}")

    def validate(self, model_dim: int) -> "TpMoeKnobs":
        """Reject illegal combinations. Extend this as paths land; never let an
        illegal combination compile."""
        bad = []
        if self.out == "int16_atomic" and self.overlap not in ("none", "colwin"):
            bad.append(
                "int16 atomics finish O_r only at the end of an expert-major walk"
            )
        if self.out == "int16_atomic" and self.p_dtype != "bf16":
            bad.append("p_dtype applies to stored partials only")
        if self.prod == "aiter" and (self.out != "stored" or self.fuse != 2):
            bad.append(
                "the aiter producer stores bf16/fp8 P and runs as its own launch"
            )
        if self.overlap in ("colwin", "both") and self.prod != "ours":
            bad.append("column windows need our producer")
        if self.cmb_start == "idle_a" and self.fuse != 1:
            bad.append("idle_a needs the fused single launch")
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
        if bad:
            raise ValueError(f"illegal knob combination {self}: " + "; ".join(bad))
        return self

    def name_suffix(self) -> str:
        """Kernel-name suffix covering every knob (FlyDSL caches by name)."""
        parts = []
        for k, v in asdict(self).items():
            parts.append(f"{_ABBR[k]}{str(v).replace('_', '')}")
        return "_".join(parts)

    def asdict(self) -> dict:
        return asdict(self)
