# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""TP combine of the MXFP4 MoE layer: trace-time helpers and a standalone kernel.

Stages per row segment ``s`` (plan sections 2, 9.4-9.6)::

    E(s)  ksum_encode   stored partials -> fp32 top-k sum -> wire blocks, owner sliced
          RS puts       by the last WG to finish E(s) (``issuer`` knob)
    R(s)  owner_reduce  after the RS flags: sum the TP sources, requant into the
                        own AG inbox slot
          AG puts       by the last WG to finish R(s)
    G(s)  epilogue      after the AG flags: residual add in place, (Gemma)RMSNorm,
                        bf16 or MXFP4 out

Every WG runs ``steps = 0 .. NS+1`` and in step ``j`` does ``E(j)``, ``R(j-1)``,
``G(j-2)``: the RS of segment ``j`` flies under ``E(j+1)`` and the AG under
``E(j+2), R(j+1)``. ``epi=separate`` runs ``G`` once over all rows at the end,
``epi=none`` only waits for the AG (the gathered packed X stays in the inbox).

Layout. ``X = sum_k P`` is flat ``[Tp * D]`` with ``Tp`` padded to ``row_unit``
rows, the smallest row count whose blocks split evenly across ranks. Segment
``s`` holds rows ``[r0, r1)``, blocks ``[blk0, blk0 + nb)``, ``nbo = nb / W``
blocks per owner. Byte offsets: ``off = blk0 * BB``, ``own = nbo * BB``.

- ``send`` (local): natural block order, block ``b`` at ``b * BB``.
- RS inbox (IPC, parity ``epoch & 1``): source ``q``'s slice for owner ``me`` at
  ``off + q * own``.
- AG inbox (IPC, same parity): natural order, owner ``p``'s reduced slice at
  ``off + p * own``.
- flags (IPC, start of the buffer): ``((phase * 8 + s) * 8 + src) * 8``, epoch
  valued 64-bit words (cu kinds store the low half).

ctrl (int32, zeroed per call by the host): ``[16 + s]`` WGs done with ``E(s)``,
``[24 + s]`` with ``R(s)``, ``[32]`` WGs done with the whole combine, ``[40 + s]``
the chunk tickets of ``E(s)`` (``e_chunk > 0``).

All stage helpers take a setup namespace ``cx`` (``combine_setup``), which
holds the explicit pointers, ids and the trace-time configuration, so a
producer kernel (``fuse=1``) can call them from its own body.
"""

import math
from dataclasses import dataclass
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, Int64, ReductionOp, Stream, T, as_ir_value

from ..quant_utils import emit_mx_e8m0_scale
from . import codec
from . import xport as xp

THREADS = 256
WAVE = 64
WAVES = THREADS // WAVE
BLOCK = codec.BLOCK_ELEMS
VEC = codec.VEC
MAX_TP = 8
MAX_SEGS = 8
FLAG_BYTES = 4096
CTRL_WORDS = 64
CTRL_PROD_DONE = 0
CTRL_PROD_TARGET = 8
CTRL_ENC = 16
CTRL_RED = 24
CTRL_DONE = 32
# Chunk tickets of E(s) (e_chunk > 0).
CTRL_CLAIM_E = 40
PH_RS = 0
PH_AG = 1
ERR_RS = 1
ERR_AG = 2
ERR_CTR = 4
SRCS = ("P", "P+O", "P8", "O32")
SEG_SPLITS = {
    "u1": (1,),
    "u2": (1, 1),
    "u4": (1, 1, 1, 1),
    "d3": (3, 2, 1),
    "d4": (4, 3, 2, 1),
    "d5": (5, 4, 3, 2, 1),
    "d6": (6, 5, 4, 3, 2, 1),
}
MXFP4_GROUP = 32
# Owned blocks reduced per loop iteration (owner_reduce).
RED_BATCH = 4
# Most rows per epilogue iteration (CombineCfg.epi_rows); sizes the LDS partials.
EPI_ROWS_MAX = 4
E_UNROLLS = (1, 2, 3, 4)


def row_unit(model_dim: int, world: int) -> int:
    """Smallest row count whose ``rows * D`` splits into whole blocks per owner."""
    return BLOCK * world // math.gcd(int(model_dim), BLOCK * world)


def mxfp4_scale_shape(rows: int, hidden: int) -> tuple[int, int]:
    """Shuffled e8m0 scale buffer of ``per_1x32_f4_quant_hip(shuffle=True)``."""
    return (int(rows) + 255) // 256 * 256, (int(hidden) // MXFP4_GROUP + 7) // 8 * 8


@dataclass(frozen=True)
class CombineCfg:
    """Trace-time configuration of the combine (all ``Constexpr``)."""

    world: int
    model_dim: int
    src: str = "P"  # P[T,k,D] bf16 | P+O hybrid | P8 fp8 1x32 | O32 int16 pairs
    slots: int = 8  # k (P, P8), m (P+O); 1 for k = 1 O
    wire: str = "int4"
    seg_split: str = "d4"
    cmb_ctas: object = "all"
    xport: str = "cu_direct"
    issuer: str = "last_arriver"
    epi: str = "separate"
    epi_out: str = "bf16"
    gemma: bool = False
    eps: float = 1e-6
    # The MXFP4 path writes only x_q / x_s unless this is set.
    mx_keep_bf16: bool = False
    budget: int = xp.DEFAULT_BUDGET
    # Debug: every WG's thread 0 stores s_memrealtime stamps (see TRACE_SLOTS).
    trace: bool = False
    sdma_kw: tuple = ()
    # E(s) work distribution: 0 = static grid stride; n > 0 = chunks of n
    # consecutive blocks claimed with an atomic ticket (balances slow WGs).
    # None: 4 for the SDMA kinds (TP8 ds_16k u2: 866 vs 904 us), 0 for the CU
    # kinds (cu_direct u2 at TP4: 1315 static vs 1538 us chunked).
    e_chunk: int | None = None
    # fuse=1 hooks (defaults keep the standalone kernel unchanged):
    # ``windows``: column-window widths (overlap colwin/both). Each window is a
    # flat row-major [Tp, cw] block space; virtual segment s = window
    # s // nrs, row segment s % nrs, windows in order (see seg_geom).
    windows: tuple = ()
    # Wait for the producer of the same launch: "all" (ctrl[0] once, before
    # E(0)) or "window" (ctrl[1 + w] before the E of window w).
    prod_wait: str = "none"
    # idle_a: E(0) skips blocks whose done word holds the call epoch.
    pre_done: bool = False
    # Rows per epilogue iteration: every row's loads before one joint barrier.
    epi_rows: int = 1
    # Chunked E loop unrolled by this many blocks, each with its own register
    # set: e_unroll - 1 blocks' loads in flight ahead of the one encoded, and
    # no loop-carried copies (see _encode_dynamic_unrolled). 1: the plain loop.
    e_unroll: int = 1
    # 4-wave groups of a WG that run E (fused kernel, cmb_waves=8: 2). Group
    # h encodes the h-th block of every WG-uniform step, so both pass the same
    # barriers; group 1 (waves 4-7) leaves after the last E (run_encode_only).
    halves: int = 1

    def __post_init__(self):
        if self.world not in (2, 4, 8):
            raise ValueError(f"world must be 2, 4 or 8, got {self.world}")
        if self.model_dim % 256:
            raise ValueError(
                f"model_dim must be a multiple of 256, got {self.model_dim}"
            )
        if self.model_dim > 16384:
            raise ValueError("model_dim above 16384 is not supported")
        if self.src not in SRCS:
            raise ValueError(f"src must be one of {SRCS}, got {self.src!r}")
        if self.src == "O32":
            object.__setattr__(self, "slots", 0)
        elif self.slots < (0 if self.src == "P+O" else 1):
            raise ValueError(f"slots={self.slots} invalid for src={self.src}")
        if self.wire not in codec.WIRES:
            raise ValueError(f"wire must be one of {codec.WIRES}")
        if self.seg_split not in SEG_SPLITS:
            raise ValueError(f"seg_split must be one of {tuple(SEG_SPLITS)}")
        if self.xport not in xp.KINDS:
            raise ValueError(f"xport must be one of {xp.KINDS}")
        if self.issuer not in ("last_arriver", "one_wave"):
            raise ValueError(f"issuer {self.issuer!r}")
        if self.epi not in ("inline_seg", "separate", "none"):
            raise ValueError(f"epi {self.epi!r}")
        if self.epi_out not in ("bf16", "mxfp4"):
            raise ValueError(f"epi_out {self.epi_out!r}")
        if not (self.cmb_ctas == "all" or int(self.cmb_ctas) >= 1):
            raise ValueError(f"cmb_ctas {self.cmb_ctas!r}")
        if self.e_chunk is None:
            object.__setattr__(self, "e_chunk", 4 if self.xport in xp.SDMA_KINDS else 0)
        if int(self.e_chunk) < 0:
            raise ValueError(f"e_chunk must be >= 0, got {self.e_chunk}")
        if self.windows:
            if sum(self.windows) != self.model_dim or any(
                w % 256 or w > self.windows[0] for w in self.windows
            ):
                raise ValueError(f"windows {self.windows} do not tile {self.model_dim}")
            if self.xport == "host_gated" or self.epi == "none":
                raise ValueError(
                    "column windows need a device transport and an epilogue"
                )
            if self.pre_done:
                raise ValueError("pre_done covers row segment 0 without windows")
        if self.pre_done and not 0 <= int(self.e_chunk or 0) <= 6:
            raise ValueError("pre_done packs a chunk's done mask in 6 bits")
        if self.epi_rows not in (1, 2, 4) or self.epi_rows > EPI_ROWS_MAX:
            raise ValueError(f"epi_rows must be 1, 2 or 4, got {self.epi_rows}")
        if self.e_unroll not in E_UNROLLS:
            raise ValueError(f"e_unroll must be in {E_UNROLLS}, got {self.e_unroll}")
        if self.halves not in (1, 2):
            raise ValueError(f"halves must be 1 or 2, got {self.halves}")
        if self.halves == 2 and (
            not self.e_chunk
            or self.e_unroll < 2
            or self.pre_done
            or self.windows
            or self.nseg > 2
        ):
            raise ValueError(
                "halves=2 needs chunked E with e_unroll >= 2, no pre_done, no "
                "column windows and at most 2 segments (E stages back to back)"
            )
        if self.nseg > MAX_SEGS:
            raise ValueError(f"{self.nseg} segments exceed {MAX_SEGS}")
        if self.prod_wait not in ("none", "all", "window"):
            raise ValueError(f"prod_wait {self.prod_wait!r}")
        if (self.prod_wait == "window") != bool(self.windows):
            raise ValueError("prod_wait=window goes with column windows")
        if self.xport == "host_gated" and 2 * self.nseg > xp.HOST_GATED_GATES:
            raise ValueError(
                f"xport=host_gated has {xp.HOST_GATED_GATES} gates per peer: "
                f"seg_split={self.seg_split} needs {2 * self.nseg}"
            )

    @classmethod
    def from_knobs(cls, knobs, *, world, model_dim, topk, stored=None, **kw):
        """Map ``TpMoeKnobs`` (plus the shape) to a combine configuration."""
        if knobs.out == "int16_atomic":
            src, slots = "O32", 0
        elif knobs.p_dtype == "fp8_1x32":
            src, slots = "P8", int(topk)
        elif stored is not None and int(stored) < int(topk):
            src, slots = "P+O", int(stored)
        else:
            src, slots = "P", int(topk)
        if knobs.prepost != "off":
            raise ValueError("prepost is not built into the combine")
        if knobs.xport == "own_pkt":
            # The combine releases the sources at system scope before the put.
            kw.setdefault(
                "sdma_kw",
                (
                    ("signal", knobs.signal),
                    ("q_per_peer", int(knobs.q_per_peer)),
                    ("wb", False),
                ),
            )
        kw.setdefault("epi_rows", int(getattr(knobs, "epi_rows", 1)))
        kw.setdefault("e_unroll", int(getattr(knobs, "e_unroll", 1)))
        return cls(
            world=int(world),
            model_dim=int(model_dim),
            src=src,
            slots=slots,
            wire=knobs.wire,
            seg_split=knobs.seg_split,
            cmb_ctas=knobs.cmb_ctas,
            xport=knobs.xport,
            issuer=knobs.issuer,
            epi=knobs.epi,
            epi_out=knobs.epi_out,
            **kw,
        )

    @property
    def nrs(self) -> int:
        """Row segments (per column window)."""
        return len(SEG_SPLITS[self.seg_split])

    @property
    def nwin(self) -> int:
        return max(1, len(self.windows))

    @property
    def nseg(self) -> int:
        """Virtual segments: row segments x column windows."""
        return self.nrs * self.nwin

    @property
    def block_bytes(self) -> int:
        return codec.block_bytes(self.wire)

    @property
    def row_unit(self) -> int:
        ru = row_unit(self.model_dim, self.world)
        for w in self.windows:
            ru = math.lcm(ru, row_unit(w, self.world))
        return ru

    def name(self) -> str:
        """Kernel-name suffix covering every field (FlyDSL caches by name)."""
        src = {"P": "p", "P+O": "po", "P8": "p8", "O32": "o32"}[self.src]
        eps = f"{self.eps:.0e}".replace("-", "m").replace("+", "")
        kw = "".join(f"{k}{v}" for k, v in self.sdma_kw)
        return (
            f"w{self.world}_d{self.model_dim}_{src}{self.slots}_wi{self.wire}"
            f"_ss{self.seg_split}_cc{self.cmb_ctas}_xp{self.xport.replace('_', '')}"
            f"_is{self.issuer.replace('_', '')}_ep{self.epi.replace('_', '')}"
            f"_eo{self.epi_out}{'k' if self.mx_keep_bf16 else ''}"
            f"{'_gemma' if self.gemma else ''}_eps{eps}_b{self.budget}{kw}"
            f"_ec{self.e_chunk}{'_trace' if self.trace else ''}"
            + (f"_win{'x'.join(map(str, self.windows))}" if self.windows else "")
            + (f"_pw{self.prod_wait}" if self.prod_wait != "none" else "")
            + ("_pdone" if self.pre_done else "")
            + (f"_er{self.epi_rows}" if self.epi_rows != 1 else "")
            + (f"_eu{self.e_unroll}" if self.e_unroll != 1 else "")
            + (f"_h{self.halves}" if self.halves != 1 else "")
        )


# --------------------------------------------------------------------------
# small device helpers


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _attr(v):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), int(v))


def _ld(rs, voff, soff, ty, aux=0):
    return rocdl.raw_ptr_buffer_load(
        ty, rs, _raw(fx.Int32(voff)), _raw(fx.Int32(soff)), aux=aux
    )


def _st(val, rs, voff, soff, aux=0):
    rocdl.raw_ptr_buffer_store(
        _raw(val), rs, _raw(fx.Int32(voff)), _raw(fx.Int32(soff)), aux=_attr(aux)
    )


def _ld_i64(rs, idx):
    return fx.Int64(_ld(rs, fx.Int32(idx) * fx.Int32(8), fx.Int32(0), T.i64))


def _pick(vals, idx):
    """``vals[idx]`` for a dynamic ``idx`` over a short Python list."""
    out = vals[0]
    for i in range_constexpr(1, len(vals)):
        out = (fx.Int32(idx) == fx.Int32(i)).select(vals[i], out)
    return out


def _bf16x8_f32(v4i32):
    return fx.Vector(v4i32).bitcast(fx.BFloat16).to(fx.Float32)


def _clamp_records(n):
    n = fx.Int64(n)
    n = (n < fx.Int64(0)).select(fx.Int64(0), n)
    return (n > fx.Int64(0xFFFFFFFF)).select(fx.Int64(0xFFFFFFFF), n)


@fx.struct
class CombineLds:
    red: fx.Array[fx.Float32, 2 * WAVES * EPI_ROWS_MAX, 16]
    flag: fx.Array[fx.Int32, 4, 16]
    # Double-buffered INT4 block image for the 16 B flush (codec.stage_int4).
    stage: fx.Array[fx.Int32, 2 * codec.BLOCK_I32, 16]


# --------------------------------------------------------------------------
# setup


def combine_setup(
    cfg: CombineCfg,
    *,
    tid,
    cid,
    ncmb,
    rank,
    rows,
    inbox_bytes,
    lds,
    peer_tab,
    send_ptr,
    ctrl_ptr,
    err_ptr,
    epoch_ptr,
    xh=0,
    p_ptr=0,
    o_ptr=0,
    s8_ptr=0,
    sc_ptr=0,
    res_ptr=0,
    res_out_ptr=0,
    w_ptr=0,
    out_ptr=0,
    xq_ptr=0,
    xs_ptr=0,
    trace_ptr=0,
    done_ptr=0,
    bar=None,
):
    """Build the namespace every stage helper takes.

    ``tid``: thread id in the WG (256 threads). ``cid``/``ncmb``: this WG's index
    among the combine WGs and their count. ``rank``: TP rank. ``rows``: T.
    ``inbox_bytes``: bytes of one inbox parity (from the context). ``lds``: a
    ``CombineLds`` view. Pointers are i64 device addresses (0 if unused).
    Reads the call epoch; every WG must call this before ``finish``.
    ``bar``: the WG join every stage helper uses (default ``gpu.barrier``);
    a kernel running the stages on a subset of its waves passes a barrier of
    those waves only.
    """
    W = cfg.world
    cx = SimpleNamespace(cfg=cfg)
    cx.bar = gpu.barrier if bar is None else bar
    # Cache-policy bits of the E stage's partial loads (ksum_issue).
    cx.p_aux = 0
    # ``tid_full``: thread in the WG; ``tid`` / ``wave``: thread / wave in
    # this 4-wave group (``half``), which blocks are indexed by; ``lead``: the
    # one thread of the WG that claims, publishes and waits.
    cx.tid_full = fx.Int32(tid)
    if cfg.halves > 1:
        cx.half = cx.tid_full >> fx.Int32(8)
        cx.tid = cx.tid_full & fx.Int32(THREADS - 1)
    else:
        cx.half = fx.Int32(0)
        cx.tid = cx.tid_full
    cx.lead = cx.tid_full == fx.Int32(0)
    cx.lane = cx.tid & fx.Int32(WAVE - 1)
    cx.wave = cx.tid >> fx.Int32(6)
    cx.gwave = cx.tid_full >> fx.Int32(6)
    cx.cid = fx.Int32(cid)
    cx.ncmb = fx.Int32(ncmb)
    cx.rank = xp.uni(rank)
    cx.rows = xp.uni(rows)
    ru = cfg.row_unit
    cx.units = (cx.rows + fx.Int32(ru - 1)) // fx.Int32(ru)
    cx.ib = xp.uni(inbox_bytes)
    cx.red_ptr = lds.red.ptr
    cx.flag_ptr = lds.flag.ptr
    cx.stage_ptr = lds.stage.ptr + cx.half * fx.Int32(2 * codec.BLOCK_I32)
    cx.ctrl = fx.Int64(ctrl_ptr)
    cx.err = fx.Int64(err_ptr)
    cx.xh = fx.Int64(xh)
    epoch = xp.uni(fx.Int32(xp.ld_agent(epoch_ptr))) + fx.Int32(1)
    cx.epoch = (epoch == fx.Int32(0)).select(fx.Int32(1), epoch)
    cx.epoch_ptr = fx.Int64(epoch_ptr)
    par = cx.epoch & fx.Int32(1)
    cx.rs_off = fx.Int32(FLAG_BYTES) + par * cx.ib
    cx.ag_off = fx.Int32(FLAG_BYTES) + (par + fx.Int32(2)) * cx.ib
    tab = xp.rsrc(peer_tab, W * 8)
    cx.peer = [xp.uni64(_ld_i64(tab, i)) for i in range(W)]
    cx.me = xp.uni64(_pick(cx.peer, cx.rank))
    ipc_bytes = fx.Int64(FLAG_BYTES) + fx.Int64(4) * fx.Int64(cx.ib)
    cx.me_rs = xp.rsrc(cx.me, ipc_bytes)
    cx.ipc_bytes = ipc_bytes
    cx.send = fx.Int64(send_ptr)
    cx.p_ptr, cx.o_ptr, cx.s8_ptr, cx.sc_ptr = (
        fx.Int64(p_ptr),
        fx.Int64(o_ptr),
        fx.Int64(s8_ptr),
        fx.Int64(sc_ptr),
    )
    cx.res_ptr, cx.res_out_ptr, cx.w_ptr = (
        fx.Int64(res_ptr),
        fx.Int64(res_out_ptr),
        fx.Int64(w_ptr),
    )
    cx.out_ptr, cx.xq_ptr, cx.xs_ptr = (
        fx.Int64(out_ptr),
        fx.Int64(xq_ptr),
        fx.Int64(xs_ptr),
    )
    cx.trace_ptr = fx.Int64(trace_ptr)
    cx.done_ptr = fx.Int64(done_ptr)
    return cx


def ctrl_addr(cx, idx):
    return cx.ctrl + fx.Int64(fx.Int32(idx)) * fx.Int64(4)


def flag_off(phase, s, src):
    # 8 B per flag: the SDMA signals write 64-bit words (waiters read the low half).
    return (
        (fx.Int32(phase) * fx.Int32(MAX_SEGS) + fx.Int32(s)) * fx.Int32(MAX_TP)
        + fx.Int32(src)
    ) * fx.Int32(8)


# --------------------------------------------------------------------------
# segment schedule


def seg_schedule(cx, s):
    """Rows ``[r0, r1)`` of segment ``s`` (dynamic), whole ``row_unit`` multiples.

    Weights from ``SEG_SPLITS[seg_split]`` (decreasing for ``d*``); the padded
    row count ``units * row_unit`` is split proportionally, the last segment
    takes the rounding remainder.
    """
    cfg = cx.cfg
    w = SEG_SPLITS[cfg.seg_split]
    cum = [0]
    for x in w:
        cum.append(cum[-1] + x)
    total = cum[-1]
    s = fx.Int32(s)
    if cfg.windows:
        s = s - s // fx.Int32(cfg.nrs) * fx.Int32(cfg.nrs)
    c0 = _pick([fx.Int32(c) for c in cum[:-1]], s)
    c1 = _pick([fx.Int32(c) for c in cum[1:]], s)
    ru = fx.Int32(cfg.row_unit)
    r0 = (cx.units * c0) // fx.Int32(total) * ru
    r1 = (cx.units * c1) // fx.Int32(total) * ru
    return r0, r1


def host_seg_geom(cfg: CombineCfg, rows: int):
    """Host mirror of ``seg_geom``: ``(off, own)`` bytes of every segment."""
    if cfg.windows:
        raise ValueError("host_seg_geom has no column windows (host_gated only)")
    w = SEG_SPLITS[cfg.seg_split]
    total = sum(w)
    ru = cfg.row_unit
    units = -(-int(rows) // ru)
    out, c = [], 0
    for x in w:
        r0 = units * c // total * ru
        r1 = units * (c + x) // total * ru
        c += x
        blk0 = r0 * cfg.model_dim // BLOCK
        nbo = (r1 - r0) * cfg.model_dim // BLOCK // cfg.world
        out.append((blk0 * cfg.block_bytes, nbo * cfg.block_bytes))
    return out


def host_flag_off(phase: int, s: int, src: int) -> int:
    return ((phase * MAX_SEGS + s) * MAX_TP + src) * 8


def win_geom(cx, w):
    """Column window ``w`` (dynamic): first column, width, first flat block."""
    cfg = cx.cfg
    c0s = [sum(cfg.windows[:i]) for i in range(cfg.nwin)]
    c0 = _pick([fx.Int32(c) for c in c0s], w)
    cw = _pick([fx.Int32(c) for c in cfg.windows], w)
    tp_rows = cx.units * fx.Int32(cfg.row_unit)
    wblk0 = tp_rows * (c0 // fx.Int32(256)) // fx.Int32(BLOCK // 256)
    return c0, cw, wblk0


def seg_geom(cx, s):
    """Segment ``s``: rows, flat blocks ``[blk0, blk0 + nb)``, owner bytes.
    With column windows the blocks of window ``w`` follow every block of the
    windows before it, each window row-major over ``[Tp, cw]``."""
    cfg = cx.cfg
    r0, r1 = seg_schedule(cx, s)
    s = fx.Int32(s)
    if cfg.windows:
        w = s // fx.Int32(cfg.nrs)
        c0, cw, wblk0 = win_geom(cx, w)
        blk0 = wblk0 + r0 * (cw // fx.Int32(256)) // fx.Int32(BLOCK // 256)
        nb = (r1 - r0) * (cw // fx.Int32(256)) // fx.Int32(BLOCK // 256)
    else:
        w, c0, cw, wblk0 = fx.Int32(0), fx.Int32(0), fx.Int32(cfg.model_dim), 0
        blk0 = r0 * fx.Int32(cfg.model_dim // 64) // fx.Int32(BLOCK // 64)
        nb = (r1 - r0) * fx.Int32(cfg.model_dim // 64) // fx.Int32(BLOCK // 64)
    nbo = nb // fx.Int32(cfg.world)
    BB = fx.Int32(cfg.block_bytes)
    return SimpleNamespace(
        s=s,
        r0=r0,
        r1=r1,
        blk0=blk0,
        nb=nb,
        nbo=nbo,
        off=blk0 * BB,
        own=nbo * BB,
        w=w,
        c0=c0,
        cw=cw,
        wblk0=wblk0,
    )


# --------------------------------------------------------------------------
# ctrl counters


@flyc.jit
def wg_publish(cx, idx):
    """Drain, join the WG, release-add 1 to ``ctrl[idx]`` (agent scope).

    Returns 1 in every thread of the WG that completed the count (the last
    arriver, which then holds an acquire of every other WG's stores), else 0.
    """
    # The SDMA sources (send, the own AG inbox) are uncached, so a drained
    # store is in memory: no L2 write-back (buffer_wbl2) is needed before an
    # engine reads them. A wbl2 per wave costs ~2x the E-stage time.
    rocdl.s_waitcnt(vmcnt=0)
    cx.bar()
    if cx.lead:
        old = fx.Int32(
            fx.atomic_add(
                xp.gptr(ctrl_addr(cx, idx)),
                fx.Int32(1),
                syncscope="agent",
                ordering=xp.ACQ_REL,
            )
        )
        last = (old == cx.ncmb - fx.Int32(1)).select(fx.Int32(1), fx.Int32(0))
        fx.ptr_store(last, cx.flag_ptr)
    cx.bar()
    is_last = fx.Int32(fx.ptr_load(cx.flag_ptr))
    xp.fence_acq_agent()
    return is_last


@flyc.jit
def wait_inputs(cx, ctr_idx, phase, s, err_code):
    """Wait until every combine WG of this rank finished ``ctr_idx`` and every
    peer's ``phase`` flag of segment ``s`` carries this call's epoch."""
    W = cx.cfg.world
    if cx.lead:
        xp.wait_counter(ctrl_addr(cx, ctr_idx), cx.ncmb, cx.cfg.budget, cx.err, ERR_CTR)
    if (cx.tid_full < fx.Int32(W)) & (cx.tid_full != cx.rank):
        xp.wait_flag(
            cx.me + fx.Int64(flag_off(phase, s, cx.tid_full)),
            cx.epoch,
            cx.cfg.budget,
            cx.err,
            err_code,
        )
    cx.bar()
    xp.fence_acq_sys()


@flyc.jit
def wait_producer(cx, word=CTRL_PROD_DONE):
    """``fuse=1``: wait until the producer of this rank published every tile
    (``ctrl[word] >= ctrl[8] > 0``, plan 9.4; ``word`` 1 + w for column
    window w), then acquire its stores. Not used by the standalone kernel,
    whose launch is stream-ordered after the producer."""
    if cx.lead:
        tgt = xp.ld_agent(ctrl_addr(cx, CTRL_PROD_TARGET))
        t0 = xp.now()
        while (tgt == fx.Int32(0)) & ((xp.now() - t0) < fx.Int64(cx.cfg.budget)):
            rocdl.s_sleep(1)
            tgt = xp.ld_agent(ctrl_addr(cx, CTRL_PROD_TARGET))
        xp.wait_counter(ctrl_addr(cx, word), tgt, cx.cfg.budget, cx.err, ERR_CTR)
    cx.bar()
    xp.fence_acq_agent()


# --------------------------------------------------------------------------
# E: top-k sum + encode


def _p_row_base(cx, ptr, r0b, row_bytes, live=None):
    base = ptr + fx.Int64(r0b) * fx.Int64(row_bytes)
    recs = _clamp_records(fx.Int64(cx.rows - r0b) * fx.Int64(row_bytes))
    if live is not None:
        recs = live.select(recs, fx.Int64(0))
    return xp.rsrc(base, recs)


def _issue_bf16_slots(cx, ptr, nslot, r0b, voff, live):
    D = cx.cfg.model_dim
    rs = _p_row_base(cx, ptr, r0b, nslot * D * 2, live)
    v4 = T.vec(4, T.i32)
    return [fx.Vector(_ld(rs, voff, fx.Int32(j * D * 2), v4)) for j in range(nslot)]


def _fp8x8_f32(words):
    vals = []
    for w in range_constexpr(2):
        for sel in (False, True):
            pk = fx.Vector(rocdl.cvt_pk_f32_fp8(T.f32x2, _raw(fx.Int32(words[w])), sel))
            vals.extend([pk[0], pk[1]])
    return fx.Vector.from_elements(vals, fx.Float32)


def ksum_issue(cx, b, live=None, g=None):
    """Issue the loads of this thread's 8 elements of flat block ``b``.

    Returns the raw loaded values (a list), consumed by ``ksum_finish``. Split
    from the math so a loop can issue block ``b + n`` before it stores block
    ``b``: stores share ``vmcnt`` with loads, and a remote store's round trip
    would otherwise stall every iteration. Rows at or past ``rows`` (and blocks
    past the tensor) read as zero through the descriptor bounds; so does the
    whole block when the uniform ``live`` is false (no memory traffic).
    """
    cfg = cx.cfg
    D = cfg.model_dim
    k = cfg.slots
    if cfg.windows:
        # Window-local flat index; ``g`` (seg_geom) names the window.
        e0 = (fx.Int32(b) - g.wblk0) * fx.Int32(BLOCK)
        r0b = e0 // g.cw
        e = e0 + cx.tid * fx.Int32(VEC)
        r = e // g.cw
        c = g.c0 + e - r * g.cw
    else:
        e0 = fx.Int32(b) * fx.Int32(BLOCK)
        r0b = e0 // fx.Int32(D)
        e = e0 + cx.tid * fx.Int32(VEC)
        r = e // fx.Int32(D)
        c = e - r * fx.Int32(D)
    dr = r - r0b
    if cfg.src in ("P", "P+O"):
        raws = []
        if k > 0:
            raws += _issue_bf16_slots(
                cx, cx.p_ptr, k, r0b, (dr * fx.Int32(k * D) + c) * fx.Int32(2), live
            )
        if cfg.src == "P+O":
            raws += _issue_bf16_slots(
                cx, cx.o_ptr, 1, r0b, (dr * fx.Int32(D) + c) * fx.Int32(2), live
            )
        return raws
    if cfg.src == "P8":
        prs = _p_row_base(cx, cx.p_ptr, r0b, k * D, live)
        srs = _p_row_base(cx, cx.s8_ptr, r0b, k * (D // 32), live)
        v2 = T.vec(2, T.i32)
        pvo = dr * fx.Int32(k * D) + c
        svo = dr * fx.Int32(k * (D // 32)) + (c >> fx.Int32(5))
        pa = cx.p_aux
        raws = [fx.Vector(_ld(prs, pvo, fx.Int32(j * D), v2, aux=pa)) for j in range(k)]
        sbs = [
            fx.Int32(
                arith.extui(T.i32, _ld(srs, svo, fx.Int32(j * (D // 32)), T.i8, aux=pa))
            )
            for j in range(k)
        ]
        return raws + sbs
    # O32: packed signed int16 pairs with fp32 column scales.
    ors = _p_row_base(cx, cx.o_ptr, r0b, D * 2, live)
    u = fx.Vector(
        _ld(ors, (dr * fx.Int32(D) + c) * fx.Int32(2), fx.Int32(0), T.vec(4, T.i32))
    )
    scr = xp.rsrc(cx.sc_ptr, D * 4)
    s_lo = fx.Vector(_ld(scr, c * fx.Int32(4), fx.Int32(0), T.vec(4, T.f32)))
    s_hi = fx.Vector(
        _ld(scr, c * fx.Int32(4) + fx.Int32(16), fx.Int32(0), T.vec(4, T.f32))
    )
    return [u, s_lo, s_hi]


def ksum_finish(cfg, raws):
    """fp32 top-k sum (slot order) of the values ``ksum_issue`` loaded."""
    k = cfg.slots
    if cfg.src in ("P", "P+O"):
        acc = _bf16x8_f32(raws[0])
        for j in range_constexpr(1, len(raws)):
            acc = acc + _bf16x8_f32(raws[j])
        return acc
    if cfg.src == "P8":
        acc = None
        for j in range_constexpr(k):
            words = raws[j]
            sc = (raws[k + j] << fx.Int32(23)).bitcast(fx.Float32)
            v = _fp8x8_f32([words[0], words[1]]) * fx.full(VEC, sc, fx.Float32)
            acc = v if acc is None else acc + v
        return acc
    u, s_lo, s_hi = raws
    vals = []
    for j in range_constexpr(4):
        w = u[j]
        lo = (w << fx.Int32(16)) >> fx.Int32(16)
        hi = (w - lo) >> fx.Int32(16)
        vals.extend([lo.to(fx.Float32), hi.to(fx.Float32)])
    sc = fx.Vector(s_lo.shuffle(s_hi, list(range(8))))
    return fx.Vector.from_elements(vals, fx.Float32) * sc


def ksum_load(cx, b):
    """fp32 top-k sum of this thread's 8 elements of flat block ``b``."""
    return ksum_finish(cx.cfg, ksum_issue(cx, b))


def _peer_inbox(cx, p):
    """Uniform i64 IPC base of rank ``p`` (dynamic)."""
    return xp.uni64(_pick(cx.peer, p))


@flyc.jit
def emit_block(cx, pkt, dsts, buf, valid=None):
    """Write one encoded block to every ``(rs, soff, aux)`` of ``dsts``.

    INT4 goes through the LDS image (``buf`` 0/1 alternates between
    consecutive blocks of a loop) and 16 B stores; bf16 is already 16 B a lane.
    A false uniform ``valid`` drops the stores (no branch, see codec.DROP_OFF).
    """
    cfg = cx.cfg
    if cfg.wire == "int4":
        sp = cx.stage_ptr + fx.Int32(buf) * fx.Int32(codec.BLOCK_I32)
        codec.stage_int4(pkt, sp, cx.tid)
        cx.bar()
        codec.flush_int4(sp, dsts, cx.tid, valid)
    else:
        for rs, soff, aux in dsts:
            codec.store_bf16(pkt, rs, soff, cx.tid, aux, valid)


@flyc.jit
def ksum_encode(cx, g, b, raws=None, buf=0, valid=None):
    """Encode flat block ``b`` of segment ``g`` into its owner-sliced destination.

    Destination: this rank's own slice -> own RS inbox slot; another owner's
    slice -> ``send`` (SDMA / cu_push), or the owner's RS inbox (cu_direct).
    ``raws``: the block's ``ksum_issue`` loads if already issued. A false
    uniform ``valid`` drops the stores.
    """
    cfg = cx.cfg
    if const_expr(raws is None):
        raws = ksum_issue(cx, b, None, g)
    v = ksum_finish(cfg, raws)
    pkt = codec.encode(cfg.wire, v)
    emit_block(cx, pkt, block_dsts(cx, g, b), buf, valid)


def block_dsts(cx, g, b):
    """``[(rsrc, soff, aux)]`` of encoded block ``b`` of segment ``g``: the own
    RS inbox slot (own slice), else ``send`` (SDMA / cu_push) or the owner's
    RS inbox (cu_direct)."""
    cfg = cx.cfg
    BB = cfg.block_bytes
    rel = fx.Int32(b) - g.blk0
    nbo = (g.nbo == fx.Int32(0)).select(fx.Int32(1), g.nbo)
    p = rel // nbo
    i = rel - p * nbo
    slot = cx.rs_off + g.off + cx.rank * g.own + i * fx.Int32(BB)
    if xp.direct_store(cfg.xport):
        base = _peer_inbox(cx, p)
        return [(xp.rsrc(base, cx.ipc_bytes), slot, codec.AUX_NT)]
    own = p == cx.rank
    base = own.select(cx.me, cx.send)
    recs = own.select(cx.ipc_bytes, fx.Int64(cx.ib))
    soff = own.select(slot, fx.Int32(b) * fx.Int32(BB))
    return [(xp.rsrc(base, recs), soff, 0)]


@flyc.jit
def _claim_issue(cx, ctr_idx):
    """Thread 0 takes the next chunk ticket of ``ctrl[ctr_idx]`` (others get 0)."""
    v = fx.Int32(0)
    if cx.lead:
        v = fx.Int32(
            fx.atomic_add(
                xp.gptr(ctrl_addr(cx, ctr_idx)),
                fx.Int32(1),
                syncscope="agent",
                ordering=xp.MONO,
            )
        )
    return v


@flyc.jit
def _bcast(cx, v, slot):
    """Thread 0's ``v`` to the whole WG through LDS word ``1 + slot`` (slot 0/1)."""
    p = cx.flag_ptr + fx.Int32(1) + fx.Int32(slot)
    if cx.lead:
        fx.ptr_store(fx.Int32(v), p)
    cx.bar()
    return fx.Int32(fx.ptr_load(p))


def _not_pre_done(cx, g, b):
    """Uniform: block ``b`` was not pre-encoded this call (idle_a: only
    segment 0, which starts at block 0, has done words)."""
    rs = xp.rsrc(cx.done_ptr, fx.Int64(g.nb) * fx.Int64(4))
    v = xp.uni(_ld(rs, fx.Int32(b) * fx.Int32(4), fx.Int32(0), T.i32))
    return (g.s != fx.Int32(0)) | (v != cx.epoch)


def _todo(cx, g, b, b1):
    """Block ``b`` exists and still needs E (loads are dropped otherwise).
    pre_done on the static path only (the dynamic path prefetches masks)."""
    live = fx.Int32(b) < b1
    if cx.cfg.pre_done and cx.cfg.e_chunk == 0:
        live = live & _not_pre_done(cx, g, b)
    return live


def _todo_st(cx, g, b):
    """``valid`` of ksum_encode: None (always) unless pre_done (static)."""
    if cx.cfg.pre_done and cx.cfg.e_chunk == 0:
        return _not_pre_done(cx, g, b)
    return None


def _done_words(cx, g, c):
    """Thread 0: issue the loads of chunk ``c``'s done words (pre_done)."""
    C = cx.cfg.e_chunk
    rs = xp.rsrc(cx.done_ptr, fx.Int64(g.nb) * fx.Int64(4))
    base = (g.blk0 + fx.Int32(c) * fx.Int32(C)) * fx.Int32(4)
    return [
        fx.Int32(_ld(rs, base + fx.Int32(4 * j), fx.Int32(0), T.i32)) for j in range(C)
    ]


def _done_mask(cx, words):
    m = fx.Int32(0)
    for j in range_constexpr(len(words)):
        m = m | (fx.Int32(words[j]) == cx.epoch).select(fx.Int32(1 << j), fx.Int32(0))
    return m


@flyc.jit
def _encode_dynamic_pd(cx, g):
    """``_encode_dynamic`` for segment 0 under ``pre_done`` (idle_a): blocks
    whose done word holds the epoch are skipped (no loads, no stores). Thread
    0 keeps two tickets in flight and loads the done words of the next chunk
    one chunk ahead, so the skip test never waits on memory; the chunk index
    and its done mask travel in one LDS broadcast (``c * 64 + mask``)."""
    C = cx.cfg.e_chunk
    ctr = fx.Int32(CTRL_CLAIM_E) + g.s
    b1 = g.blk0 + g.nb
    c0 = _claim_issue(cx, ctr)
    m0 = fx.Int32(0)
    if cx.lead:
        m0 = _done_mask(cx, _done_words(cx, g, c0))
    cm = _bcast(cx, c0 * fx.Int32(64) + m0, 0)
    n1 = _claim_issue(cx, ctr)
    w1 = [fx.Int32(0)] * C
    if cx.lead:
        w1 = _done_words(cx, g, n1)
    n2 = _claim_issue(cx, ctr)
    b = g.blk0 + (cm >> fx.Int32(6)) * fx.Int32(C)
    mask = cm & fx.Int32(63)
    cst = b
    cend = b + fx.Int32(C)
    cend = (cend > b1).select(b1, cend)
    live = (b < b1) & (((mask >> (b - cst)) & fx.Int32(1)) == 0)
    raws = ksum_issue(cx, b, live, g)
    rocdl.s_waitcnt(vmcnt=0)
    it = fx.Int32(0)
    par = fx.Int32(1)
    while b < b1:
        nb_ = b + fx.Int32(1)
        cst_ = cst
        cend_ = cend
        mask_ = mask
        n1_ = n1
        n2_ = n2
        w1_ = w1
        par_ = par
        if nb_ >= cend:
            v = fx.Int32(0)
            if cx.lead:
                v = n1 * fx.Int32(64) + _done_mask(cx, w1)
            cm_ = _bcast(cx, v, par)
            nb_ = g.blk0 + (cm_ >> fx.Int32(6)) * fx.Int32(C)
            mask_ = cm_ & fx.Int32(63)
            cst_ = nb_
            cend_ = nb_ + fx.Int32(C)
            cend_ = (cend_ > b1).select(b1, cend_)
            n1_ = n2
            if cx.lead:
                w1_ = _done_words(cx, g, n2)
            n2_ = _claim_issue(cx, ctr)
            par_ = par ^ fx.Int32(1)
        live_n = (nb_ < b1) & (((mask_ >> (nb_ - cst_)) & fx.Int32(1)) == 0)
        nxt = ksum_issue(cx, nb_, live_n, g)
        ksum_encode(cx, g, b, raws, it & fx.Int32(1), live)
        b = nb_
        cst = cst_
        cend = cend_
        mask = mask_
        n1 = n1_
        n2 = n2_
        w1 = w1_
        par = par_
        raws = nxt
        live = live_n
        it = it + fx.Int32(1)


@flyc.jit
def _encode_static(cx, g):
    b0 = g.blk0 + cx.cid
    b1 = g.blk0 + g.nb
    raws = ksum_issue(cx, b0, _todo(cx, g, b0, b1), g)
    # Without this drain LLVM merges the preheader's pending loads with the
    # back edge's pending stores and waits vmcnt(0) at the loop head, so every
    # block would wait for its predecessor's (remote) stores.
    rocdl.s_waitcnt(vmcnt=0)
    for b in range(b0, b1, cx.ncmb):
        nxt = ksum_issue(cx, b + cx.ncmb, _todo(cx, g, b + cx.ncmb, b1), g)
        ksum_encode(
            cx, g, b, raws, ((b - b0) // cx.ncmb) & fx.Int32(1), _todo_st(cx, g, b)
        )
        raws = nxt


@flyc.jit
def _encode_dynamic(cx, g):
    """Chunks of ``e_chunk`` consecutive blocks claimed from ``ctrl[CTRL_CLAIM_E + s]``.

    The ticket of the next chunk is requested one chunk ahead, so its atomic
    latency hides under a chunk of work, and the next block's loads are
    always in flight while the current block is encoded, across chunk
    boundaries too. Fast WGs take more chunks: the segment ends when the
    slowest WG's last chunk does, not its static share.
    """
    C = cx.cfg.e_chunk
    ctr = fx.Int32(CTRL_CLAIM_E) + g.s
    b1 = g.blk0 + g.nb
    c0 = _bcast(cx, _claim_issue(cx, ctr), 0)
    nx = _claim_issue(cx, ctr)
    b = g.blk0 + c0 * fx.Int32(C)
    cend = b + fx.Int32(C)
    cend = (cend > b1).select(b1, cend)
    raws = ksum_issue(cx, b, _todo(cx, g, b, b1), g)
    rocdl.s_waitcnt(vmcnt=0)
    it = fx.Int32(0)
    par = fx.Int32(1)
    while b < b1:
        nb_ = b + fx.Int32(1)
        cend_ = cend
        nx_ = nx
        par_ = par
        if nb_ >= cend:
            c = _bcast(cx, nx, par)
            nb_ = g.blk0 + c * fx.Int32(C)
            cend_ = nb_ + fx.Int32(C)
            cend_ = (cend_ > b1).select(b1, cend_)
            nx_ = _claim_issue(cx, ctr)
            par_ = par ^ fx.Int32(1)
        nxt = ksum_issue(cx, nb_, _todo(cx, g, nb_, b1), g)
        ksum_encode(cx, g, b, raws, it & fx.Int32(1), _todo_st(cx, g, b))
        b = nb_
        cend = cend_
        nx = nx_
        par = par_
        raws = nxt
        it = it + fx.Int32(1)


@flyc.jit
def _next_blk(cx, g, st, ctr, b1):
    """The block after ``st = (b, cend, nx, par)`` of the chunked claim walk,
    with its claim state (a new chunk's ticket is broadcast at a chunk end)."""
    C = cx.cfg.e_chunk
    b, cend, nx, par = st
    bn = b + fx.Int32(1)
    cendn = cend
    nxn = nx
    parn = par
    if bn >= cend:
        c = _bcast(cx, nx, par)
        bn = g.blk0 + c * fx.Int32(C)
        cendn = bn + fx.Int32(C)
        cendn = (cendn > b1).select(b1, cendn)
        nxn = _claim_issue(cx, ctr)
        parn = par ^ fx.Int32(1)
    return bn, cendn, nxn, parn


@flyc.jit
def _encode_dynamic_unrolled(cx, g):
    """``_encode_dynamic`` unrolled by ``U = e_unroll`` blocks (U >= 2).

    With one loop-carried set of prefetched loads, the next block's loads are
    live across the encode of the current one, so the back edge copies them
    and must wait for them (``s_waitcnt vmcnt`` before the copies): the
    prefetch then hides only the LDS staging and the flush of one block, and
    the E loop runs at one memory round trip a block. Here register set
    ``j % U`` holds the block encoded at sub-step ``j``; ``U - 1`` blocks'
    loads are in flight while one is encoded, and every set is dead before
    it is reloaded, so nothing is copied. Blocks past the segment (the
    lookahead at its end) load and store nothing (``live`` / ``valid``).

    ``halves`` 2: a sub-step takes the next two blocks of the WG-uniform claim
    walk, one per 4-wave group (``cx.half``), so both groups pass the same
    barriers (the shared LDS-staging barrier of each block).
    """
    U = cx.cfg.e_unroll
    C = cx.cfg.e_chunk
    H = cx.cfg.halves
    ctr = fx.Int32(CTRL_CLAIM_E) + g.s
    b1 = g.blk0 + g.nb
    c0 = _bcast(cx, _claim_issue(cx, ctr), 0)
    nx = _claim_issue(cx, ctr)
    b = g.blk0 + c0 * fx.Int32(C)
    cend = b + fx.Int32(C)
    cend = (cend > b1).select(b1, cend)
    st = (b, cend, nx, fx.Int32(1))

    def mine(grp):
        """This group's block of a step's ``H`` blocks."""
        if const_expr(H == 1):
            return grp[0]
        return (cx.half == fx.Int32(0)).select(grp[0], grp[1])

    def step_blocks(st):
        grp = []
        for _ in range_constexpr(H):
            st = _next_blk(cx, g, st, ctr, b1)
            grp.append(st[0])
        return st, grp

    grp = [b]
    for _ in range_constexpr(H - 1):
        st = _next_blk(cx, g, st, ctr, b1)
        grp.append(st[0])
    grps = [grp]
    my = mine(grp)
    sets = [ksum_issue(cx, my, my < b1, g)]
    for _ in range_constexpr(U - 2):
        st, grp = step_blocks(st)
        grps.append(grp)
        my = mine(grp)
        sets.append(ksum_issue(cx, my, my < b1, g))
    rocdl.s_waitcnt(vmcnt=0)
    fb, fcend, fnx, fpar = st
    it = fx.Int32(0)
    while grps[0][0] < b1:
        for j in range_constexpr(U):
            st, grp = step_blocks((fb, fcend, fnx, fpar))
            fb, fcend, fnx, fpar = st
            my = mine(grp)
            new = ksum_issue(cx, my, my < b1, g)
            cur = mine(grps[0])
            ksum_encode(cx, g, cur, sets[0], (it + fx.Int32(j)) & fx.Int32(1), cur < b1)
            grps = grps[1:] + [grp]
            sets = sets[1:] + [new]
        it = it + fx.Int32(U)


@flyc.jit
def stage_encode(cx, s):
    """E(s): ksum_encode over the segment's blocks (grid-stride, or claimed
    chunks with ``e_chunk``), publish, the last arriver issues the RS puts."""
    g = seg_geom(cx, s)
    if const_expr(cx.cfg.prod_wait == "window"):
        wait_producer(cx, fx.Int32(CTRL_PROD_DONE + 1) + g.w)
    if const_expr(cx.cfg.e_chunk > 0 and cx.cfg.pre_done):
        if g.s == fx.Int32(0):
            _encode_dynamic_pd(cx, g)
        elif const_expr(cx.cfg.e_unroll > 1):
            _encode_dynamic_unrolled(cx, g)
        else:
            _encode_dynamic(cx, g)
    elif const_expr(cx.cfg.e_chunk > 0 and cx.cfg.e_unroll > 1):
        _encode_dynamic_unrolled(cx, g)
    elif const_expr(cx.cfg.e_chunk > 0):
        _encode_dynamic(cx, g)
    else:
        _encode_static(cx, g)
    if wg_publish(cx, fx.Int32(CTRL_ENC) + g.s) != fx.Int32(0):
        trace_mark(cx, fx.Int32(TRACE_RS_ISSUE) + g.s)
        issue_puts(cx, PH_RS, g)


# --------------------------------------------------------------------------
# puts


def _put_args(cx, phase, g, p, pb):
    cfg = cx.cfg
    if const_expr(int(phase) == PH_RS):
        src = cx.send + fx.Int64(g.off + p * g.own)
        dst = pb + fx.Int64(cx.rs_off + g.off + cx.rank * g.own)
    else:
        src = cx.me + fx.Int64(cx.ag_off + g.off + cx.rank * g.own)
        dst = pb + fx.Int64(cx.ag_off + g.off + cx.rank * g.own)
    flag = pb + fx.Int64(flag_off(phase, g.s, cx.rank))
    kw = dict(cfg.sdma_kw)
    if const_expr(cfg.xport == "own_pkt"):
        # q_per_peer=2: RS on queue 0, AG on queue 1.
        kw["q"] = int(phase) if kw.get("q_per_peer", 1) == 2 else 0
        # Sources are uncached context buffers (see wg_publish).
        kw["release"] = False
    if const_expr(cfg.xport == "host_gated"):
        kw["k"] = fx.Int32(int(phase) * cfg.nseg) + g.s
    return src, dst, flag, kw


@flyc.jit
def _put_lane(cx, phase, g):
    """Lane ``i < W - 1`` of the calling wave puts to peer ``rank + 1 + i``."""
    W = cx.cfg.world
    p = cx.rank + fx.Int32(1) + cx.lane
    p = (p >= fx.Int32(W)).select(p - fx.Int32(W), p)
    pb = _pick(cx.peer, p)
    src, dst, flag, kw = _put_args(cx, phase, g, p, pb)
    xp.put_lanes(cx.cfg.xport, cx.xh, p, src, dst, g.own, flag, cx.epoch, **kw)


@flyc.jit
def _put_one(cx, phase, g, i):
    cfg = cx.cfg
    W = cfg.world
    p = cx.rank + fx.Int32(1 + i)
    p = (p >= fx.Int32(W)).select(p - fx.Int32(W), p)
    pb = _peer_inbox(cx, p)
    src, dst, flag, kw = _put_args(cx, phase, g, p, pb)
    xp.put(cfg.xport, cx.xh, p, src, dst, g.own, flag, cx.epoch, **kw)


@flyc.jit
def issue_puts(cx, phase, g):
    """The W-1 puts of one segment and phase, peers in staggered order.

    ``last_arriver``: SDMA kinds put from one lane per peer of wave 0, in
    parallel; the CU kinds split the peers round-robin over the WG's waves.
    ``one_wave``: wave 0 issues all of them one after another.
    """
    cfg = cx.cfg
    if const_expr(cfg.issuer == "last_arriver" and cfg.xport in xp.SDMA_KINDS):
        if (cx.gwave == fx.Int32(0)) & (cx.lane < fx.Int32(cfg.world - 1)):
            _put_lane(cx, phase, g)
    else:
        for i in range_constexpr(cfg.world - 1):
            wave = i % WAVES if cfg.issuer == "last_arriver" else 0
            if cx.gwave == fx.Int32(wave):
                _put_one(cx, phase, g, i)


# --------------------------------------------------------------------------
# R: owner reduce + requant


def reduce_issue(cx, g, i):
    """Issue the loads of the W sources of owned block ``i`` (see ksum_issue)."""
    cfg = cx.cfg
    blk = i * fx.Int32(cfg.block_bytes)
    return [
        codec.load(
            cfg.wire, cx.me_rs, cx.rs_off + g.off + fx.Int32(q) * g.own + blk, cx.tid
        )
        for q in range(cfg.world)
    ]


@flyc.jit
def owner_reduce(cx, g, i, pkts=None, buf=0, valid=None):
    """Sum the TP sources of owned block ``i`` (fp32, rank order), requant into
    the own AG inbox slot (and, for cu_direct, every peer's)."""
    cfg = cx.cfg
    W = cfg.world
    BB = fx.Int32(cfg.block_bytes)
    blk = i * BB
    if const_expr(pkts is None):
        pkts = reduce_issue(cx, g, i)
    acc = codec.decode(cfg.wire, pkts[0])
    for q in range_constexpr(1, W):
        acc = acc + codec.decode(cfg.wire, pkts[q])
    pkt = codec.encode(cfg.wire, acc)
    slot = cx.ag_off + g.off + cx.rank * g.own + blk
    dsts = [(cx.me_rs, slot, 0)]
    if const_expr(xp.direct_store(cfg.xport)):
        for j in range_constexpr(W - 1):
            p = cx.rank + fx.Int32(1 + j)
            p = (p >= fx.Int32(W)).select(p - fx.Int32(W), p)
            prs = xp.rsrc(_peer_inbox(cx, p), cx.ipc_bytes)
            dsts.append((prs, slot, codec.AUX_NT))
    emit_block(cx, pkt, dsts, buf, valid)


@flyc.jit
def stage_reduce(cx, s):
    """R(s): wait for E(s) locally and the RS flags, reduce, publish, AG puts."""
    g = seg_geom(cx, s)
    wait_inputs(cx, fx.Int32(CTRL_ENC) + g.s, PH_RS, g.s, ERR_RS)
    trace_mark(cx, fx.Int32(TRACE_R_WAITED) + g.s)
    # RB owned blocks per iteration: their W-source loads are all in flight
    # before the first one is reduced (the loop is load-latency bound).
    step = cx.ncmb * fx.Int32(RED_BATCH)
    for i0 in range(cx.cid, g.nbo, step):
        pk = [reduce_issue(cx, g, i0 + cx.ncmb * fx.Int32(u)) for u in range(RED_BATCH)]
        for u in range_constexpr(RED_BATCH):
            i = i0 + cx.ncmb * fx.Int32(u)
            owner_reduce(cx, g, i, pk[u], fx.Int32(u & 1), i < g.nbo)
    if wg_publish(cx, fx.Int32(CTRL_RED) + g.s) != fx.Int32(0):
        trace_mark(cx, fx.Int32(TRACE_AG_ISSUE) + g.s)
        issue_puts(cx, PH_AG, g)


# --------------------------------------------------------------------------
# G: epilogue


def _mx_scale_off(cfg, x, grp):
    """Byte offset of row ``x``, 32-column group ``grp`` in the shuffled scales."""
    sn = mxfp4_scale_shape(1, cfg.model_dim)[1]
    return (
        (x >> fx.Int32(5)) * fx.Int32(32 * sn)
        + (x & fx.Int32(15)) * fx.Int32(4)
        + ((x & fx.Int32(31)) >> fx.Int32(4))
        + (grp >> fx.Int32(3)) * fx.Int32(256)
        + (grp & fx.Int32(3)) * fx.Int32(64)
        + ((grp & fx.Int32(7)) >> fx.Int32(2)) * fx.Int32(2)
    )


def epilogue_setup(cx):
    """Descriptors and the per-thread RMSNorm weights (hoisted out of the rows)."""
    cfg = cx.cfg
    D = cfg.model_dim
    n = fx.Int64(cx.rows) * fx.Int64(D * 2)
    ep = SimpleNamespace()
    ep.res = xp.rsrc(cx.res_ptr, n)
    ep.res_out = xp.rsrc(cx.res_out_ptr, n)
    ep.out = xp.rsrc(cx.out_ptr, n)
    ep.nchunk = D // VEC
    ep.ni = (ep.nchunk + THREADS - 1) // THREADS
    ep.full = ep.nchunk % THREADS == 0
    wrs = xp.rsrc(cx.w_ptr, D * 2)
    ep.w = []
    for i in range(ep.ni):
        ch = cx.tid + fx.Int32(i * THREADS)
        ch = (ch < fx.Int32(ep.nchunk)).select(ch, fx.Int32(0))
        w = _bf16x8_f32(_ld(wrs, ch * fx.Int32(16), fx.Int32(0), T.vec(4, T.i32)))
        if cfg.gemma:
            w = w + fx.full(VEC, 1.0, fx.Float32)
        ep.w.append(w)
    if cfg.epi_out == "mxfp4":
        ep.xq = xp.rsrc(cx.xq_ptr, n // fx.Int64(4))
        rows_pad = (fx.Int64(cx.rows) + fx.Int64(255)) // fx.Int64(256) * fx.Int64(256)
        ep.xs = xp.rsrc(cx.xs_ptr, rows_pad * fx.Int64(mxfp4_scale_shape(1, D)[1]))
    return ep


def _masked(off, valid):
    # The descriptors carry the exact tensor size, so this offset is dropped.
    return valid.select(off, fx.Int32(0x7FFFFFF0))


def _store_mxfp4(cx, ep, r, col, valid, yb):
    """MXFP4 of 8 bf16 outputs; a 32-column group spans 4 adjacent lanes.

    Round-up e8m0 scale and the hardware scaled convert, as
    ``per_1x32_f4_quant_hip(shuffle=True)``.
    """
    cfg = cx.cfg
    amax = abs(yb.to(fx.Float32)).reduce(ReductionOp.MAX)
    for off in range_constexpr(2):
        amax = fx.maxnumf(amax, amax.shuffle_xor(1 << off, WAVE))
    e8m0 = fx.Int32(emit_mx_e8m0_scale(amax))
    scale = as_ir_value((e8m0 << 23).bitcast(fx.Float32))
    words = yb.bitcast(fx.Int32)
    pk = as_ir_value(fx.Int32(0))
    for j in range_constexpr(4):
        pk = rocdl.cvt_scalef32_pk_fp4_bf16(
            T.i32,
            pk,
            as_ir_value(
                fx.Vector.from_elements([words[j]], fx.Int32).bitcast(fx.BFloat16)
            ),
            scale,
            j,
        )
    e = r * fx.Int32(cfg.model_dim) + col
    _st(pk, ep.xq, _masked(e >> fx.Int32(1), valid), fx.Int32(0))
    soff = _mx_scale_off(cfg, r, col >> fx.Int32(5))
    _st(arith.trunci(T.i8, as_ir_value(e8m0)), ep.xs, _masked(soff, valid), fx.Int32(0))


def _x_pos(cx, r, col, e):
    """Block and in-block 8-element chunk of gathered X at (row r, col col);
    ``e = r * D + col``. Column windows: window-major blocks (seg_geom)."""
    cfg = cx.cfg
    if not cfg.windows:
        return e >> fx.Int32(11), (e >> fx.Int32(3)) & fx.Int32(255)
    cwn = cfg.windows[0]
    w = col // fx.Int32(cwn)
    c0 = w * fx.Int32(cwn)
    cw = (w == fx.Int32(cfg.nwin - 1)).select(fx.Int32(cfg.windows[-1]), fx.Int32(cwn))
    tp_rows = cx.units * fx.Int32(cfg.row_unit)
    wblk0 = tp_rows * fx.Int32(cwn // 256) * w // fx.Int32(BLOCK // 256)
    el = r * cw + col - c0
    return wblk0 + (el >> fx.Int32(11)), (el >> fx.Int32(3)) & fx.Int32(255)


@flyc.jit
def epilogue_row(cx, ep, r, buf, live=None):
    """Rows ``r`` (one row, or a list of ``epi_rows`` rows handled together):
    x = gathered + residual (fp32), residual_out = bf16(x) in place,
    out = bf16(bf16(x) * rstd * w) (``1 + w`` with gemma), optional MXFP4.

    Every row's loads are issued before the one joint barrier of the RMS sums,
    so a WG keeps ``len(r)`` rows of loads in flight. ``live``: per row, a
    uniform flag; a dead row loads row 0 of the segment's caller (``r`` must
    be a valid row) and drops its stores. ``buf`` (0/1) alternates the LDS
    partials between consecutive iterations.
    """
    cfg = cx.cfg
    D = cfg.model_dim
    BB = fx.Int32(cfg.block_bytes)
    rows = r if isinstance(r, (list, tuple)) else [r]
    nr = len(rows)
    lives = live if live is not None else [None] * nr
    # Every load of every row first: on gfx9 vmcnt counts loads and stores
    # in order, so a residual_out store between two rows' loads would make
    # each later load wait for that store's round trip.
    raw = []
    for q in range_constexpr(nr):
        rq = rows[q]
        rr = []
        for i in range_constexpr(ep.ni):
            ch = cx.tid + fx.Int32(i * THREADS)
            valid = ch < fx.Int32(ep.nchunk)
            if const_expr(lives[q] is not None):
                valid = valid & lives[q]
            col = ch * fx.Int32(VEC)
            e = rq * fx.Int32(D) + col
            if const_expr(ep.full):
                e_safe = e
            else:
                e_safe = (ch < fx.Int32(ep.nchunk)).select(e, rq * fx.Int32(D))
            blk, tb = _x_pos(cx, rq, e_safe - rq * fx.Int32(D), e_safe)
            pkt = codec.load(cfg.wire, cx.me_rs, cx.ag_off, tb, 0, blk * BB)
            rres = _ld(
                ep.res,
                _masked(e * fx.Int32(2), valid),
                fx.Int32(0),
                T.vec(4, T.i32),
            )
            rr.append((pkt, rres, valid, e, ch))
        raw.append(rr)
    xbs = []
    valids = []
    sss = []
    for q in range_constexpr(nr):
        ss = fx.Float32(0.0)
        xq = []
        vq = []
        for i in range_constexpr(ep.ni):
            pkt, rres, valid, e, ch = raw[q][i]
            x = codec.decode(cfg.wire, pkt) + _bf16x8_f32(rres)
            xb = x.to(fx.BFloat16)
            _st(
                xb.bitcast(fx.Int32),
                ep.res_out,
                _masked(e * fx.Int32(2), valid),
                fx.Int32(0),
            )
            xf = xb.to(fx.Float32)
            sq = (xf * xf).reduce(ReductionOp.ADD)
            if const_expr(not ep.full):
                # Lanes past D read the row's first chunk (e_safe): keep them
                # out of the sum of squares (D 7168: 128 lanes, rstd was ~6% low).
                sq = (ch < fx.Int32(ep.nchunk)).select(sq, fx.Float32(0.0))
            ss = ss + sq
            xq.append(xb)
            vq.append(valid)
        for off in range_constexpr(6):
            ss = ss + ss.shuffle_xor(1 << (5 - off), WAVE)
        sss.append(ss)
        xbs.append(xq)
        valids.append(vq)
    red = cx.red_ptr + fx.Int32(buf) * fx.Int32(WAVES * EPI_ROWS_MAX)
    if cx.lane == fx.Int32(0):
        for q in range_constexpr(nr):
            fx.ptr_store(sss[q], red + fx.Int32(q * WAVES) + cx.wave)
    cx.bar()
    for q in range_constexpr(nr):
        rq = rows[q]
        tot = fx.Float32(fx.ptr_load(red + fx.Int32(q * WAVES)))
        for w in range_constexpr(1, WAVES):
            tot = tot + fx.Float32(fx.ptr_load(red + fx.Int32(q * WAVES + w)))
        rstd = fmath.rsqrt(tot * fx.Float32(1.0 / D) + fx.Float32(cfg.eps))
        rv = fx.full(VEC, rstd, fx.Float32)
        for i in range_constexpr(ep.ni):
            col = (cx.tid + fx.Int32(i * THREADS)) * fx.Int32(VEC)
            y = xbs[q][i].to(fx.Float32) * rv * ep.w[i]
            yb = y.to(fx.BFloat16)
            if const_expr(cfg.epi_out == "bf16" or cfg.mx_keep_bf16):
                e = rq * fx.Int32(D) + col
                _st(
                    yb.bitcast(fx.Int32),
                    ep.out,
                    _masked(e * fx.Int32(2), valids[q][i]),
                    fx.Int32(0),
                )
            if const_expr(cfg.epi_out == "mxfp4"):
                _store_mxfp4(cx, ep, rq, col, valids[q][i], yb)


@flyc.jit
def epilogue_rows(cx, ep, r0, r1):
    """Rows ``[r0, min(r1, rows))`` grid-strided over the combine WGs, in
    groups of ``epi_rows`` consecutive rows per WG."""
    r1 = (r1 > cx.rows).select(cx.rows, r1)
    n = cx.cfg.epi_rows
    if const_expr(n == 1):
        for r in range(r0 + cx.cid, r1, cx.ncmb):
            buf = ((r - r0) // cx.ncmb) & fx.Int32(1)
            epilogue_row(cx, ep, r, buf)
    else:
        step = cx.ncmb * fx.Int32(n)
        for r in range(r0 + cx.cid * fx.Int32(n), r1, step):
            buf = ((r - r0) // step) & fx.Int32(1)
            rows = []
            lives = []
            for q in range_constexpr(n):
                rq = r + fx.Int32(q)
                ok = rq < r1
                rows.append(ok.select(rq, r))
                lives.append(ok)
            epilogue_row(cx, ep, rows, buf, lives)


@flyc.jit
def stage_epilogue(cx, ep, s):
    """G(s) for epi=inline_seg. Column windows: rows need every window, so
    G runs at the segments of the last window and waits for the AG of the
    same row segment of every window."""
    g = seg_geom(cx, s)
    if const_expr(cx.cfg.windows):
        nrs = cx.cfg.nrs
        if g.w == fx.Int32(cx.cfg.nwin - 1):
            j = g.s - g.w * fx.Int32(nrs)
            for w in range_constexpr(cx.cfg.nwin):
                sw = j + fx.Int32(w * nrs)
                wait_inputs(cx, fx.Int32(CTRL_RED) + sw, PH_AG, sw, ERR_AG)
            trace_mark(cx, fx.Int32(TRACE_G_WAITED) + g.s)
            epilogue_rows(cx, ep, g.r0, g.r1)
    else:
        wait_inputs(cx, fx.Int32(CTRL_RED) + g.s, PH_AG, g.s, ERR_AG)
        trace_mark(cx, fx.Int32(TRACE_G_WAITED) + g.s)
        epilogue_rows(cx, ep, g.r0, g.r1)


@flyc.jit
def wait_all_ag(cx):
    for s in range(fx.Int32(0), fx.Int32(cx.cfg.nseg), fx.Int32(1)):
        wait_inputs(cx, fx.Int32(CTRL_RED) + s, PH_AG, s, ERR_AG)
        trace_mark(cx, fx.Int32(TRACE_G_WAITED) + s)


# --------------------------------------------------------------------------
# pipeline


TRACE_SLOTS = 64
# Trace slots: 0 start; 1 + 3j / 2 + 3j / 3 + 3j after E(j) / R(j-1) / G(j-2) of
# step j; TRACE_R_WAITED + s once R(s) has its inputs; TRACE_G_WAITED + s once
# the AG of s arrived; TRACE_RS_ISSUE / TRACE_AG_ISSUE + s in the last arriver
# before its puts; 60 before the separate epilogue, 61 / 62 before / after
# finish; 63 once the fused producer is complete (prod_wait=all).
TRACE_R_WAITED = 32
TRACE_G_WAITED = 44
# The last arriver of E(s) / R(s), before it issues the puts.
TRACE_RS_ISSUE = 26
TRACE_AG_ISSUE = 38


@flyc.jit
def trace_mark(cx, slot):
    """Debug stamp ``trace[cid * TRACE_SLOTS + slot] = s_memrealtime`` (i64)."""
    if const_expr(cx.cfg.trace):  # noqa: SIM102 (trace-time, then runtime)
        if cx.lead:
            addr = cx.trace_ptr + fx.Int64(
                (cx.cid * fx.Int32(TRACE_SLOTS) + fx.Int32(slot)) * fx.Int32(8)
            )
            fx.generic_store(
                fx.inttoptr(fx.PointerType.get(T.i64, fx.AddressSpace.Global, 8), addr),
                xp.now(),
            )


@flyc.jit
def finish(cx):
    """Drain this WG's stores; the last WG to finish stores the new epoch.

    No SDMA quiet is needed: every RS copy this rank issued has landed before
    its last AG flag arrives (the owner reduced it), and an AG source slot is
    rewritten two calls later, after every peer acknowledged this call by
    starting the next one (its RS flags).
    """
    if const_expr(cx.cfg.xport in xp.CU_KINDS):
        xp.quiet(cx.cfg.xport, cx.xh)
    last = wg_publish(cx, CTRL_DONE) != fx.Int32(0)
    if last & cx.lead:
        xp.st_sys(cx.epoch_ptr, cx.epoch)


def _is_inline(cfg):
    return cfg.epi == "inline_seg"


def _n_steps(cfg):
    return cfg.nseg + (2 if cfg.epi == "inline_seg" else 1)


@flyc.jit
def run_combine(cx):
    """The whole per-WG pipeline (stages in step order, then the epilogue)."""
    cfg = cx.cfg
    NS = cfg.nseg
    inline = _is_inline(cfg)
    ep = None
    if const_expr(cfg.epi != "none"):
        ep = epilogue_setup(cx)
    n_steps = _n_steps(cfg)
    trace_mark(cx, 0)
    if const_expr(cfg.prod_wait == "all"):
        wait_producer(cx)
        trace_mark(cx, 63)
    for j in range(fx.Int32(0), fx.Int32(n_steps), fx.Int32(1)):
        if j < fx.Int32(NS):
            stage_encode(cx, j)
        trace_mark(cx, fx.Int32(1) + j * fx.Int32(3))
        if (j >= fx.Int32(1)) & (j <= fx.Int32(NS)):
            stage_reduce(cx, j - fx.Int32(1))
        trace_mark(cx, fx.Int32(2) + j * fx.Int32(3))
        if const_expr(inline):  # noqa: SIM102 (trace-time, then runtime)
            if j >= fx.Int32(2):
                stage_epilogue(cx, ep, j - fx.Int32(2))
        trace_mark(cx, fx.Int32(3) + j * fx.Int32(3))
    if const_expr(cfg.epi == "separate"):
        wait_all_ag(cx)
        trace_mark(cx, 60)
        epilogue_rows(cx, ep, fx.Int32(0), cx.rows)
    if const_expr(cfg.epi == "none"):
        wait_all_ag(cx)
    trace_mark(cx, 61)
    finish(cx)
    trace_mark(cx, 62)


@flyc.jit
def run_encode_only(cx):
    """``halves`` 2, the second 4-wave group (fused kernel waves 4-7): the
    producer wait and every E stage, in lockstep with ``run_combine`` of
    group 0, then return (the caller's waves end). With ``nseg <= 2`` group 0
    passes no other barrier between its E stages, so the barriers pair up;
    after this group ends, ``s_barrier`` counts group 0 alone."""
    if const_expr(cx.cfg.prod_wait == "all"):
        wait_producer(cx)
    for j in range_constexpr(cx.cfg.nseg):
        stage_encode(cx, fx.Int32(j))


# --------------------------------------------------------------------------
# standalone kernel (fuse=2)


def make_combine_kernel(cfg: CombineCfg, grid: int, waves_per_eu: int = 0):
    """Standalone persistent combine (``fuse=2``): ``grid`` WGs, all resident.

    ``waves_per_eu`` > 0 caps the registers so that many 4-wave WGs fit a CU
    (``rocdl.waves_per_eu``; e.g. 2 for two WGs per CU: ``epi_rows=4``
    otherwise takes 272 registers and fits one).

    Launch args (``launch(...)``): ``rank, rows, inbox_bytes, p, o, s8, sc,
    residual, residual_out, weight, out, xq, xs, peer_tab, send, ctrl, err,
    epoch, xh, trace, stream``.
    """
    if grid < 1:
        raise ValueError("grid must be positive")
    if cfg.cmb_ctas != "all" and int(cfg.cmb_ctas) != grid:
        raise ValueError(
            f"cmb_ctas={cfg.cmb_ctas} needs grid={cfg.cmb_ctas}, got {grid}"
        )
    GRID = int(grid)
    VALUE_ATTRS = {"rocdl.waves_per_eu": int(waves_per_eu)} if waves_per_eu > 0 else {}

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def tp_combine(
        rank: Int32,
        rows: Int32,
        inbox_bytes: Int32,
        p_ptr: Int64,
        o_ptr: Int64,
        s8_ptr: Int64,
        sc_ptr: Int64,
        res_ptr: Int64,
        res_out_ptr: Int64,
        w_ptr: Int64,
        out_ptr: Int64,
        xq_ptr: Int64,
        xs_ptr: Int64,
        peer_tab: Int64,
        send_ptr: Int64,
        ctrl_ptr: Int64,
        err_ptr: Int64,
        epoch_ptr: Int64,
        xh_ptr: Int64,
        trace_ptr: Int64,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        bid = fx.Int32(gpu.block_id("x"))
        lds = fx.SharedAllocator().allocate(CombineLds).peek()
        cx = combine_setup(
            cfg,
            tid=tid,
            cid=bid,
            ncmb=fx.Int32(GRID),
            rank=rank,
            rows=rows,
            inbox_bytes=inbox_bytes,
            lds=lds,
            peer_tab=peer_tab,
            send_ptr=send_ptr,
            ctrl_ptr=ctrl_ptr,
            err_ptr=err_ptr,
            epoch_ptr=epoch_ptr,
            xh=xh_ptr,
            trace_ptr=trace_ptr,
            p_ptr=p_ptr,
            o_ptr=o_ptr,
            s8_ptr=s8_ptr,
            sc_ptr=sc_ptr,
            res_ptr=res_ptr,
            res_out_ptr=res_out_ptr,
            w_ptr=w_ptr,
            out_ptr=out_ptr,
            xq_ptr=xq_ptr,
            xs_ptr=xs_ptr,
        )
        run_combine(cx)

    @flyc.jit
    def launch_tp_combine(
        rank: Int32,
        rows: Int32,
        inbox_bytes: Int32,
        p_ptr: Int64,
        o_ptr: Int64,
        s8_ptr: Int64,
        sc_ptr: Int64,
        res_ptr: Int64,
        res_out_ptr: Int64,
        w_ptr: Int64,
        out_ptr: Int64,
        xq_ptr: Int64,
        xs_ptr: Int64,
        peer_tab: Int64,
        send_ptr: Int64,
        ctrl_ptr: Int64,
        err_ptr: Int64,
        epoch_ptr: Int64,
        xh_ptr: Int64,
        trace_ptr: Int64,
        stream: Stream = Stream(None),  # noqa: B008
    ):
        tp_combine(
            rank,
            rows,
            inbox_bytes,
            p_ptr,
            o_ptr,
            s8_ptr,
            sc_ptr,
            res_ptr,
            res_out_ptr,
            w_ptr,
            out_ptr,
            xq_ptr,
            xs_ptr,
            peer_tab,
            send_ptr,
            ctrl_ptr,
            err_ptr,
            epoch_ptr,
            xh_ptr,
            trace_ptr,
            value_attrs=VALUE_ATTRS,
        ).launch(grid=(GRID, 1, 1), block=(THREADS, 1, 1), stream=stream)

    name = f"tp_combine_g{GRID}_{cfg.name()}" + (
        f"_wpe{waves_per_eu}" if waves_per_eu > 0 else ""
    )
    if hasattr(tp_combine, "func"):
        tp_combine.func.__name__ = name
    launch_tp_combine.func.__name__ = f"launch_{name}"
    return launch_tp_combine
