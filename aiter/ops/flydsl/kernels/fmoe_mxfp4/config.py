# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host-side geometry of the fused MXFP4 MoE: constants, the LDS map, the
barrier rates of the ws=2 ping-pong, config validation and ``FmoeCfg``, the
bundle of trace-time constants every helper receives."""

import math
import os
from dataclasses import dataclass

WAVE = 64
THREADS = 256
LDS_BYTES = 160 * 1024  # gfx950 LDS a CU
STEP_K = 512  # K per gate/up step: two 256-K halves, four MFMAs
ADMIT_WAIT = 5000  # longest down-admission wait, 100 MHz ticks (50 us)
COLS = (256,)  # columns of one slice
ROW_TILES = (64, 128)  # sorted rows per tile (the moe_sorting block)
TURNS = (128, 256)  # down output columns per turn
RINGS = (2, 4)  # gate/up weight buffers, one phase (kh, projection) each
# Profiling knockouts (wrong results): FMOE_KO=gu_mfma,gu_w,gu_dma,dn_mfma,dn_w,atomic,store
# (store: plain bf16 stores in place of the output atomics; hot: all output to
# token rows 0..127, an L2-resident target; sorted: partials at the sorted row;
# narrow: stored partials a dword a lane, not 16 bytes; phot: wide partial
# stores to token rows 0..15, an L2-resident target; pring: wide partial
# stores to a private 4-row ring a workgroup; wait: barrier waits; trace:
# per-tile clocks; wtrace: TP publish clocks, correct results)
KO = set(filter(None, os.environ.get("FMOE_KO", "").split(",")))
AUX = int(os.environ.get("FMOE_AUX", "-1"))  # raw atomic cache-policy bits
SAUX = int(os.environ.get("FMOE_SAUX", "0"))  # partial-store cache-policy bits

# Output dtypes (``out``): bf16 atomics into O plus stored bf16 partials for
# the slots below ``stored`` (the default, also the hybrid); fp8 partials with
# an e8m0 scale per 32 columns; packed int16 pairs added into a u32 O32.
OUTS = ("bf16", "fp8_1x32", "int16_atomic")
OVERLAPS = ("none", "colwin")
COLWIN_MODES = ("pp_first", "two_phase", "pp_paced")
# Phase-2 role modes of the windowed schedules (KO-1/KO-2 of
# docs/quilt-fmoe-cursor/11-fused-gemm-comm-overlap-design.md section 5):
# "none" the ws=2 windowed down (waves 0-3 load h); "dec" decoupled roles
# with 4-wave LDS barriers: waves 4-7 load h and run down of windows 1..,
# waves 0-3 run the combine's E (top-k sum + INT4 encode into a local
# scratch) of windows 0..W-2 and then R (reduce + requant) of the same
# windows; "donly" the down role alone (waves 0-3 idle); "eonly" the E/R role
# alone (waves 4-7 publish windows 1.. without running down: P of those
# windows is stale).
P2_MODES = ("none", "dec", "donly", "eonly")
# Phase-2 down tile walk: "static" every workgroup its own tiles, window
# outer; "xcd_dyn" tiles claimed one at a time from per-(window, XCD)
# atomic cursors over contiguous (expert-major) eighths of the tile range,
# then from the other XCDs' ranges in ring order; the next tile is claimed and
# its h prefetched a whole tile ahead (two tiles held a WG). "xcd_dyn1": the
# next tile is claimed at a tile's start and resolved after its first two
# turns, where its h prefetch starts (one tile held a WG).
P2_STEALS = ("static", "xcd_dyn", "xcd_dyn1")
# The decoupled roles' E/R scratch sits this far into the h workspace.
P2_SCRATCH_OFF = 1 << 26
# ctrl[] cursors of xcd_dyn: (window w, XCD x) at P2_CUR + 32 (8 (w - 1) + x);
# then one h-ready flag a work item (xcd_dyn*: a WG may take a tile whose h
# another WG wrote in Phase 1).
P2_CUR = 64
P2_HRDY = P2_CUR + 32 * 8 * 6  # windows 1..6
P2_MAX_ITEMS = 4096
P2_CTRL_WORDS = P2_HRDY + P2_MAX_ITEMS
# Buffer cache policy sc0 | sc1: system coherent (write-through stores, loads
# past L2), for data read across XCDs without an L2 writeback / invalidate.
AUX_SYS = 1 | 16
# TP publish granularity: "wg" one release a workgroup when its last tile (of
# a window, under colwin) is out, adding its tile count; "tile" one release a
# tile (a drain and an L2 writeback each, +9% at DeepSeek 16k with stored 8).
PUBS = ("wg", "tile")
# ws 2 wave priority (s_setprio 1 for the down/output waves 4-7, which share
# every SIMD with a gate/up wave): "none"; "bmma" around each down MFMA run
# (with its weight loads); "bmma_merge" also around each merge (the P
# stores); "b" for the whole loop. Which pays depends on the shape and output
# dtype (climb-notes.md, 2026-11-10).
PRIOS = ("none", "bmma", "bmma_merge", "b")
# ws 2 tail round: "none"; "split2" when the last round fills at most half the
# grid, each of its tiles runs on two workgroups of one XCD (tail slots t and
# t + grid / 2): both run its gate/up, each the down + output of half the
# turns, so the last round's down takes half as long. The release target
# ctrl[8] counts the split halves as tiles (n_work + tail tiles).
TAILS = ("none", "split2")
# ctrl[] words (int32, zeroed per call by the caller); the contract is
# docs/quilt-fmoe-cursor/10-tp8-sdma-fused-moe-plan.md section 9.4.
CTRL_TILES = 0  # producer tiles done (agent-scope release add)
CTRL_WIN = 1  # ctrl[1 + w]: tiles done for column window w
CTRL_TARGET = 8  # the tile count ctrl[0] (and every ctrl[1 + w]) reaches
CTRL_OVF = 15  # int16 contributions past the headroom (possible overflow)
MAX_WINDOWS = 7  # ctrl[1..7]
# KO=wtrace clocks a workgroup (100 MHz), at sem[WT_BASE + bid * WT_WORDS + k]:
# k 0 the start, 1 the end of the gate/up phase (colwin), 2 + w the last
# publish of window w, 15 the end. Phase-2 roles (``p2``, W <= 7): 9 E of
# window 0 starts (after its wait), 13 E of window 1 starts, 14 E of window 0
# ends, 10 the last E ends, 11 the E/R role ends, 12 the down role ends.
WT_BASE = 16 + 4096 * 64
WT_WORDS = 16
WT_E0, WT_E_END, WT_COMM_END, WT_DOWN_END, WT_E1, WT_E0_END = 9, 10, 11, 12, 13, 14


def h_kq(cols, slices):
    """512-K blocks of the down GEMM: one h-scale dword (four bytes) each."""
    return (slices * cols + 511) // 512


def lds_map(rows, turn_n, cols, slices, ws=0, scale_cols=0):
    """LDS offsets, bytes. The down relay overlays the gate/up token panels,
    which are dead by then; at offset 0 every relay access folds its constant
    part into the 16-bit ds offset. Under ``ws`` the relay is live during
    gate/up (the output waves drain the last turn during the next tile's
    first step; ``ws`` 2 runs down beside gate/up), so it sits above the
    panels. The token scales, h panels and h scales sit above both; ``ws`` 2
    double-buffers h. ``scale_cols``: an f32 table of that many column scales
    at the end (the int16 output's 1 / sc)."""
    panel = rows * 256  # one token panel: (kh 2, group rows/16, token 16, 128 B)
    pitch = turn_n + 8  # bf16 per relay row; the pad staggers banks
    relay = rows * pitch * 2
    off_relay = 2 * panel if ws else 0
    # The token scales of a step, (buffer 2, block rows/16, 256 B), DMA'd with
    # the panels. Outside the relay: a wave's next-tile DMA may overtake
    # another's last merge.
    off_xs = max(off_relay + 2 * relay, 2 * panel)
    off_stage = off_xs + 2 * (rows // 16) * 256  # one h panel per column slice
    h_panel = cols // 256 * rows * 128  # (group rows/16, token 16, 128 B) per 256 K
    nh = 2 if ws == 2 else 1
    off_hs = off_stage + nh * slices * h_panel
    hs_bytes = h_kq(cols, slices) * (rows // 16) * 256
    off_sc = off_hs + nh * hs_bytes
    end = off_sc + 4 * scale_cols
    assert off_stage % 1024 == 0
    return {
        "panel": panel,
        "pitch": pitch,
        "relay": relay,
        "off_relay": off_relay,
        "off_xs": off_xs,
        "off_stage": off_stage,
        "h_panel": h_panel,
        "off_hs": off_hs,
        "hs_bytes": hs_bytes,
        "off_sc": off_sc,
        "end": end,
    }


def lds_bytes(cols, slices, rows=64, turn_n=256, ws=0, scale_cols=0):
    return lds_map(rows, turn_n, cols, slices, ws, scale_cols)["end"]


def pp_rates(slices, turn_n):
    """``ws`` 2: barriers a gate/up step and a down turn, so both roles pass
    the same count a tile (slices * n_steps * a == n_turns * b) with the down
    turns spread evenly over the gate/up steps."""
    k = slices * turn_n  # down turns per gate/up step, times STEP_K
    if k % STEP_K == 0:
        return 1, k // STEP_K
    assert STEP_K % k == 0 and STEP_K // k in (2, 4)
    return STEP_K // k, 1


def down_group(slices, dn_depth):
    """Turns unrolled per down-loop iteration: even (the relay slots
    alternate) and a whole number of weight-buffer cycles."""
    return math.lcm(2, dn_depth // math.gcd(dn_depth, slices))


def step_plan(ring, last):
    """Per phase of a gate/up step: the loads it issues, ``(step offset,
    phase, with the next step's DMA first)``. Phase ph loads phase
    ph + ring - 1; the next step's DMA goes just before the first load into
    that step, so the loads issued after it (the ones a step's wait leaves in
    flight) are ring - 1 phases' worth, as after the prologue."""
    plan = []
    for ph in range(4):
        tgt = ph + ring - 1
        if tgt < 4:
            plan.append([(0, tgt, False)])
        elif last:
            plan.append([])
        else:
            plan.append([(1, tgt - 4, tgt == 4)])
    return plan


def parse_cols(colwin_cols):
    """``colwin_cols`` "3584x2560x1024" -> (3584, 2560, 1024); "" -> ()."""
    return tuple(int(c) for c in colwin_cols.split("x")) if colwin_cols else ()


def colwin_turns(model_dim, turn_n, colwin_n, colwin_cols=""):
    """Down turns of each column window (the last one may be shorter);
    ``colwin_cols`` gives every window's columns explicitly."""
    if colwin_cols:
        return [c // turn_n for c in parse_cols(colwin_cols)]
    per = colwin_n // turn_n
    n = model_dim // turn_n
    return [min(per, n - w * per) for w in range((n + per - 1) // per)]


def check_config(
    model_dim,
    inter_dim,
    cols,
    slices=1,
    dn_depth=2,
    rows=64,
    turn_n=256,
    ring=4,
    ws=0,
    out="bf16",
    stored=0,
    topk=0,
    overlap="none",
    colwin_n=0,
    colwin_mode="two_phase",
    tp=0,
    pub="wg",
    prio="none",
    tail="none",
    colwin_cols="",
    p2="none",
    p2_steal="static",
    p2_aux=0,
    p2_unroll=3,
):
    if rows not in ROW_TILES or turn_n not in TURNS or ring not in RINGS:
        raise ValueError(f"rows {rows}, turn {turn_n}, ring {ring}: unsupported")
    if cols not in COLS:
        raise ValueError(f"cols {cols}: the slice width is one of {COLS}")
    if slices < 1 or inter_dim % (cols * slices):
        raise ValueError(
            f"inter_dim {inter_dim} does not split into {slices} slices of {cols} columns"
        )
    scale_cols = model_dim if out == "int16_atomic" else 0
    if lds_bytes(cols, slices, rows, turn_n, ws, scale_cols) > 160 * 1024:
        raise ValueError(f"{slices} slices of {cols} columns do not fit LDS")
    if model_dim % (2 * STEP_K):
        # Even step count: a slice's last step and the next prologue use
        # different panel buffers; the down turns pair up.
        raise ValueError(f"model_dim {model_dim} is not a multiple of {2 * STEP_K}")
    if dn_depth not in (2, 4) or (model_dim // turn_n) % down_group(slices, dn_depth):
        raise ValueError(
            f"down depth {dn_depth} does not fit {model_dim // turn_n} turns"
        )
    if tp and ws == 1:
        raise ValueError("the TP output mode publishes per tile under ws 0 or 2")
    if out not in OUTS:
        raise ValueError(f"out {out!r} not in {OUTS}")
    if out == "fp8_1x32" and (not topk or stored != topk):
        raise ValueError("fp8 partials store every slot: stored == topk")
    if out == "int16_atomic" and stored:
        raise ValueError("int16 atomics take every slot: stored 0")
    if out != "bf16" and not tp:
        raise ValueError(f"out {out} has no reduce: it needs the TP output mode")
    if (out != "bf16" or stored) and slices * cols != inter_dim:
        raise ValueError(f"out {out}: a stored row is a tile's whole sum")
    if pub not in PUBS:
        raise ValueError(f"pub {pub!r} not in {PUBS}")
    if prio not in PRIOS:
        raise ValueError(f"prio {prio!r} not in {PRIOS}")
    if prio != "none" and ws != 2:
        raise ValueError("prio raises the ws 2 down waves: it needs ws 2")
    if tail not in TAILS:
        raise ValueError(f"tail {tail!r} not in {TAILS}")
    if tail != "none" and (ws != 2 or overlap != "none"):
        raise ValueError("tail split2 runs on the ws 2 ping-pong without colwin")
    if tail != "none" and (model_dim // turn_n) % (2 * down_group(slices, dn_depth)):
        raise ValueError(f"tail split2: {model_dim // turn_n} turns do not halve")
    if overlap not in OVERLAPS or colwin_mode not in COLWIN_MODES:
        raise ValueError(f"overlap {overlap!r} / colwin_mode {colwin_mode!r}")
    if overlap == "colwin":
        if ws != 2 or not tp:
            raise ValueError("colwin runs on the ws=2 roles in the TP output mode")
        if slices * cols != inter_dim:
            raise ValueError("colwin keeps a tile's whole h: slices * 256 == I")
        if colwin_n % turn_n or colwin_n < turn_n:
            raise ValueError(f"colwin_n {colwin_n} is not a multiple of {turn_n}")
        wins = colwin_turns(model_dim, turn_n, colwin_n, colwin_cols)
        if len(wins) > MAX_WINDOWS or any(
            n % down_group(slices, dn_depth) for n in wins
        ):
            raise ValueError(f"colwin_n {colwin_n}: windows {wins} do not fit")
        if colwin_cols and (
            sum(parse_cols(colwin_cols)) != model_dim
            or any(
                c % turn_n or c > parse_cols(colwin_cols)[0]
                for c in parse_cols(colwin_cols)
            )
        ):
            raise ValueError(f"colwin_cols {colwin_cols} do not tile {model_dim}")
        if colwin_mode == "pp_paced" and (
            wins[0] != model_dim // STEP_K or slices != 1
        ):
            # One down turn of window 0 a gate/up step (pp_a = pp_b = 1).
            raise ValueError(
                f"pp_paced: window 0 is {wins[0]} turns, the steps {model_dim // STEP_K}"
            )
        if colwin_cols and colwin_mode != "pp_first" and colwin_mode != "pp_paced":
            raise ValueError("colwin_cols: window 0 runs under the ping-pong")
    if p2 not in P2_MODES or p2_steal not in P2_STEALS:
        raise ValueError(f"p2 {p2!r} / p2_steal {p2_steal!r}")
    if p2 != "none":
        if overlap != "colwin" or colwin_mode not in ("pp_first", "pp_paced"):
            raise ValueError("p2 roles follow a pp_first / pp_paced window 0")
        if out != "fp8_1x32" or pub != "wg" or prio == "b":
            raise ValueError("p2 roles: fp8 partials, pub wg, prio none / bmma")
        if not 2 <= len(colwin_turns(model_dim, turn_n, colwin_n, colwin_cols)) <= 7:
            raise ValueError("p2 roles need 2..7 windows")
        if p2_aux not in (0, 2) or p2_unroll not in (2, 3, 4):
            raise ValueError(f"p2_aux {p2_aux} / p2_unroll {p2_unroll}")
    elif p2_steal != "static" or p2_aux or p2_unroll != 3:
        raise ValueError("p2_steal / p2_aux / p2_unroll go with p2 roles")
    elif colwin_mode == "pp_paced" or colwin_cols:
        raise ValueError("pp_paced / colwin_cols run with p2 roles")


@dataclass(frozen=True)
class FmoeCfg:
    """The trace-time constants of one kernel: the launcher's Constexprs and
    everything derived from them. Plain Python, so helpers branch on it at
    trace time and unselected paths emit nothing."""

    D: int
    I: int
    cols: int
    slices: int
    grid: int
    admit: int
    dn_depth: int
    ROWS: int
    TURN_N: int
    ring: int
    stored: int
    occ: int
    ws: int
    out: str = "bf16"
    topk: int = 0
    tp: int = 0
    overlap: str = "none"
    colwin_n: int = 0
    colwin_mode: str = "two_phase"
    pub: str = "wg"
    prio: str = "none"
    tail: str = "none"
    colwin_cols: str = ""
    p2: str = "none"
    p2_steal: str = "static"
    p2_aux: int = 0
    p2_unroll: int = 3

    def __post_init__(self):
        check_config(
            self.D,
            self.I,
            self.cols,
            self.slices,
            self.dn_depth,
            self.ROWS,
            self.TURN_N,
            self.ring,
            self.ws,
            self.out,
            self.stored,
            self.topk,
            self.overlap,
            self.colwin_n,
            self.colwin_mode,
            self.tp,
            self.pub,
            self.prio,
            self.tail,
            self.colwin_cols,
            self.p2,
            self.p2_steal,
            self.p2_aux,
            self.p2_unroll,
        )
        assert self.occ in (1, 2) and self.lm["end"] * self.occ <= LDS_BYTES
        assert self.ws in (0, 1, 2) and not (self.ws and self.occ > 1), "8 waves"
        assert self.grid % 16 == 0 and self.grid % self.ps_deno == 0
        assert not self.pp or self.slices * self.n_steps * self.pp_a == (
            (self.windows[0] if self.paced else self.n_turns) * self.pp_b
        )

    @property
    def scale_cols(self):
        return self.D if self.out == "int16_atomic" else 0

    @property
    def lm(self):
        return lds_map(
            self.ROWS, self.TURN_N, self.cols, self.slices, self.ws, self.scale_cols
        )

    @property
    def pp(self):
        """Ping-pong: gate/up waves 0-3, down + output waves 4-7."""
        return self.ws == 2

    @property
    def threads(self):
        return THREADS * (2 if self.ws else 1)  # four more waves after waves 0-3

    @property
    def n_group(self):
        return down_group(self.slices, self.dn_depth)

    @property
    def ps_deno(self):
        return self.I // (self.cols * self.slices)  # column tiles per row block

    @property
    def down_limit(self):
        """Workgroups let into down at once, in grid / 16 (0: the fp8 rule).
        ws 2: down never waits on gate/up, no admission."""
        if self.pp:
            return self.grid
        if self.admit:
            return self.grid * self.admit // 16
        return (
            self.grid * (2 * self.TURN_N + self.slices * self.cols) // (8 * self.TURN_N)
        )

    @property
    def n_steps(self):
        return self.D // STEP_K

    @property
    def n_turns(self):
        return self.D // self.TURN_N

    @property
    def paced(self):
        """colwin pp_paced: one window-0 down turn a gate/up step."""
        return self.overlap == "colwin" and self.colwin_mode == "pp_paced"

    @property
    def pp_a(self):
        """ws 2: barriers a gate/up step."""
        if self.paced:
            return 1
        return pp_rates(self.slices, self.TURN_N)[0] if self.pp else 1

    @property
    def pp_b(self):
        """ws 2: barriers a down turn."""
        if self.paced:
            return 1
        return pp_rates(self.slices, self.TURN_N)[1] if self.pp else 1

    @property
    def n_pp(self):
        """ws 2: barriers a round, both roles (+1: the h handoff)."""
        if self.paced:
            return self.n_steps * self.pp_a + 1
        return self.n_turns * self.pp_b + 1

    @property
    def n_j(self):
        return self.cols // 64  # 16-column MFMA tiles per wave

    @property
    def n_pairs(self):
        return self.n_j // 2  # their 32-row scale groups

    @property
    def n_t(self):
        return self.TURN_N // 64  # 16-column down tiles per wave

    @property
    def n_groups(self):
        return self.ROWS // 16

    @property
    def rpw(self):
        return self.ROWS // 4  # relay rows (tokens) a wave merges; its DMA rows

    @property
    def n_dw(self):
        return self.TURN_N // 128  # relay dwords per row and lane

    @property
    def lpr(self):
        """Lanes a relay row in 16-byte pieces (an fp8 row is half as long)."""
        return self.TURN_N // (16 if self.out == "fp8_1x32" else 8)

    @property
    def rpi(self):
        return WAVE // self.lpr  # relay rows one 16-byte store covers

    @property
    def wide(self):
        return self.stored > 0 and "narrow" not in KO

    @property
    def n_xsb(self):
        return self.ROWS // 64  # token-scale blocks a wave DMAs per step

    @property
    def n_kb(self):
        return self.cols // 128  # 128-K down MFMAs per column slice

    @property
    def n_kq(self):
        return h_kq(self.cols, self.slices)

    @property
    def sn8_x(self):
        return self.D // 256  # 256-K scale chunks per 32-row group, D-wide

    @property
    def sn8_d(self):
        return self.I // 256  # likewise, I-wide (the down weights)

    @property
    def colwin(self):
        return self.overlap == "colwin"

    @property
    def windows(self):
        """Down turns per column window (one window of all turns without colwin)."""
        if not self.colwin:
            return [self.n_turns]
        return colwin_turns(self.D, self.TURN_N, self.colwin_n, self.colwin_cols)

    @property
    def h_tile_bytes(self):
        """One tile's h (panels, then scales) in the colwin HBM workspace."""
        return self.slices * self.lm["h_panel"] + self.lm["hs_bytes"]

    @property
    def kernel_name(self):
        name = f"fmoe_mxfp4_g1u1_silu_{self.ROWS}x{self.cols}x{self.slices}" f"_t{self.TURN_N}_r{self.ring}_d{self.D}_i{self.I}" + (
            f"_p{self.stored}" if self.stored else ""
        ) + (
            f"_o{self.occ}" if self.occ > 1 else ""
        ) + (
            "_ws" if self.ws == 1 else "_pp" if self.ws == 2 else ""
        ) + (
            f"_ko{'_'.join(sorted(KO))}_aux{AUX}" if KO or AUX >= 0 else ""
        ) + (
            f"_saux{SAUX}" if SAUX else ""
        )
        if self.prio != "none":
            name += f"_pr{self.prio.replace('_', '')}"
        if self.tail != "none":
            name += f"_tl{self.tail}"
        if self.tp:
            # Every TP knob value is in the name: FlyDSL caches by name.
            name += f"_tp_k{self.topk}_{self.out.replace('_', '')}_pub{self.pub}"
            if self.colwin:
                name += f"_cw{self.colwin_n}{self.colwin_mode.replace('_', '')}"
                if self.colwin_cols:
                    name += f"_cc{self.colwin_cols}"
            if self.p2 != "none":
                name += (
                    f"_p2{self.p2}_{self.p2_steal.replace('_', '')}"
                    f"_ax{self.p2_aux}_u{self.p2_unroll}"
                )
        return name
