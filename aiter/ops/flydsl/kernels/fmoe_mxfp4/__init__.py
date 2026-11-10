# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused MXFP4 (a4w4) g1u1 silu MoE on gfx950, one persistent launch, split
into trace-time helpers (see ``fmoe_mxfp4_gfx950`` for the design notes):

- ``config``: geometry, ``check_config``, ``FmoeCfg`` (the Constexpr bundle);
- ``res.setup``: ids, buffers, LDS bases, registers and barriers of a launch;
- ``tile.tile_begin``: a tile's expert views, h buffer and loaders;
- ``gate_up.gate_up_tile`` (+ ``h_handoff``), ``down.down_tile``;
- ``output``: relay epilogues, ``make_merge`` (store / atomic / hybrid / fp8 /
  int16), ``output_tile`` (ws 1), ``drain_stores`` + ``publish_ready``;
- ``colwin``: the column-window schedules; ``sched.run_producer``: the roles;
- ``launch.launch_fmoe_mxfp4``: the ``@flyc.jit`` launcher.
"""

from .config import (
    ADMIT_WAIT,
    AUX,
    COLS,
    COLWIN_MODES,
    CTRL_OVF,
    CTRL_TARGET,
    CTRL_TILES,
    CTRL_WIN,
    KO,
    LDS_BYTES,
    OUTS,
    OVERLAPS,
    PRIOS,
    RINGS,
    ROW_TILES,
    SAUX,
    STEP_K,
    TAILS,
    THREADS,
    TURNS,
    WAVE,
    WT_BASE,
    WT_WORDS,
    FmoeCfg,
    check_config,
    colwin_turns,
    down_group,
    h_kq,
    lds_bytes,
    lds_map,
    pp_rates,
    step_plan,
)
from .launch import launch_fmoe_mxfp4

__all__ = [
    "ADMIT_WAIT",
    "AUX",
    "COLS",
    "COLWIN_MODES",
    "CTRL_OVF",
    "CTRL_TARGET",
    "CTRL_TILES",
    "CTRL_WIN",
    "KO",
    "LDS_BYTES",
    "OUTS",
    "OVERLAPS",
    "PRIOS",
    "RINGS",
    "ROW_TILES",
    "SAUX",
    "STEP_K",
    "TAILS",
    "THREADS",
    "TURNS",
    "WAVE",
    "WT_BASE",
    "WT_WORDS",
    "FmoeCfg",
    "check_config",
    "colwin_turns",
    "down_group",
    "h_kq",
    "launch_fmoe_mxfp4",
    "lds_bytes",
    "lds_map",
    "pp_rates",
    "step_plan",
]
