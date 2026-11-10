# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Staged, greedy tuning of the TP MXFP4 MoE layer (plan section 8.3).

Each stage is one short multi-GPU run (run it inside its own gpu-launch lease)
of ``op_tests/multigpu_tests/tp_sdma/bench_layer.py`` arms derived from the
previous stages' winners, kept in a JSON state file per (shape, T, TP):

1. transport: ``signal`` x ``issuer``, ``q_per_peer=2``, plus ``host_gated``
   (eager only, never picked) and ``cu_direct`` controls;
2. producer x output: ``prod`` x ``out`` x ``p_dtype`` x ``stored`` (illegal
   combinations for the shape/TP are skipped), plus producer-only arms (K5);
3. overlap: ``seg_split`` (``overlap=none`` is u1) for the top 2 of stage 2,
   plus one ``cmb_ctas=32`` control;
4. epilogue and launch: ``epi`` x ``epi_out`` for the top 2 of stage 3
   (+ ``stock_mx``), and ``fuse=1`` with ``cmb_start`` after_barrier / idle_wg;
5. cross-check: top 3 producers x top 3 segment splits x the best epilogue.

``--write`` (no GPU) puts the stage-5 winner (``epi_out=bf16``) of every state
file into the tuned CSV that ``tp_sdma.layer.pick_config`` reads.

Usage::

    python -m aiter.ops.flydsl.tp_sdma.tune --tp 8 --shape ds -T 16384 \
        --stage 1 --state S.json
    ...
    python -m aiter.ops.flydsl.tp_sdma.tune --write S1.json S2.json [--csv path]

(Run it with ``-m``: this directory holds a ``types.py`` that would shadow the
standard library if the file were run as a script.)

Set a fresh ``FLYDSL_RUNTIME_CACHE_DIR`` per sweep (the run script's CACHE).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from aiter.ops.flydsl.tp_sdma.knobs import TpMoeKnobs
from aiter.ops.flydsl.tp_sdma.layer import TUNED_CSV, check_layer_knobs, write_tuned

# The bench harness (spawned rank workers import it by name too).
_BENCH_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        *[".."] * 4,
        "op_tests",
        "multigpu_tests",
        "tp_sdma",
    )
)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

SHAPES = {"ds": (256, 8, 7168), "q38": (512, 10, 8192)}
I_FULL = 2048
LOSSY = {"p_dtype": "fp8_1x32", "out": "int16_atomic"}


def arm(cfg: dict) -> str:
    items = ",".join(f"{k}={v}" for k, v in sorted(cfg.items()) if v is not None)
    return f"ours:{items}"


def legal(cfg: dict, shape: str, tp: int) -> bool:
    _E, k, D = SHAPES[shape]
    kv = {k2: v for k2, v in cfg.items() if k2 != "stored"}
    try:
        check_layer_knobs(
            TpMoeKnobs(**kv),
            model_dim=D,
            inter_dim=I_FULL // tp,
            topk=k,
            stored=cfg.get("stored"),
        )
    except ValueError:
        return False
    return True


def ranked(rows, arms, eager_ok=False):
    """Arm configs of ``arms`` sorted by median (errors and host_gated dropped)."""
    by = {r["arm"]: r for r in rows if "median_us" in r}
    out = []
    for a, cfg in arms.items():
        if a not in by:
            continue
        if not eager_ok and cfg.get("xport") == "host_gated":
            continue
        out.append((by[a]["median_us"], cfg))
    return [c for _, c in sorted(out, key=lambda x: x[0])]


def stage_arms(stage: int, state: dict, shape: str, tp: int) -> dict:
    _E, k, _D = SHAPES[shape]
    S = state["stages"]
    base = {"prod": "aiter", "xport": "own_pkt", "epi": "inline_seg"}
    if stage == 1:
        cands = []
        for sig in ("flag_copy", "atomic_pkt"):
            for iss in ("last_arriver", "one_wave"):
                cands.append({**base, "signal": sig, "issuer": iss})
        cands.append({**base, "q_per_peer": 2})
        cands.append({**base, "xport": "host_gated"})
        cands.append({**base, "xport": "cu_direct"})
    elif stage == 2:
        tr = S["1"]["best"]
        tkeys = {
            kk: tr[kk] for kk in ("xport", "signal", "issuer", "q_per_peer") if kk in tr
        }
        b = {**base, **tkeys}
        cands = [
            {**b, "prod": "aiter"},
            {**b, "prod": "ours"},
            {**b, "prod": "ours", "stored": k - 2},
            {**b, "prod": "ours", "stored": k - 4},
            {**b, "prod": "ours", "p_dtype": "fp8_1x32"},
            {**b, "prod": "ours", "out": "int16_atomic"},
            {**b, "prod": "ours", "pub": "tile"},
        ]
    elif stage == 3:
        top = S["2"]["top"][:2]
        cands = []
        for c in top:
            cands.append({**c, "overlap": "none"})
            for ss in ("u2", "d3", "u4", "d4"):
                cands.append({**c, "overlap": "rowseg", "seg_split": ss})
        cands.append({**top[0], "cmb_ctas": 32})
    elif stage == 4:
        top = S["3"]["top"][:2]
        cands = []
        for c in top:
            for epi in ("inline_seg", "separate"):
                for eo in ("bf16", "mxfp4"):
                    cands.append({**c, "epi": epi, "epi_out": eo})
        # One launch (fuse=1, our producer only) vs two (K6).
        for c in top:
            for cs in ("after_barrier", "idle_wg"):
                cands.append({**c, "epi": "inline_seg", "fuse": 1, "cmb_start": cs})
    elif stage == 5:
        prods = S["2"]["top"][:3]
        segs = []
        for c in S["3"]["top"]:
            sv = (c.get("overlap", "rowseg"), c.get("seg_split", "u2"))
            if sv not in segs:
                segs.append(sv)
        epi = S["4"]["best_bf16"]
        launches = [{}]
        if epi.get("fuse") == 1:
            launches.append({"fuse": 1, "cmb_start": epi.get("cmb_start")})
        cands = []
        for p in prods:
            for ov, ss in segs[:3]:
                for ln in launches:
                    cands.append(
                        {
                            **p,
                            "overlap": ov,
                            "seg_split": ss,
                            "epi": epi.get("epi", "inline_seg"),
                            "epi_out": "bf16",
                            **ln,
                        }
                    )
    else:
        raise ValueError(f"stage {stage}")
    out = {}
    for c in cands:
        c = {kk: v for kk, v in c.items() if v is not None}
        if c.get("overlap") == "none":
            c.pop("seg_split", None)
        if legal(c, shape, tp):
            out[arm(c)] = c
    return out


def stock_arms(stage: int) -> list:
    if stage == 2:
        return ["stock", "stock_moe", "stock_ar"]
    if stage == 4:
        return ["stock", "stock_mx"]
    return ["stock"]


def prod_arms(stage: int, state: dict, shape: str, tp: int) -> list:
    if stage != 2:
        return []
    out = ["prod:prod=aiter", "prod:prod=ours"]
    if legal({"prod": "ours", "p_dtype": "fp8_1x32"}, shape, tp):
        out.append("prod:p_dtype=fp8_1x32,prod=ours")
    return out


def record(stage: int, state: dict, arms: dict, rows: list) -> None:
    order = ranked(rows, arms)
    st = {"arms": arms, "rows": rows, "top": order[:3]}
    st["best"] = order[0] if order else None
    if stage == 4:
        bf = [c for c in order if c.get("epi_out", "bf16") == "bf16"]
        mx = [c for c in order if c.get("epi_out") == "mxfp4"]
        st["best_bf16"] = bf[0] if bf else {}
        st["best_mxfp4"] = mx[0] if mx else {}
    if stage == 2:
        # Lossless winners separately (fp8 / int16 need the eval gate).
        exact = [c for c in order if not any(c.get(kk) == v for kk, v in LOSSY.items())]
        st["top_exact"] = exact[:3]
    state["stages"][str(stage)] = st


def run_stage(args) -> int:
    import bench_layer as bl

    state = {"shape": args.shape, "T": args.T, "tp": args.tp, "stages": {}}
    if os.path.exists(args.state):
        with open(args.state) as fh:
            state = json.load(fh)
    arms = stage_arms(args.stage, state, args.shape, args.tp)
    names = stock_arms(args.stage) + prod_arms(args.stage, state, args.shape, args.tp)
    names += list(arms)
    print(f"[tune] stage {args.stage}: {len(names)} arms", flush=True)
    rows, errs = bl.run(
        args.tp, args.shape, args.T, names, args.rounds, args.iters, args.graph
    )
    mode = "graph" if args.graph else "eager"
    bl.print_rows(f"{args.shape} T{args.T} TP{args.tp} stage {args.stage} {mode}", rows)
    record(args.stage, state, arms, rows)
    state["stages"][str(args.stage)]["errors"] = errs
    state["stages"][str(args.stage)]["mode"] = mode
    with open(args.state, "w") as fh:
        json.dump(state, fh, indent=1)
    best = state["stages"][str(args.stage)]["best"]
    print(f"[tune] stage {args.stage} best: {arm(best) if best else None}")
    for e in errs:
        print("ERROR", e)
    return 1 if errs else 0


def _row(st: dict, best: dict, by: dict) -> dict:
    E, k, D = SHAPES[st["shape"]]
    kn = TpMoeKnobs(**{kk: v for kk, v in best.items() if kk != "stored"})
    name = next(a for a in by if a.startswith("ours:") and _same(a, best))
    return {
        "experts": E,
        "topk": k,
        "model_dim": D,
        "inter_dim": I_FULL // st["tp"],
        "tp": st["tp"],
        "tokens": st["T"],
        **kn.asdict(),
        "stored": best.get("stored", ""),
        "layer_us": f"{by[name]['median_us']:.1f}",
        "stock_us": f"{by['stock']['median_us']:.1f}" if "stock" in by else "",
        "lossy": int(any(best.get(kk) == v for kk, v in LOSSY.items())),
    }


def _state_from_bench(path: str) -> dict:
    """A bench_layer ``-o`` JSON as a stage-5 state (T buckets timed with a
    fixed arm list instead of the full staged pass)."""
    import bench_layer as bl

    with open(path) as fh:
        b = json.load(fh)
    a = b["args"]
    arms = {}
    for r in b["rows"]:
        kind, kv, stored = bl.parse_arm(r["arm"])
        if kind == "ours":
            arms[r["arm"]] = {**kv, **({"stored": stored} if stored else {})}
    s5 = {"rows": b["rows"], "arms": arms}
    return {"shape": a["shape"], "T": a["T"], "tp": a["tp"], "stages": {"5": s5}}


def _same(name: str, cfg: dict) -> bool:
    import bench_layer as bl

    _, kv, stored = bl.parse_arm(name)
    want = {kk: v for kk, v in cfg.items() if kk != "stored"}
    return TpMoeKnobs(**kv) == TpMoeKnobs(**want) and stored == cfg.get("stored")


def write(states, csv_path) -> None:
    """The best lossless and the best lossy stage-5 config of every state
    (tune state files, or bench_layer ``-o`` JSONs)."""
    rows = []
    for path in states:
        with open(path) as fh:
            st = json.load(fh)
        if "stages" not in st:
            st = _state_from_bench(path)
        s5 = st["stages"].get("5")
        if not s5 or not s5.get("rows"):
            print(f"[tune] {path}: no stage-5 winner, skipped")
            continue
        by = {r["arm"]: r for r in s5["rows"] if "median_us" in r}
        order = ranked(s5["rows"], s5["arms"])
        exact = [c for c in order if not any(c.get(kk) == v for kk, v in LOSSY.items())]
        lossy = [c for c in order if c not in exact]
        for best in [*exact[:1], *lossy[:1]]:
            rows.append(_row(st, best, by))
            print(
                f"[tune] {path}: T{st['T']} {arm(best)} {rows[-1]['layer_us']} us "
                f"(stock {rows[-1]['stock_us']})"
            )
    if rows:
        write_tuned(rows, csv_path)
        print(f"[tune] wrote {len(rows)} rows to {csv_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--shape", choices=list(SHAPES), default="ds")
    ap.add_argument("-T", type=int, default=16384)
    ap.add_argument("--stage", type=int, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--state", default=None)
    ap.add_argument("--rounds", type=int, default=11)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--list", action="store_true", help="print the stage's arms")
    ap.add_argument("--precompile", action="store_true", help="one GPU, no timing")
    ap.add_argument(
        "--eager", dest="graph", action="store_false", help="time eager calls"
    )
    ap.add_argument("--write", nargs="*", help="state files -> tuned CSV")
    ap.add_argument("--csv", default=TUNED_CSV)
    args = ap.parse_args()
    if args.write is not None:
        write(args.write, args.csv)
        return
    if args.precompile:
        # One GPU: compile the stage's producers and combine kernels into the
        # sweep's cache, so the multi-GPU lease only times.
        import test_layer as tl

        state = {"stages": {}}
        if args.state and os.path.exists(args.state):
            with open(args.state) as fh:
                state = json.load(fh)
        cases = []
        for cfg in stage_arms(args.stage, state, args.shape, args.tp).values():
            kv = {kk: v for kk, v in cfg.items() if kk != "stored"}
            cases.append(
                {
                    "knobs": kv,
                    "shape": args.shape,
                    "T": args.T,
                    "stored": cfg.get("stored"),
                    "gemma": False,
                }
            )
        tl.precompile(cases, [args.tp])
        return
    if args.list:
        state = {"stages": {}}
        if args.state and os.path.exists(args.state):
            with open(args.state) as fh:
                state = json.load(fh)
        for a in stage_arms(args.stage, state, args.shape, args.tp):
            print(a)
        return
    sys.exit(run_stage(args))


if __name__ == "__main__":
    main()
