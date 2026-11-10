# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Coexistence of our SDMA queues with a persistent all-CU kernel (plan E2, K2).

The host-gated prototype saw 14 SDMA engines per process stall a persistent
decode kernel. Here every rank creates ``q_per_peer`` user-mode SDMA queues per
peer (7 or 14 at 8 ranks; with ``2s`` the second queue sits on the sibling
engine, 14 engines, which reproduces the stall), then runs for ``seconds``:

- a persistent grid-barrier kernel, one 64-lane workgroup per CU, that keeps
  crossing a global barrier and records the longest gap between consecutive
  barriers (device clock), plus a bounded-wait timeout count; and
- on a second stream, the cross-rank exchange kernel (``test_xport_common``)
  putting 4 KiB / 1 MiB to every peer and validating it.

A stall is a barrier gap above ``STALL_MS``, a barrier rate ``SLOWDOWN_MAX``
below the no-queue baseline (``q_per_peer=0``), or any timeout. Gates: no stall,
zero exchange mismatches/timeouts, zero sticky transport error.

    python op_tests/multigpu_tests/tp_sdma/test_xport_coexist.py --world 8 --q-per-peer 2 \
        --seconds 60 --baseline-us 4.076
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import flydsl.compiler as flyc
import flydsl.expr as fx
import pytest
import test_xport_common as C
import torch
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import Int32, Int64, Stream
from test_xport import _have

from aiter.ops.flydsl.kernels.tp_sdma import sdma_pkt as P

# The baseline (no queues, no exchange) already shows 7-8 ms barrier gaps on this
# node (2026-11-10), so a stall is a gap of 50 ms or more, or a barrier rate more
# than 10% below the baseline's.
STALL_MS = 50.0
SLOWDOWN_MAX = 1.10
# Barrier words: [0] arrivals, [1] barriers done, [2] max gap ticks, [3] timeouts.


@flyc.jit
def _grid_barrier_loop(ctr, n_wg, ticks, out):
    tid = fx.Int32(gpu.thread_id("x"))
    bid = fx.Int32(gpu.block_id("x"))
    stop = ctr + fx.Int64(8)
    if tid == fx.Int32(0):
        t_start = P.now()
        t_last = t_start
        gap = fx.Int64(0)
        i = fx.Int64(0)
        go = fx.Int32(1)
        while go != fx.Int32(0):
            i = i + fx.Int64(1)
            fx.atomic_add(P._ptr(ctr, fx.Int64, 8), fx.Int64(1), syncscope=P.AGENT)
            target = i * fx.Int64(n_wg)
            t0 = P.now()
            cur = P.ld64(ctr)
            while cur < target:
                rocdl.s_sleep(1)
                cur = P.ld64(ctr)
                if P.now() - t0 > fx.Int64(C.BUDGET):
                    fx.atomic_add(P._ptr(out + fx.Int64(24), fx.Int64, 8), fx.Int64(1))
                    cur = target
            t = P.now()
            # The first barrier also waits for every workgroup to launch.
            if i > fx.Int64(1):
                gap = fx.max(gap, t - t_last)
            t_last = t
            # Every workgroup stops after the same barrier: WG 0 publishes it
            # before arriving at the next barrier.
            s_at = P.ld64(stop)
            if (
                (bid == fx.Int32(0))
                & (t - t_start > fx.Int64(ticks))
                & (s_at == fx.Int64(0))
            ):
                s_at = i + fx.Int64(1)
                P.st64(stop, s_at)
                fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope=P.AGENT)
            if (s_at != fx.Int64(0)) & (i >= s_at):
                go = fx.Int32(0)
        fx.atomic_max(P._ptr(out + fx.Int64(16), fx.Int64, 8), gap)
        fx.atomic_max(P._ptr(out + fx.Int64(8), fx.Int64, 8), i)


@flyc.kernel(known_block_size=[64, 1, 1])
def xport_grid_barrier(ctr: Int64, n_wg: Int32, ticks: Int64, out: Int64):
    _grid_barrier_loop(ctr, n_wg, ticks, out)


@flyc.jit
def launch_grid_barrier(
    ctr: Int64,
    n_wg: Int32,
    ticks: Int64,
    out: Int64,
    stream: Stream = Stream(None),  # noqa: B008
):
    xport_grid_barrier(ctr, n_wg, ticks, out).launch(
        grid=(n_wg, 1, 1), block=(64, 1, 1), stream=stream
    )


def _stage(rank, t0, msg):
    if rank == 0:
        print(f"    [rank0 +{time.time() - t0:6.1f}s] {msg}", flush=True)


def _worker(rank, world, port, cfg):
    import torch.distributed as dist

    t_start = time.time()
    g = C.init_dist(rank, world, port)
    sizes_l = [4096, 1 << 20]
    xport = "own_pkt" if cfg["q_per_peer"] else "none"
    r = C.Rank(
        rank,
        world,
        g,
        slot_bytes=max(sizes_l),
        q_per_peer=max(1, cfg["q_per_peer"]),
        xport=xport,
        second_engine=cfg["second_engine"],
    )
    _stage(rank, t_start, f"queues created: {r.tr.engines() if r.tr else []}")
    try:
        n_queues = len(r.tr.queues) if r.tr is not None else 0
        sizes = torch.tensor(sizes_l, dtype=torch.int32, device=r.device)
        chunk = 2000
        if r.tr is not None:
            launch = C.make_exchange(world, "atomic_pkt", q_per_peer=cfg["q_per_peer"])
            dist.barrier()
            r.run(launch, *r.exchange_args(sizes, 200))  # compile + warm
            torch.cuda.synchronize()
            _stage(
                rank,
                t_start,
                f"warm-up done: out={r.out.cpu().tolist()[:6]} hw={r.tr.hw_pointers()}",
            )
            r.out.zero_()
        n_wg = torch.cuda.get_device_properties(r.device).multi_processor_count
        bar = torch.zeros(8, dtype=torch.int64, device=r.device)
        bar_out = bar[4:]
        ctr = bar[:1]
        s_bar = torch.cuda.Stream(r.device)
        s_ex = torch.cuda.Stream(r.device)
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.time()
        with torch.cuda.stream(s_bar):
            C._run_compiled(
                launch_grid_barrier,
                Int64(int(ctr.data_ptr())),
                Int32(n_wg),
                Int64(int(cfg["seconds"] * 1e8)),
                Int64(int(bar_out.data_ptr())),
                Stream(s_bar),
            )
            bar_done = torch.cuda.Event()
            bar_done.record(s_bar)
        n_chunks = 0
        if r.tr is not None:
            # Keep two exchange launches queued until the barrier kernel ends on
            # every rank; all ranks run the same number of launches.
            prev = None
            while True:
                with torch.cuda.stream(s_ex):
                    args = list(r.exchange_args(sizes, chunk))
                    args[-1] = Stream(s_ex)
                    r.run(launch, *args)
                    ev = torch.cuda.Event()
                    ev.record(s_ex)
                n_chunks += 1
                if prev is not None:
                    prev.synchronize()
                prev = ev
                more = torch.tensor([0 if bar_done.query() else 1], dtype=torch.int32)
                dist.all_reduce(more, op=dist.ReduceOp.MIN)
                if not more.item():
                    break
        s_ex.synchronize()
        _stage(rank, t_start, f"exchange done ({n_chunks} launches)")
        t_ex = time.time() - t0
        s_bar.synchronize()
        wall = time.time() - t0
        b = bar.cpu().tolist()
        out = r.out.cpu().tolist()
        res = {
            "rank": rank,
            "queues": n_queues,
            "engines": (
                sorted({e for _, _, e in r.tr.engines()}) if r.tr is not None else []
            ),
            "barriers": b[5],
            "max_gap_ms": b[6] / 1e5,
            "barrier_timeouts": b[7],
            "us_per_barrier": 1e6 * cfg["seconds"] / max(1, b[5]),
            "exchange_epochs": out[C.O_ITERS],
            "exchange_s": t_ex,
            "mismatch": out[C.O_MISMATCH],
            "timeouts": out[C.O_FLAG_TIMEOUT] + out[C.O_ACK_TIMEOUT],
            "err": r.tr.read_err() if r.tr is not None else 0,
            "first_bad": out[C.O_FIRST_BAD],
            # (rptr, wptr) bytes per queue: rptr < wptr means the engine stopped.
            "hw": r.tr.hw_pointers() if r.tr is not None else [],
            "wall_s": wall,
            "n_wg": n_wg,
        }
        dist.barrier()
        return res
    finally:
        _stage(rank, t_start, "closing")
        r.close()
        dist.destroy_process_group()


def run(world, q_per_peer, seconds, second_engine="same"):
    ranks = C.spawn(
        _worker,
        world,
        {"q_per_peer": q_per_peer, "seconds": seconds, "second_engine": second_engine},
        timeout=2 * seconds + 120,
    )
    for res in ranks:
        assert res["barrier_timeouts"] == 0 and res["max_gap_ms"] < STALL_MS, res
        assert res["mismatch"] == 0 and res["timeouts"] == 0 and res["err"] == 0, res
    return ranks


# (2, "sibling") is a known stall (sdma_queues.SIBLING_UNSAFE): reproduce it from
# the command line with --q-per-peer 2s.
@pytest.mark.parametrize("q_per_peer,second_engine", [(1, "same"), (2, "same")])
def test_xport_coexist(q_per_peer, second_engine):
    if not _have(8):
        pytest.skip("needs 8 gfx942/gfx950 GPUs and FlyDSL")
    run(8, q_per_peer, 60, second_engine)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument(
        "--q-per-peer",
        default="0,1,2",
        help="0: no queues, no exchange (baseline); 2s: second queue on the sibling "
        "engine (a known stall, sdma_queues.SIBLING_UNSAFE; expected to FAIL)",
    )
    ap.add_argument("--seconds", type=float, default=130)
    ap.add_argument(
        "--baseline-us",
        type=float,
        default=None,
        help="us/barrier of a previous q_per_peer=0 run (to test one phase alone)",
    )
    args = ap.parse_args()
    bad = False
    base = args.baseline_us
    for qs in args.q_per_peer.split(","):
        q = int(qs[0])
        try:
            ranks = run(
                args.world, q, args.seconds, "sibling" if qs.endswith("s") else "same"
            )
            verdict = "PASS"
            rate = max(x["us_per_barrier"] for x in ranks)
            if q == 0:
                base = rate
            elif base is not None and rate > SLOWDOWN_MAX * base:
                verdict = f"FAIL barrier {rate:.2f} us vs baseline {base:.2f} us"
                bad = True
        except AssertionError as e:
            verdict = f"FAIL (stall or exchange error) {e}"
            bad = True
            ranks = None
        except (RuntimeError, TimeoutError) as e:
            verdict = f"FAIL (hang or crash) {e}"
            bad = True
            ranks = None
        if ranks and base is not None:
            verdict += (
                f" (barrier {max(x['us_per_barrier'] for x in ranks):.3f} us,"
                f" baseline {base:.3f} us)"
            )
        print(f"[{args.world} ranks] coexist q_per_peer={qs}: {verdict}", flush=True)
        if ranks:
            for res in ranks:
                print("   ", res, flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
