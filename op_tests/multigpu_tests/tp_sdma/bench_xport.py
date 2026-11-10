# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Microbenchmarks of the SDMA transports (plan E1/E2).

Sections (all timed on the device with ``s_memtime`` / ``s_memrealtime``):

- ``issue``: cycles per ``put_own_pkt_lane`` in the issuing lane, one peer
  (lane 0) and all peers at once (one lane per peer), for each signal, multi-
  vs single-producer, with and without the L2 write-back. host_gated: the
  device cost is one store; the host ``arm`` time is reported instead.
- ``lat``: rank 0 puts 4 B + flag to rank 1, rank 1 acks with a CU store,
  repeated. ``one_way = rtt - cu_one_way``, with ``cu_one_way`` from the same
  ping-pong done with CU stores both ways (``kind=cu``).
- ``bw``: every rank puts ``nbytes`` to every peer (``all``) or to its partner
  ``rank ^ 1`` (``pair``), ``reps`` times back to back, then waits for the last
  incoming flag. Reported per rank: aggregate send GB/s and GB/s per peer.

    python op_tests/multigpu_tests/tp_sdma/bench_xport.py --world 2 --sections issue,lat,bw
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import flydsl.compiler as flyc
import flydsl.expr as fx
import test_xport_common as C
import torch
from flydsl.expr import gpu
from flydsl.expr.typing import Int32, Int64, Stream

from aiter.ops.flydsl.kernels.tp_sdma import sdma_pkt as P
from aiter.ops.flydsl.kernels.tp_sdma import xport_sdma as X

BW_SIZES = [64 << 10, 1 << 20, 2 << 20, 4 << 20, 8 << 20, 16 << 20]
HG_GATES = 8


def _tab(addr, i):
    return P.ld64(fx.Int64(addr) + fx.Int64(i) * fx.Int64(8))


def _put(kind, signal, mp, wb, xh, p, src, dst, nbytes, flag, e, k):
    if kind == "own_pkt":
        X.put_own_pkt_lane(
            xh, p, src, dst, nbytes, flag, e, signal=signal, mp=mp, wb=wb
        )
    elif kind == "host_gated":
        X.put_host_gated_lane(xh, p, k=k)
    else:  # cu: flag only (latency reference)
        P.st64(flag, e, P.SYS, fx.AtomicOrdering.Release)


# --- issue cost ----------------------------------------------------------------


def make_issue(signal, mp, wb, all_peers):
    @flyc.jit
    def _body(xh, rank, world, src, peer_inbox, peer_ctl, slot, n, cyc, e0):
        lane = fx.Int32(gpu.thread_id("x")) & fx.Int32(63)
        tgt = (rank + fx.Int32(1)) % world
        act = lane == fx.Int32(0)
        p = tgt
        if fx.const_expr(all_peers):
            act = (lane < world) & (lane != rank)
            p = lane
        if act:
            dst = _tab(peer_inbox, p) + fx.Int64(rank) * fx.Int64(2) * slot
            flag = _tab(peer_ctl, p) + fx.Int64(rank) * fx.Int64(8)
            for i in range(fx.Int32(0), n, fx.Int32(1)):
                c0 = P.memtime()
                X.put_own_pkt_lane(
                    xh,
                    p,
                    src,
                    dst,
                    fx.Int64(4),
                    flag,
                    e0 + fx.Int64(i),
                    signal=signal,
                    mp=mp,
                    wb=wb,
                )
                c1 = P.memtime()
                P.st64_plain(
                    cyc + (fx.Int64(i) * fx.Int64(64) + fx.Int64(lane)) * fx.Int64(8),
                    c1 - c0,
                )
        X.quiet_own_pkt(xh, 16)

    @flyc.kernel(known_block_size=[64, 1, 1])
    def xport_issue(
        xh: Int64,
        rank: Int32,
        world: Int32,
        src: Int64,
        peer_inbox: Int64,
        peer_ctl: Int64,
        slot: Int64,
        n: Int32,
        cyc: Int64,
        e0: Int64,
    ):
        _body(xh, rank, world, src, peer_inbox, peer_ctl, slot, n, cyc, e0)

    @flyc.jit
    def launch(
        xh: Int64,
        rank: Int32,
        world: Int32,
        src: Int64,
        peer_inbox: Int64,
        peer_ctl: Int64,
        slot: Int64,
        n: Int32,
        cyc: Int64,
        e0: Int64,
        stream: Stream = Stream(None),  # noqa: B008
    ):
        xport_issue(
            xh, rank, world, src, peer_inbox, peer_ctl, slot, n, cyc, e0
        ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    launch.func.__name__ = f"xport_issue_{signal.replace('_', '')}_mp{int(mp)}_wb{int(wb)}_all{int(all_peers)}"
    return launch


# --- bandwidth -------------------------------------------------------------------


def make_bw(kind, signal):
    @flyc.jit
    def _body(
        xh,
        rank,
        world,
        pair,
        src,
        peer_inbox,
        peer_ctl,
        ctl,
        slot,
        nbytes,
        reps,
        epoch_ptr,
        out,
    ):
        lane = fx.Int32(gpu.thread_id("x")) & fx.Int32(63)
        act = (
            (lane < world)
            & (lane != rank)
            & ((pair == fx.Int32(0)) | (lane == (rank ^ fx.Int32(1))))
        )
        e0 = P.ld64(epoch_ptr)
        # Start together: every active lane tells its peer it is running and waits
        # for the peer's word, so launch skew between ranks is not timed.
        if act:
            ready = (
                _tab(peer_ctl, lane)
                + fx.Int64(C.ACK_OFF)
                + fx.Int64(rank) * fx.Int64(8)
            )
            P.st64(ready, e0, P.SYS, fx.AtomicOrdering.Release)
            P.wait_ge64(
                ctl + fx.Int64(C.ACK_OFF) + fx.Int64(lane) * fx.Int64(8),
                e0,
                C.BUDGET,
                out + fx.Int64(8 * 15),
            )
        t0 = P.now()
        if act:
            dst = _tab(peer_inbox, lane) + fx.Int64(rank) * fx.Int64(2) * slot
            flag = _tab(peer_ctl, lane) + fx.Int64(rank) * fx.Int64(8)
            for r in range(fx.Int32(0), reps, fx.Int32(1)):
                _put(
                    kind,
                    signal,
                    True,
                    True,
                    xh,
                    lane,
                    src,
                    dst,
                    nbytes,
                    flag,
                    e0 + fx.Int64(r),
                    fx.Int64(r),
                )
            P.wait_ge64(
                ctl + fx.Int64(lane) * fx.Int64(8),
                e0 + fx.Int64(reps) - fx.Int64(1),
                C.BUDGET,
                out + fx.Int64(8 * 15),
            )
        t1 = P.now()
        if lane == fx.Int32(0):
            P.st64_plain(out, t1 - t0)
            P.st64_plain(epoch_ptr, e0 + fx.Int64(reps))

    @flyc.kernel(known_block_size=[64, 1, 1])
    def xport_bw(
        xh: Int64,
        rank: Int32,
        world: Int32,
        pair: Int32,
        src: Int64,
        peer_inbox: Int64,
        peer_ctl: Int64,
        ctl: Int64,
        slot: Int64,
        nbytes: Int64,
        reps: Int32,
        epoch_ptr: Int64,
        out: Int64,
    ):
        _body(
            xh,
            rank,
            world,
            pair,
            src,
            peer_inbox,
            peer_ctl,
            ctl,
            slot,
            nbytes,
            reps,
            epoch_ptr,
            out,
        )

    @flyc.jit
    def launch(
        xh: Int64,
        rank: Int32,
        world: Int32,
        pair: Int32,
        src: Int64,
        peer_inbox: Int64,
        peer_ctl: Int64,
        ctl: Int64,
        slot: Int64,
        nbytes: Int64,
        reps: Int32,
        epoch_ptr: Int64,
        out: Int64,
        stream: Stream = Stream(None),  # noqa: B008
    ):
        xport_bw(
            xh,
            rank,
            world,
            pair,
            src,
            peer_inbox,
            peer_ctl,
            ctl,
            slot,
            nbytes,
            reps,
            epoch_ptr,
            out,
        ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    launch.func.__name__ = f"xport_bw_{kind.replace('_', '')}_{signal.replace('_', '')}"
    return launch


# --- latency (ping-pong with a CU ack) --------------------------------------------


def make_lat(kind, signal):
    @flyc.jit
    def _body(
        xh,
        rank,
        src,
        dst,
        flag_remote,
        flag_local,
        ack_remote,
        ack_local,
        nbytes,
        reps,
        epoch_ptr,
        out,
    ):
        lane = fx.Int32(gpu.thread_id("x")) & fx.Int32(63)
        e0 = P.ld64(epoch_ptr)
        if lane == fx.Int32(0):
            acc = fx.Int64(0)
            for r in range(fx.Int32(0), reps, fx.Int32(1)):
                e = e0 + fx.Int64(r)
                if rank == fx.Int32(0):
                    t0 = P.now()
                    _put(
                        kind,
                        signal,
                        True,
                        True,
                        xh,
                        fx.Int32(1),
                        src,
                        dst,
                        nbytes,
                        flag_remote,
                        e,
                        fx.Int64(r),
                    )
                    P.wait_ge64(ack_local, e, C.BUDGET, out + fx.Int64(8 * 15))
                    acc = acc + (P.now() - t0)
                else:
                    P.wait_ge64(flag_local, e, C.BUDGET, out + fx.Int64(8 * 15))
                    P.st64(ack_remote, e, P.SYS, fx.AtomicOrdering.Release)
            P.st64_plain(out, acc)
            P.st64_plain(epoch_ptr, e0 + fx.Int64(reps))

    @flyc.kernel(known_block_size=[64, 1, 1])
    def xport_lat(
        xh: Int64,
        rank: Int32,
        src: Int64,
        dst: Int64,
        flag_remote: Int64,
        flag_local: Int64,
        ack_remote: Int64,
        ack_local: Int64,
        nbytes: Int64,
        reps: Int32,
        epoch_ptr: Int64,
        out: Int64,
    ):
        _body(
            xh,
            rank,
            src,
            dst,
            flag_remote,
            flag_local,
            ack_remote,
            ack_local,
            nbytes,
            reps,
            epoch_ptr,
            out,
        )

    @flyc.jit
    def launch(
        xh: Int64,
        rank: Int32,
        src: Int64,
        dst: Int64,
        flag_remote: Int64,
        flag_local: Int64,
        ack_remote: Int64,
        ack_local: Int64,
        nbytes: Int64,
        reps: Int32,
        epoch_ptr: Int64,
        out: Int64,
        stream: Stream = Stream(None),  # noqa: B008
    ):
        xport_lat(
            xh,
            rank,
            src,
            dst,
            flag_remote,
            flag_local,
            ack_remote,
            ack_local,
            nbytes,
            reps,
            epoch_ptr,
            out,
        ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    launch.func.__name__ = (
        f"xport_lat_{kind.replace('_', '')}_{signal.replace('_', '')}"
    )
    return launch


# --- per-rank workers -------------------------------------------------------------


def _hg_arm(r, plan_peers, nbytes, e0, reps, flag_off=0):
    """Arm host_gated gates 0..reps-1 for the given peers."""
    src = int(r.src.data_ptr())
    for k in range(reps):
        plan = {}
        for p in plan_peers:
            dst = r.peer_inbox_list[p] + r.rank * 2 * r.slot
            flag = r.peer_ctl_list[p] + 8 * r.rank + flag_off
            plan[p] = ([(src, dst, nbytes)] if nbytes else [], flag, e0 + k)
        r.tr.arm(k, plan)


def _sync_epoch(r, dist):
    """All ranks continue from the same epoch (sections advance them unevenly)."""
    e = r.epoch.cpu()
    dist.all_reduce(e, op=dist.ReduceOp.MAX)
    r.epoch.copy_(e)
    torch.cuda.synchronize()


def _section_issue(r, world, dist, rows):
    n = 512
    cyc = torch.zeros(n * 64, dtype=torch.int64, device=r.device)
    # Flags written here carry epochs too: start at the shared epoch and leave
    # r.epoch past the last one, or later waits would pass on stale flags.
    _sync_epoch(r, dist)
    e0 = [int(r.epoch.item())]
    for signal in X.SIGNALS:
        for mp in (True, False):
            for wb in (True, False):
                for all_peers in (False, True):
                    if all_peers and world == 2:
                        continue
                    launch = make_issue(signal, mp, wb, all_peers)
                    args = lambda: (
                        Int64(r.xh),
                        Int32(r.rank),
                        Int32(world),
                        Int64(int(r.src.data_ptr())),
                        Int64(int(r.peer_inbox.data_ptr())),
                        Int64(int(r.peer_ctl.data_ptr())),
                        Int64(r.slot),
                        Int32(n),
                        Int64(int(cyc.data_ptr())),
                        Int64(e0[0]),
                        r.stream(),
                    )
                    for _ in range(2):  # warm (compile) + measured
                        dist.barrier()
                        r.run(launch, *args())
                        torch.cuda.synchronize()
                        e0[0] += n
                    c = cyc.view(n, 64).cpu()
                    lanes = (
                        [p for p in range(world) if p != r.rank] if all_peers else [0]
                    )
                    vals = [int(c[i, lanes[0]]) for i in range(16, n)]
                    rows.append(
                        {
                            "section": "issue",
                            "rank": r.rank,
                            "signal": signal,
                            "mp": mp,
                            "wb": wb,
                            "lanes": len(lanes),
                            "median_cyc": statistics.median(vals),
                            "p10_cyc": sorted(vals)[len(vals) // 10],
                            "p90_cyc": sorted(vals)[9 * len(vals) // 10],
                            "err": r.tr.read_err(),
                        }
                    )
    r.epoch.fill_(e0[0])
    _sync_epoch(r, dist)


def _section_lat(r, world, dist, rows, kinds):
    reps_total = 400
    peer = 1 - r.rank if r.rank < 2 else None
    for kind, signal in kinds:
        launch = make_lat(kind if kind != "cu" else "cu", signal)
        accs = []
        timeouts = 0
        for it in range(3 if kind == "host_gated" else 2):
            reps = HG_GATES if kind == "host_gated" else reps_total
            loops = (reps_total // HG_GATES) if kind == "host_gated" else 1
            acc = 0
            for _ in range(loops):
                _sync_epoch(r, dist)
                r.out.zero_()
                e0 = int(r.epoch.item())
                if kind == "host_gated" and r.rank == 0:
                    _hg_arm(r, [1], 4, e0, reps)
                dist.barrier()
                if peer is not None:
                    flag_remote = r.peer_ctl_list[peer] + 8 * r.rank
                    ack_remote = r.peer_ctl_list[peer] + C.ACK_OFF + 8 * r.rank
                    flag_local = r.ctl + 8 * peer
                    ack_local = r.ctl + C.ACK_OFF + 8 * peer
                    xh = r.xh if kind != "cu" else 0
                    r.run(
                        launch,
                        Int64(xh),
                        Int32(r.rank),
                        Int64(int(r.src.data_ptr())),
                        Int64(r.peer_inbox_list[peer] + r.rank * 2 * r.slot),
                        Int64(flag_remote),
                        Int64(flag_local),
                        Int64(ack_remote),
                        Int64(ack_local),
                        Int64(4),
                        Int32(reps),
                        Int64(int(r.epoch.data_ptr())),
                        Int64(int(r.out.data_ptr())),
                        r.stream(),
                    )
                torch.cuda.synchronize()
                if kind == "host_gated" and r.rank == 0:
                    r.tr.wait_idle()
                acc += int(r.out[0].item())
                timeouts += int(r.out[15].item() != 0)
            accs.append(acc / reps_total / 100.0)
        t = torch.tensor([timeouts])
        dist.all_reduce(t)
        timeouts = int(t.item())
        # Keep epochs of both ranks equal: both ran the same reps.
        if r.rank == 0:
            rows.append(
                {
                    "section": "lat",
                    "kind": kind,
                    "signal": signal,
                    "rtt_us": accs[-1],
                    "rtt_all": accs,
                    "timeouts": timeouts,
                }
            )


def _section_bw(r, world, dist, rows, kinds, sizes, pair):
    reps_own = 16
    for kind, signal in kinds:
        launch = make_bw(kind, signal)
        for nbytes in sizes:
            reps = HG_GATES if kind == "host_gated" else reps_own
            peers = [
                p for p in range(world) if p != r.rank and (not pair or p == r.rank ^ 1)
            ]
            res = []
            timeouts = 0
            for it in range(3):
                _sync_epoch(r, dist)
                r.out.zero_()
                e0 = int(r.epoch.item())
                if kind == "host_gated":
                    _hg_arm(r, peers, nbytes, e0, reps)
                dist.barrier()
                r.run(
                    launch,
                    Int64(r.xh),
                    Int32(r.rank),
                    Int32(world),
                    Int32(int(pair)),
                    Int64(int(r.src.data_ptr())),
                    Int64(int(r.peer_inbox.data_ptr())),
                    Int64(int(r.peer_ctl.data_ptr())),
                    Int64(r.ctl),
                    Int64(r.slot),
                    Int64(nbytes),
                    Int32(reps),
                    Int64(int(r.epoch.data_ptr())),
                    Int64(int(r.out.data_ptr())),
                    r.stream(),
                )
                torch.cuda.synchronize()
                if kind == "host_gated":
                    r.tr.wait_idle()
                us = int(r.out[0].item()) / 100.0
                timeouts += int(r.out[15].item() != 0)
                res.append(us)
            us = min(res[1:])
            gbs = len(peers) * nbytes * reps / (us * 1e-6) / 1e9
            rows.append(
                {
                    "section": "bw",
                    "rank": r.rank,
                    "kind": kind,
                    "signal": signal,
                    "pair": pair,
                    "nbytes": nbytes,
                    "peers": len(peers),
                    "reps": reps,
                    "us": us,
                    "agg_gbs": gbs,
                    "per_peer_gbs": gbs / len(peers),
                    "err": r.tr.read_err(),
                    "timeouts": timeouts,
                }
            )


def _worker(rank, world, port, cfg):
    import torch.distributed as dist

    g = C.init_dist(rank, world, port)
    rows = []
    for xport in cfg["xports"]:
        r = C.Rank(rank, world, g, slot_bytes=max(BW_SIZES), xport=xport)
        try:
            r.src.copy_(torch.arange(r.src.numel(), dtype=torch.int32, device=r.device))
            torch.cuda.synchronize()
            if xport == "own_pkt":
                if "issue" in cfg["sections"]:
                    _section_issue(r, world, dist, rows)
                kinds = [("own_pkt", s) for s in X.SIGNALS] + [("cu", "atomic_pkt")]
            else:
                kinds = [("host_gated", "flag_copy")]
                if "issue" in cfg["sections"]:
                    rows.append({"section": "issue_host", "rank": rank})
            if "lat" in cfg["sections"]:
                _section_lat(r, world, dist, rows, kinds)
            if "bw" in cfg["sections"]:
                bk = [k for k in kinds if k[0] != "cu"]
                _section_bw(r, world, dist, rows, bk, cfg["sizes"], pair=False)
                if world > 2 and cfg["pair"]:
                    _section_bw(r, world, dist, rows, bk, cfg["sizes"], pair=True)
            if xport == "host_gated" and r.tr.issue_s:
                n_peers = world - 1
                rows.append(
                    {
                        "section": "host_arm",
                        "rank": rank,
                        "median_us_per_gate": 1e6 * statistics.median(r.tr.issue_s),
                        "note": f"one gate = data + flag copy to up to {n_peers} peers",
                    }
                )
            dist.barrier()
        finally:
            r.close()
    dist.destroy_process_group()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--sections", default="issue,lat,bw")
    ap.add_argument("--xports", default="own_pkt,host_gated")
    ap.add_argument("--sizes", default=",".join(str(s) for s in BW_SIZES))
    ap.add_argument("--json", default=None)
    ap.add_argument(
        "--pair",
        action="store_true",
        help="also run the rank^1 pair mode at world > 2 (world 2 already measures one link)",
    )
    args = ap.parse_args()
    cfg = {
        "pair": args.pair,
        "sections": args.sections.split(","),
        "xports": args.xports.split(","),
        "sizes": [int(s) for s in args.sizes.split(",")],
    }
    t0 = time.time()
    ranks = C.spawn(_worker, args.world, cfg)
    rows = [row for rr in ranks for row in rr]
    clk = 100.0  # s_memrealtime MHz
    del clk
    for row in rows:
        if row["section"] == "issue" and row["rank"] == 0:
            print(
                f"issue  signal={row['signal']:10s} mp={int(row['mp'])} wb={int(row['wb'])} lanes={row['lanes']}: "
                f"median {row['median_cyc']:.0f} cyc (p10 {row['p10_cyc']}, p90 {row['p90_cyc']}) err={row['err']}"
            )
    cu = [row for row in rows if row["section"] == "lat" and row["kind"] == "cu"]
    cu_ow = cu[0]["rtt_us"] / 2 if cu else 0.0
    for row in rows:
        if row["section"] == "lat":
            ow = row["rtt_us"] - cu_ow if row["kind"] != "cu" else row["rtt_us"] / 2
            print(
                f"lat    {row['kind']:10s} {row['signal']:10s}: rtt {row['rtt_us']:.2f} us -> one-way {ow:.2f} us ({row['rtt_all']}) timeouts={row['timeouts']}"
            )
    for row in rows:
        if row["section"] == "host_arm" and row["rank"] == 0:
            print(
                f"host_gated arm: {row['median_us_per_gate']:.1f} us per gate ({row['note']})"
            )
    for pair in (False, True):
        for kind in ("own_pkt", "host_gated"):
            for sig in X.SIGNALS:
                sel = [
                    row
                    for row in rows
                    if row["section"] == "bw"
                    and row["pair"] == pair
                    and row["kind"] == kind
                    and row["signal"] == sig
                ]
                for nbytes in cfg["sizes"]:
                    rr = [row for row in sel if row["nbytes"] == nbytes]
                    if not rr:
                        continue
                    agg = [row["agg_gbs"] for row in rr]
                    print(
                        f"bw     {'pair' if pair else 'all '} {kind:10s} {sig:10s} {nbytes >> 10:6d} KiB/peer x{rr[0]['peers']}: "
                        f"agg/rank min {min(agg):6.1f} med {statistics.median(agg):6.1f} GB/s, per peer {statistics.median(agg) / rr[0]['peers']:5.1f} GB/s, "
                        f"err={max(row['err'] for row in rr)} "
                        f"timeouts={sum(row['timeouts'] for row in rr)}"
                    )
    print(f"total {time.time() - t0:.0f}s")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1)
    # A timed-out wait makes its row meaningless (the time is the 2 s budget).
    bad = [row for row in rows if row.get("timeouts") or row.get("err")]
    if bad:
        print(f"FAIL: {len(bad)} rows with wait timeouts or a transport error")
        sys.exit(1)


if __name__ == "__main__":
    main()
