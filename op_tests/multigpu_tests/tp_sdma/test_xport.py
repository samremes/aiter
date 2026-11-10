# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness of the device-issued SDMA transport (``xport=own_pkt``).

Every rank runs one persistent FlyDSL kernel (``test_xport_common.make_exchange``)
for ``n_iter`` epochs. In each epoch it writes a (sender, epoch, index)
pattern, puts it to every peer with ``put_own_pkt_lane`` (one lane per peer),
waits for every peer's flag with a bounded system-scope acquire, validates
every word it received, and acks. Sizes cycle through 4 B, 4 KiB, 1 MiB and
4 MiB; inboxes are sentinel-prefilled; flags are epoch-valued; 10^4 epochs wrap
a 256 KiB ring 2.4 times (the 8 KiB ring case wraps it ~80 times and runs into
ring-full back-pressure). The ``hog`` cases stream HBM on a side stream of
every GPU while the exchange runs.

Gates: zero mismatches, zero flag/ack timeouts, a zero sticky transport
error word. ``short4`` is a negative control: the sender omits the last word,
and the receiver must count exactly one mismatch per peer and epoch.

    python op_tests/multigpu_tests/tp_sdma/test_xport.py --world 2
    pytest op_tests/multigpu_tests/tp_sdma/test_xport.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import flydsl.compiler as flyc
import flydsl.expr as fx
import pytest
import test_xport_common as C
import torch
from flydsl.expr import gpu
from flydsl.expr.typing import Int32, Int64, Stream

from aiter.ops.flydsl.kernels.tp_sdma import sdma_pkt as P
from aiter.ops.flydsl.kernels.tp_sdma import xport_sdma as X

SIZES = [4, 4096, 1 << 20, 4 << 20]


def _have(world):
    if not torch.cuda.is_available() or torch.cuda.device_count() < world:
        return False
    try:
        import flydsl  # noqa: F401
    except ImportError:
        return False
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return arch in ("gfx942", "gfx950")


def _worker(rank, world, port, cfg):
    import torch.distributed as dist

    g = C.init_dist(rank, world, port)
    r = C.Rank(
        rank,
        world,
        g,
        slot_bytes=max(cfg["sizes"]),
        q_per_peer=cfg["q_per_peer"],
        ring_bytes=cfg["ring_bytes"],
        inbox_kind=cfg["inbox"],
    )
    try:
        launch = C.make_exchange(
            world,
            cfg["signal"],
            q_per_peer=cfg["q_per_peer"],
            mp=cfg["mp"],
            short=cfg["short"],
        )
        sizes = torch.tensor(cfg["sizes"], dtype=torch.int32, device=r.device)
        # Compile and warm up with a short run on every rank.
        dist.barrier()
        r.run(launch, *r.exchange_args(sizes, len(cfg["sizes"])))
        torch.cuda.synchronize()
        dist.barrier()
        r.out.zero_()
        hog_stream = None
        if cfg["hog"]:
            hog_stream, step = C.hbm_hog(r.device, nbytes=256 << 20)
        dist.barrier()
        t0 = time.time()
        if hog_stream is not None:
            step(cfg["hog"])
        r.run(launch, *r.exchange_args(sizes, cfg["n_iter"]))
        torch.cuda.synchronize()
        wall = time.time() - t0
        out = r.out.cpu().tolist()
        err = r.tr.read_err()
        hw = r.tr.hw_pointers()
        dist.barrier()
        return {
            "rank": rank,
            "mismatch": out[C.O_MISMATCH],
            "flag_timeout": out[C.O_FLAG_TIMEOUT],
            "ack_timeout": out[C.O_ACK_TIMEOUT],
            "first_bad": out[C.O_FIRST_BAD],
            "iters": out[C.O_ITERS],
            "kernel_us_per_iter": out[C.O_TICKS] / 100.0 / max(1, out[C.O_ITERS]),
            "wall_s": wall,
            "err": err,
            "ring_wraps": max(w for _, w in hw) / cfg["ring_bytes"],
            "engines": r.tr.engines(),
        }
    finally:
        r.close()
        dist.destroy_process_group()


def run_case(world, **kw):
    cfg = {
        "signal": "atomic_pkt",
        "q_per_peer": 1,
        "ring_bytes": 256 * 1024,
        "inbox": "uncached",
        "mp": True,
        "short": 0,
        "hog": 0,
        "n_iter": 10_000,
        "sizes": SIZES,
    }
    cfg.update(kw)
    return cfg, C.spawn(_worker, world, cfg)


def check(cfg, ranks, world):
    n_peers = world - 1
    for r in ranks:
        assert r["iters"] == cfg["n_iter"], r
        assert r["flag_timeout"] == 0 and r["ack_timeout"] == 0, r
        assert r["err"] == 0, r
        if cfg["short"]:
            assert r["mismatch"] == cfg["n_iter"] * n_peers, r
        else:
            assert r["mismatch"] == 0, r


CASES = {
    "atomic": {"signal": "atomic_pkt"},
    "flag_copy": {"signal": "flag_copy"},
    "q2": {"signal": "atomic_pkt", "q_per_peer": 2},
    "single_producer": {"signal": "flag_copy", "mp": False},
    "small_ring": {"signal": "atomic_pkt", "ring_bytes": 8192},
    "coarse_inbox": {"signal": "atomic_pkt", "inbox": "coarse"},
    "hog_atomic": {"signal": "atomic_pkt", "hog": 8000},
    "hog_flag_copy": {"signal": "flag_copy", "hog": 8000},
    "short4": {"signal": "flag_copy", "short": 4, "n_iter": 1000},
}


@pytest.mark.parametrize("world", [2, 8])
@pytest.mark.parametrize("case", list(CASES))
def test_xport(world, case):
    if not _have(world):
        pytest.skip(f"needs {world} gfx942/gfx950 GPUs and FlyDSL")
    cfg, ranks = run_case(world, **CASES[case])
    check(cfg, ranks, world)


# --- prepost: a POLL_REGMEM holds the put until the gate word is set ---------------

GATE_OFF = 2048
HOLD_TICKS = 2000  # 20 us


def make_prepost(post=True):
    """Rank 0 pre-posts a POLL_REGMEM gate (``post``), puts 4 KiB + flag behind
    it, holds 20 us, counts flags that already landed, then opens the gate."""

    @flyc.jit
    def _prepost_body(
        xh,
        rank,
        src,
        dst,
        flag_remote,
        flag_local,
        ack_remote,
        ack_local,
        gate,
        n,
        epoch_ptr,
        out,
    ):
        lane = fx.Int32(gpu.thread_id("x")) & fx.Int32(63)
        e0 = P.ld64(epoch_ptr)
        if lane == fx.Int32(0):
            early = fx.Int64(0)
            for i in range(fx.Int32(0), n, fx.Int32(1)):
                e = e0 + fx.Int64(i)
                if rank == fx.Int32(0):
                    if fx.const_expr(post):
                        X.post_wait_own_pkt_lane(xh, 1, gate, fx.Int32(e))
                    X.put_own_pkt_lane(xh, 1, src, dst, fx.Int64(4096), flag_remote, e)
                    t0 = P.now()
                    while P.now() - t0 < fx.Int64(HOLD_TICKS):
                        fx.rocdl.s_sleep(1)
                    if P.ld64(flag_remote, P.SYS) >= e:
                        early = early + fx.Int64(1)
                    P.st64(gate, e, P.SYS, fx.AtomicOrdering.Release)
                    P.wait_ge64(
                        ack_local, e, C.BUDGET, out + fx.Int64(8 * C.O_FLAG_TIMEOUT)
                    )
                else:
                    P.wait_ge64(
                        flag_local, e, C.BUDGET, out + fx.Int64(8 * C.O_FLAG_TIMEOUT)
                    )
                    P.st64(ack_remote, e, P.SYS, fx.AtomicOrdering.Release)
            P.st64_plain(out + fx.Int64(8 * C.O_MISMATCH), early)
            P.st64_plain(out + fx.Int64(8 * C.O_ITERS), fx.Int64(n))
            P.st64_plain(epoch_ptr, e0 + fx.Int64(n))

    @flyc.kernel(known_block_size=[64, 1, 1])
    def xport_prepost(
        xh: Int64,
        rank: Int32,
        src: Int64,
        dst: Int64,
        flag_remote: Int64,
        flag_local: Int64,
        ack_remote: Int64,
        ack_local: Int64,
        gate: Int64,
        n: Int32,
        epoch_ptr: Int64,
        out: Int64,
    ):
        _prepost_body(
            xh,
            rank,
            src,
            dst,
            flag_remote,
            flag_local,
            ack_remote,
            ack_local,
            gate,
            n,
            epoch_ptr,
            out,
        )

    @flyc.jit
    def launch_prepost(
        xh: Int64,
        rank: Int32,
        src: Int64,
        dst: Int64,
        flag_remote: Int64,
        flag_local: Int64,
        ack_remote: Int64,
        ack_local: Int64,
        gate: Int64,
        n: Int32,
        epoch_ptr: Int64,
        out: Int64,
        stream: Stream = Stream(None),  # noqa: B008
    ):
        xport_prepost(
            xh,
            rank,
            src,
            dst,
            flag_remote,
            flag_local,
            ack_remote,
            ack_local,
            gate,
            n,
            epoch_ptr,
            out,
        ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    launch_prepost.func.__name__ = f"xport_prepost_post{int(post)}"
    return launch_prepost


def _prepost_worker(rank, world, port, n, post):
    import torch.distributed as dist

    g = C.init_dist(rank, world, port)
    r = C.Rank(rank, world, g, slot_bytes=8192)
    try:
        dist.barrier()
        if rank < 2:
            peer = 1 - rank
            r.run(
                make_prepost(post),
                Int64(r.xh),
                Int32(rank),
                Int64(int(r.src.data_ptr())),
                Int64(r.peer_inbox_list[peer] + rank * 2 * r.slot),
                Int64(r.peer_ctl_list[peer] + 8 * rank),
                Int64(r.ctl + 8 * peer),
                Int64(r.peer_ctl_list[peer] + C.ACK_OFF + 8 * rank),
                Int64(r.ctl + C.ACK_OFF + 8 * peer),
                Int64(r.ctl + GATE_OFF),
                Int32(n),
                Int64(int(r.epoch.data_ptr())),
                Int64(int(r.out.data_ptr())),
                r.stream(),
            )
        torch.cuda.synchronize()
        out = r.out.cpu().tolist()
        res = {
            "rank": rank,
            "early": out[C.O_MISMATCH],
            "iters": out[C.O_ITERS],
            "timeouts": out[C.O_FLAG_TIMEOUT],
            "err": r.tr.read_err(),
        }
        dist.barrier()
        return res
    finally:
        r.close()
        dist.destroy_process_group()


def run_prepost(world, n=2000, post=True):
    """``post=False`` is the negative control: every flag lands within the hold."""
    ranks = C.spawn(_prepost_worker, world, n, post)
    for res in ranks[:2]:
        assert res["iters"] == n and res["timeouts"] == 0 and res["err"] == 0, res
    assert ranks[0]["early"] == (0 if post else n), ranks[0]
    return ranks


@pytest.mark.parametrize("world", [2])
@pytest.mark.parametrize("post", [True, False])
def test_xport_prepost(world, post):
    if not _have(world):
        pytest.skip(f"needs {world} gfx942/gfx950 GPUs and FlyDSL")
    run_prepost(world, post=post)


# --- host_gated: kernel-released ROCr copies, validated on the host ----------------


def _host_gated_worker(rank, world, port, n_calls, nbytes):
    import ctypes

    import torch.distributed as dist
    from bench_xport import _hg_arm, make_bw

    g = C.init_dist(rank, world, port)
    r = C.Rank(rank, world, g, slot_bytes=nbytes, xport="host_gated")
    bad = 0
    try:
        launch = make_bw("host_gated", "flag_copy")
        peers = [p for p in range(world) if p != rank]
        got = torch.empty(nbytes // 4, dtype=torch.int32, device=r.device)
        for call in range(n_calls):
            e0 = int(r.epoch.item())
            vals = torch.arange(nbytes // 4, dtype=torch.int32, device=r.device)
            r.src[: nbytes // 4].copy_(vals * 7 + rank * 1000003 + e0)
            torch.cuda.synchronize()
            _hg_arm(r, peers, nbytes, e0, 1)
            dist.barrier()
            r.run(
                launch,
                Int64(r.xh),
                Int32(rank),
                Int32(world),
                Int32(0),
                Int64(int(r.src.data_ptr())),
                Int64(int(r.peer_inbox.data_ptr())),
                Int64(int(r.peer_ctl.data_ptr())),
                Int64(r.ctl),
                Int64(r.slot),
                Int64(nbytes),
                Int32(1),
                Int64(int(r.epoch.data_ptr())),
                Int64(int(r.out.data_ptr())),
                r.stream(),
            )
            torch.cuda.synchronize()
            for p in peers:
                C.hip().hipMemcpy(
                    ctypes.c_void_p(int(got.data_ptr())),
                    ctypes.c_void_p(r.inbox + p * 2 * r.slot),
                    ctypes.c_size_t(nbytes),
                    3,
                )
                torch.cuda.synchronize()
                ref = vals * 7 + p * 1000003 + e0
                bad += int((got != ref).sum().item())
            r.tr.wait_idle()
            dist.barrier()
        timeouts = int(r.out[15].item())
        return {"rank": rank, "mismatch": bad, "timeouts": timeouts, "calls": n_calls}
    finally:
        r.close()
        dist.destroy_process_group()


def run_host_gated(world, n_calls=200, nbytes=1 << 20):
    ranks = C.spawn(_host_gated_worker, world, n_calls, nbytes)
    for res in ranks:
        assert res["mismatch"] == 0 and res["timeouts"] == 0, res
    return ranks


@pytest.mark.parametrize("world", [2, 8])
def test_xport_host_gated(world):
    if not _have(world):
        pytest.skip(f"needs {world} gfx942/gfx950 GPUs and FlyDSL")
    run_host_gated(world)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--cases", default=",".join([*CASES, "prepost", "host_gated"]))
    ap.add_argument("--n-iter", type=int, default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    rows = []
    failed = []
    for name in args.cases.split(","):
        if name == "host_gated":
            try:
                ranks = run_host_gated(args.world)
                ok = "PASS"
            except AssertionError as e:
                ok, ranks = f"FAIL {e}", None
                failed.append(name)
            print(
                f"[{args.world} ranks] host_gated       {ok} (200 calls x 1 MiB to every peer)",
                flush=True,
            )
            continue
        if name == "prepost":
            for post in (True, False):
                try:
                    ranks = run_prepost(args.world, post=post)
                    ok = "PASS"
                except AssertionError as e:
                    ok, ranks = f"FAIL {e}", None
                    failed.append(name)
                print(
                    f"[{args.world} ranks] prepost post={int(post)} {ok} (2000 puts held 20 us; "
                    f"early flags rank0={ranks[0]['early'] if ranks else '?'})",
                    flush=True,
                )
            continue
        kw = dict(CASES[name])
        if args.n_iter is not None and "n_iter" not in kw:
            kw["n_iter"] = args.n_iter
        cfg, ranks = run_case(args.world, **kw)
        try:
            check(cfg, ranks, args.world)
            ok = "PASS"
        except AssertionError as e:
            ok = f"FAIL {e}"
            failed.append(name)
        worst = max(ranks, key=lambda r: r["kernel_us_per_iter"])
        mism = sum(r["mismatch"] for r in ranks)
        if cfg["short"]:
            # Negative control: PASS means every short put was detected.
            want = cfg["n_iter"] * (args.world - 1) * args.world
            mism_txt = f"NEG-CONTROL mismatch={mism} (expected exactly {want})"
        else:
            mism_txt = f"mismatch={mism}"
        print(
            f"[{args.world} ranks] {name:16s} {ok[:4]} iters={cfg['n_iter']} "
            f"{mism_txt} "
            f"timeouts={sum(r['flag_timeout'] + r['ack_timeout'] for r in ranks)} "
            f"err={[r['err'] for r in ranks]} wraps={max(r['ring_wraps'] for r in ranks):.1f} "
            f"us/iter={worst['kernel_us_per_iter']:.1f} wall={worst['wall_s']:.2f}s",
            flush=True,
        )
        if ok != "PASS":
            print(ok, flush=True)
        rows.append(
            {"case": name, "world": args.world, "cfg": cfg, "ranks": ranks, "ok": ok}
        )
    if rows:
        print("engines rank0:", rows[0]["ranks"][0]["engines"])
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
