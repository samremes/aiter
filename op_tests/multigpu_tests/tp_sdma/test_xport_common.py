# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shared rank setup and FlyDSL kernels of the SDMA transport tests and benches.

Not a test module itself: ``test_xport.py``, ``test_xport_graph.py``,
``test_xport_coexist.py`` and ``bench_xport.py`` import it.

Per rank (all IPC-shared, uncached):

- ``inbox``: ``world x 2 x slot`` bytes; sender r writes epoch e into
  ``inbox[r][e & 1]`` of each peer.
- ``ctl``: flags at ``ctl + 8 * r`` (set by sender r's SDMA signal to the
  epoch), acks at ``ctl + ACK_OFF + 8 * p`` (set by receiver p with a CU
  store once it validated that epoch).
- ``src``: ``2 x slot`` local bytes, epoch e's pattern in half ``e & 1``.
"""

from __future__ import annotations

import ctypes
import os
import sys
import time

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import Int32, Int64, Stream

from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from aiter.ops.flydsl.kernels.tp_sdma import sdma_pkt as P
from aiter.ops.flydsl.kernels.tp_sdma import xport_sdma as X
from aiter.ops.flydsl.tp_sdma import sdma_queues as sq

BLOCK = 256
ACK_OFF = 4096
CTL_BYTES = 8192
# out[] words written by the exchange kernel.
O_MISMATCH = 0
O_FLAG_TIMEOUT = 1
O_ACK_TIMEOUT = 2
O_FIRST_BAD = 3  # (epoch << 32) | src rank of the first mismatch
O_ITERS = 4
O_TICKS = 5
OUT_WORDS = 16
# Wait budget in s_memrealtime ticks (100 MHz): 2 s.
BUDGET = 200_000_000


def hip():
    from aiter.ops.flydsl.quick_allreduce_int4_ipc import UncachedIpcHeap

    return UncachedIpcHeap._load_hip()


def memset(ptr: int, value: int, nbytes: int) -> None:
    rc = hip().hipMemset(
        ctypes.c_void_p(ptr), ctypes.c_int(value), ctypes.c_size_t(nbytes)
    )
    if rc:
        raise RuntimeError(f"hipMemset failed: {rc}")


def pattern_word(src_rank, epoch, idx):
    """Device-side pattern: one u32 per (sender, epoch, word index)."""
    h = fx.Int32(idx) * fx.Int32(-1640531535)  # 2654435761
    return (
        h
        ^ (fx.Int32(src_rank) << fx.Int32(24))
        ^ (fx.Int32(epoch) * fx.Int32(0x3C6EF35F))
    )


def _ld32(addr):
    return fx.Int32(fx.generic_load(P._ptr(addr)))


def _st32(addr, v):
    fx.generic_store(P._ptr(addr), fx.Int32(v))


@flyc.jit
def _fill(src, nwords, rank, e, tid):
    for i in range(tid, nwords, fx.Int32(BLOCK)):
        _st32(src + fx.Int64(i) * fx.Int64(4), pattern_word(rank, e, i))


@flyc.jit
def _check(base, nwords, src_rank, e, tid):
    bad = fx.Int32(0)
    for i in range(tid, nwords, fx.Int32(BLOCK)):
        got = _ld32(base + fx.Int64(i) * fx.Int64(4))
        if got != pattern_word(src_rank, e, i):
            bad = bad + fx.Int32(1)
    return bad


@flyc.jit
def _wait_peers(lane, rank, world, addr0, target, out, slot):
    """Lane p < world, p != rank polls ``addr0 + 8 p`` until >= target."""
    if (lane < world) & (lane != rank):
        ok = P.wait_ge64(
            addr0 + fx.Int64(lane) * fx.Int64(8),
            target,
            BUDGET,
            out + fx.Int64(8 * 15),
        )
        if ok == fx.Int32(0):
            fx.atomic_add(P._ptr(out + fx.Int64(8 * slot), fx.Int64, 8), fx.Int64(1))


def make_exchange(
    world: int, signal: str, q_per_peer: int = 1, mp: bool = True, short: int = 0
):
    """Persistent exchange kernel: ``n_iter`` epochs of put / wait / validate /
    ack against every peer, sizes cycling through ``sizes`` (int32 bytes).
    ``short=4`` sends 4 bytes less than it validates (negative control)."""

    @flyc.kernel(known_block_size=[BLOCK, 1, 1])
    def xport_exchange(
        xh: Int64,
        rank: Int32,
        src: Int64,
        slot: Int64,
        ctl: Int64,
        inbox: Int64,
        peer_inbox: Int64,
        peer_ctl: Int64,
        sizes: Int64,
        n_sizes: Int32,
        n_iter: Int32,
        epoch_ptr: Int64,
        out: Int64,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & fx.Int32(63)
        wave = tid >> fx.Int32(6)
        e0 = P.ld64(epoch_ptr)
        t0 = P.now()
        mism = fx.Int32(0)
        for it in range(fx.Int32(0), n_iter, fx.Int32(1)):
            e = e0 + fx.Int64(it)
            par = e & fx.Int64(1)
            nbytes = _ld32(sizes + fx.Int64(it % n_sizes) * fx.Int64(4))
            nwords = (nbytes + fx.Int32(3)) >> fx.Int32(2)
            # Fail fast: after the first timeout skip every put and wait (2 s each),
            # so a stalled engine ends the launch instead of hanging it. Every
            # thread reads the same value: timeouts are only counted before the
            # previous iteration's last barrier.
            live = (
                P.ld64(out + fx.Int64(8 * O_FLAG_TIMEOUT))
                + P.ld64(out + fx.Int64(8 * O_ACK_TIMEOUT))
            ) == fx.Int64(0)
            # The peers consumed epoch e - 1 (so slot e & 1 and src half e & 1 are free).
            if (wave == fx.Int32(0)) & live:
                _wait_peers(
                    lane,
                    rank,
                    fx.Int32(world),
                    ctl + fx.Int64(ACK_OFF),
                    e - fx.Int64(1),
                    out,
                    O_ACK_TIMEOUT,
                )
            gpu.barrier()
            my_src = src + par * slot
            _fill(my_src, nwords, rank, e, tid)
            P.fence_release_sys()
            gpu.barrier()
            sender = (
                (wave == fx.Int32(0)) & (lane < fx.Int32(world)) & (lane != rank) & live
            )
            if sender:
                dst = (
                    P.ld64(peer_inbox + fx.Int64(lane) * fx.Int64(8))
                    + (fx.Int64(rank) * fx.Int64(2) + par) * slot
                )
                flag = P.ld64(peer_ctl + fx.Int64(lane) * fx.Int64(8)) + fx.Int64(
                    rank
                ) * fx.Int64(8)
                X.put_own_pkt_lane(
                    xh,
                    lane,
                    my_src,
                    dst,
                    fx.Int64(nbytes - fx.Int32(short)),
                    flag,
                    e,
                    signal=signal,
                    q=fx.Int32(it) & fx.Int32(q_per_peer - 1),
                    q_per_peer=q_per_peer,
                    mp=mp,
                    wb=False,
                )
            if (wave == fx.Int32(0)) & live:
                _wait_peers(lane, rank, fx.Int32(world), ctl, e, out, O_FLAG_TIMEOUT)
            gpu.barrier()
            P.fence_acquire_sys()
            for p in range(fx.Int32(0), fx.Int32(world), fx.Int32(1)):
                if p != rank:
                    base = inbox + (fx.Int64(p) * fx.Int64(2) + par) * slot
                    bad = _check(base, nwords, p, e, tid)
                    if bad != fx.Int32(0):
                        mism = mism + bad
                        fx.atomic_cas(
                            P._ptr(out + fx.Int64(8 * O_FIRST_BAD), fx.Int64, 8),
                            fx.Int64(0),
                            (e << fx.Int64(32)) | fx.Int64(p),
                        )
            gpu.barrier()
            if sender:
                ack = (
                    P.ld64(peer_ctl + fx.Int64(lane) * fx.Int64(8))
                    + fx.Int64(ACK_OFF)
                    + fx.Int64(rank) * fx.Int64(8)
                )
                P.st64(ack, e, P.SYS, fx.AtomicOrdering.Release)
        if mism != fx.Int32(0):
            fx.atomic_add(
                P._ptr(out + fx.Int64(8 * O_MISMATCH), fx.Int64, 8), fx.Int64(mism)
            )
        gpu.barrier()
        if tid == fx.Int32(0):
            P.st64_plain(epoch_ptr, e0 + fx.Int64(n_iter))
            fx.atomic_add(
                P._ptr(out + fx.Int64(8 * O_ITERS), fx.Int64, 8), fx.Int64(n_iter)
            )
            fx.atomic_add(
                P._ptr(out + fx.Int64(8 * O_TICKS), fx.Int64, 8), P.now() - t0
            )

    @flyc.jit
    def launch(
        xh: Int64,
        rank: Int32,
        src: Int64,
        slot: Int64,
        ctl: Int64,
        inbox: Int64,
        peer_inbox: Int64,
        peer_ctl: Int64,
        sizes: Int64,
        n_sizes: Int32,
        n_iter: Int32,
        epoch_ptr: Int64,
        out: Int64,
        stream: Stream = Stream(None),  # noqa: B008
    ):
        xport_exchange(
            xh,
            rank,
            src,
            slot,
            ctl,
            inbox,
            peer_inbox,
            peer_ctl,
            sizes,
            n_sizes,
            n_iter,
            epoch_ptr,
            out,
        ).launch(grid=(1, 1, 1), block=(BLOCK, 1, 1), stream=stream)

    launch.func.__name__ = f"xport_exchange_w{world}_{signal.replace('_', '')}_q{q_per_peer}_mp{int(mp)}_s{short}"
    return launch


class Rank:
    """One rank's transport, IPC buffers and peer tables."""

    def __init__(
        self,
        rank,
        world,
        group,
        *,
        slot_bytes,
        q_per_peer=1,
        ring_bytes=sq.RING_BYTES_DEFAULT,
        second_engine="same",
        xport="own_pkt",
        inbox_kind="uncached",
    ):
        self.rank, self.world = rank, world
        self.device = torch.device("cuda", rank)
        torch.cuda.set_device(self.device)
        self.slot = int(slot_bytes)
        self.inbox_kind = inbox_kind
        if inbox_kind == "uncached":
            self.inbox = sq.alloc_uncached(world * 2 * self.slot)
        else:
            # Coarse-grained hipMalloc: the consumer's L2 may hold stale lines.
            buf = ctypes.c_void_p()
            rc = hip().hipMalloc(
                ctypes.byref(buf), ctypes.c_size_t(world * 2 * self.slot)
            )
            if rc:
                raise RuntimeError(f"hipMalloc failed: {rc}")
            self.inbox = int(buf.value)
        self.ctl = sq.alloc_uncached(CTL_BYTES)
        memset(self.inbox, 0xFF, world * 2 * self.slot)  # NaN/sentinel prefill
        self.src = torch.empty(
            2 * self.slot // 4 + 64, dtype=torch.int32, device=self.device
        )
        self.peer_inbox_list = sq.exchange_ptrs(group, rank, world, self.inbox)
        self.peer_ctl_list = sq.exchange_ptrs(group, rank, world, self.ctl)
        self.peer_inbox = torch.tensor(
            self.peer_inbox_list, dtype=torch.int64, device=self.device
        )
        self.peer_ctl = torch.tensor(
            self.peer_ctl_list, dtype=torch.int64, device=self.device
        )
        self.xport = xport
        self.tr = None
        if xport == "own_pkt":
            self.tr = X.init_handles(
                "own_pkt",
                rank,
                world,
                rank,
                list(range(world)),
                q_per_peer=q_per_peer,
                ring_bytes=ring_bytes,
                second_engine=second_engine,
                # Only the coexistence reproduction asks for the known-bad route.
                allow_sibling=second_engine == "sibling",
            )
        elif xport == "host_gated":
            self.tr = X.init_handles(
                "host_gated", rank, world, rank, list(range(world))
            )
        self.out = torch.zeros(OUT_WORDS, dtype=torch.int64, device=self.device)
        self.epoch = torch.ones(1, dtype=torch.int64, device=self.device)

    @property
    def xh(self) -> int:
        return self.tr.handles_ptr

    def stream(self):
        return Stream(torch.cuda.current_stream(self.device))

    def exchange_args(self, sizes_t, n_iter):
        return (
            Int64(self.xh),
            Int32(self.rank),
            Int64(int(self.src.data_ptr())),
            Int64(self.slot),
            Int64(self.ctl),
            Int64(self.inbox),
            Int64(int(self.peer_inbox.data_ptr())),
            Int64(int(self.peer_ctl.data_ptr())),
            Int64(int(sizes_t.data_ptr())),
            Int32(int(sizes_t.numel())),
            Int32(int(n_iter)),
            Int64(int(self.epoch.data_ptr())),
            Int64(int(self.out.data_ptr())),
            self.stream(),
        )

    def run(self, launch, *args):
        _run_compiled(launch, *args)

    def close(self):
        torch.cuda.synchronize(self.device)
        if self.tr is not None:
            self.tr.close()
            self.tr = None
        for lst, own in (
            (self.peer_inbox_list, self.inbox),
            (self.peer_ctl_list, self.ctl),
        ):
            for p in lst:
                if p != own:
                    sq.ipc_close(p)
        sq.free_device(self.inbox)
        sq.free_device(self.ctl)


def init_dist(rank, world, port):
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=world,
        rank=rank,
    )
    return dist.group.WORLD


def _set_pdeathsig():
    """Ask the kernel to SIGKILL this process when its parent dies (Linux)."""
    try:
        import ctypes
        import signal

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
        if os.getppid() == 1:
            os._exit(1)
    except OSError:
        pass


def _spawn_child(fn, rank, world, port, args, q):
    import traceback

    _set_pdeathsig()
    try:
        q.put((rank, True, fn(rank, world, port, *args)))
    except BaseException:  # noqa: BLE001 - report every failure to the parent
        q.put((rank, False, traceback.format_exc()))
        sys.stdout.flush()
        os._exit(1)


def spawn(fn, world, *args, timeout=600):
    """Run ``fn(rank, world, port, *args)`` in ``world`` spawned processes.

    Bounded and leak-free: the whole group fails after ``timeout`` seconds or as
    soon as one rank fails or dies, every child is killed on the way out
    (including on SIGTERM/SIGINT of the parent), and children die with the
    parent through ``PR_SET_PDEATHSIG``."""
    import multiprocessing as mp
    import queue as queue_mod
    import signal
    import socket
    import threading

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_spawn_child, args=(fn, r, world, port, args, q))
        for r in range(world)
    ]
    old = None
    if threading.current_thread() is threading.main_thread():

        def _on_term(signum, frame):
            raise SystemExit(128 + signum)

        old = signal.signal(signal.SIGTERM, _on_term)
    results = {}
    try:
        for p in procs:
            p.start()
        deadline = time.time() + timeout
        while len(results) < world:
            if time.time() > deadline:
                raise TimeoutError(
                    f"spawn: {world - len(results)} rank(s) still running after "
                    f"{timeout}s (done: {sorted(results)})"
                )
            try:
                rank, ok, res = q.get(timeout=1.0)
            except queue_mod.Empty:
                dead = [
                    r
                    for r, p in enumerate(procs)
                    if r not in results and p.exitcode is not None
                ]
                if dead:
                    # Give the queue feeder a moment, then fail.
                    try:
                        rank, ok, res = q.get(timeout=5.0)
                    except queue_mod.Empty:
                        raise RuntimeError(
                            f"spawn: rank(s) {dead} exited without a result "
                            f"(exitcodes {[procs[r].exitcode for r in dead]})"
                        ) from None
                else:
                    continue
            if not ok:
                raise RuntimeError(f"spawn: rank {rank} failed:\n{res}")
            results[rank] = res
        for p in procs:
            p.join(timeout=30)
        return [results[r] for r in range(world)]
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=5)
            if p.is_alive():
                p.kill()
                p.join(timeout=5)
        q.close()
        q.cancel_join_thread()
        if old is not None:
            signal.signal(signal.SIGTERM, old)


def hbm_hog(device, stop_evt=None, nbytes=1 << 30):
    """An HBM-streaming load on a side stream: returns (stream, step_fn)."""
    s = torch.cuda.Stream(device)
    a = torch.empty(nbytes // 4, dtype=torch.float32, device=device)
    b = torch.empty_like(a)

    def step(n=8):
        with torch.cuda.stream(s):
            for _ in range(n):
                b.copy_(a)
                a.copy_(b)

    return s, step


__all__ = ["Rank", "hbm_hog", "init_dist", "make_exchange", "rocdl", "spawn"]
