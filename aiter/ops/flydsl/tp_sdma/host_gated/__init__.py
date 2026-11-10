# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``xport=host_gated``: ROCr SDMA copies pre-armed by the host, released by a kernel.

The host-gated prototype's scheme (plan section 2.3, eager only): before a
call the host queues, per peer, the data copies and an 8 B flag copy behind
them on ROCr's preferred engine for that link, all gated on one HSA signal per
(peer, gate). The kernel releases a gate with a system-scope store of 0 to the
signal value (``xport_sdma.put_host_gated``). ROCr runs each engine's copies in
order, so the flag lands after the data.

Device table ``gates`` (int64 ``[world, GATES_PER_PEER]``): the value address
of gate ``k`` for peer ``p``. Host cost per call is one ROCr
``async_copy_on_engine`` per copy (tens of microseconds per call), and the
copies cannot be graph-captured.
"""

from __future__ import annotations

import ctypes
import os

import torch

from aiter.ops.flydsl.tp_sdma import sdma_queues as sq

GATES_PER_PEER = 8
_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        with open(os.path.join(os.path.dirname(__file__), "transport.cpp")) as f:
            src = f.read()
        core = sq._sdk_core()
        hsa = os.path.join(core, "lib", "libhsa-runtime64.so.1")
        path = sq.build_helper(src, "xs_host_gated", extra=[hsa], hsakmt=False)
        lib = ctypes.CDLL(path)
        u64, i64 = ctypes.c_uint64, ctypes.c_int64
        lib.hg_init.argtypes = [ctypes.c_int]
        lib.hg_engine.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        lib.hg_signal.argtypes = [
            i64,
            ctypes.c_int,
            ctypes.POINTER(u64),
            ctypes.POINTER(u64),
        ]
        lib.hg_signal_destroy.argtypes = [u64]
        lib.hg_signal_store.argtypes = [u64, i64]
        lib.hg_signal_store.restype = None
        lib.hg_signal_load.argtypes = [u64]
        lib.hg_signal_load.restype = i64
        lib.hg_wait_all.argtypes = [ctypes.POINTER(u64), ctypes.c_int, ctypes.c_double]
        lib.hg_alloc_host.argtypes = [u64, ctypes.POINTER(u64)]
        lib.hg_free_host.argtypes = [u64]
        lib.hg_copy.argtypes = [u64, u64, u64, u64, u64, ctypes.c_int]
        _LIB = lib
    return _LIB


def _signal(init: int, gpu_only: bool) -> tuple[int, int]:
    h, v = ctypes.c_uint64(0), ctypes.c_uint64(0)
    rc = _lib().hg_signal(
        init, int(gpu_only), ctypes.byref(h), ctypes.byref(v) if gpu_only else None
    )
    if rc:
        raise RuntimeError(f"hsa signal create failed: {rc}")
    return h.value, v.value


class HostGated:
    """One rank's gated ROCr SDMA copies to its peers."""

    def __init__(self, rank, world, device, peer_devices, timeout_s: float = 60.0):
        self.rank, self.world, self.timeout_s = rank, world, timeout_s
        self.device = torch.device("cuda", device)
        lib = _lib()
        rc = lib.hg_init(sq.pci_bus_id(device)[1])
        if rc:
            raise RuntimeError(f"hg_init failed: {rc}")
        self.engine = [-1] * world
        for p in range(world):
            if p == rank:
                continue
            e = ctypes.c_int(-1)
            rc = lib.hg_engine(sq.pci_bus_id(peer_devices[p])[1], ctypes.byref(e))
            if rc:
                raise RuntimeError(f"no SDMA engine for peer {p}: {rc}")
            self.engine[p] = e.value
        self.gate = [
            [_signal(0, True) for _ in range(GATES_PER_PEER)] for _ in range(world)
        ]
        self.done = [[[] for _ in range(GATES_PER_PEER)] for _ in range(world)]
        self._spare: list[int] = []
        flag_src = ctypes.c_uint64(0)
        if lib.hg_alloc_host(world * GATES_PER_PEER * 8, ctypes.byref(flag_src)):
            raise RuntimeError("hg_alloc_host failed")
        self.flag_src = flag_src.value
        rows = torch.zeros((world, GATES_PER_PEER), dtype=torch.int64)
        for p in range(world):
            for k in range(GATES_PER_PEER):
                rows[p, k] = self.gate[p][k][1]
        self.gates = rows.to(self.device)
        self.issue_s = []

    @property
    def handles_ptr(self) -> int:
        return int(self.gates.data_ptr())

    def _done_signal(self) -> int:
        return self._spare.pop() if self._spare else _signal(1, False)[0]

    def arm(self, k: int, plan: dict) -> None:
        """Pre-arm gate ``k``: ``plan[peer] = (copies, flag_dst, flag_val)`` with
        ``copies`` a list of ``(src, dst, nbytes)``. Waits for the previous use
        of gate ``k`` to finish first."""
        import time

        t0 = time.perf_counter()
        lib = _lib()
        for p, (copies, flag_dst, flag_val) in plan.items():
            prev = self.done[p][k]
            if prev:
                arr = (ctypes.c_uint64 * len(prev))(*prev)
                rc = lib.hg_wait_all(arr, len(prev), self.timeout_s)
                if rc:
                    raise RuntimeError(
                        f"host_gated: copy {-rc - 1} to peer {p} never finished"
                    )
                self._spare.extend(prev)
            gate_h = self.gate[p][k][0]
            lib.hg_signal_store(gate_h, 1)
            dones = []
            for src, dst, nbytes in copies:
                d = self._done_signal()
                lib.hg_signal_store(d, 1)
                rc = lib.hg_copy(dst, src, nbytes, gate_h, d, self.engine[p])
                if rc:
                    raise RuntimeError(f"host_gated copy failed: {rc}")
                dones.append(d)
            slot = self.flag_src + 8 * (p * GATES_PER_PEER + k)
            ctypes.c_int64.from_address(slot).value = int(flag_val)
            d = self._done_signal()
            lib.hg_signal_store(d, 1)
            rc = lib.hg_copy(flag_dst, slot, 8, gate_h, d, self.engine[p])
            if rc:
                raise RuntimeError(f"host_gated flag copy failed: {rc}")
            dones.append(d)
            self.done[p][k] = dones
        self.issue_s.append(time.perf_counter() - t0)

    def wait_idle(self) -> None:
        lib = _lib()
        for p in range(self.world):
            for k in range(GATES_PER_PEER):
                prev = self.done[p][k]
                if prev:
                    arr = (ctypes.c_uint64 * len(prev))(*prev)
                    if lib.hg_wait_all(arr, len(prev), self.timeout_s):
                        raise RuntimeError(
                            f"host_gated: copies to peer {p} never finished"
                        )
                    self._spare.extend(prev)
                    self.done[p][k] = []

    def engines(self):
        return [(p, 0, e) for p, e in enumerate(self.engine) if e >= 0]

    def read_err(self) -> int:
        """No device error word: host waits raise instead (``arm``, ``wait_idle``)."""
        return 0

    def clear_err(self) -> None:
        pass

    def hw_pointers(self):
        return [(0, 0)]

    def close(self) -> None:
        lib = _lib()
        try:
            self.wait_idle()
        finally:
            for p in range(self.world):
                for k in range(GATES_PER_PEER):
                    lib.hg_signal_destroy(self.gate[p][k][0])
            for d in self._spare:
                lib.hg_signal_destroy(d)
            self._spare = []
            if self.flag_src:
                lib.hg_free_host(self.flag_src)
                self.flag_src = 0
