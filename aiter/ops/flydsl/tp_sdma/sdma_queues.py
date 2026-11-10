# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""User-mode SDMA queues that GPU kernels write packets into (``xport=own_pkt``).

Route (plan section 2.3, option (b) of the XPORT task):

- The ROCm SDK ships ``libhsakmt.a`` but ROCr (``libhsa-runtime64``) keeps its
  own copy of the thunk private: no ``hsaKmt*`` symbol is exported, so ctypes
  into ROCr cannot create a queue. A ~100-line C++ helper links the SDK's static
  ``libhsakmt.a`` and is built once with the host compiler (``c++``), keyed by
  the source hash. MORI's anvil does the same (a second libhsakmt instance in
  the process). It links the SDK's ``librocm_sysdeps_drm_amdgpu`` (the copy
  ROCr loads), so libdrm_amdgpu hands both thunks the same render-node file and
  ``AMDKFD_IOC_ACQUIRE_VM`` does not fail with EBUSY.
- One queue per (peer, q) on the engine KFD recommends for the link to that
  peer (``io_links/*/recommended_sdma_engine_id_mask``). With ``q_per_peer=2``
  the second queue goes on the same engine (``second_engine="same"``, as MORI
  does) or on its sibling engine (``"sibling"``, as the host-gated prototype
  did, 14 engines per process).
- The ring (256 KiB) is VRAM allocated by the thunk with host access, uncached,
  and mapped to the GPU. The HW read pointer and the write-pointer shadow are
  the thunk's per-queue words in system memory; the doorbell is the thunk's
  64-bit doorbell page, mapped for the GPU as well.

Device handle table (``SdmaQueues.handles``, int64 ``[world * q_per_peer,
HANDLE_WORDS]``, row ``peer * q_per_peer + q``; the row of this rank is all
zero). Field indices are the ``H_*`` constants below; the kernels in
``kernels/tp_sdma/sdma_pkt.py`` read them. ``H_RESERVE`` and ``H_COMMIT`` are
the producers' reservation and in-order commit counters (monotonic byte
offsets, agent-scope atomics), ``H_QUIET_SEQ`` numbers ``quiet`` fences.
``quiet`` words live in a separate uncached buffer (``H_QUIET_ADDR``), written
by the engine's FENCE packets. ``H_SHADOW`` is a buffer the size of the ring:
``flag_copy`` puts stage the flag value at the ring offset of their packet
there and the engine copies it behind the data.
"""

from __future__ import annotations

import ctypes
import glob
import hashlib
import importlib.util
import os
import subprocess
from dataclasses import dataclass

import torch

# Device handle row layout (int64 words).
H_RING = 0  # ring base VA
H_RING_BYTES = 1  # ring size in bytes (power of two)
H_RPTR = 2  # address of the engine's 64-bit read pointer (bytes)
H_WPTR = 3  # address of the 64-bit write-pointer shadow (bytes)
H_DOORBELL = 4  # address of the 64-bit doorbell
H_RESERVE = 5  # reservation counter (bytes, monotonic)
H_COMMIT = 6  # committed write pointer (bytes, monotonic)
H_RPTR_CACHE = 7  # last observed read pointer
H_QUIET_ADDR = 8  # address of this queue's 64-bit quiet word (uncached)
H_QUIET_SEQ = 9  # quiet fence sequence counter
H_ENGINE = 10
H_PEER = 11
H_SHADOW = 12  # flag staging buffer, ring-sized (uncached)
H_VALID = 13  # 1 when the row holds a live queue
H_ERR = 14  # address of the transport's sticky int32 error word (uncached)
HANDLE_WORDS = 16
# The table always has at least this many rows (the unused ones are zero), so
# ``quiet_own_pkt(xh)`` (lane r checks row r, default 16 lanes) never reads past it.
MIN_ROWS = 16
# second_engine="sibling" (14 engines per process at TP8) is refused: an engine
# that is not the one KFD recommends for the link stalls mid-copy (rptr stuck one
# 1 MiB packet short for > 2 s after ~25 copies at TP2, and a hang at TP8;
# measured 2026-11-10, xport-notes.md). Two queues on the recommended engine
# (14 queues on 7 engines) run without a stall.
SIBLING_UNSAFE = (
    "second_engine='sibling' stalls: the sibling engine stopped mid-copy for > 2 s at "
    "TP2 and hung the TP8 coexistence run (xport-notes.md); use second_engine='same'"
)

RING_BYTES_DEFAULT = 256 * 1024
HSA_QUEUE_SDMA_BY_ENG_ID = 3
HSA_QUEUE_PRIORITY_MAXIMUM = 3

_KFD_TOPO = "/sys/class/kfd/kfd/topology/nodes"

_HELPER_SRC = r"""
#include <hsakmt/hsakmt.h>
#include <cstdint>
#include <cstring>

extern "C" {

static int g_open = 0;

int xs_open() {
  if (g_open++) return 0;
  HSAKMT_STATUS s = hsaKmtOpenKFD();
  if (s != HSAKMT_STATUS_SUCCESS) { g_open = 0; return -100 - (int)s; }
  HsaSystemProperties sys;
  memset(&sys, 0, sizeof(sys));
  s = hsaKmtAcquireSystemProperties(&sys);
  if (s != HSAKMT_STATUS_SUCCESS) return -200 - (int)s;
  return 0;
}

int xs_close() {
  if (g_open == 0 || --g_open) return 0;
  hsaKmtReleaseSystemProperties();
  return hsaKmtCloseKFD() == HSAKMT_STATUS_SUCCESS ? 0 : -1;
}

// libhsakmt numbers only the nodes this process can open; match by KFD gpu_id.
int xs_node_for_gpu_id(uint64_t gpu_id, uint32_t* node) {
  HsaSystemProperties sys;
  memset(&sys, 0, sizeof(sys));
  if (hsaKmtAcquireSystemProperties(&sys) != HSAKMT_STATUS_SUCCESS) return -1;
  for (uint32_t n = 0; n < sys.NumNodes; ++n) {
    HsaNodeProperties p;
    memset(&p, 0, sizeof(p));
    if (hsaKmtGetNodeProperties(n, &p) == HSAKMT_STATUS_SUCCESS && p.KFDGpuID == gpu_id) {
      *node = n;
      return 0;
    }
  }
  return -2;
}

// out: ring, queue id, rptr addr, wptr addr, doorbell addr.
int xs_create(uint32_t node, uint32_t engine, uint64_t ring_bytes, int priority, uint64_t* out) {
  HsaMemFlags f;
  memset(&f, 0, sizeof(f));
  f.ui32.NonPaged = 1;
  f.ui32.HostAccess = 1;
  f.ui32.PageSize = HSA_PAGE_SIZE_4KB;
  f.ui32.NoNUMABind = 1;
  f.ui32.ExecuteAccess = 1;
  f.ui32.Uncached = 1;
  void* ring = nullptr;
  HSAKMT_STATUS s = hsaKmtAllocMemory(node, ring_bytes, f, &ring);
  if (s != HSAKMT_STATUS_SUCCESS) return -100 - (int)s;
  s = hsaKmtMapMemoryToGPU(ring, ring_bytes, nullptr);
  if (s != HSAKMT_STATUS_SUCCESS) {
    hsaKmtFreeMemory(ring, ring_bytes);
    return -200 - (int)s;
  }
  memset(ring, 0, ring_bytes);
  HsaQueueResource q;
  memset(&q, 0, sizeof(q));
  s = hsaKmtCreateQueueExt(node, (HSA_QUEUE_TYPE)HSA_QUEUE_SDMA_BY_ENG_ID, 100,
                           (HSA_QUEUE_PRIORITY)priority, engine, ring, ring_bytes, nullptr, &q);
  if (s != HSAKMT_STATUS_SUCCESS) {
    hsaKmtUnmapMemoryToGPU(ring);
    hsaKmtFreeMemory(ring, ring_bytes);
    return -300 - (int)s;
  }
  out[0] = (uint64_t)ring;
  out[1] = (uint64_t)q.QueueId;
  out[2] = (uint64_t)q.Queue_read_ptr_aql;
  out[3] = (uint64_t)q.Queue_write_ptr_aql;
  out[4] = (uint64_t)q.Queue_DoorBell_aql;
  return 0;
}

int xs_destroy(uint64_t queue_id, uint64_t ring, uint64_t ring_bytes) {
  int rc = 0;
  if (hsaKmtDestroyQueue((HSA_QUEUEID)queue_id) != HSAKMT_STATUS_SUCCESS) rc = -1;
  if (hsaKmtUnmapMemoryToGPU((void*)ring) != HSAKMT_STATUS_SUCCESS) rc = -2;
  if (hsaKmtFreeMemory((void*)ring, ring_bytes) != HSAKMT_STATUS_SUCCESS) rc = -3;
  return rc;
}

uint64_t xs_read_u64(uint64_t addr) { return *(volatile uint64_t*)addr; }

}  // extern "C"
"""


def _sdk_core() -> str:
    spec = importlib.util.find_spec("_rocm_sdk_core")
    if spec is not None and spec.submodule_search_locations:
        return next(iter(spec.submodule_search_locations))
    root = os.environ.get("ROCM_PATH", "/opt/rocm")
    if os.path.exists(os.path.join(root, "lib", "libhsakmt.a")):
        return root
    raise RuntimeError(
        "no ROCm SDK with libhsakmt.a found (_rocm_sdk_core or ROCM_PATH)"
    )


def _build_dir() -> str:
    d = os.environ.get("AITER_TP_SDMA_BUILD_DIR") or os.path.join(
        os.path.expanduser("~"), ".aiter", "tp_sdma"
    )
    os.makedirs(d, exist_ok=True)
    return d


def build_helper(
    src: str, stem: str, extra: list[str] | None = None, hsakmt: bool = True
) -> str:
    """Compile ``src`` into a shared library once per source hash; return its path.
    ``hsakmt`` links the SDK's static thunk; ``extra`` are more link arguments."""
    core = _sdk_core()
    sysdeps = os.path.join(core, "lib", "rocm_sysdeps", "lib")
    tag = hashlib.sha256(
        (src + core + " ".join(extra or []) + str(hsakmt)).encode()
    ).hexdigest()[:16]
    out = os.path.join(_build_dir(), f"{stem}_{tag}.so")
    if os.path.exists(out):
        return out
    src_path = out[:-3] + ".cpp"
    with open(src_path, "w") as f:
        f.write(src)
    libs = []
    for name in (
        "librocm_sysdeps_drm_amdgpu.so.1",
        "librocm_sysdeps_drm.so.2",
        "librocm_sysdeps_numa.so.1",
    ):
        hit = glob.glob(os.path.join(sysdeps, name))
        if hit:
            libs.append(hit[0])
    tmp = f"{out}.{os.getpid()}.tmp"
    cmd = [
        os.environ.get("CXX", "c++"),
        "-O2",
        "-fPIC",
        "-shared",
        "-std=c++17",
        f"-I{os.path.join(core, 'include')}",
        src_path,
        "-o",
        tmp,
        *(
            [
                "-Wl,--whole-archive",
                os.path.join(core, "lib", "libhsakmt.a"),
                "-Wl,--no-whole-archive",
                *libs,
            ]
            if hsakmt
            else []
        ),
        f"-Wl,-rpath,{sysdeps}",
        f"-Wl,-rpath,{os.path.join(core, 'lib')}",
        "-ldl",
        "-lpthread",
        *(extra or []),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    os.replace(tmp, out)
    return out


_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(build_helper(_HELPER_SRC, "xs_queues"))
        lib.xs_open.restype = ctypes.c_int
        lib.xs_close.restype = ctypes.c_int
        lib.xs_node_for_gpu_id.argtypes = [
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.xs_create.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.xs_destroy.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        lib.xs_read_u64.argtypes = [ctypes.c_uint64]
        lib.xs_read_u64.restype = ctypes.c_uint64
        _LIB = lib
    return _LIB


# --- KFD topology (sysfs node ids) -----------------------------------------


def _props(path: str) -> dict:
    out = {}
    try:
        with open(path) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2:
                    out[parts[0]] = int(parts[1], 0)
    except OSError:
        pass
    return out


def _gpu_id(node: int) -> int:
    try:
        with open(f"{_KFD_TOPO}/{node}/gpu_id") as f:
            return int(f.read().strip() or 0)
    except OSError:
        return 0


def _kfd_nodes() -> list[int]:
    return sorted(int(n) for n in os.listdir(_KFD_TOPO) if n.isdigit())


def pci_bus_id(device: int) -> tuple[int, int, int, int]:
    """(domain, bus, dev, fn) of a HIP device ordinal."""
    from aiter.jit.utils.hip_runtime import load_hip_runtime

    hip = load_hip_runtime()
    buf = ctypes.create_string_buffer(64)
    err = hip.hipDeviceGetPCIBusId(buf, ctypes.c_int(64), ctypes.c_int(int(device)))
    if err != 0:
        raise RuntimeError(f"hipDeviceGetPCIBusId({device}) failed: {err}")
    dom, bus, rest = buf.value.decode().split(":")
    dev, fn = rest.split(".")
    return int(dom, 16), int(bus, 16), int(dev, 16), int(fn, 16)


def kfd_node_for_device(device: int) -> int:
    dom, bus, dev, fn = pci_bus_id(device)
    loc = (bus << 8) | (dev << 3) | fn
    for n in _kfd_nodes():
        p = _props(f"{_KFD_TOPO}/{n}/properties")
        if p.get("location_id") == loc and p.get("domain", 0) == dom and _gpu_id(n):
            return n
    raise RuntimeError(
        f"no KFD node for HIP device {device} ({dom:x}:{bus:x}:{dev:x}.{fn})"
    )


def recommended_engine_mask(src_node: int, dst_node: int) -> int:
    for d in ("io_links", "p2p_links"):
        base = f"{_KFD_TOPO}/{src_node}/{d}"
        if not os.path.isdir(base):
            continue
        for link in sorted(os.listdir(base), key=int):
            p = _props(f"{base}/{link}/properties")
            if p.get("node_to") == dst_node:
                return int(p.get("recommended_sdma_engine_id_mask", 0))
    return 0


def engine_for(src_node: int, dst_node: int, q: int, second_engine: str) -> int:
    mask = recommended_engine_mask(src_node, dst_node)
    engines = [b for b in range(32) if mask >> b & 1]
    if not engines:
        raise RuntimeError(
            f"KFD recommends no SDMA engine for node {src_node} -> {dst_node}"
        )
    if q == 0:
        return engines[0]
    if second_engine == "sibling":
        return engines[0] ^ 1 if len(engines) == 1 else engines[1]
    return engines[q % len(engines)]


# --- IPC helpers ------------------------------------------------------------


def alloc_uncached(nbytes: int) -> int:
    from aiter.ops.flydsl.quick_allreduce_int4_ipc import UncachedIpcHeap

    return UncachedIpcHeap.alloc_uncached(nbytes)


def free_device(ptr: int) -> None:
    from aiter.ops.flydsl.quick_allreduce_int4_ipc import UncachedIpcHeap

    UncachedIpcHeap.free_device_mem(ptr)


def ipc_handle(ptr: int) -> bytes:
    from aiter.ops.flydsl.quick_allreduce_int4_ipc import UncachedIpcHeap

    return UncachedIpcHeap.get_mem_handle_bytes(ptr)


def ipc_open(handle: bytes) -> int:
    from aiter.ops.flydsl.quick_allreduce_int4_ipc import UncachedIpcHeap

    return UncachedIpcHeap.open_mem_handle(handle)


def ipc_close(ptr: int) -> None:
    from aiter.ops.flydsl.quick_allreduce_int4_ipc import UncachedIpcHeap

    UncachedIpcHeap.close_mem_handle(ptr)


def exchange_ptrs(group, rank: int, world: int, ptr: int) -> list[int]:
    """All-gather an IPC handle of ``ptr`` over ``group`` (gloo); return the
    peer-mapped base of every rank (this rank's entry is ``ptr``)."""
    import torch.distributed as dist

    handles = [None] * world
    dist.all_gather_object(handles, ipc_handle(ptr), group=group)
    return [ptr if r == rank else ipc_open(h) for r, h in enumerate(handles)]


# --- queues -----------------------------------------------------------------


@dataclass
class _Queue:
    peer: int
    q: int
    engine: int
    ring: int
    queue_id: int
    rptr: int
    wptr: int
    doorbell: int
    shadow: int


class SdmaQueues:
    """One rank's SDMA queues to its peers plus the device handle table.

    ``peer_devices[r]`` is the HIP ordinal of rank r's GPU as seen from this
    process. This rank's row is zero unless ``loopback`` (a queue on general
    engine 0/1 copying within the GPU, for single-GPU tests).
    """

    def __init__(
        self,
        rank: int,
        world: int,
        device: int,
        peer_devices: list[int],
        q_per_peer: int = 1,
        ring_bytes: int = RING_BYTES_DEFAULT,
        second_engine: str = "same",
        priority: int = HSA_QUEUE_PRIORITY_MAXIMUM,
        loopback: bool = False,
        allow_sibling: bool = False,
    ):
        if q_per_peer not in (1, 2):
            raise ValueError(f"q_per_peer={q_per_peer} not in (1, 2)")
        if ring_bytes & (ring_bytes - 1) or ring_bytes < 4096:
            raise ValueError("ring_bytes must be a power of two >= 4096")
        if second_engine not in ("same", "sibling"):
            raise ValueError(f"second_engine={second_engine!r}")
        if second_engine == "sibling" and q_per_peer > 1 and not allow_sibling:
            raise ValueError(SIBLING_UNSAFE)
        self.rank, self.world, self.q_per_peer = rank, world, q_per_peer
        self.ring_bytes = ring_bytes
        self.device = torch.device("cuda", device)
        lib = _lib()
        rc = lib.xs_open()
        if rc:
            raise RuntimeError(f"hsaKmtOpenKFD failed: {rc}")
        self._opened = True
        self.queues: list[_Queue] = []
        src_node = kfd_node_for_device(device)
        hk = ctypes.c_uint32(0)
        rc = lib.xs_node_for_gpu_id(_gpu_id(src_node), ctypes.byref(hk))
        if rc:
            raise RuntimeError(f"no libhsakmt node for KFD node {src_node}: {rc}")
        self.kfd_node, self.hsakmt_node = src_node, hk.value
        nq = max(world * q_per_peer, MIN_ROWS)
        self.quiet = alloc_uncached(nq * 8)
        self.err = alloc_uncached(64)
        rows = torch.zeros((nq, HANDLE_WORDS), dtype=torch.int64)
        try:
            for peer in range(world):
                if peer == rank and not loopback:
                    continue
                dst_node = kfd_node_for_device(peer_devices[peer])
                for q in range(q_per_peer):
                    if peer == rank:
                        # No self io_link, so no recommended engine: a general one.
                        eng = q % 2
                    else:
                        eng = engine_for(src_node, dst_node, q, second_engine)
                    out = (ctypes.c_uint64 * 5)()
                    rc = lib.xs_create(self.hsakmt_node, eng, ring_bytes, priority, out)
                    if rc:
                        raise RuntimeError(
                            f"SDMA queue create failed (peer {peer}, engine {eng}): {rc}"
                        )
                    shadow = alloc_uncached(ring_bytes)
                    qu = _Queue(
                        peer, q, eng, out[0], out[1], out[2], out[3], out[4], shadow
                    )
                    self.queues.append(qu)
                    i = peer * q_per_peer + q
                    wp = int(lib.xs_read_u64(qu.wptr))
                    rows[i, H_RING] = qu.ring
                    rows[i, H_RING_BYTES] = ring_bytes
                    rows[i, H_RPTR] = qu.rptr
                    rows[i, H_WPTR] = qu.wptr
                    rows[i, H_DOORBELL] = qu.doorbell
                    rows[i, H_RESERVE] = wp
                    rows[i, H_COMMIT] = wp
                    rows[i, H_RPTR_CACHE] = int(lib.xs_read_u64(qu.rptr))
                    rows[i, H_QUIET_ADDR] = self.quiet + 8 * i
                    rows[i, H_QUIET_SEQ] = 0
                    rows[i, H_ENGINE] = eng
                    rows[i, H_PEER] = peer
                    rows[i, H_SHADOW] = shadow
                    rows[i, H_VALID] = 1
                    rows[i, H_ERR] = self.err
        except Exception:
            self.close()
            raise
        self.handles = rows.to(self.device)
        self._rows_host = rows

    @property
    def handles_ptr(self) -> int:
        return int(self.handles.data_ptr())

    def engines(self) -> list[tuple[int, int, int]]:
        return [(q.peer, q.q, q.engine) for q in self.queues]

    def hw_pointers(self) -> list[tuple[int, int]]:
        """(rptr, wptr) bytes of every queue, read from the host."""
        lib = _lib()
        return [
            (int(lib.xs_read_u64(q.rptr)), int(lib.xs_read_u64(q.wptr)))
            for q in self.queues
        ]

    def read_err(self) -> int:
        """The sticky error word (``ERR_*`` bits of ``sdma_pkt``)."""
        torch.cuda.synchronize(self.device)
        v = ctypes.c_int32(0)
        from aiter.ops.flydsl.quick_allreduce_int4_ipc import UncachedIpcHeap

        hip = UncachedIpcHeap._load_hip()
        hip.hipMemcpy(ctypes.byref(v), ctypes.c_void_p(self.err), ctypes.c_size_t(4), 2)
        return int(v.value)

    def clear_err(self) -> None:
        torch.cuda.synchronize(self.device)
        from aiter.ops.flydsl.quick_allreduce_int4_ipc import UncachedIpcHeap

        hip = UncachedIpcHeap._load_hip()
        hip.hipMemset(ctypes.c_void_p(self.err), 0, ctypes.c_size_t(4))
        torch.cuda.synchronize(self.device)

    def reset_quiet(self) -> None:
        """Zero the quiet words and sequence counters (no puts in flight)."""
        torch.cuda.synchronize(self.device)
        from aiter.ops.flydsl.quick_allreduce_int4_ipc import UncachedIpcHeap

        hip = UncachedIpcHeap._load_hip()
        hip.hipMemset(
            ctypes.c_void_p(self.quiet), 0, ctypes.c_size_t(8 * len(self._rows_host))
        )
        self.handles[:, H_QUIET_SEQ] = 0
        torch.cuda.synchronize(self.device)

    def close(self) -> None:
        if not getattr(self, "_opened", False):
            return
        torch.cuda.synchronize(self.device)
        lib = _lib()
        for q in self.queues:
            lib.xs_destroy(q.queue_id, q.ring, self.ring_bytes)
            free_device(q.shadow)
        self.queues = []
        if getattr(self, "quiet", 0):
            free_device(self.quiet)
            self.quiet = 0
        if getattr(self, "err", 0):
            free_device(self.err)
            self.err = 0
        lib.xs_close()
        self._opened = False
