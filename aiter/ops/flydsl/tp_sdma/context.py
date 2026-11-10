# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Per-TP-group context of the TP combine (``kernels/tp_sdma/combine.py``).

Owns, per rank:

- one IPC-shared uncached buffer ``[flags 4 KiB | RS inbox x2 | AG inbox x2]``
  (the two copies of each inbox alternate by call-epoch parity);
- a device table of the W peers' IPC base addresses (``peer_tab``);
- a local uncached ``send`` buffer (owner-sliced packed blocks for SDMA /
  cu_push puts);
- ``ctrl`` (int32[64], zeroed per call with ``hipMemsetAsync``), the sticky
  ``err`` word (int32[4]) and the device ``epoch`` word;
- the SDMA transports listed in ``sdma`` (``own_pkt``: user-mode SDMA queues,
  one per peer and ``q_per_peer``; ``host_gated``: ROCr copies pre-armed by the
  host per call, eager only), created through ``xport_sdma.init_handles``.
  ``xh_for(kind)`` is the device handle table the kernel takes (0 for the CU
  transports).

Everything is allocated in ``__init__`` (collective over the group), never
under graph capture. ``close()`` frees it.
"""

from __future__ import annotations

import ctypes

import torch
import torch.distributed as dist

from ..kernels.tp_sdma import codec
from ..kernels.tp_sdma.combine import CTRL_WORDS, FLAG_BYTES, row_unit
from ..quick_allreduce_int4_ipc import UncachedIpcHeap

ERR_NAMES = {1: "RS flag timeout", 2: "AG flag timeout", 4: "local counter timeout"}


class _CudaArray:
    """``__cuda_array_interface__`` view of raw device memory."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "version": 3,
        }


class TpCombineContext:
    """IPC inboxes, flags and control words of one TP group.

    Args:
        group: a non-NCCL (gloo) process group over the TP ranks, used to
            exchange IPC handles.
        device: this rank's CUDA device.
        max_rows: largest token count ``T`` a call may use.
        model_dim: ``D``.
        wires: wire formats the inboxes must hold (sized for the largest).
        sdma: SDMA transports to create (``"own_pkt"``, ``"host_gated"``).
        q_per_peer: queues per peer of ``own_pkt`` (1, or 2 to keep RS and AG
            apart).
        peer_devices: HIP ordinal of every rank's GPU in this process
            (default: rank r on device r).
    """

    def __init__(
        self,
        *,
        group,
        device,
        max_rows: int,
        model_dim: int,
        wires=("int4", "bf16"),
        sdma=(),
        q_per_peer: int = 1,
        peer_devices=None,
    ):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("TpCombineContext must be built outside graph capture")
        self.group = group
        self.rank = dist.get_rank(group=group)
        self.world = dist.get_world_size(group=group)
        if self.world not in (2, 4, 8):
            raise ValueError(f"TP size must be 2, 4 or 8, got {self.world}")
        self.device = torch.device(device)
        self.model_dim = int(model_dim)
        self.row_unit = row_unit(self.model_dim, self.world)
        self.max_rows = int(max_rows)
        rows_pad = -(-self.max_rows // self.row_unit) * self.row_unit
        blocks = rows_pad * self.model_dim // codec.BLOCK_ELEMS
        bb = max(codec.block_bytes(w) for w in wires)
        self.wires = tuple(wires)
        self.inbox_bytes = blocks * bb
        self.ipc_bytes = FLAG_BYTES + 4 * self.inbox_bytes
        if self.ipc_bytes >= 2**31:
            raise ValueError(
                f"inboxes of {self.ipc_bytes} B exceed the 2 GiB i32 offset range; "
                "lower max_rows or drop the bf16 wire"
            )
        self.host_epoch = 0
        self.transports = {}
        self.q_per_peer = int(q_per_peer)
        self._peer_bases = [None] * self.world
        self._ipc = None
        self._send = None
        try:
            with torch.cuda.device(self.device):
                self._ipc = UncachedIpcHeap.alloc_uncached(self.ipc_bytes)
                self._send = UncachedIpcHeap.alloc_uncached(self.inbox_bytes)
                handle = UncachedIpcHeap.get_mem_handle_bytes(self._ipc)
                metas = UncachedIpcHeap.gather_object_list_via_broadcast(group, handle)
                bases = []
                for r in range(self.world):
                    if r == self.rank:
                        bases.append(self._ipc)
                    else:
                        b = int(UncachedIpcHeap.open_mem_handle(bytes(metas[r])))
                        self._peer_bases[r] = b
                        bases.append(b)
                self.peer_bases = bases
                self.peer_tab = torch.tensor(
                    bases, dtype=torch.int64, device=self.device
                )
                self.ctrl = torch.zeros(
                    CTRL_WORDS, dtype=torch.int32, device=self.device
                )
                self.err = torch.zeros(4, dtype=torch.int32, device=self.device)
                self.epoch = torch.zeros(1, dtype=torch.int32, device=self.device)
                torch.cuda.synchronize(self.device)
                if sdma:
                    from ..kernels.tp_sdma import xport_sdma

                    if peer_devices is None:
                        peer_devices = list(range(self.world))
                    for kind in sdma:
                        kw = (
                            {"q_per_peer": self.q_per_peer} if kind == "own_pkt" else {}
                        )
                        self.transports[kind] = xport_sdma.init_handles(
                            kind,
                            self.rank,
                            self.world,
                            self.device.index,
                            list(peer_devices),
                            **kw,
                        )
        except Exception:
            self.close()
            raise
        dist.barrier(group=group)

    def xh_for(self, kind: str) -> int:
        """Device handle table of transport ``kind`` (0 for the CU kinds)."""
        if kind in ("cu_push", "cu_direct"):
            return 0
        tr = self.transports.get(kind)
        if tr is None:
            raise ValueError(
                f"xport={kind!r}: the context was built without it (pass sdma=({kind!r},))"
            )
        return int(tr.handles_ptr)

    def next_epoch(self) -> int:
        """The epoch the next combine call will use (mirrors the device word)."""
        e = (self.host_epoch + 1) & 0xFFFFFFFF
        return e or 1

    @property
    def ipc_base(self) -> int:
        return int(self._ipc)

    @property
    def send_ptr(self) -> int:
        return int(self._send)

    def ag_inbox(self, parity: int, nbytes: int | None = None) -> torch.Tensor:
        """uint8 view of this rank's AG inbox of ``parity`` (packed gathered X)."""
        off = FLAG_BYTES + (2 + int(parity)) * self.inbox_bytes
        n = self.inbox_bytes if nbytes is None else int(nbytes)
        return torch.as_tensor(_CudaArray(self._ipc + off, n), device=self.device)

    def check_error(self) -> None:
        """Raise if any combine call recorded a timeout (synchronizes)."""
        code = int(self.err[0].item())
        for kind, tr in self.transports.items():
            terr = tr.read_err()
            if terr:
                raise RuntimeError(
                    f"rank {self.rank}: {kind} transport error word {terr:#x}"
                )
        if code:
            names = [v for k, v in ERR_NAMES.items() if code & k]
            raise RuntimeError(
                f"rank {self.rank}: TP combine wait timed out ({', '.join(names)}, "
                f"code {code:#x}); results of that call are invalid"
            )

    def close(self) -> None:
        for tr in getattr(self, "transports", {}).values():
            try:
                tr.close()
            except RuntimeError:
                pass
        self.transports = {}
        for b in self._peer_bases:
            if b is not None:
                try:
                    UncachedIpcHeap.close_mem_handle(int(b))
                except RuntimeError:
                    pass
        self._peer_bases = []
        for name in ("_send", "_ipc"):
            ptr = getattr(self, name, None)
            if ptr:
                try:
                    UncachedIpcHeap.free_device_mem(ptr)
                except RuntimeError:
                    pass
                setattr(self, name, None)

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            return


__all__ = ["TpCombineContext", "ctypes"]
