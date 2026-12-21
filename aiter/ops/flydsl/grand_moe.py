# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Public host API and context manager for Grand MoE (gfx950)."""

from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass

import torch
import torch.distributed as dist

import aiter
from aiter.ops.flydsl.ipc_heap import IpcHeap
from aiter.ops.flydsl.kernels.grand_moe import ctrl_layout as cl
from aiter.ops.flydsl.kernels.grand_moe import pipeline as _pipe
from aiter.ops.flydsl.kernels.grand_moe import sdma_device as sdma
from aiter.ops.shuffle import shuffle_scale, shuffle_weight
from aiter.utility.fp4_utils import e8m0_shuffle


class _DeviceBytesView:
    """Minimal __cuda_array_interface__ wrapper over a raw device pointer."""

    def __init__(self, ptr: int, nbytes: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "version": 3,
        }


def _align_4k(nbytes: int) -> int:
    return ((nbytes + 4095) // 4096) * 4096


def prepare_grand_moe_weights(
    w1_raw: torch.Tensor,
    w2_raw: torch.Tensor,
    w1_scale_raw: torch.Tensor,
    w2_scale_raw: torch.Tensor,
    *,
    gate_mode: str = "separated",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Preshuffle (w1, w2, w1_scale, w2_scale) into Grand MoE layout."""
    if gate_mode not in ("separated", "interleave"):
        raise ValueError(
            f"Unsupported gate_mode={gate_mode!r}; expected 'separated' or 'interleave'"
        )
    e_loc = w1_raw.shape[0]
    is_interleave = gate_mode == "interleave"
    w1_shuf = shuffle_weight(
        w1_raw,
        layout=(16, 16),
        is_guinterleave=is_interleave,
        gate_up=is_interleave,
    ).contiguous()
    w2_shuf = shuffle_weight(w2_raw, layout=(16, 16)).contiguous()
    if is_interleave:
        w1s_shuf = shuffle_scale(
            w1_scale_raw.reshape(e_loc * w1_raw.shape[1], w1_scale_raw.shape[-1]),
            experts_cnt=e_loc,
            is_guinterleave=True,
            gate_up=True,
        ).contiguous()
    else:
        w1s_shuf = e8m0_shuffle(
            w1_scale_raw.reshape(e_loc * w1_raw.shape[1], w1_scale_raw.shape[-1])
        ).contiguous()
    w2s_shuf = e8m0_shuffle(
        w2_scale_raw.reshape(e_loc * w2_raw.shape[1], w2_scale_raw.shape[-1])
    ).contiguous()
    return w1_shuf, w2_shuf, w1s_shuf, w2s_shuf


@dataclass
class GrandMoeResult:
    out: torch.Tensor
    residual_out: torch.Tensor | None = None
    out_scale: torch.Tensor | None = None
    row_start: int = 0
    valid_rows: int = 0
    padded_rows: int = 0


_CTX_CACHE: dict[tuple, GrandMoeContext] = {}


class GrandMoeContext:
    """Reference-counted per-(process_group, tp_size, ep_size) IPC, libhsakmt SDMA queue,
    TP2 relay queue, and MALL-sized workspace manager (CUDA-graph safe after construction).
    """

    def __init__(
        self,
        group: dist.ProcessGroup | None,
        *,
        tp_size: int = 8,
        ep_size: int = 1,
        max_tokens: int = 16384,
        model_dim: int = 3584,
        inter_dim_total: int = 3072,
        num_experts_total: int = 896,
        topk: int = 16,
        tp2_relays: int = 0,
        relay_devices: tuple[int, ...] | None = None,
        slot_id: int = 0,
        device: torch.device | int | None = None,
    ) -> None:
        if tp_size < 1 or ep_size < 1:
            raise ValueError(f"tp_size={tp_size}, ep_size={ep_size} must be >= 1")
        world = tp_size * ep_size
        if world not in (1, 2, 4, 8):
            raise ValueError(f"tp_size * ep_size = {world} must be in (1, 2, 4, 8)")
        if model_dim not in cl.SUPPORTED_MODEL_DIMS:
            raise ValueError(f"Unsupported model_dim={model_dim}")
        if inter_dim_total % tp_size != 0:
            raise ValueError(
                f"inter_dim_total={inter_dim_total} must be divisible by tp_size={tp_size}"
            )
        if num_experts_total % ep_size != 0:
            raise ValueError(
                f"num_experts_total={num_experts_total} must be divisible by ep_size={ep_size}"
            )
        if tp2_relays < 0 or tp2_relays > 6:
            raise ValueError(f"tp2_relays must be in [0, 6], got {tp2_relays}")
        if tp2_relays > 0 and world != 2:
            raise ValueError("tp2_relays > 0 requires tp_size * ep_size == 2")

        self.world = world
        self.tp_size = tp_size
        self.ep_size = ep_size
        self.max_tokens = max_tokens
        self.model_dim = model_dim
        self.inter_dim_total = inter_dim_total
        self.i_loc = inter_dim_total // tp_size
        self.num_experts_total = num_experts_total
        self.e_loc = num_experts_total // ep_size
        self.topk = topk
        self.tp2_relays = tp2_relays
        self.slot_id = slot_id

        l_rows_max = cl.sp_owner_rows(max_tokens, world)
        self.l_rows_max = l_rows_max
        max_t_padded = world * l_rows_max

        m_partial_rows_max = max_t_padded * topk
        if m_partial_rows_max * 1024 > 0x7FFFF000:
            raise ValueError(
                f"max_t_padded ({max_t_padded}) * topk ({topk}) * 1024 exceeds 2 GiB SRD bound"
            )

        if device is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        elif isinstance(device, int):
            self.device = torch.device("cuda", device)
        else:
            self.device = torch.device(device)

        self.group = group
        if world > 1:
            if group is None:
                if not dist.is_initialized():
                    raise RuntimeError(
                        "torch.distributed must be initialized when world > 1"
                    )
                self.group = dist.group.WORLD
            self.rank = dist.get_rank(self.group)
            if dist.get_world_size(self.group) != world:
                raise ValueError(
                    f"group world_size={dist.get_world_size(self.group)} != {world}"
                )
        else:
            self.rank = 0

        self.ep_rank = self.rank // tp_size
        self.tp_rank = self.rank % tp_size

        # Sizing for uncached IPC arena (flags + combine + allgather) and fine-grained disp_payload_heap
        disp_row_bytes = model_dim + (model_dim // 32) + topk * 8 + 4
        self.disp_slot_bytes = _align_4k(world * l_rows_max * disp_row_bytes)
        max_d_wire_pitch = (model_dim // 512) * 1024
        self.comb_slot_bytes = _align_4k(world * l_rows_max * max_d_wire_pitch)
        self.ag_slot_bytes = (
            _align_4k(2 * world * l_rows_max * model_dim * 2) if world > 1 else 0
        )

        self.disp_slot0_off = 0
        self.disp_pay_total_bytes = 2 * self.disp_slot_bytes
        self.comb_slot0_off = cl.FLAG_REGION_BYTES
        self.ag_slot0_off = self.comb_slot0_off + 2 * self.comb_slot_bytes
        self.halo_slot_bytes = (
            _align_4k(cl.MAX_HALO_ROWS * model_dim * 2) if world > 1 else 0
        )
        self.halo_slot0_off = self.ag_slot0_off + 2 * self.ag_slot_bytes
        self.ipc_total_bytes = (
            self.halo_slot0_off + cl.HALO_SLOTS * self.halo_slot_bytes
        )

        self._closed = False
        self._peer_ipc_handles: list[int] = []
        self._peer_disp_pay_handles: list[int] = []
        self._relay_queues: list[tuple[int, int, int]] = []
        self._relay_shadows: list[int] = []
        self._peer_ipc_addrs: list[int] = []
        self._peer_disp_pay_addrs: list[int] = []
        self.sdma_queues: sdma.GrandSdmaQueues | None = None
        self.poll_ready_va = 0
        self.relay_handles_va = 0
        self.relay_devices: tuple[int, ...] = ()
        self.relay_bounce_tab: torch.Tensor | None = None
        self.relay_poll_tab: torch.Tensor | None = None
        self.ipc_me_va = 0
        self.disp_pay_me_va = 0
        self._ipc_local_tensor: torch.Tensor | None = None
        self.direct_comb_ipc_me_va = 0
        self._direct_comb_ipc_handles: list[int] = []
        self._direct_comb_local_tensor: torch.Tensor | None = None
        self.peer_direct_comb_tab: torch.Tensor | None = None
        self.direct_comb_slot_bytes = 0
        self.direct_comb_s8_off = 0
        self.direct_comb_orig_row_off = 0

        if world > 1:
            cur_hip = (
                self.device.index
                if self.device.index is not None
                else torch.cuda.current_device()
            )
            peer_hip_devices: list[int] = [0] * world
            dist.all_gather_object(peer_hip_devices, int(cur_hip), group=self.group)

            hip = IpcHeap._load_hip()
            hip.hipGetLastError.restype = ctypes.c_int
            for p_dev in peer_hip_devices:
                if p_dev != cur_hip and torch.cuda.can_device_access_peer(
                    cur_hip, p_dev
                ):
                    err = hip.hipDeviceEnablePeerAccess(int(p_dev), 0)
                    if err != 0:
                        hip.hipGetLastError()

            self.ipc_me_va = IpcHeap.alloc(self.ipc_total_bytes, fill=0)
            my_handle = IpcHeap.get_mem_handle_bytes(self.ipc_me_va)
            all_handles: list[bytes] = [b""] * world
            dist.all_gather_object(all_handles, my_handle, group=self.group)

            peer_addrs: list[int] = []
            for r in range(world):
                if r == self.rank:
                    peer_addrs.append(self.ipc_me_va)
                else:
                    p_va = IpcHeap.open_mem_handle(all_handles[r])
                    self._peer_ipc_handles.append(p_va)
                    peer_addrs.append(p_va)
            self.peer_ipc_tab = torch.tensor(
                peer_addrs, dtype=torch.int64, device=self.device
            )
            self._peer_ipc_addrs = peer_addrs

            self.disp_pay_me_va = IpcHeap.alloc(
                self.disp_pay_total_bytes,
                flags=IpcHeap._HIP_DEVICE_MALLOC_FINEGRAINED,
                fill=0,
            )
            my_pay_handle = IpcHeap.get_mem_handle_bytes(self.disp_pay_me_va)
            all_pay_handles: list[bytes] = [b""] * world
            dist.all_gather_object(all_pay_handles, my_pay_handle, group=self.group)

            peer_pay_addrs: list[int] = []
            for r in range(world):
                if r == self.rank:
                    peer_pay_addrs.append(self.disp_pay_me_va)
                else:
                    p_pay_va = IpcHeap.open_mem_handle(all_pay_handles[r])
                    self._peer_disp_pay_handles.append(p_pay_va)
                    peer_pay_addrs.append(p_pay_va)
            self.peer_disp_pay_tab = torch.tensor(
                peer_pay_addrs, dtype=torch.int64, device=self.device
            )
            self._peer_disp_pay_addrs = peer_pay_addrs

            relay_bounce_bytes = 0
            if tp2_relays > 0:
                if relay_devices is None or len(relay_devices) < tp2_relays:
                    raise ValueError(f"relay_devices must have >= {tp2_relays} entries")
                self.poll_ready_va = IpcHeap.alloc(16384, fill=0)
                n_stripes = 1 + tp2_relays
                stripe_rows_max = (l_rows_max + n_stripes - 1) // n_stripes
                max_d_wire_int4 = (model_dim // 512) * cl.INT4_BLOCK_BYTES
                relay_bounce_bytes = _align_4k(4 * stripe_rows_max * max_d_wire_int4)

            self.sdma_queues = sdma.GrandSdmaQueues(
                self.rank,
                world,
                peer_hip_devices,
                tp2_relays=tp2_relays,
                relay_hip_devices=tuple(relay_devices or ()),
                relay_bounce_bytes=relay_bounce_bytes,
                poll_ready_va=self.poll_ready_va,
            )
            if tp2_relays > 0:
                self.relay_devices = tuple(relay_devices[:tp2_relays])
                self.relay_bounce_tab = torch.tensor(
                    self.sdma_queues.relay_bounce_vas,
                    dtype=torch.int64,
                    device=self.device,
                )
                self.relay_poll_tab = torch.tensor(
                    self.sdma_queues.relay_poll_vas,
                    dtype=torch.int64,
                    device=self.device,
                )
                self._init_tp2_relay_queues(
                    peer_hip_devices, tuple(relay_devices[:tp2_relays])
                )

            self.sdma_handles_va = self.sdma_queues.handles_va
            self.err_va = self.sdma_queues.err_va
            self._err_buf = None
        else:
            self._ipc_local_tensor = torch.zeros(
                self.ipc_total_bytes, dtype=torch.uint8, device=self.device
            )
            self.ipc_me_va = int(self._ipc_local_tensor.data_ptr())
            self.peer_ipc_tab = torch.tensor(
                [self.ipc_me_va], dtype=torch.int64, device=self.device
            )
            self.disp_pay_me_va = 0
            self.peer_disp_pay_tab = torch.zeros(
                1, dtype=torch.int64, device=self.device
            )
            self.sdma_handles_va = 0
            self._err_buf = torch.zeros(1, dtype=torch.int32, device=self.device)
            self.err_va = int(self._err_buf.data_ptr())

        # Control, epoch, and compute workspace
        self.ctrl = torch.zeros(
            cl.CTRL_TOTAL_WORDS, dtype=torch.int32, device=self.device
        )
        self.epoch_buf = torch.ones(1, dtype=torch.int32, device=self.device)

        max_m_padded = max_t_padded * topk + num_experts_total * 256
        self.hq = torch.zeros(
            (max_m_padded, self.i_loc), dtype=torch.uint8, device=self.device
        )
        sn8_i = ((self.i_loc // 32) + 7) // 8
        self.hss = torch.full(
            (((max_m_padded + 31) // 32) * sn8_i * 256,),
            0x7F,
            dtype=torch.uint8,
            device=self.device,
        )

        t_buckets_check = [
            tb
            for tb in (1024, 4096, 8192, 16384, 32768)
            if tb <= cl.t_bucket_for_tokens(max_tokens)
        ]
        if not t_buckets_check:
            t_buckets_check = [cl.t_bucket_for_tokens(max_tokens)]
        max_p_bd_fp8 = 512
        max_p_bd_bf16 = 512
        for tb in t_buckets_check:
            bd_1, _, _ = cl.select_bd_windows(
                model_dim,
                tb,
                small_t_fused=False,
                inter_dim_loc=self.i_loc,
                ep_size=ep_size,
                tp_size=tp_size,
                topk=topk,
                p_elem_bytes=1,
                i_loc_bytes_per_row=self.i_loc // 2,
            )
            max_p_bd_fp8 = max(max_p_bd_fp8, bd_1)
            bd_2, _, _ = cl.select_bd_windows(
                model_dim,
                tb,
                small_t_fused=False,
                inter_dim_loc=self.i_loc,
                ep_size=ep_size,
                tp_size=tp_size,
                topk=topk,
                p_elem_bytes=2,
                i_loc_bytes_per_row=self.i_loc // 2,
            )
            max_p_bd_bf16 = max(max_p_bd_bf16, bd_2)
        max_p_bd = max(max_p_bd_fp8, max_p_bd_bf16)
        p_slot_bytes = max(
            m_partial_rows_max * max_p_bd_fp8,
            m_partial_rows_max * max_p_bd_bf16 * 2,
            min(max_t_padded, 1024) * topk * model_dim * 2,
        )
        s8_slot_bytes = max(
            m_partial_rows_max * cl.s8_row_stride(max_p_bd),
            min(max_t_padded, 1024) * topk * cl.s8_row_stride(model_dim),
        )
        self.p_buf = torch.zeros(
            (2, p_slot_bytes), dtype=torch.uint8, device=self.device
        )
        self.s8_buf = torch.full(
            (2, s8_slot_bytes), 0x7F, dtype=torch.uint8, device=self.device
        )
        self.send_buf = torch.empty(
            max(
                world * l_rows_max * disp_row_bytes,
                world * l_rows_max * max_d_wire_pitch,
            ),
            dtype=torch.uint8,
            device=self.device,
        )

        self.sorted_ids = torch.empty(
            max_m_padded, dtype=torch.int32, device=self.device
        )
        self.sorted_weights = torch.empty(
            max_m_padded, dtype=torch.float32, device=self.device
        )
        self.sorted_eids = torch.empty(
            (max_m_padded + 31) // 32, dtype=torch.int32, device=self.device
        )
        self.num_valid_ids = torch.empty(2, dtype=torch.int32, device=self.device)
        self.moe_buf = torch.empty(
            (world * l_rows_max, 1), dtype=torch.bfloat16, device=self.device
        )

        ws_size = aiter.moe_sorting_opus_get_workspace_size(
            world * l_rows_max,
            num_experts_total,
            topk,
            0,
            self.device.index if self.device.index is not None else 0,
        )
        self.moe_sort_ws = torch.empty(
            max(1, ws_size), dtype=torch.uint8, device=self.device
        )

        self.tok_part_off = torch.empty(
            world * l_rows_max + 1, dtype=torch.int32, device=self.device
        )
        self.route_dst_row = torch.empty(
            max_m_padded, dtype=torch.int32, device=self.device
        )
        max_mgroups = (max_m_padded + 31) // 32
        self.hrdy_epoch = torch.zeros(
            max_mgroups * 16, dtype=torch.int32, device=self.device
        )
        self.fast_sort_ws = torch.zeros(
            5 * num_experts_total + 544, dtype=torch.int32, device=self.device
        )
        self.ep_tok_loc_excl = torch.empty(
            world * l_rows_max, dtype=torch.int32, device=self.device
        )
        self.mgroup_tab = torch.empty(
            (max_mgroups, 4), dtype=torch.int32, device=self.device
        )
        self.total_m_tiles_buf = torch.empty(1, dtype=torch.int32, device=self.device)
        self.g2_mgroup_tab = torch.empty(
            (max_mgroups, 4), dtype=torch.int32, device=self.device
        )
        self.total_g2_tiles_buf = torch.empty(1, dtype=torch.int32, device=self.device)
        self.exp_tile_offs_g2 = torch.empty(
            self.e_loc + 1, dtype=torch.int32, device=self.device
        )
        self.active_exps_g2 = torch.empty(
            self.e_loc, dtype=torch.int32, device=self.device
        )
        self.num_active_exps_g2 = torch.empty(1, dtype=torch.int32, device=self.device)
        self.ep_hit_mask = torch.empty(
            world * l_rows_max * topk, dtype=torch.int32, device=self.device
        )
        self.u_owner_buf = torch.empty(
            (l_rows_max, model_dim), dtype=torch.float32, device=self.device
        )
        self.owner_sq_buf = torch.empty(
            (l_rows_max, 16), dtype=torch.float32, device=self.device
        )

        self.disp_send_idx = torch.empty(
            (world, l_rows_max), dtype=torch.int32, device=self.device
        )
        self.disp_send_inv = torch.full(
            (l_rows_max, world), -1, dtype=torch.int32, device=self.device
        )
        self.phase_trace = torch.zeros((32, 64), dtype=torch.int64, device=self.device)
        self.disp_send_idx_scratch = torch.empty(
            (world, l_rows_max + 1), dtype=torch.int32, device=self.device
        )
        self.disp_send_cnts = torch.empty(world, dtype=torch.int32, device=self.device)
        self.disp_recv_order = torch.empty(
            (world, l_rows_max), dtype=torch.int32, device=self.device
        )
        self.disp_peer_counts = torch.empty(
            world, dtype=torch.int32, device=self.device
        )
        self.send_grp_cnts = torch.zeros(
            (world, 16), dtype=torch.int32, device=self.device
        )
        self.ep_first_grp = torch.empty(
            (world, l_rows_max), dtype=torch.int32, device=self.device
        )
        self.ep_plan_ws = torch.empty(
            (world, 32 * cl.CTRL_MAX_DISP_GRPS), dtype=torch.int32, device=self.device
        )
        self.disp_grp_tile_offs = torch.zeros(
            cl.CTRL_MAX_DISP_GRPS + 1, dtype=torch.int32, device=self.device
        )
        self.ep_pack_src_row = torch.empty(
            (world, l_rows_max), dtype=torch.int32, device=self.device
        )
        self.ep_pack_dst_slot = torch.empty(
            (l_rows_max, world), dtype=torch.int32, device=self.device
        )
        self.xq_recv_buf = torch.empty(
            (world * l_rows_max, model_dim), dtype=torch.uint8, device=self.device
        )
        self.xs_recv_buf = torch.empty(
            (world * l_rows_max, model_dim // 32), dtype=torch.uint8, device=self.device
        )
        self.ids_recv_buf = torch.empty(
            (world * l_rows_max, topk), dtype=torch.int32, device=self.device
        )
        self.w_recv_buf = torch.empty(
            (world * l_rows_max, topk), dtype=torch.float32, device=self.device
        )

        self.local_expert_mask = torch.zeros(
            num_experts_total, dtype=torch.int32, device=self.device
        )
        e_start = self.ep_rank * self.e_loc
        self.local_expert_mask[e_start : e_start + self.e_loc] = 1

        self.call_args_tab = torch.zeros(
            cl.CA_NUM_SLOTS, dtype=torch.int64, device=self.device
        )
        static_ptrs = [
            self.hq.data_ptr(),
            self.hss.data_ptr(),
            self.sorted_ids.data_ptr(),
            self.sorted_weights.data_ptr(),
            self.num_valid_ids.data_ptr(),
            self.route_dst_row.data_ptr(),
            self.p_buf[0].data_ptr(),
            self.p_buf[1].data_ptr(),
            self.s8_buf[0].data_ptr(),
            self.s8_buf[1].data_ptr(),
            self.tok_part_off.data_ptr(),
            self.disp_recv_order.data_ptr(),
            self.disp_peer_counts.data_ptr(),
            self.send_buf.data_ptr(),
            self.peer_ipc_tab.data_ptr(),
            int(self.sdma_handles_va),
            int(self.err_va),
            (
                self.relay_bounce_tab.data_ptr()
                if self.relay_bounce_tab is not None
                else 0
            ),
            (self.relay_poll_tab.data_ptr() if self.relay_poll_tab is not None else 0),
            self.g2_mgroup_tab.data_ptr(),
            self.total_g2_tiles_buf.data_ptr(),
            self.u_owner_buf.data_ptr(),
            self.owner_sq_buf.data_ptr(),
            self.mgroup_tab.data_ptr(),
            self.total_m_tiles_buf.data_ptr(),
            self.exp_tile_offs_g2.data_ptr(),
            self.active_exps_g2.data_ptr(),
            self.num_active_exps_g2.data_ptr(),
            self.disp_send_idx.data_ptr(),
            self.disp_send_cnts.data_ptr(),
            self.ctrl.data_ptr(),
            int(self.ipc_me_va),
            self.epoch_buf.data_ptr(),
            self.hrdy_epoch.data_ptr(),
            self.sorted_eids.data_ptr(),
        ]
        self.call_args_tab[: len(static_ptrs)] = torch.tensor(
            static_ptrs, dtype=torch.int64, device=self.device
        )
        self.call_args_tab[cl.CA_DISP_SEND_INV] = int(self.disp_send_inv.data_ptr())
        self.call_args_tab[cl.CA_PHASE_TRACE] = int(self.phase_trace.data_ptr())
        self.call_args_tab[cl.CA_DISP_PAY_ME] = int(self.disp_pay_me_va)
        self.call_args_tab[cl.CA_PEER_DISP_PAY_TAB] = int(
            self.peer_disp_pay_tab.data_ptr()
        )
        self.call_args_tab[cl.CA_DISP_GRP_TILE_OFFS] = int(
            self.disp_grp_tile_offs.data_ptr()
        )
        self.ctx_ptrs_tab = self.call_args_tab[:23]

    def _init_tp2_relay_queues(
        self, peer_hip_devices: list[int], relay_devices: tuple[int, ...]
    ) -> None:
        lib = sdma._HsakmtLib.get()
        dst_dev = peer_hip_devices[1 - self.rank]
        dst_kfd, _ = sdma._kfd_node_for_hip_device(dst_dev)

        self.relay_handles_va = IpcHeap.alloc(
            len(relay_devices) * cl.H_ROW_BYTES, fill=0
        )
        h_relay = torch.zeros(
            (len(relay_devices), cl.H_WORDS_PER_QUEUE), dtype=torch.int64
        )

        for r_idx, r_dev in enumerate(relay_devices):
            r_kfd, r_gid = sdma._kfd_node_for_hip_device(r_dev)
            node = ctypes.c_uint32(0)
            rc = lib.gm_sdma_node_for_gpu_id(ctypes.c_uint64(r_gid), ctypes.byref(node))
            if rc != 0:
                raise RuntimeError(f"gm_sdma_node_for_gpu_id({r_gid}) failed: {rc}")
            r_hnode = int(node.value)

            engs = sdma.discover_even_sdma_engines(r_kfd, dst_kfd)
            if not engs:
                raise RuntimeError(
                    f"No even SDMA engines for relay KFD {r_kfd} -> {dst_kfd}"
                )
            eng = engs[self.rank % len(engs)]

            out7 = (ctypes.c_uint64 * 7)()
            rc = lib.gm_sdma_create(
                ctypes.c_uint32(r_hnode),
                ctypes.c_uint32(eng),
                ctypes.c_uint64(cl.SDMA_RING_BYTES),
                ctypes.c_int(2),
                out7,
            )
            if rc != 0:
                raise RuntimeError(f"gm_sdma_create(relay {r_dev}) failed: {rc}")
            ring_va, qid, rptr_va, wptr_va, db_va, init_rptr, init_wptr = [
                int(x) for x in out7
            ]
            self._relay_queues.append((qid, ring_va, cl.SDMA_RING_BYTES))
            shadow_va = IpcHeap.alloc(cl.SDMA_RING_BYTES, fill=0)
            self._relay_shadows.append(shadow_va)

            row = h_relay[r_idx]
            row[cl.H_RING] = ring_va
            row[cl.H_RING_BYTES] = cl.SDMA_RING_BYTES
            row[cl.H_RPTR] = rptr_va
            row[cl.H_WPTR] = wptr_va
            row[cl.H_DOORBELL] = db_va
            row[cl.H_RESERVE] = init_wptr
            row[cl.H_COMMIT] = init_wptr
            row[cl.H_RPTR_CACHE] = init_rptr
            row[cl.H_ENGINE] = eng
            row[cl.H_PEER] = 1 - self.rank
            row[cl.H_SHADOW] = shadow_va
            row[cl.H_VALID] = 1
            row[cl.H_ERR] = self.sdma_queues.err_va

        hip = IpcHeap._load_hip()
        err = hip.hipMemcpy(
            ctypes.c_void_p(self.relay_handles_va),
            ctypes.c_void_p(h_relay.data_ptr()),
            ctypes.c_size_t(len(relay_devices) * cl.H_ROW_BYTES),
            IpcHeap._HIP_MEMCPY_HOST_TO_DEVICE,
        )
        IpcHeap._hip_check(err, what="hipMemcpy(relay_handles_va)")
        IpcHeap._hip_check(hip.hipDeviceSynchronize(), what="hipDeviceSynchronize")

    def disp_inbox_view(self, slot_idx: int, nbytes: int) -> torch.Tensor:
        ptr = (
            self.disp_pay_me_va + self.disp_slot0_off + slot_idx * self.disp_slot_bytes
        )
        return torch.as_tensor(_DeviceBytesView(ptr, nbytes), device=self.device)

    def ensure_direct_comb_ipc(self) -> None:
        if self.direct_comb_ipc_me_va != 0:
            return
        fp8_bytes = self.l_rows_max * self.topk * self.model_dim
        s8_bytes = self.l_rows_max * self.topk * (self.model_dim // 32)
        orig_bytes = self.world * self.l_rows_max * 4
        self.direct_comb_s8_off = fp8_bytes
        self.direct_comb_orig_row_off = _align_4k(fp8_bytes + s8_bytes)
        self.direct_comb_slot_bytes = _align_4k(
            self.direct_comb_orig_row_off + orig_bytes
        )
        total_bytes = 2 * self.direct_comb_slot_bytes
        if total_bytes == 0:
            return
        if self.world > 1:
            self.direct_comb_ipc_me_va = IpcHeap.alloc(total_bytes, fill=0)
            my_handle = IpcHeap.get_mem_handle_bytes(self.direct_comb_ipc_me_va)
            all_handles: list[bytes] = [b""] * self.world
            dist.all_gather_object(all_handles, my_handle, group=self.group)
            peer_addrs: list[int] = []
            for r in range(self.world):
                if r == self.rank:
                    peer_addrs.append(self.direct_comb_ipc_me_va)
                else:
                    p_va = IpcHeap.open_mem_handle(all_handles[r])
                    self._direct_comb_ipc_handles.append(p_va)
                    peer_addrs.append(p_va)
            self.peer_direct_comb_tab = torch.tensor(
                peer_addrs, dtype=torch.int64, device=self.device
            )
        else:
            self._direct_comb_local_tensor = torch.zeros(
                total_bytes, dtype=torch.uint8, device=self.device
            )
            self.direct_comb_ipc_me_va = int(self._direct_comb_local_tensor.data_ptr())
            self.peer_direct_comb_tab = torch.tensor(
                [self.direct_comb_ipc_me_va], dtype=torch.int64, device=self.device
            )
        self.call_args_tab[cl.CA_DIRECT_COMB_ME] = int(self.direct_comb_ipc_me_va)
        self.call_args_tab[cl.CA_PEER_DIRECT_COMB_TAB] = int(
            self.peer_direct_comb_tab.data_ptr()
        )
        self.call_args_tab[cl.CA_DIRECT_COMB_SLOT_BYTES] = int(
            self.direct_comb_slot_bytes
        )
        self.call_args_tab[cl.CA_DIRECT_COMB_S8_OFF] = int(self.direct_comb_s8_off)
        self.call_args_tab[cl.CA_DIRECT_COMB_ORIG_ROW_OFF] = int(
            self.direct_comb_orig_row_off
        )

    def reset_epoch(self, val: int = 1) -> None:
        self.epoch_buf.fill_(int(val))
        self.ctrl.zero_()
        self.hrdy_epoch.zero_()
        self.fast_sort_ws.zero_()
        self.disp_send_inv.fill_(-1)
        self.phase_trace.zero_()
        if self.world > 1:
            hip = IpcHeap._load_hip()
            IpcHeap._hip_check(
                hip.hipMemset(
                    ctypes.c_void_p(self.ipc_me_va),
                    0,
                    ctypes.c_size_t(cl.FLAG_REGION_BYTES),
                ),
                what="hipMemset(ipc_header)",
            )
            if self.poll_ready_va:
                IpcHeap._hip_check(
                    hip.hipMemset(
                        ctypes.c_void_p(self.poll_ready_va), 0, ctypes.c_size_t(16384)
                    ),
                    what="hipMemset(poll_ready_va)",
                )

    def check_error(self) -> None:
        torch.cuda.synchronize(self.device)
        err_mask = 0
        if self._err_buf is not None:
            err_mask |= int(self._err_buf[0].item())
        else:
            host_err = ctypes.c_uint32(0)
            hip = IpcHeap._load_hip()
            hip.hipMemcpy(
                ctypes.byref(host_err),
                ctypes.c_void_p(self.err_va),
                ctypes.c_size_t(4),
                2,  # hipMemcpyDeviceToHost
            )
            err_mask |= int(host_err.value)
        err_mask |= int(self.ctrl[cl.CTRL_ERR].item())
        err_mask |= int(self.ctrl[cl.CTRL_WORDS_PER_SLOT + cl.CTRL_ERR].item())
        if err_mask != 0:
            raise RuntimeError(f"GrandMoe device error bitmask: {err_mask:#x}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        hip = IpcHeap._load_hip()

        if self._relay_queues:
            lib = sdma._HsakmtLib.get()
            for qid, ring_va, rbytes in reversed(self._relay_queues):
                lib.gm_sdma_destroy(
                    ctypes.c_uint64(qid),
                    ctypes.c_uint64(ring_va),
                    ctypes.c_uint64(rbytes),
                )
            self._relay_queues.clear()
        for ptr in reversed(self._relay_shadows):
            hip.hipFree(ctypes.c_void_p(ptr))
        self._relay_shadows.clear()
        for attr in ("relay_handles_va", "poll_ready_va"):
            ptr = getattr(self, attr, 0)
            if ptr:
                hip.hipFree(ctypes.c_void_p(ptr))
                setattr(self, attr, 0)

        if self.sdma_queues is not None:
            self.sdma_queues.close()
            self.sdma_queues = None

        for p_va in reversed(self._peer_disp_pay_handles):
            with contextlib.suppress(Exception):
                hip.hipIpcCloseMemHandle(ctypes.c_void_p(p_va))
        self._peer_disp_pay_handles.clear()

        if self.world > 1 and self.disp_pay_me_va:
            hip.hipFree(ctypes.c_void_p(self.disp_pay_me_va))
            self.disp_pay_me_va = 0

        for p_va in reversed(self._peer_ipc_handles):
            with contextlib.suppress(Exception):
                hip.hipIpcCloseMemHandle(ctypes.c_void_p(p_va))
        self._peer_ipc_handles.clear()

        if self.world > 1 and self.ipc_me_va:
            hip.hipFree(ctypes.c_void_p(self.ipc_me_va))
            self.ipc_me_va = 0

        for p_va in reversed(self._direct_comb_ipc_handles):
            with contextlib.suppress(Exception):
                hip.hipIpcCloseMemHandle(ctypes.c_void_p(p_va))
        self._direct_comb_ipc_handles.clear()

        if self.world > 1 and self.direct_comb_ipc_me_va:
            hip.hipFree(ctypes.c_void_p(self.direct_comb_ipc_me_va))
            self.direct_comb_ipc_me_va = 0

    def __del__(self) -> None:
        if contextlib is not None:
            with contextlib.suppress(Exception):
                self.close()


def _get_or_create_ctx(
    *,
    group: dist.ProcessGroup | None,
    tp_size: int,
    ep_size: int,
    t_global: int,
    model_dim: int,
    inter_dim_total: int,
    num_experts_total: int,
    topk: int,
    tp2_relays: int,
    relay_devices: tuple[int, ...] | None,
    device: torch.device,
) -> GrandMoeContext:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    rel_key = tuple(relay_devices) if relay_devices is not None else ()
    key = (
        id(group),
        tp_size,
        ep_size,
        model_dim,
        inter_dim_total,
        num_experts_total,
        topk,
        tp2_relays,
        rel_key,
        dev_idx,
    )
    ctx = _CTX_CACHE.get(key)
    if ctx is not None and not ctx._closed and ctx.max_tokens >= t_global:
        return ctx
    if ctx is not None:
        ctx.close()
    ctx = GrandMoeContext(
        group,
        tp_size=tp_size,
        ep_size=ep_size,
        max_tokens=max(t_global, 2048),
        model_dim=model_dim,
        inter_dim_total=inter_dim_total,
        num_experts_total=num_experts_total,
        topk=topk,
        tp2_relays=tp2_relays,
        relay_devices=relay_devices,
        device=device,
    )
    _CTX_CACHE[key] = ctx
    return ctx


def grand_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    ctx: GrandMoeContext | None = None,
    group: dist.ProcessGroup | None = None,
    tp_size: int = 8,
    ep_size: int = 1,
    input_sp: bool = False,
    output_sp: bool = False,
    a_dtype: str = "fp8",
    x_scale: torch.Tensor | None = None,
    h_dtype: str = "fp4",
    p_dtype: str = "fp8",
    wire_format: str = "int4",
    act: str = "situ_glu",
    situ_beta1: float = 4.0,
    situ_beta2: float = 25.0,
    clamp_limit: float = float("inf"),
    epi_mode: str = "rmsnorm_only",
    out_dtype: str = "bf16",
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    unit_offset_norm: bool = False,
    gate_mode: str = "separated",
    halo_rows: int = 0,
    tp2_relays: int = 0,
    relay_devices: tuple[int, ...] | None = None,
    t_global: int | None = None,
    out: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> GrandMoeResult:
    """Execute Grand MoE (Dispatch + 1x8w GEMM1 + 1x8w GEMM2 + ksum + Combine + Epilogue)."""
    if gate_mode not in ("separated", "interleave"):
        raise ValueError(
            f"Unsupported gate_mode={gate_mode!r}; expected 'separated' or 'interleave'"
        )
    halo_rows = int(halo_rows)
    if halo_rows < 0 or halo_rows > cl.MAX_HALO_ROWS:
        raise ValueError(
            f"halo_rows={halo_rows} out of supported range [0, {cl.MAX_HALO_ROWS}]"
        )
    is_guinterleave = gate_mode == "interleave"

    if ctx is not None:
        tp_size = ctx.tp_size
        ep_size = ctx.ep_size

    world = tp_size * ep_size
    t_in = x.shape[0]
    if t_global is None:
        eff_t_global = t_in * world if input_sp else t_in
    else:
        eff_t_global = int(t_global)

    model_dim = w2.shape[1]
    e_loc = w1.shape[0]
    num_experts_total = e_loc * ep_size
    i_loc = w1.shape[1] // 2
    inter_dim_total = i_loc * tp_size
    topk = topk_ids.shape[1]

    if eff_t_global == 0:
        out_rows = 0
        if out is None:
            if out_dtype == "bf16":
                out = torch.empty(
                    (out_rows, model_dim), dtype=torch.bfloat16, device=x.device
                )
            elif out_dtype == "fp8":
                out = torch.empty(
                    (out_rows, model_dim), dtype=torch.float8_e4m3fn, device=x.device
                )
            elif out_dtype == "fp4":
                out = torch.empty(
                    (out_rows, model_dim // 2), dtype=torch.uint8, device=x.device
                )
            else:
                raise ValueError(f"Unsupported out_dtype={out_dtype!r}")
        if epi_mode == "add_rmsnorm" and residual_out is None:
            residual_out = torch.empty(
                (out_rows, model_dim), dtype=torch.bfloat16, device=x.device
            )
        if out_dtype in ("fp8", "fp4") and out_scale is None:
            out_scale = torch.empty(
                (out_rows, model_dim // 32), dtype=torch.uint8, device=x.device
            )
        return GrandMoeResult(
            out=out,
            residual_out=residual_out,
            out_scale=out_scale,
            row_start=0,
            valid_rows=0,
            padded_rows=0,
        )

    if ctx is None:
        ctx = _get_or_create_ctx(
            group=group,
            tp_size=tp_size,
            ep_size=ep_size,
            t_global=eff_t_global,
            model_dim=model_dim,
            inter_dim_total=inter_dim_total,
            num_experts_total=num_experts_total,
            topk=topk,
            tp2_relays=tp2_relays,
            relay_devices=relay_devices,
            device=x.device,
        )

    l_rows = cl.sp_owner_rows(eff_t_global, world)
    if output_sp:
        row_start = ctx.rank * t_in if input_sp else ctx.rank * l_rows
        valid_rows = t_in if input_sp else max(0, min(l_rows, eff_t_global - row_start))
        padded_rows = l_rows
        out_rows = l_rows
    else:
        row_start = 0
        valid_rows = eff_t_global
        padded_rows = eff_t_global
        out_rows = eff_t_global

    use_halo = halo_rows > 0 and world > 1
    if halo_rows > 0:
        if not output_sp:
            raise ValueError("halo_rows > 0 requires output_sp=True")
        if out_dtype != "bf16" or epi_mode != "raw_bf16":
            raise ValueError(
                f"halo_rows > 0 requires out_dtype='bf16' and epi_mode='raw_bf16', "
                f"got out_dtype={out_dtype!r}, epi_mode={epi_mode!r}"
            )
        if valid_rows < halo_rows:
            raise ValueError(f"halo_rows={halo_rows} exceeds valid_rows={valid_rows}")

    alloc_out_rows = out_rows + halo_rows if use_halo else out_rows
    if out is None:
        if out_dtype == "bf16":
            out = torch.empty(
                (alloc_out_rows, model_dim), dtype=torch.bfloat16, device=x.device
            )
        elif out_dtype == "fp8":
            out = torch.empty(
                (alloc_out_rows, model_dim), dtype=torch.float8_e4m3fn, device=x.device
            )
        elif out_dtype == "fp4":
            out = torch.empty(
                (alloc_out_rows, model_dim // 2), dtype=torch.uint8, device=x.device
            )
        else:
            raise ValueError(f"Unsupported out_dtype={out_dtype!r}")

    if epi_mode == "add_rmsnorm" and residual_out is None:
        residual_out = torch.empty(
            (out_rows, model_dim), dtype=torch.bfloat16, device=x.device
        )

    if out_dtype in ("fp8", "fp4") and out_scale is None:
        out_scale = torch.empty(
            (out_rows, model_dim // 32), dtype=torch.uint8, device=x.device
        )

    if use_halo:
        out_block_view = (
            out[:out_rows] if ctx.rank == 0 else out[halo_rows : halo_rows + out_rows]
        )
    else:
        out_block_view = out

    _pipe.run_grand_moe_pipeline(
        ctx,
        x,
        topk_ids,
        topk_weights,
        w1,
        w2,
        w1_scale,
        w2_scale,
        t_global=eff_t_global,
        input_sp=input_sp,
        output_sp=output_sp,
        a_dtype=a_dtype,
        x_scale=x_scale,
        h_dtype=h_dtype,
        p_dtype=p_dtype,
        wire_format=wire_format,
        act=act,
        situ_beta1=situ_beta1,
        situ_beta2=situ_beta2,
        clamp_limit=clamp_limit,
        epi_mode=epi_mode,
        out_dtype=out_dtype,
        residual=residual,
        norm_weight=norm_weight,
        eps=eps,
        unit_offset_norm=unit_offset_norm,
        is_guinterleave=is_guinterleave,
        out=out_block_view,
        residual_out=residual_out,
        out_scale=out_scale,
    )

    if use_halo:
        _pipe.run_sp_halo_exchange(
            ctx,
            out,
            valid_rows=valid_rows,
            halo_rows=halo_rows,
        )

    return GrandMoeResult(
        out=out,
        residual_out=residual_out,
        out_scale=out_scale,
        row_start=row_start,
        valid_rows=valid_rows,
        padded_rows=padded_rows,
    )


def precompile_grand_moe(
    ctx: GrandMoeContext,
    specs: list[dict] | tuple[dict, ...],
    *,
    device: torch.device | int | None = None,
):
    """Precompile and eagerly load all unique Grand MoE pipeline bundles across ``specs``."""
    return _pipe.precompile_grand_moe_pipelines(ctx, specs, device=device)


default_precompile_token_counts = _pipe.default_precompile_token_counts


__all__ = [
    "GrandMoeContext",
    "GrandMoeResult",
    "default_precompile_token_counts",
    "grand_moe",
    "precompile_grand_moe",
    "prepare_grand_moe_weights",
]
