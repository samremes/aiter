# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CUDA-graph replay of device-issued SDMA puts with device-advanced epochs.

Each rank captures one launch of the exchange kernel (``test_xport_common``),
which reads its epoch from device memory, runs ``n_sizes`` epochs (4 B, 4 KiB,
1 MiB, 4 MiB) of put / wait / validate / ack against every peer, and stores the
advanced epoch back. The graph is replayed ``replays`` times. The pattern
depends on the epoch, so a replay that did not transfer again fails
validation. Gates: zero mismatches and timeouts, ``replays * n_sizes``
epochs on every rank, the epoch word advanced by as much, and a zero sticky
error word.

    python op_tests/multigpu_tests/tp_sdma/test_xport_graph.py --world 2 --replays 1000
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import test_xport_common as C
import torch
from test_xport import SIZES, _have


def _worker(rank, world, port, cfg):
    import torch.distributed as dist

    g = C.init_dist(rank, world, port)
    r = C.Rank(rank, world, g, slot_bytes=max(SIZES), q_per_peer=cfg["q_per_peer"])
    try:
        launch = C.make_exchange(world, cfg["signal"], q_per_peer=cfg["q_per_peer"])
        sizes = torch.tensor(SIZES, dtype=torch.int32, device=r.device)
        dist.barrier()
        r.run(launch, *r.exchange_args(sizes, len(SIZES)))  # compile + warm, eager
        torch.cuda.synchronize()
        dist.barrier()
        s = torch.cuda.Stream(r.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s), torch.cuda.graph(graph, stream=s):
            r.run(launch, *r.exchange_args(sizes, len(SIZES)))
        torch.cuda.synchronize()
        r.out.zero_()
        e_before = int(r.epoch.item())
        dist.barrier()
        t0 = time.time()
        for _ in range(cfg["replays"]):
            graph.replay()
        torch.cuda.synchronize()
        wall = time.time() - t0
        out = r.out.cpu().tolist()
        res = {
            "rank": rank,
            "epochs": out[C.O_ITERS],
            "epoch_advance": int(r.epoch.item()) - e_before,
            "mismatch": out[C.O_MISMATCH],
            "timeouts": out[C.O_FLAG_TIMEOUT] + out[C.O_ACK_TIMEOUT],
            "err": r.tr.read_err(),
            "us_per_replay": 1e6 * wall / cfg["replays"],
        }
        dist.barrier()
        del graph
        return res
    finally:
        r.close()
        dist.destroy_process_group()


def run(world, replays=1000, signal="atomic_pkt", q_per_peer=1):
    cfg = {"replays": replays, "signal": signal, "q_per_peer": q_per_peer}
    ranks = C.spawn(_worker, world, cfg)
    for res in ranks:
        assert res["epochs"] == replays * len(SIZES), res
        assert res["epoch_advance"] == replays * len(SIZES), res
        assert res["mismatch"] == 0 and res["timeouts"] == 0 and res["err"] == 0, res
    return ranks


@pytest.mark.parametrize("world", [2, 8])
@pytest.mark.parametrize("signal", ["atomic_pkt", "flag_copy"])
def test_xport_graph(world, signal):
    if not _have(world):
        pytest.skip(f"needs {world} gfx942/gfx950 GPUs and FlyDSL")
    run(world, 1000, signal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--replays", type=int, default=1000)
    ap.add_argument("--signals", default="atomic_pkt,flag_copy")
    args = ap.parse_args()
    for signal in args.signals.split(","):
        ranks = run(args.world, args.replays, signal)
        print(
            f"[{args.world} ranks] graph {signal}: PASS replays={args.replays} "
            f"epochs/rank={ranks[0]['epochs']} mismatch=0 "
            f"us/replay={max(x['us_per_replay'] for x in ranks):.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
