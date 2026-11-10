// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Host-gated ROCr SDMA copies for xport=host_gated (after the host-gated
// prototype's transport.hip). The host queues copies on ROCr's SDMA engines,
// each gated on an HSA signal; a kernel releases a gate with a system-scope
// store of 0 to the signal's value word. Host only: no device code.
//
// Functions return 0 on success and a negative code otherwise.
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <chrono>
#include <cstdint>
#include <vector>

namespace {

hsa_agent_t g_local{0};
std::vector<std::pair<hsa_agent_t, uint32_t>> g_gpus;  // agent, PCI bus
hsa_amd_memory_pool_t g_sys_pool{0};
bool g_init = false;

hsa_status_t collect(hsa_agent_t agent, void*) {
  hsa_device_type_t type;
  hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (type == HSA_DEVICE_TYPE_GPU) {
    uint32_t bdf = 0;
    hsa_agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &bdf);
    g_gpus.push_back({agent, (bdf >> 8) & 0xff});
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t find_sys_pool(hsa_amd_memory_pool_t pool, void* data) {
  hsa_amd_segment_t seg;
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
  if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
  uint32_t flags = 0;
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
  if (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) {
    *(hsa_amd_memory_pool_t*)data = pool;
    return HSA_STATUS_INFO_BREAK;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t find_cpu(hsa_agent_t agent, void* data) {
  hsa_device_type_t type;
  hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (type == HSA_DEVICE_TYPE_CPU) {
    hsa_amd_agent_iterate_memory_pools(agent, find_sys_pool, data);
    if (((hsa_amd_memory_pool_t*)data)->handle) return HSA_STATUS_INFO_BREAK;
  }
  return HSA_STATUS_SUCCESS;
}

int agent_of_bus(int bus, hsa_agent_t* out) {
  for (auto& g : g_gpus)
    if ((int)g.second == bus) {
      *out = g.first;
      return 0;
    }
  return -1;
}

}  // namespace

extern "C" {

int hg_init(int local_bus) {
  if (!g_init) {
    if (hsa_init() != HSA_STATUS_SUCCESS) return -1;
    if (hsa_iterate_agents(collect, nullptr) != HSA_STATUS_SUCCESS) return -2;
    hsa_iterate_agents(find_cpu, &g_sys_pool);
    if (!g_sys_pool.handle) return -3;
    g_init = true;
  }
  return agent_of_bus(local_bus, &g_local) ? -4 : 0;
}

// Preferred engine (bit index) for pushes from the local GPU to the GPU on `peer_bus`,
// among the engines ROCr reports available; -1 if none.
int hg_engine(int peer_bus, int* engine) {
  hsa_agent_t peer;
  if (agent_of_bus(peer_bus, &peer)) return -1;
  uint32_t avail = 0, pref = 0;
  if (hsa_amd_memory_copy_engine_status(peer, g_local, &avail) != HSA_STATUS_SUCCESS) return -2;
  hsa_amd_memory_get_preferred_copy_engine(peer, g_local, &pref);
  uint32_t m = (pref & avail) ? (pref & avail) : avail;
  for (int e = 0; e < 32; ++e)
    if (m >> e & 1) {
      *engine = e;
      return 0;
    }
  return -3;
}

// A signal the kernel can write (GPU-only), with its value word's address.
int hg_signal(int64_t init, int gpu_only, uint64_t* handle, uint64_t* value_ptr) {
  hsa_signal_t s;
  if (hsa_amd_signal_create(init, 0, nullptr, gpu_only ? HSA_AMD_SIGNAL_AMD_GPU_ONLY : 0, &s) !=
      HSA_STATUS_SUCCESS)
    return -1;
  volatile hsa_signal_value_t* v = nullptr;
  if (value_ptr) {
    if (hsa_amd_signal_value_pointer(s, &v) != HSA_STATUS_SUCCESS) return -2;
    *value_ptr = (uint64_t)v;
  }
  *handle = s.handle;
  return 0;
}

int hg_signal_destroy(uint64_t h) { return hsa_signal_destroy(hsa_signal_t{h}) == HSA_STATUS_SUCCESS ? 0 : -1; }

void hg_signal_store(uint64_t h, int64_t v) { hsa_signal_store_screlease(hsa_signal_t{h}, v); }

int64_t hg_signal_load(uint64_t h) { return hsa_signal_load_scacquire(hsa_signal_t{h}); }

// Waits until each of `n` signals drops below 1; -1-i if signal i is still >= 1 after `seconds`.
int hg_wait_all(const uint64_t* hs, int n, double seconds) {
  auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
  for (int i = 0; i < n; ++i) {
    hsa_signal_t s{hs[i]};
    while (hsa_signal_load_scacquire(s) >= 1) {
      if (std::chrono::steady_clock::now() > deadline) return -1 - i;
      hsa_signal_wait_scacquire(s, HSA_SIGNAL_CONDITION_LT, 1, 1000000, HSA_WAIT_STATE_ACTIVE);
    }
  }
  return 0;
}

// Fine-grained system memory the local GPU's engines can read (flag sources).
int hg_alloc_host(uint64_t bytes, uint64_t* out) {
  void* p = nullptr;
  if (hsa_amd_memory_pool_allocate(g_sys_pool, bytes, 0, &p) != HSA_STATUS_SUCCESS) return -1;
  if (hsa_amd_agents_allow_access(1, &g_local, nullptr, p) != HSA_STATUS_SUCCESS) return -2;
  *out = (uint64_t)p;
  return 0;
}

int hg_free_host(uint64_t p) { return hsa_amd_memory_pool_free((void*)p) == HSA_STATUS_SUCCESS ? 0 : -1; }

// Queues `bytes` from `src` to `dst` on `engine`, started once `gate` drops to 0; `done`
// is decremented when the copy finishes. Peer buffers opened from IPC handles are mapped
// for the local GPU only, so both sides name the local agent.
int hg_copy(uint64_t dst, uint64_t src, uint64_t bytes, uint64_t gate, uint64_t done, int engine) {
  hsa_signal_t dep{gate};
  hsa_status_t st = hsa_amd_memory_async_copy_on_engine(
      (void*)dst, g_local, (const void*)src, g_local, bytes, gate ? 1 : 0, gate ? &dep : nullptr,
      hsa_signal_t{done}, (hsa_amd_sdma_engine_id_t)(1u << engine), true);
  return st == HSA_STATUS_SUCCESS ? 0 : -(int)st;
}

}  // extern "C"
