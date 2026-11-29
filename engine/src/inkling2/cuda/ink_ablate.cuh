// engine/src/inkling2/cuda/ink_ablate.cuh - opt-in residual projection (--project, see ../ink_ablate.h for the semantics).
//
// k_ink_ablate: one block (256 threads) per token row of d_cur: h <- h - scale * (h . v) * v, v a unit vector.
// The dot product has a fixed order (thread t: elements t + 256 k ascending with fmaf; xor-butterfly inside the warp; the 8 warp sums by
// warp 0), like engine/src/kernels/cuda/cvec.cu, so a row gives the same bits on every run and in every M. scale == 0 returns before
// touching the row. The CPU reference in ink_ablate.h does the same operations.
//
// InkAblateDev owns the device copy of the directions. It is allocated once (at init) and never reallocated, so the pointers a CUDA graph
// captured stay valid. The scale and the visit -> row table are read on the host when a kernel is launched (start-time setting).
#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "../ink_ablate.h"

namespace strata::ink {

// stats (debug, STRATA_INK_ABLATE_STAT=1): stat[2*site] += |h . v| before the projection, stat[2*site+1] += 1. site = visit*2 + (0 attention, 1 MoE), embedding = 96.
constexpr int kAblStatSites = 97;

__global__ void k_ink_ablate(float* __restrict__ h, const float* __restrict__ v, float scale, float* __restrict__ stat, int site) {
    float* r = h + (size_t) blockIdx.x * kAblHidden;
    if (scale == 0.0f) return;   // uniform over the block
    constexpr int K = kAblHidden / kAblThreads;
    float x[K];
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int d = threadIdx.x + k * kAblThreads;
        x[k] = r[d];
        dot = fmaf(x[k], v[d], dot);
    }
    __shared__ float part[kAblThreads / 32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = dot;
    __syncthreads();
    if (threadIdx.x < 32) {
        float p = threadIdx.x < kAblThreads / 32 ? part[threadIdx.x] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
        if (threadIdx.x == 0) part[0] = p;
    }
    __syncthreads();
    const float raw = part[0];
    if (stat != nullptr && threadIdx.x == 0) { atomicAdd(&stat[2 * site], fabsf(raw)); atomicAdd(&stat[2 * site + 1], 1.0f); }
    const float s = raw * scale;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int d = threadIdx.x + k * kAblThreads;
        r[d] = fmaf(-s, v[d], x[k]);
    }
}

// probe (debug, STRATA_INK_ABLATE_STAT=1): relative component of a sublayer input x (after the depth mix, controller and input norm) along v: |x.v| / |x|.
// pstat[2*site] += that, pstat[2*site+1] += 1; site = visit*2 + (0 attention input, 1 MoE input). Reads x only.
__global__ void k_ink_ablate_probe(const float* __restrict__ x, const float* __restrict__ v, float* __restrict__ pstat, int site) {
    const float* r = x + (size_t) blockIdx.x * kAblHidden;
    float dot = 0.0f, ss = 0.0f;
    for (int d = threadIdx.x; d < kAblHidden; d += kAblThreads) { dot = fmaf(r[d], v[d], dot); ss = fmaf(r[d], r[d], ss); }
    __shared__ float pd[kAblThreads / 32], ps[kAblThreads / 32];
    for (int o = 16; o > 0; o >>= 1) { dot += __shfl_xor_sync(0xffffffffu, dot, o); ss += __shfl_xor_sync(0xffffffffu, ss, o); }
    if ((threadIdx.x & 31) == 0) { pd[threadIdx.x >> 5] = dot; ps[threadIdx.x >> 5] = ss; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float a = 0.0f, b = 0.0f;
        for (int i = 0; i < kAblThreads / 32; ++i) { a += pd[i]; b += ps[i]; }
        if (b > 0.0f) { atomicAdd(&pstat[2 * site], fabsf(a) / sqrtf(b)); atomicAdd(&pstat[2 * site + 1], 1.0f); }
    }
}

struct InkAblateDev {
    bool on = false;
    InkAblateCfg cfg;
    InkAblateDirs host;
    float* d_dir = nullptr;    // [rows * 2304], allocated once
    float* d_stat = nullptr;   // [kAblStatSites * 2] or nullptr
    float* d_pstat = nullptr;  // [96 * 2] or nullptr (probes of the sublayer inputs)

    // Uploads the directions (call once, outside any graph capture). Frees the old ones first (only legal while no graph uses them).
    bool setup(const InkAblateCfg& c, std::string& err) {
        release();
        InkAblateDirs d;
        if (!ink_ablate_load(c, d, err)) return false;
        if (cudaMalloc(&d_dir, d.dir.size() * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(d_dir, d.dir.data(), d.dir.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "--project: device allocation failed";
            cudaGetLastError();
            release();
            return false;
        }
        const char* e = std::getenv("STRATA_INK_ABLATE_STAT");
        if (e && e[0] == '1') {
            if (cudaMalloc(&d_stat, sizeof(float) * 2 * kAblStatSites) != cudaSuccess) { err = "--project: no memory for the statistics"; cudaGetLastError(); release(); return false; }
            cudaMemset(d_stat, 0, sizeof(float) * 2 * kAblStatSites);
            if (cudaMalloc(&d_pstat, sizeof(float) * 2 * 96) != cudaSuccess) { err = "--project: no memory for the statistics"; cudaGetLastError(); release(); return false; }
            cudaMemset(d_pstat, 0, sizeof(float) * 2 * 96);
        }
        cfg = c;
        host = std::move(d);
        on = true;
        return true;
    }
    void release() {
        if (d_dir) cudaFree(d_dir);
        if (d_stat) cudaFree(d_stat);
        if (d_pstat) cudaFree(d_pstat);
        d_dir = nullptr; d_stat = nullptr; d_pstat = nullptr; on = false;
    }
    // kind: 0 after the attention write, 1 after the MoE write (visit 0..47); kind -1: the embedding.
    // nsub > 1 (multi:A,B,C): the orthonormal basis vectors one after the other, each a full projection (the first one carries the statistics).
    void apply(cudaStream_t st, float* d_cur, int M, int visit, int kind) const {
        if (!on || M <= 0) return;
        const int row = kind < 0 ? host.embed_row : host.visit_row[visit];
        if (row < 0) return;
        for (int j = 0; j < host.nsub; ++j)
            k_ink_ablate<<<M, kAblThreads, 0, st>>>(d_cur, d_dir + (size_t) (row * host.nsub + j) * kAblHidden, cfg.scale, j == 0 ? d_stat : nullptr,
                                                    kind < 0 ? 96 : visit * 2 + kind);
    }
    // Read-side projection: the sublayer input x (M rows, 2304 floats each) of the visit, right before it is consumed. Same kernel, no statistics.
    void apply_input(cudaStream_t st, float* x, int M, int visit) const {
        if (!on || M <= 0) return;
        const int row = host.visit_row[visit];
        if (row < 0) return;
        for (int j = 0; j < host.nsub; ++j)
            k_ink_ablate<<<M, kAblThreads, 0, st>>>(x, d_dir + (size_t) (row * host.nsub + j) * kAblHidden, cfg.scale, nullptr, 0);
    }
    // kind: 0 attention input, 1 MoE input of the visit. Only with STRATA_INK_ABLATE_STAT=1; reads x, changes nothing.
    void probe(cudaStream_t st, const float* x, int M, int visit, int kind) const {
        if (!on || d_pstat == nullptr || M <= 0) return;
        const int row = host.visit_row[visit];
        if (row < 0) return;
        k_ink_ablate_probe<<<M, kAblThreads, 0, st>>>(x, d_dir + (size_t) row * kAblHidden, d_pstat, visit * 2 + kind);
    }
    void print_stats() const {
        if (!d_stat) return;
        float s[2 * kAblStatSites];
        cudaDeviceSynchronize();
        if (cudaMemcpy(s, d_stat, sizeof s, cudaMemcpyDeviceToHost) != cudaSuccess) return;
        std::fprintf(stderr, "[ablate] mean |h.v| before the projection (site: attention / MoE per visit)\n");
        for (int v = 0; v < kAblVisits; ++v)
            std::fprintf(stderr, "[ablate] visit %2d  attn %.5g (n=%.0f)  moe %.5g (n=%.0f)\n", v,
                         s[4 * v + 1] > 0 ? s[4 * v] / s[4 * v + 1] : 0.0, s[4 * v + 1],
                         s[4 * v + 3] > 0 ? s[4 * v + 2] / s[4 * v + 3] : 0.0, s[4 * v + 3]);
        std::fprintf(stderr, "[ablate] embed %.5g (n=%.0f)\n", s[193] > 0 ? s[192] / s[193] : 0.0, s[193]);
        float q[2 * 96];
        if (d_pstat && cudaMemcpy(q, d_pstat, sizeof q, cudaMemcpyDeviceToHost) == cudaSuccess) {
            std::fprintf(stderr, "[ablate] mean |x.v|/|x| of the sublayer inputs (after mix, controller and input norm)\n");
            for (int v = 0; v < kAblVisits; ++v)
                std::fprintf(stderr, "[ablate] input visit %2d  attn %.5g  moe %.5g\n", v,
                             q[4 * v + 1] > 0 ? q[4 * v] / q[4 * v + 1] : 0.0, q[4 * v + 3] > 0 ? q[4 * v + 2] / q[4 * v + 3] : 0.0);
        }
    }
    ~InkAblateDev() { release(); }
};

}  // namespace strata::ink
