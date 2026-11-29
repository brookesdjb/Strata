// engine/src/inkling2/cuda/ink_steer.cuh - opt-in activation addition (--steer, see ../ink_steer.h): one block per row, x <- x + alpha |x| v (rel) or x + alpha v (abs).
// The norm uses the reduction order of k_ink_ablate (ink_ablate.cuh), so a row gives the same bits on every run and in every M. alpha == 0 returns before touching the row.
#pragma once

#include "ink_ablate.cuh"
#include "../ink_steer.h"

namespace strata::ink {

template <bool REL>
__global__ void k_ink_steer(float* __restrict__ h, const float* __restrict__ v, float alpha) {
    float* r = h + (size_t) blockIdx.x * kAblHidden;
    if (alpha == 0.0f) return;   // uniform over the block
    constexpr int K = kAblHidden / kAblThreads;
    float x[K];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int d = threadIdx.x + k * kAblThreads;
        x[k] = r[d];
        ss = fmaf(x[k], x[k], ss);
    }
    float a = alpha;
    if (REL) {
        __shared__ float part[kAblThreads / 32];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
        __syncthreads();
        if (threadIdx.x < 32) {
            float p = threadIdx.x < kAblThreads / 32 ? part[threadIdx.x] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if (threadIdx.x == 0) part[0] = p;
        }
        __syncthreads();
        a = alpha * sqrtf(part[0]);
    }
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int d = threadIdx.x + k * kAblThreads;
        r[d] = fmaf(a, v[d], x[k]);
    }
}

struct InkSteerDev {
    bool on = false;
    bool rel = true;
    InkAblateDev dev;   // the directions (device copy, allocated once); dev.on mirrors on
    bool setup(const InkSteerCfg& c, const std::vector<std::string>& prefixes, std::string& err) {
        release();
        InkAblateCfg a = c.dir;
        a.on = true;
        a.file = c.file;
        a.scale = c.alpha;
        a.prefixes = prefixes;
        a.allow_empty = c.at_read;   // a read point the file has no direction for is not steered
        if (!dev.setup(a, err)) { err = ink_steer_fix(err); return false; }
        rel = c.rel;
        on = true;
        return true;
    }
    void release() { dev.release(); on = false; }
    // kind: 0 after the attention write, 1 after the MoE write (visit 0..47); -1 the embedding (write mode)
    void apply_site(cudaStream_t st, float* x, int M, int visit, int kind) const {
        if (!on || M <= 0) return;
        const int row = kind < 0 ? dev.host.embed_row : dev.host.visit_row[visit];
        launch(st, x, M, row);
    }
    void apply_input(cudaStream_t st, float* x, int M, int visit) const {
        if (!on || M <= 0) return;
        launch(st, x, M, dev.host.visit_row[visit]);
    }
    void launch(cudaStream_t st, float* x, int M, int row) const {
        if (row < 0) return;
        const float* v = dev.d_dir + (size_t) row * kAblHidden;
        if (rel) k_ink_steer<true><<<M, kAblThreads, 0, st>>>(x, v, dev.cfg.scale);
        else     k_ink_steer<false><<<M, kAblThreads, 0, st>>>(x, v, dev.cfg.scale);
    }
};

}  // namespace strata::ink
