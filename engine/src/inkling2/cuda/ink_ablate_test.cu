// engine/src/inkling2/cuda/ink_ablate_test.cu - bitwise test of k_ink_ablate (--project) against the CPU oracle in ../ink_ablate.h.
//
// Build (no model needed):  nvcc -O3 -std=c++20 --expt-relaxed-constexpr -I<repo>/engine/src/inkling2/cuda -I<repo>/engine/include ink_ablate_test.cu -o ink_ablate_test
// Run: ./ink_ablate_test    needs a card (a few MiB, milliseconds); exit code 0 = every row of every case is bit-identical to the oracle.
#include "ink_ablate.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::ink;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

int main() {
    std::mt19937 g(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> v(kAblHidden);
    double n2 = 0;
    for (auto& x : v) { x = nd(g); n2 += (double) x * x; }
    for (auto& x : v) x = (float) (x / std::sqrt(n2));
    float *d_v = nullptr, *d_h = nullptr, *d_stat = nullptr;
    cudaMalloc(&d_v, kAblHidden * 4);
    cudaMemcpy(d_v, v.data(), kAblHidden * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_stat, sizeof(float) * 2 * kAblStatSites);
    for (int M : {1, 2, 7, 16, 64, 257}) {
        for (float scale : {1.0f, 0.5f, -0.75f, 0.0f, 1.0f / 3.0f}) {
            for (float amp : {1.0f, 100.0f, 0.001f}) {
                std::vector<float> h((size_t) M * kAblHidden);
                for (auto& x : h) x = nd(g) * amp;
                std::vector<float> ref = h;
                ink_ablate_ref(ref.data(), M, v.data(), scale);
                cudaMalloc(&d_h, h.size() * 4);
                cudaMemcpy(d_h, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
                cudaMemset(d_stat, 0, sizeof(float) * 2 * kAblStatSites);
                k_ink_ablate<<<M, kAblThreads>>>(d_h, d_v, scale, d_stat, 3);
                std::vector<float> got(h.size());
                CHECK(cudaMemcpy(got.data(), d_h, h.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
                cudaFree(d_h);
                size_t bad = 0;
                for (size_t i = 0; i < h.size(); ++i) if (std::memcmp(&got[i], &ref[i], 4) != 0) ++bad;
                if (bad) std::fprintf(stderr, "M=%d scale=%g amp=%g: %zu of %zu values differ from the oracle\n", M, scale, amp, bad, h.size());
                CHECK(bad == 0);
                if (scale == 0.0f) CHECK(std::memcmp(got.data(), h.data(), h.size() * 4) == 0);   // untouched
                if (scale == 1.0f) {   // the component is gone
                    double worst = 0;
                    for (int r = 0; r < M; ++r) {
                        double d = 0, nn = 0;
                        for (int j = 0; j < kAblHidden; ++j) { d += (double) got[(size_t) r * kAblHidden + j] * v[j]; nn += (double) h[(size_t) r * kAblHidden + j] * h[(size_t) r * kAblHidden + j]; }
                        worst = std::fmax(worst, std::fabs(d) / std::sqrt(nn));
                    }
                    CHECK(worst < 1e-5);
                }
            }
        }
    }
    // rows do not depend on M: row 3 of a batch of 8 = the same row alone
    {
        std::vector<float> h((size_t) 8 * kAblHidden);
        for (auto& x : h) x = nd(g);
        float *a = nullptr, *b = nullptr;
        cudaMalloc(&a, h.size() * 4); cudaMalloc(&b, kAblHidden * 4);
        cudaMemcpy(a, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(b, h.data() + 3 * kAblHidden, kAblHidden * 4, cudaMemcpyHostToDevice);
        k_ink_ablate<<<8, kAblThreads>>>(a, d_v, 1.0f, nullptr, 0);
        k_ink_ablate<<<1, kAblThreads>>>(b, d_v, 1.0f, nullptr, 0);
        std::vector<float> ga(h.size()), gb(kAblHidden);
        cudaMemcpy(ga.data(), a, h.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gb.data(), b, kAblHidden * 4, cudaMemcpyDeviceToHost);
        CHECK(std::memcmp(ga.data() + 3 * kAblHidden, gb.data(), kAblHidden * 4) == 0);
        cudaFree(a); cudaFree(b);
    }
    // multi: K orthonormal vectors applied one after the other by the real device path (InkAblateDev::apply_input) = the oracle's sequential subspace projection, bit for bit
    {
        const int K = 3;
        std::vector<float> u((size_t) K * kAblHidden);
        for (auto& x : u) x = nd(g);
        for (int i = 0; i < K; ++i) {   // Gram-Schmidt on the host (the loader does the same in double)
            float* ui = u.data() + (size_t) i * kAblHidden;
            for (int k = 0; k < i; ++k) { double d = 0; for (int j = 0; j < kAblHidden; ++j) d += (double) ui[j] * u[(size_t) k * kAblHidden + j]; for (int j = 0; j < kAblHidden; ++j) ui[j] -= (float) d * u[(size_t) k * kAblHidden + j]; }
            double nn = 0; for (int j = 0; j < kAblHidden; ++j) nn += (double) ui[j] * ui[j];
            for (int j = 0; j < kAblHidden; ++j) ui[j] = (float) (ui[j] / std::sqrt(nn));
        }
        InkAblateDev dev;
        dev.on = true; dev.cfg.scale = 1.0f;
        dev.host.rows = K; dev.host.nsub = K;
        for (int vv = 0; vv < kAblVisits; ++vv) dev.host.visit_row[vv] = 0;
        cudaMalloc(&dev.d_dir, u.size() * 4);
        cudaMemcpy(dev.d_dir, u.data(), u.size() * 4, cudaMemcpyHostToDevice);
        for (float scale : {1.0f, 0.4f, 0.0f}) {
            dev.cfg.scale = scale;
            const int M = 9;
            std::vector<float> h((size_t) M * kAblHidden);
            for (auto& x : h) x = nd(g) * 3.0f;
            std::vector<float> ref = h;
            for (int r = 0; r < M; ++r) ink_ablate_ref_multi_row(ref.data() + (size_t) r * kAblHidden, u.data(), K, scale);
            float* d = nullptr; cudaMalloc(&d, h.size() * 4); cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
            dev.apply_input(0, d, M, 17);
            std::vector<float> got(h.size());
            CHECK(cudaMemcpy(got.data(), d, h.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            cudaFree(d);
            CHECK(std::memcmp(got.data(), ref.data(), h.size() * 4) == 0);
            if (scale == 1.0f) {
                double worst = 0;
                for (int r = 0; r < M; ++r) for (int k = 0; k < K; ++k) {
                    double dd = 0, nn = 0;
                    for (int j = 0; j < kAblHidden; ++j) { dd += (double) got[(size_t) r * kAblHidden + j] * u[(size_t) k * kAblHidden + j]; nn += (double) h[(size_t) r * kAblHidden + j] * h[(size_t) r * kAblHidden + j]; }
                    worst = std::fmax(worst, std::fabs(dd) / std::sqrt(nn));
                }
                CHECK(worst < 1e-5);
            }
            if (scale == 0.0f) CHECK(std::memcmp(got.data(), h.data(), h.size() * 4) == 0);
        }
        dev.release();
    }
    CHECK(cudaGetLastError() == cudaSuccess);
    cudaFree(d_v); cudaFree(d_stat);
    if (g_fail) { std::fprintf(stderr, "%d check(s) failed\n", g_fail); return 1; }
    std::puts("ink_ablate_test (cuda): ok");
    return 0;
}
