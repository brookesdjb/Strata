// engine/src/inkling2/cuda/ink_steer_test.cu - bitwise test of k_ink_steer (--steer) against the CPU oracle in ../ink_steer.h, plus the device path InkSteerDev::apply_input / apply_site.
//
// Build (no model needed):  nvcc -O3 -std=c++20 --expt-relaxed-constexpr -I<repo>/engine/src/inkling2/cuda -I<repo>/engine/include ink_steer_test.cu -o ink_steer_test
// Run: ./ink_steer_test    needs a card; exit code 0 = every row of every case is bit-identical to the oracle.
#include "ink_steer.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::ink;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

struct TensorSpec { std::string name; uint32_t type; uint64_t n; std::vector<float> data; };

// A minimal GGUF v3: general.architecture (+ optional extra string keys), f32 tensors of 1 dim.
static void wr(std::string& b, const void* p, size_t n) { b.append(static_cast<const char*>(p), n); }
static void wr_str(std::string& b, const std::string& s) { uint64_t n = s.size(); wr(b, &n, 8); b += s; }
static bool write_gguf(const std::string& path, const std::string& arch, const std::vector<TensorSpec>& ts, bool truncate = false) {
    std::string b;
    const uint32_t magic = 0x46554747u, ver = 3;
    const uint64_t nt = ts.size(), nkv = 1;
    wr(b, &magic, 4); wr(b, &ver, 4); wr(b, &nt, 8); wr(b, &nkv, 8);
    wr_str(b, "general.architecture");
    const uint32_t tstr = 8; wr(b, &tstr, 4); wr_str(b, arch);
    uint64_t off = 0;
    for (const auto& t : ts) {
        wr_str(b, t.name);
        const uint32_t nd = 1; wr(b, &nd, 4); wr(b, &t.n, 8);
        wr(b, &t.type, 4); wr(b, &off, 8);
        off += (t.n * 4 + 31) / 32 * 32;
    }
    while (b.size() % 32) b.push_back('\0');
    for (const auto& t : ts) {
        std::string d(static_cast<const char*>(static_cast<const void*>(t.data.data())), t.data.size() * 4);
        d.resize((t.n * 4 + 31) / 32 * 32, '\0');
        b += d;
    }
    if (truncate && b.size() > 40) b.resize(b.size() - 40);
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    std::fwrite(b.data(), 1, b.size(), f);
    std::fclose(f);
    return true;
}


int main() {
    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> v(kAblHidden);
    double n2 = 0;
    for (auto& x : v) { x = nd(g); n2 += (double) x * x; }
    for (auto& x : v) x = (float) (x / std::sqrt(n2));
    float *d_v = nullptr, *d_h = nullptr;
    cudaMalloc(&d_v, kAblHidden * 4);
    cudaMemcpy(d_v, v.data(), kAblHidden * 4, cudaMemcpyHostToDevice);
    for (int M : {1, 2, 7, 16, 64, 257}) for (float alpha : {-0.16f, -0.09f, 0.3f, 0.0f, 1.0f / 3.0f}) for (float amp : {1.0f, 100.0f, 0.001f}) for (bool rel : {true, false}) {
        std::vector<float> h((size_t) M * kAblHidden);
        for (auto& x : h) x = nd(g) * amp;
        std::vector<float> ref = h;
        for (int r = 0; r < M; ++r) ink_steer_ref_row(ref.data() + (size_t) r * kAblHidden, v.data(), alpha, rel);
        cudaMalloc(&d_h, h.size() * 4);
        cudaMemcpy(d_h, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        if (rel) k_ink_steer<true><<<M, kAblThreads>>>(d_h, d_v, alpha); else k_ink_steer<false><<<M, kAblThreads>>>(d_h, d_v, alpha);
        std::vector<float> got(h.size());
        CHECK(cudaMemcpy(got.data(), d_h, h.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        cudaFree(d_h);
        CHECK(std::memcmp(got.data(), ref.data(), h.size() * 4) == 0);
        if (alpha == 0.0f) CHECK(std::memcmp(got.data(), h.data(), h.size() * 4) == 0);
    }
    // the device path: a GGUF with moe_in.<v> / direction.<v>, single and per-visit, read prefix chain, write embed row
    {
        const std::string path = "ink_steer_test.gguf";
        std::vector<float> dv(kAblHidden), dw(kAblHidden);
        for (auto& x : dv) x = nd(g);
        for (auto& x : dw) x = nd(g);
        std::vector<TensorSpec> ts;
        ts.push_back({"moe_in.7", 0, (uint64_t) kAblHidden, dv});
        ts.push_back({"direction.9", 0, (uint64_t) kAblHidden, dw});
        CHECK(write_gguf(path, "controlvector", ts));
        std::vector<float> u1 = dv, u2 = dw;
        for (auto* u : {&u1, &u2}) { double s = 0; for (float x : *u) s += (double) x * x; for (auto& x : *u) x = (float) (x / std::sqrt(s)); }
        std::string err;
        std::vector<float> h(3 * (size_t) kAblHidden);
        for (auto& x : h) x = nd(g) * 5.0f;
        auto run = [&](InkSteerDev& d, int visit, int kind, bool input, const std::vector<float>& u, float alpha, bool rel, bool expect_change) {
            std::vector<float> ref = h;
            if (expect_change) for (int r = 0; r < 3; ++r) ink_steer_ref_row(ref.data() + (size_t) r * kAblHidden, u.data(), alpha, rel);
            float* dd = nullptr; cudaMalloc(&dd, h.size() * 4); cudaMemcpy(dd, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
            if (input) d.apply_input(0, dd, 3, visit); else d.apply_site(0, dd, 3, visit, kind);
            std::vector<float> got(h.size());
            CHECK(cudaMemcpy(got.data(), dd, h.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            cudaFree(dd);
            CHECK(std::memcmp(got.data(), ref.data(), h.size() * 4) == 0);
        };
        InkSteerCfg c;
        // read, single:7 from moe_in.7, used at every visit
        CHECK(ink_steer_parse(path + ":-0.16", "read", "single:7", "", "", c, err));
        InkSteerDev dm;
        CHECK(dm.setup(c, {"moe_in", "direction"}, err));
        run(dm, 0, 0, true, u1, -0.16f, true, true);
        run(dm, 47, 0, true, u1, -0.16f, true, true);
        // a point whose chain finds no tensor: single:7 is missing under attn_in/direction -> allow_empty: not steered
        InkSteerDev da;
        CHECK(da.setup(c, {"attn_in", "direction"}, err));
        run(da, 3, 0, true, u1, -0.16f, true, false);
        // write, per-visit: only visit 9 (and the embedding stays untouched: no direction.0)
        CHECK(ink_steer_parse(path + ":0.25", "write", "per-visit", "", "abs", c, err));
        InkSteerDev dw2;
        CHECK(dw2.setup(c, {"direction"}, err));
        run(dw2, 9, 1, false, u2, 0.25f, false, true);
        run(dw2, 8, 1, false, u2, 0.25f, false, false);
        run(dw2, 0, -1, false, u2, 0.25f, false, false);
        // write single:9: the embedding is steered too
        CHECK(ink_steer_parse(path + ":0.25", "write", "single:9", "", "abs", c, err));
        InkSteerDev ds;
        CHECK(ds.setup(c, {"direction"}, err));
        run(ds, 0, -1, false, u2, 0.25f, false, true);
        // a missing direction for a write single: error naming --steer
        CHECK(ink_steer_parse(path + ":0.25", "write", "single:11", "", "abs", c, err));
        InkSteerDev dx;
        CHECK(!dx.setup(c, {"direction"}, err) && err.find("--project") == std::string::npos);
        std::remove(path.c_str());
    }
    CHECK(cudaGetLastError() == cudaSuccess);
    cudaFree(d_v);
    if (g_fail) { std::fprintf(stderr, "%d check(s) failed\n", g_fail); return 1; }
    std::puts("ink_steer_test (cuda): ok");
    return 0;
}
