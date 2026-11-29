// engine/tests/core/ink_steer_test.cpp - the --steer activation addition: spec parser, INFO field, refusals, the CPU oracle (cosine shift, alpha 0, abs, composition
// with the projection). Host only, no GPU. The kernel is checked against the same oracle by engine/src/inkling2/cuda/ink_steer_test.cu.
#include "ink_steer.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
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

static std::vector<float> rnd_vec(std::mt19937& g, int n, float amp = 1.0f) {
    std::normal_distribution<float> nd(0.0f, amp);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(g);
    return v;
}
static TensorSpec dirt(int v, const std::vector<float>& d) { return {"direction." + std::to_string(v), 0, (uint64_t) d.size(), d}; }
static double dot_d(const float* a, const float* b) { double s = 0; for (int j = 0; j < kAblHidden; ++j) s += (double) a[j] * b[j]; return s; }


int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    const std::string path = dir + "/ink_steer_test.gguf";
    std::mt19937 g(77);
    std::string err;
    InkSteerCfg c;

    // ---- parser
    CHECK(ink_steer_parse("a.gguf:-0.16", "", "single:27", "", "", c, err) && c.on && c.at_read && c.rel && c.alpha == -0.16f && c.file == "a.gguf" && !c.dir.per_visit && c.dir.single == 27 && c.points == 7);
    CHECK(ink_steer_info(c) == "read:single-27:-0.16:rel:attn_in+kv_in+moe_in");
    CHECK(ink_steer_parse("C:\\x\\v.gguf:0.5", "write", "per-visit", "", "abs", c, err) && !c.at_read && !c.rel && c.alpha == 0.5f && c.file == "C:\\x\\v.gguf" && c.dir.per_visit);
    CHECK(ink_steer_info(c) == "write:per-visit:0.5:abs");
    CHECK(ink_steer_parse("a.gguf:-0.1", "read", "single:0", "moe_in", "rel", c, err) && c.points == kSteerMoe && ink_steer_info(c) == "read:single-0:-0.1:rel:moe_in");
    CHECK(ink_steer_parse("a.gguf:-0.1", "read", "single:0", "kv_in,attn_in", "", c, err) && c.points == (kSteerKv | kSteerAttn));
    CHECK(ink_steer_parse("a.gguf:0", "", "single:3", "", "", c, err) && c.alpha == 0.0f);   // alpha 0 is allowed (byte-identical to off)
    CHECK(ink_steer_info(InkSteerCfg()) == "off");
    // refusals
    CHECK(!ink_steer_parse("", "", "single:1", "", "", c, err));
    CHECK(!ink_steer_parse("a.gguf", "", "single:1", "", "", c, err) && err.find("ALPHA") != std::string::npos);   // alpha required
    CHECK(!ink_steer_parse("a.gguf:nan", "", "single:1", "", "", c, err));
    CHECK(!ink_steer_parse("a.gguf:inf", "", "single:1", "", "", c, err));
    CHECK(!ink_steer_parse("a.gguf:-0.1", "middle", "single:1", "", "", c, err));
    CHECK(!ink_steer_parse("a.gguf:-0.1", "", "single:1", "", "sideways", c, err));
    CHECK(!ink_steer_parse("a.gguf:-0.1", "", "", "", "", c, err));
    CHECK(!ink_steer_parse("a.gguf:-0.1", "", "single:48", "", "", c, err));
    CHECK(!ink_steer_parse("a.gguf:-0.1", "", "single:-1", "", "", c, err));
    CHECK(!ink_steer_parse("a.gguf:-0.1", "", "multi:1,2", "", "", c, err) && err.find("multi") != std::string::npos);
    CHECK(!ink_steer_parse("a.gguf:-0.1", "", "single:1", "post_moe", "", c, err));
    CHECK(!ink_steer_parse("a.gguf:-0.1", "", "single:1", "moe_in,moe_in", "", c, err));
    CHECK(!ink_steer_parse("a.gguf:-0.1", "write", "single:1", "moe_in", "", c, err));
    CHECK(!ink_steer_parse("a.gguf:-0.1", "", "single:1", "attn_in,", "", c, err));
    CHECK(err.find("--project") == std::string::npos);

    // ---- oracle
    std::vector<float> v = rnd_vec(g, kAblHidden);
    { double n = 0; for (float x : v) n += (double) x * x; for (auto& x : v) x = (float) (x / std::sqrt(n)); }
    // alpha 0: untouched, both modes
    for (bool rel : {true, false}) {
        std::vector<float> h = rnd_vec(g, kAblHidden, 3.0f), r = h;
        ink_steer_ref_row(r.data(), v.data(), 0.0f, rel);
        CHECK(std::memcmp(r.data(), h.data(), kAblHidden * 4) == 0);
    }
    // relative: x + alpha |x| v. the cosine moves by (c + a) / sqrt(1 + 2 a c + a^2) - c (about alpha); the norm by sqrt(1 + 2ac + a^2)
    for (float alpha : {-0.16f, -0.09f, 0.1f, -0.5f}) for (float amp : {1.0f, 40.0f, 0.01f}) {
        std::vector<float> h = rnd_vec(g, kAblHidden, amp), r = h;
        const double n0 = std::sqrt(dot_d(h.data(), h.data())), c0 = dot_d(h.data(), v.data()) / n0;
        ink_steer_ref_row(r.data(), v.data(), alpha, true);
        const double n1 = std::sqrt(dot_d(r.data(), r.data())), c1 = dot_d(r.data(), v.data()) / n1;
        const double ex_n = n0 * std::sqrt(1 + 2.0 * alpha * c0 + (double) alpha * alpha), ex_c = (c0 + alpha) / std::sqrt(1 + 2.0 * alpha * c0 + (double) alpha * alpha);
        CHECK(std::fabs(n1 - ex_n) < 1e-4 * n0);
        CHECK(std::fabs(c1 - ex_c) < 1e-5);
        if (std::fabs(alpha) <= 0.2f) CHECK(std::fabs((c1 - c0) - alpha) < 0.02 * std::fabs(alpha) + 0.01);   // about alpha for the small shifts used (second order a/sqrt(1+a^2) at larger ones)
    }
    // exactly alpha on a row orthogonal to v when |alpha| is small is c1 = a/sqrt(1+a^2)
    {
        std::vector<float> h = rnd_vec(g, kAblHidden, 2.0f);
        const double d = dot_d(h.data(), v.data());
        for (int j = 0; j < kAblHidden; ++j) h[j] = (float) (h[j] - d * v[j]);   // orthogonal
        std::vector<float> r = h;
        ink_steer_ref_row(r.data(), v.data(), -0.16f, true);
        const double c1 = dot_d(r.data(), v.data()) / std::sqrt(dot_d(r.data(), r.data()));
        CHECK(std::fabs(c1 - (-0.16 / std::sqrt(1 + 0.16 * 0.16))) < 1e-5);
    }
    // abs: x + alpha v, the norm of the row does not enter
    {
        std::vector<float> h = rnd_vec(g, kAblHidden, 5.0f), r = h, r2(h.size());
        ink_steer_ref_row(r.data(), v.data(), 0.75f, false);
        for (int j = 0; j < kAblHidden; ++j) r2[j] = std::fmaf(0.75f, v[j], h[j]);
        CHECK(std::memcmp(r.data(), r2.data(), kAblHidden * 4) == 0);
    }
    // deterministic: same bits twice; composition order: projection first, then the addition (the component along v is then exactly alpha |x'|)
    {
        std::vector<float> h = rnd_vec(g, kAblHidden, 4.0f), a = h, b = h;
        ink_ablate_ref_row(a.data(), v.data(), 1.0f);
        ink_steer_ref_row(a.data(), v.data(), -0.2f, true);
        ink_ablate_ref_row(b.data(), v.data(), 1.0f);
        ink_steer_ref_row(b.data(), v.data(), -0.2f, true);
        CHECK(std::memcmp(a.data(), b.data(), kAblHidden * 4) == 0);
        std::vector<float> p = h;
        ink_ablate_ref_row(p.data(), v.data(), 1.0f);
        const double np = std::sqrt(dot_d(p.data(), p.data()));
        CHECK(std::fabs(dot_d(a.data(), v.data()) - (-0.2 * np)) < 1e-4 * np);   // v-component = alpha |x_projected|
        std::vector<float> rev = h;   // the other order gives something else (addition first is then projected away)
        ink_steer_ref_row(rev.data(), v.data(), -0.2f, true);
        ink_ablate_ref_row(rev.data(), v.data(), 1.0f);
        CHECK(std::fabs(dot_d(rev.data(), v.data())) < 1e-4 * np);
    }

    // ---- loader reuse: the read point tensors (attn_in / kv_in / moe_in override direction), allow_empty for a point with none
    {
        std::vector<float> d1 = rnd_vec(g, kAblHidden), d2 = rnd_vec(g, kAblHidden);
        std::vector<TensorSpec> ts;
        ts.push_back({"moe_in.5", 0, (uint64_t) kAblHidden, d1});
        CHECK(write_gguf(path, "controlvector", ts));
        InkAblateCfg rc; rc.file = path; rc.on = true; rc.per_visit = false; rc.single = 5; rc.allow_empty = true;
        InkAblateDirs out;
        rc.prefixes = {"moe_in", "direction"};
        CHECK(ink_ablate_load(rc, out, err) && out.visit_row[0] == 0);
        rc.prefixes = {"attn_in", "direction"};
        CHECK(ink_ablate_load(rc, out, err) && out.visit_row[0] == -1);   // this point has no direction: not steered
    }
    std::remove(path.c_str());
    if (g_fail) { std::fprintf(stderr, "%d check(s) failed\n", g_fail); return 1; }
    std::puts("ink_steer_test: ok");
    return 0;
}
