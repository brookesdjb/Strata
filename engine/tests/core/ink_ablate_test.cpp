// engine/tests/core/ink_ablate_test.cpp - the --project residual projection: the spec parsers, the control-vector GGUF loader
// (written here, tiny) and the CPU oracle of the kernel; host only, no GPU. The kernel itself is checked against the same oracle by
// engine/src/inkling2/cuda/ink_ablate_test.cu (needs a card).
#include "ink_ablate.h"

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
    const std::string path = dir + "/ink_ablate_test.gguf";
    std::string err;
    std::mt19937 g(1234);

    // ---- spec parsers
    std::string file; float sc = 0;
    CHECK(ink_ablate_parse_file_scale("a.gguf", file, sc, err) && file == "a.gguf" && sc == 1.0f);
    CHECK(ink_ablate_parse_file_scale("a.gguf:0.5", file, sc, err) && file == "a.gguf" && sc == 0.5f);
    CHECK(ink_ablate_parse_file_scale("a.gguf:-2", file, sc, err) && sc == -2.0f);
    CHECK(ink_ablate_parse_file_scale("C:\\x\\v.gguf", file, sc, err) && file == "C:\\x\\v.gguf" && sc == 1.0f);
    CHECK(ink_ablate_parse_file_scale("C:\\x\\v.gguf:0.25", file, sc, err) && file == "C:\\x\\v.gguf" && sc == 0.25f);
    CHECK(ink_ablate_parse_file_scale("/m/v.gguf:0", file, sc, err) && sc == 0.0f);
    CHECK(!ink_ablate_parse_file_scale("a.gguf:nan", file, sc, err));
    CHECK(!ink_ablate_parse_file_scale(":1", file, sc, err));
    InkAblateCfg c;
    CHECK(ink_ablate_parse_dir("per-visit", c, err) && c.per_visit);
    CHECK(ink_ablate_parse_dir("single:17", c, err) && !c.per_visit && c.single == 17);
    CHECK(ink_ablate_parse_dir("single:47", c, err) && c.single == 47);
    CHECK(!ink_ablate_parse_dir("single:48", c, err));
    CHECK(!ink_ablate_parse_dir("single:-1", c, err));
    CHECK(!ink_ablate_parse_dir("single:", c, err));
    CHECK(!ink_ablate_parse_dir("single:3x", c, err));
    CHECK(!ink_ablate_parse_dir("both", c, err));
    InkAblateCfg ci; ci.on = true; ci.per_visit = false; ci.single = 9; ci.scale = 0.75f;
    CHECK(ink_ablate_info(ci) == "single:9:0.75");
    ci.per_visit = true; ci.scale = 1.0f;
    CHECK(ink_ablate_info(ci) == "per-visit:1");
    CHECK(ink_ablate_info(InkAblateCfg()) == "off");
    CHECK(ink_ablate_tensor_index("direction.0") == 0 && ink_ablate_tensor_index("direction.47") == 47);
    CHECK(ink_ablate_tensor_index("direction.07") == -1 && ink_ablate_tensor_index("direction.-1") == -1 && ink_ablate_tensor_index("direction.") == -1);
    CHECK(ink_ablate_tensor_index("token_embd") == -2);

    // ---- loader: per-visit with a gap (visits 0, 5, 47), directions of different norms
    std::vector<float> d0 = rnd_vec(g, kAblHidden, 3.0f), d5 = rnd_vec(g, kAblHidden, 0.01f), d47 = rnd_vec(g, kAblHidden);
    CHECK(write_gguf(path, "controlvector", {dirt(0, d0), dirt(5, d5), dirt(47, d47)}));
    InkAblateCfg cfg; cfg.on = true; cfg.file = path; cfg.per_visit = true; cfg.scale = 1.0f;
    InkAblateDirs D;
    CHECK(ink_ablate_load(cfg, D, err));
    CHECK(D.rows == kAblVisits && D.visit_row[0] == 0 && D.visit_row[5] == 5 && D.visit_row[47] == 47 && D.visit_row[1] == -1 && D.embed_row == 0);
    for (int v : {0, 5, 47}) {
        const float* r = D.dir.data() + (size_t) v * kAblHidden;
        CHECK(std::fabs(dot_d(r, r) - 1.0) < 1e-5);
    }
    // direction.5 had a tiny norm: unit length anyway, and parallel to the input
    {
        const float* r = D.dir.data() + (size_t) 5 * kAblHidden;
        double cs = dot_d(r, d5.data()) / std::sqrt(dot_d(d5.data(), d5.data()));
        CHECK(std::fabs(cs - 1.0) < 1e-5);
    }
    CHECK(D.digest != 0);
    // per-visit without direction.0: the embedding is not projected
    CHECK(write_gguf(path, "controlvector", {dirt(5, d5)}));
    CHECK(ink_ablate_load(cfg, D, err) && D.embed_row == -1 && D.visit_row[5] == 5 && D.visit_row[0] == -1);

    // single:V
    CHECK(write_gguf(path, "controlvector", {dirt(0, d0), dirt(5, d5), dirt(47, d47)}));
    InkAblateCfg cs = cfg; cs.per_visit = false; cs.single = 47; cs.scale = 0.5f;
    CHECK(ink_ablate_load(cs, D, err) && D.rows == 1 && D.embed_row == 0);
    for (int v = 0; v < kAblVisits; ++v) CHECK(D.visit_row[v] == 0);
    {
        double cos = dot_d(D.dir.data(), d47.data()) / std::sqrt(dot_d(d47.data(), d47.data()));
        CHECK(std::fabs(cos - 1.0) < 1e-5);
    }
    const uint64_t dg_single = D.digest;
    cs.scale = 0.75f; CHECK(ink_ablate_load(cs, D, err) && D.digest != dg_single);   // the scale is part of the identity
    cs.single = 6; CHECK(!ink_ablate_load(cs, D, err) && err.find("direction.6") != std::string::npos);

    // ---- refusals
    err.clear(); cfg.file = path + ".missing"; CHECK(!ink_ablate_load(cfg, D, err) && !err.empty()); cfg.file = path;
    CHECK(write_gguf(path, "llama", {dirt(5, d5)}));
    CHECK(!ink_ablate_load(cfg, D, err) && err.find("controlvector") != std::string::npos);
    CHECK(write_gguf(path, "controlvector", {}));
    CHECK(!ink_ablate_load(cfg, D, err) && err.find("no direction") != std::string::npos);
    CHECK(write_gguf(path, "controlvector", {dirt(5, std::vector<float>(2303, 1.0f))}));
    CHECK(!ink_ablate_load(cfg, D, err) && err.find("2304") != std::string::npos);
    CHECK(write_gguf(path, "controlvector", {dirt(48, d5)}));
    CHECK(!ink_ablate_load(cfg, D, err) && err.find("0..47") != std::string::npos);
    CHECK(write_gguf(path, "controlvector", {dirt(5, std::vector<float>(kAblHidden, 0.0f))}));
    CHECK(!ink_ablate_load(cfg, D, err) && err.find("zero") != std::string::npos);
    { std::vector<float> bad = d5; bad[100] = NAN;
      CHECK(write_gguf(path, "controlvector", {dirt(5, bad)})); CHECK(!ink_ablate_load(cfg, D, err) && err.find("non-finite") != std::string::npos);
      bad[100] = INFINITY; CHECK(write_gguf(path, "controlvector", {dirt(5, bad)})); CHECK(!ink_ablate_load(cfg, D, err) && err.find("non-finite") != std::string::npos); }
    { TensorSpec t = dirt(5, d5); t.type = 1;   // f16
      CHECK(write_gguf(path, "controlvector", {t})); CHECK(!ink_ablate_load(cfg, D, err) && err.find("f32") != std::string::npos); }
    CHECK(write_gguf(path, "controlvector", {dirt(5, d5), dirt(47, d47)}, /*truncate=*/true));
    CHECK(!ink_ablate_load(cfg, D, err));
    { InkAblateCfg nf = cfg; nf.scale = NAN; CHECK(write_gguf(path, "controlvector", {dirt(5, d5)})); CHECK(!ink_ablate_load(nf, D, err)); }

    // ---- the formula (CPU oracle): h' = h - s (h.v) v
    {
        std::vector<float> v = rnd_vec(g, kAblHidden); double n = std::sqrt(dot_d(v.data(), v.data())); for (auto& x : v) x = (float) (x / n);
        std::vector<float> h = rnd_vec(g, kAblHidden * 3, 2.0f);
        // scale 1: the component along v is gone (to float rounding)
        std::vector<float> h1 = h; ink_ablate_ref(h1.data(), 3, v.data(), 1.0f);
        for (int r = 0; r < 3; ++r) {
            const double before = dot_d(h.data() + r * kAblHidden, v.data()), after = dot_d(h1.data() + r * kAblHidden, v.data());
            CHECK(std::fabs(after) < 2e-5 * std::fabs(before) + 1e-5);
            // the orthogonal part is unchanged
            double maxd = 0;
            for (int j = 0; j < kAblHidden; ++j) {
                const double expect = h[r * kAblHidden + j] - before * v[j];
                maxd = std::fmax(maxd, std::fabs(expect - h1[r * kAblHidden + j]));
            }
            CHECK(maxd < 1e-4);
        }
        // scale 0: bit for bit unchanged
        std::vector<float> h0 = h; ink_ablate_ref(h0.data(), 3, v.data(), 0.0f);
        CHECK(std::memcmp(h0.data(), h.data(), h.size() * 4) == 0);
        // scale 0.5 removes half, scale -1 doubles the component
        std::vector<float> hh = h; ink_ablate_ref(hh.data(), 3, v.data(), 0.5f);
        std::vector<float> hm = h; ink_ablate_ref(hm.data(), 3, v.data(), -1.0f);
        for (int r = 0; r < 3; ++r) {
            const double before = dot_d(h.data() + r * kAblHidden, v.data());
            CHECK(std::fabs(dot_d(hh.data() + r * kAblHidden, v.data()) - 0.5 * before) < 1e-4 * (1 + std::fabs(before)));
            CHECK(std::fabs(dot_d(hm.data() + r * kAblHidden, v.data()) - 2.0 * before) < 1e-4 * (1 + std::fabs(before)));
        }
        // idempotent at scale 1 (second pass changes almost nothing); rows are independent (M does not matter)
        std::vector<float> h2 = h1; ink_ablate_ref(h2.data(), 3, v.data(), 1.0f);
        double mx = 0; for (size_t i = 0; i < h.size(); ++i) mx = std::fmax(mx, std::fabs(h2[i] - h1[i]));
        CHECK(mx < 1e-4);
        std::vector<float> row = std::vector<float>(h.begin() + kAblHidden, h.begin() + 2 * kAblHidden); ink_ablate_ref(row.data(), 1, v.data(), 1.0f);
        CHECK(std::memcmp(row.data(), h1.data() + kAblHidden, kAblHidden * 4) == 0);
        // the reduction order is a fixed function of the data: a repeat gives the same bits
        CHECK(ink_ablate_ref_dot(h.data(), v.data()) == ink_ablate_ref_dot(h.data(), v.data()));
        // and it is a good dot product
        CHECK(std::fabs(ink_ablate_ref_dot(h.data(), v.data()) - dot_d(h.data(), v.data())) < 1e-3);
    }
    // ---- abl/read: multi:A,B,C parser, the orthonormalised subspace, read-point tensor prefixes
    {
        InkAblateCfg m;
        CHECK(ink_ablate_parse_dir("multi:34,41", m, err) && !m.per_visit && m.multi.size() == 2 && m.multi[0] == 34 && m.multi[1] == 41);
        CHECK(ink_ablate_parse_dir("multi:1,2,3,4,5,6,7,8", m, err) && m.multi.size() == 8);
        CHECK(!ink_ablate_parse_dir("multi:1,2,3,4,5,6,7,8,9", m, err));   // more than kAblMaxMulti
        CHECK(!ink_ablate_parse_dir("multi:5", m, err));                   // one direction is single:
        CHECK(!ink_ablate_parse_dir("multi:5,5", m, err));                 // repeated
        CHECK(!ink_ablate_parse_dir("multi:5,48", m, err));
        CHECK(!ink_ablate_parse_dir("multi:5,", m, err));
        CHECK(!ink_ablate_parse_dir("multi:", m, err));
        CHECK(!ink_ablate_parse_dir("multi:5,x", m, err));
        CHECK(ink_ablate_parse_dir("single:3", m, err) && m.multi.empty());   // a later single: clears the list
        CHECK(ink_ablate_parse_dir("multi:34,41,2", m, err)); m.on = true; m.scale = 1.0f;
        CHECK(ink_ablate_info(m) == "multi:34,41,2:1");

        // three directions, the second strongly correlated with the first (not parallel), different norms
        std::vector<float> a = rnd_vec(g, kAblHidden, 5.0f), b = rnd_vec(g, kAblHidden, 0.1f), c3 = rnd_vec(g, kAblHidden);
        for (int j = 0; j < kAblHidden; ++j) b[j] += 0.02f * a[j];
        InkAblateCfg mc; mc.file = path; mc.on = true; mc.scale = 1.0f; CHECK(ink_ablate_parse_dir("multi:34,41,2", mc, err));
        CHECK(write_gguf(path, "controlvector", {dirt(34, a), dirt(41, b), dirt(2, c3)}));
        InkAblateDirs M3;
        CHECK(ink_ablate_load(mc, M3, err) && M3.rows == 3 && M3.nsub == 3 && M3.embed_row == 0);
        for (int v = 0; v < kAblVisits; ++v) CHECK(M3.visit_row[v] == 0);
        for (int i = 0; i < 3; ++i)
            for (int k = 0; k < 3; ++k) {
                const double d = dot_d(M3.dir.data() + (size_t) i * kAblHidden, M3.dir.data() + (size_t) k * kAblHidden);
                CHECK(std::fabs(d - (i == k ? 1.0 : 0.0)) < 2e-6);   // orthonormal
            }
        // the span is the span of a, b, c3: each of them is reproduced by the basis (residual ~ float rounding)
        for (const std::vector<float>* src : {&a, &b, &c3}) {
            std::vector<double> r(src->begin(), src->end());
            for (int i = 0; i < 3; ++i) {
                const float* u = M3.dir.data() + (size_t) i * kAblHidden;
                double dt = 0; for (int j = 0; j < kAblHidden; ++j) dt += r[j] * u[j];
                for (int j = 0; j < kAblHidden; ++j) r[j] -= dt * u[j];
            }
            double n2 = 0, s2 = 0; for (int j = 0; j < kAblHidden; ++j) { n2 += r[j] * r[j]; s2 += (double) (*src)[j] * (*src)[j]; }
            CHECK(std::sqrt(n2) < 1e-5 * std::sqrt(s2));
        }
        // the oracle of the subspace projection: scale 1 leaves no component in any of the three directions; the orthogonal complement is untouched
        {
            std::vector<float> h = rnd_vec(g, kAblHidden, 2.0f), h1 = h;
            ink_ablate_ref_multi_row(h1.data(), M3.dir.data(), 3, 1.0f);
            for (const std::vector<float>* src : {&a, &b, &c3}) {
                double dt = 0, nn = 0; for (int j = 0; j < kAblHidden; ++j) { dt += (double) h1[j] * (*src)[j]; nn += (double) (*src)[j] * (*src)[j]; }
                CHECK(std::fabs(dt) / std::sqrt(nn) < 1e-4);
            }
            // equals h minus the double precision projection onto the span
            double maxd = 0;
            std::vector<double> e(h.begin(), h.end());
            for (int i = 0; i < 3; ++i) {
                const float* u = M3.dir.data() + (size_t) i * kAblHidden;
                double dt = 0; for (int j = 0; j < kAblHidden; ++j) dt += (double) h[j] * u[j];
                for (int j = 0; j < kAblHidden; ++j) e[j] -= dt * u[j];
            }
            for (int j = 0; j < kAblHidden; ++j) maxd = std::fmax(maxd, std::fabs(e[j] - h1[j]));
            CHECK(maxd < 1e-4);
            // scale 0: nothing; K = 1 is the single projection (same bits)
            std::vector<float> h0 = h; ink_ablate_ref_multi_row(h0.data(), M3.dir.data(), 3, 0.0f);
            CHECK(std::memcmp(h0.data(), h.data(), h.size() * 4) == 0);
            std::vector<float> s1 = h, s2 = h; ink_ablate_ref_multi_row(s1.data(), M3.dir.data(), 1, 0.7f); ink_ablate_ref_row(s2.data(), M3.dir.data(), 0.7f);
            CHECK(std::memcmp(s1.data(), s2.data(), s1.size() * 4) == 0);
        }
        // refusals: a missing direction, a (nearly) dependent one, a duplicate of an earlier one scaled
        CHECK(write_gguf(path, "controlvector", {dirt(34, a), dirt(41, b)}));
        CHECK(!ink_ablate_load(mc, M3, err) && err.find("direction.2") != std::string::npos);
        { std::vector<float> dep(kAblHidden); for (int j = 0; j < kAblHidden; ++j) dep[j] = 3.0f * a[j] + 1e-5f * c3[j];
          CHECK(write_gguf(path, "controlvector", {dirt(34, a), dirt(41, dep), dirt(2, c3)}));
          CHECK(!ink_ablate_load(mc, M3, err) && err.find("direction.41") != std::string::npos && err.find("span") != std::string::npos); }
        { std::vector<float> dep(kAblHidden); for (int j = 0; j < kAblHidden; ++j) dep[j] = a[j] + 0.5f * b[j];
          CHECK(write_gguf(path, "controlvector", {dirt(34, a), dirt(41, b), dirt(2, dep)}));
          CHECK(!ink_ablate_load(mc, M3, err) && err.find("direction.2") != std::string::npos); }
        // the digest depends on the list
        CHECK(write_gguf(path, "controlvector", {dirt(34, a), dirt(41, b), dirt(2, c3)}));
        CHECK(ink_ablate_load(mc, M3, err)); const uint64_t dg3 = M3.digest;
        InkAblateCfg m2 = mc; CHECK(ink_ablate_parse_dir("multi:34,2,41", m2, err) && ink_ablate_load(m2, M3, err) && M3.digest != dg3);

        // read points: attn_in.<v> overrides direction.<v>; the chain of prefixes; allow_empty
        std::vector<float> ra = rnd_vec(g, kAblHidden), rb = rnd_vec(g, kAblHidden), rm = rnd_vec(g, kAblHidden);
        CHECK(write_gguf(path, "controlvector", {dirt(20, d0), {"attn_in.20", 0, (uint64_t) kAblHidden, ra}, {"kv_in.20", 0, (uint64_t) kAblHidden, rb}, {"moe_in.20", 0, (uint64_t) kAblHidden, rm}, dirt(21, d5)}));
        auto load_pref = [&](std::vector<std::string> pre, int single, InkAblateDirs& out) {
            InkAblateCfg rc; rc.file = path; rc.on = true; rc.per_visit = false; rc.single = single; rc.prefixes = pre; rc.allow_empty = true;
            return ink_ablate_load(rc, out, err);
        };
        auto cosine = [&](const InkAblateDirs& o, const std::vector<float>& x) { return std::fabs(dot_d(o.dir.data(), x.data())) / std::sqrt(dot_d(x.data(), x.data())); };
        InkAblateDirs P;
        CHECK(load_pref({"attn_in", "direction"}, 20, P) && std::fabs(cosine(P, ra) - 1.0) < 1e-5);
        CHECK(load_pref({"kv_in", "attn_in", "direction"}, 20, P) && std::fabs(cosine(P, rb) - 1.0) < 1e-5);
        CHECK(load_pref({"moe_in", "direction"}, 20, P) && std::fabs(cosine(P, rm) - 1.0) < 1e-5);
        CHECK(load_pref({"direction"}, 20, P) && std::fabs(cosine(P, d0) - 1.0) < 1e-5);
        CHECK(load_pref({"moe_in", "direction"}, 21, P) && std::fabs(cosine(P, d5) - 1.0) < 1e-5);   // no moe_in.21: falls back to direction.21
        CHECK(load_pref({"moe_in", "direction"}, 3, P) && P.visit_row[10] == -1 && P.embed_row == -1);   // allow_empty: no direction there, nothing is projected
        { InkAblateCfg rc; rc.file = path; rc.per_visit = false; rc.single = 3; CHECK(!ink_ablate_load(rc, P, err)); }   // the write loader still refuses it
        // a bad tensor of a prefix in use is an error even if shadowed
        CHECK(write_gguf(path, "controlvector", {dirt(20, d0), {"attn_in.20", 0, (uint64_t) 2303, std::vector<float>(2303, 1.0f)}}));
        CHECK(!load_pref({"attn_in", "direction"}, 20, P) && err.find("attn_in.20") != std::string::npos);
        CHECK(load_pref({"moe_in", "direction"}, 20, P));   // the moe_in loader does not look at attn_in.*
    }
    std::remove(path.c_str());
    if (g_fail) { std::fprintf(stderr, "%d check(s) failed\n", g_fail); return 1; }
    std::puts("ink_ablate_test: ok");
    return 0;
}
