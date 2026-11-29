// engine/tests/core/ink_router_test.cpp - --router-bias / --router-mask: spec parsers, the .npy / GGUF loaders, the visit -> table expansion and the CPU
// oracle of the router select kernel with the bias; host only, no GPU. The kernel is compared with the same oracle by the GPU test (dump + python).
#include "ink_router.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::ink;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

static void wr(std::string& b, const void* p, size_t n) { b.append(static_cast<const char*>(p), n); }
static void wr_str(std::string& b, const std::string& s) { uint64_t n = s.size(); wr(b, &n, 8); b += s; }
static bool write_gguf(const std::string& path, const std::string& tname, const std::vector<float>& data, uint32_t type = 0) {
    std::string b;
    const uint32_t magic = 0x46554747u, ver = 3;
    const uint64_t nt = 1, nkv = 1;
    wr(b, &magic, 4); wr(b, &ver, 4); wr(b, &nt, 8); wr(b, &nkv, 8);
    wr_str(b, "general.architecture");
    const uint32_t tstr = 8; wr(b, &tstr, 4); wr_str(b, "routerbias");
    uint64_t off = 0, n = data.size();
    wr_str(b, tname);
    const uint32_t nd = 1; wr(b, &nd, 4); wr(b, &n, 8);
    wr(b, &type, 4); wr(b, &off, 8);
    while (b.size() % 32) b.push_back('\0');
    std::string d(reinterpret_cast<const char*>(data.data()), data.size() * 4);
    d.resize((n * 4 + 31) / 32 * 32, '\0');
    b += d;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    std::fwrite(b.data(), 1, b.size(), f);
    std::fclose(f);
    return true;
}
static bool write_npy(const std::string& path, const std::vector<float>& data, int rows, int cols, const char* descr = "<f4", bool fortran = false, size_t extra = 0) {
    std::string d = std::string("{'descr': '") + descr + "', 'fortran_order': " + (fortran ? "True" : "False") + ", 'shape': (" + std::to_string(rows) + ", " + std::to_string(cols) + "), }";
    size_t total = 10 + d.size() + 1;
    d.append((64 - total % 64) % 64, ' ');
    d += '\n';
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const unsigned char magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    const uint16_t hl = (uint16_t) d.size();
    std::fwrite(magic, 1, 8, f); std::fwrite(&hl, 2, 1, f); std::fwrite(d.data(), 1, d.size(), f);
    std::fwrite(data.data(), 4, data.size(), f);
    for (size_t i = 0; i < extra; ++i) std::fputc(0, f);
    std::fclose(f);
    return true;
}
static std::vector<float> rnd(std::mt19937& g, size_t n, float amp = 1.0f) {
    std::normal_distribution<float> nd(0.0f, amp);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(g);
    return v;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    std::string err;
    std::mt19937 g(4321);

    // ---- parsers
    std::string file; float sc = 0; int mode = -1;
    CHECK(ink_router_parse_file_scale("b.npy", file, sc, err) && file == "b.npy" && sc == 1.0f);
    CHECK(ink_router_parse_file_scale("b.npy:0.5", file, sc, err) && sc == 0.5f);
    CHECK(ink_router_parse_file_scale("b.npy:0", file, sc, err) && sc == 0.0f);
    CHECK(ink_router_parse_file_scale("C:\\x\\b.npy", file, sc, err) && file == "C:\\x\\b.npy" && sc == 1.0f);
    CHECK(!ink_router_parse_file_scale("b.npy:nan", file, sc, err));
    CHECK(!ink_router_parse_file_scale(":1", file, sc, err));
    CHECK(ink_router_parse_mode("logit", mode, err) && mode == 0);
    CHECK(ink_router_parse_mode("select", mode, err) && mode == 1);
    CHECK(!ink_router_parse_mode("x", mode, err));
    std::vector<std::pair<int, int>> mk;
    CHECK(ink_router_parse_mask("3:7", mk, err) && mk.size() == 1 && mk[0].first == 3 && mk[0].second == 7);
    CHECK(ink_router_parse_mask("0:0,47:127,10:5", mk, err) && mk.size() == 3);
    CHECK(!ink_router_parse_mask("48:1", mk, err));
    CHECK(!ink_router_parse_mask("1:128", mk, err));
    CHECK(!ink_router_parse_mask("1:2,1:2", mk, err));
    CHECK(!ink_router_parse_mask("1", mk, err));
    CHECK(!ink_router_parse_mask("1:2,", mk, err));
    CHECK(!ink_router_parse_mask("a:b", mk, err));
    CHECK(!ink_router_parse_mask("-1:2", mk, err));

    // ---- visit -> physical layer map (the engine's ink_visit_phys: prelude 0..5, core 6..17 x3, coda 18..23)
    CHECK(ink_router_visit_phys(0) == 0 && ink_router_visit_phys(5) == 5 && ink_router_visit_phys(6) == 6 && ink_router_visit_phys(17) == 17);
    CHECK(ink_router_visit_phys(18) == 6 && ink_router_visit_phys(29) == 17 && ink_router_visit_phys(30) == 6 && ink_router_visit_phys(41) == 17);
    CHECK(ink_router_visit_phys(42) == 18 && ink_router_visit_phys(47) == 23);

    // ---- loaders: .npy [48,128] and [24,128], GGUF, scale, mask, errors
    const std::string p48 = dir + "/rt48.npy", p24 = dir + "/rt24.npy", pg = dir + "/rt.gguf";
    const auto b48 = rnd(g, 48 * 128), b24 = rnd(g, 24 * 128);
    CHECK(write_npy(p48, b48, 48, 128) && write_npy(p24, b24, 24, 128));
    {
        InkRouterCfg c; c.bias_on = true; c.file = p48; c.scale = 0.5f;
        InkRouterTable t;
        CHECK(ink_router_load(c, t, err) && t.src_rows == 48 && t.bias.size() == 48 * 128);
        bool ok = true;
        for (size_t i = 0; i < t.bias.size(); ++i) ok = ok && t.bias[i] == 0.5f * b48[i];
        CHECK(ok);
        c.file = p24; c.scale = 2.0f;
        CHECK(ink_router_load(c, t, err) && t.src_rows == 24);
        ok = true;
        for (int v = 0; v < 48; ++v)
            for (int e = 0; e < 128; ++e) ok = ok && t.bias[v * 128 + e] == 2.0f * b24[ink_router_visit_phys(v) * 128 + e];
        CHECK(ok);
        // the three core passes of a layer share a row
        CHECK(std::memcmp(&t.bias[6 * 128], &t.bias[18 * 128], 128 * 4) == 0 && std::memcmp(&t.bias[6 * 128], &t.bias[30 * 128], 128 * 4) == 0);
        // scale 0: all zeros (the plumbing still runs, the result is bit-identical to off)
        c.scale = 0.0f;
        CHECK(ink_router_load(c, t, err));
        ok = true;
        for (float x : t.bias) ok = ok && x == 0.0f;
        CHECK(ok);
        // mask only (no file)
        InkRouterCfg m; m.mask = {{3, 7}, {40, 100}};
        CHECK(ink_router_load(m, t, err) && t.n_masked == 2 && std::isinf(t.bias[3 * 128 + 7]) && t.bias[3 * 128 + 7] < 0 && std::isinf(t.bias[40 * 128 + 100]));
        CHECK(t.bias[3 * 128 + 8] == 0.0f);
        // mask on top of a scaled file; the mask is not scaled
        InkRouterCfg mb = c; mb.scale = 0.0f; mb.mask = {{5, 5}};
        CHECK(ink_router_load(mb, t, err) && std::isinf(t.bias[5 * 128 + 5]) && t.bias[5 * 128 + 6] == 0.0f);
        // too many masked at one visit
        InkRouterCfg big;
        for (int e = 0; e < 121; ++e) big.mask.push_back({9, e});
        CHECK(!ink_router_load(big, t, err) && err.find("visit 9") != std::string::npos);
        big.mask.pop_back();   // 120 masked, 8 left: allowed
        CHECK(ink_router_load(big, t, err));
    }
    CHECK(write_gguf(pg, "router_bias", b48));
    {
        InkRouterCfg c; c.bias_on = true; c.file = pg; c.scale = 1.0f;
        InkRouterTable t;
        CHECK(ink_router_load(c, t, err) && t.src_rows == 48 && std::memcmp(t.bias.data(), b48.data(), 48 * 128 * 4) == 0);
        CHECK(write_gguf(pg, "router_bias", b24));
        CHECK(ink_router_load(c, t, err) && t.src_rows == 24);
        CHECK(write_gguf(pg, "other", b24));
        CHECK(!ink_router_load(c, t, err) && err.find("router_bias") != std::string::npos);
        CHECK(write_gguf(pg, "router_bias", rnd(g, 100)));
        CHECK(!ink_router_load(c, t, err));
        CHECK(write_gguf(pg, "router_bias", b24, 1));   // not f32
        CHECK(!ink_router_load(c, t, err));
    }
    {
        InkRouterCfg c; c.bias_on = true; c.scale = 1.0f;
        InkRouterTable t;
        c.file = dir + "/nonexistent.npy";
        CHECK(!ink_router_load(c, t, err) && err.find("nonexistent") != std::string::npos);
        const std::string bad = dir + "/rt_bad.npy";
        c.file = bad;
        CHECK(write_npy(bad, b24, 24, 128, "<f8"));
        CHECK(!ink_router_load(c, t, err) && err.find("float32") != std::string::npos);
        CHECK(write_npy(bad, b24, 24, 128, "<f4", true));
        CHECK(!ink_router_load(c, t, err) && err.find("C order") != std::string::npos);
        CHECK(write_npy(bad, rnd(g, 30 * 128), 30, 128));
        CHECK(!ink_router_load(c, t, err) && err.find("shape") != std::string::npos);
        CHECK(write_npy(bad, rnd(g, 48 * 100), 48, 100));
        CHECK(!ink_router_load(c, t, err) && err.find("shape") != std::string::npos);
        CHECK(write_npy(bad, b24, 24, 128, "<f4", false, 4));
        CHECK(!ink_router_load(c, t, err) && err.find("more data") != std::string::npos);
        auto nan = b24; nan[130] = NAN;
        CHECK(write_npy(bad, nan, 24, 128));
        CHECK(!ink_router_load(c, t, err) && err.find("non-finite") != std::string::npos && err.find("row 1") != std::string::npos);
        auto inf = b24; inf[5] = INFINITY;
        CHECK(write_npy(bad, inf, 24, 128));
        CHECK(!ink_router_load(c, t, err));   // an infinite file value is not a mask: use --router-mask
        c.file = p24; c.scale = INFINITY;
        CHECK(!ink_router_load(c, t, err));
    }

    // ---- info string
    {
        InkRouterCfg c; InkRouterTable t;
        CHECK(ink_router_info(c, t) == "off");
        c.bias_on = true; c.file = "/a/b/rb:v 1.npy"; c.scale = 0.5f;
        CHECK(ink_router_info(c, t) == "rb_v_1.npy:0.5:logit");
        c.mode = 1; t.n_masked = 2;
        CHECK(ink_router_info(c, t) == "rb_v_1.npy:0.5:select:mask=2");
        InkRouterCfg m; m.mask = {{1, 1}}; InkRouterTable tm; tm.n_masked = 1;
        CHECK(ink_router_info(m, tm) == "none:0:logit:mask=1");
    }

    // ---- oracle
    const float route_scale = 2.5f;
    for (int trial = 0; trial < 200; ++trial) {
        const auto lg = rnd(g, 128, 2.0f);
        auto gb = rnd(g, 128, 0.1f);
        int32_t id0[8], id1[8], idz[8];
        float w0[8], w1[8], wz[8];
        ink_router_select_ref(lg.data(), gb.data(), nullptr, 0, route_scale, id0, w0);
        // zero bias table == off, bit for bit, both modes
        std::vector<float> zero(128, 0.0f);
        ink_router_select_ref(lg.data(), gb.data(), zero.data(), 0, route_scale, idz, wz);
        CHECK(std::memcmp(id0, idz, sizeof id0) == 0 && std::memcmp(w0, wz, sizeof w0) == 0);
        ink_router_select_ref(lg.data(), gb.data(), zero.data(), 1, route_scale, idz, wz);
        CHECK(std::memcmp(id0, idz, sizeof id0) == 0 && std::memcmp(w0, wz, sizeof w0) == 0);
        // weights renormalise: sum = route_scale; ids distinct and in score order
        float s = 0;
        for (int k = 0; k < 8; ++k) s += w0[k];
        CHECK(std::fabs(s - route_scale) < 1e-4f);
        // double reference of the baseline selection
        {
            std::vector<std::pair<double, int>> sc2;
            for (int e = 0; e < 128; ++e) sc2.push_back({1.0 / (1.0 + std::exp(-(double) lg[e])) + gb[e], e});
            std::sort(sc2.begin(), sc2.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
            int agree = 0;
            for (int k = 0; k < 8; ++k) agree += sc2[k].second == id0[k];
            CHECK(agree >= 7);   // float vs double can swap two near-tied scores
        }
        // mask: the top expert is forbidden -> gone from the selection, the others keep their order
        std::vector<float> tb(128, 0.0f);
        tb[id0[0]] = -INFINITY;
        ink_router_select_ref(lg.data(), gb.data(), tb.data(), 0, route_scale, id1, w1);
        bool gone = true;
        for (int k = 0; k < 8; ++k) gone = gone && id1[k] != id0[0];
        CHECK(gone);
        for (int k = 0; k < 7; ++k) CHECK(id1[k] == id0[k + 1]);
        s = 0;
        for (int k = 0; k < 8; ++k) s += w1[k];
        CHECK(std::fabs(s - route_scale) < 1e-4f);
        // logit mode: a big bias on a non-selected expert puts it first, with a changed weight; select mode puts it first with its UNBIASED weight
        int out = -1;
        for (int e = 0; e < 128 && out < 0; ++e) { bool in = false; for (int k = 0; k < 8; ++k) in = in || id0[k] == e; if (!in) out = e; }
        std::fill(tb.begin(), tb.end(), 0.0f);
        tb[out] = 30.0f;
        const float gb_keep = gb[out];
        gb[out] = 1.0f;   // the model's own selection bias does not enter the weight; it only makes the 'first' check certain
        ink_router_select_ref(lg.data(), gb.data(), tb.data(), 0, route_scale, id1, w1);
        CHECK(id1[0] == out);
        const float p_unb = 1.0f / (1.0f + std::exp(-lg[out]));
        float psum_sel = 0;
        for (int k = 1; k < 8; ++k) psum_sel += 1.0f / (1.0f + std::exp(-lg[id1[k]]));
        // logit mode: p(out) ~ 1 (sigmoid(lg+30))
        CHECK(std::fabs(w1[0] - route_scale * 1.0f / (1.0f + psum_sel)) < 1e-3f);
        ink_router_select_ref(lg.data(), gb.data(), tb.data(), 1, route_scale, id1, w1);
        CHECK(id1[0] == out);
        CHECK(std::fabs(w1[0] - route_scale * p_unb / (p_unb + psum_sel)) < 1e-3f);
        gb[out] = gb_keep;
        // a small bias that changes nothing structural keeps the ids when the 8th/9th gap is large: bias 0 on all but a tiny one
        std::fill(tb.begin(), tb.end(), 0.0f);
        tb[(trial * 7) % 128] = 1e-7f;
        ink_router_select_ref(lg.data(), gb.data(), tb.data(), 0, route_scale, id1, w1);
        int same = 0;
        for (int k = 0; k < 8; ++k) same += id1[k] == id0[k];
        CHECK(same >= 7);
    }
    // ties: equal scores go to the lowest expert id
    {
        std::vector<float> lg(128, 0.0f), gb(128, 0.0f), tb(128, 0.0f);
        int32_t id[8]; float w[8];
        ink_router_select_ref(lg.data(), gb.data(), nullptr, 0, 1.0f, id, w);
        for (int k = 0; k < 8; ++k) CHECK(id[k] == k && std::fabs(w[k] - 0.125f) < 1e-6f);
        tb[0] = -INFINITY; tb[2] = -INFINITY;
        ink_router_select_ref(lg.data(), gb.data(), tb.data(), 0, 1.0f, id, w);
        const int want[8] = {1, 3, 4, 5, 6, 7, 8, 9};
        for (int k = 0; k < 8; ++k) CHECK(id[k] == want[k]);
        // a masked expert is excluded even when its gate_b would win
        gb[5] = 100.0f; tb[5] = -INFINITY;
        ink_router_select_ref(lg.data(), gb.data(), tb.data(), 1, 1.0f, id, w);
        for (int k = 0; k < 8; ++k) CHECK(id[k] != 5 && id[k] != 0 && id[k] != 2);
    }

    if (g_fail) { std::fprintf(stderr, "ink_router_test: %d failures\n", g_fail); return 1; }
    std::printf("ink_router_test: ok\n");
    return 0;
}
