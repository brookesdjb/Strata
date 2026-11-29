// engine/src/inkling2/ink_router.h - opt-in router bias / expert mask and the router dump for strata-inkling: host side, no CUDA.
//
//   --router-bias FILE[:SCALE]      additive bias on the router logits, per visit [48,128] or per physical layer [24,128]
//   --router-bias-mode logit|select (default logit)
//   --router-mask V:E[,V:E...]      forbid expert E (0..127) at visit V (0..47)
//   --dump-router OUT.npy           the router's decision for the last prompt token(s), see ROUTER.md
//
// Where it acts. The router of Inkling-2-Mini is (per token, per visit; 128 experts, top 8)
//     p_e   = sigmoid(logit_e)                   logit = gate_w . moe_in   (float, the "raw" logit the dump records)
//     score = p_e + gate_b_e                     gate_b is the model's selection bias (a trained constant)
//     top-8 = the 8 largest scores, ties to the lowest expert id
//     w_k   = p_k / (sum of the 8 selected p + 1e-20) * route_scale     (renormalised over the selected 8; gate_b is NOT in the weight)
// --router-bias adds b[visit][e] = SCALE * file[...] to the raw logit BEFORE the sigmoid:
//   mode logit  (default): logit' = logit + b. p, the score and the weight all use logit'. The weights renormalise over the new 8.
//   mode select          : only the score changes, score = sigmoid(logit) + gate_b + b, the weights are computed from the unbiased p
//                          (so b acts like a second gate_b, in sigmoid-probability units). The weights still renormalise over the selected 8.
// --router-mask removes an expert from the selection at that visit (bias -inf: the score is -1e30 and the expert is never picked).
// The mask is not scaled by SCALE. At least 8 experts must stay allowed at every visit. With SCALE 0 and no mask every add is +0.0f
// and the result is bit-identical to no flag (the plumbing is still exercised). The dumped logits are the raw ones (before the bias).
//
// The CPU reference (ink_router_select_ref) follows the kernel (cuda/ink_moe_cuda.cuh k_ink_router_select_topk8) operation by operation.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"

namespace strata::ink {

constexpr int kRtVisits = 48;     // = kInkVisits
constexpr int kRtLayers = 24;     // physical layers
constexpr int kRtExperts = 128;   // = kInkExperts
constexpr int kRtTopK = 8;        // = kInkTopK
constexpr float kRtMaskedScore = -1e30f;   // the score of a forbidden expert (the kernel's "used" value)

// ink_visit_phys (cuda/ink_cuda.cuh) without CUDA: prelude 0..5, core layers 6..17 three times (visits 6..41), coda layers 18..23 (visits 42..47)
inline int ink_router_visit_phys(int visit) {
    if (visit < 6) return visit;
    if (visit < 42) return 6 + (visit - 6) % 12;
    return 18 + (visit - 42);
}

struct InkRouterCfg {
    bool bias_on = false;                 // --router-bias given
    std::string file;
    float scale = 1.0f;
    int mode = 0;                         // 0 logit, 1 select
    std::vector<std::pair<int, int>> mask;   // (visit, expert)
    bool on() const { return bias_on || !mask.empty(); }
};

// The loaded table: bias[v * 128 + e] as the kernel adds it (scale already applied, -inf for a masked expert).
struct InkRouterTable {
    std::vector<float> bias;              // [48 * 128]
    int src_rows = 0;                     // 48 or 24 (0: no file)
    uint64_t digest = 0;
    int n_masked = 0;
};

// "FILE" or "FILE:SCALE" (the last ':' splits only when what follows is a whole number, like --project)
inline bool ink_router_parse_file_scale(const std::string& s, std::string& file, float& scale, std::string& err) {
    file = s;
    scale = 1.0f;
    const size_t c = s.rfind(':');
    if (c != std::string::npos && c + 1 < s.size()) {
        const std::string tail = s.substr(c + 1);
        char* end = nullptr;
        const double d = std::strtod(tail.c_str(), &end);
        if (end != nullptr && *end == '\0' && end != tail.c_str()) {
            if (!std::isfinite(d)) { err = "--router-bias: the scale must be a finite number"; return false; }
            file = s.substr(0, c);
            scale = (float) d;
        }
    }
    if (file.empty()) { err = "--router-bias needs a file"; return false; }
    return true;
}

inline bool ink_router_parse_mode(const std::string& s, int& mode, std::string& err) {
    if (s == "logit") { mode = 0; return true; }
    if (s == "select") { mode = 1; return true; }
    err = "--router-bias-mode must be logit or select (got '" + s + "')";
    return false;
}

// "V:E,V:E": visit 0..47, expert 0..127, no repeats
inline bool ink_router_parse_mask(const std::string& s, std::vector<std::pair<int, int>>& out, std::string& err) {
    out.clear();
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t comma = s.find(',', pos);
        if (comma == std::string::npos) comma = s.size();
        const std::string t = s.substr(pos, comma - pos);
        pos = comma + 1;
        const size_t colon = t.find(':');
        bool ok = colon != std::string::npos && colon > 0 && colon + 1 < t.size();
        long v = -1, e = -1;
        if (ok) {
            char *e1 = nullptr, *e2 = nullptr;
            const std::string a = t.substr(0, colon), b = t.substr(colon + 1);
            v = std::strtol(a.c_str(), &e1, 10);
            e = std::strtol(b.c_str(), &e2, 10);
            ok = *e1 == '\0' && *e2 == '\0' && v >= 0 && v < kRtVisits && e >= 0 && e < kRtExperts;
        }
        if (!ok) { err = "--router-mask wants VISIT:EXPERT pairs (visit 0..47, expert 0..127), comma separated (got '" + t + "')"; return false; }
        for (const auto& p : out) if (p.first == (int) v && p.second == (int) e) { err = "--router-mask: " + t + " appears twice"; return false; }
        out.emplace_back((int) v, (int) e);
    }
    return !out.empty();
}

inline void ink_router_fnv(uint64_t& h, const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
}

// A NumPy v1 file: little-endian float32, C order, shape [R,128] with R = 48 or 24. Errors name the file.
inline bool ink_router_read_npy(const std::string& path, std::vector<float>& vals, int& rows, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    std::vector<unsigned char> buf;
    unsigned char tmp[65536];
    size_t n;
    while ((n = std::fread(tmp, 1, sizeof tmp, f)) > 0) { buf.insert(buf.end(), tmp, tmp + n); if (buf.size() > (64u << 20)) break; }
    std::fclose(f);
    if (buf.size() < 10 || std::memcmp(buf.data(), "\x93NUMPY", 6) != 0) { err = path + ": not a NumPy .npy file"; return false; }
    if (buf[6] != 1) { err = path + ": only NumPy format version 1 is supported"; return false; }
    const size_t hl = (size_t) buf[8] | ((size_t) buf[9] << 8);
    if (buf.size() < 10 + hl) { err = path + ": truncated header"; return false; }
    const std::string hdr(reinterpret_cast<const char*>(buf.data() + 10), hl);
    if (hdr.find("'<f4'") == std::string::npos) { err = path + ": the dtype must be little-endian float32 ('<f4')"; return false; }
    if (hdr.find("'fortran_order': False") == std::string::npos) { err = path + ": must be C order (fortran_order False)"; return false; }
    const size_t sp = hdr.find("'shape':");
    long r = -1, c = -1;
    if (sp != std::string::npos) {
        const size_t lp = hdr.find('(', sp);
        if (lp != std::string::npos && std::sscanf(hdr.c_str() + lp, "(%ld, %ld)", &r, &c) != 2) { r = -1; c = -1; }
    }
    if (c != kRtExperts || (r != kRtVisits && r != kRtLayers)) {
        err = path + ": the shape must be [48,128] (per visit) or [24,128] (per physical layer)";
        return false;
    }
    const size_t need = (size_t) r * c * sizeof(float);
    if (buf.size() < 10 + hl + need) { err = path + ": truncated data"; return false; }
    if (buf.size() != 10 + hl + need) { err = path + ": more data than the shape says"; return false; }
    vals.resize((size_t) r * c);
    std::memcpy(vals.data(), buf.data() + 10 + hl, need);   // little-endian host assumed (x86-64, arm64)
    rows = (int) r;
    return true;
}

// A GGUF: one f32 tensor named "router_bias" with 6144 (48 x 128) or 3072 (24 x 128) elements, row-major, 128 contiguous per row.
inline bool ink_router_read_gguf(const std::string& path, std::vector<float>& vals, int& rows, std::string& err) {
    try {
        strata::GgufFile f(path);
        const uint64_t payload = f.file_size() >= f.data_start() ? f.file_size() - f.data_start() : 0;
        for (const strata::TensorInfo& t : f.tensors()) {
            if (t.name != "router_bias") continue;
            const uint64_t el = t.elements();
            if (t.type != 0 || (el != (uint64_t) kRtVisits * kRtExperts && el != (uint64_t) kRtLayers * kRtExperts)) {
                err = path + ": router_bias must be f32 with 6144 (48x128) or 3072 (24x128) values";
                return false;
            }
            const uint64_t need = el * sizeof(float);
            if (t.offset > payload || need > payload - t.offset) { err = path + ": router_bias is truncated"; return false; }
            vals.resize((size_t) el);
            std::memcpy(vals.data(), f.tensor_data(t), (size_t) need);
            rows = (int) (el / kRtExperts);
            return true;
        }
        err = path + ": no tensor named router_bias";
        return false;
    } catch (const std::exception& e) {
        err = path + ": " + e.what();
        return false;
    }
}

// Reads the file (when bias_on), applies the scale, expands [24,128] to [48,128], writes the masks (-inf), validates.
inline bool ink_router_load(const InkRouterCfg& cfg, InkRouterTable& out, std::string& err) {
    out = InkRouterTable();
    out.bias.assign((size_t) kRtVisits * kRtExperts, 0.0f);
    if (!std::isfinite(cfg.scale)) { err = "--router-bias: the scale must be finite"; return false; }
    if (cfg.bias_on) {
        std::vector<float> v;
        int rows = 0;
        const bool npy = cfg.file.size() > 4 && cfg.file.compare(cfg.file.size() - 4, 4, ".npy") == 0;
        if (!(npy ? ink_router_read_npy(cfg.file, v, rows, err) : ink_router_read_gguf(cfg.file, v, rows, err))) return false;
        for (size_t i = 0; i < v.size(); ++i)
            if (!std::isfinite(v[i])) { err = cfg.file + ": non-finite value at row " + std::to_string(i / kRtExperts) + ", expert " + std::to_string(i % kRtExperts); return false; }
        out.src_rows = rows;
        for (int vis = 0; vis < kRtVisits; ++vis) {
            const int r = rows == kRtVisits ? vis : ink_router_visit_phys(vis);
            for (int e = 0; e < kRtExperts; ++e) out.bias[(size_t) vis * kRtExperts + e] = cfg.scale * v[(size_t) r * kRtExperts + e];
        }
    }
    for (const auto& m : cfg.mask) {
        float& b = out.bias[(size_t) m.first * kRtExperts + m.second];
        if (std::isinf(b)) continue;
        b = -INFINITY;
        ++out.n_masked;
    }
    for (int vis = 0; vis < kRtVisits; ++vis) {
        int allowed = 0;
        for (int e = 0; e < kRtExperts; ++e) if (!std::isinf(out.bias[(size_t) vis * kRtExperts + e])) ++allowed;
        if (allowed < kRtTopK) { err = "--router-mask leaves " + std::to_string(allowed) + " experts at visit " + std::to_string(vis) + " (at least 8 are needed)"; return false; }
    }
    uint64_t h = 1469598103934665603ull;
    ink_router_fnv(h, out.bias.data(), out.bias.size() * sizeof(float));
    ink_router_fnv(h, &cfg.mode, sizeof cfg.mode);
    out.digest = h;
    return true;
}

// The INFO field router_bias= : off, or <file-base>:<scale>:<mode>[:mask=N]  (never a path with ':' or spaces)
inline std::string ink_router_info(const InkRouterCfg& c, const InkRouterTable& t) {
    if (!c.on()) return "off";
    std::string name = "none";
    if (c.bias_on) {
        size_t s = c.file.find_last_of("/\\");
        name = s == std::string::npos ? c.file : c.file.substr(s + 1);
        for (char& ch : name) if (ch == ':' || ch == ' ') ch = '_';
    }
    char b[64];
    std::snprintf(b, sizeof b, "%g", (double) (c.bias_on ? c.scale : 0.0f));
    std::string r = name + ":" + b + ":" + (c.mode ? "select" : "logit");
    if (t.n_masked) r += ":mask=" + std::to_string(t.n_masked);
    return r;
}

// CPU oracle of k_ink_router_select_topk8 with the bias. logits[128] raw; rbias[128] or nullptr (the kernel's table row for the visit; -inf = forbidden);
// mode 0 logit / 1 select. Fills ids[8], w[8]. Same operation order as the kernel (float sigmoid via expf, ties to the lowest id).
inline void ink_router_select_ref(const float* logits, const float* gate_b, const float* rbias, int mode, float route_scale, int32_t* ids, float* w) {
    float sc[kRtExperts], pr[kRtExperts];
    for (int e = 0; e < kRtExperts; ++e) {
        float l = logits[e];
        float bsel = 0.0f;
        bool forbid = false;
        if (rbias != nullptr) {
            if (std::isinf(rbias[e])) forbid = true;
            else if (mode == 0) l = l + rbias[e];
            else bsel = rbias[e];
        }
        const float p = 1.0f / (1.0f + std::exp(-l));
        pr[e] = p;
        sc[e] = forbid ? kRtMaskedScore : (p + gate_b[e]) + bsel;   // bsel is 0 unless mode select
    }
    float psum = 0.0f;
    int best[kRtTopK];
    for (int k = 0; k < kRtTopK; ++k) {
        float mv = -1e30f;
        int mi = 1000000;
        for (int e = 0; e < kRtExperts; ++e)
            if (sc[e] > mv || (sc[e] == mv && e < mi)) { mv = sc[e]; mi = e; }
        best[k] = mi;
        psum += pr[mi];
        sc[mi] = -1e30f;
    }
    const float inv = route_scale / (psum + 1e-20f);
    for (int k = 0; k < kRtTopK; ++k) { ids[k] = best[k]; w[k] = pr[best[k]] * inv; }
}

}  // namespace strata::ink
