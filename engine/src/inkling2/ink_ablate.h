// engine/src/inkling2/ink_ablate.h - opt-in residual projection ("ablate") for strata-inkling: host side, no CUDA.
//
//   --project FILE[:SCALE] --project-dir single:V|per-visit
//
// Every direction is normalised to unit length here. The residual row h (2304 floats, d_cur) is changed to
//   h <- h - SCALE * (h . v) * v
// after the embedding, after the attention write and after the MoE write of every one of the 48 virtual visits.
// SCALE is the strength (1 = remove the component, 0 = nothing, < 0 = add to it). This differs on purpose from the main engine's
// --cvec-mode project, where the norm of the file's vector is the strength.
//
// FILE is a llama.cpp control-vector GGUF: general.architecture = "controlvector", f32 tensors direction.<v> of 2304 elements,
// v = the 0-based virtual visit (0..47) whose post-MoE state the direction was measured from.
//   per-visit: visit v uses direction.v; a visit without one is not projected; the embedding uses direction.0 (when present).
//   single:V : direction.V is used at every visit and at the embedding.
//
// Extensions (abl/read, all opt-in):
//   --project-dir multi:A,B,C  the subspace spanned by direction.A, direction.B, direction.C (2..8 distinct visits of the file) is removed at every
//                              visit and at the embedding: the loader orthonormalises them (Gram-Schmidt in double, twice; nearly dependent directions are
//                              refused) and the projection is applied once per basis vector, one after the other (k kernel launches per site).
//   --project-at write|read|both (default write): "read" projects the sublayer inputs right before they are consumed (attention input Q, the
//                              K and V inputs, the MoE input) instead of the residual after the writes. Read directions come from --project-read FILE[:SCALE]
//                              (default: the --project file) with --project-read-dir (default: --project-dir). In a read file the tensor
//                              attn_in.<v> (attention Q input), kv_in.<v> (K and V inputs; falls back to attn_in.<v>) and moe_in.<v> override direction.<v>.
//
// The CPU reference (ink_ablate_ref_row) follows the order of the CUDA kernel (cuda/ink_ablate.cuh) operation by operation, so the
// kernel test can compare bit for bit.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"

namespace strata::ink {

constexpr int kAblHidden = 2304;   // = kInkHidden (cuda/ink_cuda.cuh)
constexpr int kAblVisits = 48;     // = kInkVisits
constexpr int kAblThreads = 256;   // kernel block size; kAblHidden / kAblThreads = 9 elements per thread

struct InkAblateCfg {
    bool on = false;
    bool per_visit = true;   // false: single
    int single = -1;         // the visit of --project-dir single:V
    float scale = 1.0f;
    std::string file;
    std::vector<int> multi;                  // non-empty: --project-dir multi:A,B,C (the subspace of those visits' directions)
    std::vector<std::string> prefixes = {"direction"};   // tensor name prefixes, first match per visit wins (read points: "attn_in", ..., "direction")
    bool allow_empty = false;                // a file without any tensor of these prefixes is not an error (the point is simply not projected)
};

constexpr int kAblMaxMulti = 8;

// The loaded, normalised directions. row[v] = the row of dir that visit v uses (-1: not projected); embed_row for the embedding.
struct InkAblateDirs {
    int rows = 0;                      // rows in dir
    int nsub = 1;                      // directions applied one after the other at a visit (multi: K orthonormal vectors; else 1); rows then = nsub
    std::vector<float> dir;            // [rows * kAblHidden], unit vectors
    int visit_row[kAblVisits];         // -1 = none
    int embed_row = -1;
    uint64_t digest = 0;               // FNV-1a over the used rows, the scale and the mode (0 = none)
    InkAblateDirs() { for (int& r : visit_row) r = -1; }
};

// "FILE" or "FILE:SCALE". The last ':' splits only when what follows is a whole number ("C:\x\v.gguf" has no scale; "C:\x\v.gguf:0.5" has).
inline bool ink_ablate_parse_file_scale(const std::string& s, std::string& file, float& scale, std::string& err) {
    file = s;
    scale = 1.0f;
    const size_t c = s.rfind(':');
    if (c != std::string::npos && c + 1 < s.size()) {
        const std::string tail = s.substr(c + 1);
        char* end = nullptr;
        const double d = std::strtod(tail.c_str(), &end);
        if (end != nullptr && *end == '\0' && end != tail.c_str()) {
            if (!std::isfinite(d)) { err = "--project: the scale must be a finite number"; return false; }
            file = s.substr(0, c);
            scale = (float) d;
        }
    }
    if (file.empty()) { err = "--project needs a file"; return false; }
    return true;
}

// "single:V" (V = 0..47) or "per-visit".
inline bool ink_ablate_parse_dir(const std::string& s, InkAblateCfg& c, std::string& err) {
    c.multi.clear();
    if (s == "per-visit") { c.per_visit = true; c.single = -1; return true; }
    if (s.rfind("single:", 0) == 0 && s.size() > 7) {
        char* end = nullptr;
        const long v = std::strtol(s.c_str() + 7, &end, 10);
        if (*end == '\0' && v >= 0 && v < kAblVisits) { c.per_visit = false; c.single = (int) v; return true; }
    }
    if (s.rfind("multi:", 0) == 0 && s.size() > 6) {
        std::vector<int> m;
        size_t pos = 6;
        bool ok = true;
        while (pos <= s.size()) {
            size_t comma = s.find(',', pos);
            if (comma == std::string::npos) comma = s.size();
            const std::string t = s.substr(pos, comma - pos);
            char* end = nullptr;
            const long v = t.empty() ? -1 : std::strtol(t.c_str(), &end, 10);
            if (t.empty() || *end != '\0' || v < 0 || v >= kAblVisits) { ok = false; break; }
            for (int x : m) if (x == (int) v) ok = false;   // a repeated visit
            if (!ok) break;
            m.push_back((int) v);
            pos = comma + 1;
        }
        if (ok && m.size() >= 2 && (int) m.size() <= kAblMaxMulti) { c.per_visit = false; c.single = -1; c.multi = m; return true; }
        err = "--project-dir multi:A,B,C needs 2.." + std::to_string(kAblMaxMulti) + " distinct visits, each in 0.." + std::to_string(kAblVisits - 1) + " (got '" + s + "')";
        return false;
    }
    err = "--project-dir must be per-visit, single:V or multi:A,B,C with visits in 0.." + std::to_string(kAblVisits - 1) + " (got '" + s + "')";
    return false;
}

// The INFO field: ablate=off or ablate=<single:V|per-visit>:<scale>
inline std::string ink_ablate_info(const InkAblateCfg& c) {
    if (!c.on) return "off";
    char b[64];
    std::snprintf(b, sizeof b, "%g", (double) c.scale);
    std::string mode = c.per_visit ? "per-visit" : "single:" + std::to_string(c.single);
    if (!c.multi.empty()) {
        mode = "multi:";
        for (size_t i = 0; i < c.multi.size(); ++i) mode += (i ? "," : "") + std::to_string(c.multi[i]);
    }
    return mode + ":" + b;
}

// Strict decimal index of "direction.<v>": digits only, no sign, no leading zeros beyond "0". -1 when it is not one.
inline int ink_ablate_tensor_index(const std::string& name, const std::string& prefix = "direction") {
    const std::string pre = prefix + ".";
    if (name.compare(0, pre.size(), pre) != 0) return -2;   // not a direction tensor
    const std::string t = name.substr(pre.size());
    if (t.empty() || t.size() > 6) return -1;
    for (char ch : t) if (ch < '0' || ch > '9') return -1;
    if (t.size() > 1 && t[0] == '0') return -1;
    return std::atoi(t.c_str());
}

inline void ink_ablate_fnv(uint64_t& h, const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
}

// Reads the GGUF, validates it and builds the unit directions. Errors name the file and the tensor.
inline bool ink_ablate_load(const InkAblateCfg& cfg, InkAblateDirs& out, std::string& err) {
    out = InkAblateDirs();
    if (!std::isfinite(cfg.scale)) { err = "--project: the scale must be finite"; return false; }
    if (cfg.prefixes.empty()) { err = "--project: internal error (no tensor prefix)"; return false; }
    try {
        strata::GgufFile f(cfg.file);
        const strata::MetaValue* arch = f.get("general.architecture");
        if (arch == nullptr || arch->s != "controlvector") {
            err = cfg.file + ": not a control vector GGUF (general.architecture is not 'controlvector')";
            return false;
        }
        const size_t np = cfg.prefixes.size();
        std::vector<std::vector<float>> raw(np, std::vector<float>((size_t) kAblVisits * kAblHidden, 0.0f));
        std::vector<std::array<bool, kAblVisits>> got(np);
        for (auto& g : got) g.fill(false);
        const uint64_t payload = f.file_size() >= f.data_start() ? f.file_size() - f.data_start() : 0;
        for (const strata::TensorInfo& t : f.tensors()) {
            for (size_t pi = 0; pi < np; ++pi) {
                const int v = ink_ablate_tensor_index(t.name, cfg.prefixes[pi]);
                if (v == -2) continue;   // not a tensor of this prefix (ignored, as llama.cpp does)
                if (v < 0 || v >= kAblVisits) {
                    err = cfg.file + ": " + t.name + ": the visit index must be 0.." + std::to_string(kAblVisits - 1);
                    return false;
                }
                if (t.type != 0 || t.elements() != (uint64_t) kAblHidden) {
                    err = cfg.file + ": " + t.name + " must be " + std::to_string(kAblHidden) + " f32 values";
                    return false;
                }
                const uint64_t need = (uint64_t) kAblHidden * sizeof(float);
                if (t.offset > payload || need > payload - t.offset) { err = cfg.file + ": " + t.name + " is truncated"; return false; }
                std::memcpy(raw[pi].data() + (size_t) v * kAblHidden, f.tensor_data(t), (size_t) need);
                got[pi][v] = true;
                break;
            }
        }
        // validate and normalise every direction that is present (a bad one is an error even where it would not be used)
        for (size_t pi = 0; pi < np; ++pi) {
            for (int v = 0; v < kAblVisits; ++v) {
                if (!got[pi][v]) continue;
                float* d = raw[pi].data() + (size_t) v * kAblHidden;
                const std::string tn = cfg.prefixes[pi] + "." + std::to_string(v);
                double n2 = 0.0;
                for (int j = 0; j < kAblHidden; ++j) {
                    if (!std::isfinite(d[j])) { err = cfg.file + ": " + tn + " has a non-finite value"; return false; }
                    n2 += (double) d[j] * d[j];
                }
                const double nrm = std::sqrt(n2);
                if (!(nrm > 0.0) || !std::isfinite(nrm)) { err = cfg.file + ": " + tn + " is zero"; return false; }
                for (int j = 0; j < kAblHidden; ++j) d[j] = (float) (d[j] / nrm);
            }
        }
        // the direction of visit v = the first prefix that has it
        std::vector<float> all((size_t) kAblVisits * kAblHidden, 0.0f);
        bool have[kAblVisits] = {};
        for (int v = 0; v < kAblVisits; ++v)
            for (size_t pi = 0; pi < np; ++pi)
                if (got[pi][v]) {
                    std::memcpy(all.data() + (size_t) v * kAblHidden, raw[pi].data() + (size_t) v * kAblHidden, kAblHidden * sizeof(float));
                    have[v] = true;
                    break;
                }
        const std::string nm0 = cfg.prefixes[0] == "direction" ? "direction" : cfg.prefixes[0];
        if (!cfg.multi.empty()) {
            // multi:A,B,C: the orthonormal basis of the span, Gram-Schmidt in double with one re-orthogonalisation pass
            const int K = (int) cfg.multi.size();
            std::vector<double> u((size_t) K * kAblHidden);
            for (int i = 0; i < K; ++i) {
                const int v = cfg.multi[i];
                if (v < 0 || v >= kAblVisits || !have[v]) {
                    err = cfg.file + ": --project-dir multi: the file has no " + nm0 + "." + std::to_string(v);
                    return false;
                }
                double* ui = u.data() + (size_t) i * kAblHidden;
                for (int j = 0; j < kAblHidden; ++j) ui[j] = all[(size_t) v * kAblHidden + j];
                for (int pass = 0; pass < 2; ++pass)
                    for (int k = 0; k < i; ++k) {
                        const double* uk = u.data() + (size_t) k * kAblHidden;
                        double dt = 0.0;
                        for (int j = 0; j < kAblHidden; ++j) dt += ui[j] * uk[j];
                        for (int j = 0; j < kAblHidden; ++j) ui[j] -= dt * uk[j];
                    }
                double n2 = 0.0;
                for (int j = 0; j < kAblHidden; ++j) n2 += ui[j] * ui[j];
                const double nrm = std::sqrt(n2);   // the inputs are unit vectors, so this is the sine of the angle to the span so far
                if (!(nrm > 1e-3)) {
                    err = cfg.file + ": --project-dir multi: " + nm0 + "." + std::to_string(v) + " is (nearly) in the span of the directions before it";
                    return false;
                }
                for (int j = 0; j < kAblHidden; ++j) ui[j] /= nrm;
            }
            out.rows = K;
            out.nsub = K;
            out.dir.resize((size_t) K * kAblHidden);
            for (size_t j = 0; j < out.dir.size(); ++j) out.dir[j] = (float) u[j];
            for (int v = 0; v < kAblVisits; ++v) out.visit_row[v] = 0;
            out.embed_row = 0;
        } else if (cfg.per_visit) {
            int n = 0;
            for (int v = 0; v < kAblVisits; ++v) if (have[v]) ++n;
            if (n == 0 && !cfg.allow_empty) { err = cfg.file + ": no " + nm0 + ".<v> tensors"; return false; }
            out.rows = kAblVisits;
            out.dir = std::move(all);
            for (int v = 0; v < kAblVisits; ++v) out.visit_row[v] = have[v] ? v : -1;
            out.embed_row = have[0] ? 0 : -1;
        } else {
            if (cfg.single < 0 || cfg.single >= kAblVisits || !have[cfg.single]) {
                if (cfg.allow_empty && cfg.single >= 0 && cfg.single < kAblVisits) {
                    out.rows = 1;
                    out.dir.assign(kAblHidden, 0.0f);   // no direction at this point: nothing is projected (visit_row / embed_row stay -1)
                } else {
                    err = cfg.file + ": --project-dir single:" + std::to_string(cfg.single) + ": the file has no " + nm0 + "." + std::to_string(cfg.single);
                    return false;
                }
            } else {
                out.rows = 1;
                out.dir.assign(all.begin() + (size_t) cfg.single * kAblHidden, all.begin() + (size_t) (cfg.single + 1) * kAblHidden);
                for (int v = 0; v < kAblVisits; ++v) out.visit_row[v] = 0;
                out.embed_row = 0;
            }
        }
    } catch (const std::exception& e) {
        err = cfg.file + ": " + e.what();
        return false;
    }
    uint64_t h = 1469598103934665603ull;
    const int32_t mode = cfg.per_visit ? -1 : cfg.single;
    ink_ablate_fnv(h, &mode, sizeof mode);
    ink_ablate_fnv(h, &cfg.scale, sizeof cfg.scale);
    ink_ablate_fnv(h, out.visit_row, sizeof out.visit_row);
    ink_ablate_fnv(h, out.dir.data(), out.dir.size() * sizeof(float));
    if (!cfg.multi.empty()) ink_ablate_fnv(h, cfg.multi.data(), cfg.multi.size() * sizeof(int));
    out.digest = h ? h : 1;
    return true;
}

// ---- CPU reference of the kernel (cuda/ink_ablate.cuh: k_ink_ablate), same operation order -------------------------------------------
// One row, 256 "threads": thread t takes the elements t + 256 k (k = 0..8) in that order with fmaf, a warp reduces by xor-butterfly
// (offsets 16, 8, 4, 2, 1), the 8 warp sums are reduced the same way by warp 0 (lanes 8..31 add 0), then h[j] = fmaf(-(scale * dot), v[j], h[j]).
inline float ink_ablate_ref_dot(const float* h, const float* v) {
    float th[kAblThreads];
    for (int t = 0; t < kAblThreads; ++t) {
        float a = 0.0f;
        for (int k = 0; k < kAblHidden / kAblThreads; ++k) { const int j = t + k * kAblThreads; a = std::fmaf(h[j], v[j], a); }
        th[t] = a;
    }
    float warp[kAblThreads / 32];
    for (int w = 0; w < kAblThreads / 32; ++w) {
        float x[32];
        for (int l = 0; l < 32; ++l) x[l] = th[w * 32 + l];
        for (int o = 16; o > 0; o >>= 1) {
            float y[32];
            for (int l = 0; l < 32; ++l) y[l] = x[l] + x[l ^ o];
            for (int l = 0; l < 32; ++l) x[l] = y[l];
        }
        warp[w] = x[0];
    }
    float x[32];
    for (int l = 0; l < 32; ++l) x[l] = l < kAblThreads / 32 ? warp[l] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) {
        float y[32];
        for (int l = 0; l < 32; ++l) y[l] = x[l] + x[l ^ o];
        for (int l = 0; l < 32; ++l) x[l] = y[l];
    }
    return x[0];
}

inline void ink_ablate_ref_row(float* h, const float* v, float scale) {
    if (scale == 0.0f) return;   // as the kernel: nothing is touched
    const float dot = ink_ablate_ref_dot(h, v) * scale;
    for (int j = 0; j < kAblHidden; ++j) h[j] = std::fmaf(-dot, v[j], h[j]);
}

// The subspace projection: the K orthonormal rows of u (K x kAblHidden) applied one after the other (what the kernel launches do at one site).
inline void ink_ablate_ref_multi_row(float* h, const float* u, int K, float scale) {
    for (int k = 0; k < K; ++k) ink_ablate_ref_row(h, u + (size_t) k * kAblHidden, scale);
}

inline void ink_ablate_ref(float* h, int M, const float* v, float scale) {
    for (int r = 0; r < M; ++r) ink_ablate_ref_row(h + (size_t) r * kAblHidden, v, scale);
}

}  // namespace strata::ink
