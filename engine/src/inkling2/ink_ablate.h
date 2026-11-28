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
// The CPU reference (ink_ablate_ref_row) follows the order of the CUDA kernel (cuda/ink_ablate.cuh) operation by operation, so the
// kernel test can compare bit for bit.
#pragma once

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
};

// The loaded, normalised directions. row[v] = the row of dir that visit v uses (-1: not projected); embed_row for the embedding.
struct InkAblateDirs {
    int rows = 0;                      // rows in dir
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
    if (s == "per-visit") { c.per_visit = true; c.single = -1; return true; }
    if (s.rfind("single:", 0) == 0 && s.size() > 7) {
        char* end = nullptr;
        const long v = std::strtol(s.c_str() + 7, &end, 10);
        if (*end == '\0' && v >= 0 && v < kAblVisits) { c.per_visit = false; c.single = (int) v; return true; }
    }
    err = "--project-dir must be per-visit or single:V with V in 0.." + std::to_string(kAblVisits - 1) + " (got '" + s + "')";
    return false;
}

// The INFO field: ablate=off or ablate=<single:V|per-visit>:<scale>
inline std::string ink_ablate_info(const InkAblateCfg& c) {
    if (!c.on) return "off";
    char b[64];
    std::snprintf(b, sizeof b, "%g", (double) c.scale);
    return std::string(c.per_visit ? "per-visit" : "single:" + std::to_string(c.single)) + ":" + b;
}

// Strict decimal index of "direction.<v>": digits only, no sign, no leading zeros beyond "0". -1 when it is not one.
inline int ink_ablate_tensor_index(const std::string& name) {
    static const char kPre[] = "direction.";
    if (name.compare(0, sizeof(kPre) - 1, kPre) != 0) return -2;   // not a direction tensor
    const std::string t = name.substr(sizeof(kPre) - 1);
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
    try {
        strata::GgufFile f(cfg.file);
        const strata::MetaValue* arch = f.get("general.architecture");
        if (arch == nullptr || arch->s != "controlvector") {
            err = cfg.file + ": not a control vector GGUF (general.architecture is not 'controlvector')";
            return false;
        }
        std::vector<float> all((size_t) kAblVisits * kAblHidden, 0.0f);
        bool have[kAblVisits] = {};
        const uint64_t payload = f.file_size() >= f.data_start() ? f.file_size() - f.data_start() : 0;
        for (const strata::TensorInfo& t : f.tensors()) {
            const int v = ink_ablate_tensor_index(t.name);
            if (v == -2) continue;   // not a direction (ignored, as llama.cpp does)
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
            std::memcpy(all.data() + (size_t) v * kAblHidden, f.tensor_data(t), (size_t) need);
            have[v] = true;
        }
        // validate and normalise every direction that is present (a bad one is an error even where it would not be used)
        for (int v = 0; v < kAblVisits; ++v) {
            if (!have[v]) continue;
            float* d = all.data() + (size_t) v * kAblHidden;
            double n2 = 0.0;
            for (int j = 0; j < kAblHidden; ++j) {
                if (!std::isfinite(d[j])) { err = cfg.file + ": direction." + std::to_string(v) + " has a non-finite value"; return false; }
                n2 += (double) d[j] * d[j];
            }
            const double nrm = std::sqrt(n2);
            if (!(nrm > 0.0) || !std::isfinite(nrm)) { err = cfg.file + ": direction." + std::to_string(v) + " is zero"; return false; }
            for (int j = 0; j < kAblHidden; ++j) d[j] = (float) (d[j] / nrm);
        }
        if (cfg.per_visit) {
            int n = 0;
            for (int v = 0; v < kAblVisits; ++v) if (have[v]) ++n;
            if (n == 0) { err = cfg.file + ": no direction.<v> tensors"; return false; }
            out.rows = kAblVisits;
            out.dir = std::move(all);
            for (int v = 0; v < kAblVisits; ++v) out.visit_row[v] = have[v] ? v : -1;
            out.embed_row = have[0] ? 0 : -1;
        } else {
            if (cfg.single < 0 || cfg.single >= kAblVisits || !have[cfg.single]) {
                err = cfg.file + ": --project-dir single:" + std::to_string(cfg.single) + ": the file has no direction." + std::to_string(cfg.single);
                return false;
            }
            out.rows = 1;
            out.dir.assign(all.begin() + (size_t) cfg.single * kAblHidden, all.begin() + (size_t) (cfg.single + 1) * kAblHidden);
            for (int v = 0; v < kAblVisits; ++v) out.visit_row[v] = 0;
            out.embed_row = 0;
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

inline void ink_ablate_ref(float* h, int M, const float* v, float scale) {
    for (int r = 0; r < M; ++r) ink_ablate_ref_row(h + (size_t) r * kAblHidden, v, scale);
}

}  // namespace strata::ink
