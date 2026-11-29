// engine/src/inkling2/ink_steer.h - opt-in activation addition ("steer") for strata-inkling: host side, no CUDA.
//
//   --steer FILE[:ALPHA] --steer-at read|write --steer-dir single:V|per-visit [--steer-points attn_in,kv_in,moe_in] [--steer-norm rel|abs]
//
// Per token row x (2304 floats):
//   rel (default):  x <- x + ALPHA * |x| * v      (v unit; ALPHA is about the shift of cos(x, v); for ALPHA = -0.16 the cosine moves by about -0.16)
//   abs:            x <- x + ALPHA * v
// at = read (default): on the sublayer inputs right before they are consumed (attention Q input = attn_in, K and V inputs = kv_in, MoE input = moe_in);
//   the points are chosen with --steer-points (default all three). The tensors attn_in.<v> / kv_in.<v> / moe_in.<v> of FILE override direction.<v> per point,
//   exactly as for --project-read (kv_in falls back to attn_in). A point without a direction is not steered.
// at = write: on the residual d_cur after the embedding and after every attention and MoE write (the sites of --project); tensors direction.<v>.
// Order with --project: the projection first, then the addition (a read point or write site is first projected, then steered).
// ALPHA 0 touches nothing (byte-identical to off). multi:A,B,C is not accepted. The CPU reference follows the CUDA kernel (cuda/ink_steer.cuh) operation by operation.
#pragma once

#include <cmath>
#include <string>

#include "ink_ablate.h"

namespace strata::ink {

constexpr int kSteerAttn = 1, kSteerKv = 2, kSteerMoe = 4;

struct InkSteerCfg {
    bool on = false;
    bool at_read = true;
    bool rel = true;
    float alpha = 0.0f;
    int points = kSteerAttn | kSteerKv | kSteerMoe;   // read only
    std::string file;
    InkAblateCfg dir;   // single / per-visit
};

inline std::string ink_steer_fix(std::string e) {   // the shared loader names --project / --project-dir: say --steer
    for (const char* a : {"--project-dir", "--project-read", "--project-at", "--project"}) {
        const std::string from(a);
        size_t p;
        while ((p = e.find(from)) != std::string::npos) e.replace(p, from.size(), from == "--project-dir" ? "--steer-dir" : "--steer");
    }
    return e;
}

// "FILE" or "FILE:ALPHA" (same rule as ink_ablate_parse_file_scale: the last ':' splits only when a whole number follows). ALPHA default 0 is useless, so it is required.
inline bool ink_steer_parse(const std::string& file_alpha, const std::string& at, const std::string& dir, const std::string& points,
                            const std::string& norm, InkSteerCfg& c, std::string& err) {
    c = InkSteerCfg();
    if (file_alpha.empty()) { err = "--steer needs FILE:ALPHA"; return false; }
    {
        std::string f; float a = 0.0f; std::string e;
        const size_t colon = file_alpha.rfind(':');
        bool has_alpha = false;
        if (colon != std::string::npos && colon + 1 < file_alpha.size()) {
            char* end = nullptr;
            std::strtod(file_alpha.c_str() + colon + 1, &end);
            has_alpha = (end != nullptr && *end == '\0' && end != file_alpha.c_str() + colon + 1);
        }
        if (!has_alpha) { err = "--steer needs FILE:ALPHA (ALPHA is a signed number, e.g. -0.16)"; return false; }
        if (!ink_ablate_parse_file_scale(file_alpha, f, a, e)) { err = ink_steer_fix(e); return false; }
        c.file = f; c.alpha = a;
    }
    if (!(at.empty() || at == "read" || at == "write")) { err = "--steer-at must be read or write (got '" + at + "')"; return false; }
    c.at_read = at != "write";
    if (!(norm.empty() || norm == "rel" || norm == "abs")) { err = "--steer-norm must be rel or abs (got '" + norm + "')"; return false; }
    c.rel = norm != "abs";
    if (dir.empty()) { err = "--steer needs --steer-dir single:V|per-visit"; return false; }
    if (dir.rfind("multi:", 0) == 0) { err = "--steer-dir: multi is not supported (single:V or per-visit)"; return false; }
    std::string e;
    if (!ink_ablate_parse_dir(dir, c.dir, e)) { err = "--steer-dir must be per-visit or single:V with V in 0.." + std::to_string(kAblVisits - 1) + " (got '" + dir + "')"; return false; }
    if (!points.empty()) {
        if (!c.at_read) { err = "--steer-points only applies to --steer-at read"; return false; }
        int m = 0;
        size_t pos = 0;
        while (pos <= points.size()) {
            size_t comma = points.find(',', pos);
            if (comma == std::string::npos) comma = points.size();
            const std::string t = points.substr(pos, comma - pos);
            const int b = t == "attn_in" ? kSteerAttn : t == "kv_in" ? kSteerKv : t == "moe_in" ? kSteerMoe : 0;
            if (!b) { err = "--steer-points: unknown point '" + t + "' (attn_in, kv_in, moe_in)"; return false; }
            if (m & b) { err = "--steer-points: '" + t + "' twice"; return false; }
            m |= b;
            pos = comma + 1;
        }
        c.points = m;
    }
    c.on = true;
    return true;
}

// INFO field steer=: off, or read:<dir>:<alpha>:<rel|abs>:<points> / write:<dir>:<alpha>:<rel|abs>
inline std::string ink_steer_info(const InkSteerCfg& c) {
    if (!c.on) return "off";
    char b[64];
    std::snprintf(b, sizeof b, "%g", (double) c.alpha);
    std::string s = std::string(c.at_read ? "read:" : "write:") + (c.dir.per_visit ? "per-visit" : "single-" + std::to_string(c.dir.single)) + ":" + b + ":" + (c.rel ? "rel" : "abs");
    if (c.at_read) {
        s += ":";
        const char* sep = "";
        if (c.points & kSteerAttn) { s += sep; s += "attn_in"; sep = "+"; }
        if (c.points & kSteerKv) { s += sep; s += "kv_in"; sep = "+"; }
        if (c.points & kSteerMoe) { s += sep; s += "moe_in"; }
    }
    return s;
}

// CPU reference of k_ink_steer: alpha == 0 touches nothing; rel: nrm = sqrtf(dot(x, x)) in the kernel's reduction order, a = alpha * nrm; x[j] = fmaf(a, v[j], x[j]).
inline void ink_steer_ref_row(float* x, const float* v, float alpha, bool rel) {
    if (alpha == 0.0f) return;
    const float a = rel ? alpha * std::sqrt(ink_ablate_ref_dot(x, x)) : alpha;
    for (int j = 0; j < kAblHidden; ++j) x[j] = std::fmaf(a, v[j], x[j]);
}

}  // namespace strata::ink
