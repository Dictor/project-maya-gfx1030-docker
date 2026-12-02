// src/hy4/hy4_pipe_plan.hpp - 2-GPU prompt pipeline planner and balanced split for maya-hy4 (no GPU).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace hy4 {

/// 2-GPU prompt pipeline stage plan: true when n_gpu == 2, layer_gpu[0..split-1] == 0,
/// and layer_gpu[split..nL-1] == 1 (two contiguous stages).
struct PipePlan {
    bool ok = false;
    int split = 0;   // first layer index on GPU 1
};
inline PipePlan pipe_plan(const std::vector<int>& layer_gpu, int n_gpu) {
    PipePlan p;
    if (n_gpu != 2 || layer_gpu.size() < 2 || layer_gpu[0] != 0) return p;
    int split = 0;
    while (split < (int) layer_gpu.size() && layer_gpu[(size_t) split] == 0) ++split;
    if (split <= 0 || split >= (int) layer_gpu.size()) return p;
    for (size_t il = (size_t) split; il < layer_gpu.size(); ++il)
        if (layer_gpu[il] != 1) return p;
    p.ok = true;
    p.split = split;
    return p;
}

/// 3-GPU prompt pipeline stage plan: true when n_gpu == 3 and layers partition contiguously into
/// GPU 0 [0, s0), GPU 1 [s0, s1), GPU 2 [s1, nL).
struct PipePlan3 {
    bool ok = false;
    int s0 = 0;   // first layer index on GPU 1
    int s1 = 0;   // first layer index on GPU 2
};
inline PipePlan3 pipe_plan3(const std::vector<int>& layer_gpu, int n_gpu) {
    PipePlan3 p;
    if (n_gpu != 3 || layer_gpu.size() < 3 || layer_gpu[0] != 0) return p;
    int s0 = 0;
    while (s0 < (int) layer_gpu.size() && layer_gpu[(size_t) s0] == 0) ++s0;
    if (s0 <= 0 || s0 >= (int) layer_gpu.size() || layer_gpu[(size_t) s0] != 1) return p;
    int s1 = s0;
    while (s1 < (int) layer_gpu.size() && layer_gpu[(size_t) s1] == 1) ++s1;
    if (s1 <= s0 || s1 >= (int) layer_gpu.size() || layer_gpu[(size_t) s1] != 2) return p;
    for (size_t il = (size_t) s1; il < layer_gpu.size(); ++il)
        if (layer_gpu[il] != 2) return p;
    p.ok = true;
    p.s0 = s0;
    p.s1 = s1;
    return p;
}

struct PipeChunk {
    int off = 0;
    int len = 0;
};
/// Matches Model::forward's exact chunking: head chunks of Tc tokens, last chunk of min(n, Tc) tokens.
inline std::vector<PipeChunk> pipe_chunks(int n, int Tc) {
    std::vector<PipeChunk> out;
    if (n <= 0 || Tc <= 0) return out;
    const int last = std::min(n, Tc), head = n - last;
    int done = 0;
    while (done < n) {
        const int T = done < head ? std::min(Tc, head - done) : last;
        out.push_back({done, T});
        done += T;
    }
    return out;
}

/// 2-GPU balanced layer split for pipelined prompt prefill: chooses split s in [1, n_layer) with per-GPU resident
/// expert counts n0 / n1 maximizing pipeline balance (min max(cost0, cost1)) while preserving >= 98% of total VRAM experts.
struct BalancedSplit {
    bool ok = false;
    int split = 0;
    int n0 = 0;
    int n1 = 0;
};
inline BalancedSplit balanced_pipe_split(const std::vector<double>& dense_b, const std::vector<double>& exp_b,
                                         const std::vector<double>& cost, const std::vector<bool>& is_dense,
                                         int n_expert, double free0, double free1, double cap, double head_cost0,
                                         double head_cost1, int greedy_split, int64_t greedy_res,
                                         double stream_w = 1.2) {
    BalancedSplit best;
    const int nL = (int) dense_b.size();
    if (nL < 2 || n_expert <= 0 || greedy_split <= 0 || greedy_split >= nL) return best;
    const int max_n = std::min(n_expert, (int) std::floor(std::max(0.0, std::min(1.0, cap)) * n_expert));
    auto fit_side = [&](int a, int b, double free_b, int& out_n, int64_t& out_res, int& out_moe) -> bool {
        double dsum = 0.0, esum = 0.0;
        int n_moe = 0;
        for (int i = a; i < b; ++i) {
            dsum += dense_b[(size_t) i];
            if (!is_dense[(size_t) i]) {
                esum += exp_b[(size_t) i];
                ++n_moe;
            }
        }
        out_moe = n_moe;
        if (dsum > free_b) return false;
        if (n_moe == 0 || esum <= 0.0) {
            out_n = 0;
            out_res = 0;
            return true;
        }
        const int n = std::min(max_n, (int) std::floor((free_b - dsum) / esum));
        if (n < 0) return false;
        out_n = n;
        out_res = (int64_t) n_moe * n;
        return true;
    };
    auto side_cost = [&](int a, int b, double hc, int n_res) {
        double c = hc;
        const double sf =
            (stream_w > 0.0 && n_expert > 0) ? stream_w * ((double) std::max(0, n_expert - n_res) / (double) n_expert)
                                             : 0.0;
        for (int i = a; i < b; ++i) {
            c += cost[(size_t) i];
            if (!is_dense[(size_t) i]) c += sf;
        }
        return c;
    };
    int total_moe = 0;
    for (int i = 0; i < nL; ++i)
        if (!is_dense[(size_t) i]) ++total_moe;
    const double greedy_n = total_moe > 0 ? (double) greedy_res / (double) total_moe : 0.0;
    const int min_side_n = greedy_n > 0.0 ? (int) std::floor(0.85 * greedy_n) : 0;
    int gn0 = 0, gn1 = 0, gm0 = 0, gm1 = 0;
    int64_t gr0 = 0, gr1 = 0;
    const int def_gn = (int) std::round(greedy_n);
    if (!fit_side(0, greedy_split, free0, gn0, gr0, gm0)) gn0 = def_gn;
    if (!fit_side(greedy_split, nL, free1, gn1, gr1, gm1)) gn1 = def_gn;
    const double greedy_max = std::max(side_cost(0, greedy_split, head_cost0, gn0),
                                       side_cost(greedy_split, nL, head_cost1, gn1));
    double best_max = greedy_max;
    int64_t best_res = greedy_res;
    const int64_t min_res = (int64_t) std::floor(0.98 * (double) greedy_res);
    for (int s = 1; s < nL; ++s) {
        int n0 = 0, n1 = 0, m0 = 0, m1 = 0;
        int64_t r0 = 0, r1 = 0;
        if (!fit_side(0, s, free0, n0, r0, m0) || !fit_side(s, nL, free1, n1, r1, m1)) continue;
        if (greedy_n > 0.0 && ((m0 > 0 && n0 < min_side_n) || (m1 > 0 && n1 < min_side_n))) continue;
        const int64_t tot_res = r0 + r1;
        if (tot_res < min_res) continue;
        const double mx = std::max(side_cost(0, s, head_cost0, n0), side_cost(s, nL, head_cost1, n1));
        if (mx < best_max - 1e-6 || (std::fabs(mx - best_max) <= 1e-6 && tot_res > best_res)) {
            best.ok = true;
            best.split = s;
            best.n0 = n0;
            best.n1 = n1;
            best_max = mx;
            best_res = tot_res;
        }
    }
    return best;
}

/// 3-GPU balanced layer split for pipelined prompt prefill + decode when head_gpu == 0 (e.g. smaller/x4 head GPU + two
/// larger x16 trunk GPUs): Stage 0 = GPU 0 [0, s0) + GPU 1 [s0, s1) + Head on GPU 0, Stage 1 = GPU 2 [s1, n_layer).
/// Evaluates keeping GPU 0's MoE layers at 100% VRAM residency (n0 = max_n, reclaiming stage_bytes0 when max_n == n_expert
/// since GPU 0 then holds zero partial layers and never streams over a slower PCIe slot) as well as partial n0,
/// while filling GPU 1 and GPU 2 to their own per-GPU capacities n1 and n2 and preserving >= 98% of greedy VRAM experts.
struct BalancedSplit3 {
    bool ok = false;
    int s0 = 0;   // first layer index on GPU 1
    int s1 = 0;   // first layer index on GPU 2
    int n0 = 0;
    int n1 = 0;
    int n2 = 0;
};
inline BalancedSplit3 balanced_3gpu_pipe_split(const std::vector<double>& dense_b, const std::vector<double>& exp_b,
                                               const std::vector<double>& cost, const std::vector<bool>& is_dense,
                                               int n_expert, double free0, double free1, double free2,
                                               double stage_bytes0, double cap, double head_cost0,
                                               int greedy_s0, int greedy_s1, int64_t greedy_res,
                                               double stream_w = 1.2, double head_stream_mul = 1.0,
                                               bool three_stage = false, double stage0_speed = 1.0) {
    BalancedSplit3 best;
    const int nL = (int) dense_b.size();
    if (nL < 3 || n_expert <= 0 || greedy_s0 <= 0 || greedy_s1 <= greedy_s0 || greedy_s1 >= nL) return best;
    const int max_n = std::min(n_expert, (int) std::floor(std::max(0.0, std::min(1.0, cap)) * n_expert));
    const double s0_div = std::max(0.25, stage0_speed);
    auto fit_side = [&](int a, int b, double fb, int& out_n, int64_t& out_res, int& out_moe) -> bool {
        double dsum = 0.0, esum = 0.0;
        int n_moe = 0;
        for (int i = a; i < b; ++i) {
            dsum += dense_b[(size_t) i];
            if (!is_dense[(size_t) i]) {
                esum += exp_b[(size_t) i];
                ++n_moe;
            }
        }
        out_moe = n_moe;
        if (dsum > fb) return false;
        if (n_moe == 0 || esum <= 0.0) {
            out_n = 0;
            out_res = 0;
            return true;
        }
        const int n = std::min(max_n, (int) std::floor((fb - dsum) / esum));
        if (n < 0) return false;
        out_n = n;
        out_res = (int64_t) n_moe * n;
        return true;
    };
    auto fit_full = [&](int a, int b, double fb, int& out_n, int64_t& out_res, int& out_moe) -> bool {
        double need = 0.0;
        int n_moe = 0;
        for (int i = a; i < b; ++i) {
            need += dense_b[(size_t) i];
            if (!is_dense[(size_t) i]) {
                need += (double) max_n * exp_b[(size_t) i];
                ++n_moe;
            }
        }
        out_moe = n_moe;
        if (need > fb) return false;
        out_n = n_moe > 0 ? max_n : 0;
        out_res = (int64_t) n_moe * max_n;
        return true;
    };
    auto span_cost = [&](int a, int b, double hc, int n_res, double smul, double comp_div = 1.0) {
        double comp = hc;
        const double sf = (stream_w > 0.0 && n_expert > 0)
                              ? (stream_w * smul * ((double) std::max(0, n_expert - n_res) / (double) n_expert))
                              : 0.0;
        double strm = 0.0;
        for (int i = a; i < b; ++i) {
            comp += cost[(size_t) i];
            if (!is_dense[(size_t) i]) strm += sf;
        }
        return comp / std::max(0.25, comp_div) + strm;
    };
    int total_moe = 0;
    for (int i = 0; i < nL; ++i)
        if (!is_dense[(size_t) i]) ++total_moe;
    const double greedy_n = total_moe > 0 ? (double) greedy_res / (double) total_moe : 0.0;
    const int def_gn = (int) std::floor(greedy_n);
    const int min_side_n = greedy_n > 0.0 ? (int) std::floor(0.85 * greedy_n) : 0;
    auto eval_obj = [&](double g0_c, double g1_c, double g2_c, int m0_cur, int n0_cur) {
        if (three_stage) {
            const double mx = std::max(g0_c, std::max(g1_c, g2_c));
            // Slow-PCIe head GPU0 (head_stream_mul > 1.5): partial layers force x4 PStream + P2P hx contention & decode syncs.
            const double x4_pen = (head_stream_mul > 1.5 && n0_cur < max_n && m0_cur > 0)
                                      ? (double) m0_cur * ((double) (max_n - n0_cur) / (double) std::max(1, n_expert)) *
                                            head_stream_mul
                                      : 0.0;
            return mx + 0.12 * (g0_c + g1_c + g2_c) + x4_pen;
        }
        const double st0 = g0_c + g1_c;
        return std::max(st0, g2_c) + 0.15 * std::min(st0, g2_c);
    };
    int gm0 = 0;
    for (int i = 0; i < greedy_s0; ++i)
        if (!is_dense[(size_t) i]) ++gm0;
    const double g0_div = three_stage ? s0_div : 1.0;
    double best_obj = eval_obj(span_cost(0, greedy_s0, head_cost0, def_gn, head_stream_mul, g0_div),
                               span_cost(greedy_s0, greedy_s1, 0.0, def_gn, 1.0),
                               span_cost(greedy_s1, nL, 0.0, def_gn, 1.0), gm0, def_gn);
    int64_t best_res = greedy_res;
    const int64_t min_res_part = (int64_t) std::floor(0.98 * (double) greedy_res);
    // When slow-PCIe head GPU0 (head_stream_mul > 1.5) achieves 100% VRAM residency (full0=1, zero x4 streaming),
    // allow up to 5% total VRAM expert slack so ~1 GB of unused head-GPU slack never forces x4 bus streaming.
    const int64_t min_res_full = (int64_t) std::floor((head_stream_mul > 1.5 ? 0.95 : 0.98) * (double) greedy_res);

    for (int full0 = 1; full0 >= 0; --full0) {
        const int64_t min_res = full0 ? min_res_full : min_res_part;
        const double fb0 = free0 + (full0 && max_n == n_expert ? std::max(0.0, stage_bytes0) : 0.0);
        for (int s0 = 1; s0 < nL - 1; ++s0) {
            int n0 = 0, m0 = 0;
            int64_t r0 = 0;
            if (full0 ? !fit_full(0, s0, fb0, n0, r0, m0) : !fit_side(0, s0, fb0, n0, r0, m0)) continue;
            if (!full0 && greedy_n > 0.0 && m0 > 0 && n0 < min_side_n) continue;
            for (int s1 = s0 + 1; s1 < nL; ++s1) {
                int n1 = 0, n2 = 0, m1 = 0, m2 = 0;
                int64_t r1 = 0, r2 = 0;
                if (!fit_side(s0, s1, free1, n1, r1, m1) || !fit_side(s1, nL, free2, n2, r2, m2)) continue;
                if (greedy_n > 0.0 && ((m1 > 0 && n1 < min_side_n) || (m2 > 0 && n2 < min_side_n))) continue;
                const int64_t tot_res = r0 + r1 + r2;
                if (tot_res < min_res) continue;
                const double obj = eval_obj(span_cost(0, s0, head_cost0, n0, head_stream_mul, g0_div),
                                            span_cost(s0, s1, 0.0, n1, 1.0),
                                            span_cost(s1, nL, 0.0, n2, 1.0), m0, n0);
                if (obj < best_obj - 1e-6 || (std::fabs(obj - best_obj) <= 1e-6 && tot_res > best_res)) {
                    best.ok = true;
                    best.s0 = s0;
                    best.s1 = s1;
                    best.n0 = n0;
                    best.n1 = n1;
                    best.n2 = n2;
                    best_obj = obj;
                    best_res = tot_res;
                }
            }
        }
        if (full0 == 1 && best.ok && head_stream_mul > 1.5) break;
    }
    return best;
}

}  // namespace hy4
