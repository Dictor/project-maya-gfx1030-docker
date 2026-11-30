// tests/hy4_pipe_plan_test.cpp - tests for the 2-GPU prompt pipeline planner and balanced layer split (no GPU).
#include "../src/hy4/hy4_pipe_plan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c);         \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

int main() {
    // 2-GPU prompt pipeline stage contiguity and chunk schedule
    {
        hy4::PipePlan p = hy4::pipe_plan({0, 0, 0, 1, 1}, 2);
        CHECK(p.ok && p.split == 3);
        std::vector<int> w6800(42, 0);
        for (int il = 18; il < 42; ++il) w6800[(size_t) il] = 1;
        p = hy4::pipe_plan(w6800, 2);
        CHECK(p.ok && p.split == 18);
        CHECK(!hy4::pipe_plan({0, 0, 0, 0}, 2).ok);
        CHECK(!hy4::pipe_plan({1, 1, 0, 0}, 2).ok);
        CHECK(!hy4::pipe_plan({0, 1, 0, 1}, 2).ok);
        CHECK(!hy4::pipe_plan({0, 1}, 1).ok);
        CHECK(!hy4::pipe_plan({0, 1, 2}, 3).ok);
        const auto c1 = hy4::pipe_chunks(4096, 4096);
        CHECK(c1.size() == 1 && c1[0].off == 0 && c1[0].len == 4096);
        const auto c2 = hy4::pipe_chunks(4097, 4096);
        CHECK(c2.size() == 2 && c2[0].off == 0 && c2[0].len == 1 && c2[1].off == 1 && c2[1].len == 4096);
        const auto c64k = hy4::pipe_chunks(64713, 4096);
        int sum = 0;
        for (const auto& c : c64k) sum += c.len;
        CHECK(c64k.size() == 16 && sum == 64713 && c64k.back().len == 4096);
        CHECK(c64k[c64k.size() - 2].len == (64713 - 4096) % 4096);
    }
    // 2-GPU balanced pipeline layer split (per-GPU expert density adjustment)
    {
        const int nL = 42, nExp = 512;
        std::vector<double> dense_b(nL, 0.25), exp_b(nL, 0.0028), cost(nL, 1.0);
        std::vector<bool> is_dense(nL, false);
        is_dense[0] = true;
        exp_b[0] = 0.0;
        for (int il = 0; il < nL; ++il) {
            if (il % 4 == 2) {
                dense_b[(size_t) il] = 0.45;
                cost[(size_t) il] += 1.5;   // indexed layer cost
            }
            if (il == 1 || il == 11 || il == 21 || il == 31) cost[(size_t) il] += 0.3;
        }
        const int64_t greedy_res = 41LL * 336;
        hy4::BalancedSplit bs = hy4::balanced_pipe_split(dense_b, exp_b, cost, is_dense, nExp, 26.0, 29.8, 1.0,
                                                         1.0, 0.0, 18, greedy_res);
        CHECK(bs.ok && bs.split >= 19 && bs.split <= 20);
        int64_t tot_res = 0;
        for (int il = 0; il < nL; ++il)
            if (!is_dense[(size_t) il]) tot_res += (il < bs.split ? bs.n0 : bs.n1);
        CHECK(tot_res >= (int64_t) std::floor(0.98 * (double) greedy_res));
        const int min_side_n = (int) std::floor(0.85 * 336.0);
        CHECK(bs.n0 >= min_side_n && bs.n1 >= min_side_n);
        // If GPU0 lacks room for balanced split's dense bytes, stays not ok / keeps greedy
        hy4::BalancedSplit tight = hy4::balanced_pipe_split(dense_b, exp_b, cost, is_dense, nExp, 6.0, 29.8, 1.0,
                                                            1.0, 0.0, 18, greedy_res);
        CHECK(!tight.ok);
    }
    std::puts("hy4_pipe_plan_test: ok");
    return 0;
}
