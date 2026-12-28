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
    // 3-GPU balanced pipeline layer split (16 GB PCIe x4 head GPU0 + two 32 GB PCIe x16 trunk GPUs 1 & 2)
    {
        const int nL = 42, nExp = 512;
        std::vector<double> dense_b(nL, 0.28), exp_b(nL, 0.00389), cost(nL, 1.0);
        std::vector<bool> is_dense(nL, false);
        is_dense[0] = true;
        dense_b[0] = 0.40;
        exp_b[0] = 0.0;
        for (int il = 1; il < nL; ++il) {
            if (il % 4 != 0) cost[(size_t) il] += 0.8;   // indexed layer cost
            if (il == 1 || il == 11 || il == 21 || il == 31) cost[(size_t) il] += 0.3;
        }
        // Greedy 3-GPU placement had GPU0:0-3 (310), GPU1:4-21 (310), GPU2:22-41 (310) -> 41 * 310 = 12,710 experts
        const int64_t greedy_res = 41LL * 310;
        const double stage_b0 = 128.0 * 0.00389;   // ~0.498 GB staging buffer reclaimed when GPU0 is 100% resident
        hy4::BalancedSplit3 bs3 = hy4::balanced_3gpu_pipe_split(
            dense_b, exp_b, cost, is_dense, nExp,
            /*free0=*/4.90, /*free1=*/27.80, /*free2=*/29.80, stage_b0,
            /*cap=*/1.0, /*head_cost0=*/1.0, /*greedy_s0=*/4, /*greedy_s1=*/22, greedy_res,
            /*stream_w=*/1.2, /*head_stream_mul=*/3.0);
        CHECK(bs3.ok);
        CHECK(bs3.s0 == 3 && bs3.n0 == 512);   // GPU0 keeps layers 0-2 at 100% VRAM residency (zero x4 streaming)
        CHECK(bs3.s1 >= 21 && bs3.s1 <= 23);
        const int64_t tot_res = (int64_t) (bs3.s0 - 1) * bs3.n0 + (int64_t) (bs3.s1 - bs3.s0) * bs3.n1 +
                                (int64_t) (nL - bs3.s1) * bs3.n2;
        CHECK(tot_res >= greedy_res);   // Reclaimed stage_b0 + per-GPU fill yields >= greedy VRAM experts!
        // Stage-1-bottlenecked case (live Unraid RX 6950 XT x4 + 2x W6800 x16): even when s0=4 (369/512) has slightly
        // more total VRAM experts than s0=3 (512/512), secondary stage cost + head_stream_mul=4.5 picks s0=3 (100% GPU0 VRAM)
        hy4::BalancedSplit3 bs3_live = hy4::balanced_3gpu_pipe_split(
            dense_b, exp_b, cost, is_dense, nExp,
            /*free0=*/5.55, /*free1=*/27.60, /*free2=*/28.10, stage_b0,
            /*cap=*/1.0, /*head_cost0=*/1.0, /*greedy_s0=*/4, /*greedy_s1=*/22, /*greedy_res=*/12874,
            /*stream_w=*/1.2, /*head_stream_mul=*/4.5);
        CHECK(bs3_live.ok);
        CHECK(bs3_live.s0 == 3 && bs3_live.n0 == 512);
        // Under-provisioned trunk VRAM that cannot retain >= 98% of greedy_res is safely rejected
        hy4::BalancedSplit3 bs3_tight = hy4::balanced_3gpu_pipe_split(
            dense_b, exp_b, cost, is_dense, nExp,
            /*free0=*/4.60, /*free1=*/26.80, /*free2=*/26.80, stage_b0,
            /*cap=*/1.0, /*head_cost0=*/1.0, /*greedy_s0=*/4, /*greedy_s1=*/22, greedy_res,
            /*stream_w=*/1.2, /*head_stream_mul=*/3.0);
        CHECK(!bs3_tight.ok);

        // 3-Stage pipeline mode (reclaimed ~4.25 GB on GPU0 + ~2.5 GB on GPU1/2): GPU0 hosts 5 layers (0-4) at 512/512
        // and GPU1 / GPU2 split the remaining 37 layers nearly evenly (18 vs 19) instead of loading GPU2 with 21+ layers.
        hy4::PipePlan3 pp3 = hy4::pipe_plan3({0, 0, 1, 1, 2, 2}, 3);
        CHECK(pp3.ok && pp3.s0 == 2 && pp3.s1 == 4);
        CHECK(!hy4::pipe_plan3({0, 1, 0, 2}, 3).ok);
        hy4::BalancedSplit3 bs3_s3 = hy4::balanced_3gpu_pipe_split(
            dense_b, exp_b, cost, is_dense, nExp,
            /*free0=*/9.80, /*free1=*/30.10, /*free2=*/30.60, stage_b0,
            /*cap=*/1.0, /*head_cost0=*/1.0, /*greedy_s0=*/6, /*greedy_s1=*/23, /*greedy_res=*/41LL * 368,
            /*stream_w=*/1.2, /*head_stream_mul=*/4.5, /*three_stage=*/true, /*stage0_speed=*/1.25);
        CHECK(bs3_s3.ok);
        CHECK(bs3_s3.s0 >= 5 && bs3_s3.n0 == 512);
        CHECK(nL - bs3_s3.s1 <= 19 && bs3_s3.s1 - bs3_s3.s0 <= 19);
    }
    // 4-GPU N-stage planner & asymmetric 4-GPU balanced split (3x 32 GB W6800 60 CU + 1x 16 GB RX 6950 XT 80 CU)
    {
        hy4::PipePlanN pn4 = hy4::pipe_plan_n({0, 0, 1, 1, 2, 2, 3, 3}, 4);
        CHECK(pn4.ok && pn4.n_stages == 4 && pn4.sb[0] == 0 && pn4.sb[1] == 2 && pn4.sb[2] == 4 && pn4.sb[3] == 6 &&
              pn4.sb[4] == 8);
        CHECK(!hy4::pipe_plan_n({0, 1, 0, 2, 3}, 4).ok);
        const int nL = 42, nExp = 512;
        std::vector<double> dense_b(nL, 0.25), exp_b(nL, 0.0035), cost(nL, 1.0);
        std::vector<bool> is_dense(nL, false);
        is_dense[0] = true;
        dense_b[0] = 0.45;
        exp_b[0] = 0.0;
        for (int il = 1; il < nL; ++il) {
            if (il % 4 != 0) cost[(size_t) il] += 0.8;
            if (il == 1 || il == 11 || il == 21 || il == 31) cost[(size_t) il] += 0.3;
        }
        // Hy4.1-Flash-Maya-L (100% experts fit in 112 GB): greedy puts 13/14/14/1 layers; balanced spreads across all 4 GPUs!
        const double free4[4] = {26.0, 29.5, 29.5, 14.0};
        const double stg4[4] = {0.0, 0.0, 0.0, 0.0};
        const double spd4[4] = {1.0, 1.0, 1.0, 1.33};
        const double smul4[4] = {1.0, 1.0, 1.0, 3.0};
        const int gs4[3] = {13, 27, 41};
        hy4::BalancedSplit4 bs4 = hy4::balanced_4gpu_pipe_split(
            dense_b, exp_b, cost, is_dense, nExp, free4, stg4, spd4, smul4, /*head_gi=*/0, /*head_cost=*/1.0,
            /*cap=*/1.0, gs4, /*greedy_res=*/41LL * 512);
        CHECK(bs4.ok);
        CHECK(bs4.n[0] == 512 && bs4.n[1] == 512 && bs4.n[2] == 512 && bs4.n[3] == 512);
        const int l0 = bs4.s[0], l1 = bs4.s[1] - bs4.s[0], l2 = bs4.s[2] - bs4.s[1], l3 = nL - bs4.s[2];
        CHECK(l0 <= 12 && l1 <= 12 && l2 <= 12 && l3 >= 6);
    }
    std::puts("hy4_pipe_plan_test: ok");
    return 0;
}
