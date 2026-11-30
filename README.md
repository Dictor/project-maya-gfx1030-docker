<p align="center"><img src="assets/maya-logo.png" width="112" alt="Project Maya logo"></p>

<h1 align="center">Project Maya — AMD RDNA2 (<code>gfx1030</code>) Fork</h1>

<p align="center">
  <b>Hy4-Flash optimized for AMD RDNA2 (<code>gfx1030</code>) multi-GPU &amp; AVX2-only Unraid / Linux hosts (with upstream <code>v1.1.84</code> GLM-5.3 intact)</b><br>
  Based on upstream <a href="https://github.com/mw00/project-maya">Project Maya</a> <code>v1.1.84</code> · Branch: <code>feat/gfx1030-rdna2-opt</code><br>
  Docker image: <code>kimdictor/project-maya-gfx1030:v1.1.84.3</code> (also tagged <code>:1.1.84.3</code>, <code>:v1.1.84</code>, <code>:latest</code>; fork revision tracked in <code>docker/VERSION.gfx1030</code>)
</p>

---

This fork builds on upstream **[Project Maya](https://github.com/mw00/project-maya)** (`v1.1.84`, created by Peasant Smith [@mw00](https://github.com/mw00) and co-maintained with [@needmorevram](https://github.com/needmorevram)) to add RDNA2 (`gfx1030`) optimizations and deployment support for **Hy4-Flash (`Hy4-Flash-Maya-L` / `Maya-M` / `Maya-S`)**, including **`TP=2 + CPU-lane + 6950 XT Head/MTP`** on **2× Radeon PRO W6800 32 GB + 1× RX 6950 XT 16 GB** with NVMe SSDs and AVX2-only host CPUs (e.g. Haswell Xeon without AVX-512). Upstream `v1.1.84` **GLM-5.3** code is kept unmodified in this release.

For full deployment instructions, Mode 3 environment knobs, and ready-to-run `docker run` commands, see [docs/DOCKER_GFX1030.md](docs/DOCKER_GFX1030.md). For full upstream documentation covering all models, see [docs/README.md](docs/README.md).

---

## What Differs from Upstream `main` (`v1.1.84` → `v1.1.84.3`)

- **Hy4-Flash & DS4 RDNA2 (`gfx1030`) & AVX2 compute upgrades** (`src/ds4/ds4_iq.cu`, `src/ds4/ds4_iq_cpu.cpp`, `src/ds4/ds4_pcie.cuh`, `src/hy4/hy4_kernels.cu`, `src/hy4/hy4_model.cu`):
  - Enables `gfx103x` `wall_clock64()` timer support, enlarged `maya::prefill::mmq` (`kMmqCap=65536`, `dense_mmq`, `HY4_EXPERT_MMQ`, `HY4_DENSE_MMQ`), `IQ3_XXS` Q4X CPU conversion, Haswell AVX2 bit-exact `IQ4_XS` register-packed & fused `NT=1` `gate_up` CPU-lane rows (`v=4`), and FP16-out prompt GEMM / head widening (`HY4_PROMPT_F16`, `widen_rows_f16`, `widen_heads_f16`).
  - Ports RDNA2 `v_dot2_f32_f16` MLA attention (`HY4_ATTN_FDOT2` for both prompt and decode/MTP verify windows, `HY4_ATTN_64H` 2-WGP occupancy + full-chunk sub-batch launch coalescing `flush_fdot2`) and parallel HIP `moe_sort`.
  - Tunes `lt_allowed` to avoid unnecessary `hipBLASLt` workspace allocation when FP16-out prompt GEMMs handle the path on `gfx103x`, and fixes `HY4_PROF=0` / boolean opt-in env flag parsing (`env_flag_on`).
- **Multi-GPU `HY4_PP` + `HY4_PSTREAM` zero-copy pinned streaming & PCIe-aware 3-GPU placement** (`src/hy4/hy4_engram_ram.hpp`, `src/hy4/hy4_pipe_plan.hpp`, `src/hy4/hy4_lane.*`, `src/hy4/hy4_model.cu`):
  - Extends `HY4_PP` to 3-GPU 2-stage pipelining (`Stage 0 = GPU 0 + GPU 1 + Head`, `Stage 1 = GPU 2`) with lent vision compatibility and host-staged hop fallback (`pp.host_hop`).
  - Extends `HY4_PSTREAM=1` to multi-GPU per-device `PStreamGpu` (`HY4_PP` & `HY4_HOT` compatible, sharing pinned anonymous RAM blobs directly with the CPU lane without duplicate `HY4_LANE_RAM` allocation or `pp_lane_mu` host bounce copies) plus pinned `h_bounds` in `experts_sets`.
  - Extends `HY4_PIPE_BALANCE=1` (`balanced_3gpu_pipe_split`) to keep a smaller/x4 head GPU (`GPU 0`) at 100% VRAM expert residency (zero PCIe x4 streaming) while filling trunk GPUs (`GPU 1`, `GPU 2`) to their full per-GPU capacities.
  - Preserves `TP=2 + CPU-lane` (`HY4_TP_LANE=1`, `HY4_LANE_RAM=1`, `HY4_STREAM_PIPE=1`) and NVMe Engram defaults (`HY4_EG_RAM=0`).
- **Unraid / Linux `gfx1030` Docker image & NVMe `TP=2` entrypoint** (`docker/Dockerfile.gfx1030`, `docker/entrypoint-gfx1030.sh`, `docs/DOCKER_GFX1030.md`):
  - 2-stage Ubuntu 24.04 + TheRock ROCm 7 image building `maya-hy4`, `maya` (upstream `v1.1.84`), HIP & CPU-only `maya-vision`, and offline Hy4/GLM test binaries under `/opt/maya/tests/`.
  - Enforces build-time `MAYA_PORTABLE=ON` AVX2 portability (`zmm == 0` on non-dispatched host objects), `gfx1030` RDNA2 ISA + `spill_vgpr_count == 0` checks on `ds4_iq.cu.o` and `hy4_kernels.cu.o`, and `ldd` 0-missing verification.
  - `entrypoint-gfx1030.sh` configures NVMe-friendly + `TP=2` defaults (`HY4_EG_RAM=0`, `HY4_EG_POPULATE=0`, `HY4_LANE_RAM=1`, `HY4_LOAD_SEQ=0`, `HY4_STREAM_PIPE=1`, `HY4_TP_LANE=1` when `MAYA_HY4_TP > 1`), Mode 3 auto-indexing via `tools/hy4/pack_gguf.py`, and CLI mapping for `--tp`, `--main-gpu`, `--kv`, `--drafting`, `--chunk`, `--vision`, and slot cache env knobs.

---

## Build & Run

See **[docs/DOCKER_GFX1030.md](docs/DOCKER_GFX1030.md)** for full build commands, Unraid `Hy4-Flash-Maya-L` (`TP=2 + CPU-lane + 6950 XT Head/MTP`) deployment configuration, environment variables, and offline verification tests.
