<p align="center"><img src="assets/maya-logo.png" width="112" alt="Project Maya logo"></p>

<h1 align="center">Project Maya — AMD RDNA2 (<code>gfx1030</code>) Fork</h1>

<p align="center">
  <b>Hy4.1-Flash &amp; GLM-5.3 optimized for AMD RDNA2 (<code>gfx1030</code>) multi-GPU &amp; AVX2-only Linux hosts</b><br>
  Based on upstream <a href="https://github.com/mw00/project-maya">Project Maya</a> <code>v1.2.45</code> · Branch: <code>feat/gfx1030-rdna2-opt</code><br>
  Docker image: <code>kimdictor/project-maya-gfx1030:v1.2.45.1</code> (also tagged <code>:1.2.45.1</code>, <code>:v1.2.45</code>, <code>:latest</code>; fork revision tracked in <code>docker/VERSION.gfx1030</code>)
</p>

---

This fork builds on upstream **[Project Maya](https://github.com/mw00/project-maya)** (`v1.2.45`, created by Peasant Smith [@mw00](https://github.com/mw00) and co-maintained with [@needmorevram](https://github.com/needmorevram)) to add RDNA2 (`gfx1030`) GPU kernel, multi-GPU N-stage pipeline, memory-hierarchy, and AVX2 host optimizations for **Hy4.1-Flash / Hy4-Flash** and **GLM-5.3-Flash** on multi-GPU RDNA2 rigs (2–4× `gfx1030`, e.g., Radeon PRO W6800 32 GB + RX 6950 XT 16 GB) with AVX2-only host CPUs.

- **Deployment & Unraid guide**: [docs/DOCKER_GFX1030.md](docs/DOCKER_GFX1030.md)
- **Full RDNA2 (`gfx1030`) benchmark archive (39 runs across 9 milestones)**: [rdna2_benchmark/README.md](rdna2_benchmark/README.md) (`Hy4-Flash-Maya-L IQ4_XS`: **868.7 tok/s** 64K PP, **820.8 tok/s** 64K Needle PP, **46.3 tok/s** Short TG, **96.77%** effective VRAM expert hit rate)
- **Upstream full documentation**: [docs/README.md](docs/README.md)

---

## What Differs from Upstream `main` (`v1.2.45` → `v1.2.45.1`)

- **Upstream `v1.2.45` Rebase + Hy4.1-Flash & DFly2.1 + 4-GPU N-Stage `HY4_PP` + GLM Carryover (`v1.2.45.1`)**:
  - **Hy4.1-Flash & DFly2.1 Full Support**: Merges upstream `v1.2.45` (`Hy4.1-Flash`, `engram-scales.bf16`, `DFly2.1` drafter with mixed-GPU layer-split shadow KV, native `--parallel N`, `HY4_LEND`, 256K context, and `Q6_K` unsigned-weight decode + cooperative LDS staging) while preserving 100% of our GLM-5.3 and Hy4 RDNA2 (`gfx1030`) optimizations.
  - **True N-Stage (`2/3/4`-GPU) `HY4_PP` (`HY4_PP_4STAGE=1`) + `balanced_4gpu_pipe_split`**: Generalizes prompt pipelining from 2 GPUs to 2–4 contiguous GPU stages with `S - 1` worker threads, `S + 1` ring slots, per-slot isolated `DFly2.1` shadow KV/snap uploads, `--parallel N` and vision-loaded compatibility, and optional `kXHost` non-P2P/slow-link hop staging. Adds CU-ratio and VRAM-ceiling-aware `balanced_4gpu_pipe_split` so asymmetric 4-GPU setups (e.g., 3× 32 GB + 1× 16 GB = 112 GB) hold 100% of `Hy4.1-Flash-Maya-L` experts in VRAM with balanced 4-stage execution.
  - **GLM RDNA2 `Type_HH_HPA` Carryover to Hy4.1**: Replaces slow `Type_HS_HPA` / FP32 `cublasSgemm` paths across `gemm()` (`kF32`, `kBF16`, quantized), `mm_heads()`, `attn_prompt()` (direct FP16 scores into `attn_softmax_f16` + `hgemm_f16_f32` values), `attn_sparse()`, `ix_score_gemm()` (`ix_gemm=16` default on `gfx1030`), and `expert_fat()` down GEMMs, alongside `iq::dense_mmq`, slice-fused `iq::set_moe_mmq`, `HY4_EG_RAM=auto` (including `engram-scales.bf16`), and `MAYA_HY4_BAN_CJK=answer|all` (for both solo and `--parallel N`).

- **RDNA2 (`gfx1030`) `sgemm_bf16` → `Type_HH_HPA`, Custom 0-Spill `hc_proj_bf16_kernel`, and `PREFILL_BLAS` Fix (`v1.2.8.9`)**:
  - Eliminates slow FP32 `hipblasSgemm` fallback across `kda_proj` (`Ly.f_b`, `Ly.g_b`), `dsa_proj` (`Ly.idx_q_b` via `B.qr16`), `route` (`Ly.router`), and `mtp_cache` (`Ly.idx_k`/`Ly.idx_gate`) by adding sliced `Type_HH_HPA` paths to both `sgemm_bf16` and `sgemm_bf16_x16`.
  - Adds a dedicated 0-spill wave32 FP32×BF16 `hc_proj_bf16_kernel` (`8` warps × `3` rows = `24` outputs, single coalesced `S->R` LDS pass, exact FP32 math) to replace `hipblasSgemm(M=24)` in `hc_read`.
  - Fixes the HIP `MAYA_GLM_PREFILL_BLAS` weight scratch sizing bug (`+ E` → `+ kF16ExpertRows * E`, restoring `gu_rows = 512` instead of `1`) and fuses `swiglu_rows_h16` directly into `H16` in `run_blas_q`.

- **RDNA2 (`gfx1030`) `Type_HH_HPA` Prefill GEMM + Auto Sub-Batch + Fast IQ2 Dequant (`v1.2.8.8`)**:
  - Replaces rocBLAS's un-tuned ~1.8 TFLOPS `Type_HS_HPA_fallback` (`FP16×FP16→FP32`) with the 972 KB tuned ~30 TFLOPS `Type_HH_HPA` (`FP16×FP16→FP16`, F32 accumulate) + zero-VRAM in-place backwards `widen_rows_f16_kernel` across all GLM-5.3 dense, KDA/DSA mixer, shared-expert, MLA batched, and `PREFILL_BLAS` GEMMs (`MAYA_GLM_PREFILL_HH=1`).
  - Unlocks CUDA-equivalent auto sub-batching (`mixer_sub` / `shexp_sub`) on HIP and enables vectorized `iq2_xxs_f16_kernel` / `iq2_s_f16_kernel` (`MAYA_PREFILL_FAST_DEQUANT=1`) on HIP.

- **Full RDNA2 (`gfx1030`) Kernel Acceleration for GLM-5.3 (`v1.2.8.7`)**:
  - **Tuned MoE Experts (`IQ2_XXS` / `IQ3_XXS` / opt-in `IQ2_S`)**: Enables `gfx1030` in `rdna3_expert_device()` (LDS grid LUT + packed `direct_signs` + 2-row down projections across both single-token and `SPEC_WIN` multi-token paths) and replaces emulated `__vcmpne4`/`__vsub4` with `hip_fast_signs` in `dwm`/`dec_sub`.
  - **Native Wave32 Lane-Butterfly + Fast `q6_m32` + `mv_rdna_kernel`**: Enables `v_permlanex16_b32` + `DPP row_xmask` reductions on `__GFX10__` in both `glm_fast.cu` and `glm_batch.cu`, replaces software-emulated `__vsubss4` in all Q6_K dot paths with 2-op `q6_m32`, and unlocks `MAYA_GLM_MV_RDNA=1` for `gfx1030`.
  - **RDNA2 `v_dot2_f32_f16` (`fdot2`) Prompt Attention & DSA Indexer (`MAYA_GLM_PREFILL_FDOT2=1`)**: Adds zero-spill `mla_attn_fdot2_kernel` (2× FMA throughput on both `Q·K` and `P·V`, 2× fewer LDS loads) and `dsa_score_fdot2_kernel` (0.5× LDS, 2× FMA throughput) for 100%-VRAM-resident long-context prefill on 3× W6800.
  - **Peer-to-Peer Hops & Microbench Suite**: Enables `MAYA_GLM_P2P=1` by default (safe fallback when P2P unavailable) and ships `hip_expert_kernel_bench`, `glm_mv_bench`, and `glm_attn_bench` in `/opt/maya/tests/`.

- **Zero-Spill RDNA2 (`gfx1030`) KDA Recurrence Kernels for GLM-5.3 (`v1.2.8.6`)**:
  - Eliminates the `float reg[64]` register spill (`private_seg_size = 52B → 0B`) in `kda_rec_block` and `kda_rec_win_kernel` under `MAYA_USE_HIP` via a bit-identical 2-pass L2/Infinity-Cache read, fixing ROCm KFD `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` / `PERMISSION_FAULTS: 0x5` write faults on 2-GPU RDNA2.

- **CJK Ideograph Token Ban for Hy4 & GLM-5.3 (`MAYA_HY4_BAN_CJK` / `MAYA_GLM_BAN_CJK=answer|all`, `--ban-tokens` / `--ban-scope`, `v1.2.8.4`–`v1.2.8.5`)**:
  - Automatically scans the GPT-2 byte-level BPE `vocab.json` / `tokenizer.json` for CJK Unified Ideograph tokens (cached under `/data/cache`), masking them to `-inf` on-device (GLM GPU `logit_bias_table`) or host logits (Hy4) with zero speed loss (`answer` preserves full `<think>` reasoning while keeping final answers 100% CJK-free).

- **3-Stage `HY4_PP` + Async Prep for Vision/Image Prompts (`v1.2.8.3`)**:
  - Injects `image_rows()` into `pp_prep_chunk()` and lifts the `!imgs.empty()` gate in `pp_check()`, keeping full 3-Stage pipelined prefill (~2x faster) even on multi-image or long-context vision turns.

- **Unified Contiguous KV Arena & Yielding `HY4_PP` (`--parallel 2` + `--kv-unified`, `v1.2.8.2`)**:
  - Shares a single `max_ctx` Indexed KV pool dynamically across 2 parallel slots (`200K + 56K`, `128K + 128K`, etc.) with 0 kernel changes and overlap-safe D2D shifts, reclaiming ~2.55 GB VRAM at 256K for higher routed-expert residency (`71% → ~74%`).
  - Adds chunk-boundary `HY4_PP` yield (`pp_yield`) so solo requests run full unbroken 3-Stage pipelined prefill while immediately yielding to newly arriving 2nd requests.

- **Prompt scratch diet (`HY4_ATTN_SUB=512`) & MTP `Q4_K` quantization (`HY4_MTP_Q4K=1`)**:
  - Unlocks `HY4_ATTN_SUB=512` across multi-GPU layer splits, `HY4_PP`, and `MTP` while keeping `--chunk 4096` for MoE batching, and skips redundant `wcache` allocation under `HY4_DENSE_MMQ=1` (~7.5–8.0 GB VRAM saved across 3 GPUs).
  - Quantizes MTP routed experts and draft head to `Q4_K` (cached persistently in `/data/cache`) for ~1.6 GB extra VRAM headroom on `GPU 0` and faster draft steps.
- **Hy4-Flash & DS4 RDNA2 (`gfx1030`) & AVX2 compute upgrades** (`src/ds4/ds4_iq.cu`, `src/ds4/ds4_iq_cpu.cpp`, `src/ds4/ds4_pcie.cuh`, `src/hy4/hy4_kernels.cu`, `src/hy4/hy4_model.cu`):
  - Native 1-cycle RDNA2 `__builtin_amdgcn_perm` (`v_perm_b32`) in `tab16` (`IQ4_XS` LUT) and `attn_fdot2` / `attn_fdot2_64h`, `PAIR=true` (`RW=2`, 16-lane sub-block alignment) decode GEMVs, short-head `mv_rows` (`k_b`/`v_b`), Infinity-Cache-sized (`4096`-row) stacked `gate|up` + slice-fused `set_moe_mmq` (eliminating intermediate `sh16` GDDR6 round-trips), Haswell `iq4xs_gu_avx2_2` 2-token CPU verify kernel, and `HY4_CPU_SMT=auto` sibling worker threads.
  - GPU `row_top` zero-D2H greedy fast path (eliminates 2.4 MB FP32 logit PCIe transfers per step).
- **True 3-Stage `HY4_PP` (`HY4_PP_3STAGE=1`) + Zero-Copy `HY4_PSTREAM` / `HY4_FETCH` + Auto Partial Engram RAM**:
  - Upgrades `HY4_PP` to true 3-stage concurrent chunk pipelining (`Stage 0 = GPU 0 + Head`, `Stage 1 = GPU 1`, `Stage 2 = GPU 2`) with CU-ratio-aware `balanced_3gpu_pipe_split`, 4-slot async host prep, and non-blocking event hand-offs.
  - Zero-copy shares `HY4_PSTREAM`'s pinned anonymous RAM buffers with both the CPU lane and `HY4_FETCH=auto` (`0 GB` extra RAM), plus online `HY4_HOT_ONLINE=64` mid-generation hot expert rebalancing and `HY4_EG_RAM=auto`.
- **Unraid / Linux `gfx1030` Docker image & persistent `/data/cache` entrypoint** (`docker/Dockerfile.gfx1030`, `docker/entrypoint-gfx1030.sh`, `docs/DOCKER_GFX1030.md`):
  - 2-stage Ubuntu 24.04 + TheRock ROCm 7 image with build-time `MAYA_PORTABLE=ON` (`zmm == 0`), `gfx1030` ISA + `spill_vgpr_count == 0` verification, and `ldd` 0-missing checks.
  - Persists startup calibration (`HY4_DRAFT_FILE`, `HY4_Q4X_FILE`, `HY4_ROUTE_FILE`, `HY4_FETCH_FILE`, `MAYA_GLM_CPU_CAL`) and learned per-model `HY4_HOT_FILE` scores under `/data/cache` so container updates skip ~5-minute startup trials and preserve hot expert placement.

---

## Credits & License

- **Upstream Project Maya**: Created and led by Peasant Smith ([@mw00](https://github.com/mw00)), co-maintained with [@needmorevram](https://github.com/needmorevram).
- **Third-Party Foundations**: Built on [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (`third_party/ggml/LICENSE`), started from [Strata](https://github.com/Niko1221/Strata), with EXL3 support following [exllamav3](https://github.com/turboderp-org/exllamav3) (`third_party/exllamav3/LICENSE`) and DFlash2 forward following [beellama.cpp](https://github.com/Anbeeld/beellama.cpp) (`third_party/beellama.cpp/LICENSE`).
- **License**: Open source under the [MIT License](LICENSE); model-specific and bundled web/font notices in `LICENSE*`, `third_party/`, and `serve/web/` remain in effect.
