# Project Maya — AMD RDNA2 (`gfx1030`) Unraid Docker 가이드 (`v1.1.84.3`)

AMD RDNA2 (`gfx1030`: **Dual Radeon PRO W6800 32 GB × 2 + RX 6950 XT 16 GB** / RX 6800 / 6900 / PRO V620) 및 **AVX2-only 호스트 CPU**(예: Intel Xeon E5-2666 v3 Haswell, ~100 GiB RAM, THP `[always]`, NVMe SSD)에서 **Hy4-Flash (`Hy4-Flash-Maya-L` / `Maya-M` / `Maya-S`)**를 `TP=2 + CPU-lane + 6950 XT Head/MTP` 구성으로 최적화해 실행하는 2-Stage Docker 빌드 및 Unraid 운영 가이드입니다.

> 이번 `v1.1.84.1` 릴리즈는 업스트림 **`v1.1.84`** 기반으로 **Hy4-Flash (`maya-hy4`, `ds4_iq`)** RDNA2 최적화만 집중 적용했으며, GLM-5.3 엔진은 업스트림 `v1.1.84` 상태를 그대로 유지합니다.

---

## 1. 이미지 구성 (What Is Inside)

[`docker/Dockerfile.gfx1030`](../docker/Dockerfile.gfx1030)은 AMD TheRock ROCm 7 휠(`rocm[libraries,devel]==7.13.0a20260515`, `gfx103X-all`)을 사용해 Builder 스테이지에서 컴파일하고, Runner(`ubuntu:24.04`) 스테이지에는 런타임 `.so` 및 `rocBLAS` Tensile 테이블(`/opt/rocm/lib`)만 남깁니다.

- **Hy4-Flash 엔진 (`/opt/maya/build-hip/maya-hy4`)**:
  - `gfx1030` 전용, `-DMAYA_PORTABLE=ON`(Haswell AVX2 호환), `-DMAYA_PREFILL_MMQ=ON`, `-DMAYA_NATIVE_EXPERTS=ON`
  - **RDNA2 + NVMe + `TP=2 + CPU-lane` 주요 개선 사항**:
    - **TP=2 CPU-lane 익명 RAM 상주 (`HY4_LANE_RAM=1` + `HY4_TP_LANE=1`)**: `TL[0..tp-1]` 전 멤버가 하나의 `MADV_NOHUGEPAGE` 익명 RAM 버퍼를 공유해 중복 읽기 없이 오프-VRAM 라우티드 Expert를 RAM에 상주
    - **TP=2 더블-버퍼 비동기 스트리밍 (`HY4_STREAM_PIPE=1`)**: `share == true` 경로까지 확장해 CPU-RAM 복사, H2D DMA, GPU MMQ 연산 3단 파이프라이닝
    - **RDNA2 `gfx1030` 커널 가속**: `ds4_iq` (`IQ3_XXS` Q4X 포함) 및 `hy4_kernels` (`v_dot2_f32_f16` 32/64-head 프롬프트 어텐션 + `q8o.q == nullptr` 가드, `widen_rows_f16`/`widen_heads_f16`, 병렬 `moe_sort`), `HY4_EXPERT_MMQ`, `HY4_DENSE_MMQ`
    - **2-GPU 레이어 분할 파이프라이닝 (`HY4_PP=1`, `HY4_PIPE_BALANCE=1`)**: non-P2P 환경에서도 동작하는 더블-버퍼 호스트 스테이징 홉(`pp.host_hop`) 및 균형 레이어 분할 (`hy4_pipe_plan.hpp`)
    - **Engram NVMe 유지 기본값 (`HY4_EG_RAM=0`, `HY4_EG_POPULATE=0`)**: 63.4 GB FP8 Engram 테이블은 NVMe에 두고 `MADV_RANDOM` 기반 온디맨드 조회, `HY4_LOAD_SEQ=0`으로 NVMe 병렬 로드
    - **`HY4_PROF=0` / 불리언 플래그 수정**: `HY4_PROF=0` 또는 빈 값이 프로파일러를 켜지 않도록 `env_flag_on` 적용
- **GLM-5.3 엔진 (`/opt/maya/build-hip/maya`)**: 업스트림 `v1.1.84` 기준 `gfx1030`, `-DMAYA_PORTABLE=ON`
- **비전 인코더 (`maya-vision`)**: HIP `gfx1030` (`/opt/maya/build-vision/bin/maya-vision`) 및 CPU-only AVX2 (`/opt/maya/build-vision-cpu/bin/maya-vision`)
- **오프라인 테스트 바이너리 (`/opt/maya/tests/`)**:
  `hy4_plan_test`, `hy4_engram_ram_test`, `hy4_pipe_plan_test`, `hy4_kernels_test`, `hy4_experts_test`, `glm_model_test`
- **빌드 타임 자동 검증**:
  - `CMakeCache.txt` 검증 (`MAYA_PORTABLE=ON`, `GGML_NATIVE=OFF`, `GGML_AVX2=ON`, AVX-512/VNNI/AMX 비활성화)
  - `objdump -d` 검증: `maya-vision`, `libggml-cpu.a`, `maya_core/engine/kernels/prefill/spec/mmq` 및 `maya-hy4`의 비-CPUID-디스패치 호스트 오브젝트 전체 `zmm == 0`
  - `clang-offload-bundler` + `llvm-objdump` + `llvm-readobj` 검증: `ds4_iq.cu.o` (`v_dot4_i32_i8 > 0`, `spill_vgpr_count == 0`) 및 `hy4_kernels.cu.o` (`v_dot2_f32_f16 > 0`, `widen_rows_f16`, `widen_heads_f16`, `attn_fdot2_kernel`, `attn_fdot2_64h_kernel`, `spill_vgpr_count == 0`)
  - `ldd` 검증: 모든 바이너리 `"not found"` 0건 확인
  - `/opt/maya/build-hip/MAYA-BUILD.json`, `/opt/maya/build-vision/MAYA-BUILD.json` 사전 스탬핑

---

## 2. 권장 하드웨어 구성 (`W6800 × 2 + RX 6950 XT + NVMe + 100 GiB RAM`)

**`Hy4-Flash-Maya-L` (`IQ4_XS`)**:
- 모델 본체 (`-00001-of-00002.gguf`): `89.5 GB`
- n-gram Engram 테이블 (`-00002-of-00002.gguf`): `63.4 GB` → **NVMe SSD 상주 (`HY4_EG_RAM=0`)**
- DFly2 드래프터 (`-drafter.dfly2`, `0.9 GB`) + 비전 인코더 (`mmproj`, `0.8 GB`)
- **권장 배치 (`TP=2 + CPU-lane + 6950 XT Head/MTP`)**:
  - GPU 1, 2 (W6800 32 GB × 2): Trunk `TP=2` (`--tp 2`)
  - GPU 0 (RX 6950 XT 16 GB, PCIe Gen3 x4): `--main-gpu 0` (Head + MTP/DFly2 + Vision + KV/Scratch)
  - Host ~100 GiB RAM: 미적재 오프-VRAM 라우티드 Expert를 `HY4_LANE_RAM=1` 단일 익명 RAM 버퍼에 공유 상주
  - KV 양자화: `MAYA_HY4_KV=q8` (또는 여유에 따라 `auto`)

---

## 3. Docker 이미지 빌드 (Build)

```bash
docker build \
  -f docker/Dockerfile.gfx1030 \
  --build-arg IMAGE_VERSION=1.1.84.1 \
  -t kimdictor/project-maya-gfx1030:v1.1.84.1 \
  -t kimdictor/project-maya-gfx1030:1.1.84.1 \
  -t kimdictor/project-maya-gfx1030:v1.1.84 \
  -t kimdictor/project-maya-gfx1030:latest \
  .
```

---

## 4. Unraid 실행 예시 (`Hy4-Flash-Maya-L`, `TP=2 + CPU-lane + 6950 XT Head/MTP`)

아래 명령은 `GPU 0 = RX 6950 XT 16GB`, `GPU 1,2 = W6800 32GB × 2` 환경을 기준으로 합니다 (`--main-gpu 0`, `--tp 2`, `HY4_TP_LANE=1`, `HY4_LANE_RAM=1`, `HY4_EG_RAM=0`).

```bash
docker run -d --name maya-hy4-gfx1030 --restart unless-stopped \
  --device=/dev/dri \
  --device=/dev/kfd \
  --group-add video \
  --group-add render \
  --ulimit memlock=-1:-1 \
  --ipc=host \
  --cap-add=IPC_LOCK \
  -p 8080:8080 \
  -v /mnt/nvme/gguf:/models:ro \
  -v /mnt/nvme/appdata/maya:/data:rw \
  -e MAYA_GGUF_DIR=/models/Hy4-Flash-Maya-L \
  -e MAYA_GPUS=0,1,2 \
  -e MAYA_CONTEXT=131072 \
  -e MAYA_HY4_TP=2 \
  -e MAYA_HY4_MAIN_GPU=0 \
  -e MAYA_HY4_KV=q8 \
  -e MAYA_HY4_DRAFTING=auto \
  kimdictor/project-maya-gfx1030:v1.1.84.1
```

---

## 5. 기본 환경변수 및 토글 (Hy4 Mode 3 / Runtime Env)

| 환경변수 | 기본값 | 설명 |
| --- | --- | --- |
| `HSA_OVERRIDE_GFX_VERSION` | `10.3.0` | RDNA2 `gfx1030` ROCm 호환성 |
| `HSA_NO_SCRATCH_RECLAIM` | `1` | ROCm 스크래치 재할당 스톨 방지 |
| `GPU_PINNED_MIN_XFER_SIZE` | `1048576` | HIP pinned DMA 임계값 |
| `MAYA_UPDATE_CHECK` | `0` | 컨테이너 내 git 자가 업데이트 비활성화 |
| `HY4_EG_RAM` | `0` | Engram 테이블 NVMe SSD 유지 (`1`=RAM, `2`=mlock) |
| `HY4_EG_POPULATE` | `0` | 백그라운드 Engram 페이지 선매핑 비활성화 |
| `HY4_LANE_RAM` | `1` | 오프-VRAM Expert 익명 RAM 공유 상주 (`0`=디스크 mmap) |
| `HY4_LOAD_SEQ` | `0` | NVMe 병렬 GPU 레이어 로드 (`1`=HDD 순차 로드) |
| `HY4_STREAM_PIPE` | `1` | CPU→DMA→GPU 더블-버퍼 스트리밍 (`TP=2` 포함) |
| `HY4_TP_LANE` | (`TP>1` 시 `1`) | `TP>1` 그룹에서 CPU-lane 사용 (`0`으로 비활성화) |
| `HY4_PROMPT_F16` | `1` | `gfx1030` FP16-output 프롬프트 GEMM (`rocBLAS`) |
| `HY4_EXPERT_MMQ` | `1` | `ds4_iq` int8 MMQ 전문가 연산 |
| `HY4_DENSE_MMQ` | `1` | 양자화 dense MMQ 프롬프트 가속 |
| `HY4_ATTN_FDOT2` | `1` | `v_dot2_f32_f16` 프롬프트 어텐션 |
| `HY4_ATTN_64H` | `1` | 64-head 단일 블록 `fdot2` 프롬프트 어텐션 |
| `HY4_HOT` | `1` | 핫 Expert 추적 및 초기 배치 |
| `HY4_PP` | `1` | 2-GPU 레이어 분할 프롬프트 파이프라인 (호스트 홉 폴백 포함) |
| `HY4_PIPE_BALANCE` | `1` | 2-GPU 레이어 분할 메모리-계산 균형 플래너 |
| `MAYA_HY4_TP` | `auto` | Tensor Parallel 멤버 수 (예: `2`) |
| `MAYA_HY4_MAIN_GPU` | (미설정) | Head/MTP/Vision/Scratch 배치 GPU 인덱스 (예: `0`) |
| `MAYA_HY4_KV` | `auto` | Latent KV 캐시 형식 (`auto`, `f16`, `q8`) |
| `MAYA_HY4_DRAFTING` | `auto` | 드래프팅 모드 (`auto`, `on`, `off`, `mtp`, `dfly2`) |
| `MAYA_HY4_CHUNK` | (미설정) | 프롬프트 청크 크기 오버라이드 |
| `MAYA_HY4_VISION` | `auto` | `mmproj` 포함 팩 비전 활성 여부 (`auto`, `on`, `off`) |
| `MAYA_HY4_SLOT_KEEP` / `MAYA_HY4_SLOT_DIR` / `MAYA_HY4_SLOT_MAX_GB` | (미설정) | 대화 슬롯 캐시 유지/경로/용량 설정 |
| `HY4_PROF` | (해제 / `0`) | `0` 또는 빈 문자열이면 명시적으로 unset 처리 |

---

## 6. 오프라인 CI 테스트 실행 방법

```bash
docker run --rm kimdictor/project-maya-gfx1030:v1.1.84.1 sh -c '
  set -eu
  cat /opt/maya/image/version.txt
  /opt/maya/tests/hy4_plan_test
  /opt/maya/tests/hy4_engram_ram_test
  /opt/maya/tests/hy4_pipe_plan_test
  /opt/maya/tests/hy4_experts_test --cpu-q4x
'
```
