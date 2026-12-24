# Project Maya — AMD RDNA2 (`gfx1030`) Unraid Docker 가이드 (`v1.2.8.7`)

AMD RDNA2 (`gfx1030`: **RX 6950 XT 16 GB + Dual Radeon PRO W6800 32 GB × 2** / RX 6800 / 6900 / PRO V620) 및 **AVX2 전용 호스트 CPU**(예: Intel Xeon E5-2666 v3 Haswell, ~110 GiB RAM, NVMe SSD)에서 **Hy4-Flash (`Hy4-Flash-Maya-L` / `Maya-M` / `Maya-S`)**를 최고 성능으로 실행하기 위한 2-Stage Docker 빌드 및 Unraid 운영 가이드입니다.

- 업스트림 **`v1.2.8`** 기반으로 **Hy4-Flash (`maya-hy4`, `ds4_iq`)** RDNA2·멀티-GPU·메모리 계층 최적화만 집중 적용했으며, **GLM-5.3 엔진(`maya`), `maya.py`, `serve/server.py`는 업스트림 `v1.2.8` 원본 그대로 유지**합니다.
- 실측 벤치마크 전체 기록(총 39회): [`rdna2_benchmark/README.md`](../rdna2_benchmark/README.md) (`Hy4-Flash-Maya-L IQ4_XS` 64K 표준 PP **`868.7 tok/s`**, 64K Needle PP **`820.8 tok/s`**, Short TG **`46.3 tok/s`**, 64K 256-tok TG **`43.1 tok/s`**)

---

## 1. 핵심 아키텍처 및 `v1.2.8.7` 주요 최적화

[`docker/Dockerfile.gfx1030`](../docker/Dockerfile.gfx1030)은 AMD TheRock ROCm 7 휠(`rocm[libraries,devel]==7.13.0a20260515`, `gfx103X-all`)로 Builder 스테이지에서 컴파일하고, Runner(`ubuntu:24.04`) 스테이지에는 최소 런타임 `.so` 및 `rocBLAS` Tensile 테이블(`/opt/rocm/lib`)만 포함합니다.

1. **프롬프트 버퍼 서브청킹 다이어트 (`HY4_ATTN_SUB=512`) + MTP `Q4_K` 경량화 (`HY4_MTP_Q4K=1`)**:
   - MoE 배치 청크(`--chunk 4096`)는 그대로 유지하면서 어텐션·Engram·리드 Dense FP32 작업 버퍼만 `512` 서브청크 단위로 슬라이싱하고, 불필요한 `wcache` 할당을 제거해 **3-GPU 합산 약 7.5~8.0 GB VRAM**을 회수합니다.
   - MTP 드래프트 블록의 라우티드 전문가와 드래프트 헤드를 `Q4_K`로 양자화(`/data/cache` 영구 캐시)해 `GPU 0`에서 추가로 **약 1.54~1.81 GB VRAM**을 절약하고 드래프트 스텝 지연을 단축합니다.
   - 절약된 총 **~9.3 GB+ VRAM**이 라우티드 전문가 상주 슬롯으로 전환되어 오프-VRAM 스트리밍 물량이 대폭 감소합니다.
2. **3-Stage 진정 파이프라인 병렬화 (`HY4_PP=1`, `HY4_PP_3STAGE=1`, `HY4_PIPE_BALANCE=1`)**:
   - CU 비율을 반영한 `balanced_3gpu_pipe_split`으로 PCIe Gen3 x4 헤드 카드(`GPU 0`, RX 6950 XT 80 CU)에 `512/512` 100% VRAM 상주 레이어를 확대 배치하고, `GPU 0 → GPU 1 → GPU 2` 3개 스테이지 스레드(`Thread A / B / C`)와 4-슬롯 비동기 호스트 준비(`pp.prep_crew`), 비동기 이벤트 핸드오프로 3개 GPU를 동시에 중첩 가동합니다.
3. **RDNA2 Infinity Cache 상주 슬라이스 융합 MoE MMQ & 네이티브 ISA 가속**:
   - `gate | up` 병합 MMQ + 레지스터/Infinity Cache 상주 SwiGLU + `down` 슬라이스 융합(`set_moe_mmq`)으로 중간 `sh16` GDDR6 왕복을 제거했습니다.
   - 어텐션 `v_dot2_f32_f16` 및 `IQ4_XS` 디코드 GEMV에 RDNA2 네이티브 1-사이클 `__builtin_amdgcn_perm`(`v_perm_b32`)과 `PAIR=true`(`RW=2`, 16-lane 서브블록 정렬), 단축 헤드 패킹(`mv_rows`)을 적용했습니다.
4. **제로카피 하이브리드 디코드(`HY4_FETCH=auto`, `HY4_FETCH_CACHE=0`) + Haswell SMT/2-토큰 AVX2 + 온라인 `HY4_HOT`**:
   - 추가 호스트 RAM(`0 GB`) 없이 `HY4_PSTREAM` 핀 버퍼를 공유하여 첫 기동 시 `lane` / `gpu` / `mix:K` 중 가장 빠른 모드를 자동 실측·기억합니다.
   - Haswell 10코어 CPU에서 코어 0을 GPU 제출 스레드 전용으로 비워두고 나머지 코어의 SMT 시블링을 활용(`HY4_CPU_SMT=auto`)하며, 2-토큰 검증 히트 시 `iq4xs_gu_avx2_2`로 가중치 언팩을 절반으로 줄입니다.
   - Greedy 디코드 시 `2.4 MB` FP32 로짓 D2H 복사를 생략하고 GPU `row_top` 8바이트 결과만 읽으며, `HY4_HOT_ONLINE=64`로 생성 도중에도 핫 전문가를 점진 스왑합니다.
5. **가용 메모리 기반 부분 Engram RAM 상주 (`HY4_EG_RAM=auto`) & 영구 캐시 (`/data/cache`)**:
   - `MemAvailable - 14 GiB` 예산 내에서 Engram 테이블 프리픽스와 `token_embd`를 익명 RAM에 적재하고, 모든 보정 결과·MTP `Q4_K` 캐시·`HY4_HOT` 프로필을 `/data/cache`에 영구 보존합니다.
6. **통합 256K 연속 아레나 KV & 즉시 양보 `HY4_PP` (`MAYA_HY4_PARALLEL=2`, `MAYA_HY4_KV_UNIFIED=auto`)**:
   - `MAYA_HY4_PARALLEL=2` 지정 시 기본적으로 단일 `max_ctx` Indexed KV 풀을 두 슬롯이 동적으로 나눠 쓰는 **통합 KV 아레나**가 활성화됩니다(예: 256K 풀을 `200K + 56K` 또는 `128K + 128K`로 공유, 독립 2슬롯 대비 **약 2.55 GB VRAM 회수** → 라우티드 전문가 상주율 상승).
   - 단일 요청(`concurrency=1`) 시 전체 프롬프트를 끊김 없이 3-Stage `HY4_PP` 풀 파이프라인으로 처리하고(이미지 포함 프롬프트도 3-Stage 파이프라인 및 비동기 준비 지원), 도중 2번째 요청이 도착하면 다음 청크 경계에서 즉시 양보해 인터리빙합니다.

---

## 2. Docker 이미지 빌드 (Build)

```bash
docker build \
  -f docker/Dockerfile.gfx1030 \
  --build-arg IMAGE_VERSION=1.2.8.5 \
  -t kimdictor/project-maya-gfx1030:v1.2.8.5 \
  -t kimdictor/project-maya-gfx1030:1.2.8.5 \
  -t kimdictor/project-maya-gfx1030:v1.2.8 \
  -t kimdictor/project-maya-gfx1030:latest \
  .
```

---

## 3. Unraid 권장 실행 구성 (`Hy4-Flash-Maya-L`, 3-GPU 80 GB + NVMe + 110 GiB RAM)

`v1.2.8.5`부터 최적 기본값이 엔트리포인트에 모두 내장되어 있으므로, 복잡한 튜닝 환경변수 없이 아래 필수 항목만 지정하는 것이 가장 깔끔하고 빠릅니다.

```bash
docker run -d --name maya --restart unless-stopped \
  --device=/dev/dri \
  --device=/dev/kfd \
  --group-add video \
  --group-add render \
  --ulimit memlock=-1:-1 \
  --ipc=host \
  --cap-add=IPC_LOCK \
  -p 8080:8080 \
  -v /path/to/gguf:/gguf:ro \
  -v /path/to/appdata/maya:/data:rw \
  -e TZ="Asia/Seoul" \
  -e MAYA_GGUF_DIR=/gguf/Hy4-Flash-Maya-L \
  -e MAYA_GPUS=0,1,2 \
  -e MAYA_CONTEXT=196608 \
  -e MAYA_HY4_DRAFTING=mtp \
  kimdictor/project-maya-gfx1030:latest
```

> **주의 (기존 템플릿 점검 포인트)**:
> - `MAYA_HY4_TP=2`는 **넣지 마세요** (미설정 시 자동으로 최적 `TP=0` 3-GPU 3-스테이지 파이프라인으로 동작합니다).
> - `HY4_PROF`는 **넣지 마세요** (디버그 이벤트 동기화로 파이프라인이 비활성화됩니다).
> - `MAYA_HY4_DRAFTING=mtp`를 지정하면 최초 부팅 시의 2-후보 드래프팅 비교까지 즉시 생략되어 첫 부팅부터 빠르게 기동됩니다 (`auto`로 두어도 첫 1회 측정 후 `/data/cache/hy4-drafting.txt`에 영구 기억됩니다).

---

## 4. 주요 환경변수 레퍼런스 (`entrypoint-gfx1030.sh`)

| 환경변수 | 기본값 (`v1.2.8.5`) | 설명 |
| :--- | :---: | :--- |
| `MAYA_GGUF_DIR` | (필수 또는 `MAYA_CONFIG`) | GGUF 모델 폴더 경로 (자동 인덱싱 후 `/data/pack/<tag>/maya-hy4` 생성) |
| `MAYA_GPUS` | `0,1` (3-GPU 시 `0,1,2`) | 사용할 GPU 인덱스 목록 |
| `MAYA_CONTEXT` | `32768` (권장 `196608`) | 최대 컨텍스트 길이 (`Hy4-Flash` 네이티브 최대 `196608`) |
| `MAYA_HY4_DRAFTING` | `auto` (빠른 부팅 `mtp`) | 드래프팅 모드 (`auto`, `mtp`, `off`, 단일 GPU 시 `dfly2`) |
| `MAYA_HY4_TP` | `auto` (`0` 선택됨) | 텐서 병렬 수 (PCIe Gen3 3-GPU에서는 미설정/`0` 권장) |
| `MAYA_HY4_KV` | (미설정 → 엔진 `auto`) | Latent KV 캐시 포맷 (`auto`, `q8`, `f16`) |
| `MAYA_HY4_PARALLEL` | `1` (동시 요청 시 `2`, 최대 `4`) | VRAM KV 슬롯 수 (`--parallel N`). `2` 설정 시 동시 요청 2개 인터리빙 서빙 활성화 |
| `MAYA_HY4_KV_UNIFIED` | `auto` (`parallel=2` 시 자동 `on`) | 단일 `max_ctx` Indexed KV 풀 동적 공유 (`auto`/`on`/`off`). `off` 시 독립 2배 풀 할당 |
| `MAYA_HY4_BAN_CJK` / `MAYA_GLM_BAN_CJK` | `off` (권장 `answer` 또는 `all`) | Hy4 / GLM-5.3 한자(CJK) 토큰 출력 원천 차단 (`answer`: 최종 답변만 차단 / `all`: 사고+답변 모두 차단, 속도 손실 0%) |
| `MAYA_CACHE_DIR` | `/data/cache` | 보정 결과·MTP `Q4_K` 가중치·`HY4_HOT` 프로필 영구 저장 경로 |
| `HY4_ATTN_SUB` | `512` | 프롬프트 어텐션·Engram 서브청크 행 수 (VRAM ~7.5 GB 절감, `0`=비활성) |
| `HY4_MTP_Q4K` | `1` | MTP 드래프트 전문가 및 드래프트 헤드 `Q4_K` 양자화 (`GPU 0` VRAM ~1.6 GB 절감) |
| `HY4_PP` / `HY4_PP_3STAGE` | `1` / `1` | 3-GPU 3-스테이지 프롬프트 파이프라인 및 비동기 핸드오프 |
| `HY4_PIPE_BALANCE` | `1` | CU 비율 및 PCIe 대역폭 인지 3-GPU 레이어 균형 분할 |
| `HY4_FETCH` / `HY4_FETCH_CACHE` | `auto` / `0` | `HY4_PSTREAM` 제로카피 공유 기반 하이브리드 PCIe/CPU 디코드 자동 보정 |
| `HY4_CPU_SMT` | `auto` | 소수 코어(<=12C) CPU 레인 SMT 시블링 스레드 확장 (`0`=물리 코어만) |
| `HY4_HOT` / `HY4_HOT_ONLINE` | `1` / `64` | 핫 전문가 VRAM 배치 학습 및 64 유지 토큰 주기 온라인 스왑 (`0`=요청 간만) |
| `HY4_EG_RAM` / `HY4_EG_POPULATE` | `auto` / `auto` | 가용 RAM 한도 내 Engram 익명 RAM 상주 및 테일 OS 페이지 캐시 예열 |
| `HY4_PSTREAM` / `HY4_LANE_RAM` | `1` / `1` | 제로카피 핀 익명 RAM 기반 프롬프트 전문가 스트리밍 및 CPU 레인 공유 |
| `HY4_EXPERT_MMQ` / `HY4_DENSE_MMQ` | `1` / `1` | RDNA2 `dp4a` 슬라이스 융합 MoE MMQ 및 Dense 프롬프트 MMQ |
| `HY4_ATTN_FDOT2` / `HY4_ATTN_FDOT2_DECODE` / `HY4_ATTN_64H` | `1` / `1` / `1` | RDNA2 `v_dot2_f32_f16` + 네이티브 `v_perm_b32` 어텐션 가속 |
