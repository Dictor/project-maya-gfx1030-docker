# AMD RDNA2 (`gfx1030`) 벤치마크 아카이브 (`rdna2_benchmark`)

Intel Xeon E5-2666 v3 (Haswell 10C/20T · 110 GiB DDR4 RAM) Linux 호스트의 **AMD RDNA2 (`gfx1030`) 멀티-GPU 환경**에서 수행된 총 39회의 실측 벤치마크를 **하드웨어 토폴로지 · 모델/양자화 · 런타임 버전 기준 9개 문서**로 정리한 아카이브입니다.

## 버전 · 하드웨어 · 양자화별 문서 목록

| # | 하드웨어 구성 | 모델 | 양자화 | 런타임 버전 | 포함 수행 | 최고 장문 PP | 최고 TG | 상세 문서 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `01` | 2× W6800 (64 GB) + HDD | `GLM-5.3-Flash-Maya-M` | `IQ2_S` 패키지 | `v1.1.69` | Run `01`~`05` (5회) | **568.9 tok/s** | **26.7 tok/s** | [01_2xW6800_glm53f-maya-m-iq2s_v1.1.69.md](./01_2xW6800_glm53f-maya-m-iq2s_v1.1.69.md) |
| `02` | 2× W6800 (64 GB) + HDD | `Hy4-Flash-Maya-M` | `IQ3_XXS` | `v1.1.69` | Run `06`~`10` (5회) | **625.5 tok/s** | **31.6 tok/s** | [02_2xW6800_hy4f-maya-m-iq3xxs_v1.1.69.md](./02_2xW6800_hy4f-maya-m-iq3xxs_v1.1.69.md) |
| `03` | 2× W6800 (64 GB) + HDD | `Hy4-Flash-Maya-M` | `IQ3_XXS` | `v1.1.69.1` | Run `11`~`14` (4회) | **704.1 tok/s** | **41.2 tok/s** | [03_2xW6800_hy4f-maya-m-iq3xxs_v1.1.69.1.md](./03_2xW6800_hy4f-maya-m-iq3xxs_v1.1.69.1.md) |
| `04` | RX 6950 XT + 2× W6800 (80 GB) + NVMe | `GLM-5.3-Flash-Maya-M` | `IQ2_S` 패키지 | `v1.1.69.2` | Run `15`~`24` (10회) | **706.8 tok/s** | **32.3 tok/s** | [04_3gpu-80g_glm53f-maya-m-iq2s_v1.1.69.2.md](./04_3gpu-80g_glm53f-maya-m-iq2s_v1.1.69.2.md) |
| `05` | RX 6950 XT + 2× W6800 (80 GB) + NVMe | `Hy4-Flash-Maya-L` | `IQ4_XS` | `v1.1.84.1` | Run `25`~`27` (3회) | **384.0 tok/s** | **29.7 tok/s** | [05_3gpu-80g_hy4f-maya-l-iq4xs_v1.1.84.1.md](./05_3gpu-80g_hy4f-maya-l-iq4xs_v1.1.84.1.md) |
| `06` | RX 6950 XT + 2× W6800 (80 GB) + NVMe | `Hy4-Flash-Maya-L` | `IQ4_XS` | `v1.1.84.2` | Run `28` (1회) | **619.3 tok/s** | **27.9 tok/s** | [06_3gpu-80g_hy4f-maya-l-iq4xs_v1.1.84.2.md](./06_3gpu-80g_hy4f-maya-l-iq4xs_v1.1.84.2.md) |
| `07` | RX 6950 XT + 2× W6800 (80 GB) + NVMe | `Hy4-Flash-Maya-L` | `IQ4_XS` | `v1.1.84.3` | Run `29`~`31` (3회) | **726.3 tok/s** | **47.4 tok/s** | [07_3gpu-80g_hy4f-maya-l-iq4xs_v1.1.84.3.md](./07_3gpu-80g_hy4f-maya-l-iq4xs_v1.1.84.3.md) |
| `08` | RX 6950 XT + 2× W6800 (80 GB) + NVMe | `Hy4-Flash-Maya-L` | `IQ4_XS` | `v1.1.84.4` | Run `32`~`34` (3회) | **743.6 tok/s** | **48.8 tok/s** | [08_3gpu-80g_hy4f-maya-l-iq4xs_v1.1.84.4.md](./08_3gpu-80g_hy4f-maya-l-iq4xs_v1.1.84.4.md) |
| `09` | RX 6950 XT + 2× W6800 (80 GB) + NVMe | `Hy4-Flash-Maya-L` | `IQ4_XS` | `v1.1.84.6` | Run `35`~`39` (5회) | **868.7 tok/s** | **47.2 / 46.3 tok/s** | [09_3gpu-80g_hy4f-maya-l-iq4xs_v1.1.84.6.md](./09_3gpu-80g_hy4f-maya-l-iq4xs_v1.1.84.6.md) |

## 주요 마일스톤 요약

- **2× W6800 (64 GB VRAM) + `GLM-5.3-Flash-Maya-M (IQ2_S)` (`v1.1.69`)**: 64K 프리필 `381.6 → 568.9 tok/s` (+49.1%), 192K 컨텍스트 Cold 부팅 첫 요청 `538.0 tok/s`, 64K TG `26.7 tok/s`.
- **2× W6800 (64 GB VRAM) + `Hy4-Flash-Maya-M (IQ3_XXS)` (`v1.1.69` → `v1.1.69.1`)**: 2-GPU 파이프라인, RDNA2 MMQ/`fdot2`, `HY4_STREAM_PIPE`, AVX2 `IQ3_XXS` 적용으로 64K 프리필 `221.3 → 704.1 tok/s` (**3.18×**), 64K TG `41.2 tok/s`, Short TG `32.2 tok/s`.
- **3-GPU (RX 6950 XT + 2× W6800 = 80 GB VRAM) + `GLM-5.3-Flash-Maya-M (IQ2_S)` (`v1.1.69.2`)**: 64K PP `688.1 tok/s`, **128K PP `706.8 tok/s`**, **190K PP `680.8 tok/s`**, 64K 2-턴 캐시 재사용 시 `TTFT = 2.071 s` (46.4× 단축) 및 TG `32.3 tok/s`.
- **3-GPU (RX 6950 XT + 2× W6800 = 80 GB VRAM) + `Hy4-Flash-Maya-L (IQ4_XS)` (`v1.1.84.1` → `v1.1.84.6`)**: `HY4_ATTN_SUB=512` 프롬프트 버퍼 다이어트(`14.65 → 6.48 GB`) + `HY4_MTP_Q4K=1`(`74.3%` VRAM 전문가 상주) + 진정 3-Stage `HY4_PP` + 슬라이스 융합 `set_moe_mmq` + RDNA2 `v_perm_b32` + 온라인 `HY4_HOT`(`vram_hit 96.77%`) 결합으로 **64K 표준 PP `868.7 tok/s` (`TTFT = 75.26 s`)**, **64K Needle PP `820.8 tok/s` (`TTFT = 79.99 s`)**, **Short TG `46.3 tok/s`**, **64K 256-tok TG `43.1 tok/s`**, **64K Needle TG `47.2 tok/s`** 달성.
