# 3-GPU (6950 XT + 2× W6800 = 80GB) · Hy4-Flash-Maya-L (`IQ4_XS`) · `v1.1.84.2`

## 1. 그룹 사양 (하드웨어 · 양자화 · 런타임 버전)

| 항목 | 내용 |
| :--- | :--- |
| **문서 그룹** | Group `06` (포함 수행: Run `28`) |
| **모델** | `Hy4-Flash-Maya-L` |
| **양자화 / 가중치 규모** | `IQ4_XS` (본체 89.5 GB + Engram 63.4 GB) |
| **런타임 버전** | `v1.1.84.2` (3-GPU 2-Stage `HY4_PP` 파이프라인 + 비전 VRAM 대여) |
| **호스트 시스템** | Linux 호스트 · Intel Xeon E5-2666 v3 (Haswell, AVX2, 10C/20T) · 110 GiB DDR4 RAM |
| **GPU 토폴로지** | AMD Radeon RX 6950 XT (16 GB, GPU 0, PCIe Gen3 x4) + 2× Radeon PRO W6800 (32 GB × 2, GPU 1·2, PCIe Gen3 x16) = 총 80 GB VRAM |
| **스토리지 / 메모리** | NVMe (`HY4_EG_RAM=0`, `HY4_LANE_RAM=1`) |

## 2. 핵심 요약

- `HY4_TP=0`을 기본값으로 전환하고 3-GPU에서도 2-스테이지 청크 파이프라인(`Stage 0 = GPU 0+1`, `Stage 1 = GPU 2`)이 동작하도록 확장한 `v1.1.84.2` 검증 측정입니다.
- 실시간 Prometheus 지표에서 W6800 2장 동시 풀가동(`166W / 173W`)이 확인되었으며, 64K 프리필이 `384.0 → 619.3 tok/s` (**+61.3%**, `TTFT = 105.49 s`)로 도약했습니다.

## 3. 수행별 성능 비교 요약표

| Run | 일시 (KST) | 워크로드 / 주요 설정 | 프롬프트 (tok) | PP (tok/s) | TTFT | 생성 (tok) | TG (tok/s) | MTP 수락률 | Needle |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#28` | `2026-11-30 23:43` | 3-GPU (`v1.1.84.2`, 3-GPU 2-Stage `HY4_PP` 활성화) · 64K 벤치 | `65,231` | **619.3** | `105.49s` | `256` | **27.9** | `149 / 216 (69.0%)` | — |

---

## 4. 수행별 상세 기록 및 원본 로그

### Run `28` — 3-GPU (`v1.1.84.2`, 3-GPU 2-Stage `HY4_PP` 활성화) · 64K 벤치 (`2026-11-30 23:43:37 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1,2`, `MAYA_CONTEXT=196608`, `HY4_TP=0` 기본값, `PP: on (stage 0 = GPU 0+1 layers 0-21, stage 1 = GPU 2 layers 22-41)`
- **벤치마크 스크립트**: `bench_64k.py` + 실시간 Prometheus GPU 전력/가동률 확인
- 3-GPU 2-스테이지 `HY4_PP` 파이프라인이 정상 가동되면서 W6800 두 장이 동시에 풀로드(`GPU 1 = 90% / 166W`, `GPU 2 = 99% / 173W`)로 동작했습니다.
- 64K 프리필이 `384.0 → 619.3 tok/s` (**+61.3%**, `TTFT = 169.8 s → 105.49 s`)로 급상승했고, 생성 출력 프리뷰도 직렬 실행(Run 27)과 100% 동일했습니다 (`vram_hit = 81.61%`, `TG = 27.9 tok/s`).

<details>
<summary>Run 28 원본 측정 로그 펼치기</summary>

```text
[Calibrate] 10 paragraphs = 1176 prompt_tokens (~117.6 tok/para) -> using 557 paragraphs for ~64K
[Run] Sending ~64K prompt (337,685 chars), max_tokens=256 ...

================ 64K BENCHMARK RESULT ================
Prompt tokens     : 65231
Completion tokens : 256 (stream chunks: 255)
TTFT              : 105.49 s
Decode time       : 9.18 s (total 114.68 s)
Prompt (PP)       : 618.3 tok/s
Decode (TG)       : 27.77 tok/s
Server timings    : {"cache_n": 15, "prompt_n": 65216, "prompt_ms": 105301.0, "prompt_per_token_ms": 1.615, "prompt_per_second": 619.3, "predicted_n": 256, "predicted_ms": 9179.4, "predicted_per_token_ms": 35.857, "predicted_per_second": 27.9, "draft_n": 216, "draft_n_accepted": 149}
------------------------------------------------------
------------------------------------------------------
Output preview    : We need answer user asks: "Based on technical telemetry log above, write concise 200-word engineering summary covering observed throughput patterns, memory behavior, and scheduling trade-offs."  Need produce exactly? "concise 200-word engineering summary" likely around 200 words. Need parse log patt
```

</details>
