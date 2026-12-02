# 3-GPU (6950 XT + 2× W6800 = 80GB) · Hy4-Flash-Maya-L (`IQ4_XS`) · `v1.1.84.1`

## 1. 그룹 사양 (하드웨어 · 양자화 · 런타임 버전)

| 항목 | 내용 |
| :--- | :--- |
| **문서 그룹** | Group `05` (포함 수행: Run `25`, Run `26`, Run `27`) |
| **모델** | `Hy4-Flash-Maya-L` |
| **양자화 / 가중치 규모** | `IQ4_XS` (본체 89.5 GB + Engram 63.4 GB, 42L, 512 experts / top-16) |
| **런타임 버전** | `v1.1.84.1` (업스트림 `v1.1.84` 포팅 · `TP=2` vs `TP=0` 토폴로지 비교) |
| **호스트 시스템** | Linux 호스트 · Intel Xeon E5-2666 v3 (Haswell, AVX2, 10C/20T) · 110 GiB DDR4 RAM |
| **GPU 토폴로지** | AMD Radeon RX 6950 XT (16 GB, GPU 0, PCIe Gen3 x4) + 2× Radeon PRO W6800 (32 GB × 2, GPU 1·2, PCIe Gen3 x16) = 총 80 GB VRAM |
| **스토리지 / 메모리** | NVMe (`HY4_EG_RAM=0`, `HY4_LANE_RAM=1`) |

## 2. 핵심 요약

- 상위 체급 모델인 `Hy4-Flash-Maya-L (IQ4_XS, 89.5 GB)`을 3-GPU (80 GB VRAM)에 첫 적재하여 텐서 병렬(`TP=2`)과 레이어 분할(`TP=0`)의 특성을 대조한 기준 구간입니다.
- PCIe Gen3 환경에서 `TP=2`(Run 25·26)는 Dense 가중치 중복 적재(`vram_hit = 55.5%`)와 매 레이어 All-Reduce 병목으로 `PP = 299~302 tok/s`, `TG = 15.5~17.4 tok/s`에 머물렀습니다.
- `HY4_TP=0`(Run 27)으로 전환하자 `HY4_HOT` 실효 VRAM 히트율이 **`80.94%`**로 뛰며 TG가 **`29.7 tok/s`**(+91.6%), PP가 **`384.0 tok/s`**(+28.3%)로 상승했고, 업스트림 `HY4_PP`가 2-GPU 전용으로 묶여 있던 한계를 확인해 `v1.1.84.2`로 이어졌습니다.

## 3. 수행별 성능 비교 요약표

| Run | 일시 (KST) | 워크로드 / 주요 설정 | 프롬프트 (tok) | PP (tok/s) | TTFT | 생성 (tok) | TG (tok/s) | MTP 수락률 | Needle |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#25` | `2026-11-30 21:53` | 3-GPU (`v1.1.84.1`, `TP=2` 텐서 병렬 1차 측정) · 64K 벤치 | `65,231` | **301.7** | `217.26s` | `256` | **17.4** | `145 / 203 (71.4%)` | — |
| `#26` | `2026-11-30 22:16` | 3-GPU (`v1.1.84.1`, `TP=2` + Prometheus 텔레메트리 동시 계측) · 64K 벤치 | `65,231` | **299.4** | `218.04s` | `256` | **15.5** | `136 / 225 (60.4%)` | — |
| `#27` | `2026-11-30 22:35` | 3-GPU (`v1.1.84.1`, `HY4_TP=0` 3-GPU 레이어 분할 · `HY4_PP` 미작동) · 64K 벤치 | `65,231` | **384.0** | `170.03s` | `256` | **29.7** | `151 / 213 (70.9%)` | — |

---

## 4. 수행별 상세 기록 및 원본 로그

### Run `25` — 3-GPU (`v1.1.84.1`, `TP=2` 텐서 병렬 1차 측정) · 64K 벤치 (`2026-11-30 21:53:50 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1,2`, `MAYA_CONTEXT=196608`, `HY4_TP=auto` → W6800 2장 `TP=2` + RX 6950 XT Head/MTP (VRAM 전문가 상주율 55%)
- **벤치마크 스크립트**: `bench_64k.py` (65,231 프롬프트 토큰 / 256 생성 토큰)
- 더 큰 상위 모델인 `Hy4-Flash-Maya-L` (`IQ4_XS`, 89.5 GB)을 3-GPU (80 GB VRAM)에 첫 적재한 측정입니다.
- 업스트림 기본 `TP=2` 토폴로지가 선택되면서 Dense 가중치 중복 적재로 VRAM 전문가 비율이 55%로 낮아졌고, 매 레이어 PCIe Gen3 All-Reduce 동기화가 발생해 64K 프리필 **301.7 tok/s** (`TTFT = 217.26 s`), TG **17.4 tok/s**에 그쳤습니다.

<details>
<summary>Run 25 원본 측정 로그 펼치기</summary>

```text
[Calibrate] 10 paragraphs = 1176 prompt_tokens (~117.6 tok/para) -> using 557 paragraphs for ~64K
[Run] Sending ~64K prompt (337,685 chars), max_tokens=256 ...

================ 64K BENCHMARK RESULT ================
Prompt tokens     : 65231
Completion tokens : 256 (stream chunks: 254)
TTFT              : 217.26 s
Decode time       : 14.72 s (total 231.98 s)
Prompt (PP)       : 300.2 tok/s
Decode (TG)       : 17.32 tok/s
Server timings    : {"cache_n": 15, "prompt_n": 65216, "prompt_ms": 216171.7, "prompt_per_token_ms": 3.315, "prompt_per_second": 301.7, "predicted_n": 256, "predicted_ms": 14717.4, "predicted_per_token_ms": 57.49, "predicted_per_second": 17.4, "draft_n": 203, "draft_n_accepted": 145}
------------------------------------------------------
------------------------------------------------------
Output preview    : We need answer user asks: "Based on technical telemetry log above, write concise 200-word engineering summary covering observed throughput patterns, memory behavior, and scheduling trade-offs."  Need produce exactly? "concise 200-word engineering summary" likely around 200 words. Need parse log patt
```

</details>

### Run `26` — 3-GPU (`v1.1.84.1`, `TP=2` + Prometheus 텔레메트리 동시 계측) · 64K 벤치 (`2026-11-30 22:16:35 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1,2`, `MAYA_CONTEXT=196608`, `TP=2` (W6800×2 TP + 6950 XT Head/MTP)
- **벤치마크 스크립트**: `bench_64k.py` + Prometheus 및 `/metrics` 동시 프로파일링
- Run 25의 저속 원인을 규명하기 위해 Prometheus GPU/호스트 지표 및 Maya `/metrics`를 함께 수집한 2차 측정입니다 (`PP = 299.4 tok/s`, `TG = 15.5 tok/s`).
- 계측 결과 `vram_hit = 55.5%`에 불과했고, PCIe Gen3 환경에서는 `TP=2` 대신 `TP=0` 레이어 분할로 VRAM 복제를 제거하고 3-GPU 2-스테이지 파이프라인(`HY4_PP`)을 살리는 것이 훨씬 유리하다는 결론을 얻었습니다.

<details>
<summary>Run 26 원본 측정 로그 펼치기</summary>

```text
[Calibrate] 10 paragraphs = 1176 prompt_tokens (~117.6 tok/para) -> using 557 paragraphs for ~64K
[Run] Sending ~64K prompt (337,685 chars), max_tokens=256 ...

================ 64K BENCHMARK RESULT ================
Prompt tokens     : 65231
Completion tokens : 256 (stream chunks: 254)
TTFT              : 218.04 s
Decode time       : 16.54 s (total 234.58 s)
Prompt (PP)       : 299.2 tok/s
Decode (TG)       : 15.42 tok/s
Server timings    : {"cache_n": 15, "prompt_n": 65216, "prompt_ms": 217832.5, "prompt_per_token_ms": 3.34, "prompt_per_second": 299.4, "predicted_n": 256, "predicted_ms": 16538.3, "predicted_per_token_ms": 64.603, "predicted_per_second": 15.5, "draft_n": 225, "draft_n_accepted": 136}
------------------------------------------------------
------------------------------------------------------
Output preview    : We need answer user asks: "Based on technical telemetry log above, write concise 200-word engineering summary covering observed throughput patterns, memory behavior, and scheduling trade-offs."  Need produce exactly? "concise 200-word engineering summary" likely around 200 words. Need parse log patt
```

</details>

### Run `27` — 3-GPU (`v1.1.84.1`, `HY4_TP=0` 3-GPU 레이어 분할 · `HY4_PP` 미작동) · 64K 벤치 (`2026-11-30 22:35:03 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1,2`, `MAYA_CONTEXT=196608`, `HY4_TP=0` (`GPU0:0-3 / GPU1:4-21 / GPU2:22-41`, VRAM 전문가 61%, `HY4_PP: off`)
- **벤치마크 스크립트**: `bench_64k.py` (65,231 프롬프트 토큰 / 256 생성 토큰)
- `HY4_TP=0` 전환만으로 VRAM 전문가 상주율이 `55% → 61%`로 증가하고 `HY4_HOT` 실효 히트율이 `55.5% → 80.94%`로 뛰면서, 64K 디코드(TG)가 `15.5 → 29.7 tok/s` (+91.6%), 프리필이 `299.4 → 384.0 tok/s` (+28.3%)로 개선되었습니다.
- 다만 업스트림 `HY4_PP`가 정확히 2-GPU일 때만 켜지도록 하드코딩(`not two layer GPUs`)되어 3-GPU에서는 직렬 실행되었고, 이를 해결하기 위해 3-GPU 2-스테이지 `HY4_PP` 확장(`v1.1.84.2`)을 구현했습니다.

<details>
<summary>Run 27 원본 측정 로그 펼치기</summary>

```text
[Calibrate] 10 paragraphs = 1176 prompt_tokens (~117.6 tok/para) -> using 557 paragraphs for ~64K
[Run] Sending ~64K prompt (337,685 chars), max_tokens=256 ...

================ 64K BENCHMARK RESULT ================
Prompt tokens     : 65231
Completion tokens : 256 (stream chunks: 255)
TTFT              : 170.03 s
Decode time       : 8.64 s (total 178.67 s)
Prompt (PP)       : 383.6 tok/s
Decode (TG)       : 29.52 tok/s
Server timings    : {"cache_n": 15, "prompt_n": 65216, "prompt_ms": 169827.8, "prompt_per_token_ms": 2.604, "prompt_per_second": 384.0, "predicted_n": 256, "predicted_ms": 8632.3, "predicted_per_token_ms": 33.72, "predicted_per_second": 29.7, "draft_n": 213, "draft_n_accepted": 151}
------------------------------------------------------
------------------------------------------------------
Output preview    : We need answer user asks: "Based on technical telemetry log above, write concise 200-word engineering summary covering observed throughput patterns, memory behavior, and scheduling trade-offs."  Need produce exactly? "concise 200-word engineering summary" likely around 200 words. Need parse log patt
```

</details>
