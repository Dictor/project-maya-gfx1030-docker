# 2× W6800 (64GB, HDD) · Hy4-Flash-Maya-M (`IQ3_XXS`) · `v1.1.69`

## 1. 그룹 사양 (하드웨어 · 양자화 · 런타임 버전)

| 항목 | 내용 |
| :--- | :--- |
| **문서 그룹** | Group `02` (포함 수행: Run `06`, Run `07`, Run `08`, Run `09`, Run `10`) |
| **모델** | `Hy4-Flash-Maya-M` |
| **양자화 / 가중치 규모** | `IQ3_XXS` (본체 68.4 GB + Engram 63.4 GB, 42L, 512 experts / top-16) |
| **런타임 버전** | `v1.1.69` (`9c9c6ae` → `77e56f4` → `939c1dd`) |
| **호스트 시스템** | Linux 호스트 · Intel Xeon E5-2666 v3 (Haswell, AVX2, 10C/20T) · 110 GiB DDR4 RAM |
| **GPU 토폴로지** | 2× AMD Radeon PRO W6800 (`gfx1030`, 32 GB × 2 = 64 GB VRAM, PCIe Gen3 x16) |
| **스토리지 / 메모리** | HDD (`HY4_EG_RAM=1`, `HY4_LANE_RAM=1`) |

## 2. 핵심 요약

- `Hy4-Flash-Maya-M (IQ3_XXS)`의 Dual W6800 최초 구동(`221.3 tok/s`)부터 2-GPU 청크 파이프라인(`HY4_PROMPT_PIPE=1`), RDNA2 MoE/Dense MMQ, `fdot2` 어텐션 적용까지의 실험 기록입니다.
- `HY4_SPARSE=1, HY4_IX_GEMM=16` 실험(Run 08)이 RDNA2에서 오히려 역효과(`554.1 → 407.1 tok/s`)를 냄을 실측으로 검증해 제외했습니다.
- `HY4_ATTN_FDOT2=1` + `HY4_DENSE_MMQ=1` + `HY4_PIPE_BALANCE=1` 조합(Run 09)으로 64K 프리필 **`625.5 tok/s`**에 도달한 뒤, `HY4_PROF=1` 정밀 계측(Run 10)으로 다음 단계 최적화 타깃을 도출했습니다.

## 3. 수행별 성능 비교 요약표

| Run | 일시 (KST) | 워크로드 / 주요 설정 | 프롬프트 (tok) | PP (tok/s) | TTFT | 생성 (tok) | TG (tok/s) | MTP 수락률 | Needle |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#06` | `2026-11-25 00:40` | 2× W6800 초기 구동 베이스라인 · 64K Needle | `64,713` | **221.3** | `292.50s` | `73` | **31.6** | `49 / 56 (87.5%)` | PASS (`MAYA-W6800-7109`) |
| `#07` | `2026-11-25 20:31` | 2× W6800 (`HY4_PROMPT_PIPE=1` + `HY4_EXPERT_MMQ=1`) · 64K Needle | `65,488` | **554.1** | `118.27s` | `73` | **26.9** | `50 / 54 (92.6%)` | PASS (`MAYA-W6800-4672`) |
| `#08` | `2026-11-25 23:52` | 2× W6800 (`HY4_SPARSE=1, HY4_IX_GEMM=16` 실험 — 역효과 확인) · 64K Needle | `65,566` | **407.1** | `161.17s` | `73` | **30.8** | `50 / 54 (92.6%)` | PASS (`MAYA-W6800-8003`) |
| `#09` | `2026-11-26 13:20` | 2× W6800 (`HY4_ATTN_FDOT2=1` + `HY4_DENSE_MMQ=1` + `PIPE_BALANCE=1`) · 64K Needle | `65,736` | **625.5** | `105.18s` | `73` | **29.1** | `51 / 52 (98.1%)` | PASS (`MAYA-W6800-4067`) |
| `#10` | `2026-11-26 14:36` | 2× W6800 (`HY4_PROF=1` 정밀 병목 프로파일링 런) · 64K Needle | `65,517` | **351.0** | `186.73s` | `73` | **29.6** | `50 / 53 (94.3%)` | PASS (`MAYA-W6800-9374`) |

---

## 4. 수행별 상세 기록 및 원본 로그

### Run `06` — 2× W6800 초기 구동 베이스라인 · 64K Needle (`2026-11-25 00:40:57 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1`, `MAYA_CONTEXT=196608`, `HY4_PROMPT_F16=1`, `HY4_EG_RAM=1`, `HY4_LANE_RAM=1`, `HY4_LOAD_SEQ=1` (파이프라인·MMQ 미적용)
- **벤치마크 스크립트**: `bench_64k_pp.py` (64K Needle-in-a-Haystack)
- `Hy4-Flash-Maya-M` 모델을 Dual W6800 (64 GB VRAM)에 최초 포팅해 구동한 기준 측정입니다.
- 직렬 레이어 실행 및 기본 MoE/어텐션 경로 상태여서 64K 프리필은 **221.3 tok/s** (`TTFT = 292.50 s`)에 머물렀으나, 활성 파라미터가 작아 64K 이후 디코드(TG)는 **31.6 tok/s**를 기록했습니다.
- 이 측정을 기점으로 2-GPU 청크 파이프라인(`HY4_PROMPT_PIPE`), RDNA2 MoE/Dense MMQ, `fdot2` 어텐션 최적화를 순차 도입했습니다.

<details>
<summary>Run 06 원본 측정 로그 펼치기</summary>

```text
Health: {'status': 'ok', 'max_context': 196608, 'model': 'hy4-flash', 'max_text_file': 786432, 'model_label': 'Hy4-Flash · Maya-XS', 'images': True, 'api_key': False, 'defaults': {'temperature': 0.9, 'top_p': 1.0, 'reasoning_effort': 'high'}, 'videos': False, 'version': '1.1.69', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'not available for this model'}, 'thinking_levels': ['none', 'high']} | Model: hy4-flash | MaxContext: 196608
Probe chunks=500 -> tokens=100970
Search lo=10 hi=500 mid=255 -> tokens=48905
Search lo=256 hi=500 mid=378 -> tokens=73897
Search lo=256 hi=377 mid=316 -> tokens=63220
Search lo=317 hi=377 mid=347 -> tokens=69223
Search lo=317 hi=346 mid=331 -> tokens=64937
Search lo=332 hi=346 mid=339 -> tokens=67730
Search lo=332 hi=338 mid=335 -> tokens=67407
Search lo=332 hi=334 mid=333 -> tokens=67142
Search lo=332 hi=332 mid=332 -> tokens=65062
Adjust+ chunks=333 -> tokens=67142
Adjust- chunks=330 -> tokens=64713
Selected chunks=330 -> tokenized prompt=64713 tokens (needle=MAYA-W6800-7109)
=== 64K BENCHMARK RESULT ===
{
  "target_tokens": 65536,
  "tokenized_prompt_tokens": 64713,
  "needle_code": "MAYA-W6800-7109",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": true,
  "ttft_s": 292.497,
  "total_wall_s": 294.807,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 64713,
    "completion_tokens": 73,
    "total_tokens": 64786,
    "prompt_tokens_details": {
      "cached_tokens": 15
    }
  },
  "timings": {
    "cache_n": 15,
    "prompt_n": 64698,
    "prompt_ms": 292413.1,
    "prompt_per_token_ms": 4.52,
    "prompt_per_second": 221.3,
    "predicted_n": 73,
    "predicted_ms": 2313.0,
    "predicted_per_token_ms": 31.685,
    "predicted_per_second": 31.6,
    "draft_n": 56,
    "draft_n_accepted": 49
  },
  "status_last_timings": {
    "cache_n": 15,
    "prompt_n": 64698,
    "prompt_ms": 292413.1,
    "prompt_per_token_ms": 4.52,
    "prompt_per_second": 221.3,
    "predicted_n": 73,
    "predicted_ms": 2313.0,
    "predicted_per_token_ms": 31.685,
    "predicted_per_second": 31.6,
    "draft_n": 56,
    "draft_n_accepted": 49,
    "at": 1795534857
  },
  "answer": "MAYA-W6800-7109",
  "reasoning_preview": "We need answer question. Need read docs carefully. Need find VERIFICATION_RECORD. Section 165 has \"[VERIFICATION_RECORD run=1795534559-6277] Bench verification code: MAYA-W6800-7109\". Need reply concisely exact code. Need ensure no extra. Final"
}
```

</details>

### Run `07` — 2× W6800 (`HY4_PROMPT_PIPE=1` + `HY4_EXPERT_MMQ=1`) · 64K Needle (`2026-11-25 20:31:07 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1`, `MAYA_CONTEXT=196608`, `HY4_PROMPT_PIPE=1` (2-GPU 청크 파이프라인), `HY4_EXPERT_MMQ=1` (RDNA2 `dp4a` MoE MMQ)
- **벤치마크 스크립트**: `bench_64k_pp.py` (64K Needle-in-a-Haystack)
- 2-GPU 청크 인터리빙 파이프라인(`HY4_PROMPT_PIPE=1`)과 RDNA2 `v_dot4_i32_i8` 기반 MoE MMQ 커널(`HY4_EXPERT_MMQ=1`)을 도입한 첫 측정입니다.
- 64K 프리필이 Run 06(`221.3 tok/s`) 대비 **2.50배**인 **554.1 tok/s** (`TTFT = 118.27 s`)로 급상승했습니다.

<details>
<summary>Run 07 원본 측정 로그 펼치기</summary>

```text
Health: {'status': 'ok', 'max_context': 196608, 'model': 'hy4-flash', 'max_text_file': 786432, 'model_label': 'Hy4-Flash · Maya-XS', 'images': True, 'api_key': False, 'defaults': {'temperature': 0.9, 'top_p': 1.0, 'reasoning_effort': 'high'}, 'videos': False, 'version': '1.1.69', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'not available for this model'}, 'thinking_levels': ['none', 'high']} | Model: hy4-flash | MaxContext: 196608
Probe chunks=500 -> tokens=96788
Search lo=10 hi=500 mid=255 -> tokens=49800
Search lo=256 hi=500 mid=378 -> tokens=74358
Search lo=256 hi=377 mid=316 -> tokens=60583
Search lo=317 hi=377 mid=347 -> tokens=67935
Search lo=317 hi=346 mid=331 -> tokens=63494
Search lo=332 hi=346 mid=339 -> tokens=66302
Search lo=332 hi=338 mid=335 -> tokens=65044
Search lo=336 hi=338 mid=337 -> tokens=66023
Search lo=336 hi=336 mid=336 -> tokens=65488
Selected chunks=336 -> tokenized prompt=65488 tokens (needle=MAYA-W6800-4672)
=== 64K BENCHMARK RESULT ===
{
  "target_tokens": 65536,
  "tokenized_prompt_tokens": 65488,
  "needle_code": "MAYA-W6800-4672",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": true,
  "ttft_s": 118.269,
  "total_wall_s": 120.979,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 65488,
    "completion_tokens": 73,
    "total_tokens": 65561,
    "prompt_tokens_details": {
      "cached_tokens": 3
    }
  },
  "timings": {
    "cache_n": 3,
    "prompt_n": 65485,
    "prompt_ms": 118185.7,
    "prompt_per_token_ms": 1.805,
    "prompt_per_second": 554.1,
    "predicted_n": 73,
    "predicted_ms": 2710.0,
    "predicted_per_token_ms": 37.123,
    "predicted_per_second": 26.9,
    "draft_n": 54,
    "draft_n_accepted": 50
  },
  "status_last_timings": {
    "cache_n": 3,
    "prompt_n": 65485,
    "prompt_ms": 118185.7,
    "prompt_per_token_ms": 1.805,
    "prompt_per_second": 554.1,
    "predicted_n": 73,
    "predicted_ms": 2710.0,
    "predicted_per_token_ms": 37.123,
    "predicted_per_second": 26.9,
    "draft_n": 54,
    "draft_n_accepted": 50,
    "at": 1795606267
  },
  "answer": "MAYA-W6800-4672",
  "reasoning_preview": "We need answer question. Need read docs carefully. Need find exact Bench verification code inside VERIFICATION_RECORD. In Section 168: \"[VERIFICATION_RECORD run=1795606143-6085] Bench verification code: MAYA-W6800-4672\". Need reply concisely exact code."
}
```

</details>

### Run `08` — 2× W6800 (`HY4_SPARSE=1, HY4_IX_GEMM=16` 실험 — 역효과 확인) · 64K Needle (`2026-11-25 23:52:00 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1`, `MAYA_CONTEXT=196608`, 사용자 실험 플래그 `HY4_SPARSE=1`, `HY4_IX_GEMM=16` 활성화
- **벤치마크 스크립트**: `bench_64k_pp.py` (64K Needle-in-a-Haystack)
- 실험적으로 `HY4_SPARSE=1` 및 낮은 `HY4_IX_GEMM=16` 임계값을 켰을 때의 영향도를 검증한 부정적 대조군(Negative Ablation) 측정입니다.
- RDNA2에서 작은 배치까지 역인덱스 rocBLAS GEMM/양자화 변환 경로로 우회하면서 커널 런치 및 변환 오버헤드가 급증해 64K 프리필이 `554.1 → 407.1 tok/s` (-26.5%)로 하락함을 확인하고 기본값에서 제외했습니다.

<details>
<summary>Run 08 원본 측정 로그 펼치기</summary>

```text
Health: {'status': 'ok', 'max_context': 196608, 'model': 'hy4-flash', 'max_text_file': 786432, 'model_label': 'Hy4-Flash · Maya-XS', 'images': True, 'api_key': False, 'defaults': {'temperature': 0.9, 'top_p': 1.0, 'reasoning_effort': 'high'}, 'videos': False, 'version': '1.1.69', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'not available for this model'}, 'thinking_levels': ['none', 'high']} | Model: hy4-flash | MaxContext: 196608
Probe chunks=500 -> tokens=100793
Search lo=10 hi=500 mid=255 -> tokens=55070
Search lo=256 hi=500 mid=378 -> tokens=77190
Search lo=256 hi=377 mid=316 -> tokens=68437
Search lo=256 hi=315 mid=285 -> tokens=63601
Search lo=286 hi=315 mid=300 -> tokens=65566
Search lo=286 hi=299 mid=292 -> tokens=64505
Search lo=293 hi=299 mid=296 -> tokens=64986
Search lo=297 hi=299 mid=298 -> tokens=65422
Search lo=299 hi=299 mid=299 -> tokens=65485
Selected chunks=300 -> tokenized prompt=65566 tokens (needle=MAYA-W6800-8003)
=== 64K BENCHMARK RESULT ===
{
  "target_tokens": 65536,
  "tokenized_prompt_tokens": 65566,
  "needle_code": "MAYA-W6800-8003",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": true,
  "ttft_s": 161.166,
  "total_wall_s": 163.537,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 65566,
    "completion_tokens": 73,
    "total_tokens": 65639,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 65566,
    "prompt_ms": 161066.7,
    "prompt_per_token_ms": 2.457,
    "prompt_per_second": 407.1,
    "predicted_n": 73,
    "predicted_ms": 2371.0,
    "predicted_per_token_ms": 32.479,
    "predicted_per_second": 30.8,
    "draft_n": 54,
    "draft_n_accepted": 50
  },
  "status_last_timings": {
    "cache_n": 0,
    "prompt_n": 65566,
    "prompt_ms": 161066.7,
    "prompt_per_token_ms": 2.457,
    "prompt_per_second": 407.1,
    "predicted_n": 73,
    "predicted_ms": 2371.0,
    "predicted_per_token_ms": 32.479,
    "predicted_per_second": 30.8,
    "draft_n": 54,
    "draft_n_accepted": 50,
    "at": 1795618320
  },
  "answer": "MAYA-W6800-8003",
  "reasoning_preview": "We need answer question. Need read docs carefully. Need find exact Bench verification code inside VERIFICATION_RECORD. Section 150 has [VERIFICATION_RECORD run=1795618153-5456] Bench verification code: MAYA-W6800-8003. Need reply concisely exact code. Need"
}
```

</details>

### Run `09` — 2× W6800 (`HY4_ATTN_FDOT2=1` + `HY4_DENSE_MMQ=1` + `PIPE_BALANCE=1`) · 64K Needle (`2026-11-26 13:20:57 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1`, `MAYA_CONTEXT=196608`, `HY4_ATTN_FDOT2=1`, `HY4_DENSE_MMQ=1`, `HY4_PIPE_BALANCE=1` (`HY4_SPARSE=0` 복원)
- **벤치마크 스크립트**: `bench_64k_pp.py` (64K Needle-in-a-Haystack)
- `v_dot2_f32_f16` 기반 어텐션(`HY4_ATTN_FDOT2=1`), Dense 프로젝션 MMQ(`HY4_DENSE_MMQ=1`), 그리고 2-GPU 파이프라인 균형 분할(`HY4_PIPE_BALANCE=1`)을 결합한 측정입니다.
- 64K 프리필이 **625.5 tok/s** (`TTFT = 105.18 s`)에 도달하며 Dual W6800에서 처음으로 600 tok/s 벽을 돌파했습니다 (MTP 수락 `51/52 = 98.1%`).

<details>
<summary>Run 09 원본 측정 로그 펼치기</summary>

```text
Health: {'status': 'ok', 'max_context': 196608, 'model': 'hy4-flash', 'max_text_file': 786432, 'model_label': 'Hy4-Flash · Maya-XS', 'images': True, 'api_key': False, 'defaults': {'temperature': 0.9, 'top_p': 1.0, 'reasoning_effort': 'high'}, 'videos': False, 'version': '1.1.69', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'not available for this model'}, 'thinking_levels': ['none', 'high']} | Model: hy4-flash | MaxContext: 196608
Probe chunks=500 -> tokens=97533
Search lo=10 hi=500 mid=255 -> tokens=51702
Search lo=256 hi=500 mid=378 -> tokens=76504
Search lo=256 hi=377 mid=316 -> tokens=63593
Search lo=317 hi=377 mid=347 -> tokens=71931
Search lo=317 hi=346 mid=331 -> tokens=66517
Search lo=317 hi=330 mid=323 -> tokens=64296
Search lo=324 hi=330 mid=327 -> tokens=65321
Search lo=328 hi=330 mid=329 -> tokens=65736
Search lo=328 hi=328 mid=328 -> tokens=65357
Adjust+ chunks=329 -> tokens=65736
Selected chunks=329 -> tokenized prompt=65736 tokens (needle=MAYA-W6800-4067)
=== 64K BENCHMARK RESULT ===
{
  "target_tokens": 65536,
  "tokenized_prompt_tokens": 65736,
  "needle_code": "MAYA-W6800-4067",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": true,
  "ttft_s": 105.183,
  "total_wall_s": 107.687,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 65736,
    "completion_tokens": 73,
    "total_tokens": 65809,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 65736,
    "prompt_ms": 105086.2,
    "prompt_per_token_ms": 1.599,
    "prompt_per_second": 625.5,
    "predicted_n": 73,
    "predicted_ms": 2504.4,
    "predicted_per_token_ms": 34.307,
    "predicted_per_second": 29.1,
    "draft_n": 52,
    "draft_n_accepted": 51
  },
  "status_last_timings": {
    "cache_n": 0,
    "prompt_n": 65736,
    "prompt_ms": 105086.2,
    "prompt_per_token_ms": 1.599,
    "prompt_per_second": 625.5,
    "predicted_n": 73,
    "predicted_ms": 2504.4,
    "predicted_per_token_ms": 34.307,
    "predicted_per_second": 29.1,
    "draft_n": 52,
    "draft_n_accepted": 51,
    "at": 1795666858
  },
  "answer": "MAYA-W6800-4067",
  "reasoning_preview": "We need answer question. Need read docs carefully. Need find exact Bench verification code inside VERIFICATION_RECORD. In Section 164: \"[VERIFICATION_RECORD run=1795666747-7368] Bench verification code: MAYA-W6800-4067\". Need reply concisely exact code."
}
```

</details>

### Run `10` — 2× W6800 (`HY4_PROF=1` 정밀 병목 프로파일링 런) · 64K Needle (`2026-11-26 14:36:50 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1`, `MAYA_CONTEXT=196608`, `HY4_PROF=1` (단계별 CUDA/HIP 이벤트 동기화 타이머 활성 → 파이프라인 자동 비활성)
- **벤치마크 스크립트**: `bench_64k_pp.py` (64K 서브시스템별 시간 분해 진단용)
- 추가 속도 개선 포인트를 찾기 위해 `HY4_PROF=1`을 켜고 서브커널별 소요 시간을 정밀 계측한 진단용 런입니다 (`HY4_PROF=1` 시 정확한 측정 위해 2-GPU 파이프라인은 비활성화됨).
- 계측 결과 비상주 MoE 스트리밍 직렬화 구간과 Haswell CPU 레인 스칼라 `IQ3_XXS` 디코드 병목이 식별되었으며, 이를 해결하기 위한 `HY4_STREAM_PIPE=1` 및 AVX2 벡터 내적 커널 구현(`v1.1.69.1`)의 근거가 되었습니다.

<details>
<summary>Run 10 원본 측정 로그 펼치기</summary>

```text
STATUS started: 1795671085 uptime_s: 133 requests: 0
Health: {'status': 'ok', 'max_context': 196608, 'model': 'hy4-flash', 'max_text_file': 786432, 'model_label': 'Hy4-Flash · Maya-XS', 'images': True, 'api_key': False, 'defaults': {'temperature': 0.9, 'top_p': 1.0, 'reasoning_effort': 'high'}, 'videos': False, 'version': '1.1.69', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'not available for this model'}, 'thinking_levels': ['none', 'high']} | Model: hy4-flash | MaxContext: 196608
Probe chunks=500 -> tokens=105786
Search lo=10 hi=500 mid=255 -> tokens=53165
Search lo=256 hi=500 mid=378 -> tokens=79473
Search lo=256 hi=377 mid=316 -> tokens=63080
Search lo=317 hi=377 mid=347 -> tokens=68027
Search lo=317 hi=346 mid=331 -> tokens=65404
Search lo=332 hi=346 mid=339 -> tokens=66354
Search lo=332 hi=338 mid=335 -> tokens=66000
Search lo=332 hi=334 mid=333 -> tokens=65708
Search lo=332 hi=332 mid=332 -> tokens=65517
Selected chunks=332 -> tokenized prompt=65517 tokens (needle=MAYA-W6800-9374)
=== 64K BENCHMARK RESULT ===
{
  "target_tokens": 65536,
  "tokenized_prompt_tokens": 65517,
  "needle_code": "MAYA-W6800-9374",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": true,
  "ttft_s": 186.732,
  "total_wall_s": 189.201,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 65517,
    "completion_tokens": 73,
    "total_tokens": 65590,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 65517,
    "prompt_ms": 186656.7,
    "prompt_per_token_ms": 2.849,
    "prompt_per_second": 351.0,
    "predicted_n": 73,
    "predicted_ms": 2468.7,
    "predicted_per_token_ms": 33.818,
    "predicted_per_second": 29.6,
    "draft_n": 53,
    "draft_n_accepted": 50
  },
  "status_last_timings": {
    "cache_n": 0,
    "prompt_n": 65517,
    "prompt_ms": 186656.7,
    "prompt_per_token_ms": 2.849,
    "prompt_per_second": 351.0,
    "predicted_n": 73,
    "predicted_ms": 2468.7,
    "predicted_per_token_ms": 33.818,
    "predicted_per_second": 29.6,
    "draft_n": 53,
    "draft_n_accepted": 50,
    "at": 1795671411
  },
  "answer": "MAYA-W6800-9374",
  "reasoning_preview": "We need answer question. Need read docs carefully. Need find exact Bench verification code inside VERIFICATION_RECORD. In Section 166: \"[VERIFICATION_RECORD run=1795671218-4506] Bench verification code: MAYA-W6800-9374\". Need reply concisely exact code."
}
```

</details>
