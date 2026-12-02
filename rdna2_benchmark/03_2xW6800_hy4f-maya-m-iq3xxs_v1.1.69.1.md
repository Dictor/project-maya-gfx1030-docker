# 2× W6800 (64GB, HDD) · Hy4-Flash-Maya-M (`IQ3_XXS`) · `v1.1.69.1`

## 1. 그룹 사양 (하드웨어 · 양자화 · 런타임 버전)

| 항목 | 내용 |
| :--- | :--- |
| **문서 그룹** | Group `03` (포함 수행: Run `11`, Run `12`, Run `13`, Run `14`) |
| **모델** | `Hy4-Flash-Maya-M` |
| **양자화 / 가중치 규모** | `IQ3_XXS` (본체 68.4 GB + Engram 63.4 GB) |
| **런타임 버전** | `v1.1.69.1` (`516b96b` — `HY4_STREAM_PIPE=1` + Haswell AVX2 `IQ3_XXS`) |
| **호스트 시스템** | Linux 호스트 · Intel Xeon E5-2666 v3 (Haswell, AVX2, 10C/20T) · 110 GiB DDR4 RAM |
| **GPU 토폴로지** | 2× AMD Radeon PRO W6800 (`gfx1030`, 32 GB × 2 = 64 GB VRAM, PCIe Gen3 x16) |
| **스토리지 / 메모리** | HDD (`HY4_EG_RAM=1`, `HY4_LANE_RAM=1`) |

## 2. 핵심 요약

- 비상주 MoE 스트리밍 파이프라인(`HY4_STREAM_PIPE=1`)과 Xeon E5-2666 v3 Haswell용 AVX2 `IQ3_XXS` CPU 레인 커널을 적용한 `v1.1.69.1` 측정입니다.
- 초기 배포 직후 컨테이너 템플릿에 남아 있던 `HY4_PROF=1` 진단 환경변수(Run 11·12)를 제거한 뒤(Run 13·14), 2× W6800 환경 최종 성능인 **64K PP `704.1 tok/s` (`TTFT = 93.16 s`)**, **64K TG `41.2 tok/s`**, **Short TG `32.2 tok/s`**를 달성했습니다.

## 3. 수행별 성능 비교 요약표

| Run | 일시 (KST) | 워크로드 / 주요 설정 | 프롬프트 (tok) | PP (tok/s) | TTFT | 생성 (tok) | TG (tok/s) | MTP 수락률 | Needle |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#11` | `2026-11-26 16:37` | 2× W6800 (`v1.1.69.1`, 컨테이너 `HY4_PROF` 잔류 상태) · 51K Needle | `51,238` | **327.7** | `156.45s` | `73` | **36.6** | `51 / 55 (92.7%)` | PASS (`MAYA-W6800-9305`) |
| `#12` | `2026-11-26 16:38` | 2× W6800 (`v1.1.69.1`, 컨테이너 `HY4_PROF` 잔류 상태) · Short TG | `58` | **59.3** | `1.02s` | `256` | **26.9** | `158 / 205 (77.1%)` | — |
| `#13` | `2026-11-26 17:35` | 2× W6800 (`v1.1.69.1` Clean: `HY4_STREAM_PIPE=1` + AVX2 `IQ3_XXS`) · 64K Needle | `65,536` | **704.1** | `93.16s` | `73` | **41.2** | `51 / 64 (79.7%)` | PASS (`MAYA-W6800-7468`) |
| `#14` | `2026-11-26 17:35` | 2× W6800 (`v1.1.69.1` Clean: AVX2 `IQ3_XXS`) · Short TG | `58` | **108.9** | `0.57s` | `256` | **32.2** | `139 / 224 (62.1%)` | — |

---

## 4. 수행별 상세 기록 및 원본 로그

### Run `11` — 2× W6800 (`v1.1.69.1`, 컨테이너 `HY4_PROF` 잔류 상태) · 51K Needle (`2026-11-26 16:37:41 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1`, `MAYA_CONTEXT=196608` (컨테이너 환경변수에 이전 진단용 `HY4_PROF=1`이 남아 파이프라인 비활성 상태로 실행됨)
- **벤치마크 스크립트**: `bench_64k_pp.py` (51,238 토큰 Needle-in-a-Haystack)
- `v1.1.69.1` 이미지를 배포했으나 컨테이너 템플릿에 `HY4_PROF=1`이 잔류해 2-GPU 파이프라인이 꺼진 상태로 측정된 런입니다 (`PP = 327.7 tok/s`).
- 반면 Haswell AVX2 `IQ3_XXS` CPU 레인 최적화는 정상 작동하여 긴 컨텍스트 디코드(TG)가 `29.6 → 36.6 tok/s` (+23.6%)로 즉시 상승한 것이 확인되었습니다.

<details>
<summary>Run 11 원본 측정 로그 펼치기</summary>

```text
STATUS started: 1795678363 uptime_s: 136 requests: 0
Health: {'status': 'ok', 'max_context': 196608, 'model': 'hy4-flash', 'max_text_file': 786432, 'model_label': 'Hy4-Flash · Maya-XS', 'images': True, 'api_key': False, 'defaults': {'temperature': 0.9, 'top_p': 1.0, 'reasoning_effort': 'high'}, 'videos': False, 'version': '1.1.69', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'not available for this model'}, 'thinking_levels': ['none', 'high']} | Model: hy4-flash | MaxContext: 196608
Probe chunks=500 -> tokens=130075
Search lo=10 hi=500 mid=255 -> tokens=49618
Search lo=256 hi=500 mid=378 -> tokens=103814
Search lo=256 hi=377 mid=316 -> tokens=89840
Search lo=256 hi=315 mid=285 -> tokens=85430
Search lo=256 hi=284 mid=270 -> tokens=51432
Search lo=271 hi=284 mid=277 -> tokens=52513
Search lo=278 hi=284 mid=281 -> tokens=84446
Search lo=278 hi=280 mid=279 -> tokens=54194
Search lo=280 hi=280 mid=280 -> tokens=84241
Adjust+ chunks=308 -> tokens=88922
Adjust- chunks=268 -> tokens=51238
Selected chunks=268 -> tokenized prompt=51238 tokens (needle=MAYA-W6800-9305)
=== 64K BENCHMARK RESULT ===
{
  "target_tokens": 65536,
  "tokenized_prompt_tokens": 51238,
  "needle_code": "MAYA-W6800-9305",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": true,
  "ttft_s": 156.448,
  "total_wall_s": 158.444,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 51238,
    "completion_tokens": 73,
    "total_tokens": 51311,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 51238,
    "prompt_ms": 156376.1,
    "prompt_per_token_ms": 3.052,
    "prompt_per_second": 327.7,
    "predicted_n": 73,
    "predicted_ms": 1994.8,
    "predicted_per_token_ms": 27.326,
    "predicted_per_second": 36.6,
    "draft_n": 55,
    "draft_n_accepted": 51
  },
  "status_last_timings": {
    "cache_n": 0,
    "prompt_n": 51238,
    "prompt_ms": 156376.1,
    "prompt_per_token_ms": 3.052,
    "prompt_per_second": 327.7,
    "predicted_n": 73,
    "predicted_ms": 1994.8,
    "predicted_per_token_ms": 27.326,
    "predicted_per_second": 36.6,
    "draft_n": 55,
    "draft_n_accepted": 51,
    "at": 1795678662
  },
  "answer": "MAYA-W6800-9305",
  "reasoning_preview": "We need answer question. Need read docs carefully. Need find exact Bench verification code inside VERIFICATION_RECORD. In Section 134: \"[VERIFICATION_RECORD run=1795678498-1046] Bench verification code: MAYA-W6800-9305\". Need reply concisely exact code."
}
```

</details>

### Run `12` — 2× W6800 (`v1.1.69.1`, 컨테이너 `HY4_PROF` 잔류 상태) · Short TG (`2026-11-26 16:38:11 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1`, `MAYA_CONTEXT=196608` (`HY4_PROF=1` 동기화 오버헤드 잔류 상태)
- **벤치마크 스크립트**: `bench_short_tg.py` (58 프롬프트 토큰 / 256 생성 토큰 Short TG)
- Run 11 직후 수행한 짧은 프롬프트(58 토큰) 256 토큰 연속 생성 측정입니다.
- `HY4_PROF=1`의 매 레이어 `hipEventSynchronize` 오버헤드가 디코드 스텝마다 개입하여 Short TG가 **26.9 tok/s**에 제한되었고, 즉시 `HY4_PROF` 제거 후 재기동(Run 13·14)을 진행했습니다.

<details>
<summary>Run 12 원본 측정 로그 펼치기</summary>

```text
=== SHORT PROMPT TG RESULT ===
{
  "model": "hy4-flash",
  "ttft_s": 1.016,
  "wall_s": 10.55,
  "finish_reason": "length",
  "usage": {
    "prompt_tokens": 58,
    "completion_tokens": 256,
    "total_tokens": 314,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 58,
    "prompt_ms": 977.9,
    "prompt_per_token_ms": 16.86,
    "prompt_per_second": 59.3,
    "predicted_n": 256,
    "predicted_ms": 9533.9,
    "predicted_per_token_ms": 37.242,
    "predicted_per_second": 26.9,
    "draft_n": 205,
    "draft_n_accepted": 158
  },
  "last_timings": {
    "cache_n": 0,
    "prompt_n": 58,
    "prompt_ms": 977.9,
    "prompt_per_token_ms": 16.86,
    "prompt_per_second": 59.3,
    "predicted_n": 256,
    "predicted_ms": 9533.9,
    "predicted_per_token_ms": 37.242,
    "predicted_per_second": 26.9,
    "draft_n": 205,
    "draft_n_accepted": 158,
    "at": 1795678692
  },
  "answer_len": 485,
  "reasoning_len": 588
}
```

</details>

### Run `13` — 2× W6800 (`v1.1.69.1` Clean: `HY4_STREAM_PIPE=1` + AVX2 `IQ3_XXS`) · 64K Needle (`2026-11-26 17:35:12 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1`, `MAYA_CONTEXT=196608`, `HY4_STREAM_PIPE=1`, `HY4_ATTN_FDOT2=1`, `HY4_ATTN_64H=1`, `HY4_EXPERT_MMQ=1`, `HY4_DENSE_MMQ=1`, `HY4_PIPE_BALANCE=1` (`HY4_PROF` 제거)
- **벤치마크 스크립트**: `bench_64k_pp.py` (정확히 65,536 토큰 Needle-in-a-Haystack)
- Dual W6800 (64 GB VRAM) 환경에서 `Hy4-Flash-Maya-M`의 최종 완성 성능을 기록한 측정입니다.
- 65,536 토큰 프리필 **704.1 tok/s** (`TTFT = 93.16 s`, 초기 Run 06 `221.3 tok/s` 대비 **3.18배**), 64K 컨텍스트 이후 디코드 **41.2 tok/s**를 달성하며 Needle(`MAYA-W6800-7468`) 검증을 통과했습니다.

<details>
<summary>Run 13 원본 측정 로그 펼치기</summary>

```text
STATUS started: 1795681899 uptime_s: 115 requests: 0
Health: {'status': 'ok', 'max_context': 196608, 'model': 'hy4-flash', 'max_text_file': 786432, 'model_label': 'Hy4-Flash · Maya-XS', 'images': True, 'api_key': False, 'defaults': {'temperature': 0.9, 'top_p': 1.0, 'reasoning_effort': 'high'}, 'videos': False, 'version': '1.1.69', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'not available for this model'}, 'thinking_levels': ['none', 'high']} | Model: hy4-flash | MaxContext: 196608
Probe chunks=500 -> tokens=73410
Search lo=10 hi=500 mid=255 -> tokens=38464
Search lo=256 hi=500 mid=378 -> tokens=56163
Search lo=379 hi=500 mid=439 -> tokens=63935
Search lo=440 hi=500 mid=470 -> tokens=69282
Search lo=440 hi=469 mid=454 -> tokens=66855
Search lo=440 hi=453 mid=446 -> tokens=65124
Search lo=447 hi=453 mid=450 -> tokens=66230
Search lo=447 hi=449 mid=448 -> tokens=65478
Search lo=449 hi=449 mid=449 -> tokens=65536
Selected chunks=449 -> tokenized prompt=65536 tokens (needle=MAYA-W6800-7468)
=== 64K BENCHMARK RESULT ===
{
  "target_tokens": 65536,
  "tokenized_prompt_tokens": 65536,
  "needle_code": "MAYA-W6800-7468",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": false,
  "ttft_s": 93.164,
  "total_wall_s": 94.934,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 65536,
    "completion_tokens": 73,
    "total_tokens": 65609,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 65536,
    "prompt_ms": 93075.9,
    "prompt_per_token_ms": 1.42,
    "prompt_per_second": 704.1,
    "predicted_n": 73,
    "predicted_ms": 1772.2,
    "predicted_per_token_ms": 24.277,
    "predicted_per_second": 41.2,
    "draft_n": 64,
    "draft_n_accepted": 51
  },
  "status_last_timings": {
    "cache_n": 0,
    "prompt_n": 65536,
    "prompt_ms": 93075.9,
    "prompt_per_token_ms": 1.42,
    "prompt_per_second": 704.1,
    "predicted_n": 73,
    "predicted_ms": 1772.2,
    "predicted_per_token_ms": 24.277,
    "predicted_per_second": 41.2,
    "draft_n": 64,
    "draft_n_accepted": 51,
    "at": 1795682113
  },
  "answer": "MAYA-W6800-7468",
  "reasoning_preview": "We need answer question: \"What is the exact Bench verification code inside VERIFICATION_RECORD? Reply concisely with that exact code.\"\n\nNeed inspect provided docs. Need find VERIFICATION_RECORD. Section 224 says:\n[VERIFICATION_RECORD run=1795682014-6562] Bench verification"
}
```

</details>

### Run `14` — 2× W6800 (`v1.1.69.1` Clean: AVX2 `IQ3_XXS`) · Short TG (`2026-11-26 17:35:35 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1`, `MAYA_CONTEXT=196608`, Clean 프로덕션 설정 (`HY4_PROF=0`)
- **벤치마크 스크립트**: `bench_short_tg.py` (58 프롬프트 토큰 / 256 생성 토큰 Short TG)
- `HY4_PROF` 제거 후 동일한 `v1.1.69.1` 환경에서 측정한 256 토큰 연속 생성(Short TG) 결과입니다.
- `TTFT = 0.569 s`, 디코드 **32.2 tok/s** (`31.03 ms/tok`, Run 12 대비 **+19.7%**)로 안정적인 생성 처리량을 확인했습니다.

<details>
<summary>Run 14 원본 측정 로그 펼치기</summary>

```text
=== SHORT PROMPT TG RESULT ===
{
  "model": "hy4-flash",
  "ttft_s": 0.569,
  "wall_s": 8.513,
  "finish_reason": "length",
  "usage": {
    "prompt_tokens": 58,
    "completion_tokens": 256,
    "total_tokens": 314,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 58,
    "prompt_ms": 532.5,
    "prompt_per_token_ms": 9.181,
    "prompt_per_second": 108.9,
    "predicted_n": 256,
    "predicted_ms": 7943.5,
    "predicted_per_token_ms": 31.029,
    "predicted_per_second": 32.2,
    "draft_n": 224,
    "draft_n_accepted": 139
  },
  "last_timings": {
    "cache_n": 0,
    "prompt_n": 58,
    "prompt_ms": 532.5,
    "prompt_per_token_ms": 9.181,
    "prompt_per_second": 108.9,
    "predicted_n": 256,
    "predicted_ms": 7943.5,
    "predicted_per_token_ms": 31.029,
    "predicted_per_second": 32.2,
    "draft_n": 224,
    "draft_n_accepted": 139,
    "at": 1795682136
  },
  "answer_len": 580,
  "reasoning_len": 582
}
```

</details>
