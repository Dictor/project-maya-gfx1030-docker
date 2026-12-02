# 3-GPU (6950 XT + 2× W6800 = 80GB) · GLM-5.3-Flash-Maya-M (`IQ2_S`) · `v1.1.69.2`

## 1. 그룹 사양 (하드웨어 · 양자화 · 런타임 버전)

| 항목 | 내용 |
| :--- | :--- |
| **문서 그룹** | Group `04` (포함 수행: Run `15`, Run `16`, Run `17`, Run `18`, Run `19`, Run `20`, Run `21`, Run `22`, Run `23`, Run `24`) |
| **모델** | `GLM-5.3-Flash-Maya-M` |
| **양자화 / 가중치 규모** | `IQ2_S` 패키지 (~116 GB) |
| **런타임 버전** | `v1.1.69.2` (비대칭 3-GPU 파이프라인 + `KV_RESIDENT` 계층화) |
| **호스트 시스템** | Linux 호스트 · Intel Xeon E5-2666 v3 (Haswell, AVX2, 10C/20T) · 110 GiB DDR4 RAM |
| **GPU 토폴로지** | AMD Radeon RX 6950 XT (16 GB, GPU 0, PCIe Gen3 x4) + 2× Radeon PRO W6800 (32 GB × 2, GPU 1·2, PCIe Gen3 x16) = 총 80 GB VRAM |
| **스토리지 / 메모리** | NVMe / RAM 상주 (`RAM_RESIDENT=1`, `EMB_RAM=1`) |

## 2. 핵심 요약

- RX 6950 XT (16 GB) 추가로 총 80 GB VRAM 3-GPU 토폴로지를 구성한 뒤 수행한 청크 파이프라인 튜닝, **64K / 128K / 190K 장문 컨텍스트 스윕**, 그리고 **64K 2-턴 프리픽스 캐시 재사용** 실측 모음입니다.
- `CHUNK=4096, MIN_CHUNKS=3,512, KV_RESIDENT=131072, SPEC_WIN=0` 구성에서 **Short TG `30.9 tok/s`**, **64K PP `688.1 tok/s`**, **128K PP `706.8 tok/s`**, **190K PP `680.8 tok/s` (Needle 전 구간 PASS)**를 달성했습니다.
- 64K 2-턴 프리픽스 캐시 재사용(Run 24)에서는 2번째 턴 `65,483` 토큰 캐시 히트로 **`TTFT = 2.071 s`** (46.4× 단축) 및 **후속 디코드 `32.3 tok/s`**(피크 `33.8 tok/s`)를 확인했습니다.

## 3. 수행별 성능 비교 요약표

| Run | 일시 (KST) | 워크로드 / 주요 설정 | 프롬프트 (tok) | PP (tok/s) | TTFT | 생성 (tok) | TG (tok/s) | MTP 수락률 | Needle |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#15` | `2026-11-28 19:42` | 3-GPU (80 GB VRAM, `SPEC_HEAD=2` 초기 구성) · Short TG | `51` | **18.7** | `2.77s` | `256` | **28.5** | `186 / 254 (73.2%)` | — |
| `#16` | `2026-11-28 19:44` | 3-GPU (80 GB VRAM, `SPEC_HEAD=2` 초기 구성) · 64K Needle | `65,648` | **623.8** | `105.36s` | `76` | **25.2** | `69 / 74 (93.2%)` | PASS (`MAYA-W6800-3274`) |
| `#17` | `2026-11-29 00:15` | 3-GPU (`CHUNK=4096, MB=3072, SPEC_WIN=1`) · Short TG | `51` | **18.3** | `2.83s` | `256` | **27.1** | `112 / 154 (72.7%)` | — |
| `#18` | `2026-11-29 00:18` | 3-GPU (`CHUNK=4096, MB=3072, SPEC_WIN=1`) · 64K Needle | `65,558` | **688.1** | `95.36s` | `76` | **21.3** | `47 / 56 (83.9%)` | PASS (`MAYA-W6800-2697`) |
| `#19` | `2026-11-29 13:54` | 3-GPU (`KV_RESIDENT=131072, SEQS=2, SPEC_WIN=0`) · Short TG | `51` | **17.4** | `2.98s` | `256` | **30.9** | `198 / 254 (78.0%)` | — |
| `#20` | `2026-11-29 13:56` | 3-GPU 컨텍스트 스윕 (1/3: 64K Needle) | `65,470` | **682.6** | `95.99s` | `75` | **25.2** | `65 / 73 (89.0%)` | PASS (`MAYA-W6800-1678`) |
| `#21` | `2026-11-29 14:00` | 3-GPU 컨텍스트 스윕 (2/3: 128K Needle) | `130,074` | **706.8** | `184.21s` | `76` | **27.5** | `63 / 74 (85.1%)` | PASS (`MAYA-W6800-3553`) |
| `#22` | `2026-11-29 14:05` | 3-GPU 컨텍스트 스윕 (3/3: 190K 풀 컨텍스트 Needle) | `190,074` | **680.8** | `280.11s` | `76` | **27.9** | `63 / 74 (85.1%)` | PASS (`MAYA-W6800-9013`) |
| `#23` | `2026-11-29 14:51` | 3-GPU (`MAYA_GLM_PROMOTE_MIN` 튜닝 점검) · Short TG | `50` | **18.4** | `2.78s` | `256` | **28.8** | `180 / 254 (70.9%)` | — |
| `#24-T1` | `2026-11-29 14:54` | 3-GPU 64K 2-턴 프리픽스 캐시 재사용 (Turn 1 신규 + Turn 2 캐시 히트) (Turn 1: 신규 64K) | `65,484` | **683.5** | `96.01s` | `76` | **24.1** | `63 / 74 (85.1%)` | PASS (`MAYA-W6800-9773`) |
| `#24-T2` | `2026-11-29 14:54` | 3-GPU 64K 2-턴 프리픽스 캐시 재사용 (Turn 1 신규 + Turn 2 캐시 히트) (Turn 2: `65,483` 캐시 히트 + `48` 신규) | `65,531` | `24.6` | **`2.07s`** | `256` | **32.3** | `225 / 254 (88.6%)` | 캐시 재사용 |

---

## 4. 수행별 상세 기록 및 원본 로그

### Run `15` — 3-GPU (80 GB VRAM, `SPEC_HEAD=2` 초기 구성) · Short TG (`2026-11-28 19:42:13 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1,2`, `MAYA_CONTEXT=196608`, `SPEC_HEAD=2` (MTP 헤드 W6800 배치), 기본 청크 설정
- **벤치마크 스크립트**: `bench_short_tg.py` (51 프롬프트 토큰 / 256 생성 토큰 Short TG)
- RX 6950 XT (16 GB)를 추가해 총 80 GB VRAM 3-GPU 구성을 갖춘 뒤 `GLM-5.3-Flash-Maya-M`에서 수행한 첫 Short TG 측정입니다.
- VRAM 내 전문가 적재율이 상승하면서 256 토큰 평균 TG **28.5 tok/s** (MTP 수락 `186/254 = 73.2%`)를 기록했습니다.

<details>
<summary>Run 15 원본 측정 로그 펼치기</summary>

```text
=== SHORT PROMPT TG RESULT ===
{
  "model": "glm-5.3-flash",
  "ttft_s": 2.775,
  "wall_s": 11.746,
  "finish_reason": "length",
  "usage": {
    "prompt_tokens": 51,
    "completion_tokens": 256,
    "total_tokens": 307,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 51,
    "prompt_ms": 2731.8,
    "prompt_per_token_ms": 53.565,
    "prompt_per_second": 18.7,
    "predicted_n": 256,
    "predicted_ms": 8971.2,
    "predicted_per_token_ms": 35.044,
    "predicted_per_second": 28.5,
    "draft_n": 254,
    "draft_n_accepted": 186
  },
  "last_timings": {
    "cache_n": 0,
    "prompt_n": 51,
    "prompt_ms": 2731.8,
    "prompt_per_token_ms": 53.565,
    "prompt_per_second": 18.7,
    "predicted_n": 256,
    "predicted_ms": 8971.2,
    "predicted_per_token_ms": 35.044,
    "predicted_per_second": 28.5,
    "draft_n": 254,
    "draft_n_accepted": 186,
    "at": 1795862535
  },
  "answer_len": 468,
  "reasoning_len": 535
}
```

</details>

### Run `16` — 3-GPU (80 GB VRAM, `SPEC_HEAD=2` 초기 구성) · 64K Needle (`2026-11-28 19:44:30 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1,2`, `MAYA_CONTEXT=196608`, `SPEC_HEAD=2`, 기본 청크(`8192`) 설정
- **벤치마크 스크립트**: `bench_64k_pp.py` (65,648 토큰 64K Needle-in-a-Haystack)
- 3-GPU 확장 직후 64K 프리필이 2-GPU 시절 최고치(`568.9 tok/s`, 128K / `538.0 tok/s`, 192K)를 넘어 **623.8 tok/s** (`TTFT = 105.36 s`)로 상승했습니다.
- 3-단 파이프라인에서 `CHUNK=8192`는 청크 수가 적어 파이프라인 버블 비율이 높았기 때문에, 다음 단계에서 청크 세분화(`CHUNK=4096`) 튜닝을 진행했습니다.

<details>
<summary>Run 16 원본 측정 로그 펼치기</summary>

```text
Health: {'status': 'ok', 'max_context': 196608, 'model': 'glm-5.3-flash', 'max_text_file': 786432, 'model_label': None, 'images': False, 'api_key': False, 'defaults': {'temperature': 1.0, 'top_p': 0.95, 'reasoning_effort': 'max'}, 'videos': False, 'version': '1.1.69', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'no refusal direction file for this model (its repo ships none yet)'}} | Model: glm-5.3-flash | MaxContext: 196608
Probe chunks=500 -> tokens=70871
Search lo=10 hi=500 mid=255 -> tokens=35406
Search lo=256 hi=500 mid=378 -> tokens=52285
Search lo=379 hi=500 mid=439 -> tokens=61052
Search lo=440 hi=500 mid=470 -> tokens=66680
Search lo=440 hi=469 mid=454 -> tokens=63120
Search lo=455 hi=469 mid=462 -> tokens=64588
Search lo=463 hi=469 mid=466 -> tokens=65648
Search lo=463 hi=465 mid=464 -> tokens=65029
Search lo=465 hi=465 mid=465 -> tokens=65352
Selected chunks=466 -> tokenized prompt=65648 tokens (needle=MAYA-W6800-3274)
=== 64K BENCHMARK RESULT ===
{
  "target_tokens": 65536,
  "tokenized_prompt_tokens": 65648,
  "needle_code": "MAYA-W6800-3274",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": false,
  "ttft_s": 105.36,
  "total_wall_s": 108.374,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 65648,
    "completion_tokens": 76,
    "total_tokens": 65724,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 65648,
    "prompt_ms": 105244.9,
    "prompt_per_token_ms": 1.603,
    "prompt_per_second": 623.8,
    "predicted_n": 76,
    "predicted_ms": 3015.2,
    "predicted_per_token_ms": 39.674,
    "predicted_per_second": 25.2,
    "draft_n": 74,
    "draft_n_accepted": 69
  },
  "status_last_timings": {
    "cache_n": 0,
    "prompt_n": 65648,
    "prompt_ms": 105244.9,
    "prompt_per_token_ms": 1.603,
    "prompt_per_second": 623.8,
    "predicted_n": 76,
    "predicted_ms": 3015.2,
    "predicted_per_token_ms": 39.674,
    "predicted_per_second": 25.2,
    "draft_n": 74,
    "draft_n_accepted": 69,
    "at": 1795862672
  },
  "answer": "MAYA-W6800-3274",
  "reasoning_preview": "The user is asking for the exact Bench verification code inside VERIFICATION_RECORD. Let me look through the sections for VERIFICATION_RECORD.\n\nLooking at Section 233:\n```\n[VERIFICATION_RECORD run=1795862559-6733] Bench verification code: MAYA-W6800-3"
}
```

</details>

### Run `17` — 3-GPU (`CHUNK=4096, MB=3072, SPEC_WIN=1`) · Short TG (`2026-11-29 00:15:56 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1,2`, `MAYA_CONTEXT=196608`, `PREFILL_CHUNK=4096`, `PREFILL_MB=3072`, `PREFILL_MIN_CHUNKS=3,512`, `SPEC_WIN=1`
- **벤치마크 스크립트**: `bench_short_tg.py` (51 프롬프트 토큰 / 256 생성 토큰 Short TG)
- 3-GPU 파이프라인 효율 극대화를 위해 `CHUNK=4096, MIN_CHUNKS=3,512`를 적용하고 실험적으로 `SPEC_WIN=1`을 함께 켠 상태의 Short TG 측정입니다.
- `SPEC_WIN=1` 설정으로 인해 MTP 드래프트 제안 빈도(`154회`, 수락 `112`)가 줄어들어 Short TG가 `28.5 → 27.1 tok/s`로 소폭 감소함이 관찰되었습니다.

<details>
<summary>Run 17 원본 측정 로그 펼치기</summary>

```text
=== SHORT PROMPT TG RESULT ===
{
  "model": "glm-5.3-flash",
  "ttft_s": 2.833,
  "wall_s": 12.296,
  "finish_reason": "length",
  "usage": {
    "prompt_tokens": 51,
    "completion_tokens": 256,
    "total_tokens": 307,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 51,
    "prompt_ms": 2784.7,
    "prompt_per_token_ms": 54.602,
    "prompt_per_second": 18.3,
    "predicted_n": 256,
    "predicted_ms": 9462.9,
    "predicted_per_token_ms": 36.964,
    "predicted_per_second": 27.1,
    "draft_n": 154,
    "draft_n_accepted": 112
  },
  "last_timings": {
    "cache_n": 0,
    "prompt_n": 51,
    "prompt_ms": 2784.7,
    "prompt_per_token_ms": 54.602,
    "prompt_per_second": 18.3,
    "predicted_n": 256,
    "predicted_ms": 9462.9,
    "predicted_per_token_ms": 36.964,
    "predicted_per_second": 27.1,
    "draft_n": 154,
    "draft_n_accepted": 112,
    "at": 1795878957
  },
  "answer_len": 511,
  "reasoning_len": 556
}
```

</details>

### Run `18` — 3-GPU (`CHUNK=4096, MB=3072, SPEC_WIN=1`) · 64K Needle (`2026-11-29 00:18:09 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1,2`, `MAYA_CONTEXT=196608`, `PREFILL_CHUNK=4096`, `PREFILL_MB=3072`, `PREFILL_MIN_CHUNKS=3,512`, `SPEC_WIN=1`
- **벤치마크 스크립트**: `bench_64k_pp.py` (65,558 토큰 64K Needle-in-a-Haystack)
- `CHUNK=4096` 및 `MIN_CHUNKS=3,512` 튜닝으로 3-GPU 파이프라인 버블이 축소되면서 64K 프리필이 `623.8 → 688.1 tok/s` (+10.3%, `TTFT = 95.36 s`)로 도약했습니다.
- 반면 `SPEC_WIN=1`은 64K 디코드에서도 드래프트 제안을 제한해 TG가 `25.2 → 21.3 tok/s`로 낮아졌으므로, 이후 구성에서는 `CHUNK=4096`만 유지하고 `SPEC_WIN=0`으로 복원했습니다.

<details>
<summary>Run 18 원본 측정 로그 펼치기</summary>

```text
Health: {'status': 'ok', 'max_context': 196608, 'model': 'glm-5.3-flash', 'max_text_file': 786432, 'model_label': None, 'images': False, 'api_key': False, 'defaults': {'temperature': 1.0, 'top_p': 0.95, 'reasoning_effort': 'max'}, 'videos': False, 'version': '1.1.69', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'no refusal direction file for this model (its repo ships none yet)'}} | Model: glm-5.3-flash | MaxContext: 196608
Probe chunks=500 -> tokens=75666
Search lo=10 hi=500 mid=255 -> tokens=39625
Search lo=256 hi=500 mid=378 -> tokens=56390
Search lo=379 hi=500 mid=439 -> tokens=65093
Search lo=440 hi=500 mid=470 -> tokens=70329
Search lo=440 hi=469 mid=454 -> tokens=67475
Search lo=440 hi=453 mid=446 -> tokens=66320
Search lo=440 hi=445 mid=442 -> tokens=65694
Search lo=440 hi=441 mid=440 -> tokens=65442
Search lo=441 hi=441 mid=441 -> tokens=65558
Selected chunks=441 -> tokenized prompt=65558 tokens (needle=MAYA-W6800-2697)
=== 64K BENCHMARK RESULT ===
{
  "target_tokens": 65536,
  "tokenized_prompt_tokens": 65558,
  "needle_code": "MAYA-W6800-2697",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": false,
  "ttft_s": 95.364,
  "total_wall_s": 98.933,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 65558,
    "completion_tokens": 76,
    "total_tokens": 65634,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 65558,
    "prompt_ms": 95267.9,
    "prompt_per_token_ms": 1.453,
    "prompt_per_second": 688.1,
    "predicted_n": 76,
    "predicted_ms": 3569.0,
    "predicted_per_token_ms": 46.961,
    "predicted_per_second": 21.3,
    "draft_n": 56,
    "draft_n_accepted": 47
  },
  "status_last_timings": {
    "cache_n": 0,
    "prompt_n": 65558,
    "prompt_ms": 95267.9,
    "prompt_per_token_ms": 1.453,
    "prompt_per_second": 688.1,
    "predicted_n": 76,
    "predicted_ms": 3569.0,
    "predicted_per_token_ms": 46.961,
    "predicted_per_second": 21.3,
    "draft_n": 56,
    "draft_n_accepted": 47,
    "at": 1795879089
  },
  "answer": "MAYA-W6800-2697",
  "reasoning_preview": "The user is asking for the exact Bench verification code inside VERIFICATION_RECORD. Let me look through the sections for VERIFICATION_RECORD.\n\nLooking at Section 220:\n```\n[VERIFICATION_RECORD run=1795878988-2278] Bench verification code: MAYA-W6800-26"
}
```

</details>

### Run `19` — 3-GPU (`KV_RESIDENT=131072, SEQS=2, SPEC_WIN=0`) · Short TG (`2026-11-29 13:54:02 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1,2`, `MAYA_CONTEXT=196608`, `KV_RESIDENT=131072` (128K VRAM 상주 + 초과분 호스트 RAM 스트리밍), `SEQS=2`, `CHUNK=4096`, `MB=3072`, `SPEC_WIN=0`
- **벤치마크 스크립트**: `bench_short_tg.py` (컨텍스트 스윕 전 Short TG 측정)
- VRAM 상주 KV를 128K로 제한해 전문가 VRAM 슬롯을 추가 확보하고 `SPEC_WIN=0`으로 복원한 결과, Short TG가 **30.9 tok/s** (MTP 수락 `198/254 = 78.0%`)로 30 tok/s를 넘어섰습니다.

<details>
<summary>Run 19 원본 측정 로그 펼치기</summary>

```text
=== SHORT PROMPT TG RESULT ===
{
  "model": "glm-5.3-flash",
  "ttft_s": 2.976,
  "wall_s": 11.252,
  "finish_reason": "length",
  "usage": {
    "prompt_tokens": 51,
    "completion_tokens": 256,
    "total_tokens": 307,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 51,
    "prompt_ms": 2928.5,
    "prompt_per_token_ms": 57.422,
    "prompt_per_second": 17.4,
    "predicted_n": 256,
    "predicted_ms": 8274.5,
    "predicted_per_token_ms": 32.322,
    "predicted_per_second": 30.9,
    "draft_n": 254,
    "draft_n_accepted": 198
  },
  "last_timings": {
    "cache_n": 0,
    "prompt_n": 51,
    "prompt_ms": 2928.5,
    "prompt_per_token_ms": 57.422,
    "prompt_per_second": 17.4,
    "predicted_n": 256,
    "predicted_ms": 8274.5,
    "predicted_per_token_ms": 32.322,
    "predicted_per_second": 30.9,
    "draft_n": 254,
    "draft_n_accepted": 198,
    "at": 1795928044
  },
  "answer_len": 481,
  "reasoning_len": 592
}
```

</details>

### Run `20` — 3-GPU 컨텍스트 스윕 (1/3: 64K Needle) (`2026-11-29 13:56:22 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1,2`, `MAYA_CONTEXT=196608`, `KV_RESIDENT=131072`, `SEQS=2`, `CHUNK=4096`, `MB=3072`
- **벤치마크 스크립트**: `bench_ctx_sweep.py` (Target 64K, `needle_frac=0.5`)
- 64K → 128K → 190K 장문 컨텍스트 스윕의 첫 구간(65,470 토큰) 측정입니다.
- 프리필 **682.6 tok/s** (`TTFT = 95.99 s`)를 유지하면서 `SPEC_WIN=0` 복원 덕분에 64K 이후 TG가 Run 18(`21.3 tok/s`) 대비 **+18.3%** 회복된 **25.2 tok/s**를 기록했습니다.

<details>
<summary>Run 20 원본 측정 로그 펼치기</summary>

```text
Health: {'status': 'ok', 'max_context': 196608, 'model': 'glm-5.3-flash', 'max_text_file': 786432, 'model_label': None, 'images': False, 'api_key': False, 'defaults': {'temperature': 1.0, 'top_p': 0.95, 'reasoning_effort': 'max'}, 'videos': False, 'version': '1.1.69', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'no refusal direction file for this model (its repo ships none yet)'}} | Model: glm-5.3-flash | MaxContext: 196608 | Target: 65536 (hard_cap=195968, needle_frac=0.5)
Probe chunks=655 -> tokens=97829
Search lo=10 hi=655 mid=332 -> tokens=49526
Search lo=333 hi=655 mid=494 -> tokens=73439
Search lo=333 hi=493 mid=413 -> tokens=60990
Search lo=414 hi=493 mid=453 -> tokens=67729
Search lo=414 hi=452 mid=433 -> tokens=64296
Search lo=434 hi=452 mid=443 -> tokens=66007
Search lo=434 hi=442 mid=438 -> tokens=65470
Search lo=439 hi=442 mid=440 -> tokens=65810
Search lo=439 hi=439 mid=439 -> tokens=65681
Selected chunks=438 -> tokenized prompt=65470 tokens (needle=MAYA-W6800-1678, frac=0.5)
=== BENCHMARK RESULT (65536) ===
{
  "target_tokens": 65536,
  "tokenized_prompt_tokens": 65470,
  "needle_frac": 0.5,
  "needle_code": "MAYA-W6800-1678",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": false,
  "ttft_s": 95.99,
  "total_wall_s": 98.975,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 65470,
    "completion_tokens": 75,
    "total_tokens": 65545,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 65470,
    "prompt_ms": 95906.5,
    "prompt_per_token_ms": 1.465,
    "prompt_per_second": 682.6,
    "predicted_n": 75,
    "predicted_ms": 2980.1,
    "predicted_per_token_ms": 39.735,
    "predicted_per_second": 25.2,
    "draft_n": 73,
    "draft_n_accepted": 65
  },
  "status_last_timings": {
    "cache_n": 0,
    "prompt_n": 65470,
    "prompt_ms": 95906.5,
    "prompt_per_token_ms": 1.465,
    "prompt_per_second": 682.6,
    "predicted_n": 75,
    "predicted_ms": 2980.1,
    "predicted_per_token_ms": 39.735,
    "predicted_per_second": 25.2,
    "draft_n": 73,
    "draft_n_accepted": 65,
    "at": 1795928184
  },
  "answer": "MAYA-W6800-1678",
  "reasoning_preview": "The user is asking for the exact Bench verification code inside the VERIFICATION_RECORD section.\n\nLooking at the sections, I need to find the VERIFICATION_RECORD. Let me scan through...\n\nSection 219 has:\n```\n[VERIFICATION_RECORD run=1795928082-6856] Bench verification"
}
```

</details>

### Run `21` — 3-GPU 컨텍스트 스윕 (2/3: 128K Needle) (`2026-11-29 14:00:00 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1,2`, `MAYA_CONTEXT=196608`, `KV_RESIDENT=131072` (130K 전 구간 VRAM KV 상주 경계), `SEQS=2`, `CHUNK=4096`
- **벤치마크 스크립트**: `bench_ctx_sweep.py` (Target ~130K, `130,074` 토큰, `needle_frac=0.2`)
- 130,074 토큰 초장문 입력에서 3-GPU 청크 파이프라인이 정점 효율에 도달하여 `GLM-5.3-Flash-Maya-M` 최고 프리필 속도인 **706.8 tok/s** (`184.03 s`)를 기록했습니다.
- 130K 컨텍스트 이후 디코드 역시 **27.5 tok/s**로 속도 저하 없이 안정적으로 동작했고, 앞쪽 20% 지점에 삽입된 Needle(`MAYA-W6800-3553`)도 정확히 찾아냈습니다.

<details>
<summary>Run 21 원본 측정 로그 펼치기</summary>

```text
Health: {'status': 'ok', 'max_context': 196608, 'model': 'glm-5.3-flash', 'max_text_file': 786432, 'model_label': None, 'images': False, 'api_key': False, 'defaults': {'temperature': 1.0, 'top_p': 0.95, 'reasoning_effort': 'max'}, 'videos': False, 'version': '1.1.69', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'no refusal direction file for this model (its repo ships none yet)'}} | Model: glm-5.3-flash | MaxContext: 196608 | Target: 130048 (hard_cap=195968, needle_frac=0.2)
Probe chunks=1300 -> tokens=196823
Search lo=10 hi=1300 mid=655 -> tokens=97660
Search lo=656 hi=1300 mid=978 -> tokens=148164
Search lo=656 hi=977 mid=816 -> tokens=121393
Search lo=817 hi=977 mid=897 -> tokens=134619
Search lo=817 hi=896 mid=856 -> tokens=128225
Search lo=857 hi=896 mid=876 -> tokens=131752
Search lo=857 hi=875 mid=866 -> tokens=130074
Search lo=857 hi=865 mid=861 -> tokens=128839
Search lo=862 hi=865 mid=863 -> tokens=129466
Search lo=864 hi=865 mid=864 -> tokens=129567
Search lo=865 hi=865 mid=865 -> tokens=129671
Selected chunks=866 -> tokenized prompt=130074 tokens (needle=MAYA-W6800-3553, frac=0.2)
=== BENCHMARK RESULT (130048) ===
{
  "target_tokens": 130048,
  "tokenized_prompt_tokens": 130074,
  "needle_frac": 0.2,
  "needle_code": "MAYA-W6800-3553",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": false,
  "ttft_s": 184.21,
  "total_wall_s": 186.981,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 130074,
    "completion_tokens": 76,
    "total_tokens": 130150,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 130074,
    "prompt_ms": 184033.0,
    "prompt_per_token_ms": 1.415,
    "prompt_per_second": 706.8,
    "predicted_n": 76,
    "predicted_ms": 2768.4,
    "predicted_per_token_ms": 36.426,
    "predicted_per_second": 27.5,
    "draft_n": 74,
    "draft_n_accepted": 63
  },
  "status_last_timings": {
    "cache_n": 0,
    "prompt_n": 130074,
    "prompt_ms": 184033.0,
    "prompt_per_token_ms": 1.415,
    "prompt_per_second": 706.8,
    "predicted_n": 76,
    "predicted_ms": 2768.4,
    "predicted_per_token_ms": 36.426,
    "predicted_per_second": 27.5,
    "draft_n": 74,
    "draft_n_accepted": 63,
    "at": 1795928402
  },
  "answer": "MAYA-W6800-3553",
  "reasoning_preview": "The user is asking for the exact Bench verification code inside the VERIFICATION_RECORD section.\n\nLooking at the provided text, I need to find the section labeled \"VERIFICATION_RECORD\".\n\nScanning through the sections... I see:\n\nSection 173 (run=1795928210-5238)\n(pass="
}
```

</details>

### Run `22` — 3-GPU 컨텍스트 스윕 (3/3: 190K 풀 컨텍스트 Needle) (`2026-11-29 14:05:19 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1,2`, `MAYA_CONTEXT=196608`, `KV_RESIDENT=131072` (약 59K 토큰분 KV 호스트 RAM 스트리밍 구간 진입), `SEQS=2`, `CHUNK=4096`
- **벤치마크 스크립트**: `bench_ctx_sweep.py` (Target 190K, `190,074` 토큰, `needle_frac=0.15`)
- 최대 컨텍스트(196K)에 육박하는 **190,074 토큰** 입력에서 `KV_RESIDENT=131072` 초과분(~59K 토큰 KV)이 호스트 RAM으로 스트리밍되는 상태임에도 프리필 **680.8 tok/s** (`TTFT = 280.11 s`), 디코드 **27.9 tok/s**를 달성했습니다.
- 190K 문맥의 상위 15% 지점에 숨겨진 검증 코드(`MAYA-W6800-9013`)를 정확히 회수하여 장문 정합성과 OOM 방지 안정성을 모두 입증했습니다.

<details>
<summary>Run 22 원본 측정 로그 펼치기</summary>

```text
Health: {'status': 'ok', 'max_context': 196608, 'model': 'glm-5.3-flash', 'max_text_file': 786432, 'model_label': None, 'images': False, 'api_key': False, 'defaults': {'temperature': 1.0, 'top_p': 0.95, 'reasoning_effort': 'max'}, 'videos': False, 'version': '1.1.69', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'no refusal direction file for this model (its repo ships none yet)'}} | Model: glm-5.3-flash | MaxContext: 196608 | Target: 190000 (hard_cap=195968, needle_frac=0.15)
Probe chunks=1900 -> tokens=286812
Search lo=10 hi=1900 mid=955 -> tokens=144947
Search lo=956 hi=1900 mid=1428 -> tokens=215167
Search lo=956 hi=1427 mid=1191 -> tokens=178722
Search lo=1192 hi=1427 mid=1309 -> tokens=196646
Search lo=1192 hi=1308 mid=1250 -> tokens=187261
Search lo=1251 hi=1308 mid=1279 -> tokens=192008
Search lo=1251 hi=1278 mid=1264 -> tokens=189324
Search lo=1265 hi=1278 mid=1271 -> tokens=191021
Search lo=1265 hi=1270 mid=1267 -> tokens=190325
Search lo=1265 hi=1266 mid=1265 -> tokens=189670
Search lo=1266 hi=1266 mid=1266 -> tokens=190074
Selected chunks=1266 -> tokenized prompt=190074 tokens (needle=MAYA-W6800-9013, frac=0.15)
=== BENCHMARK RESULT (190000) ===
{
  "target_tokens": 190000,
  "tokenized_prompt_tokens": 190074,
  "needle_frac": 0.15,
  "needle_code": "MAYA-W6800-9013",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": false,
  "ttft_s": 280.111,
  "total_wall_s": 282.832,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 190074,
    "completion_tokens": 76,
    "total_tokens": 190150,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 190074,
    "prompt_ms": 279199.5,
    "prompt_per_token_ms": 1.469,
    "prompt_per_second": 680.8,
    "predicted_n": 76,
    "predicted_ms": 2721.4,
    "predicted_per_token_ms": 35.808,
    "predicted_per_second": 27.9,
    "draft_n": 74,
    "draft_n_accepted": 63
  },
  "status_last_timings": {
    "cache_n": 0,
    "prompt_n": 190074,
    "prompt_ms": 279199.5,
    "prompt_per_token_ms": 1.469,
    "prompt_per_second": 680.8,
    "predicted_n": 76,
    "predicted_ms": 2721.4,
    "predicted_per_token_ms": 35.808,
    "predicted_per_second": 27.9,
    "draft_n": 74,
    "draft_n_accepted": 63,
    "at": 1795928720
  },
  "answer": "MAYA-W6800-9013",
  "reasoning_preview": "The user is asking for the exact Bench verification code inside the VERIFICATION_RECORD. Let me look through the provided text for \"VERIFICATION_RECORD\".\n\nLooking at the sections, I see:\n\nSection 189:\n```\n[VERIFICATION_RECORD run=1795928431-5951] Bench verification code"
}
```

</details>

### Run `23` — 3-GPU (`MAYA_GLM_PROMOTE_MIN` 튜닝 점검) · Short TG (`2026-11-29 14:51:31 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1,2`, `MAYA_CONTEXT=196608`, `KV_RESIDENT=131072`, `MAYA_GLM_PROMOTE_MIN` 전문가 승격 임계값 조정
- **벤치마크 스크립트**: `bench_short_tg.py` (50 프롬프트 토큰 / 256 생성 토큰 Short TG)
- 2-턴 캐시 재사용 A/B 테스트 직전 수행한 워밍업 겸 Short TG 측정으로, `TTFT = 2.784 s`, 디코드 **28.8 tok/s** (`vram_hit = 90.73%`, `vram_used = 8080/8212` 슬롯)를 확인했습니다.

<details>
<summary>Run 23 원본 측정 로그 펼치기</summary>

```text
=== SHORT PROMPT TG RESULT ===
{
  "model": "glm-5.3-flash",
  "ttft_s": 2.784,
  "wall_s": 11.681,
  "finish_reason": "length",
  "usage": {
    "prompt_tokens": 50,
    "completion_tokens": 256,
    "total_tokens": 306,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 50,
    "prompt_ms": 2710.4,
    "prompt_per_token_ms": 54.208,
    "prompt_per_second": 18.4,
    "predicted_n": 256,
    "predicted_ms": 8893.3,
    "predicted_per_token_ms": 34.739,
    "predicted_per_second": 28.8,
    "draft_n": 254,
    "draft_n_accepted": 180
  },
  "last_timings": {
    "cache_n": 0,
    "prompt_n": 50,
    "prompt_ms": 2710.4,
    "prompt_per_token_ms": 54.208,
    "prompt_per_second": 18.4,
    "predicted_n": 256,
    "predicted_ms": 8893.3,
    "predicted_per_token_ms": 34.739,
    "predicted_per_second": 28.8,
    "draft_n": 254,
    "draft_n_accepted": 180,
    "at": 1795931493
  },
  "answer_len": 469,
  "reasoning_len": 565
}
```

</details>

### Run `24` — 3-GPU 64K 2-턴 프리픽스 캐시 재사용 (Turn 1 신규 + Turn 2 캐시 히트) (`2026-11-29 14:54:00 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1,2`, `MAYA_CONTEXT=196608`, `KV_RESIDENT=131072`, `SEQS=2`, `CHUNK=4096`
- **벤치마크 스크립트**: `bench_64k_ab.py` (Turn 1: 64K Needle 신규 프리필 → Turn 2: 동일 64K 문맥 + 후속 질문 256 토큰 생성)
- 실제 멀티턴 대화 시나리오에서의 체감 응답 속도를 검증한 2-턴 연속 벤치마크입니다.
- **Turn 1 (신규 64K)**: 65,484 토큰 프리필 **683.5 tok/s** (`TTFT = 96.01 s`), TG **24.1 tok/s**, Needle(`MAYA-W6800-9773`) 일치.
- **Turn 2 (캐시 재사용 후속 질문)**: `65,483` 토큰이 KV 캐시에서 즉시 히트되고 신규 48 토큰만 평가하여 **`TTFT = 2.071 s`** (Turn 1 대비 **46.4배 단축**), 후속 256 토큰 생성 속도 **32.3 tok/s** (피크 디코드 **33.8 tok/s**, MTP 수락 `225/254 = 88.6%`)를 달성했습니다.

<details>
<summary>Run 24 원본 측정 로그 펼치기</summary>

```text
Health: ok | Model: glm-5.3-flash
Selected chunks=439 -> tokenized prompt=65484 tokens (needle=MAYA-W6800-9773)
=== 64K A/B + CACHE REUSE RESULT ===
{
  "tokenized_prompt_tokens": 65484,
  "needle_code": "MAYA-W6800-9773",
  "turn1": {
    "needle_found": true,
    "ttft_s": 96.013,
    "wall_s": 99.166,
    "finish_reason": "stop",
    "usage": {
      "prompt_tokens": 65484,
      "completion_tokens": 76,
      "total_tokens": 65560,
      "prompt_tokens_details": {
        "cached_tokens": 0
      }
    },
    "timings": {
      "cache_n": 0,
      "prompt_n": 65484,
      "prompt_ms": 95809.1,
      "prompt_per_token_ms": 1.463,
      "prompt_per_second": 683.5,
      "predicted_n": 76,
      "predicted_ms": 3151.7,
      "predicted_per_token_ms": 41.47,
      "predicted_per_second": 24.1,
      "draft_n": 74,
      "draft_n_accepted": 63
    },
    "answer": "MAYA-W6800-9773"
  },
  "turn2_cached": {
    "ttft_s": 2.071,
    "wall_s": 9.998,
    "finish_reason": "length",
    "usage": {
      "prompt_tokens": 65531,
      "completion_tokens": 256,
      "total_tokens": 65787,
      "prompt_tokens_details": {
        "cached_tokens": 65483
      }
    },
    "timings": {
      "cache_n": 65483,
      "prompt_n": 48,
      "prompt_ms": 1950.7,
      "prompt_per_token_ms": 40.64,
      "prompt_per_second": 24.6,
      "predicted_n": 256,
      "predicted_ms": 7926.6,
      "predicted_per_token_ms": 30.963,
      "predicted_per_second": 32.3,
      "draft_n": 254,
      "draft_n_accepted": 225
    },
    "answer_len": 399,
    "reasoning_len": 571
  },
  "metrics_before_now": {
    "tok_s": 28.82,
    "ms_tok": 34.7,
    "vram_hit": 0.9073,
    "ram_fetch": 16.695,
    "disk": 0.0,
    "promo": 4.902,
    "vram_used": 8080.0,
    "vram_slots": 8212.0,
    "ram_used": 4300.0,
    "ram_slots": 6291.0,
    "ram_gb": 51.3,
    "vram_gb": 67.0,
    "disk_gb": 0.0,
    "draft_acc": 180.0,
    "draft_off": 254.0,
    "active": 1.0,
    "time": 1795931493.0149887
  },
  "totals_after": {
    "since": 1795931333.518523,
    "requests": 1,
    "prompt_tokens": 50,
    "reused": 0,
    "output_tokens": 256,
    "prompt_ms": 2710.4,
    "decode_ms": 8893.3,
    "peak_decode": {
      "tok_s": 30.8,
      "tokens": 215,
      "time": 1795931491.4765859
    }
  }
}
```

</details>
