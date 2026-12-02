# 2× W6800 (64GB, HDD) · GLM-5.3-Flash-Maya-M (`IQ2_S`) · `v1.1.69`

## 1. 그룹 사양 (하드웨어 · 양자화 · 런타임 버전)

| 항목 | 내용 |
| :--- | :--- |
| **문서 그룹** | Group `01` (포함 수행: Run `01`, Run `02`, Run `03`, Run `04`, Run `05`) |
| **모델** | `GLM-5.3-Flash-Maya-M` |
| **양자화 / 가중치 규모** | `IQ2_S` 패키지 (~116 GB) |
| **런타임 버전** | `v1.1.69` (RDNA2 초기 포팅 ~ Phase 2 `EMB_RAM=1`) |
| **호스트 시스템** | Linux 호스트 · Intel Xeon E5-2666 v3 (Haswell, AVX2, 10C/20T) · 110 GiB DDR4 RAM |
| **GPU 토폴로지** | 2× AMD Radeon PRO W6800 (`gfx1030`, 32 GB × 2 = 64 GB VRAM, PCIe Gen3 x16) |
| **스토리지 / 메모리** | HDD 마운트 → `EMB_RAM=1` 호스트 임베딩 RAM 상주화로 개선 |

## 2. 핵심 요약

- Dual Radeon PRO W6800 (64 GB VRAM) + HDD 환경에서 `GLM-5.3-Flash-Maya-M (IQ2_S)`을 최초 구동하고 프리필/디코드 병목을 단계적으로 해소한 구간입니다.
- 프리필 청크·서브배치 튜닝과 RDNA2 `MLA_FDOT2` / `MV_RDNA` / `DENSE_MMQ` 커널 적용으로 64K 프리필이 **`381.6 → 568.9 tok/s`** (+49.1%, 128K ctx Warm)까지 상승했습니다.
- `EMB_RAM=1` 도입 후에는 192K 컨텍스트(`196,608`) 확장 및 부팅 직후 첫 요청(Cold)에서도 HDD 페이지 폴트 없이 **`538.0 tok/s` PP / `26.7 tok/s` TG**를 기록했습니다.

## 3. 수행별 성능 비교 요약표

| Run | 일시 (KST) | 워크로드 / 주요 설정 | 프롬프트 (tok) | PP (tok/s) | TTFT | 생성 (tok) | TG (tok/s) | MTP 수락률 | Needle |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#01` | `2026-11-21 14:03` | 2× W6800 기본 설정 · 64K Needle 베이스라인 | `65,574` | **381.6** | `171.97s` | `76` | **16.1** | `66 / 74 (89.2%)` | PASS (`MAYA-W6800-9261`) |
| `#02` | `2026-11-21 14:49` | 2× W6800 (`CHUNK=16384, BLAS=64, CKPT=0`) · 64K Needle | `65,463` | **414.3** | `158.13s` | `76` | **25.9** | `67 / 74 (90.5%)` | PASS (`MAYA-W6800-2440`) |
| `#03` | `2026-11-22 20:53` | 2× W6800 (`CHUNK=8192`, Cold `token_embd`) · 57K Needle | `57,368` | **364.9** | `157.32s` | `76` | **22.8** | `68 / 74 (91.9%)` | PASS (`MAYA-W6800-4113`) |
| `#04` | `2026-11-22 21:21` | 2× W6800 (Warm `token_embd` 캐시 + RDNA2 커널) · 64K Needle | `65,836` | **568.9** | `116.44s` | `76` | **25.9** | `67 / 74 (90.5%)` | PASS (`MAYA-W6800-7060`) |
| `#05` | `2026-11-22 23:07` | 2× W6800 (192K 컨텍스트 + `EMB_RAM=1` + Dense MMQ) · 64K Needle | `65,523` | **538.0** | `121.88s` | `76` | **26.7** | `69 / 74 (93.2%)` | PASS (`MAYA-W6800-2517`) |

---

## 4. 수행별 상세 기록 및 원본 로그

### Run `01` — 2× W6800 기본 설정 · 64K Needle 베이스라인 (`2026-11-21 14:03:33 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1`, `MAYA_CONTEXT=131072`, 컨테이너 기본 엔트리포인트 설정
- **벤치마크 스크립트**: `bench_64k_pp.py` (64K Needle-in-a-Haystack 스트리밍 측정)
- Dual Radeon PRO W6800 (64 GB VRAM) 환경에서 `GLM-5.3-Flash-Maya-M` 최초 64K 프리필 및 Needle 검색 정확도를 확인한 기준(Baseline) 측정입니다.
- 65,574 토큰 입력에서 프리필 **381.6 tok/s** (`TTFT = 171.97 s`), 64K 컨텍스트 이후 디코드 **16.1 tok/s**를 기록했으며 검증 코드(`MAYA-W6800-9261`)를 정확히 추출했습니다.
- 프리필 청크/서브배치 크기 및 체크포인트 오버헤드 튜닝 전 상태여서 GPU 유휴 구간과 긴 컨텍스트 디코드 지연이 존재했습니다.

<details>
<summary>Run 01 원본 측정 로그 펼치기</summary>

```text
Health: {'status': 'ok', 'max_context': 131072, 'model': 'glm-5.3-flash', 'max_text_file': 524288, 'model_label': None, 'images': False, 'api_key': False, 'defaults': {'temperature': 1.0, 'top_p': 0.95, 'reasoning_effort': 'max'}, 'videos': False, 'version': '1.1.69', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'no refusal direction file for this model (its repo ships none yet)'}} | Model: glm-5.3-flash | MaxContext: 131072
Probe chunks=500 -> tokens=128890
Selected chunks=184 -> tokenized prompt=65574 tokens (needle=MAYA-W6800-9261)
=== 64K BENCHMARK RESULT ===
{
  "target_tokens": 65536,
  "tokenized_prompt_tokens": 65574,
  "needle_code": "MAYA-W6800-9261",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": true,
  "ttft_s": 171.969,
  "total_wall_s": 176.697,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 65574,
    "completion_tokens": 76,
    "total_tokens": 65650,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 65574,
    "prompt_ms": 171846.8,
    "prompt_per_token_ms": 2.621,
    "prompt_per_second": 381.6,
    "predicted_n": 76,
    "predicted_ms": 4729.4,
    "predicted_per_token_ms": 62.229,
    "predicted_per_second": 16.1,
    "draft_n": 74,
    "draft_n_accepted": 66
  },
  "status_last_timings": {
    "cache_n": 0,
    "prompt_n": 65574,
    "prompt_ms": 171846.8,
    "prompt_per_token_ms": 2.621,
    "prompt_per_second": 381.6,
    "predicted_n": 76,
    "predicted_ms": 4729.4,
    "predicted_per_token_ms": 62.229,
    "predicted_per_second": 16.1,
    "draft_n": 74,
    "draft_n_accepted": 66,
    "at": 1795237414
  },
  "answer": "MAYA-W6800-9261",
  "reasoning_preview": "The user is asking for the exact Bench verification code inside VERIFICATION_RECORD. Let me look through the sections.\n\nLooking at Section 92:\n```\n[VERIFICATION_RECORD run=1795237235-8713] Bench verification code: MAYA-W6800-9261\n(pass"
}
```

</details>

### Run `02` — 2× W6800 (`CHUNK=16384, BLAS=64, CKPT=0`) · 64K Needle (`2026-11-21 14:49:12 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1`, `MAYA_CONTEXT=131072`, `PREFILL_BLAS=64`, `PREFILL_CHUNK=16384`, `CKPT_EVERY=0`, `PRESTAGE=160`
- **벤치마크 스크립트**: `bench_64k_pp.py` (64K Needle-in-a-Haystack)
- 체크포인트 주기 비활성화(`CKPT_EVERY=0`), 프리필 청크 `16384` 확대, `PRESTAGE=160`을 적용해 재측정한 결과입니다.
- 베이스라인(Run 01) 대비 64K 프리필이 `381.6 → 414.3 tok/s` (+8.6%), 64K 이후 디코드(TG)가 `16.1 → 25.9 tok/s` (+60.9%)로 크게 향상되었습니다.
- 다만 초기 구동(웜업)에 약 1,800초가 소요되어 HDD 기반 순차/랜덤 페이지 폴트 병목이 확인되었습니다.

<details>
<summary>Run 02 원본 측정 로그 펼치기</summary>

```text
Health: {'status': 'ok', 'max_context': 131072, 'model': 'glm-5.3-flash', 'max_text_file': 524288, 'model_label': None, 'images': False, 'api_key': False, 'defaults': {'temperature': 1.0, 'top_p': 0.95, 'reasoning_effort': 'max'}, 'videos': False, 'version': '1.1.69', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'no refusal direction file for this model (its repo ships none yet)'}} | Model: glm-5.3-flash | MaxContext: 131072
Probe chunks=500 -> tokens=101863
Selected chunks=316 -> tokenized prompt=65463 tokens (needle=MAYA-W6800-2440)
=== 64K BENCHMARK RESULT ===
{
  "target_tokens": 65536,
  "tokenized_prompt_tokens": 65463,
  "needle_code": "MAYA-W6800-2440",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": false,
  "ttft_s": 158.129,
  "total_wall_s": 161.058,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 65463,
    "completion_tokens": 76,
    "total_tokens": 65539,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 65463,
    "prompt_ms": 158009.1,
    "prompt_per_token_ms": 2.414,
    "prompt_per_second": 414.3,
    "predicted_n": 76,
    "predicted_ms": 2939.4,
    "predicted_per_token_ms": 38.676,
    "predicted_per_second": 25.9,
    "draft_n": 74,
    "draft_n_accepted": 67
  },
  "status_last_timings": {
    "cache_n": 0,
    "prompt_n": 65463,
    "prompt_ms": 158009.1,
    "prompt_per_token_ms": 2.414,
    "prompt_per_second": 414.3,
    "predicted_n": 76,
    "predicted_ms": 2939.4,
    "predicted_per_token_ms": 38.676,
    "predicted_per_second": 25.9,
    "draft_n": 74,
    "draft_n_accepted": 67,
    "at": 1795240153
  },
  "answer": "MAYA-W6800-2440",
  "reasoning_preview": "The user is asking for the exact Bench verification code inside VERIFICATION_RECORD. Let me look through the sections for VERIFICATION_RECORD.\n\nLooking at Section 158:\n```\n[VERIFICATION_RECORD run=1795239989-7111] Bench verification code: MAYA-W6800-24"
}
```

</details>

### Run `03` — 2× W6800 (`CHUNK=8192`, Cold `token_embd`) · 57K Needle (`2026-11-22 20:53:02 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1`, `MAYA_CONTEXT=131072`, `PREFILL_BLAS=0`, `PREFILL_CHUNK=8192`, `PREFILL_SUB=2048`, `CPU_GATE=0`, `PREFILL_MB=4096`
- **벤치마크 스크립트**: `bench_64k_pp.py` (~57.4K 토큰 Needle-in-a-Haystack)
- 컨테이너 재기동 직후 첫 요청으로 수행되어 `token_embd` 임베딩 테이블이 HDD에서 메이저 페이지 폴트(Cold fault)를 일으키며 읽힌 런입니다.
- 57,368 토큰 기준 프리필 **364.9 tok/s** (`157.2 s`), 디코드 **22.8 tok/s**를 기록했으며, 이 측정을 통해 HDD 환경에서 호스트 임베딩 테이블 RAM 상주화(`EMB_RAM=1`)의 필요성이 도출되었습니다.

<details>
<summary>Run 03 원본 측정 로그 펼치기</summary>

```text
Health: {'status': 'ok', 'max_context': 131072, 'model': 'glm-5.3-flash', 'max_text_file': 524288, 'model_label': None, 'images': False, 'api_key': False, 'defaults': {'temperature': 1.0, 'top_p': 0.95, 'reasoning_effort': 'max'}, 'videos': False, 'version': '1.1.69', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'no refusal direction file for this model (its repo ships none yet)'}} | Model: glm-5.3-flash | MaxContext: 131072
Probe chunks=500 -> tokens=130431
Selected chunks=299 -> tokenized prompt=57368 tokens (needle=MAYA-W6800-4113)
=== 64K BENCHMARK RESULT ===
{
  "target_tokens": 65536,
  "tokenized_prompt_tokens": 57368,
  "needle_code": "MAYA-W6800-4113",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": true,
  "ttft_s": 157.318,
  "total_wall_s": 160.647,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 57368,
    "completion_tokens": 76,
    "total_tokens": 57444,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 57368,
    "prompt_ms": 157223.4,
    "prompt_per_token_ms": 2.741,
    "prompt_per_second": 364.9,
    "predicted_n": 76,
    "predicted_ms": 3330.7,
    "predicted_per_token_ms": 43.825,
    "predicted_per_second": 22.8,
    "draft_n": 74,
    "draft_n_accepted": 68
  },
  "status_last_timings": {
    "cache_n": 0,
    "prompt_n": 57368,
    "prompt_ms": 157223.4,
    "prompt_per_token_ms": 2.741,
    "prompt_per_second": 364.9,
    "predicted_n": 76,
    "predicted_ms": 3330.7,
    "predicted_per_token_ms": 43.825,
    "predicted_per_second": 22.8,
    "draft_n": 74,
    "draft_n_accepted": 68,
    "at": 1795348383
  },
  "answer": "MAYA-W6800-4113",
  "reasoning_preview": "The user is asking for the Bench verification code inside VERIFICATION_RECORD. Let me look through the sections.\n\nSection 149 has:\n```\n[VERIFICATION_RECORD run=1795348219-2880] Bench verification code: MAYA-W6800-4113\n```\n\nSo"
}
```

</details>

### Run `04` — 2× W6800 (Warm `token_embd` 캐시 + RDNA2 커널) · 64K Needle (`2026-11-22 21:21:49 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1`, `MAYA_CONTEXT=131072`, `CHUNK=8192`, `SUB=2048`, `MLA_FDOT2=1`, `MV_RDNA=1`
- **벤치마크 스크립트**: `bench_64k_pp.py` (이진 탐색 65,836 토큰 정확 보정 + Needle)
- OS 페이지 캐시에 `token_embd`가 적재된(Warm) 상태에서 RDNA2 `fdot2` MLA 어텐션 및 커널 최적화가 발휘하는 순수 GPU/스트리밍 처리량을 확인한 측정입니다.
- 65,836 토큰 프리필이 **568.9 tok/s** (`TTFT = 116.44 s`)로 Run 03(`364.9 tok/s`) 대비 **+55.9%**, 베이스라인 Run 01(`381.6 tok/s`) 대비 **+49.1%** 상승했습니다.
- 64K 이후 TG는 **25.9 tok/s** (MTP 수락 `67/74 = 90.5%`), Needle(`MAYA-W6800-7060`) 검증도 통과했습니다.

<details>
<summary>Run 04 원본 측정 로그 펼치기</summary>

```text
Health: {'status': 'ok', 'max_context': 131072, 'model': 'glm-5.3-flash', 'max_text_file': 524288, 'model_label': None, 'images': False, 'api_key': False, 'defaults': {'temperature': 1.0, 'top_p': 0.95, 'reasoning_effort': 'max'}, 'videos': False, 'version': '1.1.69', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'no refusal direction file for this model (its repo ships none yet)'}} | Model: glm-5.3-flash | MaxContext: 131072
Probe chunks=500 -> tokens=135265
Search lo=10 hi=500 mid=255 -> tokens=52516
Search lo=256 hi=500 mid=378 -> tokens=110260
Search lo=256 hi=377 mid=316 -> tokens=67666
Search lo=256 hi=315 mid=285 -> tokens=58226
Search lo=286 hi=315 mid=300 -> tokens=63548
Search lo=301 hi=315 mid=308 -> tokens=66559
Search lo=301 hi=307 mid=304 -> tokens=65931
Search lo=301 hi=303 mid=302 -> tokens=64960
Search lo=303 hi=303 mid=303 -> tokens=65836
Selected chunks=303 -> tokenized prompt=65836 tokens (needle=MAYA-W6800-7060)
=== 64K BENCHMARK RESULT ===
{
  "target_tokens": 65536,
  "tokenized_prompt_tokens": 65836,
  "needle_code": "MAYA-W6800-7060",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": false,
  "ttft_s": 116.442,
  "total_wall_s": 119.378,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 65836,
    "completion_tokens": 76,
    "total_tokens": 65912,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 65836,
    "prompt_ms": 115718.1,
    "prompt_per_token_ms": 1.758,
    "prompt_per_second": 568.9,
    "predicted_n": 76,
    "predicted_ms": 2936.0,
    "predicted_per_token_ms": 38.632,
    "predicted_per_second": 25.9,
    "draft_n": 74,
    "draft_n_accepted": 67
  },
  "status_last_timings": {
    "cache_n": 0,
    "prompt_n": 65836,
    "prompt_ms": 115718.1,
    "prompt_per_token_ms": 1.758,
    "prompt_per_second": 568.9,
    "predicted_n": 76,
    "predicted_ms": 2936.0,
    "predicted_per_token_ms": 38.632,
    "predicted_per_second": 25.9,
    "draft_n": 74,
    "draft_n_accepted": 67,
    "at": 1795350110
  },
  "answer": "MAYA-W6800-7060",
  "reasoning_preview": "The user is asking for the exact Bench verification code inside VERIFICATION_RECORD. Let me look through the sections for VERIFICATION_RECORD.\n\nLooking at Section 151:\n```\n[VERIFICATION_RECORD run=1795349987-3855] Bench verification code: MAYA-W6800-70"
}
```

</details>

### Run `05` — 2× W6800 (192K 컨텍스트 + `EMB_RAM=1` + Dense MMQ) · 64K Needle (`2026-11-22 23:07:05 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1`, `MAYA_CONTEXT=196608` (192K), `EMB_RAM=1`, `DENSE_MMQ=1`, `MLA_FDOT2=1`
- **벤치마크 스크립트**: `bench_64k_pp.py` (64K Needle, 부팅 직후 첫 번째 요청)
- 컨텍스트를 `131,072 → 196,608` (192K)로 확장하여 KV 캐시 VRAM 점유가 늘어난 상태에서도, 부팅 직후 **첫 요청(Cold boot 1st request)**에서 디스크 페이지 폴트 없이 즉시 **538.0 tok/s** (`TTFT = 121.88 s`)를 달성했습니다.
- 64K 이후 TG 역시 **26.7 tok/s** (MTP 수락 `69/74 = 93.2%`)로 2× W6800 환경 최고치를 경신했습니다.

<details>
<summary>Run 05 원본 측정 로그 펼치기</summary>

```text
Health: {'status': 'ok', 'max_context': 196608, 'model': 'glm-5.3-flash', 'max_text_file': 786432, 'model_label': None, 'images': False, 'api_key': False, 'defaults': {'temperature': 1.0, 'top_p': 0.95, 'reasoning_effort': 'max'}, 'videos': False, 'version': '1.1.69', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'no refusal direction file for this model (its repo ships none yet)'}} | Model: glm-5.3-flash | MaxContext: 196608
Probe chunks=500 -> tokens=104433
Search lo=10 hi=500 mid=255 -> tokens=54735
Search lo=256 hi=500 mid=378 -> tokens=83798
Search lo=256 hi=377 mid=316 -> tokens=66337
Search lo=256 hi=315 mid=285 -> tokens=60410
Search lo=286 hi=315 mid=300 -> tokens=63343
Search lo=301 hi=315 mid=308 -> tokens=64208
Search lo=309 hi=315 mid=312 -> tokens=65564
Search lo=309 hi=311 mid=310 -> tokens=65437
Search lo=311 hi=311 mid=311 -> tokens=65523
Selected chunks=311 -> tokenized prompt=65523 tokens (needle=MAYA-W6800-2517)
=== 64K BENCHMARK RESULT ===
{
  "target_tokens": 65536,
  "tokenized_prompt_tokens": 65523,
  "needle_code": "MAYA-W6800-2517",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": false,
  "ttft_s": 121.88,
  "total_wall_s": 124.73,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 65523,
    "completion_tokens": 76,
    "total_tokens": 65599,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  },
  "timings": {
    "cache_n": 0,
    "prompt_n": 65523,
    "prompt_ms": 121785.4,
    "prompt_per_token_ms": 1.859,
    "prompt_per_second": 538.0,
    "predicted_n": 76,
    "predicted_ms": 2848.8,
    "predicted_per_token_ms": 37.484,
    "predicted_per_second": 26.7,
    "draft_n": 74,
    "draft_n_accepted": 69
  },
  "status_last_timings": {
    "cache_n": 0,
    "prompt_n": 65523,
    "prompt_ms": 121785.4,
    "prompt_per_token_ms": 1.859,
    "prompt_per_second": 538.0,
    "predicted_n": 76,
    "predicted_ms": 2848.8,
    "predicted_per_token_ms": 37.484,
    "predicted_per_second": 26.7,
    "draft_n": 74,
    "draft_n_accepted": 69,
    "at": 1795356426
  },
  "answer": "MAYA-W6800-2517",
  "reasoning_preview": "The user is asking for the exact Bench verification code inside VERIFICATION_RECORD. Let me look through the sections for VERIFICATION_RECORD.\n\nLooking at Section 155:\n```\n[VERIFICATION_RECORD run=1795356298-6988] Bench verification code: MAYA-W6800-25"
}
```

</details>
