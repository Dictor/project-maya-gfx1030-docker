# 3-GPU (6950 XT + 2× W6800 = 80GB) · Hy4-Flash-Maya-L (`IQ4_XS`) · `v1.1.84.4`

## 1. 그룹 사양 (하드웨어 · 양자화 · 런타임 버전)

| 항목 | 내용 |
| :--- | :--- |
| **문서 그룹** | Group `08` (포함 수행: Run `32`, Run `33`, Run `34`) |
| **모델** | `Hy4-Flash-Maya-L` |
| **양자화 / 가중치 규모** | `IQ4_XS` (본체 89.5 GB + Engram 63.4 GB, 42L, 512 experts / top-16) |
| **런타임 버전** | `v1.1.84.4` (`ed59a7f6` — `HY4_EG_RAM=auto` 48.5 GB 상주 + `HY4_EG_POPULATE=auto` + GPU 0 `512/512` 100% VRAM 상주 + `HY4_PP` 3-슬롯 비동기 호스트 프리패치 + `HY4_PSTREAM` 오버랩) |
| **호스트 시스템** | Linux 호스트 · Intel Xeon E5-2666 v3 (Haswell, AVX2, 10C/20T) · 110 GiB DDR4 RAM |
| **GPU 토폴로지** | AMD Radeon RX 6950 XT (16 GB, GPU 0 `0-2` 512/512 experts, PCIe Gen3 x4 스트리밍 0%) + 2× Radeon PRO W6800 (32 GB × 2, GPU 1 `3-20` 323/512 · GPU 2 `21-41` 288/512, PCIe Gen3 x16) = 총 79.8 GB VRAM |
| **스토리지 / 메모리** | NVMe · `AnonPages = 85.7 GiB` (31.5 GB 핀 전문가 + 48.87 GB Engram/`token_embd` RAM 상주), `Cached = 20.26 GiB` (Engram 잔여 23% OS 캐시 예열), `MemAvailable = 11.8~12.6 GiB` 여유 |

## 2. 핵심 요약

- **`HY4_EG_RAM=auto` + `HY4_EG_POPULATE=auto`**: 63.36 GB Engram 테이블 중 **48.48 GB (77%) + `token_embd`**를 `MADV_NOHUGEPAGE` 익명 RAM에 선적재하고 나머지 14.9 GB를 클린 OS 페이지 캐시에 예열하여, 비반복 코퍼스 NVMe 랜덤 읽기를 `82~158 MiB/s → 19~27 MiB/s`로 대폭 억제하고 `engram_ms`를 **`0.466 ms/tok`**까지 단축했습니다.
- **PCIe Gen3 x4 헤드 GPU(RX 6950 XT) 100% VRAM 상주화**: `HY4_PIPE_BALANCE=1` 비용 모델 개선으로 `GPU0:0-2 (512/512 experts)`가 선택되어 x4 링크에서의 MoE 스트리밍이 완전히 제거되었고, x16 W6800 2장만 138패스로 스트리밍합니다.
- **`HY4_PP` 3-슬롯 비동기 호스트 준비(`pp.prep_crew`)**: 다음 청크(`k+1`)의 `tok_row` + Engram 수집을 백그라운드에서 선행하여 호스트 I/O 지연을 GPU 연산 뒤에 은닉했습니다.
- **전 구간 역대 최고 성능 달성**: 비반복 코퍼스 64K Needle 프리필이 `626.1 → 743.6 tok/s` (**+18.8%**, `TTFT = 88.05 s`), 64K Needle 디코드가 **`48.8 tok/s`** (`vram_hit = 89.13%`), Short TG가 **`38.2 tok/s`**를 기록했습니다.

## 3. 수행별 성능 비교 요약표

| Run | 일시 (KST) | 워크로드 / 주요 설정 | 프롬프트 (tok) | PP (tok/s) | TTFT | 생성 (tok) | TG (tok/s) | MTP 수락률 | Needle |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#32` | `2026-12-01 14:20` | 3-GPU (`v1.1.84.4`) · 64K 표준 벤치 (`bench_64k.py`) | `65,231` | **723.4** | `90.32s` | `256` | **35.5** | `141 / 199 (70.9%)` | — |
| `#33` | `2026-12-01 15:33` | 3-GPU (`v1.1.84.4`) · Short TG (`bench_short_tg.py`) | `58` | **105.2** | `0.58s` | `256` | **38.2** | `146 / 226 (64.6%)` | — |
| `#34` | `2026-12-01 15:37` | 3-GPU (`v1.1.84.4`) · 64K 비반복 코퍼스 Needle + Prometheus I/O 계측 | `65,427` | **743.6** | `88.05s` | `73` | **48.8** | `50 / 57 (87.7%)` | PASS (`MAYA-W6800-5039`) |

---

## 4. 수행별 상세 기록 및 원본 로그

### Run `32` — 3-GPU (`v1.1.84.4`) · 64K 표준 벤치 (`2026-12-01 14:20:04 KST`)

- **실행 옵션**: `HY4_EG_RAM=auto` (48.48 GB RAM), `HY4_EG_POPULATE=auto`, `HY4_PSTREAM=1` (2× W6800, 138 passes), `GPU0:0-2 (512/512) / GPU1:3-20 (323/512) / GPU2:21-41 (288/512)`
- **벤치마크 스크립트**: `bench_64k.py` (65,231 프롬프트 토큰 / 256 생성 토큰)
- 64K 프리필 **723.4 tok/s** (`TTFT = 90.32 s`), 64K 이후 256 토큰 연속 생성 **35.5 tok/s** (`28.204 ms/tok`, `v1.1.84.3`의 `35.1 tok/s` 대비 소폭 추가 향상)를 기록했습니다.

<details>
<summary>Run 32 원본 측정 로그 펼치기</summary>

```text
[Init] Active model ID: hy4-flash
[Calibrate] 10 paragraphs = 1176 prompt_tokens (~117.6 tok/para) -> using 557 paragraphs for ~64K
[Run] Sending ~64K prompt (337,685 chars), max_tokens=256 ...

================ 64K BENCHMARK RESULT ================
Prompt tokens     : 65231
Completion tokens : 256 (stream chunks: 255)
TTFT              : 90.32 s
Decode time       : 7.22 s (total 97.54 s)
Prompt (PP)       : 722.2 tok/s
Decode (TG)       : 35.32 tok/s
Server timings    : {"cache_n": 15, "prompt_n": 65216, "prompt_ms": 90150.1, "prompt_per_token_ms": 1.382, "prompt_per_second": 723.4, "predicted_n": 256, "predicted_ms": 7220.3, "predicted_per_token_ms": 28.204, "predicted_per_second": 35.5, "draft_n": 199, "draft_n_accepted": 141}
------------------------------------------------------
------------------------------------------------------
Output preview    : We need answer user asks: "Based on technical telemetry log above, write concise 200-word engineering summary covering observed throughput patterns, memory behavior, and scheduling trade-offs."  Need produce ~200 words. Need analyze log. Need maybe exact 200 words? They say concise 200-word engineer
```

</details>

### Run `33` — 3-GPU (`v1.1.84.4`) · Short TG (`2026-12-01 15:33:27 KST`)

- **실행 옵션**: `v1.1.84.4` 기본 프로덕션 설정 (`HY4_EG_RAM=auto`, `HY4_ATTN_FDOT2_DECODE=1`, Haswell AVX2 `IQ4_XS`)
- **벤치마크 스크립트**: `bench_short_tg.py` (58 프롬프트 토큰 / 256 생성 토큰 Short TG)
- Engram 77% 익명 RAM 상주 및 클린 페이지 캐시 예열(`madvise` 생략) 효과로 디코드 스텝당 호스트 지연이 줄어 **`Short TG = 38.2 tok/s`** (`26.162 ms/tok`, `v1.1.84.3`의 `37.0 tok/s` 대비 **+3.2%**)를 달성했습니다.

<details>
<summary>Run 33 원본 측정 로그 펼치기</summary>

```text
=== SHORT PROMPT TG RESULT ===
{
  "model": "hy4-flash",
  "ttft_s": 0.575,
  "wall_s": 7.274,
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
    "prompt_ms": 551.4,
    "prompt_per_token_ms": 9.507,
    "prompt_per_second": 105.2,
    "predicted_n": 256,
    "predicted_ms": 6697.4,
    "predicted_per_token_ms": 26.162,
    "predicted_per_second": 38.2,
    "draft_n": 226,
    "draft_n_accepted": 146
  },
  "last_timings": {
    "cache_n": 0,
    "prompt_n": 58,
    "prompt_ms": 551.4,
    "prompt_per_token_ms": 9.507,
    "prompt_per_second": 105.2,
    "predicted_n": 256,
    "predicted_ms": 6697.4,
    "predicted_per_token_ms": 26.162,
    "predicted_per_second": 38.2,
    "draft_n": 226,
    "draft_n_accepted": 146,
    "at": 1796106807
  },
  "answer_len": 591,
  "reasoning_len": 593
}
```

</details>

### Run `34` — 3-GPU (`v1.1.84.4`) · 64K 비반복 코퍼스 Needle + Prometheus I/O 계측 (`2026-12-01 15:37:25 KST`)

- **실행 옵션**: `v1.1.84.4` 기본 프로덕션 설정 + 10초 간격 Prometheus 실시간 샘플링
- **벤치마크 스크립트**: `bench_64k_pp.py` (65,427 토큰 비반복 기술 문서 코퍼스 + Needle `MAYA-W6800-5039`)
- `v1.1.84.3`에서 NVMe 랜덤 읽기(`82~158 MiB/s`)와 GPU 0 PCIe x4 스트리밍 때문에 `626.1 tok/s`로 저하되었던 비반복 코퍼스 64K 프리필이 **`743.6 tok/s` (`prompt_ms = 87,964.2 ms`, `1.345 ms/tok`, `TTFT = 88.052 s`)**로 **+18.8% 급상승**하며 전체 벤치마크 최고 속도를 경신했습니다.
- 프리필 전 구간 동안 W6800 2장이 **99.0% 가동률 (`180W / 181W`)**을 빈틈없이 유지했고, `nvme1n1` 읽기는 `19~27 MiB/s` 수준으로 낮아진 채 3-슬롯 호스트 프리패치 뒤에 완전히 은닉되었으며 `MemAvailable`은 `11.8 GiB`로 안정 유지되었습니다.
- 64K 이후 Needle 응답 디코드 역시 **`48.8 tok/s`** (`20.50 ms/tok`, `vram_hit = 89.13%`, `engram_ms = 0.466 ms`, MTP `50/57 = 87.7%`)로 최고치를 기록하며 검증 코드(`MAYA-W6800-5039`)를 정확히 반환했습니다.

<details>
<summary>Run 34 원본 측정 로그 펼치기</summary>

```text
Health: {'status': 'ok', 'max_context': 196608, 'model': 'hy4-flash', 'max_text_file': 786432, 'model_label': 'Hy4-Flash · Maya-XS', 'images': True, 'api_key': False, 'defaults': {'temperature': 0.9, 'top_p': 1.0, 'reasoning_effort': 'high'}, 'videos': False, 'version': '1.1.84', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'not available for this model'}, 'thinking_levels': ['none', 'high']} | Model: hy4-flash | MaxContext: 196608
Probe chunks=500 -> tokens=75127
Search lo=10 hi=500 mid=255 -> tokens=37249
Search lo=256 hi=500 mid=378 -> tokens=55291
Search lo=379 hi=500 mid=439 -> tokens=65379
Search lo=440 hi=500 mid=470 -> tokens=70119
Search lo=440 hi=469 mid=454 -> tokens=67787
Search lo=440 hi=453 mid=446 -> tokens=66401
Search lo=440 hi=445 mid=442 -> tokens=65780
Search lo=440 hi=441 mid=440 -> tokens=65427
Search lo=441 hi=441 mid=441 -> tokens=65649
Selected chunks=440 -> tokenized prompt=65427 tokens (needle=MAYA-W6800-5039)
=== 64K BENCHMARK RESULT ===
{
  "target_tokens": 65536,
  "tokenized_prompt_tokens": 65427,
  "needle_code": "MAYA-W6800-5039",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": true,
  "ttft_s": 88.052,
  "total_wall_s": 89.549,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 65427,
    "completion_tokens": 73,
    "total_tokens": 65500,
    "prompt_tokens_details": {
      "cached_tokens": 15
    }
  },
  "timings": {
    "cache_n": 15,
    "prompt_n": 65412,
    "prompt_ms": 87964.2,
    "prompt_per_token_ms": 1.345,
    "prompt_per_second": 743.6,
    "predicted_n": 73,
    "predicted_ms": 1496.6,
    "predicted_per_token_ms": 20.501,
    "predicted_per_second": 48.8,
    "draft_n": 57,
    "draft_n_accepted": 50
  },
  "status_last_timings": {
    "cache_n": 15,
    "prompt_n": 65412,
    "prompt_ms": 87964.2,
    "prompt_per_token_ms": 1.345,
    "prompt_per_second": 743.6,
    "predicted_n": 73,
    "predicted_ms": 1496.6,
    "predicted_per_token_ms": 20.501,
    "predicted_per_second": 48.8,
    "draft_n": 57,
    "draft_n_accepted": 50,
    "at": 1796107045
  },
  "answer": "MAYA-W6800-5039",
  "reasoning_preview": "We need answer user asks: \"Read documentation excerpts carefully. Question: What is the exact Bench verification code inside VERIFICATION_RECORD? Reply concisely with that exact code.\"\n\nNeed find Section 220 has [VERIFICATION_RECORD run=...] Bench verification code: MAYA-W6800-5039"
}
=== MAYA POST-BENCH TIERS.NOW ===
{
  "tok_s": 48.78,
  "ms_tok": 20.5,
  "vram_hit": 0.8913,
  "cpu": 79.644,
  "drafts": 0.877,
  "draft_acc": 50.0,
  "draft_off": 57.0,
  "engram_ms": 0.466,
  "time": 1796107045.3169122
}
=== PROMETHEUS TELEMETRY SAMPLES (10s interval) ===
{"t_s": 10.0, "nvme_read_mib_s": {"nvme0n1": 0.18, "nvme1n1": 32.56}, "gpu_gfx_pct": {"1": 0.0, "2": 0.0, "0": 0.0}, "gpu_power_w": {"1": 7.0, "2": 9.0, "0": 8.0}, "mem_avail_gib": 11.81}
{"t_s": 20.2, "nvme_read_mib_s": {"nvme0n1": 0.08, "nvme1n1": 27.11}, "gpu_gfx_pct": {"1": 99.0, "2": 99.0, "0": 0.0}, "gpu_power_w": {"1": 180.0, "2": 171.0, "0": 9.0}, "mem_avail_gib": 11.81}
{"t_s": 30.3, "nvme_read_mib_s": {"nvme0n1": 0.15, "nvme1n1": 24.24}, "gpu_gfx_pct": {"1": 99.0, "2": 99.0, "0": 0.0}, "gpu_power_w": {"1": 180.0, "2": 171.0, "0": 9.0}, "mem_avail_gib": 11.82}
{"t_s": 40.4, "nvme_read_mib_s": {"nvme0n1": 0.09, "nvme1n1": 23.39}, "gpu_gfx_pct": {"1": 99.0, "2": 99.0, "0": 0.0}, "gpu_power_w": {"1": 180.0, "2": 181.0, "0": 9.0}, "mem_avail_gib": 11.8}
{"t_s": 50.5, "nvme_read_mib_s": {"nvme0n1": 0.0, "nvme1n1": 22.82}, "gpu_gfx_pct": {"1": 99.0, "2": 99.0, "0": 0.0}, "gpu_power_w": {"1": 180.0, "2": 181.0, "0": 9.0}, "mem_avail_gib": 11.81}
{"t_s": 60.6, "nvme_read_mib_s": {"nvme0n1": 0.37, "nvme1n1": 20.79}, "gpu_gfx_pct": {"1": 99.0, "2": 99.0, "0": 0.0}, "gpu_power_w": {"1": 179.0, "2": 178.0, "0": 9.0}, "mem_avail_gib": 11.86}
{"t_s": 70.8, "nvme_read_mib_s": {"nvme0n1": 0.02, "nvme1n1": 20.79}, "gpu_gfx_pct": {"1": 99.0, "2": 99.0, "0": 0.0}, "gpu_power_w": {"1": 179.0, "2": 178.0, "0": 9.0}, "mem_avail_gib": 11.82}
{"t_s": 80.9, "nvme_read_mib_s": {"nvme0n1": 0.36, "nvme1n1": 19.03}, "gpu_gfx_pct": {"1": 99.0, "2": 99.0, "0": 0.0}, "gpu_power_w": {"1": 171.0, "2": 181.0, "0": 8.0}, "mem_avail_gib": 11.81}
{"t_s": 91.0, "nvme_read_mib_s": {"nvme0n1": 0.56, "nvme1n1": 0.0}, "gpu_gfx_pct": {"1": 99.0, "2": 99.0, "0": 0.0}, "gpu_power_w": {"1": 171.0, "2": 181.0, "0": 8.0}, "mem_avail_gib": 11.79}
```

</details>
