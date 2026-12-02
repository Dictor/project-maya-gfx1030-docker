# 3-GPU (6950 XT + 2× W6800 = 80GB) · Hy4-Flash-Maya-L (`IQ4_XS`) · `v1.1.84.3`

## 1. 그룹 사양 (하드웨어 · 양자화 · 런타임 버전)

| 항목 | 내용 |
| :--- | :--- |
| **문서 그룹** | Group `07` (포함 수행: Run `29`, Run `30`, Run `31`) |
| **모델** | `Hy4-Flash-Maya-L` |
| **양자화 / 가중치 규모** | `IQ4_XS` (본체 89.5 GB + Engram 63.4 GB) |
| **런타임 버전** | `v1.1.84.3` (`fa3cc909` — 멀티-GPU 제로카피 `HY4_PSTREAM=1` + 3-GPU `PIPE_BALANCE` + `fdot2` 디코드/4096병합 + Haswell AVX2 `IQ4_XS`) |
| **호스트 시스템** | Linux 호스트 · Intel Xeon E5-2666 v3 (Haswell, AVX2, 10C/20T) · 110 GiB DDR4 RAM |
| **GPU 토폴로지** | AMD Radeon RX 6950 XT (16 GB, GPU 0, PCIe Gen3 x4) + 2× Radeon PRO W6800 (32 GB × 2, GPU 1·2, PCIe Gen3 x16) = 총 80 GB VRAM |
| **스토리지 / 메모리** | NVMe (`MemAvailable = 57.05 GiB / 110.0 GiB` 여유 유지) |

## 2. 핵심 요약

- CPU 레인의 30.8 GB 핀 버퍼를 제로카피 공유하는 멀티-GPU `HY4_PSTREAM=1`, 3-GPU 파이프라인 밸런서, 4096-블록 단일 런치 `flush_fdot2` 및 디코드/MTP `fdot2` 어텐션, Haswell AVX2 `IQ4_XS` 내적 커널을 집약한 `v1.1.84.3` 실측입니다.
- **`bench_64k.py` 64K PP `726.3 tok/s` (`TTFT = 90.02 s`) / 64K TG `35.1 tok/s`**, **`bench_short_tg.py` Short TG `37.0 tok/s`**, **`bench_64k_pp.py` 비반복 코퍼스 64K PP `626.1 tok/s` / 64K TG `47.4 tok/s` (Needle PASS)**를 달성했습니다.
- 비반복 코퍼스 측정 중 Prometheus 디스크 I/O 트레이스(`82~158 MiB/s` NVMe 랜덤 읽기)를 통해 63.4 GB Engram 페이지 폴트와 GPU 0(PCIe x4) 잔여 스트리밍 병목을 특정하여 차기 `v1.1.84.4` 최적화로 연결했습니다.

## 3. 수행별 성능 비교 요약표

| Run | 일시 (KST) | 워크로드 / 주요 설정 | 프롬프트 (tok) | PP (tok/s) | TTFT | 생성 (tok) | TG (tok/s) | MTP 수락률 | Needle |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#29` | `2026-12-01 01:38` | 3-GPU (`v1.1.84.3`, Zero-Copy `HY4_PSTREAM=1` + `fdot2` 디코드 + AVX2 `IQ4_XS`) · 64K 벤치 | `65,231` | **726.3** | `90.02s` | `256` | **35.1** | `145 / 214 (67.8%)` | — |
| `#30` | `2026-12-01 01:42` | 3-GPU (`v1.1.84.3`, `fdot2` 디코드 + AVX2 `IQ4_XS`) · Short TG | `58` | **107.1** | `0.58s` | `256` | **37.0** | `145 / 220 (65.9%)` | — |
| `#31` | `2026-12-01 01:48` | 3-GPU (`v1.1.84.3`) · 64K 비반복 코퍼스 Needle + NVMe I/O 트레이스 | `65,609` | **626.1** | `104.86s` | `73` | **47.4** | `49 / 59 (83.1%)` | PASS (`MAYA-W6800-1619`) |

---

## 4. 수행별 상세 기록 및 원본 로그

### Run `29` — 3-GPU (`v1.1.84.3`, Zero-Copy `HY4_PSTREAM=1` + `fdot2` 디코드 + AVX2 `IQ4_XS`) · 64K 벤치 (`2026-12-01 01:38:08 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1,2`, `MAYA_CONTEXT=196608`, `HY4_PSTREAM=1` (30.8 GB CPU 레인 핀 버퍼 공유 제로카피), `HY4_PIPE_BALANCE=1` (`0-3 / 4-20 / 21-41`), `HY4_ATTN_FDOT2_DECODE=1`
- **벤치마크 스크립트**: `bench_64k.py` (65,231 프롬프트 토큰 / 256 생성 토큰)
- 4096 토큰 청크 처리 시 CPU 레인 경유 대신 비동기 핀 H2D + RDNA2 GPU MoE MMQ(`HY4_PSTREAM=1`)로 전환하고, 30.8 GB 전문가 RAM 버퍼를 디코드 레인과 제로카피 공유하여 추가 RAM 0 GB로 구동했습니다.
- 64K 프리필이 **726.3 tok/s** (`TTFT = 90.02 s`, W6800 `99%` 가동 · `181W / 180W`)로 `GLM-5.3-Flash-Maya-M` 64K 기록(`688.1 tok/s`)을 추월했고, 64K 이후 디코드(TG) 역시 Haswell AVX2 `IQ4_XS` + `fdot2` 어텐션 디코드로 `27.9 → 35.1 tok/s` (**+25.8%**)로 도약했습니다.

<details>
<summary>Run 29 원본 측정 로그 펼치기</summary>

```text
[Init] Active model ID: hy4-flash
[Calibrate] 10 paragraphs = 1176 prompt_tokens (~117.6 tok/para) -> using 557 paragraphs for ~64K
[Run] Sending ~64K prompt (337,685 chars), max_tokens=256 ...

================ 64K BENCHMARK RESULT ================
Prompt tokens     : 65231
Completion tokens : 256 (stream chunks: 254)
TTFT              : 90.02 s
Decode time       : 7.30 s (total 97.32 s)
Prompt (PP)       : 724.7 tok/s
Decode (TG)       : 34.93 tok/s
Server timings    : {"cache_n": 15, "prompt_n": 65216, "prompt_ms": 89796.9, "prompt_per_token_ms": 1.377, "prompt_per_second": 726.3, "predicted_n": 256, "predicted_ms": 7303.0, "predicted_per_token_ms": 28.527, "predicted_per_second": 35.1, "draft_n": 214, "draft_n_accepted": 145}
------------------------------------------------------
------------------------------------------------------
Output preview    : We need answer user asks: "Based on technical telemetry log above, write concise 200-word engineering summary covering observed throughput patterns, memory behavior, and scheduling trade-offs."  Need produce exactly? "concise 200-word engineering summary" likely around 200 words. Need parse log patt
```

</details>

### Run `30` — 3-GPU (`v1.1.84.3`, `fdot2` 디코드 + AVX2 `IQ4_XS`) · Short TG (`2026-12-01 01:42:46 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1,2`, `MAYA_CONTEXT=196608`, `HY4_PSTREAM=1`, `HY4_ATTN_FDOT2_DECODE=1`, Haswell AVX2 `IQ4_XS`
- **벤치마크 스크립트**: `bench_short_tg.py` (58 프롬프트 토큰 / 256 생성 토큰 Short TG)
- `Hy4-Flash-Maya-L` (89.5 GB `IQ4_XS`) 모델의 짧은 프롬프트 생성 처리량 측정으로, **`TTFT = 0.581 s`**, **Short TG = 37.0 tok/s** (`27.05 ms/tok`, MTP 수락 `145/220 = 65.9%`)를 달성했습니다.
- 더 작은 양자화 모델이었던 2-GPU `Hy4-Flash-Maya-M` (`32.2 tok/s`) 및 3-GPU `GLM-5.3-Flash-Maya-M` (`30.9 tok/s`)을 모두 큰 폭으로 앞섰습니다.

<details>
<summary>Run 30 원본 측정 로그 펼치기</summary>

```text
=== SHORT PROMPT TG RESULT ===
{
  "model": "hy4-flash",
  "ttft_s": 0.581,
  "wall_s": 7.506,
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
    "prompt_ms": 541.6,
    "prompt_per_token_ms": 9.338,
    "prompt_per_second": 107.1,
    "predicted_n": 256,
    "predicted_ms": 6925.4,
    "predicted_per_token_ms": 27.052,
    "predicted_per_second": 37.0,
    "draft_n": 220,
    "draft_n_accepted": 145
  },
  "last_timings": {
    "cache_n": 0,
    "prompt_n": 58,
    "prompt_ms": 541.6,
    "prompt_per_token_ms": 9.338,
    "prompt_per_second": 107.1,
    "predicted_n": 256,
    "predicted_ms": 6925.4,
    "predicted_per_token_ms": 27.052,
    "predicted_per_second": 37.0,
    "draft_n": 220,
    "draft_n_accepted": 145,
    "at": 1796056968
  },
  "answer_len": 586,
  "reasoning_len": 585
}
```

</details>

### Run `31` — 3-GPU (`v1.1.84.3`) · 64K 비반복 코퍼스 Needle + NVMe I/O 트레이스 (`2026-12-01 01:48:29 KST`)

- **실행 옵션**: `MAYA_GPUS=0,1,2`, `MAYA_CONTEXT=196608`, `HY4_PSTREAM=1`, `HY4_EG_RAM=0`, `GPU0:0-3 (369/512 experts)`
- **벤치마크 스크립트**: `bench_64k_pp.py` (고유 n-gram 밀도가 높은 65,609 토큰 비반복 문서 + Needle 검증 + Prometheus I/O 추적)
- 고유 바이그램/트라이그램 해시가 빽빽한 비반복 코퍼스 64K Needle 벤치마크에서 프리필 **626.1 tok/s** (`TTFT = 104.86 s`), **64K 이후 TG = 47.4 tok/s** (MTP 수락 `49/59 = 83.1%`), Needle(`MAYA-W6800-1619`) 검증 PASS를 기록했습니다.
- 동시에 Prometheus 추적에서 63.4 GB Engram 테이블의 NVMe 랜덤 읽기(`82~158 MiB/s`)와 RX 6950 XT(`PCIe Gen3 x4`)의 잔여 전문가 스트리밍이 `726.3 → 626.1 tok/s` 격차의 원인임이 밝혀져, 이를 해결하는 `v1.1.84.4`(`HY4_EG_RAM=auto`, GPU 0 100% VRAM 상주, 3-슬롯 호스트 프리패치) 개발로 이어졌습니다.

<details>
<summary>Run 31 원본 측정 로그 펼치기</summary>

```text
Health: {'status': 'ok', 'max_context': 196608, 'model': 'hy4-flash', 'max_text_file': 786432, 'model_label': 'Hy4-Flash · Maya-XS', 'images': True, 'api_key': False, 'defaults': {'temperature': 0.9, 'top_p': 1.0, 'reasoning_effort': 'high'}, 'videos': False, 'version': '1.1.84', 'mcp_tools': False, 'unloaded': False, 'history_thinking': False, 'ablate': {'available': False, 'default': False, 'why': 'not available for this model'}, 'thinking_levels': ['none', 'high']} | Model: hy4-flash | MaxContext: 196608
Probe chunks=500 -> tokens=75875
Search lo=10 hi=500 mid=255 -> tokens=38586
Search lo=256 hi=500 mid=378 -> tokens=57345
Search lo=379 hi=500 mid=439 -> tokens=65415
Search lo=440 hi=500 mid=470 -> tokens=71562
Search lo=440 hi=469 mid=454 -> tokens=68096
Search lo=440 hi=453 mid=446 -> tokens=67129
Search lo=440 hi=445 mid=442 -> tokens=65809
Search lo=440 hi=441 mid=440 -> tokens=65609
Selected chunks=440 -> tokenized prompt=65609 tokens (needle=MAYA-W6800-1619)
=== 64K BENCHMARK RESULT ===
{
  "target_tokens": 65536,
  "tokenized_prompt_tokens": 65609,
  "needle_code": "MAYA-W6800-1619",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": true,
  "ttft_s": 104.862,
  "total_wall_s": 106.407,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 65609,
    "completion_tokens": 73,
    "total_tokens": 65682,
    "prompt_tokens_details": {
      "cached_tokens": 15
    }
  },
  "timings": {
    "cache_n": 15,
    "prompt_n": 65594,
    "prompt_ms": 104768.4,
    "prompt_per_token_ms": 1.597,
    "prompt_per_second": 626.1,
    "predicted_n": 73,
    "predicted_ms": 1541.7,
    "predicted_per_token_ms": 21.119,
    "predicted_per_second": 47.4,
    "draft_n": 59,
    "draft_n_accepted": 49
  },
  "status_last_timings": {
    "cache_n": 15,
    "prompt_n": 65594,
    "prompt_ms": 104768.4,
    "prompt_per_token_ms": 1.597,
    "prompt_per_second": 626.1,
    "predicted_n": 73,
    "predicted_ms": 1541.7,
    "predicted_per_token_ms": 21.119,
    "predicted_per_second": 47.4,
    "draft_n": 59,
    "draft_n_accepted": 49,
    "at": 1796057311
  },
  "answer": "MAYA-W6800-1619",
  "reasoning_preview": "We need answer question. Need read docs carefully. Need find VERIFICATION_RECORD section. Section 220 says [VERIFICATION_RECORD run=1796057200-3533] Bench verification code: MAYA-W6800-1619. Need reply concisely exact code. Need final just code."
}
```

</details>
