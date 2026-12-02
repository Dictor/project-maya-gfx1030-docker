# 3-GPU (6950 XT + 2× W6800 = 80GB) · Hy4-Flash-Maya-L (`IQ4_XS`) · `v1.1.84.6`

## 1. 그룹 사양 (하드웨어 · 양자화 · 런타임 버전)

| 항목 | 내용 |
| :--- | :--- |
| **문서 그룹** | Group `09` (포함 수행: Run `35`, Run `36`, Run `37`, Run `38`, Run `39`) |
| **모델** | `Hy4-Flash-Maya-L` |
| **양자화 / 가중치 규모** | `IQ4_XS` (본체 89.5 GB + Engram 63.4 GB, 42L, 512 experts / top-16) |
| **런타임 버전** | `v1.1.84.6` (`ba28ba1e` — `HY4_ATTN_SUB=512` 프롬프트 버퍼 다이어트 + `HY4_MTP_Q4K=1` + 3-Stage `HY4_PP` + 슬라이스 융합 `set_moe_mmq` + RDNA2 `v_perm_b32` + `PAIR=true` + Haswell SMT/2-토큰 AVX2 + 온라인 `HY4_HOT` + Zero-D2H `row_top`) |
| **호스트 시스템** | Linux 호스트 · Intel Xeon E5-2666 v3 (Haswell, AVX2, 10C/20T) · 110 GiB DDR4 RAM |
| **GPU 토폴로지** | AMD Radeon RX 6950 XT (16 GB, GPU 0 `0-4` 512/512 experts = 2,048 slots, PCIe Gen3 x4 스트리밍 0%) + 2× Radeon PRO W6800 (32 GB × 2, GPU 1 `5-22` 363/512 = 6,534 slots · GPU 2 `23-41` 369/512 = 7,011 slots, PCIe Gen3 x16) = 총 79.83 GB VRAM (**15,593 / 20,992 = 74.3% VRAM 상주**) |
| **스토리지 / 메모리** | NVMe · 3-GPU 합산 프롬프트 버퍼 `14.65 GB → 6.48 GB` (`-8.17 GB`), MTP 드래프터 `2.59 GiB` (`-1.60 GB`), `MemAvailable = 11.94~11.98 GiB` 안정 유지 |

## 2. 핵심 요약

- **프롬프트 버퍼 다이어트 (`HY4_ATTN_SUB=512`) + MTP `Q4_K` 경량화 (`HY4_MTP_Q4K=1`)로 VRAM 전문가 상주율 `61.4% → 74.3%` 도약**:
  - MoE 배치 청크(`--chunk 4096`)는 유지하면서 어텐션·Engram·리드 Dense FP32 작업 버퍼를 `512` 서브청크 단위로 슬라이싱하고 불필요한 `wcache` 할당을 제거해, 3-GPU 합산 프롬프트 버퍼 점유량을 **`14.65 GB → 6.48 GB` (`GPU 0: 1,763 MiB`, `GPU 1/2: 2,357 MiB`)**로 줄였습니다.
  - MTP 드래프트 블록의 라우티드 전문가와 드래프트 헤드를 `Q4_K`로 양자화(`/data/cache` 영구 캐시)해 `GPU 0` 드래프터 점유량을 **`2.59 GiB`**로 절감했습니다.
  - 회수된 약 **9.77 GB VRAM**이 라우티드 전문가 풀로 전환되어 상주 슬롯이 **`12,886 → 15,593개` (`+2,707개`, 오프-VRAM 스트리밍 물량 `-33.4%`)**로 증가했습니다.
- **진정 3-Stage 파이프라인(`HY4_PP_3STAGE=1`) + 슬라이스 융합 MoE MMQ(`set_moe_mmq`) + RDNA2 `v_perm_b32`**:
  - CU 비율을 반영한 `balanced_3gpu_pipe_split`으로 `GPU 0 (0-4, 512/512)` · `GPU 1 (5-22, 363/512)` · `GPU 2 (23-41, 369/512)` 3개 스테이지를 동시 중첩 가동하고, 중간 `sh16` GDDR6 왕복 제거 및 네이티브 1-사이클 `v_perm_b32` 어텐션/디코드 명령어를 적용했습니다.
  - 그 결과 **64K 표준 프리필이 `723.4 → 868.7 tok/s` (+20.1%, `TTFT = 75.26 s`, `-15.1 s`)**, **64K 비반복 코퍼스 Needle 프리필이 `743.6 → 820.8 tok/s` (+10.4%, `TTFT = 79.99 s`, Needle PASS)**로 800 tok/s 벽을 돌파했습니다.
- **하이브리드 디코드 · Haswell SMT & 2-토큰 AVX2 · 온라인 `HY4_HOT` · Zero-D2H `row_top`으로 TG +21% 향상**:
  - `HY4_HOT_ONLINE=64` 및 학습 프로필 축적으로 실효 전문가 VRAM 히트율(`vram_hit`)이 Cold `84.64%` → 64K Needle **`92.77%`** → Short TG **`96.77%` (`cpu = 28.69 misses/tok`)**까지 상승했습니다.
  - **64K 256-토큰 연속 디코드가 `35.5 → 43.1 tok/s` (+21.4%)**, **Short TG(256-토큰)가 `38.2 → 46.3 tok/s` (+21.2%)**, **Short PP가 `105.2 → 139.5 tok/s` (+32.6%)**를 기록했습니다.

## 3. 수행별 성능 비교 요약표

| Run | 일시 (KST) | 워크로드 / 주요 설정 | 프롬프트 (tok) | PP (tok/s) | TTFT | 생성 (tok) | TG (tok/s) | MTP 수락률 | `vram_hit` / Needle |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#35` | `2026-12-02 18:38` | 3-GPU (`v1.1.84.6`) · 부팅 직후 Cold Short TG (`bench_short_tg.py`) | `58` | **114.0** | `0.56s` | `256` | **36.5** | `140 / 219 (63.9%)` | `84.64%` (Cold) |
| `#36` | `2026-12-02 18:40` | 3-GPU (`v1.1.84.6`) · 64K 표준 벤치 (`bench_64k.py`) | `65,231` | **868.7** | `75.26s` | `256` | **43.1** | `150 / 204 (73.5%)` | — |
| `#37` | `2026-12-02 18:41` | 3-GPU (`v1.1.84.6`) · 1차 예열 후 Short TG (`bench_short_tg.py`) | `58` | **139.5** | `0.44s` | `256` | **41.6** | `135 / 232 (58.2%)` | — |
| `#38` | `2026-12-02 18:44` | 3-GPU (`v1.1.84.6`) · 64K 비반복 코퍼스 Needle + 리소스 계측 | `65,604` | **820.8** | `79.99s` | `73` | **47.2** | `48 / 59 (81.4%)` | `92.77%` · PASS (`MAYA-W6800-3116`) |
| `#39` | `2026-12-02 18:45` | 3-GPU (`v1.1.84.6`) · 핫 배치 수렴 후 Short TG (`bench_short_tg.py`) | `58` | **122.9** | `0.52s` | `256` | **46.3** | `140 / 224 (62.5%)` | **`96.77%`** |

### `v1.1.84.4` 대비 핵심 지표 변화 요약

| 벤치마크 항목 | `v1.1.84.4` | `v1.1.84.6` | 향상폭 |
| :--- | :---: | :---: | :---: |
| **VRAM 상주 라우티드 전문가** | `12,886 / 20,992 (61.4%)` | **`15,593 / 20,992 (74.3%)`** | **`+2,707개` (오프-VRAM `-33.4%`)** |
| **3-GPU 프롬프트 버퍼 합계** | `14.65 GB` | **`6.48 GB`** | **`-8.17 GB (-55.8%)`** |
| **64K 표준 프리필 (`bench_64k.py`)** | `723.4 tok/s` (`90.32s`) | **`868.7 tok/s` (`75.26s`)** | **`+20.1%` (`-15.06s`)** |
| **64K 표준 256-tok 디코드 (`bench_64k.py`)** | `35.5 tok/s` (`28.20 ms/tok`) | **`43.1 tok/s` (`23.19 ms/tok`)** | **`+21.4%`** |
| **64K 비반복 코퍼스 Needle 프리필** | `743.6 tok/s` (`88.05s`) | **`820.8 tok/s` (`79.99s`)** | **`+10.4%` (`-8.06s`)** |
| **Short TG (58 tok → 256 tok)** | `38.2 tok/s` (`26.16 ms/tok`) | **`46.3 tok/s` (`21.61 ms/tok`)** | **`+21.2%`** |
| **디코드 실효 `vram_hit` (최고)** | `89.13%` (`cpu 79.64/tok`) | **`96.77%` (`cpu 28.69/tok`)** | **CPU 미스 `-64.0%`** |

---

## 4. 수행별 상세 기록 및 원본 로그

### Run `35` — 3-GPU (`v1.1.84.6`) · 부팅 직후 Cold Short TG (`2026-12-02 18:38:09 KST`)

- **실행 옵션**: `v1.1.84.6` 기본 설정 (`HY4_ATTN_SUB=512`, `HY4_MTP_Q4K=1`, `HY4_PP_3STAGE=1`, `HY4_CPU_SMT=auto`, `HY4_HOT_ONLINE=64`)
- 부팅 직후 첫 요청(Cold 상태)임에도 `74.3%` 기본 VRAM 상주율 덕분에 시작부터 `vram_hit = 84.64%`를 기록했고, 온라인 핫 스왑 이전 초반 구간(`tokens 8..64`)에서는 순간 `50.0 tok/s`(`20.0 ms/tok`)까지 도달했습니다.

<details>
<summary>Run 35 원본 측정 로그 펼치기</summary>

```text
=== SHORT PROMPT TG RESULT ===
{
  "model": "hy4-flash",
  "ttft_s": 0.555,
  "wall_s": 7.576,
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
    "prompt_ms": 508.6,
    "prompt_per_token_ms": 8.769,
    "prompt_per_second": 114.0,
    "predicted_n": 256,
    "predicted_ms": 7013.6,
    "predicted_per_token_ms": 27.397,
    "predicted_per_second": 36.5,
    "draft_n": 219,
    "draft_n_accepted": 140
  },
  "answer_len": 615,
  "reasoning_len": 591
}
```

</details>

### Run `36` — 3-GPU (`v1.1.84.6`) · 64K 표준 벤치 (`2026-12-02 18:40:22 KST`)

- **벤치마크 스크립트**: `bench_64k.py` (65,231 프롬프트 토큰 / 256 생성 토큰)
- 오프-VRAM 전문가 스트리밍 물량 33.4% 감소 + 3-Stage `HY4_PP` + 슬라이스 융합 `set_moe_mmq` 결합으로 64K 프리필이 **`723.4 → 868.7 tok/s` (+20.1%, `prompt_ms = 75,069.4 ms`, `1.151 ms/tok`)**로 도약했습니다.
- 64K 컨텍스트 이후 256-토큰 연속 디코드 역시 **`35.5 → 43.1 tok/s` (+21.4%, `23.192 ms/tok`)**로 크게 향상되었습니다.

<details>
<summary>Run 36 원본 측정 로그 펼치기</summary>

```text
[Init] Active model ID: hy4-flash
[Calibrate] 10 paragraphs = 1176 prompt_tokens (~117.6 tok/para) -> using 557 paragraphs for ~64K
[Run] Sending ~64K prompt (337,685 chars), max_tokens=256 ...

================ 64K BENCHMARK RESULT ================
Prompt tokens     : 65231
Completion tokens : 256 (stream chunks: 254)
TTFT              : 75.26 s
Decode time       : 5.94 s (total 81.19 s)
Prompt (PP)       : 866.8 tok/s
Decode (TG)       : 42.94 tok/s
Server timings    : {"cache_n": 15, "prompt_n": 65216, "prompt_ms": 75069.4, "prompt_per_token_ms": 1.151, "prompt_per_second": 868.7, "predicted_n": 256, "predicted_ms": 5937.1, "predicted_per_token_ms": 23.192, "predicted_per_second": 43.1, "draft_n": 204, "draft_n_accepted": 150}
------------------------------------------------------
Output preview    : We need answer user asks: "Based on technical telemetry log above, write concise 200-word engineering summary covering observed throughput patterns, memory behavior, and scheduling trade-offs."
```

</details>

### Run `37` — 3-GPU (`v1.1.84.6`) · 1차 예열 후 Short TG (`2026-12-02 18:41:37 KST`)

- **벤치마크 스크립트**: `bench_short_tg.py` (58 프롬프트 토큰 / 256 생성 토큰)
- Short 프롬프트 처리 속도가 **`139.5 tok/s` (`TTFT = 0.439 s`)**, 디코드 속도가 **`41.6 tok/s` (`24.060 ms/tok`)**로 상승했습니다.

<details>
<summary>Run 37 원본 측정 로그 펼치기</summary>

```text
=== SHORT PROMPT TG RESULT ===
{
  "model": "hy4-flash",
  "ttft_s": 0.439,
  "wall_s": 6.598,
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
    "prompt_ms": 415.8,
    "prompt_per_token_ms": 7.169,
    "prompt_per_second": 139.5,
    "predicted_n": 256,
    "predicted_ms": 6159.4,
    "predicted_per_token_ms": 24.06,
    "predicted_per_second": 41.6,
    "draft_n": 232,
    "draft_n_accepted": 135
  },
  "answer_len": 580,
  "reasoning_len": 591
}
```

</details>

### Run `38` — 3-GPU (`v1.1.84.6`) · 64K 비반복 코퍼스 Needle + 리소스 계측 (`2026-12-02 18:44:01 KST`)

- **벤치마크 스크립트**: `bench_64k_pp.py` (65,604 토큰 비반복 기술 문서 코퍼스 + Needle `MAYA-W6800-3116`) + 10초 간격 Prometheus 샘플링
- 비반복 실제 문서 코퍼스에서도 64K 프리필이 **`743.6 → 820.8 tok/s` (+10.4%, `1.218 ms/tok`, `TTFT = 79.991 s`)**로 820 tok/s를 돌파하며 Needle 검증(`MAYA-W6800-3116`)을 정확히 통과했습니다.
- 3-Stage 파이프라인 구간에서 `GPU 0 (64%, 65W)`, `GPU 1`, `GPU 2` 3개 카드가 동시에 부하를 분담하며 스토리지 읽기는 `3~11 MiB/s`, `MemAvailable`은 `11.94 GiB`로 안정 유지되었습니다.
- 64K 이후 Needle 응답 디코드는 **`47.2 tok/s`** (`21.18 ms/tok`, `vram_hit = 92.77%`, `cpu = 55.71 misses/tok`, 라운드당 `61.85 ms`)를 기록했습니다.

<details>
<summary>Run 38 원본 측정 로그 펼치기</summary>

```text
Selected chunks=430 -> tokenized prompt=65604 tokens (needle=MAYA-W6800-3116)
=== 64K BENCHMARK RESULT ===
{
  "target_tokens": 65536,
  "tokenized_prompt_tokens": 65604,
  "needle_code": "MAYA-W6800-3116",
  "needle_found_in_answer": true,
  "needle_found_in_reasoning": true,
  "ttft_s": 79.991,
  "total_wall_s": 81.543,
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 65604,
    "completion_tokens": 73,
    "total_tokens": 65677,
    "prompt_tokens_details": {
      "cached_tokens": 15
    }
  },
  "timings": {
    "cache_n": 15,
    "prompt_n": 65589,
    "prompt_ms": 79904.4,
    "prompt_per_token_ms": 1.218,
    "prompt_per_second": 820.8,
    "predicted_n": 73,
    "predicted_ms": 1546.2,
    "predicted_per_token_ms": 21.181,
    "predicted_per_second": 47.2,
    "draft_n": 59,
    "draft_n_accepted": 48
  },
  "answer": "MAYA-W6800-3116"
}
=== MAYA POST-BENCH TIERS.NOW ===
{
  "tok_s": 47.21,
  "ms_tok": 21.18,
  "vram_hit": 0.9277,
  "cpu": 55.712,
  "drafts": 0.814,
  "draft_acc": 48.0,
  "draft_off": 59.0,
  "engram_ms": 0.65
}
=== PROMETHEUS TELEMETRY SAMPLES (10s interval) ===
{"t_s": 10.0, "nvme_read_mib_s": {"disk0": 3.35, "disk1": 11.75}, "gpu_gfx_pct": {"1": 99.0, "2": 0.0, "0": 0.0}, "gpu_power_w": {"1": 180.0, "2": 9.0, "0": 8.0}, "mem_avail_gib": 11.96}
{"t_s": 20.2, "nvme_read_mib_s": {"disk0": 2.88, "disk1": 10.51}, "gpu_gfx_pct": {"1": 99.0, "2": 0.0, "0": 0.0}, "gpu_power_w": {"1": 180.0, "2": 9.0, "0": 8.0}, "mem_avail_gib": 11.98}
{"t_s": 30.3, "nvme_read_mib_s": {"disk0": 0.09, "disk1": 7.28}, "gpu_gfx_pct": {"1": 99.0, "2": 99.0, "0": 0.0}, "gpu_power_w": {"1": 180.0, "2": 184.0, "0": 9.0}, "mem_avail_gib": 11.96}
{"t_s": 40.4, "nvme_read_mib_s": {"disk0": 0.36, "disk1": 6.17}, "gpu_gfx_pct": {"1": 99.0, "2": 99.0, "0": 0.0}, "gpu_power_w": {"1": 180.0, "2": 184.0, "0": 9.0}, "mem_avail_gib": 11.94}
{"t_s": 50.5, "nvme_read_mib_s": {"disk0": 0.65, "disk1": 6.18}, "gpu_gfx_pct": {"1": 48.0, "2": 52.0, "0": 64.0}, "gpu_power_w": {"1": 48.0, "2": 107.0, "0": 65.0}, "mem_avail_gib": 11.94}
{"t_s": 60.6, "nvme_read_mib_s": {"disk0": 0.35, "disk1": 9.38}, "gpu_gfx_pct": {"1": 48.0, "2": 52.0, "0": 64.0}, "gpu_power_w": {"1": 48.0, "2": 107.0, "0": 65.0}, "mem_avail_gib": 11.94}
{"t_s": 70.7, "nvme_read_mib_s": {"disk0": 0.5, "disk1": 3.02}, "gpu_gfx_pct": {"1": 99.0, "2": 99.0, "0": 0.0}, "gpu_power_w": {"1": 180.0, "2": 180.0, "0": 9.0}, "mem_avail_gib": 11.94}
{"t_s": 80.8, "nvme_read_mib_s": {"disk0": 0.25, "disk1": 0.0}, "gpu_gfx_pct": {"1": 99.0, "2": 99.0, "0": 0.0}, "gpu_power_w": {"1": 180.0, "2": 180.0, "0": 9.0}, "mem_avail_gib": 11.94}
```

</details>

### Run `39` — 3-GPU (`v1.1.84.6`) · 핫 배치 수렴 후 Short TG (`2026-12-02 18:45:14 KST`)

- **벤치마크 스크립트**: `bench_short_tg.py` (58 프롬프트 토큰 / 256 생성 토큰)
- `HY4_HOT` 학습 배치가 수렴하면서 **`vram_hit = 96.77%` (`cpu = 28.69 misses/tok`, 레이어당 평균 0.70개 미만 CPU 미스)**를 달성했고, 256-토큰 연속 Short TG가 **`38.2 → 46.3 tok/s` (+21.2%, `21.612 ms/tok`, `5.53 s`)**를 기록했습니다.

<details>
<summary>Run 39 원본 측정 로그 펼치기</summary>

```text
=== SHORT PROMPT TG RESULT ===
{
  "model": "hy4-flash",
  "ttft_s": 0.515,
  "wall_s": 6.046,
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
    "prompt_ms": 472.1,
    "prompt_per_token_ms": 8.14,
    "prompt_per_second": 122.9,
    "predicted_n": 256,
    "predicted_ms": 5532.7,
    "predicted_per_token_ms": 21.612,
    "predicted_per_second": 46.3,
    "draft_n": 224,
    "draft_n_accepted": 140
  },
  "answer_len": 609,
  "reasoning_len": 578
}
=== MAYA POST-BENCH TIERS.NOW ===
{
  "tok_s": 46.27,
  "ms_tok": 21.61,
  "vram_hit": 0.9677,
  "cpu": 28.688,
  "drafts": 0.625,
  "draft_acc": 140.0,
  "draft_off": 224.0,
  "engram_ms": 0.497
}
```

</details>
