#!/bin/sh
# Entrypoint for Project Maya AMD RDNA2 (gfx1030 / W6800 x2 + 6950 XT) container.
#
# Launch modes:
#   1. Explicit command passthrough (e.g. direct serve/server.py, /opt/maya/tests/*, bash):
#        docker run ... <image> /opt/maya/.venv/bin/python /opt/maya/serve/server.py --engine maya --config ...
#        docker run ... <image> /opt/maya/tests/hy4_plan_test
#   2. Direct serve/server.py flags (or leading "serve"):
#        docker run ... <image> --config /data/maya-hy4-hip.json --port 8080
#   3. Env-driven Unraid launch (no args):
#        -e MAYA_CONFIG=/data/maya-hy4-hip.json
#        -e MAYA_PACK=/data/pack/hy4-flash-maya-l
#        -e MAYA_GGUF_DIR=/models/Hy4-Flash-Maya-L   (auto-packs via tools/hy4/pack_gguf.py or tools/iq_pack.py)
#
# All defaults below are overridable via container `-e KEY=VALUE`.
set -eu

cd /opt/maya || exit 1

# ------------------------------------------------------------------------------
# 1. ROCm / HIP runtime & RDNA2 (gfx1030) Hy4-Flash 3-GPU PP/PSTREAM defaults
# ------------------------------------------------------------------------------
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export LD_LIBRARY_PATH="/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAYA_GGUF_PY="${MAYA_GGUF_PY:-/opt/maya/third_party/llama.cpp/gguf-py}"

# RDNA2 (gfx1030) ROCm/HIP stability
export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-10.3.0}"
export HSA_NO_SCRATCH_RECLAIM="${HSA_NO_SCRATCH_RECLAIM:-1}"
export GPU_PINNED_MIN_XFER_SIZE="${GPU_PINNED_MIN_XFER_SIZE:-1048576}"

# Container hygiene (self-update is a git fast-forward; disabled inside container)
export MAYA_UPDATE_CHECK="${MAYA_UPDATE_CHECK:-0}"

# Hy4-Flash (maya-hy4) RDNA2 (gfx1030) 3-GPU PP + Zero-Copy PSTREAM defaults (overridable via -e):
# - HY4_EG_RAM=auto / HY4_EG_POPULATE=auto: fit as much of the 63.4 GB Engram table + token_embd
#   into MADV_NOHUGEPAGE RAM as MemAvailable - 14 GiB allows, and warm the tail in OS page cache
# - HY4_PSTREAM=1 / HY4_LANE_RAM=1: zero-copy shared pinned anonymous RAM buffer for off-VRAM experts
# - HY4_LOAD_SEQ=0: parallel per-GPU weight load on NVMe (set =1 for HDDs)
# - HY4_STREAM_PIPE=1: double-buffered streamed experts (including TP=2 share=true when TP > 1)
# - HY4_EXPERT_MMQ=1 / HY4_DENSE_MMQ=1 / HY4_ATTN_FDOT2=1 / HY4_ATTN_FDOT2_DECODE=1 / HY4_ATTN_64H=1
# - HY4_HOT=1: hot expert tracking / start placement (persisted under /data/cache)
# - HY4_PP=1 / HY4_PIPE_BALANCE=1: 2/3-GPU 2-stage prompt pipelining + PCIe-aware 100% GPU0 residency
export HY4_PROMPT_F16="${HY4_PROMPT_F16:-1}"
export HY4_EG_RAM="${HY4_EG_RAM:-auto}"
export HY4_EG_POPULATE="${HY4_EG_POPULATE:-auto}"
export HY4_PSTREAM="${HY4_PSTREAM:-1}"
export HY4_LANE_RAM="${HY4_LANE_RAM:-1}"
export HY4_LOAD_SEQ="${HY4_LOAD_SEQ:-0}"
export HY4_STREAM_PIPE="${HY4_STREAM_PIPE:-1}"
export HY4_EXPERT_MMQ="${HY4_EXPERT_MMQ:-1}"
export HY4_DENSE_MMQ="${HY4_DENSE_MMQ:-1}"
export HY4_ATTN_FDOT2="${HY4_ATTN_FDOT2:-1}"
export HY4_ATTN_FDOT2_DECODE="${HY4_ATTN_FDOT2_DECODE:-1}"
export HY4_ATTN_64H="${HY4_ATTN_64H:-1}"
export HY4_ATTN_SUB="${HY4_ATTN_SUB:-512}"
export HY4_MTP_Q4K="${HY4_MTP_Q4K:-1}"
if [ -z "${HY4_FETCH:-}" ]; then
  case "${MAYA_HY4_PARALLEL:-}" in
    ""|0|1) export HY4_FETCH="auto" ;;
    *[!0-9]*) export HY4_FETCH="auto" ;;
    *)
      if [ "${MAYA_HY4_PARALLEL}" -gt 1 ] 2>/dev/null; then
        export HY4_FETCH="off"
      else
        export HY4_FETCH="auto"
      fi
      ;;
  esac
fi
export HY4_FETCH_CACHE="${HY4_FETCH_CACHE:-0}"
export HY4_CPU_SMT="${HY4_CPU_SMT:-auto}"
export HY4_HOT="${HY4_HOT:-1}"
export HY4_HOT_LEARN="${HY4_HOT_LEARN:-1}"
export HY4_HOT_ONLINE="${HY4_HOT_ONLINE:-64}"
export HY4_PP="${HY4_PP:-1}"
export HY4_PP_3STAGE="${HY4_PP_3STAGE:-1}"
export HY4_PP_4STAGE="${HY4_PP_4STAGE:-1}"
export HY4_PROMPT_PIPE="${HY4_PROMPT_PIPE:-$HY4_PP}"
export HY4_PIPE_BALANCE="${HY4_PIPE_BALANCE:-1}"
export MAYA_HY4_REPLY_REUSE="${MAYA_HY4_REPLY_REUSE:-1}"
# Disable AMD SMU-mailbox sensor polling (util/temp/power) by default on gfx1030 to avoid Navi21 GFXOFF/SMU lockups
# when an external GPU exporter is used (VRAM and PCIe link stats remain enabled; set MAYA_GPU_SENSORS=1 to re-enable).
export MAYA_GPU_SENSORS="${MAYA_GPU_SENSORS:-0}"

# When explicitly requesting TP > 1 (e.g. MAYA_HY4_TP=2 on 2x W6800 + 6950 XT Head/MTP),
# enable CPU lane for off-VRAM experts by default unless HY4_TP_LANE=0 was explicitly set.
case "${MAYA_HY4_TP:-}" in
  ""|auto|0|1) ;;
  *[!0-9]*) ;;
  *)
    if [ "${MAYA_HY4_TP}" -gt 1 ] 2>/dev/null; then
      export HY4_TP_LANE="${HY4_TP_LANE:-1}"
    fi
    ;;
esac

# Optional Hy4 prompt/decode slot cache convenience aliases
if [ -n "${MAYA_HY4_SLOT_MAX_GB:-}" ] && [ -z "${MAYA_HY4_SLOT_GB:-}" ]; then
  export MAYA_HY4_SLOT_GB="$MAYA_HY4_SLOT_MAX_GB"
fi

# Belt-and-suspenders: unset HY4_PROF when set to 0 or empty so scripts/binaries always see it disabled
case "${HY4_PROF:-}" in
  ""|0) unset HY4_PROF ;;
esac

# Headless Unraid GLM-5.3 RDNA2 (gfx1030) defaults (all overridable via -e)
export MAYA_GLM_RESERVE_MB="${MAYA_GLM_RESERVE_MB:-700}"
export MAYA_GLM_MV_RDNA="${MAYA_GLM_MV_RDNA:-1}"
export MAYA_GLM_PREFILL_FDOT2="${MAYA_GLM_PREFILL_FDOT2:-1}"
export MAYA_GLM_PREFILL_HH="${MAYA_GLM_PREFILL_HH:-1}"
export MAYA_PREFILL_FAST_DEQUANT="${MAYA_PREFILL_FAST_DEQUANT:-1}"
export MAYA_GLM_P2P="${MAYA_GLM_P2P:-1}"

PYBIN="/opt/maya/.venv/bin/python"
SERVER="/opt/maya/serve/server.py"
HOST="${MAYA_HOST:-${HOST:-0.0.0.0}}"
PORT="${MAYA_PORT:-${PORT:-8080}}"
DATA_DIR="${MAYA_DATA:-/data}"
CACHE_DIR="${MAYA_CACHE_DIR:-$DATA_DIR/cache}"

# Persist startup calibration & learned HY4_HOT expert placement under /data/cache
# so container updates (Unraid Force Update) skip ~5-min re-measurements and keep hot expert scores.
setup_persistent_cache() {
  _cfg_arg="${1:-}"
  if [ -d "$DATA_DIR" ] && [ -w "$DATA_DIR" ]; then
    mkdir -p "$CACHE_DIR" 2>/dev/null || true
  fi
  if [ -d "$CACHE_DIR" ] && [ -w "$CACHE_DIR" ]; then
    export MAYA_GLM_CPU_CAL="${MAYA_GLM_CPU_CAL:-$CACHE_DIR/glm-cpu-cal.txt}"
    export HY4_Q4X_FILE="${HY4_Q4X_FILE:-$CACHE_DIR/hy4-cpu-lane.txt}"
    export HY4_ROUTE_FILE="${HY4_ROUTE_FILE:-$CACHE_DIR/hy4-prompt-route.txt}"
    export HY4_DRAFT_FILE="${HY4_DRAFT_FILE:-$CACHE_DIR/hy4-drafting.txt}"
    export HY4_FETCH_FILE="${HY4_FETCH_FILE:-$CACHE_DIR/hy4-fetch.txt}"
    if [ -z "${HY4_HOT_FILE:-}" ] && [ -n "$_cfg_arg" ] && [ -f "$_cfg_arg" ]; then
      _hot="$("$PYBIN" - "$_cfg_arg" "$CACHE_DIR" <<'PYHOT'
import json, pathlib, re, sys
try:
    cfg = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
except Exception:
    sys.exit(0)
args = cfg.get("args") or []
if "hy4" not in str(cfg.get("exe", "")) and "--pack" not in args:
    sys.exit(0)
pack = pathlib.Path(args[args.index("--pack") + 1]) if "--pack" in args[:-1] else None
name = "" if pack is None else (pack.parent.name if pack.name == "maya-hy4" else pack.name)
name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "model"
print(str(pathlib.Path(sys.argv[2]) / f"hy4-expert-hot-{name}.bin"))
PYHOT
)"
      if [ -n "$_hot" ]; then
        export HY4_HOT_FILE="$_hot"
      fi
    fi
  fi
}

# Warn if host CPU lacks AVX2 (Haswell Xeon E5-2666 v3 has AVX2; older CPUs do not)
if [ -r /proc/cpuinfo ] && grep -q '^flags' /proc/cpuinfo && ! grep -m1 '^flags' /proc/cpuinfo | grep -qw avx2; then
  echo "[maya-gfx1030] WARNING: host CPU lacks AVX2; portable AVX2 binaries may raise SIGILL." >&2
fi

# ------------------------------------------------------------------------------
# 2. Mode 1: Explicit command passthrough
# ------------------------------------------------------------------------------
if [ "$#" -gt 0 ]; then
  case "$1" in
    serve)
      shift
      ;;
    -*)
      ;;
    *)
      exec "$@"
      ;;
  esac

  # Mode 2: Direct serve/server.py flags (fill missing --engine / --host / --port / --config)
  has_engine=0
  has_host=0
  has_port=0
  has_config=0
  mode2_cfg=""
  prev_is_cfg=0
  for arg in "$@"; do
    if [ "$prev_is_cfg" -eq 1 ]; then
      mode2_cfg="$arg"
      prev_is_cfg=0
      continue
    fi
    case "$arg" in
      --engine|--engine=*) has_engine=1 ;;
      --host|--host=*)     has_host=1 ;;
      --port|--port=*)     has_port=1 ;;
      --config)            has_config=1; prev_is_cfg=1 ;;
      --config=*)          has_config=1; mode2_cfg="${arg#--config=}" ;;
    esac
  done
  if [ "$has_config" -eq 0 ] && [ -n "${MAYA_CONFIG:-}" ]; then
    mode2_cfg="$MAYA_CONFIG"
    set -- --config "$MAYA_CONFIG" "$@"
  fi
  setup_persistent_cache "$mode2_cfg"
  if [ "$has_port" -eq 0 ]; then
    set -- --port "$PORT" "$@"
  fi
  if [ "$has_host" -eq 0 ]; then
    set -- --host "$HOST" "$@"
  fi
  if [ "$has_engine" -eq 0 ]; then
    set -- --engine maya "$@"
  fi
  exec "$PYBIN" "$SERVER" "$@"
fi

# ------------------------------------------------------------------------------
# 3. Mode 3: Env-driven launch (MAYA_CONFIG / MAYA_PACK / MAYA_GGUF / MAYA_GGUF_DIR)
# ------------------------------------------------------------------------------
CFG=""

if [ -n "${MAYA_CONFIG:-}" ]; then
  if [ ! -f "$MAYA_CONFIG" ]; then
    echo "[maya-gfx1030] ERROR: MAYA_CONFIG='$MAYA_CONFIG' does not exist." >&2
    exit 1
  fi
  CFG="$MAYA_CONFIG"
elif [ -n "${MAYA_PACK:-}" ] || [ -n "${MAYA_GGUF:-}" ] || [ -n "${MAYA_GGUF_DIR:-}" ]; then
  mkdir -p "$DATA_DIR"
  CFG="$("$PYBIN" - <<'PYEOF'
import importlib.util, json, os, pathlib, re, shutil, subprocess, sys

sys.path.insert(0, "/opt/maya/tools")
import maya_quants as Q

data_dir = pathlib.Path(os.environ.get("MAYA_DATA") or "/data")
pack_env = (os.environ.get("MAYA_PACK") or "").strip()
gguf_env = (os.environ.get("MAYA_GGUF") or "").strip()
gguf_dir_env = (os.environ.get("MAYA_GGUF_DIR") or "").strip()
engine_env = (os.environ.get("MAYA_ENGINE") or "").strip().lower()

_hy4_pack_mod = None
def _hy4_pack():
    global _hy4_pack_mod
    if _hy4_pack_mod is None:
        spec = importlib.util.spec_from_file_location("hy4_pack_gguf", "/opt/maya/tools/hy4/pack_gguf.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _hy4_pack_mod = mod
    return _hy4_pack_mod

def inspect_gguf(path: pathlib.Path):
    try:
        g = _hy4_pack().Gguf(path)
        return g.kv.get("general.architecture"), g.kv.get("general.type"), g.kv.get("split.index")
    except (Exception, SystemExit):
        return None, None, None

def build_cjk_ban_args(pack_dir: pathlib.Path, tag: str, prefix: str, env_name: str, data_dir: pathlib.Path) -> list[str]:
    cfg = (os.environ.get(env_name) or "").strip().lower()
    if cfg in ("", "0", "off", "false", "no", "none"):
        return []
    if cfg not in ("answer", "1", "on", "true", "yes", "all"):
        sys.exit(f"[maya-gfx1030] ERROR: {env_name}='{cfg}' must be off, answer, or all.")
    ban_scope = "all" if cfg == "all" else "answer"
    vocab_path = pack_dir / "tokenizer" / "vocab.json"
    tok_json_path = pack_dir / "tokenizer" / "tokenizer.json"
    src_path = vocab_path if vocab_path.is_file() else (tok_json_path if tok_json_path.is_file() else None)
    if src_path is None:
        return []
    cache_root = pathlib.Path(os.environ.get("MAYA_CACHE_DIR") or str(data_dir / "cache"))
    cache_root.mkdir(parents=True, exist_ok=True)
    ban_file = cache_root / f"{prefix}-ban-cjk-{tag}.txt"
    need_gen = (not ban_file.is_file()) or (ban_file.stat().st_mtime < src_path.stat().st_mtime)
    if need_gen:
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = list(bs)
        n_ext = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n_ext)
                n_ext += 1
        u2b = {chr(c): b for b, c in zip(bs, cs)}

        def _has_cjk(s: str) -> bool:
            for ch in s:
                o = ord(ch)
                if (0x3400 <= o <= 0x4DBF) or (0x4E00 <= o <= 0x9FFF) or (0xF900 <= o <= 0xFAFF) or (0x20000 <= o <= 0x2CEAF):
                    return True
            return False

        raw = json.loads(src_path.read_text(encoding="utf-8"))
        vocab = raw.get("model", {}).get("vocab", {}) if (src_path.name == "tokenizer.json" and isinstance(raw, dict)) else raw
        banned = []
        if isinstance(vocab, dict):
            for tok_s, tok_id in vocab.items():
                if not isinstance(tok_id, int):
                    continue
                if tok_s.startswith("<") and tok_s.endswith(">"):
                    continue
                hit = _has_cjk(tok_s)
                if not hit and all(ch in u2b for ch in tok_s):
                    dec = bytes(u2b[ch] for ch in tok_s).decode("utf-8", errors="ignore")
                    hit = _has_cjk(dec)
                if hit:
                    banned.append(tok_id)
        banned.sort()
        ban_file.write_text(" ".join(str(i) for i in banned) + "\n", encoding="utf-8")
        sys.stderr.write(f"[maya-gfx1030] {prefix.upper()} CJK ban: generated {len(banned)} token IDs -> {ban_file} (scope={ban_scope})\n")
    else:
        cnt = len(ban_file.read_text(encoding="utf-8").split())
        sys.stderr.write(f"[maya-gfx1030] {prefix.upper()} CJK ban: cached {cnt} token IDs from {ban_file} (scope={ban_scope})\n")
    return ["--ban-tokens", str(ban_file), "--ban-scope", ban_scope]

def slug_for(path: pathlib.Path) -> str:
    stem = re.sub(r"-00001-of-\d+$", "", path.stem if path.suffix else path.name, flags=re.I)
    return re.sub(r"[^a-z0-9._-]+", "-", stem.lower()).strip("-") or "maya-model"

def detect_family() -> str:
    if engine_env in ("hy4", "glm"):
        return engine_env
    if pack_env:
        p = pathlib.Path(pack_env)
        if (p / "hy4.txt").is_file() or (p / "maya-hy4" / "hy4.txt").is_file():
            return "hy4"
        if (p / "index.txt").is_file():
            return "glm"
    if gguf_env:
        p = pathlib.Path(gguf_env)
        if p.is_file():
            arch, _, _ = inspect_gguf(p)
            if arch == "hy_v4_flash":
                return "hy4"
    if gguf_dir_env:
        d = pathlib.Path(gguf_dir_env)
        if d.is_dir():
            for f in sorted(d.glob("*.gguf")):
                if f.is_file():
                    arch, _, _ = inspect_gguf(f)
                    if arch == "hy_v4_flash":
                        return "hy4"
    return "glm"

def link_into(src: pathlib.Path, dst_dir: pathlib.Path, required_desc: str = "file"):
    link_path = dst_dir / src.name
    if link_path.is_symlink():
        if os.readlink(link_path) != str(src):
            try:
                link_path.unlink()
                os.symlink(str(src), str(link_path))
            except OSError as exc:
                sys.exit(f"[maya-gfx1030] ERROR: cannot update {required_desc} symlink {link_path} -> {src}: {exc}")
    elif not link_path.exists():
        try:
            dst_dir.mkdir(parents=True, exist_ok=True)
            os.symlink(str(src), str(link_path))
        except OSError as exc:
            if not (pack_env and (dst_dir / src.name).is_file()):
                sys.exit(f"[maya-gfx1030] ERROR: cannot place {required_desc} {link_path} -> {src}: {exc}")

gpus_raw = (os.environ.get("MAYA_GPUS") or "0,1").strip()
gpus = [int(x.strip()) for x in gpus_raw.split(",") if x.strip()]
ctx = int(os.environ.get("MAYA_CONTEXT") or "32768")
kv_fmt = (os.environ.get("MAYA_KV") or "").strip()
port = int(os.environ.get("MAYA_PORT") or os.environ.get("PORT") or "8080")
host = (os.environ.get("MAYA_HOST") or os.environ.get("HOST") or "0.0.0.0").strip()

family = detect_family()

if family == "hy4":
    src_dir = None
    if gguf_dir_env:
        d = pathlib.Path(gguf_dir_env)
        if not d.is_dir():
            sys.exit(f"[maya-gfx1030] ERROR: MAYA_GGUF_DIR='{d}' is not a directory.")
        src_dir = d
    elif gguf_env:
        p = pathlib.Path(gguf_env)
        if not p.is_file():
            sys.exit(f"[maya-gfx1030] ERROR: MAYA_GGUF='{p}' does not exist.")
        src_dir = p.parent

    if pack_env:
        p = pathlib.Path(pack_env)
        if (p / "maya-hy4" / "hy4.txt").is_file() or (not (p / "hy4.txt").is_file() and src_dir is not None and p.name != "maya-hy4"):
            model_dir = p
            pack_dir = p / "maya-hy4"
        else:
            pack_dir = p
            model_dir = p.parent
        tag = slug_for(model_dir if pack_dir.name == "maya-hy4" and model_dir.name else pack_dir)
    elif src_dir is not None:
        trunk = None
        for f in sorted(src_dir.glob("*.gguf")):
            if not f.is_file():
                continue
            arch, kind, split_idx = inspect_gguf(f)
            if arch == "hy_v4_flash" and kind in (None, "model") and "engram" not in f.name.lower():
                if split_idx == 0 or "-00001-of-" in f.name or trunk is None:
                    trunk = f
                    if split_idx == 0 or "-00001-of-" in f.name:
                        break
        tag = slug_for(trunk if trunk is not None else src_dir)
        model_dir = data_dir / "pack" / tag
        pack_dir = model_dir / "maya-hy4"
    else:
        sys.exit("[maya-gfx1030] ERROR: set MAYA_CONFIG, MAYA_PACK, MAYA_GGUF, or MAYA_GGUF_DIR.")

    ancestor = model_dir
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    can_write_model_dir = os.access(ancestor, os.W_OK)
    if can_write_model_dir:
        model_dir.mkdir(parents=True, exist_ok=True)
    if src_dir is not None and (can_write_model_dir or not pack_env):
        for f in sorted(src_dir.iterdir()):
            if f.is_file() and (f.suffix in (".gguf", ".dfly2") or "scales" in f.name.lower()):
                link_into(f, model_dir, "hy4 file")
        raw_gguf_files = sorted(src_dir.glob("*.gguf_file"))
        if raw_gguf_files:
            names = ", ".join(f.name for f in raw_gguf_files)
            print(f"[maya-gfx1030] NOTE: found '.gguf_file' file(s) ({names}); rename extension to '.gguf' for Hy4 indexing.",
                  file=sys.stderr, flush=True)
    for extra_var in ("MAYA_HY4_ENGRAM", "MAYA_HY4_MTP", "MAYA_HY4_MMPROJ", "MAYA_HY4_DRAFTER"):
        val = (os.environ.get(extra_var) or "").strip()
        if val:
            ep = pathlib.Path(val)
            if not ep.is_file():
                sys.exit(f"[maya-gfx1030] ERROR: {extra_var}='{ep}' does not exist.")
            if can_write_model_dir or not pack_env:
                link_into(ep, model_dir, extra_var)

    need_hy4 = [
        pack_dir / "hy4.txt",
        pack_dir / "tensors.txt",
        pack_dir / "tokenizer" / "vocab.json",
    ]
    need_reindex = not all(p.is_file() for p in need_hy4)
    reindex_reasons = []
    if not need_reindex and model_dir.is_dir():
        indexed_names = set()
        for line in (pack_dir / "tensors.txt").read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.strip().split(None, 2)
            if len(parts) == 3 and parts[0] == "file":
                indexed_names.add(pathlib.Path(parts[2]).name)
        for name in sorted(indexed_names):
            if not (model_dir / name).is_file():
                reindex_reasons.append(f"removed {name}")
        for f in sorted(model_dir.iterdir()):
            if f.suffix not in (".gguf", ".dfly2") or not f.is_file():
                continue
            if f.name not in indexed_names:
                arch, kind, _ = inspect_gguf(f)
                if arch in ("hy_v4_flash", "clip", "hy_v4_flash_dfly") or kind in ("mtp", "mmproj", "drafter"):
                    reindex_reasons.append(f"added {f.name}")
        scales_in_dir = sorted(p.name for p in model_dir.glob("*engram-scales*.bf16") if p.is_file())
        indexed_scales = ""
        for line in (pack_dir / "hy4.txt").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("engram_scales "):
                indexed_scales = line.split(None, 1)[1].strip()
                break
        if len(scales_in_dir) == 1 and scales_in_dir[0] != indexed_scales:
            reindex_reasons.append(f"engram_scales {scales_in_dir[0]}")
        if reindex_reasons and os.access(pack_dir, os.W_OK):
            need_reindex = True
    if need_reindex:
        if src_dir is None and not any(model_dir.glob("*.gguf")):
            sys.exit(f"[maya-gfx1030] ERROR: incomplete hy4 pack at '{pack_dir}' and no MAYA_GGUF/MAYA_GGUF_DIR provided.")
        pack_dir.mkdir(parents=True, exist_ok=True)
        reason_str = f" ({', '.join(reindex_reasons)})" if reindex_reasons else ""
        print(f"[maya-gfx1030] Indexing Hy4-Flash pack into {pack_dir} from {model_dir}{reason_str} ...", file=sys.stderr, flush=True)
        subprocess.run(
            [
                "/opt/maya/.venv/bin/python",
                "/opt/maya/tools/hy4/pack_gguf.py",
                "--model", str(model_dir),
                "--out", str(pack_dir),
            ],
            check=True,
            stdout=sys.stderr,
        )

    hy4_meta = {}
    for line in (pack_dir / "hy4.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        k, _, v = line.strip().partition(" ")
        if k:
            hy4_meta[k] = v.strip()

    has_vision = "vision.dim" in hy4_meta

    hy4_tp = (os.environ.get("MAYA_HY4_TP") or "auto").strip()
    hy4_reserve = (os.environ.get("MAYA_HY4_RESERVE_GB") or "0.7").strip()
    hy4_kv_stream = (os.environ.get("MAYA_HY4_KV_STREAMING") or "auto").strip().lower()
    if hy4_kv_stream not in ("auto", "on", "off"):
        sys.exit(f"[maya-gfx1030] ERROR: MAYA_HY4_KV_STREAMING='{hy4_kv_stream}' must be auto, on, or off.")

    args = [
        "--pack", str(pack_dir),
        "--max-context", str(ctx),
        "--tp", hy4_tp,
        "--reserve-gb", hy4_reserve,
        "--kv-streaming", hy4_kv_stream,
    ]

    hy4_main_gpu = (os.environ.get("MAYA_HY4_MAIN_GPU") or "").strip()
    if hy4_main_gpu:
        args += ["--main-gpu", hy4_main_gpu]

    hy4_layer_split = (os.environ.get("MAYA_HY4_LAYER_SPLIT") or "").strip()
    if hy4_layer_split:
        args += ["--layer-split", hy4_layer_split]

    hy4_kv = (os.environ.get("MAYA_HY4_KV") or kv_fmt or "").strip().lower()
    if hy4_kv:
        if hy4_kv in ("auto", "f16", "q8", "nvfp4", "rq4"):
            args += ["--kv", hy4_kv]
        else:
            print(f"[maya-gfx1030] WARNING: ignoring unsupported MAYA_HY4_KV/MAYA_KV='{hy4_kv}' for Hy4-Flash (supported: auto, f16, q8, nvfp4, rq4).",
                  file=sys.stderr, flush=True)

    hy4_drafting = (os.environ.get("MAYA_HY4_DRAFTING") or os.environ.get("MAYA_HY4_DRAFT") or "auto").strip().lower()
    if hy4_drafting in ("auto", "on", "off", "mtp", "dfly2"):
        args += ["--drafting", hy4_drafting]
    elif hy4_drafting in ("none", "0", "false"):
        args += ["--drafting", "off"]
    elif hy4_drafting in ("1", "true"):
        args += ["--drafting", "on"]
    else:
        sys.exit(f"[maya-gfx1030] ERROR: MAYA_HY4_DRAFTING='{hy4_drafting}' must be auto, on, off, mtp, or dfly2.")

    hy4_vision = (os.environ.get("MAYA_HY4_VISION") or "auto").strip().lower()
    if has_vision and hy4_vision in ("off", "0", "false", "no"):
        args += ["--vision", "off"]
    elif hy4_vision in ("on", "1", "true", "yes"):
        args += ["--vision", "on"]

    for env_k, flag in (
        ("MAYA_HY4_CHUNK", "--chunk"),
        ("MAYA_HY4_PARALLEL", "--parallel"),
        ("MAYA_HY4_CPU_THREADS", "--cpu-threads"),
        ("MAYA_HY4_VRAM_EXPERTS", "--vram-experts"),
        ("MAYA_HY4_SNAP_EVERY", "--snap-every"),
        ("MAYA_HY4_KV_RESIDENT", "--kv-resident"),
        ("MAYA_HY4_KV_SPILL", "--kv-spill"),
        ("MAYA_HY4_KV_SPILL_DIR", "--kv-spill-dir"),
        ("MAYA_HY4_DRAFT_N", "--draft"),
        ("MAYA_HY4_DRAFT_FLOOR", "--draft-floor"),
        ("MAYA_HY4_DRAFT_SURE", "--draft-sure"),
        ("MAYA_HY4_DRAFT_STREAK", "--draft-streak"),
    ):
        val = (os.environ.get(env_k) or "").strip()
        if val:
            args += [flag, val]

    if hy4_drafting not in ("off", "none", "0", "false"):
        dm = os.environ.get("MAYA_HY4_DRAFT_MORE")
        dm_val = "2" if dm is None else dm.strip()
        if dm_val:
            args += ["--draft-more", dm_val]

    hy4_eg_ram_cfg = (os.environ.get("MAYA_HY4_ENGRAM_RAM") or "").strip().lower()
    if hy4_eg_ram_cfg:
        if hy4_eg_ram_cfg in ("0", "off", "false", "no"):
            args += ["--engram-ram", "off"]
        elif hy4_eg_ram_cfg in ("1", "on", "true", "yes", "ram"):
            args += ["--engram-ram", "on"]
        elif hy4_eg_ram_cfg in ("2", "lock", "mlock"):
            args += ["--engram-ram", "lock"]
        elif hy4_eg_ram_cfg == "auto":
            args += ["--engram-ram", "auto"]
        else:
            sys.exit(f"[maya-gfx1030] ERROR: MAYA_HY4_ENGRAM_RAM='{hy4_eg_ram_cfg}' must be off, on, lock, or auto.")

    hy4_lane_ram_cfg = (os.environ.get("MAYA_HY4_LANE_RAM") or "").strip().lower()
    if hy4_lane_ram_cfg:
        if hy4_lane_ram_cfg in ("0", "off", "false", "no"):
            args += ["--lane-ram", "off"]
        elif hy4_lane_ram_cfg in ("1", "on", "true", "yes", "ram"):
            args += ["--lane-ram", "on"]
        elif hy4_lane_ram_cfg in ("2", "lock", "mlock"):
            args += ["--lane-ram", "lock"]
        else:
            sys.exit(f"[maya-gfx1030] ERROR: MAYA_HY4_LANE_RAM='{hy4_lane_ram_cfg}' must be off, on, or lock.")

    learned_profile = pack_dir / "expert-profile.bin"
    if learned_profile.is_file():
        args += ["--profile", str(learned_profile)]
    if os.environ.get("HY4_PROFILE_OUT") == "1" and os.access(pack_dir, os.W_OK):
        args += ["--profile-out", str(learned_profile)]

    args += build_cjk_ban_args(pack_dir, tag, "hy4", "MAYA_HY4_BAN_CJK", data_dir)

    sampling, effort = Q.MODEL_DEFAULTS["hy4"]
    cfg = {
        "exe": "/opt/maya/build-hip/maya-hy4",
        "backend": "hip",
        "args": args,
        "cwd": "/opt/maya",
        "tokenizer": str(pack_dir / "tokenizer"),
        "model_name": "hy4-flash",
        "gpu": gpus,
        "sampling": dict(sampling),
        "reasoning_effort": effort,
        "lib_dirs": ["/opt/rocm/lib"],
        "host": host,
        "port": port,
        "log": str(data_dir / f"maya-{tag}-hip.log"),
        "installer": {"family": "hy4"},
        # Keep env empty so container -e HY4_* overrides remain active without JSON shadowing
        "env": {},
    }
    cfg_path = data_dir / f"maya-{tag}-hip.json"
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print(str(cfg_path))
    sys.exit(0)

def find_first_gguf() -> pathlib.Path | None:
    if gguf_env:
        p = pathlib.Path(gguf_env)
        if not p.is_file():
            sys.exit(f"[maya-gfx1030] ERROR: MAYA_GGUF='{p}' does not exist.")
        return p
    if gguf_dir_env:
        d = pathlib.Path(gguf_dir_env)
        if not d.is_dir():
            sys.exit(f"[maya-gfx1030] ERROR: MAYA_GGUF_DIR='{d}' is not a directory.")
        cands = sorted(
            f for f in d.glob("*.gguf")
            if f.is_file() and not f.name.startswith("mmproj-") and not f.name.endswith("-vocab.gguf")
        )
        first = [f for f in cands if "-00001-of-" in f.name]
        if first:
            return first[0]
        if cands:
            return cands[0]
        sys.exit(f"[maya-gfx1030] ERROR: no model .gguf files found in MAYA_GGUF_DIR='{d}'.")
    return None

def resolve_shards(first: pathlib.Path) -> list[pathlib.Path]:
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first.name)
    if m:
        total = int(m.group(2))
        shards = [
            first.with_name(first.name[:m.start()] + f"-{i:05d}-of-{total:05d}.gguf")
            for i in range(1, total + 1)
        ]
    else:
        shards = [first]
    missing = [str(s) for s in shards if not s.is_file()]
    if missing:
        sys.exit(f"[maya-gfx1030] ERROR: missing model shard(s): {', '.join(missing)}")
    return shards

gguf_first = find_first_gguf()
if pack_env:
    pack_dir = pathlib.Path(pack_env)
    model_dir = pack_dir.parent
    tag = slug_for(pack_dir.parent if pack_dir.name == "pack" and pack_dir.parent.name else pack_dir)
elif gguf_first is not None:
    tag = slug_for(gguf_first)
    model_dir = data_dir / "pack" / tag
    pack_dir = model_dir / "pack"
else:
    sys.exit("[maya-gfx1030] ERROR: set MAYA_CONFIG, MAYA_PACK, MAYA_GGUF, or MAYA_GGUF_DIR.")

if gguf_first is not None:
    shards = resolve_shards(gguf_first)
    can_write_model_dir = os.access(model_dir if model_dir.exists() else model_dir.parent, os.W_OK)
    if can_write_model_dir:
        model_dir.mkdir(parents=True, exist_ok=True)
    for shard in shards:
        link_path = model_dir / shard.name
        if link_path.is_symlink():
            if os.readlink(link_path) != str(shard):
                try:
                    link_path.unlink()
                    os.symlink(str(shard), str(link_path))
                except OSError as exc:
                    sys.exit(f"[maya-gfx1030] ERROR: cannot update shard symlink {link_path} -> {shard}: {exc}")
        elif not link_path.exists():
            try:
                model_dir.mkdir(parents=True, exist_ok=True)
                os.symlink(str(shard), str(link_path))
            except OSError as exc:
                if not (pack_env and (model_dir / shard.name).is_file()):
                    sys.exit(f"[maya-gfx1030] ERROR: cannot place shard {link_path} -> {shard}: {exc}")
    for shard in shards:
        if not (model_dir / shard.name).is_file():
            sys.exit(f"[maya-gfx1030] ERROR: shard '{model_dir / shard.name}' missing beside pack '{pack_dir}'.")

need_pack = [
    pack_dir / "index.txt",
    pack_dir / "native_experts.txt",
    pack_dir / "dense.bin",
    pack_dir / "tokenizer" / "vocab.json",
]
if not all(p.is_file() for p in need_pack):
    if gguf_first is None:
        sys.exit(f"[maya-gfx1030] ERROR: incomplete pack at '{pack_dir}' and no MAYA_GGUF/MAYA_GGUF_DIR provided.")
    pack_dir.mkdir(parents=True, exist_ok=True)
    gguf_for_pack = model_dir / gguf_first.name
    gguf_arg = gguf_for_pack if gguf_for_pack.is_file() else gguf_first
    print(f"[maya-gfx1030] Indexing GGUF pack into {pack_dir} from {gguf_arg} ...", file=sys.stderr, flush=True)
    subprocess.run(
        [
            "/opt/maya/.venv/bin/python",
            "/opt/maya/tools/iq_pack.py",
            "--gguf", str(gguf_arg),
            "--out", str(pack_dir),
            "--compat-bf16",
        ],
        check=True,
        stdout=sys.stderr,
    )

tmpl_dst = pack_dir / "tokenizer" / "chat_template.jinja"
tmpl_src = pathlib.Path("/opt/maya/serve/glm5_chat_template.jinja")
if not tmpl_dst.is_file() and tmpl_src.is_file() and os.access(tmpl_dst.parent, os.W_OK):
    shutil.copyfile(tmpl_src, tmpl_dst)

kv_stream = (os.environ.get("MAYA_KV_STREAMING") or "on").strip()
layer_split = (os.environ.get("MAYA_LAYER_SPLIT") or "auto").strip()

args = [
    "--glm-pack", str(pack_dir),
    "--max-context", str(ctx),
    "--expert-cache", "auto",
    "--prefill", "auto",
    "--kv-streaming", kv_stream,
]
if kv_fmt:
    args += ["--kv", kv_fmt]
learned_profile = pack_dir / "expert-profile.bin"
shipped_profile = pathlib.Path("/opt/maya/data/expert-profile-glm.bin")
if learned_profile.is_file():
    args += ["--expert-profile", str(learned_profile)]
elif shipped_profile.is_file():
    args += ["--expert-profile", str(shipped_profile)]
if os.access(pack_dir, os.W_OK):
    args += ["--expert-profile-save", str(learned_profile)]
args += build_cjk_ban_args(pack_dir, tag, "glm", "MAYA_GLM_BAN_CJK", data_dir)

sampling, effort = Q.MODEL_DEFAULTS["glm"]
cfg = {
    "exe": "/opt/maya/build-hip/maya",
    "backend": "hip",
    "args": args,
    "cwd": "/opt/maya",
    "tokenizer": str(pack_dir / "tokenizer"),
    "model_name": "glm-5.3-flash",
    "gpu": gpus,
    "layer_split": layer_split,
    "sampling": dict(sampling),
    "reasoning_effort": effort,
    "lib_dirs": ["/opt/rocm/lib"],
    "host": host,
    "port": port,
    "log": str(data_dir / f"maya-{tag}-hip.log"),
    "env": {},
}

vision_mode = (os.environ.get("MAYA_VISION") or "off").strip().lower()
if vision_mode in ("gpu", "cpu", "1", "on", "true"):
    vdir_cands = []
    if os.environ.get("MAYA_VISION_DIR"):
        vdir_cands.append(pathlib.Path(os.environ["MAYA_VISION_DIR"]))
    if gguf_first is not None:
        vdir_cands.extend([gguf_first.parent / "vision", gguf_first.parent.parent / "vision"])
    vdir_cands.extend([pathlib.Path("/models/vision"), data_dir / "vision"])
    mmproj = next((d / "mmproj-GLM-5.3-Flash-F16.gguf" for d in vdir_cands if (d / "mmproj-GLM-5.3-Flash-F16.gguf").is_file()), None)
    vocab = next((d / "GLM-5.3-Flash-vocab.gguf" for d in vdir_cands if (d / "GLM-5.3-Flash-vocab.gguf").is_file()), None)
    if mmproj and vocab:
        use_gpu = vision_mode != "cpu"
        vexe = "/opt/maya/build-vision/bin/maya-vision" if use_gpu else "/opt/maya/build-vision-cpu/bin/maya-vision"
        cfg["vision"] = {"exe": vexe, "mmproj": str(mmproj), "model": str(vocab), "gpu": use_gpu}
    else:
        print("[maya-gfx1030] WARNING: MAYA_VISION enabled but mmproj/vocab files not found; starting text-only.", file=sys.stderr, flush=True)

cfg_path = data_dir / f"maya-{tag}-hip.json"
cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
print(str(cfg_path))
PYEOF
)"
else
  # Auto-discover a single existing config under /data
  found_cfg=""
  found_n=0
  for p in "$DATA_DIR"/maya-*.json; do
    [ -f "$p" ] || continue
    case "$p" in
      *.shared-settings.json) continue ;;
    esac
    found_cfg="$p"
    found_n=$((found_n + 1))
  done
  if [ "$found_n" -eq 1 ]; then
    CFG="$found_cfg"
  fi
fi

if [ -z "$CFG" ]; then
  cat >&2 <<'EOF'
[maya-gfx1030] No model config or GGUF source specified.
  Examples:
    - Existing config:       -e MAYA_CONFIG=/data/maya-hy4-flash-maya-l-hip.json
    - Auto-pack Hy4 GGUF:    -e MAYA_GGUF_DIR=/models/Hy4-Flash-Maya-L -v /path/to/gguf:/models:ro -v /path/to/appdata/maya:/data
    - Auto-pack GLM GGUF:    -e MAYA_GGUF_DIR=/models/Maya-S-v2-IQ2_XXS -v /path/to/models:/models:ro -v /path/to/appdata/maya:/data
    - Direct server:         docker run ... <image> /opt/maya/.venv/bin/python /opt/maya/serve/server.py --engine maya --config /data/cfg.json --host 0.0.0.0 --port 8080
    - Run Hy4 offline tests: docker run ... <image> /opt/maya/tests/hy4_plan_test
EOF
  exec "$PYBIN" "$SERVER" --help
fi

IMG_VER=""
if [ -r /opt/maya/image/version.txt ]; then
  IMG_VER="$(tr -d '[:space:]' < /opt/maya/image/version.txt)"
elif [ -r /opt/maya/VERSION ]; then
  _up="$(tr -d '[:space:]' < /opt/maya/VERSION)"
  if [ -r /opt/maya/docker/VERSION.gfx1030 ]; then
    _rev="$(tr -d '[:space:]' < /opt/maya/docker/VERSION.gfx1030)"
    IMG_VER="${_up}${_rev:+.$_rev}"
  else
    IMG_VER="$_up"
  fi
fi
if [ -n "$IMG_VER" ]; then
  echo "[maya-gfx1030] Image version: v$IMG_VER"
fi

setup_persistent_cache "$CFG"

if grep -q 'maya-hy4' "$CFG"; then
  echo "[maya-gfx1030] Starting Project Maya (Hy4-Flash, gfx1030) with config: $CFG"
  echo "[maya-gfx1030] Hy4 Defaults: HY4_PROMPT_F16=$HY4_PROMPT_F16 HY4_ATTN_SUB=$HY4_ATTN_SUB HY4_MTP_Q4K=$HY4_MTP_Q4K HY4_EG_RAM=$HY4_EG_RAM HY4_EG_POPULATE=$HY4_EG_POPULATE HY4_PSTREAM=$HY4_PSTREAM HY4_LANE_RAM=$HY4_LANE_RAM HY4_FETCH=$HY4_FETCH HY4_CPU_SMT=$HY4_CPU_SMT HY4_LOAD_SEQ=$HY4_LOAD_SEQ HY4_STREAM_PIPE=$HY4_STREAM_PIPE HY4_EXPERT_MMQ=$HY4_EXPERT_MMQ HY4_DENSE_MMQ=$HY4_DENSE_MMQ HY4_ATTN_FDOT2=$HY4_ATTN_FDOT2 HY4_ATTN_FDOT2_DECODE=$HY4_ATTN_FDOT2_DECODE HY4_ATTN_64H=$HY4_ATTN_64H HY4_HOT=$HY4_HOT HY4_HOT_ONLINE=$HY4_HOT_ONLINE HY4_PP=$HY4_PP HY4_PP_3STAGE=$HY4_PP_3STAGE HY4_PP_4STAGE=$HY4_PP_4STAGE HY4_PIPE_BALANCE=$HY4_PIPE_BALANCE HY4_TP_LANE=${HY4_TP_LANE:-auto} MAYA_GPU_SENSORS=$MAYA_GPU_SENSORS"
  if [ -n "${HY4_DRAFT_FILE:-}" ] || [ -n "${HY4_HOT_FILE:-}" ]; then
    echo "[maya-gfx1030] Persistent cache: dir=$CACHE_DIR draft=${HY4_DRAFT_FILE:-default} hot=${HY4_HOT_FILE:-default}"
  fi
else
  echo "[maya-gfx1030] Starting Project Maya (GLM-5.3, v${IMG_VER:-1.2.45}, gfx1030) with config: $CFG"
  echo "[maya-gfx1030] GLM RDNA2 Defaults: MAYA_GLM_RESERVE_MB=$MAYA_GLM_RESERVE_MB MAYA_GLM_MV_RDNA=$MAYA_GLM_MV_RDNA MAYA_GLM_PREFILL_FDOT2=$MAYA_GLM_PREFILL_FDOT2 MAYA_GLM_PREFILL_HH=$MAYA_GLM_PREFILL_HH MAYA_PREFILL_FAST_DEQUANT=$MAYA_PREFILL_FAST_DEQUANT MAYA_GLM_P2P=$MAYA_GLM_P2P MAYA_HIP_EXPERTS_LEGACY=${MAYA_HIP_EXPERTS_LEGACY:-0} MAYA_GPU_SENSORS=$MAYA_GPU_SENSORS"
fi

set -- --engine maya --config "$CFG" --host "$HOST" --port "$PORT"
if [ -n "${MAYA_GPUS:-}" ]; then
  set -- "$@" --gpu "$MAYA_GPUS"
fi
if [ -n "${MAYA_API_KEY:-}" ]; then
  set -- "$@" --api-key "$MAYA_API_KEY"
fi
if [ "${MAYA_DRY_RUN:-0}" = "1" ]; then
  echo "[maya-gfx1030] DRY_RUN config=$CFG"
  exit 0
fi
exec "$PYBIN" "$SERVER" "$@"
