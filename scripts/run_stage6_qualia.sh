#!/usr/bin/env bash
# ==============================================================================
# CaMP-1 Stage 6 Unattended Quadrillion / Qualia Max Runner
# ==============================================================================
# Split strictly into two cost-isolated modes so ZERO paid A100 credits burn on CPU:
#   1. --cpu-prep         (Quadrillion free 0.00 cr CPU pod):
#        - Builds /tmp/venv on local SSD (symlinks .venv -> /tmp/venv)
#        - Verifies ALL Stage 4 data/ SHA-256 & MD5 hashes vs data/dataset_manifest.json
#        - Pre-tokenizes all 18 cohorts into stage_cache/tokens/*.pt (resumable)
#        - Runs all 5 folds of CPU-bound classical comparators (6B-comp-classical)
#   2. --gpu-block <1|2|3|4>  (Quadrillion A100 80GB pod):
#        - Ensures /tmp/venv has CUDA PyTorch + requirements.txt + requirements-bench.txt
#        - Executes unattended <90 min SIGTERM-hardened shards, auto-skipping .done.json:
#            Block 1: 6A-1 (50ep) -> 6A-2 (50ep) -> 6B-core-s0..s4 (5-seed ensemble)
#            Block 2: 6B-tropism-s0..s4 -> 6B-tropism-forked -> 6B-comp-neural -> 6B-comp-tabpfn
#            Block 3: 6C-loco across all Top-10 Strict-LOCO lineages (1 shard/lineage)
#            Block 4: 6C-moddrop (5 seeds) -> 6D (full 5-seed external eval: GSE2034, GSE7390,
#                     GSE25066, all 8 Tier 2 GEO, MetMap 500, DepMap 24Q4 1,000 nulls)
#                     -> repro.json write + SHA-256 verify -> git push audited results
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

CACHE_DIR="${CAMP1_CACHE_DIR:-stage_cache}"
OUT_DIR="${CAMP1_OUT_DIR:-results}"
VENV_SSD="/tmp/venv"
MAX_WALL_MIN="${CAMP1_MAX_WALL_MIN:-85}"
PUSH_REMOTE="${CAMP1_PUSH_REMOTE:-origin}"
PUSH_BRANCH="${CAMP1_PUSH_BRANCH:-main}"

mkdir -p "${CACHE_DIR}" "${OUT_DIR}"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_stage6_qualia.sh --cpu-prep
  bash scripts/run_stage6_qualia.sh --gpu-block <1|2|3|4>

Environment overrides:
  CAMP1_CACHE_DIR     Pre-tokenized cache & checkpoint dir (default: stage_cache)
  CAMP1_OUT_DIR       Results & .done.json output dir      (default: results)
  CAMP1_MAX_WALL_MIN  Soft SIGTERM wall cap per shard      (default: 85)
  CAMP1_NO_PUSH=1     Skip git commit/push at end of block
EOF
}

log() {
  printf '[%s] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"
}

# ------------------------------------------------------------------------------
# 1. SSD Virtualenv Setup (/tmp/venv -> .venv)
# ------------------------------------------------------------------------------
setup_venv() {
  local mode="$1"  # cpu | gpu
  local stamp="${VENV_SSD}/.camp1_${mode}_ready"

  if [ ! -x "${VENV_SSD}/bin/python" ]; then
    log "Creating local SSD virtualenv at ${VENV_SSD}..."
    python3 -m venv "${VENV_SSD}"
  fi

  if [ ! -L ".venv" ] || [ "$(readlink -f .venv)" != "${VENV_SSD}" ]; then
    rm -rf .venv
    ln -s "${VENV_SSD}" .venv
  fi

  if [ ! -f "${stamp}" ]; then
    log "Installing Python dependencies into ${VENV_SSD} (mode=${mode})..."
    .venv/bin/python -m pip install --upgrade pip wheel setuptools
    if [ "${mode}" = "cpu" ]; then
      .venv/bin/python -m pip install --prefer-binary \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt
    else
      # CUDA PyTorch + core + isolated benchmark stack (TabPFN v2 + BulkRNABert)
      .venv/bin/python -m pip install --prefer-binary -r requirements.txt
      .venv/bin/python -m pip install --prefer-binary -r requirements-bench.txt
    fi
    touch "${stamp}"
  else
    log "Reusing verified SSD virtualenv (${stamp})."
  fi
}

# ------------------------------------------------------------------------------
# 2. Cryptographic Stage 4 Data Hash Verification
# ------------------------------------------------------------------------------
verify_stage4_hashes() {
  log "Verifying ALL Stage 4 data/ hashes against data/dataset_manifest.json..."
  .venv/bin/python - <<'PY'
import hashlib, json, sys
from pathlib import Path

root = Path.cwd()
manifest_path = root / "data" / "dataset_manifest.json"
if not manifest_path.exists():
    print(f"ERROR: missing {manifest_path}", file=sys.stderr)
    sys.exit(1)

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
checks = []

def _walk(obj):
    if isinstance(obj, dict):
        rel = obj.get("local_path") or obj.get("path") or obj.get("rel_path")
        sha = obj.get("sha256")
        md5 = obj.get("md5") or obj.get("expected_md5")
        if isinstance(rel, str) and (isinstance(sha, str) or isinstance(md5, str)):
            p = Path(rel)
            if not p.is_absolute():
                p = root / rel
            checks.append((p, sha if isinstance(sha, str) and len(sha) == 64 else None, md5 if isinstance(md5, str) and len(md5) == 32 else None))
        for v in obj.values():
            _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            _walk(v)

_walk(manifest)
# Deduplicate by resolved path
seen = {}
for p, sha, md5 in checks:
    key = str(p)
    if key not in seen:
        seen[key] = (p, sha, md5)

missing, mismatched = [], []
verified = 0
for p, sha, md5 in seen.values():
    if not p.exists():
        missing.append(str(p))
        continue
    h_sha = hashlib.sha256() if sha else None
    h_md5 = hashlib.md5() if md5 else None
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            if h_sha:
                h_sha.update(chunk)
            if h_md5:
                h_md5.update(chunk)
    ok = True
    if h_sha and h_sha.hexdigest().lower() != sha.lower():
        mismatched.append(f"{p} (sha256 expected={sha[:12]} got={h_sha.hexdigest()[:12]})")
        ok = False
    if h_md5 and h_md5.hexdigest().lower() != md5.lower():
        mismatched.append(f"{p} (md5 expected={md5[:12]} got={h_md5.hexdigest()[:12]})")
        ok = False
    if ok:
        verified += 1

print(f"Stage 4 hash audit: verified={verified}/{len(seen)}, missing={len(missing)}, mismatched={len(mismatched)}")
if missing or mismatched:
    for m in missing[:20]:
        print(f"  MISSING: {m}", file=sys.stderr)
    for m in mismatched[:20]:
        print(f"  MISMATCH: {m}", file=sys.stderr)
    sys.exit(1)
PY
}

# ------------------------------------------------------------------------------
# 3. Resumable Shard Launcher (Auto-Skips Verified .done.json)
# ------------------------------------------------------------------------------
run_shard() {
  local shard_id="$1"
  shift
  local done_file="${OUT_DIR}/${shard_id}.done.json"

  if [ -f "${done_file}" ]; then
    log "[SKIP] ${shard_id} already completed (${done_file})."
    return 0
  fi

  log "[RUN]  Starting shard ${shard_id}..."
  while [ ! -f "${done_file}" ]; do
    .venv/bin/python -m src.train.qualia_runner \
      --shard-id "${shard_id}" \
      --stage-cache-dir "${CACHE_DIR}" \
      --checkpoint-dir "${CACHE_DIR}" \
      --output-dir "${OUT_DIR}" \
      --max-wall-minutes "${MAX_WALL_MIN}" \
      "$@"

    if [ ! -f "${done_file}" ]; then
      log "[RESUME] Shard ${shard_id} flushed atomic checkpoint cleanly; continuing next segment..."
    fi
  done
  log "[DONE] Shard ${shard_id} verified (${done_file})."
}

# ------------------------------------------------------------------------------
# 4. Private GitHub Result Push Helper (Audited Tables/Manifests Only; No *.pt)
# ------------------------------------------------------------------------------
push_results_to_github() {
  local label="$1"
  if [ "${CAMP1_NO_PUSH:-0}" = "1" ]; then
    log "Skipping git push (CAMP1_NO_PUSH=1)."
    return 0
  fi
  if ! git remote get-url "${PUSH_REMOTE}" >/dev/null 2>&1; then
    log "No git remote '${PUSH_REMOTE}' configured; skipping push."
    return 0
  fi

  log "Committing & pushing audited results (${label}) to ${PUSH_REMOTE}/${PUSH_BRANCH}..."
  git add -f "${OUT_DIR}"/*.done.json "${OUT_DIR}"/*.json "${OUT_DIR}"/*.parquet 2>/dev/null || true
  if [ -d "${OUT_DIR}/raw_predictions" ]; then
    git add "${OUT_DIR}/raw_predictions"/*.parquet "${OUT_DIR}/raw_predictions"/*.jsonl.gz 2>/dev/null || true
  fi
  if ! git diff --cached --quiet; then
    git commit -m "stage6: ${label} audited results & manifests"
    git push "${PUSH_REMOTE}" "${PUSH_BRANCH}"
  else
    log "No new tracked result changes to push for ${label}."
  fi
}

# ------------------------------------------------------------------------------
# 5. Mode Dispatch: --cpu-prep vs --gpu-block <1|2|3|4>
# ------------------------------------------------------------------------------
run_cpu_prep() {
  log "=== CaMP-1 Stage 6 CPU-PREP (Free 0.00 cr Pod) ==="
  setup_venv cpu
  verify_stage4_hashes

  log "Building full pre-tokenized stage_cache/tokens/*.pt across all 18 cohorts (auto-skips cached shards)..."
  .venv/bin/python -m src.data.stage_cache_builder --cache-dir "${CACHE_DIR}" --seed 42

  log "Running CPU-bound classical comparators across folds 0..4 (6B-comp-classical)..."
  for FOLD in 0 1 2 3 4; do
    run_shard "6B-comp-classical-f${FOLD}" \
      --stage 6B-comp-classical \
      --fold "${FOLD}" \
      --seed "$((42 + FOLD))" \
      --device cpu \
      --no-amp-bf16
  done

  push_results_to_github "cpu-prep-classical"
  log "=== CPU-PREP COMPLETE ==="
  log "Next: Attach persistent volume with stage_cache/ to A100 80GB pod and run --gpu-block 1..4."
}

run_gpu_block() {
  local block="$1"
  log "=== CaMP-1 Stage 6 A100 GPU BLOCK ${block} ==="
  setup_venv gpu

  .venv/bin/python - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    print("ERROR: CUDA GPU not detected! Do not run --gpu-block on a CPU pod.", file=sys.stderr)
    sys.exit(1)
name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"GPU verified: {name} ({vram_gb:.1f} GiB VRAM), bf16_supported={torch.cuda.is_bf16_supported()}")
PY

  if [ ! -f "${CACHE_DIR}/cache_index.json" ]; then
    log "ERROR: ${CACHE_DIR}/cache_index.json not found! Run --cpu-prep first on free CPU pod." >&2
    exit 1
  fi

  case "${block}" in
    1)
      # Block 1: 6A SSL (2 x 50 ep = 100 ep) + 6B-Core 5-Member Deep Ensemble (~7.0h total)
      run_shard "6A-1" \
        --stage 6A --fold 0 --seed 42 --epochs 50 --batch-size 256 --lr 3e-4 --device cuda
      run_shard "6A-2" \
        --stage 6A --fold 0 --seed 42 --epochs 50 --batch-size 256 --lr 1.5e-4 \
        --init-checkpoint "${OUT_DIR}/6A-1_core_ssl.pt" --device cuda

      for S in 0 1 2 3 4; do
        run_shard "6B-core-s${S}" \
          --stage 6B-core --fold "${S}" --seed "$((42 + S))" --epochs 30 --batch-size 256 --lr 3e-4 \
          --init-checkpoint "${OUT_DIR}/6A-2_core_ssl.pt" --device cuda
      done
      push_results_to_github "gpu-block-1-core"
      ;;

    2)
      # Block 2: 6B-Tropism-Frozen (5 seeds) + 6B-Tropism-Forked + Neural & TabPFN v2 Comparators (~10.1h total)
      for S in 0 1 2 3 4; do
        run_shard "6B-tropism-s${S}" \
          --stage 6B-tropism-frozen --fold "${S}" --seed "$((42 + S))" --epochs 30 --batch-size 256 --lr 5e-4 \
          --init-checkpoint "${OUT_DIR}/6B-core-s${S}_core_model.pt" --device cuda
      done

      run_shard "6B-tropism-forked" \
        --stage 6B-tropism-forked --fold 0 --seed 42 --epochs 20 --batch-size 256 --lr 1e-4 \
        --init-checkpoint "${OUT_DIR}/6B-core-s0_core_model.pt" --device cuda

      for FOLD in 0 1 2 3 4; do
        run_shard "6B-comp-neural-f${FOLD}" \
          --stage 6B-comp-neural --fold "${FOLD}" --seed "$((42 + FOLD))" --epochs 40 --batch-size 128 --device cuda
      done

      for FOLD in 0 1 2 3 4; do
        run_shard "6B-comp-tabpfn-f${FOLD}" \
          --stage 6B-comp-tabpfn --fold "${FOLD}" --seed "$((42 + FOLD))" --device cuda
      done
      push_results_to_github "gpu-block-2-tropism-comparators"
      ;;

    3)
      # Block 3: 100% Inductive Strict-LOCO across Top-10 MSK-MET Lineages (~14.2h total)
      declare -a LOCO_LINEAGES=(
        "Non-Small Cell Lung Cancer"
        "Colorectal Cancer"
        "Breast Cancer"
        "Prostate Cancer"
        "Pancreatic Cancer"
        "Endometrial Cancer"
        "Bladder Cancer"
        "Hepatobiliary Cancer"
        "Esophagogastric Cancer"
        "Ovarian Cancer"
      )
      for LIN in "${LOCO_LINEAGES[@]}"; do
        SLUG="$(echo "${LIN}" | tr '[:upper:] ' '[:lower:]-' | tr -cd 'a-z0-9-')"
        run_shard "6C-loco-${SLUG}" \
          --stage 6C-loco --fold 0 --seed 42 --epochs 50 --batch-size 256 --lr 3e-4 \
          --strict-loco-lineage "${LIN}" --device cuda
      done
      push_results_to_github "gpu-block-3-strict-loco"
      ;;

    4)
      # Block 4: 6C-ModDrop (5 seeds) + 6D Full 5-Seed External Eval + repro.json Verify + Push (~1.5h total)
      for S in 0 1 2 3 4; do
        run_shard "6C-moddrop-s${S}" \
          --stage 6C-moddrop --seed "$((42 + S))" --batch-size 256 \
          --init-checkpoint "${OUT_DIR}/6B-core-s${S}_core_model.pt" --device cuda
      done

      run_shard "6D-external-ensemble" \
        --stage 6D --seed 42 --batch-size 256 \
        --core-checkpoints \
          "${OUT_DIR}/6B-core-s0_core_model.pt" \
          "${OUT_DIR}/6B-core-s1_core_model.pt" \
          "${OUT_DIR}/6B-core-s2_core_model.pt" \
          "${OUT_DIR}/6B-core-s3_core_model.pt" \
          "${OUT_DIR}/6B-core-s4_core_model.pt" \
        --tropism-checkpoint "${OUT_DIR}/6B-tropism-s0_tropism_frozen.pt" \
        --device cuda

      log "Writing & verifying final SHA-256 repro.json across ${OUT_DIR}..."
      .venv/bin/python -m src.train.qualia_runner --write-repro --output-dir "${OUT_DIR}" --seed 42
      .venv/bin/python -m src.train.qualia_runner --verify-repro "${OUT_DIR}/repro.json"

      push_results_to_github "gpu-block-4-final-external-repro"
      log "=== ALL STAGE 6 GPU BLOCKS COMPLETE — STOP A100 POD IMMEDIATELY! ==="
      ;;

    *)
      echo "ERROR: --gpu-block must be 1, 2, 3, or 4 (got '${block}')." >&2
      usage
      exit 2
      ;;
  esac
}

# ------------------------------------------------------------------------------
# Main CLI Parse
# ------------------------------------------------------------------------------
if [ $# -lt 1 ]; then
  usage
  exit 2
fi

case "$1" in
  --cpu-prep)
    run_cpu_prep
    ;;
  --gpu-block)
    if [ $# -lt 2 ]; then
      echo "ERROR: --gpu-block requires an argument <1|2|3|4>." >&2
      usage
      exit 2
    fi
    run_gpu_block "$2"
    ;;
  -h|--help)
    usage
    exit 0
    ;;
  *)
    echo "ERROR: Unknown option '$1'." >&2
    usage
    exit 2
    ;;
esac
