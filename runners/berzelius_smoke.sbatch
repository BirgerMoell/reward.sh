#!/usr/bin/env bash
#SBATCH --job-name=reward-sh-smoke
#SBATCH --account=naiss2026-XX-XXX
#SBATCH --partition=berzelius-a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/reward_sh_smoke_%j.out

# Smoke-test reward.sh packs on NAISS Berzelius (x86_64, Slurm, rootless Apptainer).
# Keeps caches out of $HOME; runs agent rollouts with --containall and no network.

set -euo pipefail

export REWARD_SH_ROOT="${REWARD_SH_ROOT:-$PWD}"
export APPTAINER_CACHEDIR="${SLURM_TMPDIR:-/tmp}/apptainer_cache"
export APPTAINER_TMPDIR="${SLURM_TMPDIR:-/tmp}/apptainer_tmp"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" logs

echo "=== 1. Running procedural selftest across all packs ==="
python3 "$REWARD_SH_ROOT/tools/selftest.py"

echo "=== 2. Exporting Harbor sample tasks ==="
python3 "$REWARD_SH_ROOT/tools/export_hf.py"

echo "=== 3. Grading KernelGym sample on exclusive GPU 0 ==="
SAMPLE_DIR=$(find "$REWARD_SH_ROOT/hf_dist/harbor_samples/kernel-gym" -mindepth 1 -maxdepth 1 -type d | head -n 1)
WORK_TMP=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/reward_sh_gpu_XXXXXX")
cp -r "$SAMPLE_DIR/environment/workspace" "$WORK_TMP/workspace"

# Run oracle inside workspace, then grade OUTSIDE via host-side gpu_bench_daemon.py
(cd "$WORK_TMP/workspace" && python3 "$SAMPLE_DIR/solution/oracle.py")
python3 "$REWARD_SH_ROOT/runners/gpu_bench_daemon.py" \
  --agent-workspace "$WORK_TMP/workspace" \
  --verify-script "$SAMPLE_DIR/tests/verify.py" \
  --hidden-spec "$SAMPLE_DIR/tests/hidden_spec.json" \
  --out-dir "$WORK_TMP/verifier_out" \
  --gpu 0 \
  --backend auto

cat "$WORK_TMP/verifier_out/metrics.json"
rm -rf "$WORK_TMP"
