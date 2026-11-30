#!/usr/bin/env bash
# Prepare a fresh Colab runtime. Called by the first cell of every notebook after the code bundle
# has been unzipped into /content/project.
#   bash scripts/colab_bootstrap.sh <DRIVE_ROOT> <notebook-tag>
# - installs the packages Colab is missing (requirements-colab.txt)
# - data/ -> /content/data (fast local disk, re-downloaded each session)
# - results/, checkpoints/, logs/, features/ -> Google Drive (persist across sessions)
# - records the exact environment in results/env/
set -euo pipefail
DRIVE_ROOT="$1"; TAG="${2:-nb}"
cd /content/project
pip install -q -r requirements-colab.txt
mkdir -p /content/data && ln -sfn /content/data data
for d in results checkpoints logs features; do
  mkdir -p "$DRIVE_ROOT/$d"; rm -rf "./$d"; ln -sfn "$DRIVE_ROOT/$d" "$d"
done
mkdir -p results/env
pip freeze > "results/env/pip_freeze_${TAG}.txt"
{ cat VERSION; date -u; echo "CPUs: $(nproc)"; free -h; df -h /content; nvidia-smi || echo "no GPU"; } > "results/env/runtime_${TAG}.txt" 2>&1
echo "bootstrap done: $(head -1 VERSION)"
