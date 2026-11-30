#!/usr/bin/env bash
# Build dist/colab_bundle.zip (code + configs + notebooks, no data/results/weights) for upload to
# Google Drive: MyDrive/fake-image-project/colab_bundle.zip  (choose "Replace" if Drive asks).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo "uncommitted")
DIRTY=$(git status --porcelain 2>/dev/null | grep -v '^??' | head -1 || true)
{ echo "commit ${COMMIT}${DIRTY:+ (+uncommitted changes)}"; echo "built $(date -u +%Y-%m-%dT%H:%M:%SZ)"; } > VERSION
rm -f dist/colab_bundle.zip
zip -qr dist/colab_bundle.zip src deploy tests configs scripts notebooks requirements.txt requirements-colab.txt VERSION \
    -x '*/__pycache__/*' '*.pyc' '*/.ipynb_checkpoints/*' '*.DS_Store'
rm VERSION
echo "dist/colab_bundle.zip ($(du -h dist/colab_bundle.zip | cut -f1)), commit ${COMMIT}"
