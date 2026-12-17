#!/bin/sh
set -eu
# Run from repository root. No credentials, training state or database files are included.
python3 backend/scripts/download_models.py --verify
mkdir -p data/artifacts
tar --exclude='*/.cache' -czf data/artifacts/runtime-artifacts.tar.gz models/manifest.json models/user2-base models/gliner-n13 models/mmarco-mMiniLMv2-L12-H384-v1 models/rubert-mini-frida-stage2-onnx data/reference
tar -czf data/artifacts/private-ner.tar.gz models/gliner-n13
sha256sum data/artifacts/*.tar.gz > data/artifacts/SHA256SUMS
