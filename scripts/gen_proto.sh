#!/usr/bin/env bash
# Regenerate gRPC Python code from pipeline/rpc/pipeline.proto.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
"$PY" -m grpc_tools.protoc -I . --python_out=. --pyi_out=. --grpc_python_out=. pipeline/rpc/pipeline.proto
