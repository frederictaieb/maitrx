#!/bin/bash

set -e

cd "$(dirname "$0")"

source installers/common.sh

VENV=".venvs/maitrx"

configure_nvidia_libraries "$VENV"

"$VENV/bin/python" -m uvicorn \
    apps.maitrx.main:app \
    --host 0.0.0.0 \
    --port 8007