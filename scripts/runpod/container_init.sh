#!/bin/bash
# Runs inside a RunPod Serverless worker at container startup.
# Clones / updates the repo, installs the tiny extra deps that the
# RunPod-provided PyTorch image is missing, then hands off to the
# handler loop. This is the "no custom Dockerfile" path.
#
# Endpoint "Container Start Command" in the RunPod UI:
#   bash -c "curl -sfL https://gitlab.com/eastriver/hirpa/-/raw/main/scripts/runpod/container_init.sh | bash"

set -euo pipefail

REPO_URL="${HIRPA_REPO_URL:-https://gitlab.com/eastriver/hirpa.git}"
REPO_BRANCH="${HIRPA_REPO_BRANCH:-main}"
APP_ROOT="/app"

if [ ! -d "$APP_ROOT/.git" ]; then
    git clone --depth 1 --branch "$REPO_BRANCH" "$REPO_URL" "$APP_ROOT"
else
    cd "$APP_ROOT"
    git fetch --depth 1 origin "$REPO_BRANCH"
    git reset --hard "origin/$REPO_BRANCH"
fi

cd "$APP_ROOT"
pip install --quiet --no-cache-dir runpod safetensors

export PYTHONPATH="$APP_ROOT"
exec python "$APP_ROOT/scripts/runpod/handler.py"
