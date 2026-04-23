#!/usr/bin/env bash
# Build the RunPod image for x86_64 (not native arm64) and push to Docker Hub.
#
# RunPod's GPU fleet is x86_64. Building a Mac-native arm64 image and pushing
# it would produce an image RunPod can't run. `buildx` + `--platform
# linux/amd64` does the right cross-build.
#
# Usage:
#   export DOCKER_USER=yourname
#   export DOCKER_TAG=latest       # optional, defaults to `latest`
#   bash scripts/runpod/build_and_push.sh

set -euo pipefail

if [ -z "${DOCKER_USER:-}" ]; then
    echo "error: DOCKER_USER is not set" >&2
    exit 2
fi
TAG="${DOCKER_TAG:-latest}"
IMAGE="$DOCKER_USER/hirpa-runpod:$TAG"

docker buildx create --use --name hirpa-builder 2>/dev/null || true

docker buildx build \
    --platform linux/amd64 \
    --tag "$IMAGE" \
    --push \
    .

echo "pushed: $IMAGE"
