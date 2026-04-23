# Source this file before running scripts/runpod/run.py
# Reads the API key out of macOS Keychain and sets endpoint IDs.
#
#   source scripts/runpod/load_env.sh
#
# Assumes you stored the key via:
#   security add-generic-password -a "$USER" -s "runpod-api-key" -w "rpa-..."

export RUNPOD_API_KEY=$(security find-generic-password \
    -a "$USER" -s "runpod-api-key" -w 2>/dev/null)

if [ -z "$RUNPOD_API_KEY" ]; then
    echo "warning: runpod-api-key not found in Keychain" >&2
fi

# Endpoint IDs (fill in after creating them in the RunPod dashboard):
# export RUNPOD_ENDPOINT_SMALL=xxxxxxxx  # RTX 3090 endpoint id
# export RUNPOD_ENDPOINT_LARGE=xxxxxxxx  # RTX 5090 endpoint id

# Default to small until otherwise chosen:
: "${RUNPOD_ENDPOINT_ID:=$RUNPOD_ENDPOINT_SMALL}"
export RUNPOD_ENDPOINT_ID
