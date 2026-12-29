#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORK_ROOT="${WORK_ROOT:-/workspace}"
REPO_DIR="$WORK_ROOT/hirpa"
BUNDLE_DIR="$WORK_ROOT/bundle"
INIT_DIR="$WORK_ROOT/init_125m_xl"
OUT_DIR="$WORK_ROOT/live_cls_v3"
HF_MODEL_REPO="${HF_MODEL_REPO:-eastriver/hirpa-125m-core}"
HF_INIT_TAG="${HF_INIT_TAG:-clean-pw-nb-xl-fwd-dec-125m-v1}"
HF_BUNDLE_REPO="${HF_BUNDLE_REPO:-eastriver/hirpa-train-bundle-v1}"

mkdir -p "$OUT_DIR"

echo "=== [0/4] GPU Check ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

echo "=== [1/4] Sync Repo and Install Dependencies ==="
if [ ! -d "$REPO_DIR/.git" ]; then
    git clone --depth 1 https://github.com/eastriverlee/hirpa.git "$REPO_DIR"
else
    git -C "$REPO_DIR" fetch --depth 1 origin main
    git -C "$REPO_DIR" reset --hard origin/main
fi

pip install --break-system-packages --quiet --no-cache-dir --upgrade \
    "transformers>=5.2.0" "accelerate" "sentence-transformers" \
    "safetensors" "numpy" "einops" "packaging" "ninja" \
    "huggingface_hub" "flash-linear-attention"

python3 -c "import transformers; from fla.ops.gated_delta_rule import chunk_gated_delta_rule; print('transformers', transformers.__version__, 'FLA OK')"

echo "=== [2/4] Download Bundle & hirpa-125m-core XL Base ==="
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='${HF_BUNDLE_REPO}', repo_type='dataset', local_dir='${BUNDLE_DIR}')
snapshot_download(repo_id='${HF_MODEL_REPO}', repo_type='model', revision='${HF_INIT_TAG}', local_dir='${INIT_DIR}')
print('DOWNLOADS_READY')
"

export PYTHONPATH="$REPO_DIR"
cd "$REPO_DIR"

echo "=== [3/4] Run 1-Hour Pure-Live Two-Parent CLS Pilot v3 ==="
python3 scripts/run_live_cls_pilot.py \
    --init-checkpoint-dir "$INIT_DIR" \
    --output-dir "$OUT_DIR" \
    --mirror-train "$BUNDLE_DIR/data/ambient/mirror_world_train.jsonl" \
    --mirror-eval "$BUNDLE_DIR/data/ambient/mirror_world_eval.jsonl" \
    --ambient-heldout "$BUNDLE_DIR/data/ambient/helium_heldout.jsonl" \
    --decision-train "$BUNDLE_DIR/data/decision/train.jsonl" \
    --empty-train "$BUNDLE_DIR/data/decision/empty_shelf_train.jsonl" \
    --pw-train "$BUNDLE_DIR/data/decision/proofwriter_nb_xl_fwd_train.jsonl" \
    --decision-ood "$BUNDLE_DIR/data/decision/eval_ood.jsonl" \
    --empty-ood "$BUNDLE_DIR/data/decision/empty_shelf_eval_ood.jsonl" \
    --pw-eval "$BUNDLE_DIR/data/decision/proofwriter_nb_fwd_eval.jsonl" \
    --pw-eval-limit 180 \
    --rc-eval-count 32 \
    --parent1-model "google/gemma-4-E2B-it" \
    --parent2-model "Qwen/Qwen3.5-0.8B" \
    --embedder-model "google/embeddinggemma-2" \
    --cycles 4 \
    --episodes-per-cycle 96 \
    --overhear-dialogues 32 \
    --parent-batch-size 12 \
    --rollouts-k 3 \
    --sleep-steps 480 \
    --grad-accum 8 \
    --learning-rate 3e-5 \
    --kl-beta 0.20 \
    --ema-tau 0.2 \
    --max-drop 0.025 \
    --device cuda \
    | tee "$OUT_DIR/pilot.log"

echo "=== [4/4] Upload Pilot Summary & Logs to Private HF Bundle ==="
python3 -c "
from huggingface_hub import HfApi
from pathlib import Path
api = HfApi()
out_dir = Path('${OUT_DIR}')
for path in sorted(out_dir.glob('*.json')) + [out_dir / 'pilot.log']:
    if path.exists():
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=f'pilot_runs/two_parent_v3/{path.name}',
            repo_id='${HF_BUNDLE_REPO}',
            repo_type='dataset',
            commit_message=f'Upload live CLS pilot v3 artifact {path.name}',
        )
        print('UPLOADED:', path.name)
"

echo "PILOT_V3_DONE" | tee "$WORK_ROOT/PILOT_V3_DONE"
