#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORK_ROOT="${WORK_ROOT:-/workspace}"
REPO_DIR="$WORK_ROOT/hirpa"
BUNDLE_DIR="$WORK_ROOT/bundle"
INIT_DIR="$WORK_ROOT/init_ouro_125m"
OUT_ROOT="$WORK_ROOT/checkpoints_125m_xl"
HF_MODEL_REPO="${HF_MODEL_REPO:-eastriver/hirpa-125m-core}"
HF_INIT_TAG="${HF_INIT_TAG:-ouro-abstain-125m-v1}"
HF_OUT_TAG="${HF_OUT_TAG:-clean-pw-nb-xl-fwd-dec-125m-v1}"
HF_BUNDLE_REPO="${HF_BUNDLE_REPO:-eastriver/hirpa-train-bundle-v1}"
DIMENSION="${DIMENSION:-768}"
HIRPA_LAYERS="${HIRPA_LAYERS:-16}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-2}"
STEPS="${STEPS:-1600}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
SEED="${SEED:-42}"
RUN_SUBDIR="slot_delta_3to1_seed${SEED}"

mkdir -p "$OUT_ROOT"

echo "=== [0/4] Environment check ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

echo "=== [1/4] Sync repo and install dependencies ==="
if [ ! -d "$REPO_DIR/.git" ]; then
    git clone --depth 1 https://github.com/eastriverlee/hirpa.git "$REPO_DIR"
else
    git -C "$REPO_DIR" fetch --depth 1 origin main
    git -C "$REPO_DIR" reset --hard origin/main
fi

pip install --quiet --no-cache-dir \
    "safetensors" "numpy" "einops" "packaging" "ninja" "huggingface_hub" "flash-linear-attention"

python3 -c "from fla.ops.gated_delta_rule import chunk_gated_delta_rule; print('FLA OK')"

echo "=== [2/4] Download training bundle and Ouro 125M base checkpoint ==="
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='${HF_BUNDLE_REPO}', repo_type='dataset', local_dir='${BUNDLE_DIR}')
snapshot_download(repo_id='${HF_MODEL_REPO}', repo_type='model', revision='${HF_INIT_TAG}', local_dir='${INIT_DIR}')
print('DOWNLOADS_READY')
"

export PYTHONPATH="$REPO_DIR"
cd "$REPO_DIR"
STIMULUS_PATHS="$BUNDLE_DIR/stimulus_v1/qwen35_9b_base_l20.safetensors,$BUNDLE_DIR/stimulus_v1/gemma4_12b_l30.safetensors"

echo "=== [3/4] Train Clean ProofWriter NB XL (46,362 rows, steps=${STEPS}, mb=${MICRO_BATCH_SIZE}) ==="
python3 scripts/run_proofwriter_ouro.py \
    --arm slot_delta_3to1 \
    --init-checkpoint-dir "$INIT_DIR" \
    --pw-train "$BUNDLE_DIR/data/decision/proofwriter_nb_xl_fwd_train.jsonl" \
    --pw-eval "$BUNDLE_DIR/data/decision/proofwriter_nb_fwd_eval.jsonl" \
    --when2call-eval "$BUNDLE_DIR/data/decision/when2call_eval.jsonl" \
    --decision-train "$BUNDLE_DIR/data/decision/train.jsonl" \
    --decision-ood "$BUNDLE_DIR/data/decision/eval_ood.jsonl" \
    --empty-ood "$BUNDLE_DIR/data/decision/empty_shelf_eval_ood.jsonl" \
    --empty-train "$BUNDLE_DIR/data/decision/empty_shelf_train.jsonl" \
    --mojo-train "$BUNDLE_DIR/data/loop/pure_mojo_train.jsonl" \
    --dimension "$DIMENSION" \
    --hirpa-layers "$HIRPA_LAYERS" \
    --steps "$STEPS" \
    --batch-size 32 \
    --micro-batch-size "$MICRO_BATCH_SIZE" \
    --learning-rate "$LEARNING_RATE" \
    --max-passes 4 \
    --entropy-weight 0.05 \
    --ponder-cost-weight 0.003 \
    --pw-thought-mix 0.5 \
    --pw-thought-loss-weight 0.2 \
    --pw-thought-eval-count 180 \
    --max-thought-tokens 96 \
    --decision-weight 0.5 \
    --empty-weight 0.35 \
    --other-weight 0.5 \
    --stimulus-path "$STIMULUS_PATHS" \
    --geometry-weight 0.5 \
    --contrast-weight 0.5 \
    --eval-count 64 \
    --seed "$SEED" \
    --checkpoint-dir "$OUT_ROOT" \
    --device cuda \
    | tee "$OUT_ROOT/pw_nb_xl_fwd_dec.log"

echo "=== [4/4] Upload XL checkpoint to Hugging Face ==="
python3 -c "
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(
    repo_id='${HF_MODEL_REPO}',
    repo_type='model',
    folder_path='${OUT_ROOT}/${RUN_SUBDIR}',
    commit_message='Upload 125M ProofWriter NB XL (46,362 rows, ${STEPS} steps)',
)
api.create_tag(
    repo_id='${HF_MODEL_REPO}',
    repo_type='model',
    tag='${HF_OUT_TAG}',
    tag_message='125M ProofWriter NB XL (${STEPS} steps, 14x data)',
    exist_ok=True,
)
print('HF_UPLOADED:', '${HF_MODEL_REPO}@${HF_OUT_TAG}')
"

echo "PIPELINE_DONE" | tee "$WORK_ROOT/PIPELINE_DONE"
