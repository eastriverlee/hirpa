#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORK_ROOT="${WORK_ROOT:-/workspace}"
REPO_DIR="$WORK_ROOT/hirpa"
BUNDLE_DIR="$WORK_ROOT/bundle"
CHECKPOINT_ROOT="$WORK_ROOT/checkpoints_125m"
HF_MODEL_REPO="${HF_MODEL_REPO:-eastriver/hirpa-125m-core}"
HF_BUNDLE_REPO="${HF_BUNDLE_REPO:-eastriver/hirpa-train-bundle-v1}"
DIMENSION="${DIMENSION:-768}"
HIRPA_LAYERS="${HIRPA_LAYERS:-16}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-4}"
SEED="${SEED:-42}"
STAGE1_STEPS="${STAGE1_STEPS:-2400}"
STAGE2_STEPS="${STAGE2_STEPS:-600}"
STAGE3_STEPS="${STAGE3_STEPS:-800}"
PW_STEPS="${PW_STEPS:-800}"

STAGE1_DIR="$CHECKPOINT_ROOT/pure_125m_v1"
STAGE3_DIR="$CHECKPOINT_ROOT/loop_abstain_125m_v1"
PW_DIR="$CHECKPOINT_ROOT/clean_pw_nb_fwd_dec_125m_v1"
RUN_SUBDIR="slot_delta_3to1_seed${SEED}"

mkdir -p "$CHECKPOINT_ROOT"

echo "=== [0/5] Environment check ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

echo "=== [1/5] Clone repo and install dependencies ==="
if [ ! -d "$REPO_DIR/.git" ]; then
    git clone --depth 1 https://github.com/eastriverlee/hirpa.git "$REPO_DIR"
else
    git -C "$REPO_DIR" fetch --depth 1 origin main
    git -C "$REPO_DIR" reset --hard origin/main
fi

pip install --quiet --no-cache-dir \
    "safetensors" "numpy" "einops" "packaging" "ninja" "huggingface_hub" "flash-linear-attention"

python3 -c "from fla.ops.gated_delta_rule import chunk_gated_delta_rule; print('FLA OK')"

echo "=== [2/5] Download private training bundle from Hugging Face ==="
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='${HF_BUNDLE_REPO}',
    repo_type='dataset',
    local_dir='${BUNDLE_DIR}',
)
print('BUNDLE_READY')
"

export PYTHONPATH="$REPO_DIR"
cd "$REPO_DIR"

upload_stage() {
    local local_dir="$1"
    local tag_name="$2"
    local message="$3"
    python3 -c "
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(repo_id='${HF_MODEL_REPO}', repo_type='model', private=True, exist_ok=True)
api.upload_folder(
    repo_id='${HF_MODEL_REPO}',
    repo_type='model',
    folder_path='${local_dir}',
    commit_message='${message}',
)
api.create_tag(
    repo_id='${HF_MODEL_REPO}',
    repo_type='model',
    tag='${tag_name}',
    tag_message='${message}',
    exist_ok=True,
)
print('HF_UPLOADED:', '${HF_MODEL_REPO}@${tag_name}')
"
}

STIMULUS_PATHS="$BUNDLE_DIR/stimulus_v1/qwen35_9b_base_l20.safetensors,$BUNDLE_DIR/stimulus_v1/gemma4_12b_l30.safetensors"

echo "=== [3/5] Stage 1+2 pure multilingual 125M (steps=${STAGE1_STEPS}+${STAGE2_STEPS}) ==="
if [ ! -f "$STAGE1_DIR/$RUN_SUBDIR/model.safetensors" ]; then
    python3 scripts/run_25m_pure_pilot.py \
        --arm slot_delta_3to1 \
        --split-dir "$BUNDLE_DIR/data/loop" \
        --dimension "$DIMENSION" \
        --hirpa-layers "$HIRPA_LAYERS" \
        --stage1-steps "$STAGE1_STEPS" \
        --stage2-steps "$STAGE2_STEPS" \
        --batch-size 32 \
        --micro-batch-size "$MICRO_BATCH_SIZE" \
        --stage1-lr 8e-4 \
        --stage2-lr 3e-4 \
        --eval-count 64 \
        --seed "$SEED" \
        --checkpoint-dir "$STAGE1_DIR" \
        --device cuda \
        | tee "$CHECKPOINT_ROOT/stage1.log"
    upload_stage "$STAGE1_DIR/$RUN_SUBDIR" "stage12-125m-v1" "Upload 125M Stage 1+2 pure-Mojo checkpoint"
fi

echo "=== [4/5] Stage 3 Ouro + abstain + Dual-Host Gram (steps=${STAGE3_STEPS}) ==="
if [ ! -f "$STAGE3_DIR/$RUN_SUBDIR/model.safetensors" ]; then
    python3 scripts/run_loop_abstain_stage3.py \
        --arm slot_delta_3to1 \
        --init-checkpoint-dir "$STAGE1_DIR/$RUN_SUBDIR" \
        --decision-train "$BUNDLE_DIR/data/decision/train.jsonl" \
        --decision-ood "$BUNDLE_DIR/data/decision/eval_ood.jsonl" \
        --empty-train "$BUNDLE_DIR/data/decision/empty_shelf_train.jsonl" \
        --empty-ood "$BUNDLE_DIR/data/decision/empty_shelf_eval_ood.jsonl" \
        --mojo-train "$BUNDLE_DIR/data/loop/pure_mojo_train.jsonl" \
        --swe-eval "$BUNDLE_DIR/data/decision/swe_decision_test_eval.jsonl" \
        --dimension "$DIMENSION" \
        --hirpa-layers "$HIRPA_LAYERS" \
        --steps "$STAGE3_STEPS" \
        --batch-size 32 \
        --micro-batch-size "$MICRO_BATCH_SIZE" \
        --learning-rate 3e-4 \
        --max-passes 4 \
        --entropy-weight 0.05 \
        --empty-weight 0.7 \
        --other-weight 0.6 \
        --thought-mix 0.25 \
        --byte-thought-mix 0.25 \
        --max-thought-tokens 96 \
        --stimulus-path "$STIMULUS_PATHS" \
        --geometry-weight 0.5 \
        --contrast-weight 0.5 \
        --eval-count 64 \
        --seed "$SEED" \
        --checkpoint-dir "$STAGE3_DIR" \
        --device cuda \
        | tee "$CHECKPOINT_ROOT/stage3.log"
    upload_stage "$STAGE3_DIR/$RUN_SUBDIR" "ouro-abstain-125m-v1" "Upload 125M Stage 3 Ouro+abstain checkpoint"
fi

echo "=== [5/5] Clean ProofWriter NB decoupled forward-thought (steps=${PW_STEPS}) ==="
if [ ! -f "$PW_DIR/$RUN_SUBDIR/model.safetensors" ]; then
    python3 scripts/run_proofwriter_ouro.py \
        --arm slot_delta_3to1 \
        --init-checkpoint-dir "$STAGE3_DIR/$RUN_SUBDIR" \
        --pw-train "$BUNDLE_DIR/data/decision/proofwriter_nb_fwd_train.jsonl" \
        --pw-eval "$BUNDLE_DIR/data/decision/proofwriter_nb_fwd_eval.jsonl" \
        --when2call-eval "$BUNDLE_DIR/data/decision/when2call_eval.jsonl" \
        --decision-train "$BUNDLE_DIR/data/decision/train.jsonl" \
        --decision-ood "$BUNDLE_DIR/data/decision/eval_ood.jsonl" \
        --empty-ood "$BUNDLE_DIR/data/decision/empty_shelf_eval_ood.jsonl" \
        --empty-train "$BUNDLE_DIR/data/decision/empty_shelf_train.jsonl" \
        --mojo-train "$BUNDLE_DIR/data/loop/pure_mojo_train.jsonl" \
        --dimension "$DIMENSION" \
        --hirpa-layers "$HIRPA_LAYERS" \
        --steps "$PW_STEPS" \
        --batch-size 32 \
        --micro-batch-size "$MICRO_BATCH_SIZE" \
        --learning-rate 2e-4 \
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
        --checkpoint-dir "$PW_DIR" \
        --device cuda \
        | tee "$CHECKPOINT_ROOT/pw_nb_fwd_dec.log"
    upload_stage "$PW_DIR/$RUN_SUBDIR" "clean-pw-nb-fwd-dec-125m-v1" "Upload 125M clean ProofWriter NB decoupled checkpoint"
fi

echo "PIPELINE_DONE" | tee "$WORK_ROOT/PIPELINE_DONE"
