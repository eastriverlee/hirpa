#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORK_ROOT="${WORK_ROOT:-/workspace}"
REPO_DIR="$WORK_ROOT/hirpa"
BUNDLE_DIR="$WORK_ROOT/bundle"
OUT_DIR="${OUT_DIR:-$WORK_ROOT/strategy_b_out}"
HF_BUNDLE_REPO="${HF_BUNDLE_REPO:-eastriver/hirpa-train-bundle-v1}"
INIT_CKPT_SUBDIR="${INIT_CKPT_SUBDIR:-checkpoints/option_a_v5_clifford_cls}"
TARGET_MB="${TARGET_MB:-600}"
BENCH_STEPS="${BENCH_STEPS:-0}"
BATCH_SIZE="${BATCH_SIZE:-8}"
SEQUENCE_LENGTH="${SEQUENCE_LENGTH:-1024}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
LEARNING_RATE="${LEARNING_RATE:-6e-5}"
EVAL_EVERY="${EVAL_EVERY:-4000}"
MAX_WALL_HOURS="${MAX_WALL_HOURS:-0}"
HF_BACKUP_PREFIX="${HF_BACKUP_PREFIX:-strategy_b_v1}"
SPEECH_PROTOCOL="${SPEECH_PROTOCOL:-legacy}"

mkdir -p "$OUT_DIR"

echo "=== [0/4] GPU Check ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))"

echo "=== [1/4] Sync Repo & Install Dependencies ==="
if [ ! -d "$REPO_DIR/.git" ]; then
    git clone --depth 1 https://github.com/eastriverlee/hirpa.git "$REPO_DIR"
else
    git -C "$REPO_DIR" fetch --depth 1 origin main
    git -C "$REPO_DIR" reset --hard origin/main
fi

apt-get update -qq && apt-get install -y -qq fonts-nanum fonts-dejavu-core fonts-liberation >/dev/null 2>&1 || true

pip install --break-system-packages --quiet --no-cache-dir --upgrade \
    "datasets>=3.0.0" "safetensors" "numpy" "einops" "pillow" "packaging" "ninja" \
    "huggingface_hub" "flash-linear-attention"

python3 -c "from fla.ops.gated_delta_rule import chunk_gated_delta_rule; print('FLA_OK')"

echo "=== [2/4] Download Private HF Bundle ==="
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='${HF_BUNDLE_REPO}',
    repo_type='dataset',
    local_dir='${BUNDLE_DIR}',
    allow_patterns=[
        '${INIT_CKPT_SUBDIR}/*',
        'data/ambient/*',
        'data/decision/*',
        'data/helium_v2/*',
        'data/multiparty_helium_v1/*',
        'data/multiparty_epistemic_v1/*',
        'data/omnlet_v1/*',
    ],
)
print('BUNDLE_READY')
"

export PYTHONPATH="$REPO_DIR"
cd "$REPO_DIR"

MASKED_SOURCES="$BUNDLE_DIR/data/helium_v2/helium_v2_train_templates.jsonl,$BUNDLE_DIR/data/multiparty_helium_v1/multiparty_train_templates.jsonl,$BUNDLE_DIR/data/multiparty_epistemic_v1/multiparty_epistemic_train.jsonl,$BUNDLE_DIR/data/omnlet_v1/omnlet_ambient_train.jsonl,$BUNDLE_DIR/data/omnlet_v1/omnlet_epistemic_train.jsonl"

echo "=== [3/4] Run Strategy B (3-Pillar Bilingual Fluency + Paired Visual Grounding) ==="
HF_BACKUP_ARGS=()
if [ "$BENCH_STEPS" = "0" ]; then
    HF_BACKUP_ARGS=(--hf-backup-repo "$HF_BUNDLE_REPO" --hf-backup-prefix "$HF_BACKUP_PREFIX")
fi
python3 scripts/run_strategy_b_fluency.py \
    --init-checkpoint-dir "$BUNDLE_DIR/$INIT_CKPT_SUBDIR" \
    --output-dir "$OUT_DIR" \
    --ambient-heldout "$BUNDLE_DIR/data/ambient/helium_heldout.jsonl" \
    --dialogue-train "$BUNDLE_DIR/data/ambient/helium_train.jsonl" \
    --masked-sources "$MASKED_SOURCES" \
    --enable-hf-stream \
    --decision-train "$BUNDLE_DIR/data/decision/train.jsonl" \
    --pw-train "$BUNDLE_DIR/data/decision/proofwriter_nb_xl_fwd_train.jsonl" \
    --empty-train "$BUNDLE_DIR/data/decision/empty_shelf_train.jsonl" \
    --decision-ood "$BUNDLE_DIR/data/decision/eval_ood.jsonl" \
    --empty-ood "$BUNDLE_DIR/data/decision/empty_shelf_eval_ood.jsonl" \
    --pw-eval "$BUNDLE_DIR/data/decision/proofwriter_nb_fwd_eval.jsonl" \
    --target-megabytes "$TARGET_MB" \
    --bench-steps "$BENCH_STEPS" \
    --batch-size "$BATCH_SIZE" \
    --sequence-length "$SEQUENCE_LENGTH" \
    --grad-accum "$GRAD_ACCUM" \
    --learning-rate "$LEARNING_RATE" \
    --min-learning-rate 1e-5 \
    --enable-vision \
    --speech-protocol "$SPEECH_PROTOCOL" \
    --visual-mix 0.12 \
    --visual-phrases-json "$BUNDLE_DIR/data/omnlet_v1/omnlet_visual_phrases.json" \
    --eval-every "$EVAL_EVERY" \
    --max-wall-hours "$MAX_WALL_HOURS" \
    "${HF_BACKUP_ARGS[@]}" \
    --device cuda \
    --amp-dtype bf16 \
    | tee "$OUT_DIR/strategy_b.log"

if [ "$BENCH_STEPS" != "0" ]; then
    echo "BENCH_ONLY_COMPLETE"
    exit 0
fi

echo "=== [4/4] Backup Checkpoints & Summary to Private HF ==="
python3 -c "
from huggingface_hub import HfApi
from pathlib import Path
api = HfApi()
out_dir = Path('${OUT_DIR}')
for folder in ('best_fluency', 'latest'):
    ckpt = out_dir / folder
    if (ckpt / 'model.safetensors').exists():
        api.upload_folder(
            folder_path=str(ckpt),
            path_in_repo=f'checkpoints/${HF_BACKUP_PREFIX}_{folder}',
            repo_id='${HF_BUNDLE_REPO}',
            repo_type='dataset',
            commit_message=f'Upload ${HF_BACKUP_PREFIX} {folder} checkpoint',
        )
for filename in ('strategy_b_summary.json', 'strategy_b.log'):
    target = out_dir / filename
    if target.exists():
        api.upload_file(
            path_or_fileobj=str(target),
            path_in_repo=f'pilot_runs/${HF_BACKUP_PREFIX}/{filename}',
            repo_id='${HF_BUNDLE_REPO}',
            repo_type='dataset',
            commit_message=f'Upload ${HF_BACKUP_PREFIX} {filename}',
        )
print('STRATEGY_B_UPLOAD_DONE')
"
