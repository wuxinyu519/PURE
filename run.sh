#!/bin/bash
#PBS -N content_decoupling_gmm
#PBS -o cifake.out
#PBS -e cifake.err
#PBS -l walltime=24:00:00
#PBS -q poderoso
#PBS -l select=1:ncpus=8:ngpus=1:host=gpu008
# poderoso
# gallagher
mkdir -p logs
cd $PBS_O_WORKDIR

module load cuda12.6/toolkit
eval "$(conda shell.bash hook)"
conda activate deepfake

export CUDA_VISIBLE_DEVICES=2
MODE=${1:-all} # train | test | all

# ================== Config ==================

USE_GMM=${USE_GMM:-true}
GMM_K=${GMM_K:-5}

DATA_ROOT="../forgery_detection/data/cifake"
BATCH_SIZE=64
NUM_WORKERS=4
CLIP_MODEL="openai/clip-vit-large-patch14"
BLIP_MODEL="Salesforce/blip-image-captioning-base"
DIM_S=128
DIM_V=32
FREEZE_CLIP=false

EPOCHS=50
LR=1e-4
WEIGHT_DECAY=1e-5
LR_STEP=20
LR_GAMMA=0.5

W_CLS=1
W_RECON=1
W_KL=0.1
W_ALIGN=1

WARMUP_EPOCHS=0

if [ "$USE_GMM" = true ]; then
    SAVE_DIR="./checkpoints_forgery_prototype_K${GMM_K}_cifake_leakyrelu" 
else
    SAVE_DIR="./checkpoints_baseline_cifake"
fi
CHECKPOINT="${SAVE_DIR}/best_model.pth"

echo "[INFO] Starting run at $(date)"
echo "[INFO] USE_GMM=$USE_GMM  K=$GMM_K"
echo "[INFO] CLIP=$CLIP_MODEL  BLIP=$BLIP_MODEL"
echo "[INFO] SAVE_DIR=$SAVE_DIR"
echo "[INFO] GMM Weights: nll=$W_GMM_NLL, recon=$W_GMM_RECON"

# ================== Functions ==================
check_captions() {
    if [ ! -f "${DATA_ROOT}/train_captions.json" ]; then
        echo "[INFO] Generating captions with BLIP model: ${BLIP_MODEL}"
        python preprocess.py \
            --data_root $DATA_ROOT \
            --blip_model $BLIP_MODEL \
            --splits train || exit 1
        echo "[INFO] Caption generation completed"
    else
        echo "[INFO] Caption files already exist"
    fi
}

train_model() {
    check_captions
    CMD="python train.py \
        --data_root $DATA_ROOT \
        --batch_size $BATCH_SIZE \
        --num_workers $NUM_WORKERS \
        --clip_model $CLIP_MODEL \
        --dim_s $DIM_S --dim_v $DIM_V \
        --epochs $EPOCHS --lr $LR \
        --weight_decay $WEIGHT_DECAY \
        --lr_step $LR_STEP --lr_gamma $LR_GAMMA \
        --w_cls $W_CLS --w_recon $W_RECON \
        --w_kl $W_KL --w_align $W_ALIGN \
        --save_dir $SAVE_DIR"

    if [ "$USE_GMM" = true ]; then
        CMD="$CMD --use_gmm \
            --gmm_K $GMM_K \
            --warmup_epochs $WARMUP_EPOCHS"
    fi

    [ "$FREEZE_CLIP" = true ] && CMD="$CMD --freeze_clip"
    eval $CMD || exit 1
}

test_model() {
    [ ! -f "$CHECKPOINT" ] && echo "Error: checkpoint not found!" && exit 1
    python test.py \
        --checkpoint $CHECKPOINT \
        --data_root $DATA_ROOT \
        --batch_size $BATCH_SIZE \
        --num_workers $NUM_WORKERS \
        --clip_model $CLIP_MODEL \
        --dim_s $DIM_S --dim_v $DIM_V \
        --gmm_K $GMM_K \
        --eval_val --eval_test --save_results || exit 1
}

# ================== Main ==================
case $MODE in
    train) train_model ;;
    test) test_model ;;
    all) train_model && test_model ;;
    *) echo "Usage: qsub -v MODE={train|test|all} run.sh" ; exit 1 ;;
esac

echo "[INFO] Finished run at $(date)"
exit 0