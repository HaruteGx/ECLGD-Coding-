#!/bin/bash
#SBATCH -J temporal_cloud_sample
#SBATCH -p gpu_5090
#SBATCH --gpus=1
#SBATCH -t 24:00:00
#SBATCH -o %x_%j.out
#SBATCH -x wqd10nah10g3

set -euo pipefail

nvidia-smi
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
GPU_COUNT="${GPU_COUNT:-${SLURM_GPUS_ON_NODE:-1}}"
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  if [[ "$GPU_COUNT" =~ ^[0-9]+$ ]] && (( GPU_COUNT > 0 )); then
    CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((GPU_COUNT - 1)))"
  else
    CUDA_VISIBLE_DEVICES="0"
  fi
fi
export CUDA_VISIBLE_DEVICES
module load cuda/12.8 nccl/2.26_cuda12.8_5090
source activate MDGNN
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"

ROOT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT_DIR"

GRAPH_ROOT="${GRAPH_ROOT:-$ROOT_DIR/graph_cache}"
DEFAULT_DATA_ROOT="$ROOT_DIR/npz dataset"
if [[ -d "$ROOT_DIR/npzdata" ]]; then
  DEFAULT_DATA_ROOT="$ROOT_DIR/npzdata"
fi
DATA_ROOT="${DATA_ROOT:-$DEFAULT_DATA_ROOT}"
OUT_ROOT="${OUT_ROOT:-$ROOT_DIR/outputs}"
TRAJ_NAME="${TRAJ_NAME:-${SAMPLE_NAME:-}}"
CKPT_PATH="${CKPT_PATH:-${CHECKPOINT_PATH:-}}"
CONDITION_PROTEIN_ONLY_CLOUD="${CONDITION_PROTEIN_ONLY_CLOUD:-0}"
ROLLOUT_FAST_PROTEIN_CLOUD="${ROLLOUT_FAST_PROTEIN_CLOUD:-1}"
PROTEIN_BACKBONE_PROJECT="${PROTEIN_BACKBONE_PROJECT:-1}"
PROTEIN_BACKBONE_PROJECT_MODE="${PROTEIN_BACKBONE_PROJECT_MODE:-bond_constraints}"
PROTEIN_BACKBONE_PROJECT_ITERS="${PROTEIN_BACKBONE_PROJECT_ITERS:-4}"
PROTEIN_BACKBONE_PROJECT_STRENGTH="${PROTEIN_BACKBONE_PROJECT_STRENGTH:-0.5}"
PROTEIN_BACKBONE_FORCE_SEQUENTIAL_CHAIN="${PROTEIN_BACKBONE_FORCE_SEQUENTIAL_CHAIN:-0}"
PROTEIN_BACKBONE_PROJECT_EACH_DIFFUSION_STEP="${PROTEIN_BACKBONE_PROJECT_EACH_DIFFUSION_STEP:-1}"
OBSERVED_FRAMES="${OBSERVED_FRAMES:-10}"
export ENERGY_KEYFRAMES="${ENERGY_KEYFRAMES:-0}"
if [[ "$ENERGY_KEYFRAMES" != "0" && "$ENERGY_KEYFRAMES" != "false" && "$ENERGY_KEYFRAMES" != "no" && "$ENERGY_KEYFRAMES" != "off" ]]; then
  FUTURE_FRAMES="${FUTURE_FRAMES:-90}"
else
  FUTURE_FRAMES="${FUTURE_FRAMES:-100}"
fi
LSTM_KEYFRAME_COUNT="${LSTM_KEYFRAME_COUNT:-10}"
SRC_FRAME="${SRC_FRAME:-$((OBSERVED_FRAMES - 1))}"
HORIZON="${HORIZON:-$FUTURE_FRAMES}"
N_SAMPLES="${N_SAMPLES:-1}"
SAMPLE_STEPS="${SAMPLE_STEPS:-20}"
PROTEIN_OUTPUT_MODE="${PROTEIN_OUTPUT_MODE:-frame}"
LIGAND_RIGID_POSE="${LIGAND_RIGID_POSE:-1}"
CLOUD_GRID_SIZE="${CLOUD_GRID_SIZE:-40}"
CLOUD_BOX_PADDING_A="${CLOUD_BOX_PADDING_A:-2.0}"
CLOUD_MIN_VOXEL_A="${CLOUD_MIN_VOXEL_A:-0.25}"
CLOUD_MAX_VOXEL_A="${CLOUD_MAX_VOXEL_A:-1.0}"
CLOUD_GAUSS_SIGMA_A="${CLOUD_GAUSS_SIGMA_A:-1.0}"
CLOUD_POINT_TOPK="${CLOUD_POINT_TOPK:-256}"
CLOUD_KNN="${CLOUD_KNN:-32}"
CLOUD_EGNN_LAYERS="${CLOUD_EGNN_LAYERS:-3}"
BUILD_CACHE="${BUILD_CACHE:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ -z "$TRAJ_NAME" ]]; then
  echo "[sample] ERROR: set TRAJ_NAME to the graph_cache directory name, e.g. TRAJ_NAME=ABC-MOL"
  exit 2
fi

if [[ "$BUILD_CACHE" == "1" ]]; then
  echo "[sample] build_cache enabled data_root=$DATA_ROOT graph_root=$GRAPH_ROOT"
  "$PYTHON_BIN" -u main.py --build_cache \
    --graph_root "$GRAPH_ROOT" \
    --data_root "$DATA_ROOT"
fi

if [[ -z "$CKPT_PATH" ]]; then
  shopt -s nullglob
  ckpts=("$OUT_ROOT"/checkpoints/ckpt_epoch*.pt)
  shopt -u nullglob
  if (( ${#ckpts[@]} == 0 )); then
    echo "[sample] ERROR: CKPT_PATH is not set and no checkpoints were found under $OUT_ROOT/checkpoints"
    exit 2
  fi
  mapfile -t ckpts < <(printf '%s\n' "${ckpts[@]}" | sort -V)
  last_idx=$((${#ckpts[@]} - 1))
  CKPT_PATH="${ckpts[$last_idx]}"
fi

if [[ ! -f "$CKPT_PATH" ]]; then
  echo "[sample] ERROR: checkpoint not found: $CKPT_PATH"
  exit 2
fi

if [[ ! -d "$GRAPH_ROOT/$TRAJ_NAME" ]]; then
  echo "[sample] ERROR: graph cache directory not found: $GRAPH_ROOT/$TRAJ_NAME"
  echo "[sample] Hint: set BUILD_CACHE=1 if DATA_ROOT contains the npz and cache has not been built yet."
  exit 2
fi

echo "[sample] root_dir=$ROOT_DIR"
echo "[sample] traj=$TRAJ_NAME ckpt=$CKPT_PATH"
echo "[sample] planner=integrated_lstm decoder=joint_local_increment_residual_diffusion"
echo "[sample] cloud_condition protein_only=$CONDITION_PROTEIN_ONLY_CLOUD"
echo "[sample] fast_rollout_protein_cloud=$ROLLOUT_FAST_PROTEIN_CLOUD"
echo "[sample] protein_backbone_project enabled=$PROTEIN_BACKBONE_PROJECT mode=$PROTEIN_BACKBONE_PROJECT_MODE iters=$PROTEIN_BACKBONE_PROJECT_ITERS strength=$PROTEIN_BACKBONE_PROJECT_STRENGTH force_sequential_chain=$PROTEIN_BACKBONE_FORCE_SEQUENTIAL_CHAIN each_diffusion_step=$PROTEIN_BACKBONE_PROJECT_EACH_DIFFUSION_STEP"
echo "[sample] graph_root=$GRAPH_ROOT data_root=$DATA_ROOT"
echo "[sample] out_root=$OUT_ROOT"
echo "[sample] src_frame=$SRC_FRAME horizon=$HORIZON n_samples=$N_SAMPLES sample_steps=$SAMPLE_STEPS"
echo "[sample] observed_frames=$OBSERVED_FRAMES future_frames=$FUTURE_FRAMES lstm_keyframes=$LSTM_KEYFRAME_COUNT"
echo "[sample] protein_mode=rigid_residue pocket_mode=electron_cloud_anchored_ligand ligand_mode=sequential_cloud_diffusion"
echo "[sample] protein_output_mode=$PROTEIN_OUTPUT_MODE ligand_rigid_pose=$LIGAND_RIGID_POSE cloud_encoder=e3 cloud_channels=protein,ligand cloud_grid=$CLOUD_GRID_SIZE padding_A=$CLOUD_BOX_PADDING_A voxel_A_range=[$CLOUD_MIN_VOXEL_A,$CLOUD_MAX_VOXEL_A] sigma_A=$CLOUD_GAUSS_SIGMA_A cloud_topk=$CLOUD_POINT_TOPK cloud_knn=$CLOUD_KNN cloud_egnn_layers=$CLOUD_EGNN_LAYERS"

export SAMPLE_STEPS
export OUT_ROOT
export OBSERVED_FRAMES
export FUTURE_FRAMES
export LSTM_KEYFRAME_COUNT
export CONDITION_PROTEIN_ONLY_CLOUD
export ROLLOUT_FAST_PROTEIN_CLOUD
export PROTEIN_BACKBONE_PROJECT
export PROTEIN_BACKBONE_PROJECT_MODE
export PROTEIN_BACKBONE_PROJECT_ITERS
export PROTEIN_BACKBONE_PROJECT_STRENGTH
export PROTEIN_BACKBONE_FORCE_SEQUENTIAL_CHAIN
export PROTEIN_BACKBONE_PROJECT_EACH_DIFFUSION_STEP
export PROTEIN_OUTPUT_MODE
export LIGAND_RIGID_POSE
export CLOUD_GRID_SIZE
export CLOUD_BOX_PADDING_A
export CLOUD_MIN_VOXEL_A
export CLOUD_MAX_VOXEL_A
export CLOUD_GAUSS_SIGMA_A
export CLOUD_POINT_TOPK
export CLOUD_KNN
export CLOUD_EGNN_LAYERS

"$PYTHON_BIN" -u main.py --sample \
  --traj "$TRAJ_NAME" \
  --ckpt "$CKPT_PATH" \
  --src_frame "$SRC_FRAME" \
  --horizon "$HORIZON" \
  --n_samples "$N_SAMPLES" \
  --graph_root "$GRAPH_ROOT" \
  --data_root "$DATA_ROOT"
