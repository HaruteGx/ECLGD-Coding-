#!/bin/bash
#SBATCH -J temporal_cloud_diff
#SBATCH -p gpu_5090
#SBATCH --gpus=8
#SBATCH --cpus-per-task=64
#SBATCH -t 120:00:00
#SBATCH -o %x_%j.out
#SBATCH -x wqd10nah10g3

set -euo pipefail

nvidia-smi
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
GPU_COUNT="${GPU_COUNT:-${SLURM_GPUS_ON_NODE:-8}}"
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

# Paths
ROOT_DIR="${ROOT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
GRAPH_ROOT="${GRAPH_ROOT:-$ROOT_DIR/graph_cache}"
DEFAULT_DATA_ROOT="$ROOT_DIR/npz dataset"
if [[ -d "$ROOT_DIR/npzdata" ]]; then
  DEFAULT_DATA_ROOT="$ROOT_DIR/npzdata"
fi
if [[ -z "${DATA_ROOT:-}" ]]; then
  DATA_ROOT="$DEFAULT_DATA_ROOT"
fi
export GRAPH_ROOT
export DATA_ROOT
export ROOT_DIR
export OUT_ROOT="${OUT_ROOT:-$ROOT_DIR/outputs}"
RESUME_CKPT="${RESUME_CKPT:-}"
export RESUME_CKPT

# Dataset / training size
export SMOKE_TEST_GRAPHS="${SMOKE_TEST_GRAPHS:-0}"
export VAL_SPLIT_FRAC="${VAL_SPLIT_FRAC:-0.03}"
export TEST_SPLIT_FRAC="${TEST_SPLIT_FRAC:-0.03}"
export NUM_EPOCHS="${NUM_EPOCHS:-50}"
export ENERGY_KEYFRAMES="${ENERGY_KEYFRAMES:-0}"
if [[ "$ENERGY_KEYFRAMES" != "0" && "$ENERGY_KEYFRAMES" != "false" && "$ENERGY_KEYFRAMES" != "no" && "$ENERGY_KEYFRAMES" != "off" ]]; then
  export BATCH_SIZE="${BATCH_SIZE:-$GPU_COUNT}"
  export FUTURE_FRAMES="${FUTURE_FRAMES:-90}"
else
  export BATCH_SIZE="${BATCH_SIZE:-8}"
fi
export GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-2}"
export NUM_WORKERS="${NUM_WORKERS:-32}"
export DATALOADER_TIMEOUT_SECONDS="${DATALOADER_TIMEOUT_SECONDS:-300}"
export DATALOADER_PREFETCH_FACTOR="${DATALOADER_PREFETCH_FACTOR:-2}"
export DATALOADER_PERSISTENT_WORKERS="${DATALOADER_PERSISTENT_WORKERS:-1}"
export DATASET_SAMPLE_TIMEOUT_SECONDS="${DATASET_SAMPLE_TIMEOUT_SECONDS:-120}"
export TRAIN_STEP_DEBUG="${TRAIN_STEP_DEBUG:-0}"
export TRAIN_LOG_EVERY_STEPS="${TRAIN_LOG_EVERY_STEPS:-5}"
export TEMPORAL_INTERNAL_DEBUG="${TEMPORAL_INTERNAL_DEBUG:-0}"
export TEMPORAL_DEBUG_EVERY_FRAMES="${TEMPORAL_DEBUG_EVERY_FRAMES:-10}"
export TEMPORAL_DEBUG_ALL_RANKS="${TEMPORAL_DEBUG_ALL_RANKS:-0}"

# Temporal setup
# Conditional trajectory modeling by default:
# condition on an observed trajectory window; its final frame is the physical
# rollout source, and all targets are strictly later. Set TRAIN_OBJECTIVE=local_transition to run the
# older one-step transition task.
export TRAIN_OBJECTIVE="${TRAIN_OBJECTIVE:-full_trajectory}"
if [[ "$TRAIN_OBJECTIVE" == "local_transition" ]]; then
  export OBSERVED_FRAMES="${OBSERVED_FRAMES:-4}"
  export FUTURE_FRAMES="${FUTURE_FRAMES:-1}"
  export LSTM_KEYFRAME_COUNT="${LSTM_KEYFRAME_COUNT:-1}"
  export TRAJ_SOURCE_FRAME="${TRAJ_SOURCE_FRAME:-}"
  export TRAJ_TARGET_START_FRAME="${TRAJ_TARGET_START_FRAME:-}"
  export TRAJ_WINDOW_STRIDE="${TRAJ_WINDOW_STRIDE:-0}"
  export TRAJ_RANDOM_WINDOW="${TRAJ_RANDOM_WINDOW:-1}"
  export TRAJ_RANDOM_STRIDE="${TRAJ_RANDOM_STRIDE:-1}"
  export TRAJ_MIN_FRAME_STRIDE="${TRAJ_MIN_FRAME_STRIDE:-1}"
  export TRAJ_MAX_FRAME_STRIDE="${TRAJ_MAX_FRAME_STRIDE:-10}"
  export TRAJ_RANDOM_WINDOWS_PER_TRAJ="${TRAJ_RANDOM_WINDOWS_PER_TRAJ:-8}"
  export TRAJ_STATIC_CONTEXT_PROB="${TRAJ_STATIC_CONTEXT_PROB:-0.0}"
else
  export OBSERVED_FRAMES="${OBSERVED_FRAMES:-10}"
  export FUTURE_FRAMES="${FUTURE_FRAMES:-100}"
  export LSTM_KEYFRAME_COUNT="${LSTM_KEYFRAME_COUNT:-10}"
  export TRAJ_SOURCE_FRAME="${TRAJ_SOURCE_FRAME:-}"
  export TRAJ_TARGET_START_FRAME="${TRAJ_TARGET_START_FRAME:-}"
  export TRAJ_WINDOW_STRIDE="${TRAJ_WINDOW_STRIDE:-0}"
  export TRAJ_RANDOM_WINDOW="${TRAJ_RANDOM_WINDOW:-0}"
  export TRAJ_RANDOM_STRIDE="${TRAJ_RANDOM_STRIDE:-0}"
  export TRAJ_MIN_FRAME_STRIDE="${TRAJ_MIN_FRAME_STRIDE:-1}"
  export TRAJ_MAX_FRAME_STRIDE="${TRAJ_MAX_FRAME_STRIDE:-1}"
  export TRAJ_RANDOM_WINDOWS_PER_TRAJ="${TRAJ_RANDOM_WINDOWS_PER_TRAJ:-1}"
  export TRAJ_STATIC_CONTEXT_PROB="${TRAJ_STATIC_CONTEXT_PROB:-0.0}"
fi
export OBSERVED_GRAD_FRAMES="${OBSERVED_GRAD_FRAMES:-1}"
export TRAJ_LEVEL="${TRAJ_LEVEL:-integrated}"
export TRAJ_TARGET_FRAME_STRIDE="${TRAJ_TARGET_FRAME_STRIDE:-1}"
export TRAJ_OBSERVED_FRAME_STRIDE="${TRAJ_OBSERVED_FRAME_STRIDE:-1}"
export TRAJ_FORCE_FINAL_FRAME="${TRAJ_FORCE_FINAL_FRAME:-0}"

# Trajectory-level diffusion sampling / training
export DIFFUSION_STEPS="${DIFFUSION_STEPS:-100}"
export SAMPLE_DIFFUSION_STEPS="${SAMPLE_DIFFUSION_STEPS:-50}"

# Model
export PROTEIN_OUTPUT_MODE="${PROTEIN_OUTPUT_MODE:-frame}"
export PROTEIN_SE3_LAYERS="${PROTEIN_SE3_LAYERS:-3}"
export PROTEIN_SE3_KNN="${PROTEIN_SE3_KNN:-16}"
export PROTEIN_SE3_VECTOR_CHANNELS="${PROTEIN_SE3_VECTOR_CHANNELS:-16}"
export PROTEIN_SE3_RBF_DIM="${PROTEIN_SE3_RBF_DIM:-16}"
export PROTEIN_SE3_RADIUS_A="${PROTEIN_SE3_RADIUS_A:-20.0}"
export LIGAND_RIGID_POSE="${LIGAND_RIGID_POSE:-1}"
export CLOUD_GRID_SIZE="${CLOUD_GRID_SIZE:-40}"
export CLOUD_BOX_PADDING_A="${CLOUD_BOX_PADDING_A:-2.0}"
export CLOUD_MIN_VOXEL_A="${CLOUD_MIN_VOXEL_A:-0.25}"
export CLOUD_MAX_VOXEL_A="${CLOUD_MAX_VOXEL_A:-1.0}"
export CLOUD_GAUSS_SIGMA_A="${CLOUD_GAUSS_SIGMA_A:-1.0}"
export CLOUD_LIGAND_DROPOUT="${CLOUD_LIGAND_DROPOUT:-0.35}"
export CONDITION_PROTEIN_ONLY_CLOUD="${CONDITION_PROTEIN_ONLY_CLOUD:-0}"
export ROLLOUT_FAST_PROTEIN_CLOUD="${ROLLOUT_FAST_PROTEIN_CLOUD:-1}"
export STRICT_TRAJECTORY_ALIGNMENT="${STRICT_TRAJECTORY_ALIGNMENT:-1}"
export DYNAMIC_GRAPH_ENABLED="${DYNAMIC_GRAPH_ENABLED:-1}"
export DYNAMIC_GRAPH_RADIUS_A="${DYNAMIC_GRAPH_RADIUS_A:-4.5}"
export DYNAMIC_GRAPH_MAX_NEIGHBORS="${DYNAMIC_GRAPH_MAX_NEIGHBORS:-32}"
export DYNAMIC_GRAPH_CHUNK_SIZE="${DYNAMIC_GRAPH_CHUNK_SIZE:-256}"
export MD_USE_PBC="${MD_USE_PBC:-1}"
export MD_CONSERVATIVE_LOSS_WEIGHT="${MD_CONSERVATIVE_LOSS_WEIGHT:-0.05}"
export MD_FORCE_CONSISTENCY_LOSS_WEIGHT="${MD_FORCE_CONSISTENCY_LOSS_WEIGHT:-0.05}"
export MD_ENERGY_CONSISTENCY_LOSS_WEIGHT="${MD_ENERGY_CONSISTENCY_LOSS_WEIGHT:-0.02}"
export MD_INTERFACE_ENERGY_LOSS_WEIGHT="${MD_INTERFACE_ENERGY_LOSS_WEIGHT:-0.05}"
export MD_FORCE_ACCEL_NORM_A_PS2="${MD_FORCE_ACCEL_NORM_A_PS2:-1000.0}"
export MD_ENERGY_NORM_KCAL_PER_MOL_ATOM="${MD_ENERGY_NORM_KCAL_PER_MOL_ATOM:-10.0}"
export MD_INTERFACE_ENERGY_NORM_KCAL_PER_MOL_LIGAND_ATOM="${MD_INTERFACE_ENERGY_NORM_KCAL_PER_MOL_LIGAND_ATOM:-10.0}"
export MD_FORCE_CUTOFF_A="${MD_FORCE_CUTOFF_A:-10.0}"
export MD_VALIDATION_METRICS="${MD_VALIDATION_METRICS:-1}"
export CLOUD_POINT_TOPK="${CLOUD_POINT_TOPK:-256}"
export CLOUD_KNN="${CLOUD_KNN:-32}"
export CLOUD_EGNN_LAYERS="${CLOUD_EGNN_LAYERS:-3}"

# Loss weights for the current trajectory-level model.
export LATENT_LOSS_WEIGHT="${LATENT_LOSS_WEIGHT:-0.3}"
export PHYSICS_LOSS_WEIGHT="${PHYSICS_LOSS_WEIGHT:-0.2}"
export DISTOGRAM_LOSS_WEIGHT="${DISTOGRAM_LOSS_WEIGHT:-0.2}"
export DISTOGRAM_MAX_TOKENS="${DISTOGRAM_MAX_TOKENS:-256}"
export TRAJECTORY_BACKBONE_GEOMETRY_WEIGHT="${TRAJECTORY_BACKBONE_GEOMETRY_WEIGHT:-0.35}"
export TRAJECTORY_BACKBONE_SMOOTH_WEIGHT="${TRAJECTORY_BACKBONE_SMOOTH_WEIGHT:-0.25}"
export TRAJECTORY_PEPTIDE_BOND_WEIGHT="${TRAJECTORY_PEPTIDE_BOND_WEIGHT:-0.35}"
export TRAJECTORY_CA_CONTINUITY_WEIGHT="${TRAJECTORY_CA_CONTINUITY_WEIGHT:-0.25}"
export TRAJECTORY_BACKBONE_DIRECTION_WEIGHT="${TRAJECTORY_BACKBONE_DIRECTION_WEIGHT:-0.20}"
export TRAJECTORY_CLASH_WEIGHT="${TRAJECTORY_CLASH_WEIGHT:-0.05}"
export TRAJECTORY_CLASH_MAX_FRAMES="${TRAJECTORY_CLASH_MAX_FRAMES:-8}"
export TRAJECTORY_FRAME_ROT_SCALE_RAD="${TRAJECTORY_FRAME_ROT_SCALE_RAD:-3.141592653589793}"
export TRAJECTORY_CLASH_MAX_LIGAND="${TRAJECTORY_CLASH_MAX_LIGAND:-64}"
export TRAJECTORY_CLASH_MAX_PROTEIN="${TRAJECTORY_CLASH_MAX_PROTEIN:-256}"
export PROTEIN_BACKBONE_PROJECT="${PROTEIN_BACKBONE_PROJECT:-1}"
export PROTEIN_BACKBONE_PROJECT_MODE="${PROTEIN_BACKBONE_PROJECT_MODE:-bond_constraints}"
export PROTEIN_BACKBONE_PROJECT_ITERS="${PROTEIN_BACKBONE_PROJECT_ITERS:-4}"
export PROTEIN_BACKBONE_PROJECT_STRENGTH="${PROTEIN_BACKBONE_PROJECT_STRENGTH:-0.5}"
export PROTEIN_BACKBONE_FORCE_SEQUENTIAL_CHAIN="${PROTEIN_BACKBONE_FORCE_SEQUENTIAL_CHAIN:-0}"
export PROTEIN_BACKBONE_PROJECT_EACH_DIFFUSION_STEP="${PROTEIN_BACKBONE_PROJECT_EACH_DIFFUSION_STEP:-1}"
export LSTM_PROTEIN_CONTEXT_WEIGHT="${LSTM_PROTEIN_CONTEXT_WEIGHT:-0.35}"

# Adjacent-frame increment diffusion and cumulative absolute anchoring.
export DIFFUSION_INCREMENT_NOISE_LOSS_WEIGHT="${DIFFUSION_INCREMENT_NOISE_LOSS_WEIGHT:-1.0}"
export DIFFUSION_INCREMENT_X0_LOSS_WEIGHT="${DIFFUSION_INCREMENT_X0_LOSS_WEIGHT:-1.0}"
export DIFFUSION_ABSOLUTE_ANCHOR_LOSS_WEIGHT="${DIFFUSION_ABSOLUTE_ANCHOR_LOSS_WEIGHT:-2.0}"
export DIFFUSION_ABSOLUTE_ANCHOR_HORIZON_GAMMA="${DIFFUSION_ABSOLUTE_ANCHOR_HORIZON_GAMMA:-1.0}"
export CLASH_LOSS_WEIGHT="${CLASH_LOSS_WEIGHT:-0.0}"
export ROLLOUT_LOSS_WEIGHT="${ROLLOUT_LOSS_WEIGHT:-0.0}"
export ROLLOUT_FINAL_LOSS_WEIGHT="${ROLLOUT_FINAL_LOSS_WEIGHT:-0.0}"
export ROLLOUT_VELOCITY_LOSS_WEIGHT="${ROLLOUT_VELOCITY_LOSS_WEIGHT:-0.0}"
export ROLLOUT_CENTER_LOSS_WEIGHT="${ROLLOUT_CENTER_LOSS_WEIGHT:-0.0}"
export LIGAND_RIGID_LOSS_WEIGHT="${LIGAND_RIGID_LOSS_WEIGHT:-0.0}"
export PLANNER_DELTA_LOSS_WEIGHT="${PLANNER_DELTA_LOSS_WEIGHT:-0.0}"
export PLANNER_KEY_DELTA_LOSS_WEIGHT="${PLANNER_KEY_DELTA_LOSS_WEIGHT:-0.0}"
export PHYSICS_VELOCITY_WEIGHT="${PHYSICS_VELOCITY_WEIGHT:-0.0}"
export PHYSICS_MOLD_WEIGHT="${PHYSICS_MOLD_WEIGHT:-0.0}"
export PHYSICS_GEOMETRY_WEIGHT="${PHYSICS_GEOMETRY_WEIGHT:-0.0}"
export CLOUD_MOLD_PROTEIN_WEIGHT="${CLOUD_MOLD_PROTEIN_WEIGHT:-0.0}"
export CLOUD_MOLD_LIGAND_WEIGHT="${CLOUD_MOLD_LIGAND_WEIGHT:-0.0}"
export CLOUD_MOLD_CENTER_WEIGHT="${CLOUD_MOLD_CENTER_WEIGHT:-0.0}"

# Optimizer / scheduler
export LR="${LR:-5e-5}"
export MIN_LR="${MIN_LR:-5e-7}"
export LR_SCHEDULER="${LR_SCHEDULER:-anchored_exp}"
export LR_ANCHOR_EPOCH="${LR_ANCHOR_EPOCH:-35}"
export LR_ANCHOR_VALUE="${LR_ANCHOR_VALUE:-2e-5}"
export LR_FINAL_EPOCH="${LR_FINAL_EPOCH:-50}"
export LR_FINAL_VALUE="${LR_FINAL_VALUE:-1e-5}"
export LR_PLATEAU_FACTOR="${LR_PLATEAU_FACTOR:-0.5}"
export LR_PLATEAU_PATIENCE="${LR_PLATEAU_PATIENCE:-3}"
export LR_PLATEAU_THRESHOLD="${LR_PLATEAU_THRESHOLD:-0.005}"
export LR_PLATEAU_COOLDOWN="${LR_PLATEAU_COOLDOWN:-1}"

# Eval
export TRAJ_EVAL_EVERY_EPOCHS="${TRAJ_EVAL_EVERY_EPOCHS:-5}"
export TRAJ_EVAL_MAX_SAMPLES="${TRAJ_EVAL_MAX_SAMPLES:-8}"
export TRAJ_EVAL_LOG_EVERY_SAMPLES="${TRAJ_EVAL_LOG_EVERY_SAMPLES:-5}"
export TRAJ_EVAL_SAMPLE_STEPS="${TRAJ_EVAL_SAMPLE_STEPS:-20}"
export TRAJ_EVAL_TEACHER_FORCED="${TRAJ_EVAL_TEACHER_FORCED:-0}"
export TRAJ_EVAL_SEED="${TRAJ_EVAL_SEED:-42}"
export TRAJ_EVAL_POSTPROCESS_PDB="${TRAJ_EVAL_POSTPROCESS_PDB:-0}"
export TRAJ_EVAL_MATCH_TRAIN_WINDOWS="${TRAJ_EVAL_MATCH_TRAIN_WINDOWS:-1}"
export TRAJ_EVAL_STRIDE_SWEEP="${TRAJ_EVAL_STRIDE_SWEEP:-}"
export EARLY_STOPPING_ENABLED="${EARLY_STOPPING_ENABLED:-0}"
export EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-3}"
export EARLY_STOPPING_MIN_DELTA="${EARLY_STOPPING_MIN_DELTA:-0.0}"
export EARLY_STOPPING_METRIC="${EARLY_STOPPING_METRIC:-pocket_traj_rmse_A}"
export TRAIN_SAVE_FINAL_SAMPLE="${TRAIN_SAVE_FINAL_SAMPLE:-0}"
export TRAIN_FINAL_SAMPLE_STEPS="${TRAIN_FINAL_SAMPLE_STEPS:-$TRAJ_EVAL_SAMPLE_STEPS}"

# Runtime
NPROC_PER_NODE="${NPROC_PER_NODE:-}"
NNODES="${NNODES:-${SLURM_NNODES:-1}}"
NODE_RANK="${NODE_RANK:-${SLURM_NODEID:-${SLURM_PROCID:-0}}}"
RDZV_ID="${RDZV_ID:-${SLURM_JOB_ID:-ecmdgnn}}"
if [[ -z "${MASTER_PORT:-}" ]]; then
  if [[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]]; then
    MASTER_PORT="$((29500 + SLURM_JOB_ID % 1000))"
  else
    MASTER_PORT="29500"
  fi
fi
if [[ -z "${MASTER_ADDR:-}" ]]; then
  if [[ -n "${SLURM_JOB_NODELIST:-}" ]] && command -v scontrol >/dev/null 2>&1; then
    MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
  else
    MASTER_ADDR="${HOSTNAME:-127.0.0.1}"
  fi
fi
export MASTER_ADDR MASTER_PORT RDZV_ID NNODES NODE_RANK
PYTHON_BIN="${PYTHON_BIN:-python}"
export AMP_ENABLED="${AMP_ENABLED:-1}"
export AMP_DTYPE="${AMP_DTYPE:-bf16}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export DDP_TIMEOUT_MINUTES="${DDP_TIMEOUT_MINUTES:-15}"
export DDP_FIND_UNUSED_PARAMETERS="${DDP_FIND_UNUSED_PARAMETERS:-0}"
export DDP_RANK_LOG_EVERY_STEPS="${DDP_RANK_LOG_EVERY_STEPS:-0}"
export SKIP_BAD_GRAPH_CACHE="${SKIP_BAD_GRAPH_CACHE:-1}"
export DATASET_VALIDATE_GRAPH="${DATASET_VALIDATE_GRAPH:-0}"
export MAX_GRAPH_NODES="${MAX_GRAPH_NODES:-4096}"
export MAX_PROTEIN_RESIDUES="${MAX_PROTEIN_RESIDUES:-2048}"
export MAX_GRAPH_EDGES="${MAX_GRAPH_EDGES:-250000}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-$PYTORCH_ALLOC_CONF}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_RAS_ENABLE="${NCCL_RAS_ENABLE:-0}"
export TORCH_FR_BUFFER_SIZE="${TORCH_FR_BUFFER_SIZE:-1048576}"
export TORCH_NCCL_DUMP_ON_TIMEOUT="${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_DISTRIBUTED_DEBUG="${TORCH_DISTRIBUTED_DEBUG:-OFF}"

_prepend_lib_path() {
  local path="$1"
  if [[ -n "$path" && -d "$path" ]]; then
    case ":${LD_LIBRARY_PATH:-}:" in
      *":$path:"*) ;;
      *) export LD_LIBRARY_PATH="$path:${LD_LIBRARY_PATH:-}" ;;
    esac
  fi
}

# PyTorch GPU builds import NCCL even before training starts.  On some clusters
# NCCL is installed but not visible until the CUDA/NCCL modules or conda lib dir
# are added to LD_LIBRARY_PATH.
if [[ "${AUTO_LOAD_CUDA_MODULES:-1}" == "1" ]] && type module >/dev/null 2>&1; then
  set +e
  module load cuda >/dev/null 2>&1
  module load nccl >/dev/null 2>&1
  set -e
fi

_prepend_lib_path "${CONDA_PREFIX:-}/lib"
_prepend_lib_path "${CUDA_HOME:-}/lib64"
_prepend_lib_path "${CUDA_ROOT:-}/lib64"
_prepend_lib_path "/usr/local/cuda/lib64"
_prepend_lib_path "/usr/local/nccl/lib"
_prepend_lib_path "/usr/local/nccl/lib64"
_prepend_lib_path "/usr/lib/x86_64-linux-gnu"

if [[ -n "${CONDA_PREFIX:-}" ]]; then
  NCCL_LIB_DIR="$(find "$CONDA_PREFIX" -name 'libnccl.so.2' -printf '%h\n' -quit 2>/dev/null || true)"
  _prepend_lib_path "$NCCL_LIB_DIR"
fi

cd "$ROOT_DIR"

if ! "$PYTHON_BIN" - <<'PY'
import os
import torch
print("[preflight] torch=", torch.__version__, "cuda=", torch.version.cuda, "cuda_available=", torch.cuda.is_available())
print("[preflight] conda_prefix=", os.environ.get("CONDA_PREFIX", ""))
print("[preflight] ld_library_path_head=", ":".join(os.environ.get("LD_LIBRARY_PATH", "").split(":")[:6]))
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available")
device_count = torch.cuda.device_count()
print("[preflight] visible_cuda_devices=", os.environ.get("CUDA_VISIBLE_DEVICES", ""), "count=", device_count)
for idx in range(device_count):
    torch.cuda.set_device(idx)
    x = torch.empty((1,), device=f"cuda:{idx}")
    x.fill_(idx)
    torch.cuda.synchronize(idx)
    print(f"[preflight] cuda:{idx} allocation_ok name={torch.cuda.get_device_name(idx)}")
PY
then
  echo "[preflight] ERROR: Python/PyTorch failed before training." >&2
  echo "[preflight] If the message says CUDA-capable device(s) is/are busy or unavailable, the allocated GPU/node is unusable or conflicts with CUDA_VISIBLE_DEVICES." >&2
  echo "[preflight] Tried AUTO_LOAD_CUDA_MODULES=1 and added CONDA_PREFIX/lib, CUDA_HOME/lib64, /usr/local/cuda/lib64." >&2
  echo "[preflight] Check whether NCCL exists with: find \"\${CONDA_PREFIX:-}\" -name 'libnccl.so*'" >&2
  echo "[preflight] If it is absent, install/load NCCL, e.g. conda install -c nvidia nccl or module load nccl." >&2
  exit 127
fi

if [[ -z "$NPROC_PER_NODE" ]]; then
  if [[ "${SLURM_GPUS_ON_NODE:-}" =~ ^[0-9]+$ ]]; then
    NPROC_PER_NODE="$SLURM_GPUS_ON_NODE"
  elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES:-}" != "NoDevFiles" ]]; then
    IFS=',' read -ra _CUDA_VISIBLE_DEVICES_ARRAY <<< "$CUDA_VISIBLE_DEVICES"
    NPROC_PER_NODE="${#_CUDA_VISIBLE_DEVICES_ARRAY[@]}"
  else
    NPROC_PER_NODE="$GPU_COUNT"
  fi
fi
export NPROC_PER_NODE
if [[ "$NNODES" =~ ^[0-9]+$ ]]; then
  INT_NNODES="$NNODES"
else
  INT_NNODES=1
fi

echo "[run] root=$ROOT_DIR"
echo "[run] graph=$GRAPH_ROOT data=$DATA_ROOT out=$OUT_ROOT resume=${RESUME_CKPT:-none}"
echo "[run] nodes=$NNODES node_rank=$NODE_RANK gpus_per_node=$NPROC_PER_NODE samples=$SMOKE_TEST_GRAPHS epochs=$NUM_EPOCHS batch=$BATCH_SIZE accum=$GRAD_ACCUM_STEPS workers=$NUM_WORKERS"
echo "[run] rendezvous master=$MASTER_ADDR:$MASTER_PORT rdzv_id=$RDZV_ID"
echo "[run] split val=$VAL_SPLIT_FRAC test=$TEST_SPLIT_FRAC"
echo "[run] frames objective=$TRAIN_OBJECTIVE level=$TRAJ_LEVEL observed=$OBSERVED_FRAMES future=$FUTURE_FRAMES lstm_keyframes=${LSTM_KEYFRAME_COUNT:-auto} source=${TRAJ_SOURCE_FRAME:-auto} target_start=${TRAJ_TARGET_START_FRAME:-auto} obs_stride=$TRAJ_OBSERVED_FRAME_STRIDE target_stride=$TRAJ_TARGET_FRAME_STRIDE random_window=$TRAJ_RANDOM_WINDOW random_stride=$TRAJ_RANDOM_STRIDE stride_range=${TRAJ_MIN_FRAME_STRIDE}-${TRAJ_MAX_FRAME_STRIDE} windows_per_traj=$TRAJ_RANDOM_WINDOWS_PER_TRAJ static_context_prob=$TRAJ_STATIC_CONTEXT_PROB force_final=$TRAJ_FORCE_FINAL_FRAME window_stride=$TRAJ_WINDOW_STRIDE"
echo "[run] planner=integrated_lstm decoder=joint_local_increment_residual_diffusion"
echo "[run] eval every=$TRAJ_EVAL_EVERY_EPOCHS max_samples=$TRAJ_EVAL_MAX_SAMPLES sample_steps=$TRAJ_EVAL_SAMPLE_STEPS teacher_forced=$TRAJ_EVAL_TEACHER_FORCED seed=$TRAJ_EVAL_SEED postprocess_pdb=$TRAJ_EVAL_POSTPROCESS_PDB match_train_windows=$TRAJ_EVAL_MATCH_TRAIN_WINDOWS stride_sweep=${TRAJ_EVAL_STRIDE_SWEEP:-none}"
echo "[run] early_stopping enabled=$EARLY_STOPPING_ENABLED metric=$EARLY_STOPPING_METRIC patience_evals=$EARLY_STOPPING_PATIENCE min_delta=$EARLY_STOPPING_MIN_DELTA"
echo "[run] cloud_condition protein_only=$CONDITION_PROTEIN_ONLY_CLOUD ligand_dropout=$CLOUD_LIGAND_DROPOUT fast_rollout_protein_cloud=$ROLLOUT_FAST_PROTEIN_CLOUD"
echo "[run] final_train_sample save=$TRAIN_SAVE_FINAL_SAMPLE sample_steps=$TRAIN_FINAL_SAMPLE_STEPS"
echo "[run] dataset validate=$DATASET_VALIDATE_GRAPH skip_bad=$SKIP_BAD_GRAPH_CACHE sample_timeout=$DATASET_SAMPLE_TIMEOUT_SECONDS max_nodes=$MAX_GRAPH_NODES max_residues=$MAX_PROTEIN_RESIDUES max_edges=$MAX_GRAPH_EDGES bad_log=${BAD_GRAPH_LOG:-default}"
echo "[run] fail_fast dataloader_timeout=$DATALOADER_TIMEOUT_SECONDS prefetch=$DATALOADER_PREFETCH_FACTOR persistent_workers=$DATALOADER_PERSISTENT_WORKERS ddp_timeout_min=$DDP_TIMEOUT_MINUTES rank_log_every=$DDP_RANK_LOG_EVERY_STEPS train_step_debug=$TRAIN_STEP_DEBUG temporal_internal_debug=$TEMPORAL_INTERNAL_DEBUG temporal_debug_every_frames=$TEMPORAL_DEBUG_EVERY_FRAMES temporal_debug_all_ranks=$TEMPORAL_DEBUG_ALL_RANKS"
echo "[run] trajectory_refinement steps=$DIFFUSION_STEPS sample_steps=$SAMPLE_DIFFUSION_STEPS"
echo "[run] protein_encoder=se3_temporal_transformer se3_layers=$PROTEIN_SE3_LAYERS se3_knn=$PROTEIN_SE3_KNN vector_channels=$PROTEIN_SE3_VECTOR_CHANNELS rbf_dim=$PROTEIN_SE3_RBF_DIM radius_A=$PROTEIN_SE3_RADIUS_A"
echo "[run] diffusion_memory alloc_conf=$PYTORCH_CUDA_ALLOC_CONF"
echo "[run] loss latent=$LATENT_LOSS_WEIGHT physics=$PHYSICS_LOSS_WEIGHT distogram=$DISTOGRAM_LOSS_WEIGHT increment_noise=$DIFFUSION_INCREMENT_NOISE_LOSS_WEIGHT increment_x0=$DIFFUSION_INCREMENT_X0_LOSS_WEIGHT absolute_anchor=$DIFFUSION_ABSOLUTE_ANCHOR_LOSS_WEIGHT anchor_horizon_gamma=$DIFFUSION_ABSOLUTE_ANCHOR_HORIZON_GAMMA traj_bb_geom=$TRAJECTORY_BACKBONE_GEOMETRY_WEIGHT traj_bb_smooth=$TRAJECTORY_BACKBONE_SMOOTH_WEIGHT traj_peptide=$TRAJECTORY_PEPTIDE_BOND_WEIGHT traj_ca_cont=$TRAJECTORY_CA_CONTINUITY_WEIGHT traj_bb_dir=$TRAJECTORY_BACKBONE_DIRECTION_WEIGHT traj_clash=$TRAJECTORY_CLASH_WEIGHT clash_frames=$TRAJECTORY_CLASH_MAX_FRAMES frame_rot_scale_rad=$TRAJECTORY_FRAME_ROT_SCALE_RAD verlet=$MD_CONSERVATIVE_LOSS_WEIGHT force_consistency=$MD_FORCE_CONSISTENCY_LOSS_WEIGHT relative_energy=$MD_ENERGY_CONSISTENCY_LOSS_WEIGHT interface_energy=$MD_INTERFACE_ENERGY_LOSS_WEIGHT force_cutoff_A=$MD_FORCE_CUTOFF_A"
echo "[run] protein_backbone_project enabled=$PROTEIN_BACKBONE_PROJECT mode=$PROTEIN_BACKBONE_PROJECT_MODE iters=$PROTEIN_BACKBONE_PROJECT_ITERS strength=$PROTEIN_BACKBONE_PROJECT_STRENGTH force_sequential_chain=$PROTEIN_BACKBONE_FORCE_SEQUENTIAL_CHAIN each_diffusion_step=$PROTEIN_BACKBONE_PROJECT_EACH_DIFFUSION_STEP lstm_protein_context_weight=$LSTM_PROTEIN_CONTEXT_WEIGHT"
echo "[run] lr scheduler=$LR_SCHEDULER start=$LR anchor_epoch=$LR_ANCHOR_EPOCH anchor_lr=$LR_ANCHOR_VALUE final_epoch=$LR_FINAL_EPOCH final_lr=$LR_FINAL_VALUE"
echo "[run] python=$PYTHON_BIN auto_load_cuda_modules=${AUTO_LOAD_CUDA_MODULES:-1}"

train_args=(
  main.py
  --train
  --graph_root "$GRAPH_ROOT"
  --data_root "$DATA_ROOT"
)

if [[ -n "$RESUME_CKPT" ]]; then
  train_args+=(--resume_ckpt "$RESUME_CKPT")
fi

if (( INT_NNODES > 1 )); then
  if ! command -v srun >/dev/null 2>&1; then
    echo "[run] ERROR: multi-node launch requires srun, but srun was not found." >&2
    exit 127
  fi
  export TORCHRUN_NNODES="$NNODES"
  export TORCHRUN_NPROC_PER_NODE="$NPROC_PER_NODE"
  srun_cmd=(
    srun
    --ntasks "$NNODES"
    --ntasks-per-node 1
  )
  if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
    srun_cmd+=(--cpus-per-task "$SLURM_CPUS_PER_TASK")
  fi
  srun_cmd+=(
    bash
    -lc
    'set -euo pipefail
node_rank="${SLURM_NODEID:-${SLURM_PROCID:-${NODE_RANK:-0}}}"
cd "$ROOT_DIR"
cmd=(
  torchrun
  --nnodes "$TORCHRUN_NNODES"
  --node_rank "$node_rank"
  --nproc_per_node "$TORCHRUN_NPROC_PER_NODE"
  --rdzv_backend c10d
  --rdzv_endpoint "$MASTER_ADDR:$MASTER_PORT"
  --rdzv_id "$RDZV_ID"
  main.py
  --train
  --graph_root "$GRAPH_ROOT"
  --data_root "$DATA_ROOT"
)
if [[ -n "${RESUME_CKPT:-}" ]]; then
  cmd+=(--resume_ckpt "$RESUME_CKPT")
fi
echo "[run] launch host=$(hostname) node_rank=$node_rank nnodes=$TORCHRUN_NNODES nproc_per_node=$TORCHRUN_NPROC_PER_NODE master=$MASTER_ADDR:$MASTER_PORT"
"${cmd[@]}"'
  )
  "${srun_cmd[@]}"
else
  cmd=(
    torchrun
    --standalone
    --nproc_per_node "$NPROC_PER_NODE"
    "${train_args[@]}"
  )
  "${cmd[@]}"
fi
