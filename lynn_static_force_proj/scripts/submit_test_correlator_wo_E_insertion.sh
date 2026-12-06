#!/bin/bash
#SBATCH --job-name=correlator_without_E_insertion
#SBATCH --partition=compute2011
#SBATCH --array=1-100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --output=/home/m2427382/Wilson-Loop-Project/lynn_static_force_proj/logs/wo_E_job_%A_task_%a.out

set -euo pipefail

cd /home/m2427382/Wilson-Loop-Project/lynn_static_force_proj

module purge
module load compiler/gcc/10.2.1
module load mpi/openmpi/4.1.0-no_ucx
module load mkl/latest

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_THREADING_LAYER=sequential

export NCFG="${NCFG:-${SLURM_ARRAY_TASK_ID:-1}}"
export RMAX="${RMAX:-4}"
export TMAX="${TMAX:-8}"
export T0_MODE="${T0_MODE:-fixed}"
export T0_FIXED="${T0_FIXED:-0}"
export T0_START="${T0_START:-0}"
export T0_STRIDE="${T0_STRIDE:-1}"

echo "HOST=$(hostname)"
echo "DATE=$(date)"
echo "JOB_ID=${SLURM_JOB_ID:-none}"
echo "ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID:-none}"
echo "NCFG=${NCFG}"
echo "RMAX=${RMAX}"
echo "TMAX=${TMAX}"
echo "T0_MODE=${T0_MODE}"

mkdir -p results logs

CFG_OUT="results/outputs/correlator_wo_E_insertion_cfg_${NCFG}.csv"
MERGED_OUT="results/spatial_wo_E_insertion_avg_RT_R1-4_T1-8_n1-100.csv"

mpirun \
  -x NCFG \
  -x RMAX \
  -x TMAX \
  -x T0_MODE \
  -x T0_FIXED \
  -x T0_START \
  -x T0_STRIDE \
  -np 1 \
  ./build/test_correlator_wo_E_insertion > "${CFG_OUT}"

# Safely merge all completed configs 1..100 verbatim using an exclusive file lock
(
  flock -x 200 # lock so only one task writes to the merged file at a time
  echo "cfg,T,R,Nsrc,Re,Im" > "${MERGED_OUT}"
  for i in $(seq 1 100); do
      if [ -f "results/outputs/correlator_wo_E_insertion_cfg_${i}.csv" ]; then
          cat "results/outputs/correlator_wo_E_insertion_cfg_${i}.csv" >> "${MERGED_OUT}"
      fi
  done
) 200>"results/.merge_wo_E.lock"