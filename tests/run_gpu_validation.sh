#!/bin/bash
#SBATCH --partition=g
#SBATCH --qos=g_short
#SBATCH --gres=gpu:1
#SBATCH --constraint="g1|g2|g4"
#SBATCH --time=02:00:00
#SBATCH --mem=8G
#SBATCH --job-name=openmm_vbc_gpu
#SBATCH --output=/groups/goloborodko/projects/vladimir/openmm_vbc/tests/gpu_validation_%j.out
#SBATCH --error=/groups/goloborodko/projects/vladimir/openmm_vbc/tests/gpu_validation_%j.err
# GPU validation of openmm_vbc: sbatch [--export=ALL,OPENMM_ENV=<env>] run_gpu_validation.sh [n_steps] [CUDA|OpenCL]
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
source ~/load_gcc.sh > /dev/null 2>&1
OPENMM_ENV=${OPENMM_ENV:-/groups/goloborodko/projects/vladimir/envs/openmm}
export PATH=$OPENMM_ENV/bin:$PATH
echo "env: $OPENMM_ENV"
cd /groups/goloborodko/projects/vladimir/openmm_vbc
python -m openmm.testInstallation | tail -8
python tests/gpu_validation.py ${1:-200000} ${2:-CUDA}
