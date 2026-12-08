#!/bin/bash
#SBATCH --partition=c
#SBATCH --qos=c_short
#SBATCH --cpus-per-task=6
#SBATCH --time=02:00:00
#SBATCH --mem=6G
#SBATCH --job-name=openmm_vbc_f1to6
#SBATCH --output=/groups/goloborodko/projects/vladimir/openmm_vbc/tests/out/valency_fluid_cpu_%j.out
#SBATCH --error=/groups/goloborodko/projects/vladimir/openmm_vbc/tests/out/valency_fluid_cpu_%j.err
# Six valency tests (f = 1..6) of a 100-particle standard-VBC fluid, one CPU core each, in parallel.
# PY = python of an environment with openmm (default: the conda env; OPENMM_PY overrides). Args: steps (default 200000) beta (default 3).
PY=${OPENMM_PY:-/groups/goloborodko/projects/vladimir/envs/openmm/bin/python}
STEPS=${1:-200000}; BETA=${2:-3.0}
cd /groups/goloborodko/projects/vladimir/openmm_vbc
export OPENMM_CPU_THREADS=1
echo "python: $PY ($($PY -c 'import openmm; print(openmm.__version__)')) | steps $STEPS beta $BETA | $(date)"
for f in 1 2 3 4 5 6; do
  $PY tests/valency_fluid_cpu.py --f $f --N 100 --rho 0.05 --beta $BETA --steps $STEPS --threads 1 --out tests/out > tests/out/valency_f$f.log 2>&1 &
done
wait
cat tests/out/valency_f?.log
$PY tests/summarize_valency_fluid.py tests/out $BETA
