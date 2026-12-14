#!/bin/bash
#SBATCH --job-name=food-hmp3
#SBATCH --partition=academic
#SBATCH --account=master
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/hmp3-%j.out
#SBATCH --error=logs/hmp3-%j.err
set -euo pipefail

# Submit from the directory containing this script in a checkout of the project.
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from this analysis directory}"
module load gcc python
source "${FOODEEG_VENV:-$HOME/venvs/food}/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/food-mpl-${SLURM_JOB_ID}"

srun python -u resume_hmp.py --workers "$SLURM_CPUS_PER_TASK" "$@"
