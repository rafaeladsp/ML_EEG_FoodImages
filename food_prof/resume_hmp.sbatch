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
module load gcc python
source "$HOME/venvs/food/bin/activate"
cd /scratch/bendaoud/food
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
srun python -u resume_hmp.py
