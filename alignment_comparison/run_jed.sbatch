#!/bin/bash
#SBATCH --job-name=food-align
#SBATCH --partition=academic
#SBATCH --account=master
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/align-%j.out
#SBATCH --error=logs/align-%j.err
set -euo pipefail
module load gcc python
source "$HOME/venvs/food/bin/activate"
cd /scratch/bendaoud/food/alignment_comparison
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
srun python -u compare_alignments.py --native ../estimation_files/epoch_data.nc --hmp ../event_wise_activity/epoch_data_3.nc --workers 4
