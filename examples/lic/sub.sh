#!/bin/bash
#SBATCH --job-name=gpumd-mace-basic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=run-%j.out
# Generic Slurm template. Add your site's account/partition on the command line or as #SBATCH lines, e.g.
#   sbatch --account=<account> --partition=<gpu partition> sub.sh
# If needed, load your CUDA/compiler/Python environment modules below before run.sh.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
# module load <your CUDA 12 and Python 3.12 modules>
bash run.sh
