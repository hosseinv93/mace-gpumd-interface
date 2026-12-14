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
# No CUDA or Python modules are needed at run time: run.sh uses the libraries installed by install.sh.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
bash run.sh
