#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=phonopy       # nome della simulazione
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mem-per-cpu=16G
#SBATCH -A IscrB_THERECOM
#SBATCH -p boost_usr_prod

module purge
module load profile/chem-phys
module load quantum-espresso/7.2--openmpi--4.1.4--nvhpc--23.1-openblas-cuda-11.8

export PYTHONUNBUFFERED=TRUE
export OMP_NUM_THREADS=${{SLURM_CPUS_PER_TASK}}
# export OMP_PLACES=cores
# export OMP_PROC_BIND=close
export CRAY_CUDA_MPS=1

ulimit -s unlimited

srun --cpu-bind=cores pw.x -i LiF-001.pwi > LiF-001.pwo
srun --cpu-bind=cores pw.x -i LiF-002.pwi > LiF-002.pwo
