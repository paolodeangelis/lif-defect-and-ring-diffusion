#! /bin/env python3

import os
import sys
import argparse
import numpy as np


FORMAT = r"""#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name={0:06d}-{1:06d}        # nome della simulazione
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
export ASE_ESPRESSO_COMMAND_BASE='srun --cpu-bind=cores pw.x'

ulimit -s unlimited

#source ../venv/bin/activate
source /leonardo/home/userexternal/pdeangel/.venvs/venv_ase/bin/activate

which pip
which python

python  mass-production.py -d ../1.5-AIMD-Conf_int2/ -Ns {0:d} -Ne {1:d} --remove-dos-file
                                             
"""
def main():
    parser = argparse.ArgumentParser(
        prog='Write SLURM script',
    )
    parser.add_argument("-s", "--start", action="store", type=int,  required=True)
    parser.add_argument("-e", "--end", action="store", type=int,  required=True)
    parser.add_argument("-i", "--interval", action="store", type=int,  required=True)

    i0 = parser.parse_args().start
    i1 = parser.parse_args().end
    interval = parser.parse_args().interval

    all = np.arange(i0, i1+1, interval)
    if all[-1] != i1:
        all = np.append(all, i1)

    for c0, c1 in zip(all[:-1], all[1:]):
        with open(f"run_{c0:06d}-{c1-1:06d}.sh", "w") as f:
            if c1 < i1:
                f.write(FORMAT.format(c0, c1-1))
            else:
                f.write(FORMAT.format(c0, c1))
            
if __name__ == "__main__":
    main()


