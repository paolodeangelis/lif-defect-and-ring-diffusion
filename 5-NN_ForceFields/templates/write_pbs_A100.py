#! /bin/env python3

import os
import sys
import argparse
import numpy as np


FORMAT = r"""#!/bin/bash -l
#PBS -l select=1:ncpus=16:mpiprocs=1:ngpus=2:ompthreads=2
#PBS -l walltime=24:00:0
#PBS -j oe
#PBS -N {0:06d}-{1:06d}
#PBS -q gpu_a100

#source /projects/atomisticsimulations/Manyi/Miniconda3-DeepMD-2.1-test.env

cd $PBS_O_WORKDIR
echo $(pwd)

module load amd_apps/pgi-23.5/quantum-espresso/7.2
export PYTHONUNBUFFERED=TRUE
export OMP_NUM_THREADS=2
export SLURM_NTASKS=$PBS_NCPUS

export ASE_ESPRESSO_COMMAND_BASE='mpirun -np $PBS_NGPUS pw.x'

#source ../venv/bin/activate
conda activate /work/pdeangelis/LiF_NNFF/venv

which pip
which python

python  mass-production.py -d ../NNMD-confs/ -Ns {0:d} -Ne {1:d} --remove-dos-file 1>> {0:06d}-{1:06d}.out 2>> {0:06d}-{1:06d}.err
                                             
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


