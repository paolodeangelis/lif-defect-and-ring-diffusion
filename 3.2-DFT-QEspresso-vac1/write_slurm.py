#! /bin/env python3

import os
import sys
import argparse
import numpy as np


FORMAT = r"""#!/bin/bash
#SBATCH --time=240:00:00                        # tempo massimo: 120h=5g. Si può alzare fino ad un massimo di 240h
#SBATCH --nodes=1                               # numero di NODI, ogni nodo Hactar ha 24 CORE
#SBATCH --ntasks-per-node=16                             # numero di processi mpi da lanciare (ncore X nodes = 24 X 1 =24)
#SBATCH --job-name={0:06d}-{1:06d}                               # nome della simulazione
#SBATCH --mem-per-cpu=800M                        # RAM per CORE, 1G/CORE
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=denerg,cwc,small,global       # sono le "code", in hactar sono 3: global, small, cuda

module load quantum_espresso/7.1
export PYTHONUNBUFFERED=TRUE
export OMP_NUM_THREADS=1
export ASE_ESPRESSO_COMMAND_BASE='mpirun -np $SLURM_NTASKS pw.x'

#source ../venv/bin/activate
source /home/pdeangelis/.bashrc

conda activate ../venv

which pip
which python

/home/pdeangelis/MLFF/venv/bin/python  mass-production.py -d ../1.5-AIMD-Conf_vac1/ -Ns {0:d} -Ne {1:d} --remove-dos-file
                                             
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


