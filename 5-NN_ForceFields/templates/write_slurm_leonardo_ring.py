#!/bin/env python3

import os
import sys
import argparse
import numpy as np
from pathlib import Path


FORMAT = r"""#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name={1:d}-{2:d}-{0:s}        # nome della simulazione
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mem-per-cpu=8G
#SBATCH -A IscrB_NEXT-LIB  
#SBATCH -p boost_usr_prod
#SBATCH --qos normal

module purge
module load profile/chem-phys
module load quantum-espresso/7.2--openmpi--4.1.4--nvhpc--23.1-openblas-cuda-11.8

export PYTHONUNBUFFERED=TRUE

ulimit -s unlimited

source  /leonardo/home/userexternal/pdeangel/.bashrc

mamba activate venv_ring

which python

MainD="{0:s}"
Temp={1:d}
id={2:d}
echo ================================= $MainD | $Temp | $id =================================

python get_ring_soap.py  -k 4 -m ml_models/model_ring.pkl  -f ${{MainD}}/${{Temp}}.0K/dump.${{id}}./*dump*lammpstrj

"""
def main():
    parser = argparse.ArgumentParser(
        prog='Write SLURM script',
    )
    parser.add_argument("-T", "--Temps", action="store", type=list[int],  nargs='+', required=True)
    parser.add_argument("-i", "--ids", action="store", type=list[int],  nargs='+', required=True)
    parser.add_argument("-d", "--dir", action="store", type=Path,  required=True)

    Temps = parser.parse_args().Temps
    ids = parser.parse_args().ids
    dir = parser.parse_args().dir
    Temps = [int("".join(T)) for T in Temps]
    ids = [int("".join(i)) for i in ids]

    for T in Temps:
        for id in ids:
            with open(f"run_{dir}-{T}-{id}.sh", "w") as f:
                f.write(FORMAT.format(str(dir), T, id))
            
            
if __name__ == "__main__":
    main()


