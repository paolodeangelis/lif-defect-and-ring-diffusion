#!/bin/bash
#SBATCH --time=240:00:00                        # tempo massimo: 120h=5g. Si può alzare fino ad un massimo di 240h
#SBATCH --nodes=2                              # numero di NODI, ogni nodo Hactar ha 24 CORE
#SBATCH --ntasks-per-node=32                             # numero di processi mpi da lanciare (ncore X nodes = 24 X 1 =24)
#SBATCH --job-name=LiF_relax                               # nome della simulazione
#SBATCH --mem-per-cpu=800M                        # RAM per CORE, 1G/CORE
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=denerg,cwc,small,global       # sono le "code", in hactar sono 3: global, small, cuda

module load quantum_espresso/7.1
export PYTHONUNBUFFERED=TRUE

mpirun -np 64 pw.x < LiF.pwi > LiF.pwo
