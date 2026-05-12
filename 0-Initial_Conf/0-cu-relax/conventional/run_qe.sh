#!/bin/bash -l
#PBS -l select=1:ncpus=16:mpiprocs=64:ngpus=2:ompthreads=2
#PBS -l walltime=24:00:0
#PBS -j oe
#PBS -N LiF_relax
#PBS -q cpu

#source /projects/atomisticsimulations/Manyi/Miniconda3-DeepMD-2.1-test.env

cd $PBS_O_WORKDIR
echo $(pwd)

module load amd_apps/pgi-23.5/quantum-espresso/7.2
export PYTHONUNBUFFERED=TRUE

mpirun -np 64 pw.x < LiF.pwi > LiF.pwo
