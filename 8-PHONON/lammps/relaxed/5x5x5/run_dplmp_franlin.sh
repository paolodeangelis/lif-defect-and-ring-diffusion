#!/bin/bash -l
#PBS -l select=1:ncpus=2:mpiprocs=1:ngpus=1:ompthreads=2
#PBS -l walltime=1:00:0
#PBS -j oe
#PBS -N phonopy
#PBS -q gpu_a100  

source /projects/atomisticsimulations/Manyi/Miniconda3-DeepMD-2.1-test.env
#source /work/myang/apps/Miniconda3-DeepMD-2.1.5.env
#source /work/mzohaib/Manyi/app/Miniconda3.env

cd $PBS_O_WORKDIR
lmp -i in.lammps.00 1>> model_devi.log 2>> model_devi.log
lmp -i in.lammps.01 1>> model_devi.log 2>> model_devi.log
lmp -i in.lammps.02 1>> model_devi.log 2>> model_devi.log



