#!/bin/bash -l
#PBS -l select=1:ncpus=32:mpiprocs=4:ompthreads=8
#PBS -l walltime=24:00:00
#PBS -j oe
#PBS -N 300K_int1
#PBS -q cpu 

cd $PBS_O_WORKDIR
echo $(pwd)

export PYTHONUNBUFFERED=TRUE
export OMP_NUM_THREADS=8

#source ../venv/bin/activate
conda activate /work/pdeangelis/LiF_NNFF/venv

TEMP_DIR=300.0K


# full uc
../get_histogram.py -i $TEMP_DIR/in.lammps -t $TEMP_DIR/dump.0./dump*lammpstrj -d 0.04 -lsc Li F -sc 5 5 5 -o $TEMP_DIR/dump.0./pp_hist 1>> $TEMP_DIR/dump.0./pp.log 2>> $TEMP_DIR/dump.0./pp.log &

../get_histogram.py -i $TEMP_DIR/in.lammps -t $TEMP_DIR/dump.1./dump*lammpstrj -d 0.04 -lsc Li F -sc 5 5 5 -o $TEMP_DIR/dump.1./pp_hist 1>> $TEMP_DIR/dump.1./pp.log 2>> $TEMP_DIR/dump.1./pp.log &

../get_histogram.py -i $TEMP_DIR/in.lammps -t $TEMP_DIR/dump.2./dump*lammpstrj -d 0.04 -lsc Li F -sc 5 5 5 -o $TEMP_DIR/dump.2./pp_hist 1>> $TEMP_DIR/dump.2./pp.log 2>> $TEMP_DIR/dump.2./pp.log &

../get_histogram.py -i $TEMP_DIR/in.lammps -t $TEMP_DIR/dump.3./dump*lammpstrj -d 0.04 -lsc Li F -sc 5 5 5 -o $TEMP_DIR/dump.3./pp_hist 1>> $TEMP_DIR/dump.3./pp.log 2>> $TEMP_DIR/dump.3./pp.log &

wait


