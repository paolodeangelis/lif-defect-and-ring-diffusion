#!/bin/bash -l
#PBS -l select=1:ncpus=20:mpiprocs=1:ngpus=4:ompthreads=5
#PBS -l walltime=24:00:00
#PBS -j oe
#PBS -N $JOB_NAME 
#PBS -q gpu


source /projects/atomisticsimulations/Manyi/Miniconda3-DeepMD-2.1.5.env
cd $PBS_O_WORKDIR

nlims=$N_RESTARTS
times='times'
if [[ -f  $times ]]; then
   iters=$(tail -n 1 $times)
else
   iters=0
fi
if [[ $iters -lt $nlims ]] ;then
	if [ "$iters" -eq 0 ]; then
		mpirun -np 4 lmp -partition 4x1 -in in.lammps -v rest 1 -v ITER 0 1>> model_devi.log 2>> model_devi.log #rest 1 (no restart), o (yes restart)
  else
    mpirun -np 4 lmp -partition 4x1 -in in.lammps -v rest 0 -v ITER $iters 1>> model_devi.log 2>> model_devi.log  #rest 1 (no restart), o (yes restart)
		bash bck.meup.sh -i log.out
		bash bck.meup.sh -v log.lammps* |& tee -a log.out
		bash bck.meup.sh -v model_devi* |& tee -a log.out
	fi
	iters=$[iters+1]
	echo $iters >>$times
else
  exit
fi
qsub <./run-dplmp-franklin-multi-time-walks.sh


