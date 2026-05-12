#!/bin/bash -l
#SBATCH --job-name=$JOB_NAME 
#SBATCH --time=20:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mem-per-cpu=8G         # memory per node out of 494000MB (481GB)
#SBATCH -A IscrB_THERECOM
#SBATCH -p boost_usr_prod

#========================================
# load modules and run simulation
module purge
module load profile/chem-phys
#module load deepmd/2.2.6
#module load autoload lammps/20220623--openmpi--4.1.4--gcc--11.3.0-cuda-11.8
module load gmp/6.2.1 mpfr/4.1.0 mpc/1.2.1 gcc/11.3.0 cuda/11.8 deepmd/2.2.6 zlib/1.2.13--gcc--11.3.0 openmpi/4.1.4--gcc--11.3.0-cuda-11.8
module load lammps/2aug2023


export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export NO_STOP_MESSAGE=1
export CRAY_CUDA_MPS=1
ulimit -s unlimited



nlims=$N_RESTARTS
times='times'
if [[ -f  $times ]]; then
   iters=$(tail -n 1 $times)
else
   iters=0
fi
if [[ $iters -lt $nlims ]] ;then
	if [ "$iters" -eq 0 ]; then
		mpirun -np 4 lmp_gpu -partition 4x1 -in in.lammps -v rest 1 -v ITER 0 1>> model_devi.log 2>> model_devi.log #rest 1 (no restart), o (yes restart)
  else
    mpirun -np 4 lmp_gpu -partition 4x1 -in in.lammps -v rest 0 -v ITER $iters 1>> model_devi.log 2>> model_devi.log  #rest 1 (no restart), o (yes restart)
		bash bck.meup.sh -i log.out
		bash bck.meup.sh -v log.lammps* |& tee -a log.out
		bash bck.meup.sh -v model_devi* |& tee -a log.out
	fi
	iters=$[iters+1]
	echo $iters >>$times
else
  exit
fi

sbatch  ./run-dplmp-franklin-multi-time-walks.sh


