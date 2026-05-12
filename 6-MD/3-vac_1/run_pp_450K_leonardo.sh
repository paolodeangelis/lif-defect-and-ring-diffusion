#!/bin/bash
#SBATCH --time=12:00:00    # format: HH:MM:SS
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G         # memory per node out of 494000MB (481GB)
#SBATCH --job-name=450K_pp_int1
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH -A IscrB_THERECOM
#SBATCH -p boost_usr_prod


echo $(pwd)

export PYTHONUNBUFFERED=TRUE
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}

source /leonardo/home/userexternal/pdeangel/.venvs/venv_ase/bin/activate

TEMP_DIR=450.0K


# full uc
../get_histogram.py -i $TEMP_DIR/in.lammps -t $TEMP_DIR/dump.0./dump*lammpstrj -d 0.04 -lsc Li F -sc 5 5 5 -o $TEMP_DIR/dump.0./pp_hist 1>> $TEMP_DIR/dump.0./pp.log 2>> $TEMP_DIR/dump.0./pp.log &

../get_histogram.py -i $TEMP_DIR/in.lammps -t $TEMP_DIR/dump.1./dump*lammpstrj -d 0.04 -lsc Li F -sc 5 5 5 -o $TEMP_DIR/dump.1./pp_hist 1>> $TEMP_DIR/dump.1./pp.log 2>> $TEMP_DIR/dump.1./pp.log &

../get_histogram.py -i $TEMP_DIR/in.lammps -t $TEMP_DIR/dump.2./dump*lammpstrj -d 0.04 -lsc Li F -sc 5 5 5 -o $TEMP_DIR/dump.2./pp_hist 1>> $TEMP_DIR/dump.2./pp.log 2>> $TEMP_DIR/dump.2./pp.log &

../get_histogram.py -i $TEMP_DIR/in.lammps -t $TEMP_DIR/dump.3./dump*lammpstrj -d 0.04 -lsc Li F -sc 5 5 5 -o $TEMP_DIR/dump.3./pp_hist 1>> $TEMP_DIR/dump.3./pp.log 2>> $TEMP_DIR/dump.3./pp.log &

wait


