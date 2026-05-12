# module purge
# module load cp2k/2023.1

# export OMP_NUM_THREADS=2

mpirun -np 16 cp2k.popt LiF.inp >> OUTPUT & 
