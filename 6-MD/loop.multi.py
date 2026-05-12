# by Francesco Mambretti, 05/01/2023
# 18/04/2023 version

import random
import os
import sys

if (len(sys.argv) < 5):
	print("Error! please provide the folder, the start, the end index and the number of NH2 molecules")
	sys.exit(-1)

#cmd lin.surfe args
folder=sys.argv[1]
start=int(sys.argv[2])
end=int(sys.argv[3])
N=sys.argv[4] #number of NH2

current_dir=os.getcwd()

random.seed(27893)

try:    
    os.mkdir(folder)
except:
    pass

for i in range (start,end+1):
    n10 = random.randint(0,10000)
    n11 = random.randint(0,10000)
    n12 = random.randint(0,10000)
    n13 = random.randint(0,10000)
    n20 = random.randint(0,10000)
    n21 = random.randint(0,10000)
    n22 = random.randint(0,10000)
    n23 = random.randint(0,10000)  
	
    target_folder=folder+"/run_{}".format(i)
    print(target_folder)

    try:	
        os.mkdir(target_folder)
    except:
        pass


    #create list of H,N,Li indexes
    os.system("sh awk_sel_idxs.sh init_configs/Li2NH_392_"+str(N)+"NH2_2NH3."+str(i)+".lmp idxs_folder")

    with open("idxs_folder/N_idxs.dat","r") as fileread:
        nlist=fileread.read()
    with open("idxs_folder/H_idxs.dat","r") as fileread:
        hlist=fileread.read()
    with open("idxs_folder/Li_idxs.dat","r") as fileread:
        lilist=fileread.read()


    os.system("cp init_configs/Li2NH_392_"+str(N)+"NH2_2NH3.*.lmp "+target_folder)
    os.system("cp ../bck.meup.sh "+target_folder)
    os.system("cp plumed.driver.dat "+target_folder)

    s = open("in.surf.multi.lammps").read()
    s = s.replace("$SEED1_0", format(n10)).replace("$SEED1_1", format(n11)).replace("$SEED1_2", format(n12)).replace("$SEED1_3", format(n13)).replace("$SEED2_0", format(n20)).replace("$SEED2_1", format(n21)).replace("$SEED2_2", format(n22)).replace("$SEED2_3", format(n23)).replace("$N_", format(N))
    s2 = open("run-dplmp-franklin-multi-time-walks.sh").read()
    s2 = s2.replace("$NUMBER", format(i)).replace("$N_", format(N)) 
    s3 = open("plumed.driver.dat").read()
    s3 = s3.replace("$HLIST", format(hlist)).replace("$NLIST", format(nlist)).replace("$LILIST", format (lilist))



    f = open(target_folder+"/in.surf.multi.lammps", "w")
    f.write(s)
    f.close()
    f = open(target_folder+"/run-dplmp-franklin-multi-time-walks.sh", "w")
    f.write(s2)
    f.close()
    f = open(target_folder+"/plumed.driver.dat", "w")
    f.write(s3)
    f.close()


    os.chdir(target_folder)
    os.system("qsub run-dplmp-franklin-multi-time-walks.sh")
    os.chdir(current_dir)
