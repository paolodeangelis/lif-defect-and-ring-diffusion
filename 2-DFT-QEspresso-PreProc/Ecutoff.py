#! ./venv/python

import os, sys, shutil, warnings
import time
import datetime
import pandas as pd
import numpy as np


from ase import Atoms, Atom
from ase.io import write, read
from ase.calculators.espresso import Espresso
from ase.calculators.calculator import CalculationFailed

print(" START ".center(100, "="))

T_0 = time.time()
NCORE = os.getenv('SLURM_NTASKS')
ECUTOFF = np.linspace(20., 170, 31)
LABEL = 'LiF'
PW_BIN = 'pw.x'
RUN_DIR = os.getcwd()
PP_DIR = os.path.abspath("PP")
OUTPUT = "result_ecutoff.csv"


# ---------------- set up executable ----------------


# serial
 
# -------------- set up input parameters --------------
input_data = {'control':   {'prefix': LABEL,        # prepended to input/output filenames
                            'pseudo_dir': PP_DIR,   # PP directory
                            'outdir': './out',      # This directory specifies where to store files
                            'calculation': 'scf'},  # A string describing the task to be performed
              'system':    {'ibrav': 0,             # Bravais-lattice index. (0 crystal axis provided in input)
                            'ecutwfc': 60,          # kinetic energy cutoff (Ry) for wavefunctions
                            'occupations': 'fixed',  # 'fixed': for insulators with a gap
                            },
              'electrons': {'conv_thr': 1.0e-7,         # Convergence threshold for selfconsistency:      
                            'electron_maxstep': 500,    # maximum number of iterations in a scf step
                            'mixing_beta': 0.6,         # mixing factor for self-consistency
                            'diagonalization':'david',  # Davidson iterative diagonalization with overlap matrix
                            }
              }    

# ----------------  pseudo-potentials -----------------
pseudopotentials = dict(
    F = "F.pbe-n-kjpaw_psl.1.0.0.UPF",
    Li = "Li.pbe-s-kjpaw_psl.1.0.0.UPF"
)

# -------------- create ASE calculator ----------------
dft_calc = Espresso(pseudopotentials=pseudopotentials, label=LABEL,
                    tstress=False, tprnfor=True, nosym=True,
                    input_data=input_data, kpts=None)

print(f"running on {NCORE} cores")

input_file = LABEL+'.pwi'
output_file =  LABEL+'.pwo'

os.environ['ASE_ESPRESSO_COMMAND'] = f'mpiexec -np {NCORE} {PW_BIN}  < {input_file} > {output_file}'

def makedir(path: str, verbose: int = 1):
    """Make a folder function.

    Args:
        path (str): directory path.
        verbose (int, optional): loudness controller:
            -  0: print errors
            -  1: print errors and warnings
            -  2: print errors, warnings and info
            -  3: print errors, warnings, info and debugger messages.
            Defaults to 1.
    """
    path_split = path.split(os.sep)
    for i in range(len(path_split)):
        path_ = os.sep.join(path_split[: i + 1])
        if path_ == "":
            continue
        if not os.path.isdir(path_):
            os.mkdir(path_)
            if verbose >= 2:
                print(f"Folder {path_} maked")
        else:
            if verbose >= 1 and i + 1 == len(path):
                print(f"Folder {path_} already exist")


data = dict(
    Ecutoff = [],
    Energy = [],
    Time = [],
)

for ecutoff in ECUTOFF:
    # WARM-UP
    print(f"Ecutoff = {ecutoff:1.1f} ...", end='')
    
    LiF = read(os.path.join("DATA", "LiF_conventional_3x3x3.cif"))
    
    work_dir = f'./ecut_{ecutoff:1.1f}'     # Change to working dir
    makedir(work_dir)
    
    input_data['control'].update(
        {'outdir': os.path.join(work_dir, 'out') }
    )
    input_data['system'].update(
        {'ecutwfc': ecutoff}
    )
    dft_calc = Espresso(
        pseudopotentials=pseudopotentials, label=LABEL,
        tstress=False, tprnfor=True, nosym=True,
        input_data=input_data, kpts=None
    )
    
    t_0 = time.time()
    LiF.set_calculator(dft_calc)    
    try:
        energy = LiF.get_potential_energy() # RUN
    except CalculationFailed:
        energy = np.nan
        warnings.warn(f"QEspresso failed the SCF covergence, check the `{os.path.join(work_dir, output_file)}` file")
    t_1 = time.time()
    
    shutil.copyfile(input_file, os.path.join(work_dir, input_file) )    # Copy in save folder
    shutil.copyfile(output_file, os.path.join(work_dir, output_file) )    # Copy in save folder
    os.remove(input_file) 
    os.remove(output_file) 
    #os.chdir(RUN_DIR)   # Change back to run dir
    
    print(f"\rEcutoff = {ecutoff:1.1f} \t DONE! ({datetime.timedelta(seconds = t_1-t_0)})")
    
    data["Ecutoff"].append(ecutoff)
    data["Energy"].append(energy)
    data["Time"].append(t_1-t_0)
    df = pd.DataFrame(data=data)
    df.to_csv(OUTPUT)

T_1 = time.time()

print(f"Wall time: {datetime.timedelta(seconds = T_1-T_0)}")
print(" END ".center(100, "="))


