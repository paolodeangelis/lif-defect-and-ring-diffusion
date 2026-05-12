#! ./venv/python

import os, sys, shutil, warnings, glob
import time
import datetime
import pandas as pd
import numpy as np
import argparse


from ase import Atoms, Atom
from ase.io import write, read
from ase.calculators.espresso import Espresso
from ase.calculators.calculator import CalculationFailed
from typing import Tuple
from subprocess import check_call, call

T_0 = time.time()
NCORE = int( os.getenv('SLURM_NTASKS') )
ECUTOFF = 110.0
LABEL = 'LiF'
PW_BIN = 'pw.x'
RUN_DIR = os.getcwd()
PP_DIR = os.path.abspath("PP")
END_FILE = "SUCCESS.end"
OUTPUT_DIR = "./results"

# QEspresso 

# -------------- set up input parameters --------------
input_data = {'control':   {'prefix': LABEL,        # prepended to input/output filenames
                            'pseudo_dir': PP_DIR,   # PP directory
                            'outdir': './out',      # This directory specifies where to store files
                            'calculation': 'scf'},  # A string describing the task to be performed
              'system':    {'ibrav': 0,             # Bravais-lattice index. (0 crystal axis provided in input)
                            'ecutwfc': ECUTOFF,          # kinetic energy cutoff (Ry) for wavefunctions
                            #'occupations': 'fixed',    # 'fixed': for insulators with a gap
                            'occupations': 'smearing',  # gaussian smearing for metals
                            'smearing':'gaussian',      # ordinary Gaussian spreading 
                            'degauss':0.005,            # value of the gaussian spreading (Ry) for brillouin-zone integration in metals.
                            'tot_charge': 0.0,
                            },
              'electrons': {'conv_thr': 5.0e-7,         # Convergence threshold for selfconsistency:      
                            'electron_maxstep': 500,    # maximum number of iterations in a scf step
                            'mixing_mode': 'local-TF',  # ('local-TF') for highly inhomogeneous systems
                            'mixing_beta': 0.2,         # mixing factor for self-consistency
                            'diagonalization':'david',  # Davidson iterative diagonalization with overlap matrix
                            }
              }    

# ----------------  pseudo-potentials -----------------
pseudopotentials = dict(
    Li = "Li.pbe-s-kjpaw_psl.1.0.0.UPF",
    F = "F.pbe-n-kjpaw_psl.1.0.0.UPF"
)

# -------------- create ASE calculator ----------------
# dft_calc = Espresso(pseudopotentials=pseudopotentials, label=LABEL,
#                     tstress=False, tprnfor=True, nosym=True,
#                     input_data=input_data, kpts=None)


# ============ FUNCTIONS ============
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
                
def check(path: str) -> int:
    """Check if the simulation, end with success

    Args:
        path (str): path of the simularion folder

    Returns:
        int: chek result:
            - 0  : simulation with SUCCESS
            - -1 : simulation with FAIL
            - -2 : simulation not yet run
    """
    check = 0
    if os.path.isdir(path):
        if os.path.isfile(os.path.join(path, END_FILE)):
            check = 0  # Already ran with success
            warnings.warn("Configuration already simulated with SUCCESS")
        else:
            check = -1 # Already ran with fail 
            warnings.warn("Configuration already simulated with FAIL")
    else:
        check = -2 # Never run (to run!)
    return check


def end_with_success(out_dir_path: str):
    """Write a dummy file as success marker

    Args:
        out_dir_path (str): path fo the folder
    """
    with open(os.path.join(out_dir_path, END_FILE), 'w') as f: 
        pass 
    

def update_mean(mean_1: float, x_n_2: float, n_2: int) -> float:
    """Update mean value

    Args:
        mean_1 (float): n_1 mean value
        x_n_2 (float): n_2 new sample
        n_2 (int): number of sample

    Returns:
        float: mean_2
    """
    return mean_1*(n_2-1)/n_2 + x_n_2/n_2


def update_mean_rms(mean_1: float, rms_1: float, x_n_2: float, n_2: float) -> Tuple[float, float]:
    """Updating the mean and RMS with the 
    Welford's method for computing variance

    Args:
        mean_1 (float): n_1 mean value
        rms_1 (float): n_1 root mean square value
        x_n_2 (float): n_2 new sample
        n_2 (float): number of sample

    Returns:
        Tuple(float, float): mean_2, rms_2
    """
    mean_2 = update_mean(mean_1, x_n_2, n_2)
    sts_1 = rms_1**2
    if n_2 > 1:
        sts_2 = ((n_2-2)*sts_1 + (x_n_2 - mean_2)*(x_n_2 - mean_1)) / (n_2 -1)
    else:
        sts_2 = 0
    return mean_2, np.sqrt(sts_2)

def write_projwfc_input(input_path, prefix, out_dir):
    with open(input_path, 'w') as file_ :
        file_.write(
            f"""&PROJWFC
prefix  = '{prefix}'
outdir  = '{out_dir}'
/
            """
        )
        
def write_pp_input(input_path, prefix, out_dir, plot_num, tag):
    with open(input_path, 'w') as file_ :
        file_.write(
            f"""&inputpp
    prefix  = '{prefix}'
    outdir = '{out_dir}'
    filplot = '{prefix}_{tag}.polot'
    plot_num=  {plot_num}
/
&plot
nfile = 1
iflag = 3
output_format = 6
fileout = '{prefix}_{tag}.cube'
/
            """
        )
    

def run_qe_cmd(argv, directory= "./", out=None):
    call(argv, 
         shell=True,
         stdout=out,
         cwd=directory,
         env=os.environ)



# =============== MAIN ===============
# Argument parser
parser = argparse.ArgumentParser(
    prog='MassProduction',
    description='Run multiple DFT-SP calculation with QuantumEspresso',
)
parser.add_argument("-d", "--data", action="store", type=str, help='path to the configurations', required=True)
parser.add_argument("-f", "--format", action="store", type=str, help='configuration file formato (e.g. cif)', default='cif')
parser.add_argument("-rdos", "--remove-dos-file", action='store_true', help='remove the DOS file per atom', required=False)
parser.add_argument("-n", "--compute-charge-density", action='store_true', help='run post-processing for charge density', required=False)
parser.add_argument("-Ns", "--Nstart", action="store", type=int, help='starting configuration', required=True)
parser.add_argument("-Ne", "--Nend", action="store", type=int, help='ending configuration (included)', required=True)
parser.add_argument("-q", "--charge", action="store", type=float, help='charge state', required=False, default=None)


print(" START ".center(100, "="))
print(f"Running on {NCORE} MPI")

args = parser.parse_args()
n_start = args.Nstart
n_end = args.Nend
format = args.format
data_dir = args.data
remove_dos_files = args.remove_dos_file
compute_charge_density = args.compute_charge_density
q = args.charge

if q is not None:
    input_data['system']['tot_charge'] = q



n_simulation = 0
time_instant = 0
time_mean, time_rms = [0, 0]
energy_mean, energy_rms = [0, 0]
energy_per_atom_mean, energy_per_atom_rms = [0, 0]
force_max_mean, force_max_rms = [0, 0]
force_mean_mean, force_mean_rms = [0, 0]
# 

for n_conf in range(n_start, n_end + 1):
    # search the configuration
    search = glob.glob(os.path.join(data_dir, f"{n_conf:06d}*.{format}"))
    if len(search) < 1:
        warnings.warn(f"NO configuration found with the 'regular expression' " + f"{n_conf:06d}*.{format}")
        continue
    elif len(search) > 1:
        warnings.warn(f"More then 1 file match the 'regular expression' " + f"{n_conf:06d}*.{format} :")
        warnings.warn("\n".join(search))
        warnings.warn(f"Only the first one ({search[0]}) will be simulated!")
    conf_path = search[0]
    
    conf_meta = glob.glob(os.path.join(data_dir, f"{n_conf:06d}*.json"))[0]
    conf_name = conf_path.split(os.sep)[-1].split(format)[0][:-1]
    print(f"-- {conf_name} ".ljust(100, "-"))
    
    # Check if folder already exist and if the simulation ended
    result_folder = os.path.join(OUTPUT_DIR, conf_name)
    if (status := check(result_folder) )< 0:
        
        # Warmup
        
        if status == -1:
            print(" Simulation FAILED: RERUN ".center(100, "!"))
            print("Removing old simulations files...", end="")
            shutil.rmtree(result_folder)
            print(f" DONE! ")
        print(f"Making the output folder {result_folder}...", end="")
        makedir(result_folder)
        print(f" DONE! ")
        print(f"Loading the configuration file `{conf_path}`...", end="")
        system = read(conf_path)
        print(f" DONE! ")
        print(f"Loading the metadata `{conf_meta}`...", end="")
        system_meta = pd.read_json(conf_meta)
        print(f" DONE! \n")
        print("Metadata: ")
        print(system_meta)
        print()
        
        # Set QE
        
        print(f"[QE]\t Setting the simulation...", end="")
        file_label = f"LiF_{conf_name}"
        input_file = f"{file_label}.pwi"
        output_file = f"{file_label}.pwo"
        out_temp_dir = os.path.join(result_folder, 'out')
        try:
            ase_pw_cmd = os.environ['ASE_ESPRESSO_COMMAND_BASE']
            print(f"\n[QE]\t\tcmd from environment variable:'", end="")
            print(f"\n[QE]\t\tASE_ESPRESSO_COMMAND_BASE='{ase_pw_cmd}'", end="")
        except KeyError:
            warnings.warn("No 'ASE_ESPRESSO_COMMAND_BASE' defined")
            os.environ['ASE_ESPRESSO_COMMAND_BASE'] = f'set +e; mpiexec -np {NCORE:d} {PW_BIN}'
            ase_pw_cmd = os.environ['ASE_ESPRESSO_COMMAND_BASE']
            print(f"\n[QE]\t\tset new environment variable:'", end="")
            print(f"\n[QE]\t\tASE_ESPRESSO_COMMAND_BASE='{ase_pw_cmd}'", end="")
        
        base_qe_cmd = os.environ['ASE_ESPRESSO_COMMAND_BASE']
        os.environ['ASE_ESPRESSO_COMMAND'] = f'{base_qe_cmd} -i {input_file} > {output_file}' 
        input_data['control'].update(
            {
                'outdir':out_temp_dir, 
                'prefix': file_label,
             }
        )
        dft_calc = Espresso(
            pseudopotentials=pseudopotentials, label=file_label,
            tstress=False, tprnfor=True, nosym=True,
            input_data=input_data, kpts=None
        )
        print(f"[QE]\t Setting the simulation...DONE! \n")
        
        print(f"[QE]\t Running cmd `{os.environ['ASE_ESPRESSO_COMMAND']}`")
        
        # RUN QE 
        
        print(f"[QE]\t Run simulation ...", end="")        
        fail = True
        t_0 = time.time()
        system.set_calculator(dft_calc)    
        try:
            energy = system.get_potential_energy() # RUN
            forces = system.get_forces()
            end_with_success(result_folder)
            fail = False
            print(f" DONE! ")
        except CalculationFailed:
            energy = np.nan
            forces = np.nan
            fail = True
            warnings.warn(f"QEspresso failed the SCF convergence, check the `{os.path.join(result_folder, output_file)}` file")
            print(f" FAIL! ")
            
        if compute_charge_density:
            #  Wave function Projections
            print(f"[QE]\t [PP 1]\t Wave function Projections")
            input_file_projwfc = f"{file_label}.projwfci"
            output_file_projwfc = f"{file_label}.projwfco" 
            cmd = f'set +e; mpiexec -np {NCORE:d} projwfc.x < {input_file_projwfc} > {output_file_projwfc}'
            print(f"[QE]\t Running cmd `{cmd}`") 
            write_projwfc_input(input_file_projwfc, file_label, out_temp_dir)
            print(f"[QE]\t Run `projwfc.x` ...", end="") 
            run_qe_cmd(cmd)
            print(f" DONE! ")
            
            # n for BADER code (http://theory.cm.utexas.edu/henkelman/code/bader/)
            print(f"[QE]\t [PP 2]\t Electron charge density (valence e)")
            input_file_pp = f"{file_label}_qval.ppi"
            output_file_pp = f"{file_label}_qval.ppo" 
            cmd = f'set +e; mpiexec -np {NCORE:d} pp.x < {input_file_pp} > {output_file_pp}'
            print(f"[QE]\t Running cmd `{cmd}`") 
            write_pp_input(input_file_pp, file_label, out_temp_dir, 0, 'qval')
            print(f"[QE]\t Run `pp.x` ...", end="") 
            run_qe_cmd(cmd)
            print(f" DONE! ")
            print(f"[QE]\t [PP 3]\t Electron charge density (valence + core e)")
            input_file_pp = f"{file_label}_qall.ppi"
            output_file_pp = f"{file_label}_qall.ppo" 
            cmd = f'set +e; mpiexec -np {NCORE:d} pp.x < {input_file_pp} > {output_file_pp}'
            print(f"[QE]\t Running cmd `{cmd}`") 
            write_pp_input(input_file_pp, file_label, out_temp_dir, 21, 'qall')
            print(f"[QE]\t Run `pp.x` ...", end="") 
            run_qe_cmd(cmd)
            print(f" DONE! ")        
        
        t_1 = time.time()
        
        # Move QE files
        print(f"Moving files to OUT dir ... ", end="") 
        for file_ in glob.glob(f"{file_label}*"):
            shutil.move(file_,  os.path.join(result_folder, file_.replace(file_label, "LiF")))
        print(f" DONE! ") 
        # shutil.move(input_file,  os.path.join(result_folder, "LiF.pwi"))
        # shutil.move(output_file,  os.path.join(result_folder, "LiF.pwo"))
        
        # Removing heavy QE files
        print(f"Removing temporary files directory:\n\t{out_temp_dir} ... ", end="") 
        try:
            shutil.rmtree(out_temp_dir)
            print(f" DONE! ")
        except FileNotFoundError:
            print(f" FAIL! ")
            print(f"Check {out_temp_dir}")
        # Removing dos per atom files:
        if remove_dos_files:
            print(f"Removing temporay DOS files ... ", end="") 
            for file_ in glob.glob(os.path.join(result_folder, f"LiF.pdos_atm*")):
                # print(file_)
                os.remove(file_)
            print(f" DONE! ")
         
        
        # Update metadata
        if not fail:
            time_instant = t_1-t_0
            energy_per_atom = energy / len(system)
            force_norm = np.sqrt(np.sum((forces**2), axis=1))
            force_max = np.nanmax(force_norm)
            force_mean = np.nanmean(force_norm)
            
            system_meta['Natoms'] = len(system)
            system_meta['Energy [eV]'] = energy
            system_meta['Energy per atom [eV]'] = energy_per_atom
            system_meta['Force (max) [eV/A]'] = force_max
            system_meta['Force (mean) [eV/A]'] = force_mean
            system_meta['Elapsed time [s]'] = time_instant
            system_meta['Success'] = not fail
            system_meta_path = os.path.join(OUTPUT_DIR, f"{conf_name}.json")
            print(f"Saving the metadata in {system_meta_path}...", end="")
            system_meta.to_json(system_meta_path)
            print(f" DONE! ")
        
            # Summary
        
            n_simulation +=1
            time_mean, time_rms = update_mean_rms(time_mean, time_rms, time_instant, n_simulation)
            energy_mean, energy_rms = update_mean_rms(energy_mean, energy_rms, energy, n_simulation)
            energy_per_atom_mean, energy_per_atom_rms = update_mean_rms(energy_per_atom_mean, energy_per_atom_rms, energy_per_atom, n_simulation)
            force_max_mean, force_max_rms = update_mean_rms(force_max_mean, force_max_rms, force_max, n_simulation)
            force_mean_mean, force_mean_rms = update_mean_rms(force_mean_mean, force_mean_rms, force_mean, n_simulation)
            print()
            print("SUMMARY:")
            print( "                         Instantaneous         Average             RMS".center(100, " "))
            print(f" Elapsed time [s]:       {time_instant:>13.2f}   {time_mean:>13.2f}   {time_rms:>13.2f}".center(100, " "))
            print(f" Energy [eV]:            {energy:>13.2f}   {energy_mean:>13.2f}   {energy_rms:>13.2f}".center(100, " "))
            print(f" Energy per atom [eV]:   {energy_per_atom:>13.2f}   {energy_per_atom_mean:>13.2f}   {energy_per_atom_rms:>13.2f}".center(100, " "))
            print(f" Force (max) [eV/A]:     {force_max:>13.2f}   {force_max_mean:>13.2f}   {force_max_rms:>13.2f}".center(100, " "))
            print(f" Force (mean) [eV/A]:    {force_mean:>13.2f}   {force_mean_mean:>13.2f}   {force_mean_rms:>13.2f}".center(100, " "))
            print()
        else:
            print(f"The DFT-SP of configuration {conf_name}")  
            system_meta['Energy [eV]'] = np.nan
            system_meta['Energy per atom [eV]'] = np.nan
            system_meta['Force (max) [eV/A]'] = np.nan
            system_meta['Force (mean) [eV/A]'] = np.nan
            system_meta['Elapsed time [s]'] = np.nan
            system_meta['Success'] = not fail
            system_meta_path = os.path.join(OUTPUT_DIR, f"{conf_name}.json")
            print(f"Saving the metadata in {system_meta_path}...", end="")
            system_meta.to_json(system_meta_path)
            print(f" DONE! ")
            fail = False
        
        
    else:
        print("Simulation already ran with success! SKYP IT!")
        
    print(f"-- {conf_name} ".ljust(100-7, "-") + " END --")
    print()


T_1 = time.time()

print()
print(f" Wall time: {datetime.timedelta(seconds = T_1-T_0)} ".center(100, " "))
print()
print(" END ".center(100, "="))