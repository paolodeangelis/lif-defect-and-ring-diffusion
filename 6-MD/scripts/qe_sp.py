#! ./venv/python

import os, sys, shutil, warnings, glob
import time
import datetime
import pandas as pd
import numpy as np
import argparse
import logging
from ase import Atoms, Atom
from ase.io import write, read
from ase.calculators.espresso import Espresso
from ase.calculators.calculator import CalculationFailed
from typing import Tuple
from subprocess import check_call, call
from pathlib import Path


# =============== LOGGER ===============

# ANSI escape sequences for colored output
class Colors:
    GREEN = "\033[32m"
    BLUE = "\033[34m"
    YELLOW = "\033[33m"
    RED = "\033[31m"
    RESET = "\033[0m"
    NONE = "\033[0m"

# Create a custom formatter for different log levels
class CustomFormatter(logging.Formatter):
    INFO_FORMAT = f"{Colors.NONE}[%(asctime)s][INFO]   \t %(message)s{Colors.RESET}"
    DEBUG_FORMAT = f"{Colors.BLUE}[%(asctime)s][DEBUG]\t %(message)s{Colors.RESET} {Colors.GREEN}(in %(filename)s:%(lineno)d){Colors.RESET}"
    WARNING_FORMAT = f"{Colors.YELLOW}[%(asctime)s][WARNING]\t %(message)s{Colors.RESET} {Colors.GREEN}(in %(filename)s:%(lineno)d){Colors.RESET}"
    ERROR_FORMAT = f"{Colors.RED}[%(asctime)s][ERROR]\t %(levelname)s - %(message)s{Colors.RESET} {Colors.GREEN}(in %(filename)s:%(lineno)d){Colors.RESET}"

    def format(self, record):
        if record.levelno == logging.INFO:
            self._style._fmt = self.INFO_FORMAT
        elif record.levelno == logging.DEBUG:
            self._style._fmt = self.DEBUG_FORMAT
        elif record.levelno == logging.WARNING:
            self._style._fmt = self.WARNING_FORMAT
        elif record.levelno == logging.ERROR:
            self._style._fmt = self.ERROR_FORMAT
        return super().format(record)


# Create and configure the logger
logger = logging.getLogger("custom_logger")
logger.setLevel(logging.DEBUG)

# Create console handler and set level to INFO
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)


# Create custom formatter and set it for the console handler
custom_formatter = CustomFormatter()
console_handler.setFormatter(custom_formatter)

# Add the console handler to the logger
logger.addHandler(console_handler)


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
                logger.info(f"Folder {path_} maked")
        else:
            if verbose >= 1 and i + 1 == len(path):
                logger.warning(f"Folder {path_} already exist")
                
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
            logger.warning("Configuration already simulated with SUCCESS")
        else:
            check = -1 # Already ran with fail 
            logger.error("Configuration already simulated with FAIL")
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
prefix  = '{str(prefix)}'
outdir = '{str(out_dir)}'
/
            """
        )
        
def write_pp_input(input_path, prefix, out_dir, plot_num, tag):
    with open(input_path, 'w') as file_ :
        file_.write(
            f"""&inputpp
    prefix  = '{str(prefix)}'
    outdir = '{str(out_dir)}'
    filplot = '{str(prefix)}_{tag}.polot'
    plot_num=  {str(plot_num)}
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

# Argument parser
parser = argparse.ArgumentParser(
    prog='Quantum Expresso runner',
    description='Run multiple DFT-SP calculation with QuantumEspresso',
)
parser.add_argument("-i", "--input-files", action="store", type=list[Path], help='Input files containing the configuration to model', nargs='+', required=True)
parser.add_argument("-f", "--format", action="store", type=str, help='configuration file format (e.g. cif)', default='cif')
parser.add_argument("-p", "--pseudo", action="store", type=Path, help='Path to pseudo-potetials files', default='./PP')
parser.add_argument("-rdos", "--remove-dos-file", action='store_true', help='remove the DOS file per atom', required=False)
parser.add_argument("-n", "--compute-charge-density", action='store_true', help='run post-processing for charge density', required=False)

def convert_argpars(arg_pars, vartype):
    if isinstance(arg_pars[0], list):
        arg_pars = [vartype(''.join(chars)) for chars in arg_pars]
    else:
        arg_pars = [vartype(arg) for arg in arg_pars]
    return arg_pars

def get_arguments():
    args = parser.parse_args()
    in_files = args.input_files
    in_files = convert_argpars(in_files, Path)
    pp_dir = args.pseudo
    # pp_dir = convert_argpars(pp_dir, Path)

    compute_erho = args.compute_charge_density
    remove_dos = args.remove_dos_file
    return in_files, pp_dir, compute_erho, remove_dos



# =============== MAIN ===============

def main():
    in_files, pp_dir, compute_erho, remove_dos = get_arguments()
    logger.info(" START ".center(80, "="))
    logger.info(f"Running on {NCORE} MPI")
    n_simulation = 0
    time_instant = 0
    time_mean, time_rms = [0, 0]
    energy_mean, energy_rms = [0, 0]
    energy_per_atom_mean, energy_per_atom_rms = [0, 0]
    force_max_mean, force_max_rms = [0, 0]
    force_mean_mean, force_mean_rms = [0, 0]
    for file in in_files:
        logger.info(f"-- {file} ".ljust(80, "-"))
        dir_name = os.path.dirname(file)
        # dir_name = os.path.abspath(dir_name)
        file_name = os.path.basename(file).split(".")[0]
        result_folder = Path(dir_name) / "qe" /  file_name
        if (status := check(result_folder) ) < 0:
        # Warmup  
            if status == -1:
                logger.warning(" Simulation FAILED: RERUN ".center(100, "!"))
                shutil.rmtree(result_folder)
                logger.warning("Old simulation file removed")
            result_folder.mkdir(parents=True, exist_ok=True)
            logger.info(f"Output folder {result_folder} crated")
            system = read(file)
            logger.info(f"Loaded system {system}")
            # Set QE
            logger.info(f"[QE]\t Setting the simulation")
            file_label = f"{file_name}"
            input_file = f"{file_label}.pwi"
            output_file = f"{file_label}.pwo"
            out_temp_dir = result_folder / "out"
            try:
                ase_pw_cmd = os.environ['ASE_ESPRESSO_COMMAND_BASE']
                logger.info(f"[QE]\t cmd from environment variable:'")
                logger.info(f"[QE]\t ASE_ESPRESSO_COMMAND_BASE='{ase_pw_cmd}'")
            except KeyError:
                logger.warning("No 'ASE_ESPRESSO_COMMAND_BASE' defined")
                os.environ['ASE_ESPRESSO_COMMAND_BASE'] = f'set +e; mpiexec -np {NCORE:d} {PW_BIN}'
                ase_pw_cmd = os.environ['ASE_ESPRESSO_COMMAND_BASE']
                logger.warning(f"[QE]\t set new environment variable:'")
                logger.warning(f"[QE]\t ASE_ESPRESSO_COMMAND_BASE='{ase_pw_cmd}'")

            base_qe_cmd = os.environ['ASE_ESPRESSO_COMMAND_BASE']
            os.environ['ASE_ESPRESSO_COMMAND'] = f'{base_qe_cmd} -i {input_file} > {output_file}' 
            input_data['control'].update(
                {
                    'outdir': str(out_temp_dir), 
                    'prefix': str(file_label),
                    'pseudo_dir': str(pp_dir),
                }
            )
            dft_calc = Espresso(
                pseudopotentials=pseudopotentials, label=file_label,
                tstress=False, tprnfor=True, nosym=True,
                input_data=input_data, kpts=None
            )
            logger.info(f"[QE]\t Setting the simulation...DONE! \n")
            
            logger.info(f"[QE]\t Running cmd `{os.environ['ASE_ESPRESSO_COMMAND']}`")
            
            # RUN QE 
            
            logger.info(f"[QE]\t Running simulation")        
            fail = True
            t_0 = time.time()
            system.set_calculator(dft_calc)    
            try:
                energy = system.get_potential_energy() # RUN
                forces = system.get_forces()
                end_with_success(result_folder)
                fail = False
                logger.info(f"[QE]\t Simulation ENDED!")
            except CalculationFailed:
                energy = np.nan
                forces = np.nan
                fail = True
                logger.error(f"QEspresso failed the SCF convergence, check the `{output_file}` file")
                logger.error(f" FAIL! ")
                
            if compute_erho:
                #  Wave function Projections
                logger.info(f"[QE]\t [PP 1]\t Wave function Projections")
                input_file_projwfc = result_folder / f"{file_label}.projwfci"
                output_file_projwfc = result_folder /  f"{file_label}.projwfco" 
                cmd = f'set +e; mpiexec -np {NCORE:d} projwfc.x < {input_file_projwfc} > {output_file_projwfc}'
                logger.info(f"[QE]\t Running cmd `{cmd}`") 
                write_projwfc_input(input_file_projwfc, file_label, out_temp_dir)
                run_qe_cmd(cmd)
                logger.info(f"[QE]\t The calculation with `projwfc.x` ENDED!") 
                
                # n for BADER code (http://theory.cm.utexas.edu/henkelman/code/bader/)
                logger.info(f"[QE]\t [PP 2]\t Electron charge density (valence e)")
                input_file_pp = result_folder /  f"{file_label}_qval.ppi"
                output_file_pp = result_folder /  f"{file_label}_qval.ppo" 
                cmd = f'set +e; mpiexec -np {NCORE:d} pp.x < {input_file_pp} > {output_file_pp}'
                logger.info(f"[QE]\t Running cmd `{cmd}`") 
                write_pp_input(input_file_pp, file_label, out_temp_dir, 0, 'qval')
                logger.info(f"[QE]\t The calculation with `pp.x` ENDED!") 
                run_qe_cmd(cmd)
                print(f" DONE! ")
                print(f"[QE]\t [PP 3]\t Electron charge density (valence + core e)")
                input_file_pp = f"{file_label}_qall.ppi"
                output_file_pp = f"{file_label}_qall.ppo" 
                cmd = f'set +e; mpiexec -np {NCORE:d} pp.x < {input_file_pp} > {output_file_pp}'
                logger.info(f"[QE]\t Running cmd `{cmd}`") 
                write_pp_input(input_file_pp, file_label, out_temp_dir, 21, 'qall')
                run_qe_cmd(cmd)
                logger.info(f"[QE]\t The calculation with `pp.x` ENDED!") 
            
            t_1 = time.time()
            
            # Move QE files
            for file_ in glob.glob(f"{file_label}*"):
                shutil.move(file_,  os.path.join(result_folder, file_))
            logger.info(f" Moved files to OUT folder") 
            
            # Removing heavy QE files
            try:
                shutil.rmtree(out_temp_dir)
                logger.info(f"Removed temporary files directory:\n\t{out_temp_dir}") 
            except FileNotFoundError:
                    logger.error(f"FAIL to remove temporary files directory:\n\t{out_temp_dir}") 
            # Removing dos per atom files:
            if remove_dos:
                for file_ in glob.glob(os.path.join(result_folder, f"*.pdos_atm*")):
                    # print(file_)
                    os.remove(file_)
                logger.info(f"DOS files removed")
            
            
            # Update metadata
            if not fail:
                time_instant = t_1-t_0
                energy_per_atom = energy / len(system)
                force_norm = np.sqrt(np.sum((forces**2), axis=1))
                force_max = np.nanmax(force_norm)
                force_mean = np.nanmean(force_norm)
                
                # system_meta['Natoms'] = len(system)
                # system_meta['Energy [eV]'] = energy
                # system_meta['Energy per atom [eV]'] = energy_per_atom
                # system_meta['Force (max) [eV/A]'] = force_max
                # system_meta['Force (mean) [eV/A]'] = force_mean
                # system_meta['Elapsed time [s]'] = time_instant
                # system_meta['Success'] = not fail
                # system_meta_path = os.path.join(OUTPUT_DIR, f"{conf_name}.json")
                # print(f"Saving the metadata in {system_meta_path}...", end="")
                # system_meta.to_json(system_meta_path)
                # print(f" DONE! ")
            
                # Summary
            
                n_simulation +=1
                time_mean, time_rms = update_mean_rms(time_mean, time_rms, time_instant, n_simulation)
                energy_mean, energy_rms = update_mean_rms(energy_mean, energy_rms, energy, n_simulation)
                energy_per_atom_mean, energy_per_atom_rms = update_mean_rms(energy_per_atom_mean, energy_per_atom_rms, energy_per_atom, n_simulation)
                force_max_mean, force_max_rms = update_mean_rms(force_max_mean, force_max_rms, force_max, n_simulation)
                force_mean_mean, force_mean_rms = update_mean_rms(force_mean_mean, force_mean_rms, force_mean, n_simulation)
                logger.info("")
                logger.info("SUMMARY:")
                logger.info( "                         Instantaneous         Average             RMS".center(100, " "))
                logger.info(f" Elapsed time [s]:       {time_instant:>13.2f}   {time_mean:>13.2f}   {time_rms:>13.2f}".center(100, " "))
                logger.info(f" Energy [eV]:            {energy:>13.2f}   {energy_mean:>13.2f}   {energy_rms:>13.2f}".center(100, " "))
                logger.info(f" Energy per atom [eV]:   {energy_per_atom:>13.2f}   {energy_per_atom_mean:>13.2f}   {energy_per_atom_rms:>13.2f}".center(100, " "))
                logger.info(f" Force (max) [eV/A]:     {force_max:>13.2f}   {force_max_mean:>13.2f}   {force_max_rms:>13.2f}".center(100, " "))
                logger.info(f" Force (mean) [eV/A]:    {force_mean:>13.2f}   {force_mean_mean:>13.2f}   {force_mean_rms:>13.2f}".center(100, " "))
                logger.info("")
            else:
                logger.error("")
                logger.error(f"The DFT-SP of configuration {file} FAILED")  
                logger.error("")
                # system_meta['Energy [eV]'] = np.nan
                # system_meta['Energy per atom [eV]'] = np.nan
                # system_meta['Force (max) [eV/A]'] = np.nan
                # system_meta['Force (mean) [eV/A]'] = np.nan
                # system_meta['Elapsed time [s]'] = np.nan
                # system_meta['Success'] = not fail
                # system_meta_path = os.path.join(OUTPUT_DIR, f"{conf_name}.json")
                # print(f"Saving the metadata in {system_meta_path}...", end="")
                # system_meta.to_json(system_meta_path)
                # print(f" DONE! ")
                fail = False
        else:
            logger.warning("Simulation already ran with success! SKYP IT!")
            
        logger.info(f"-- {file} ".ljust(100-7, "-") + " END --")
        logger.info("")
        
    T_1 = time.time()

    logger.info("")
    logger.info(f" Wall time: {datetime.timedelta(seconds = T_1-T_0)} ".center(100, " "))
    logger.info("")
    logger.info(" END ".center(100, "="))


if __name__ == "__main__":
    main()
