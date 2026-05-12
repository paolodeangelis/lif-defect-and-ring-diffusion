#!/usr/bin/env python
# (c) Paolo De Angelis inspired by Francesco Mambretti
# 21/02/2024 version


import os, sys, shutil, warnings, glob
import time
import datetime
import pandas as pd
import numpy as np
import argparse
import logging
import random
import shutil
from itertools import product


# from ase import Atoms, Atom
# from ase.io import write, read
# from ase.calculators.espresso import Espresso
# from ase.calculators.calculator import CalculationFailed
# from typing import Tuple
# from subprocess import check_call, call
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

# Argument parser
parser = argparse.ArgumentParser(
    prog='LAMMPS folder setup',
    description='Setup multiple folder of a simulation',
)
parser.add_argument("-t", "--templates", action="store", type=Path, help='path to the templates files', required=True)
parser.add_argument("-r", "--root-dir", action="store", type=Path, help='Root simulation path', default='.')
parser.add_argument("-g", "--goemetry-data", action="store", type=Path, help='LAMMPS geometry data file', required=True)
parser.add_argument("-Ts", "--Tstart", action="store", type=float, help='Starting temperature', required=True)
parser.add_argument("-Te", "--Tend", action="store", type=float, help='Ending temperature (included)', required=True)
parser.add_argument("-Ti", "--Tinterval", action="store", type=float, help='Temperature interval', required=False)
parser.add_argument("-Tn", "--N-temp", action="store", type=int, help='Number of temperatures', required=False)
parser.add_argument("-Nr", "--N-restart", action="store", type=int, help='Number of max restarts', required=False, default=50)
parser.add_argument("-b", "--biassed", action='store_true', help='Configure PLUMED input file also', required=False)




def get_arguments():
    args = parser.parse_args()
    T_s = args.Tstart
    T_e = args.Tend
    T_i = args.Tinterval
    N_T = args.N_temp
    Nrestart = args.N_restart   
    is_biassed = args.biassed 
    if N_T is None and T_i is None:
        logger.error("One between '-Ti' and '-Tn' should be provided")
        raise ValueError("One between '-Ti' and '-Tn' should be provided")
    elif N_T is None and T_i is not None:
        N_T = int(np.abs(T_e-T_s)/T_i) +1
        logger.debug(f"Converting interval in N temperature (abs({T_e}-{T_s})/{T_i})+1 = {N_T})")
    else:
        logger.warning(f"Both '-Ti' and '-Tn' are provided, '-Ti' will be ignored")
    templates_dir = args.templates
    root_dir = args.root_dir
    goemetry_data = args.goemetry_data
    return T_s, T_e, N_T, templates_dir, root_dir, goemetry_data, Nrestart, is_biassed

def get_seeds():
    seed_nvt_eq = np.random.randint(0,10000, 4)
    seed_nvt_run = np.random.randint(0,10000, 4)
    return seed_nvt_eq, seed_nvt_run


def write_lmp_input(template_in_path, sim_in_path, temp):
    seed_nvt_eq, seed_nvt_run = get_seeds()
    s = open(template_in_path).read()
    s = s.replace("$SEED1_0", format(seed_nvt_eq[0])).replace("$SEED1_1", format(seed_nvt_eq[1])).replace("$SEED1_2", format(seed_nvt_eq[2])).replace("$SEED1_3", format(seed_nvt_eq[3])).replace("$SEED2_0", format(seed_nvt_run[0])).replace("$SEED2_1", format(seed_nvt_run[1])).replace("$SEED2_2", format(seed_nvt_run[2])).replace("$SEED2_3", format(seed_nvt_run[3]))
    s = s.replace("$TEMP_HOLDER", format(temp))
    with open(sim_in_path, "w") as f_:
        f_.write(s)     
        
        
def write_plumed_input(template_in_path, sim_in_path, temp):
    s = open(template_in_path).read()
    s = s.replace("$TEMP_HOLDER", format(temp))
    with open(sim_in_path, "w") as f_:
        f_.write(s)      


def write_run_scrit(template_run_path, sim_run_path, sim_name, n_restart):
    s = open(template_run_path).read()
    s = s.replace("$JOB_NAME ", format(sim_name)).replace("$N_RESTARTS", format(n_restart))     
    with open(sim_run_path, "w") as f_:
        f_.write(s)       


# MAIN
def main():
    T_s, T_e, N_T, templates_dir, root_dir, goemetry_data, Nrestart, is_biassed = get_arguments()
    Ts = np.linspace(T_s, T_e, N_T,endpoint=True)
    logger.debug(f"Temperature range = {Ts}")
    for T_ in Ts:
        sim_dir = Path(os.path.join(root_dir, f"{T_:1.1f}K"))
        sim_dir.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Making folder: {sim_dir}")
        # copy geometry files
        geom_path = sim_dir / os.path.basename(goemetry_data)
        logger.debug(f"Coping geom file: {geom_path}")
        shutil.copy(goemetry_data, geom_path)           
        geom_ln_path = sim_dir / "geom.lmp"
        logger.debug(f"Adding link: {geom_ln_path} > {geom_path}") 
        try : 
            geom_ln_path.symlink_to(geom_path.relative_to(sim_dir))
        except FileExistsError:
            logger.warning(f"Link {geom_ln_path}  already present, it will be removed.")
            os.remove(geom_ln_path)
            geom_ln_path.symlink_to(geom_path.relative_to(sim_dir))               
        shutil.copy(templates_dir / "bck.meup.sh", sim_dir / "bck.meup.sh")   
        logger.debug(f"Coping buckup scipt 'bck.meup.sh'")    
        lmp_in_template =  templates_dir / "in.multi.diffusion"
        lmp_in_sim =  sim_dir / f"in.lammps"
        write_lmp_input(lmp_in_template, lmp_in_sim, T_)
        logger.debug(f"Writing input file: {lmp_in_sim}'")  
        sim_name = f"{T_:1.1f}K-" + os.path.basename(root_dir)
        run_template =  templates_dir / "run-dplmp-franklin-multi-time-walks.sh"
        run_sim =  sim_dir / f"run-dplmp-franklin-multi-time-walks.sh"        
        write_run_scrit(run_template, run_sim, sim_name, Nrestart)
        logger.debug(f"Writing run script file: {run_sim}'")  
        if is_biassed:
            plumed_in_template =  templates_dir / "plumed.dat"
            plumed_in_sim =  sim_dir / "plumed.dat"
            write_plumed_input(plumed_in_template, plumed_in_sim, T_)
            logger.debug(f"Writing PLUMED script file: {plumed_in_sim}'")  
    
            
        
        
    
if __name__ == "__main__":
    main()
