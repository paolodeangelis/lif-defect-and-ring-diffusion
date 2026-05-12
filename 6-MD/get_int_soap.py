#!/usr/bin/env python
# (c) Paolo De Angelis inspired by Francesco Mambretti & Axel Tosello Gardini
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
import copy
import ase
from ase import Atoms
from tqdm.auto import tqdm
from itertools import product
from ase.io import read,write
from ase import geometry
from ase.visualize import view
from ase.io.lammpsrun import read_lammps_dump_text, lammps_data_to_ase_atoms
from io import StringIO
import joblib
from dscribe.descriptors import SOAP, LMBTR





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


def iread_dumb_to_ase(filename, **kwargs):
    """Read XYZ file and return atom names and coordinates

    Args:
        filename:  Name of xyz data file

    Returns:
        atom_names: Element symbols of all the atoms
        coords: Cartesian coordinates for every frame.
    """
    line_stored = []
    with open(filename, 'r') as f:
        for line in f:
            if "ITEM: TIMESTEP" in line and len(line_stored) > 0:
                # print("".join(line_stored))
                fake_file = StringIO("".join(line_stored))
                frame = read_lammps_dump_text(fake_file, **kwargs)
                line_stored = []
                yield frame
            line_stored.append(line)  
            
def compute_soap(frame,soap,imax=None):
    return soap.create(frame,centers=[atom.index for atom in frame if atom.symbol == 'Li'])


soap = SOAP(
    r_cut=4.0,
    sigma=0.3,
    n_max=2,
    l_max=2,
    weighting={"function": "poly", "r0": 4, "m": 2, "c": 1, "d": 1},
    species=["Li","F"],
    periodic=True,
)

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
parser.add_argument("-f", "--files", action="store", type=list[Path], help='LAMMPS dump files', nargs='+', required=True)
# parser.add_argument("-b", "--bound", action="store", type=list[float], help='2D mesh bounds (xmin, xmax, ymin, ymax)', nargs=4, required=True)
# parser.add_argument("-r", "--mesh-res", action="store", type=list[float], help='2D mesh resolution (Nx, Ny)', nargs=2, required=True)
# parser.add_argument("-c", "--coordinates", action="store", type=list[str], help='Name of the coordinates to sample', nargs='+', required=True)
# parser.add_argument("-s", "--sigmas", action="store", type=list[float], help="Gaussian KDE sigmas ('bandwidth', (sx, sy))", nargs=2, required=False, default=[0.025, 0.025])
parser.add_argument("-o", "--output-dir", action="store", type=Path, help='Output directory', required=True)
parser.add_argument("-m", "--model", action="store", type=Path, help='Classifier model path', required=False, default=Path('/media/paolo/DATA6/PAOLO/work/NN_ForceField/6-MD/pp_int/model.pkl'))
parser.add_argument("-b", "--buffer-flush", action="store", type=int, help='Buffer flush frequency', required=False, default=1000)
# parser.add_argument("-sf", "--save-freq", action="store", type=int, help="Saving freq", required=False, default=10000)
# parser.add_argument("-fs", "--force-symmetry", action='store_true', help='Force PDF symmetry', required=False)


def convert_argpars(arg_pars, vartype):
    if isinstance(arg_pars[0], list):
        arg_pars = [vartype(''.join(chars)) for chars in arg_pars]
    else:
        arg_pars = [vartype(arg) for arg in arg_pars]
    return arg_pars

def get_arguments():
    args = parser.parse_args()
    in_files = args.files
    in_files = convert_argpars(in_files, str)
    out_dir = args.output_dir
    model_path = args.model
    buffer_flush = args.buffer_flush
    return in_files, out_dir, model_path, buffer_flush



# MAIN
def main():
    in_files, out_dir, model_path, buffer_flush = get_arguments()
    logger.info(" INFO ".center(80, "="))
    logger.info("Post-procesing the files:")
    for file in in_files:
        logger.info(f"\t{file}")
    logger.info(f"Classifier Model: {model_path}")
    logger.info(f"Result will be saved in: '{out_dir}'")  
     
    # PP
    logger.info(" START ".center(80, "="))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = joblib.load(model_path)
    for path_data in tqdm(in_files, desc="Post-processing files"):
        logger.debug(f"\nPost-processing file: {path_data}")
        dump_file_name = os.path.basename(path_data)
        out_file_name = str(dump_file_name) + '_int_soap.txt'
        out_file_path = out_dir / out_file_name
        prev = None
        if out_file_path.exists():
            logger.warning(f"{out_file_path} already exist, it will be overwrite!")
        file = open(out_file_path, 'w')
        file.write(f"# {os.path.relpath(os.path.abspath(path_data), os.path.dirname(os.path.abspath(out_file_path)))}\n")
        prev = None
        for i, frame_i in tqdm(enumerate(iread_dumb_to_ase(path_data, specorder=["Li", "F"])), desc=f"Reading frames"):
            if i == 0:
                map_li = np.where(np.array(frame_i.get_chemical_symbols()) == 'Li')[0]
            desc = compute_soap(frame_i,soap)
            labels = model.predict(desc)
            int_found = map_li[np.where(labels > 0.5)[0]]
            if len(int_found) == 1:
                a_int = int_found[0]
                prev = copy.deepcopy(int_found[0])
            else:
                if len(int_found) == 0:
                    a_int = copy.deepcopy(prev)
                else:
                    if prev in list(int_found):
                        a_int = copy.deepcopy(prev)
                    else:
                        a_int = map_li[np.argmax(labels)] # choose first (arbitrary)  
                        prev = copy.deepcopy(a_int)
            # write
            file.write(f"{a_int:d}\n")
            if i % buffer_flush == 0:
                file.flush()
            # if i > 10:
            #     break
        file.close()
        # break
    # END
    logger.info(" END ".center(80, "=")) 
        
        
    
if __name__ == "__main__":
    main()
