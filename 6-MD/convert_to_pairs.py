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

def update(out_file, ids_1, ids_2, id, lines, last=False, half_switch=True):
    # new pair
    # print("new event")
    to_print = []
    if len(ids_2) > 1 and not last and half_switch==True:
        n_half = len(ids_2) // 2
        half_ids_2 = ids_2[:n_half]
        n_tot = len(ids_1) + len(half_ids_2)
        to_print.append([ids_1[0]] * n_tot)
        to_print.append([ids_2[0]] * n_tot)
        # switch storage
        ids_1 = ids_2[n_half:]
        # ids_1 = copy.deepcopy(ids_2)
        ids_2 = [id]
        lines_print = lines[:n_tot]
        lines = lines[n_tot:]
    elif len(ids_2) > 1 and not last and half_switch==False:
        # n_half = len(ids_2) // 2
        # half_ids_2 = ids_2[:n_half]
        n_tot = len(ids_1) + len(ids_2)
        to_print.append([ids_1[0]] * n_tot)
        to_print.append([ids_2[0]] * n_tot)
        # switch storage
        # ids_1 = ids_2[n_half:]
        ids_1 = copy.deepcopy(ids_2)
        ids_2 = [id]
        lines_print = lines[:n_tot]
        lines = lines[n_tot:]
    elif not last:
        n_tot = len(ids_1) + len(ids_2) 
        to_print.append([ids_1[0]] * n_tot)
        to_print.append([ids_2[0]] * n_tot)
        # switch storage
        ids_1 = copy.deepcopy(ids_2)
        ids_2 = [id]
        lines_print = copy.deepcopy(lines[:-1])
        lines = [lines[-1]]
    else:
        n_tot = len(ids_1) + len(ids_2) 
        to_print.append([ids_1[0]] * n_tot)
        to_print.append([ids_2[0]] * n_tot)
        # switch storage
        ids_1 = copy.deepcopy(ids_2)
        ids_2 = [id]
        lines_print = copy.deepcopy(lines)
        lines = []
        
    # if len(ids_1) == 1:
    #     n_shift = n_tot
    #     # print(n_tot, n_shift)
    # else:
    #     n_shift = n_tot + len(ids_1)
    #     # print(n_tot, n_shift)
    for j in range(len(lines_print)):
        if j == 0:
            # print((lines_print[j].strip() + ":").ljust(8), to_print[0][j], to_print[1][j], True)
            out_file.write(f"{to_print[0][j]:<10d} {to_print[1][j]:<10d} {True:<d}\n")  
        else:
            # print(n_tot, n_tot - last, lines_print)
            # print((lines_print[j].strip() + ":").ljust(8), to_print[0][j], to_print[1][j], False) 
            out_file.write(f"{to_print[0][j]:<10d} {to_print[1][j]:<10d} {False:<d}\n")  
    return ids_1, ids_2, lines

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
parser.add_argument("-f", "--files", action="store", type=list[Path], help='Interstitial ID files', nargs='+', required=True)
# parser.add_argument("-b", "--bound", action="store", type=list[float], help='2D mesh bounds (xmin, xmax, ymin, ymax)', nargs=4, required=True)
# parser.add_argument("-r", "--mesh-res", action="store", type=list[float], help='2D mesh resolution (Nx, Ny)', nargs=2, required=True)
# parser.add_argument("-c", "--coordinates", action="store", type=list[str], help='Name of the coordinates to sample', nargs='+', required=True)
# parser.add_argument("-s", "--sigmas", action="store", type=list[float], help="Gaussian KDE sigmas ('bandwidth', (sx, sy))", nargs=2, required=False, default=[0.025, 0.025])
parser.add_argument("-o", "--output-dir", action="store", type=Path, help='Output directory', required=True)
# parser.add_argument("-r", "--reference", action="store", type=Path, help='Reference bulk system directory', required=False, default=Path('/media/paolo/DATA6/PAOLO/work/NN_ForceField/6-MD/_init_conf/LiF_conventional_relaxed_5x5x5.cif'))
parser.add_argument("-b", "--buffer-flush", action="store", type=int, help='Buffer flush frequency', required=False, default=100)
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
    buffer_flush = args.buffer_flush
    return in_files, out_dir, buffer_flush


LAMBDA = 10.
R_CUT = 6.
THRESHOLD = 1e-3

# MAIN
def main():
    in_files, out_dir,  buffer_flush = get_arguments()
    logger.info(" INFO ".center(80, "="))
    logger.info("Post-procesing the files:")
    for file in in_files:
        logger.info(f"\t{file}")
    logger.info(f"Result will be saved in: '{out_dir}'")  
    # PP
    logger.info(" START ".center(80, "="))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path_data in tqdm(in_files, desc="Post-processing files"):
        logger.debug(f"\nPost-processing file: {path_data}")
        dump_file_name = os.path.basename(path_data)
        out_file_name = str(dump_file_name)[:-4] + '_pairs.txt'
        out_file_path = out_dir / out_file_name
        if out_file_path.exists():
            logger.warning(f"{out_file_path} already exist, it will be overwrite!")
        out_file = open(out_file_path, "w")
        with open(path_data, "r") as file:
            ids_1 = []
            ids_2 = []
            lines = []
            n = 0
            for i, line in tqdm(enumerate(file), desc="Getting pairs"):
                n += 1
                if i == 0:
                    # first line is the trj
                    out_file.write(line.strip() +"\n")
                    continue
                if len(line.split()) == 0:
                    n -= 1
                    continue
                id = int(line)
                lines.append(line) #######
                if len(ids_1) == 0:
                    ids_1.append(id)
                    continue
                if id == ids_1[0] and len(ids_2) == 0:
                    ids_1.append(id)
                elif len(ids_2) == 0:
                    ids_2.append(id)
                elif id == ids_2[0]:
                    ids_2.append(id)
                else:
                    # print(n)
                    # print(ids_1)
                    ids_1, ids_2, lines = update(out_file, ids_1, ids_2, id, lines)
                if i % buffer_flush == 0:
                    out_file.flush()
        _ = update(out_file, ids_1, ids_2, id, lines, last=True)        
        out_file.close()
    # END
    logger.info(" END ".center(80, "=")) 
        
        
    
if __name__ == "__main__":
    main()
